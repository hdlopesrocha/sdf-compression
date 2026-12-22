# Algorithm Comparison Report — SDF Compression Methods

Generated automatically on `rabbit.obj` (preset `balanced`, validation samples 12000). All measurements are from this GPU.

## Setup

- GPU: `AMD Radeon Graphics (RADV REMBRANDT)`
- Source mesh: `rabbit.obj` (35952 vertices, 69674 triangles, 2352.0 KB OBJ file)
- No-compression SDF reference: dense 128^3 FP32 grid = 8192.0 KB (stored trilinearly as algorithm `none`)
- Algorithms compared: 24 (including the uncompressed `none` baseline)
- Rendering benchmark: 640x480, camera distance 2.2, primary rays only (sampling effort 1), finest LOD; auto-LOD column uses 480x360, target 1.0 px.

## 1. Compression and storage comparison

| Algorithm | Description | Core payload (KB) | Ratio vs uncompressed grid | Ratio vs OBJ | On-disk file (KB) | Stored field (KB) | Runtime field (KB) | Runtime GPU asset buffers (MB) | Compress time (s) | LODs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | Uncompressed dense FP32 SDF grid (trilinear interpolation) - no-compression baseline | 8193.1 | 1.00x | 0.29x | 8571.0 | 8192.1 | 8192.1 | 8.00 | 1.23 | 1 |
| `uniform16` | Dense FP16 uniform SDF grid with trilinear interpolation | 4097.1 | 2.00x | 0.57x | 4475.0 | 4096.1 | 4096.1 | 4.00 | 1.13 | 1 |
| `deflate16` | Dense FP16 grid entropy-coded with zlib/deflate on disk and inflated into a GPU grid at load time | 3182.5 | 2.57x | 0.74x | 3560.5 | 3181.5 | 4096.1 | 4.00 | 1.31 | 1 |
| `narrowband` | Sparse narrow-band level set: 8^3-cell bricks around the zero isosurface stored as FP16 + brick sign bits | 2337.1 | 3.51x | 1.01x | 2715.2 | 2336.1 | 2336.1 | 2.28 | 1.17 | 1 |
| `wavelet` | Sparse 3D Haar/Walsh-Hadamard wavelet transform with 26-neighbour detail-cell dilation: per-level presence bitsets + popcount prefix ranks + per-level int8 quantized coefficients; progressive reconstruction LODs | 1911.1 | 4.29x | 1.23x | 2290.7 | 1910.1 | 1910.1 | 1.87 | 1.33 | 5 |
| `recursive` | Recursive parent-predicted hierarchical SDF: per-region compact local polynomial/spectral/classification approximations, children store quantized corrections relative to parent, smooth hierarchical blending, certified conservative classification and explicit empirical/certified error bounds | 3573.2 | 2.29x | 0.66x | 3954.6 | 1235.6 | 1235.6 | 3.66 | 5.67 | 5 |
| `self_optimizing` | Self-optimizing hierarchical SDF: automatic per-region mathematical function discovery (analytic primitives, composed analytical functions, linear/quadratic, local spectral, wavelet/trilinear cells, parent-predicted residuals), rate-distortion/Pareto selection, bounded global hierarchy optimization, shared/symmetry reuse, certified vs empirical bounds and GPU compact type-tagged evaluation | 4070.8 | 2.01x | 0.58x | 4452.5 | 1691.5 | 1691.5 | 4.15 | 12.73 | 5 |
| `symbol` | JPEG-inspired learned SDF symbol dictionary: automatically discovers reusable normalized local SDF patterns (reconstructed 4^3 blocks and sparse 3D cosine coefficients), encodes octree regions as symbol references with signed-axis-permutation rotations/reflections, offsets, amplitude scaling and optional progressive residual layers, with local block/polynomial fallbacks and global dictionary pruning/merging/reassignment | 650.9 | 12.58x | 3.61x | 1031.8 | 350.0 | 435.1 | 0.74 | 4.59 | 5 |
| `analytical` | Procedural analytical SDF: shared primitive dictionary + postfix CSG expression graph, no residual storage | 2.5 | 3294.82x | 945.96x | 382.0 | 0.0 | 0.0 | 0.00 | 1.12 | 1 |
| `hybrid` | Analytical primitive expression graph (LOD 0) + adaptive octree with progressive shared-vertex trilinear residuals (higher LODs) | 6753.2 | 1.21x | 0.35x | 7134.7 | 0.0 | 0.0 | 6.94 | 1.61 | 5 |
| `predictive` | Vector transform predictor codec for spatially correlated SDF fields: independently decodable blocks with first-order, fitted linear, gradient, second-order and adaptive causal predictors, signed per-block adaptive quantization/bias, variable 8/10/12/16/24-bit packing, zero-run sparse residuals, optional zlib and progressive residual layers; GPU runtime uses decoded per-LOD FP16 cache | 3256.6 | 2.52x | 0.72x | 3635.4 | 3255.5 | 8192.1 | 8.00 | 2.76 | 2 |
| `block_transform` | Block-adaptive 3D transform codec: per-block JPEG-style 3D DCT, normalized Haar or lifting transform with configurable quantization matrix, surface-aware coefficient selection, sparse index/value coding and progressive coefficient layers; GPU runtime uses per-LOD reconstructed cache | 505.4 | 16.21x | 4.65x | 884.4 | 504.3 | 12288.1 | 12.00 | 3.78 | 3 |
| `gpu_texture` | Hardware-style BC4 (BC4_SNORM / BC4_UNORM with affine range mapping) 4x4 slice block compression with exact shader-side BC4 decoding, device format capability query, per-asset scale/offset and error validation; direct buffer-backed GPU evaluator | 1025.1 | 7.99x | 2.29x | 1403.3 | 1024.1 | 1024.1 | 1.00 | 1.61 | 1 |
| `lifting_wavelet` | Multilevel separable CDF 5/3 or CDF 9/7 lifting wavelet blocks with symmetric/periodic boundary handling, surface-aware sparse coefficient selection, adaptive scale thresholds, quantization and progressive layers; GPU runtime uses per-LOD reconstructed cache | 584.2 | 14.02x | 4.03x | 963.4 | 583.1 | 12288.1 | 12.00 | 6.95 | 3 |
| `tensor_train` | Low-rank tensor-train SDF codec: per-block TT-SVD with adaptive ranks, quantized tensor cores, rank-refinement progressive LODs and selectable direct GPU tensor contraction or per-LOD cache runtime | 579.7 | 14.13x | 4.06x | 958.4 | 578.6 | 8192.1 | 8.00 | 1.85 | 2 |
| `adaptive` | Adaptive multi-codec hierarchical SDF: octree regions independently select analytical, hybrid residual, parent-predicted recursive, predictive, block-transform, BC4 texture, lifting-wavelet, shared symbol-dictionary, tensor-train or fallback models by complete rate-distortion objective, with Pareto frontiers, shared dictionary cost accounting, bounded global hierarchy optimization and smooth mixed-codec blending | 1239.0 | 6.61x | 1.90x | 1620.4 | 719.5 | 1027.9 | 1.55 | 20.37 | 5 |
| `neural_evolutionary` | Neural-guided evolutionary hierarchical analytical SDF: evolved spatial octree regions store bounded postfix expression trees over analytical primitives, CSG/smooth operators, reusable shape-dictionary references and local polynomial residuals; intersection of neural proposal training, NSGA-II structural evolution, adaptive error-driven refinement and progressive LOD, exported as compact executable FLDD without runtime neural inference | 471.6 | 17.37x | 4.99x | 853.0 | 229.9 | 229.9 | 0.47 | 15.87 | 6 |
| `neural_lod_mimic` | Per-octree-LOD neural SDF mimic distillation: one neural student per LOD trained against the original exact-triangle SDF with LOD-progressive near-surface weighting, student disagreement guiding adaptive octree refinement, and local quadratic residuals distilled into a compact analytical FLDD type-14 hierarchy with progressive LODs and no runtime neural inference | 345.1 | 23.74x | 6.82x | 349.7 | 168.0 | 168.0 | 0.35 | 10.16 | 6 |
| `neural_lod_mimic_normal` | Normal-aware per-octree-LOD neural SDF mimic distillation: each neural student also minimizes surface-normal vector error with an auxiliary normal head, and leaf local quadratic residuals are refined with value-plus-gradient constraints against dense exact surface and near-surface probes; same executable analytical FLDD type-14 hierarchy with no runtime neural inference | 345.1 | 23.74x | 6.82x | 350.3 | 168.0 | 168.0 | 0.35 | 37.80 | 6 |
| `neural_lod_mimic_lipschitz` | Lipschitz-constrained normal-aware per-octree-LOD neural SDF mimic distillation: analytic 1-Lipschitz/eikonal student gradient penalties, conservative 1-Lipschitz ellipsoid root, internal/leaf value+normal-gradient+1-Lipschitz hinge refits, linear octree blending, damped residuals and conservative audited descriptor Lipschitz bound for safe sphere tracing; same executable analytical FLDD type-14 hierarchy with no runtime neural inference | 345.1 | 23.74x | 6.82x | 353.2 | 168.0 | 168.0 | 0.35 | 107.72 | 6 |
| `neural_lod_mimic_lipschitz_interp` | Interpolation-aware Lipschitz-constrained normal-aware per-octree-LOD neural SDF mimic distillation: extends Lipschitz NLM with an interpolation-optimized six-LOD cutoff schedule (0/2/3/4/5/6), smoothstep C1 spatial octree blending, coupled adjacent-LOD interpolation blend loss in student fine-tuning and four-pass endpoint/interpolation residual refits with 1-Lipschitz hinge constraints, conservative 1-Lipschitz root, and conservative audited descriptor lip bound covering endpoints and interpolated fields; same executable analytical FLDD type-14 hierarchy with no runtime neural inference | 345.1 | 23.74x | 6.82x | 354.6 | 168.0 | 168.0 | 0.35 | 297.41 | 6 |
| `neural_evolutionary_lod_mimic` | Neural Evolutionary octree warm start + NLM multi-ellipsoid root distillation + all NLM techniques: normal-aware 1-Lipschitz/eikonal per-LOD students (300 epochs), coupled adjacent-LOD interpolation blend loss (120 epochs), conservative 1-Lipschitz root projection (8 ellipsoids), smoothstep C1 octree blending (delta 0.08), six-pass endpoint/interpolation Lipschitz-hinge residual refits on 90,000 surface + 45,000 near + 42,000 lattice/domain probes and conservative audited descriptor lip 6.8820 covering endpoints and interpolated fields; same executable analytical FLDD type-14 hierarchy with no runtime neural inference | 472.1 | 17.35x | 4.98x | 482.3 | 230.4 | 230.4 | 0.47 | 384.05 | 6 |
| `neural_evolutionary_mixed_lod_mimic` | Neural Evolutionary octree warm start + mixed-shape LOD-0 root distillation using all nine basic SDF primitive types (ellipsoid, sphere, box, rounded box, capsule, cylinder, cone, torus, plane) with deterministic optimization of non-uniform scale, quaternion rotation, center, shape, amplitude and bias (17 primitives; root gradient max 1.0000, violation 0), plus all NLM techniques: normal-aware 1-Lipschitz/eikonal per-LOD students (300 epochs), coupled adjacent-LOD fine-tuning (120 epochs), conservative root projection, smoothstep C1 blending (delta 0.08), six-pass endpoint/interpolation residual refits on 90,000 surface + 45,000 near + 42,000 lattice/domain probes and conservative audited descriptor lip 4.1806 covering endpoints and interpolated fields; same executable analytical FLDD type-14 hierarchy with no runtime neural inference | 472.8 | 17.33x | 4.97x | 484.5 | 231.1 | 231.1 | 0.47 | 803.23 | 6 |
| `neural_evolutionary_skeleton_lod_mimic` | Neural Evolutionary octree warm start + rabbit-skeleton-anchored LOD-0 root: detailed 69-joint/68-bone rabbit skeleton (19-vertebra vertebral column, five rib pairs, skull/jaw/snout, two ears, forelimbs, hindlimbs, tail; stored head/shoulder/elbow/wrist/hip/knee/hock pose rotations and 11 animation rules), 25 shapes placed around bones using all nine basic SDF primitive types with 24 non-unit scales and 24 rotated quaternions refined within 0.12 bone-anchor radius (mean offset 0.0426, root gradient max 1.0000, violation 0), plus all NLM techniques (300-epoch normal-aware Lipschitz/eikonal students, 120-epoch coupled adjacent-LOD fine-tuning, six-pass endpoint/interpolation refits and audited descriptor lip 3.6118); skeleton JSON + overlay are drawn in basic renders and embedded in Basic/Glass videos; executable analytical FLDD type-14 runtime with no neural inference | 473.4 | 17.30x | 4.97x | 487.5 | 231.7 | 231.7 | 0.47 | 815.67 | 6 |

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
| `predictive` | 0.000060 | 0.000769 | 0.000180 | 0.000300 | 0.004590 | 4.47 | 0.018 | 0.9999 | 2/2 | 1.000 | SATISFIED |
| `block_transform` | 0.000501 | 0.006565 | 0.000374 | 0.000526 | 0.005066 | 6.08 | 0.038 | 0.9964 | 2/2 | 0.996 | SATISFIED |
| `gpu_texture` | 0.001148 | 0.004885 | 0.000573 | 0.000740 | 0.004749 | 9.27 | 0.087 | 0.9942 | 2/2 | 0.994 | SATISFIED |
| `lifting_wavelet` | 0.000580 | 0.009387 | 0.000486 | 0.000670 | 0.005465 | 6.78 | 0.041 | 0.9955 | 2/2 | 0.996 | SATISFIED |
| `tensor_train` | 0.001250 | 0.015627 | 0.000300 | 0.000430 | 0.005133 | 5.44 | 0.027 | 0.9984 | 2/2 | 0.999 | SATISFIED |
| `adaptive` | 0.001011 | 0.010511 | 0.000823 | 0.001116 | 0.005866 | 7.56 | 0.052 | 0.9898 | 2/2 | 0.983 | SATISFIED |
| `neural_evolutionary` | 0.002938 | 0.046529 | 0.000792 | 0.001121 | 0.009030 | 9.45 | 0.088 | 0.9910 | 2/1 | 0.992 | SATISFIED |
| `neural_lod_mimic` | 0.003358 | 0.032630 | 0.001278 | 0.001700 | 0.007521 | 11.40 | 0.095 | 0.9983 | 2/2 | 0.969 | SATISFIED |
| `neural_lod_mimic_normal` | 0.003955 | 0.034206 | 0.001085 | 0.001477 | 0.006808 | 9.63 | 0.081 | 1.0000 | 2/2 | 0.990 | SATISFIED |
| `neural_lod_mimic_lipschitz` | 0.010335 | 0.074097 | 0.003796 | 0.004779 | 0.017240 | 12.70 | 0.130 | 0.9884 | 2/2 | 0.854 | SATISFIED |
| `neural_lod_mimic_lipschitz_interp` | 0.003988 | 0.028996 | 0.001140 | 0.001547 | 0.007482 | 10.36 | 0.111 | 0.9983 | 2/2 | 0.969 | SATISFIED |
| `neural_evolutionary_lod_mimic` | 0.004636 | 0.052065 | 0.000903 | 0.001244 | 0.009887 | 9.67 | 0.150 | 1.0000 | 2/2 | 0.958 | SATISFIED |
| `neural_evolutionary_mixed_lod_mimic` | 0.003443 | 0.029453 | 0.001036 | 0.001441 | 0.008127 | 12.94 | 0.120 | 1.0000 | 2/2 | 0.969 | SATISFIED |
| `neural_evolutionary_skeleton_lod_mimic` | 0.003763 | 0.049114 | 0.000953 | 0.001323 | 0.007760 | 10.08 | 0.124 | 0.9983 | 2/2 | 0.958 | SATISFIED |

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
- `predictive` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.00006 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=0.9999, thinRecall=0.9998 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.00077 | measured thresholds SATISFIED
- `block_transform` threshold report: geometry: surface max=0.00507 (limit 0.02500), rms=0.00053, sdf rms=0.00050 | normal: mean=6.08 deg (limit 35.00), max=168.71 deg | topology: components ref=2 comp=2, IoU=0.9964, thinRecall=0.9956 | conservative bound: surface max x1.15=0.00583 (target 0.00400 -> met), volume max=0.00657 | measured thresholds SATISFIED
- `gpu_texture` threshold report: geometry: surface max=0.00475 (limit 0.02500), rms=0.00074, sdf rms=0.00115 | normal: mean=9.27 deg (limit 35.00), max=174.10 deg | topology: components ref=2 comp=2, IoU=0.9942, thinRecall=0.9938 | conservative bound: surface max x1.15=0.00546 (target 0.00400 -> met), volume max=0.00488 | measured thresholds SATISFIED
- `lifting_wavelet` threshold report: geometry: surface max=0.00546 (limit 0.02500), rms=0.00067, sdf rms=0.00058 | normal: mean=6.78 deg (limit 35.00), max=169.01 deg | topology: components ref=2 comp=2, IoU=0.9955, thinRecall=0.9960 | conservative bound: surface max x1.15=0.00628 (target 0.00400 -> NOT met), volume max=0.00939 | measured thresholds SATISFIED | conservative refinement target NOT MET
- `tensor_train` threshold report: geometry: surface max=0.00513 (limit 0.02500), rms=0.00043, sdf rms=0.00125 | normal: mean=5.44 deg (limit 35.00), max=170.85 deg | topology: components ref=2 comp=2, IoU=0.9984, thinRecall=0.9986 | conservative bound: surface max x1.15=0.00590 (target 0.00400 -> met), volume max=0.01563 | measured thresholds SATISFIED
- `adaptive` threshold report: geometry: surface max=0.00587 (limit 0.02500), rms=0.00112, sdf rms=0.00101 | normal: mean=7.56 deg (limit 35.00), max=174.86 deg | topology: components ref=2 comp=2, IoU=0.9898, thinRecall=0.9834 | certified leaf bounds (Lipschitz+covering certified / mixed codecs (adaptive), leaves 1039 near/4611 far, classified=3069): near-surface max=0.19529 (target 0.00400 -> NOT met), far-field max=0.20213 | empirical leaf max near=0.00499 far=0.00606 | measured thresholds SATISFIED | conservative refinement target NOT MET
- `neural_evolutionary` threshold report: geometry: surface max=0.00903 (limit 0.02500), rms=0.00112, sdf rms=0.00294 | normal: mean=9.45 deg (limit 35.00), max=174.85 deg | topology: components ref=2 comp=1, IoU=0.9910, thinRecall=0.9918 | topology component count differs (ref=2 comp=1); leaf bounds (empirical/conservative local polynomial bounds (neural-evolutionary), leaves 1180 near/1271 far, classified=0): near-surface max=0.05076 (target 0.00400 -> NOT met), far-field max=0.05936 | empirical leaf max near=0.05076 far=0.05936conservative leaf bounds: near-surface max=0.05076 (1180 leaves, target 0.00400 -> NOT met), far-field max=0.05936 (1271 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET
- `neural_lod_mimic` threshold report: geometry: surface max=0.00752 (limit 0.02500), rms=0.00170, sdf rms=0.00336 | normal: mean=11.40 deg (limit 35.00) | topology: components ref=2 comp=2, IoU=0.9983, thinRecall=0.9688 | CPU/standalone dense-surface validation | measured thresholds SATISFIED
- `neural_lod_mimic_normal` threshold report: geometry: surface max=0.00681 (limit 0.02500), rms=0.00148, sdf rms=0.00395 | normal: mean=9.63 deg (limit 35.00) | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=0.9896 | CPU/standalone dense-surface validation (normal-aware per-LOD students + normal-constrained leaf refit) | measured thresholds SATISFIED
- `neural_lod_mimic_lipschitz` threshold report: geometry: surface max=0.01724 (limit 0.02500), rms=0.00478, sdf rms=0.01034 | normal: mean=12.70 deg (limit 35.00) | topology: components ref=2 comp=2, IoU=0.9884, thinRecall=0.8542 | Lipschitz: grad max=1.3553, p99=1.1465, mean|grad-1|=0.1304, violation_fraction=0.04650, descriptor_lip=1.7133 (covers empirical), strict_1Lipschitz=BLEND-BOUNDED | CPU/standalone dense-surface validation (Lipschitz-constrained normal-aware per-LOD students + conservative 1-Lipschitz root + internal/leaf value+normal-gradient+1-Lipschitz hinge refit, linear octree blending, damped residuals and conservative audited descriptor lip) | measured thresholds SATISFIED
- `neural_lod_mimic_lipschitz_interp` threshold report: geometry: surface max=0.00748 (limit 0.02500), rms=0.00155, sdf rms=0.00399 | normal: mean=10.36 deg (limit 35.00) | topology: components ref=2 comp=2, IoU=0.9983, thinRecall=0.9688 | Lipschitz: grad max=2.0583, p99=1.5888, mean|grad-1|=0.1110, violation_fraction=0.19600, descriptor_lip=2.6315 (covers empirical), strict_1Lipschitz=BLEND-BOUNDED | CPU/standalone dense-surface validation (interpolation-aware Lipschitz-constrained normal-aware per-LOD students + coupled adjacent-LOD blend loss + interpolation-optimized LOD cutoffs [0, 2, 3, 4, 5, 6] + conservative 1-Lipschitz root + multi-pass endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refit, smoothstep C1 octree blending and conservative audited descriptor lip covering interpolated fields) | measured thresholds SATISFIED | Interpolation: mean surface RMS=0.009104->0.006525 (28.3% lower; vs previous Lipschitz NLM 0.011917->0.006525, 45.2% lower), mean SDF RMS=0.016004->0.010589 (33.8% lower), interpolated grad max=2.3614, p99=1.5624, descriptor_lip=2.6315 covers endpoints+interpolations (finest endpoint grad max=2.0583)
- `neural_evolutionary_lod_mimic` threshold report: geometry: surface max=0.00989 (limit 0.02500), rms=0.00124, sdf rms=0.00464 | normal: mean=9.67 deg (limit 35.00) | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=0.9583 | Lipschitz: grad max=3.9879, p99=2.1335, mean|grad-1|=0.1495, violation_fraction=0.18700, descriptor_lip=6.8820 (covers empirical), strict_1Lipschitz=BLEND-BOUNDED | CPU/standalone dense-surface validation (neural-evolutionary hierarchy warm start + all NLM techniques: NLM multi-ellipsoid root distillation over the evolved octree, normal-aware 1-Lipschitz/eikonal per-LOD students, coupled adjacent-LOD blend loss, LOD cutoffs [0, 1, 2, 3, 4, 5], conservative root projection, 6-pass endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refit, smoothstep C1 octree blending and conservative audited descriptor lip covering endpoints and interpolated fields) | measured thresholds SATISFIED | Interpolation: mean surface RMS=0.094379->0.009563 (89.9% lower; vs evolved baseline 0.025506->0.009563, 62.5% lower), mean SDF RMS=0.105135->0.022883 (78.2% lower; vs evolved baseline 0.029240->0.022883, 21.7% lower), interpolated grad max=5.5961, p99=2.0795, descriptor_lip=6.8820 covers endpoints+interpolations (endpoint blended max=6.6816 at LOD 2, finest endpoint grad max=3.9879)
- `neural_evolutionary_mixed_lod_mimic` threshold report: geometry: surface max=0.00813 (limit 0.02500), rms=0.00144, sdf rms=0.00344 | normal: mean=12.94 deg (limit 35.00) | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=0.9688 | Lipschitz: grad max=4.0588, p99=1.7742, mean|grad-1|=0.1197, violation_fraction=0.16800, descriptor_lip=4.1806 (covers empirical), strict_1Lipschitz=BLEND-BOUNDED | CPU/standalone dense-surface validation (neural-evolutionary hierarchy warm start + all NLM techniques with a mixed-shape LOD-0 root: 17 primitives using all nine basic SDF shape types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with optimized non-uniform scales and quaternion rotations, normal-aware 1-Lipschitz/eikonal per-LOD students, coupled adjacent-LOD blend loss, LOD cutoffs [0, 1, 2, 3, 4, 5], conservative root projection, 6-pass endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refit, smoothstep C1 octree blending and conservative audited descriptor lip covering endpoints and interpolated fields) | measured thresholds SATISFIED | Interpolation: mean surface RMS=0.091667->0.007069 (92.3% lower; vs evolved baseline 0.025506->0.007069, 72.3% lower), mean SDF RMS=0.095762->0.011358 (88.1% lower; vs evolved baseline 0.029240->0.011358, 61.2% lower), interpolated grad max=4.0588, p99=1.6016, descriptor_lip=4.1806 covers endpoints+interpolations (endpoint blended max=4.0588 at LOD 4/5, finest endpoint grad max=4.0588)
- `neural_evolutionary_skeleton_lod_mimic` threshold report: geometry: surface max=0.00776 (limit 0.02500), rms=0.00132, sdf rms=0.00376 | normal: mean=10.08 deg (limit 35.00) | topology: components ref=2 comp=2, IoU=0.9983, thinRecall=0.9583 | Lipschitz: grad max=3.2070, p99=1.9685, mean|grad-1|=0.1245, violation_fraction=0.16700, descriptor_lip=3.6118 (covers empirical), strict_1Lipschitz=BLEND-BOUNDED | CPU/standalone dense-surface validation (neural-evolutionary hierarchy warm start + all NLM techniques with a rabbit-skeleton-anchored mixed-shape LOD-0 root: 25 shapes placed around a detailed 69-joint/68-bone rabbit skeleton (19-vertebra vertebral column, 5 rib pairs, head, ears, forelimbs, hindlimbs and tail with stored pose rotations for the head and arms/legs); all nine basic SDF shape types with optimized non-uniform scales and quaternion rotations within bounded bone-anchor offsets; normal-aware 1-Lipschitz/eikonal per-LOD students, coupled adjacent-LOD blend loss, LOD cutoffs [0, 1, 2, 3, 4, 5], conservative root projection, 6-pass endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refit, smoothstep C1 octree blending and conservative audited descriptor lip covering endpoints and interpolated fields; skeleton JSON + overlay serialized for render/video visualization) | measured thresholds SATISFIED | Interpolation: mean surface RMS=0.090009->0.007101 (92.1% lower; vs evolved baseline 0.025506->0.007101, 72.2% lower), mean SDF RMS=0.093140->0.010683 (88.5% lower; vs evolved baseline 0.029240->0.010683, 63.5% lower), interpolated grad max=3.2070, p99=1.7011, descriptor_lip=3.6118 covers endpoints+interpolations (endpoint blended max=3.5066 at LOD 3, finest endpoint grad max=3.2070)

## 3. Rendering performance (640x480, camera distance 2.2, primary rays only)

| Algorithm | Finest LOD hit rate | Avg march steps | Avg correction/model evaluations | Avg traversal steps | Fallback hit frac | Est. traffic (MB/frame) | Est. evaluator bandwidth (GB/s) | Ray time finest (ms) | Total GPU pass finest (ms) | Auto-LOD avg (480x360, 1 px) | Auto ray time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 4.38 | 5.32 | 5.33 | 0.00 | 3.13 |
| `uniform16` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 3.89 | 6.00 | 6.01 | 0.00 | 3.28 |
| `deflate16` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 4.36 | 5.35 | 5.36 | 0.00 | 2.90 |
| `narrowband` | 14.5% | 3.94 | 0.00 | 1.62 | 0.000 | 22.82 | 3.81 | 6.28 | 6.28 | 0.00 | 4.02 |
| `wavelet` | 14.6% | 3.77 | 0.00 | 1.59 | 0.000 | 22.34 | 0.59 | 39.76 | 39.76 | 4.00 | 25.76 |
| `recursive` | 14.5% | 4.52 | 14.18 | 16.15 | 0.000 | 407.34 | 4.58 | 93.24 | 93.38 | 3.24 | 61.48 |
| `self_optimizing` | 14.5% | 8.36 | 33.66 | 38.13 | 1.000 | 1032.70 | 5.36 | 202.19 | 202.33 | 3.25 | 134.29 |
| `symbol` | 14.2% | 17.18 | 15.70 | 61.20 | 1.000 | 1334.32 | 5.85 | 239.18 | 239.21 | 1.83 | 166.31 |
| `analytical` | 15.0% | 4.10 | 0.00 | 1.75 | 0.000 | 24.56 | 1.03 | 25.02 | 25.04 | 0.00 | 14.95 |
| `hybrid` | 14.5% | 3.80 | 8.74 | 10.29 | 0.000 | 226.69 | 8.26 | 28.78 | 29.26 | 3.09 | 13.93 |
| `predictive` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 2.14 | 10.89 | 10.90 | 1.00 | 6.87 |
| `block_transform` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.23 | 1.65 | 14.16 | 14.18 | 2.00 | 6.95 |
| `gpu_texture` | 14.6% | 3.74 | 0.00 | 1.58 | 0.000 | 22.25 | 1.34 | 17.40 | 17.42 | 0.00 | 9.37 |
| `lifting_wavelet` | 14.6% | 3.76 | 0.00 | 1.58 | 0.000 | 22.27 | 1.62 | 14.44 | 14.45 | 2.00 | 9.69 |
| `tensor_train` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.24 | 1.71 | 13.68 | 13.69 | 1.00 | 7.13 |
| `adaptive` | 14.3% | 18.79 | 14.63 | 59.50 | 1.000 | 973.96 | 7.60 | 134.37 | 134.42 | 3.18 | 83.24 |
| `neural_evolutionary` | 14.6% | 36.11 | 36.78 | 148.51 | 1.000 | 4287.43 | 7.27 | 618.76 | 618.78 | 4.28 | 417.57 |
| `neural_lod_mimic` | 14.5% | 31.29 | 31.37 | 118.52 | 1.000 | 3541.15 | 5.76 | 644.73 | 644.75 | 3.55 | 433.91 |
| `neural_lod_mimic_normal` | 14.5% | 31.37 | 31.45 | 118.80 | 1.000 | 3549.91 | 5.68 | 655.23 | 655.24 | 3.55 | 444.90 |
| `neural_lod_mimic_lipschitz` | 14.3% | 14.62 | 40.81 | 111.51 | 1.000 | 4006.67 | 6.05 | 693.97 | 693.98 | 3.55 | 459.27 |
| `neural_lod_mimic_lipschitz_interp` | 14.5% | 20.19 | 54.00 | 149.43 | 1.000 | 5328.11 | 5.91 | 944.73 | 944.75 | 3.43 | 628.06 |
| `neural_evolutionary_lod_mimic` | 14.6% | 39.71 | 58.75 | 203.96 | 1.000 | 6383.36 | 3.44 | 1947.22 | 1947.24 | 4.28 | 1299.68 |
| `neural_evolutionary_mixed_lod_mimic` | 14.6% | 26.23 | 41.17 | 143.47 | 1.000 | 4483.68 | 1.66 | 2828.75 | 2828.77 | 4.28 | 1889.59 |
| `neural_evolutionary_skeleton_lod_mimic` | 14.6% | 23.02 | 36.42 | 127.07 | 1.000 | 3971.52 | 1.15 | 3629.60 | 3629.62 | 4.28 | 2450.73 |

*GPU times are hardware timestamp measurements averaged over 5-frame batches after warm-up, taking the best of three batches to suppress transient shared-machine load; run-to-run variation remains possible under sustained external load. Correction/model evaluations count active residual cells (hybrid) or active non-root recursive models; traversal steps count visited tree nodes per pixel. Traffic/bandwidth are estimates from decisions × runtime node/record sizes (caches ignored) and are reported to compare relative access volume, not as a hardware-counter measurement. All eight neural FLDD type-14 codecs (neural_evolutionary, neural_lod_mimic, neural_lod_mimic_normal, neural_lod_mimic_lipschitz, neural_lod_mimic_lipschitz_interp, neural_evolutionary_lod_mimic, neural_evolutionary_mixed_lod_mimic, neural_evolutionary_skeleton_lod_mimic) were re-profiled with the full raymarch pipeline on the RADV device (best of three 5-frame GPU-timestamp batches after warm-up) using the extended type-14 convergence budgets (1024 primary / up to 256 secondary iterations); their validation rows use the deterministic standalone CPU/dense-surface evaluator where recorded.*


## 3b. Glass material rendering experiment (8 reflection + 8 refraction steps)

All 24 algorithm variants were rendered at their finest LOD with material `glass`, photosphere sky, reflection steps 8, refraction steps 8 and sampling effort 2 (640x480, camera distance 2.2; best of three 5-frame GPU-timestamp batches after warm-up, except the rabbit-skeleton codec measured as best of three exact two-band tiled renders as detailed below). Images are in `docs/report/figures/algorithms/<name>_glass.png`; the web showcase switches between Basic material and Glass 8+8.

| Algorithm | Basic ms | Glass 8+8 ms | Ratio | Refl rays | Refl steps | Trans rays | Trans steps | Trans fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 5.32 | 23.63 | 4.44x | 47407 | 389563 | 44663 | 2565889 | 11879 |
| `uniform16` | 6.00 | 18.28 | 3.04x | 47404 | 389561 | 44663 | 2565761 | 11878 |
| `deflate16` | 5.35 | 18.02 | 3.37x | 47404 | 389561 | 44663 | 2565761 | 11878 |
| `narrowband` | 6.28 | 24.79 | 3.95x | 47415 | 401600 | 44663 | 2584464 | 11911 |
| `wavelet` | 39.76 | 130.64 | 3.29x | 47701 | 392671 | 44744 | 2574828 | 11945 |
| `recursive` | 93.24 | 391.27 | 4.20x | 58417 | 412031 | 44686 | 1924306 | 11488 |
| `self_optimizing` | 202.19 | 595.82 | 2.95x | 59609 | 673736 | 44574 | 2502985 | 12347 |
| `symbol` | 239.18 | 404.02 | 1.69x | 44680 | 1089491 | 43516 | 3571785 | 10525 |
| `analytical` | 25.02 | 53.66 | 2.14x | 51821 | 416630 | 46061 | 2833185 | 13877 |
| `hybrid` | 28.78 | 98.09 | 3.41x | 48502 | 378139 | 44542 | 2346498 | 11891 |
| `predictive` | 10.89 | 19.96 | 1.83x | 47418 | 389600 | 44664 | 2565978 | 11881 |
| `block_transform` | 14.16 | 19.44 | 1.37x | 47445 | 389078 | 44635 | 2561392 | 11878 |
| `gpu_texture` | 17.40 | 34.54 | 1.99x | 47629 | 390571 | 44780 | 2561925 | 12055 |
| `lifting_wavelet` | 14.44 | 23.56 | 1.63x | 47376 | 389709 | 44710 | 2558387 | 11916 |
| `tensor_train` | 13.68 | 22.98 | 1.68x | 47453 | 388659 | 44645 | 2563979 | 11895 |
| `adaptive` | 134.37 | 232.69 | 1.73x | 45455 | 1229388 | 43953 | 3600389 | 11274 |
| `neural_evolutionary` | 618.76 | 1636.48 | 2.64x | 80453 | 1964624 | 44762 | 5882981 | 15140 |
| `neural_lod_mimic` | 644.73 | 2049.63 | 3.18x | 70059 | 2270759 | 44684 | 6527486 | 10806 |
| `neural_lod_mimic_normal` | 655.23 | 2064.60 | 3.15x | 71522 | 2319333 | 44670 | 6503053 | 11417 |
| `neural_lod_mimic_lipschitz` | 693.97 | 3122.59 | 4.50x | 45886 | 1087895 | 43851 | 5591488 | 6271 |
| `neural_lod_mimic_lipschitz_interp` | 944.73 | 3776.49 | 4.00x | 48991 | 1530918 | 44684 | 6182205 | 7752 |
| `neural_evolutionary_lod_mimic` | 1947.22 | 5520.04 | 2.83x | 53875 | 2933075 | 44724 | 7576680 | 8767 |
| `neural_evolutionary_mixed_lod_mimic` | 2828.75 | 9878.38 | 3.49x | 49141 | 1817568 | 44790 | 6893290 | 8144 |
| `neural_evolutionary_skeleton_lod_mimic` | 3629.60 | 13858.14 | 3.82x | 47959 | 1521973 | 44785 | 6691793 | 8698 |

*Glass profiling used the full raymarch pipeline with traced Fresnel reflection/refraction, multi-step interior traversal, absorption, shadows and procedural material detail; see `assets/algorithms/comparison.json` (`glassExperiment` and per-algorithm `glass`). For `neural_evolutionary_skeleton_lod_mimic`, the ~13.86 s full glass frame exceeds the RADV ~10 s per-submission watchdog, so its 13858.14 ms value is the best of three deterministic two-band renders (`--tile-bands 2`, 13858.14, 13864.52 and 13868.20 ms summed band GPU timestamps) using exact off-axis frustum projection, with counters combined across the two 240-row bands; all other algorithms use the standard best-of-three 5-frame batch protocol.*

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
| `predictive` | 0 | 0.000681 | 0.007760 | 6.18 | 0.048 | 0.9973 | 0.997 |
| `predictive` | 1 | 0.000300 | 0.004590 | 4.47 | 0.018 | 0.9999 | 1.000 |
| `block_transform` | 0 | 0.001764 | 0.014185 | 11.91 | 0.135 | 0.9851 | 0.978 |
| `block_transform` | 1 | 0.000661 | 0.005341 | 6.70 | 0.048 | 0.9956 | 0.994 |
| `block_transform` | 2 | 0.000526 | 0.005066 | 6.08 | 0.038 | 0.9964 | 0.996 |
| `gpu_texture` | 0 | 0.000740 | 0.004749 | 9.27 | 0.087 | 0.9942 | 0.994 |
| `lifting_wavelet` | 0 | 0.003090 | 0.022349 | 15.74 | 0.139 | 0.9733 | 0.972 |
| `lifting_wavelet` | 1 | 0.000913 | 0.006649 | 7.80 | 0.052 | 0.9926 | 0.994 |
| `lifting_wavelet` | 2 | 0.000670 | 0.005465 | 6.78 | 0.041 | 0.9955 | 0.996 |
| `tensor_train` | 0 | 0.004590 | 0.026985 | 15.81 | 0.201 | 0.9661 | 0.949 |
| `tensor_train` | 1 | 0.000430 | 0.005133 | 5.44 | 0.027 | 0.9984 | 0.999 |
| `adaptive` | 0 | 0.031499 | 0.131336 | 42.39 | 0.040 | 0.6843 | 0.568 |
| `adaptive` | 1 | 0.013576 | 0.052984 | 22.05 | 0.175 | 0.8752 | 0.745 |
| `adaptive` | 2 | 0.004360 | 0.022191 | 13.48 | 0.093 | 0.9577 | 0.920 |
| `adaptive` | 3 | 0.001564 | 0.009925 | 8.62 | 0.063 | 0.9823 | 0.969 |
| `adaptive` | 4 | 0.001116 | 0.005866 | 7.56 | 0.052 | 0.9898 | 0.983 |
| `neural_evolutionary` | 0 | 0.103794 | 0.345392 | 58.41 | 0.065 | 0.3232 | 0.517 |
| `neural_evolutionary` | 1 | 0.061179 | 0.345392 | 56.04 | 0.316 | 0.4311 | 0.669 |
| `neural_evolutionary` | 2 | 0.010099 | 0.122124 | 34.37 | 0.370 | 0.8181 | 0.808 |
| `neural_evolutionary` | 3 | 0.004349 | 0.071458 | 18.24 | 0.255 | 0.9546 | 0.949 |
| `neural_evolutionary` | 4 | 0.001863 | 0.035653 | 11.40 | 0.131 | 0.9892 | 0.990 |
| `neural_evolutionary` | 5 | 0.001121 | 0.009030 | 9.45 | 0.088 | 0.9910 | 0.992 |
| `neural_lod_mimic` | 0 | 0.025758 | 0.098580 | 33.71 | 0.104 | 0.8439 | 0.510 |
| `neural_lod_mimic` | 1 | 0.025210 | 0.098580 | 32.92 | 0.126 | 0.8405 | 0.500 |
| `neural_lod_mimic` | 2 | 0.012021 | 0.063666 | 29.27 | 0.248 | 0.9120 | 0.677 |
| `neural_lod_mimic` | 3 | 0.002273 | 0.016493 | 15.97 | 0.155 | 0.9950 | 0.938 |
| `neural_lod_mimic` | 4 | 0.001717 | 0.008157 | 11.17 | 0.095 | 0.9983 | 0.969 |
| `neural_lod_mimic` | 5 | 0.001700 | 0.007521 | 11.40 | 0.095 | 0.9983 | 0.969 |
| `neural_lod_mimic_normal` | 0 | 0.025758 | 0.098580 | 33.71 | 0.104 | 0.8439 | 0.510 |
| `neural_lod_mimic_normal` | 1 | 0.025210 | 0.098580 | 32.92 | 0.126 | 0.8405 | 0.500 |
| `neural_lod_mimic_normal` | 2 | 0.012021 | 0.063666 | 29.27 | 0.248 | 0.9120 | 0.677 |
| `neural_lod_mimic_normal` | 3 | 0.002140 | 0.016493 | 15.02 | 0.149 | 0.9967 | 0.958 |
| `neural_lod_mimic_normal` | 4 | 0.001496 | 0.008157 | 8.98 | 0.080 | 1.0000 | 0.990 |
| `neural_lod_mimic_normal` | 5 | 0.001477 | 0.006808 | 9.63 | 0.081 | 1.0000 | 0.990 |
| `neural_lod_mimic_lipschitz` | 0 | 0.020528 | 0.062614 | 34.40 | 0.311 | 0.8488 | 0.510 |
| `neural_lod_mimic_lipschitz` | 1 | 0.020440 | 0.062614 | 34.12 | 0.287 | 0.8505 | 0.521 |
| `neural_lod_mimic_lipschitz` | 2 | 0.013219 | 0.044979 | 28.40 | 0.215 | 0.8953 | 0.583 |
| `neural_lod_mimic_lipschitz` | 3 | 0.005032 | 0.017592 | 13.95 | 0.139 | 0.9834 | 0.813 |
| `neural_lod_mimic_lipschitz` | 4 | 0.004780 | 0.016999 | 12.73 | 0.130 | 0.9884 | 0.854 |
| `neural_lod_mimic_lipschitz` | 5 | 0.004779 | 0.017240 | 12.70 | 0.130 | 0.9884 | 0.854 |
| `neural_lod_mimic_lipschitz_interp` | 0 | 0.020528 | 0.062614 | 34.40 | 0.311 | 0.8488 | 0.510 |
| `neural_lod_mimic_lipschitz_interp` | 1 | 0.011090 | 0.045118 | 25.43 | 0.210 | 0.9086 | 0.656 |
| `neural_lod_mimic_lipschitz_interp` | 2 | 0.004110 | 0.020338 | 16.59 | 0.145 | 0.9651 | 0.823 |
| `neural_lod_mimic_lipschitz_interp` | 3 | 0.002047 | 0.016108 | 12.27 | 0.120 | 0.9950 | 0.927 |
| `neural_lod_mimic_lipschitz_interp` | 4 | 0.001544 | 0.007482 | 10.38 | 0.111 | 0.9983 | 0.958 |
| `neural_lod_mimic_lipschitz_interp` | 5 | 0.001547 | 0.007482 | 10.36 | 0.111 | 0.9983 | 0.969 |
| `neural_evolutionary_lod_mimic` | 0 | 0.017003 | 0.061877 | 42.54 | 0.404 | 0.8289 | 0.479 |
| `neural_evolutionary_lod_mimic` | 1 | 0.015748 | 0.065607 | 39.35 | 0.315 | 0.8272 | 0.479 |
| `neural_evolutionary_lod_mimic` | 2 | 0.009016 | 0.038635 | 32.01 | 0.316 | 0.8920 | 0.615 |
| `neural_evolutionary_lod_mimic` | 3 | 0.003943 | 0.018126 | 22.42 | 0.226 | 0.9651 | 0.833 |
| `neural_evolutionary_lod_mimic` | 4 | 0.001921 | 0.021090 | 13.46 | 0.162 | 0.9934 | 0.917 |
| `neural_evolutionary_lod_mimic` | 5 | 0.001244 | 0.009887 | 9.67 | 0.150 | 1.0000 | 0.958 |
| `neural_evolutionary_mixed_lod_mimic` | 0 | 0.010257 | 0.040160 | 23.84 | 0.207 | 0.9203 | 0.688 |
| `neural_evolutionary_mixed_lod_mimic` | 1 | 0.010499 | 0.039993 | 23.90 | 0.168 | 0.9103 | 0.667 |
| `neural_evolutionary_mixed_lod_mimic` | 2 | 0.007876 | 0.038690 | 23.07 | 0.165 | 0.9369 | 0.781 |
| `neural_evolutionary_mixed_lod_mimic` | 3 | 0.004200 | 0.020610 | 22.44 | 0.155 | 0.9751 | 0.875 |
| `neural_evolutionary_mixed_lod_mimic` | 4 | 0.002050 | 0.018878 | 16.94 | 0.123 | 0.9934 | 0.927 |
| `neural_evolutionary_mixed_lod_mimic` | 5 | 0.001441 | 0.008127 | 12.94 | 0.120 | 1.0000 | 0.969 |
| `neural_evolutionary_skeleton_lod_mimic` | 0 | 0.010341 | 0.042944 | 22.64 | 0.171 | 0.9186 | 0.656 |
| `neural_evolutionary_skeleton_lod_mimic` | 1 | 0.009794 | 0.043815 | 22.84 | 0.148 | 0.9219 | 0.646 |
| `neural_evolutionary_skeleton_lod_mimic` | 2 | 0.007477 | 0.036469 | 21.33 | 0.161 | 0.9402 | 0.719 |
| `neural_evolutionary_skeleton_lod_mimic` | 3 | 0.004152 | 0.025180 | 19.08 | 0.152 | 0.9801 | 0.885 |
| `neural_evolutionary_skeleton_lod_mimic` | 4 | 0.001917 | 0.017316 | 13.95 | 0.132 | 0.9934 | 0.917 |
| `neural_evolutionary_skeleton_lod_mimic` | 5 | 0.001323 | 0.007760 | 10.08 | 0.124 | 0.9983 | 0.958 |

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
| `predictive` | 1.15x measured surface max / volume max | 0.00528 | 0.00077 | 1/0 | 0 | yes | empirical leaf max 0.00459 near / 0.00077 far |
| `block_transform` | 1.15x measured surface max / volume max | 0.00583 | 0.00657 | 1/0 | 0 | yes | empirical leaf max 0.00507 near / 0.00657 far |
| `gpu_texture` | 1.15x measured surface max / volume max | 0.00546 | 0.00488 | 1/0 | 0 | single LOD | empirical leaf max 0.00475 near / 0.00488 far |
| `lifting_wavelet` | 1.15x measured surface max / volume max | 0.00628 | 0.00939 | 1/0 | 0 | yes | empirical leaf max 0.00546 near / 0.00939 far |
| `tensor_train` | 1.15x measured surface max / volume max | 0.00590 | 0.01563 | 1/0 | 0 | yes | empirical leaf max 0.00513 near / 0.01563 far |
| `adaptive` | Lipschitz+covering certified / mixed codecs (adaptive) | 0.19529 | 0.20213 | 1039/4611 | 3069 | yes | empirical leaf max 0.00499 near / 0.00606 far |
| `neural_evolutionary` | neural-evolutionary empirical/conservative local bounds | 0.05076 | 0.05936 | 1180/1271 | 0 | no/untested | empirical leaf max 0.05076 near / 0.05936 far |
| `neural_lod_mimic` | neural-LOD-mimic empirical/conservative local bounds | 0.02912 | 0.06954 | 1376/417 | 0 | no/untested | empirical leaf max 0.02912 near / 0.06954 far |
| `neural_lod_mimic_normal` | neural-LOD-mimic-normal empirical/conservative local bounds | 0.02912 | 0.06954 | 1376/417 | 0 | no/untested | empirical leaf max 0.02912 near / 0.06954 far |
| `neural_lod_mimic_lipschitz` | neural-LOD-mimic-lipschitz 1-Lipschitz-constrained analytical hierarchy with conservative descriptor bound | 0.02912 | 0.06954 | 1376/417 | 0 | no/untested | empirical leaf max 0.02912 near / 0.06954 far; descriptor lip 1.7133 covers blended gradient audit (finest max 1.3553, LOD2 max 1.6634) |
| `neural_lod_mimic_lipschitz_interp` | neural-LOD-mimic-lipschitz-interp 1-Lipschitz-constrained interpolation-aware analytical hierarchy with conservative descriptor bound | 0.02912 | 0.06954 | 1376/417 | 0 | no/untested | empirical leaf max 0.02912 near / 0.06954 far; descriptor lip 2.6315 covers endpoint+interpolated gradient audit (endpoint max 2.5549 at LOD 1, finest 2.0583; interpolated max 2.3614) |
| `neural_evolutionary_lod_mimic` | neural-evolutionary-lod-mimic 1-Lipschitz-constrained all-NLM-techniques analytical hierarchy with conservative descriptor bound | 0.03754 | 0.04391 | 1479/1321 | 0 | no/untested | empirical leaf max 0.03754 near / 0.04391 far; descriptor lip 6.8820 covers endpoint+interpolated gradient audit (endpoint max 6.6816 at LOD 2, finest 3.9879; interpolated max 5.5961) |
| `neural_evolutionary_mixed_lod_mimic` | neural-evolutionary-mixed-lod-mimic 1-Lipschitz-constrained all-NLM-techniques mixed-shape analytical hierarchy with conservative descriptor bound | 0.03754 | 0.04391 | 1479/1321 | 0 | no/untested | empirical leaf max 0.03754 near / 0.04391 far; descriptor lip 4.1806 covers endpoint+interpolated gradient audit (endpoint max 4.0588 at LOD 4/5, finest 4.0588; interpolated max 4.0588, p99 1.6016) |
| `neural_evolutionary_skeleton_lod_mimic` | neural-evolutionary-skeleton-lod-mimic 1-Lipschitz-constrained all-NLM-techniques rabbit-skeleton-anchored analytical hierarchy with conservative descriptor bound | 0.03754 | 0.04391 | 1180/1271 | 0 | no/untested | empirical leaf max 0.03754 near / 0.04391 far; descriptor lip 3.6118 covers endpoint+interpolated gradient audit (endpoint max 3.5066 at LOD 3, finest 3.2070; interpolated max 3.2070, p99 1.7011) |

## 4c. Auto-LOD sensitivity across resolution, distance and target error

| Algorithm | Resolution | Distance | Target px | Avg selected LOD | Hit rate | Avg steps | Ray time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `none` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 3.25 |
| `none` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 2.77 |
| `none` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 10.40 |
| `none` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 8.73 |
| `uniform16` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 3.85 |
| `uniform16` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 3.07 |
| `uniform16` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 10.33 |
| `uniform16` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 7.21 |
| `deflate16` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 4.05 |
| `deflate16` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 3.21 |
| `deflate16` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 10.63 |
| `deflate16` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 7.65 |
| `narrowband` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 6.0 | 4.58 |
| `narrowband` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.8 | 3.21 |
| `narrowband` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 6.0 | 12.07 |
| `narrowband` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.8 | 8.51 |
| `wavelet` | 480x360 | 1.8 | 1.0 | 4.00 | 22.0% | 5.8 | 34.24 |
| `wavelet` | 480x360 | 3.2 | 2.5 | 3.00 | 6.9% | 1.6 | 11.58 |
| `wavelet` | 800x600 | 1.8 | 1.0 | 4.00 | 22.0% | 5.8 | 77.48 |
| `wavelet` | 800x600 | 3.2 | 2.5 | 4.00 | 6.8% | 1.7 | 33.15 |
| `recursive` | 480x360 | 1.8 | 1.0 | 3.48 | 22.0% | 6.9 | 85.28 |
| `recursive` | 480x360 | 3.2 | 2.5 | 2.70 | 6.8% | 2.1 | 32.55 |
| `recursive` | 800x600 | 1.8 | 1.0 | 3.82 | 22.0% | 6.9 | 178.31 |
| `recursive` | 800x600 | 3.2 | 2.5 | 2.90 | 6.8% | 2.1 | 70.65 |
| `self_optimizing` | 480x360 | 1.8 | 1.0 | 3.49 | 21.9% | 12.8 | 199.28 |
| `self_optimizing` | 480x360 | 3.2 | 2.5 | 2.71 | 6.7% | 4.7 | 110.54 |
| `self_optimizing` | 800x600 | 1.8 | 1.0 | 3.69 | 21.9% | 12.8 | 410.60 |
| `self_optimizing` | 800x600 | 3.2 | 2.5 | 2.89 | 6.8% | 4.4 | 225.24 |
| `symbol` | 480x360 | 1.8 | 1.0 | 2.15 | 21.3% | 26.5 | 225.53 |
| `symbol` | 480x360 | 3.2 | 2.5 | 1.00 | 6.2% | 9.5 | 119.59 |
| `symbol` | 800x600 | 1.8 | 1.0 | 2.81 | 21.4% | 26.2 | 449.80 |
| `symbol` | 800x600 | 3.2 | 2.5 | 1.16 | 6.3% | 9.4 | 229.28 |
| `analytical` | 480x360 | 1.8 | 1.0 | 0.00 | 22.5% | 6.3 | 30.18 |
| `analytical` | 480x360 | 3.2 | 2.5 | 0.00 | 7.1% | 1.9 | 21.32 |
| `analytical` | 800x600 | 1.8 | 1.0 | 0.00 | 22.5% | 6.3 | 63.56 |
| `analytical` | 800x600 | 3.2 | 2.5 | 0.00 | 7.1% | 1.9 | 38.95 |
| `hybrid` | 480x360 | 1.8 | 1.0 | 3.24 | 21.9% | 5.8 | 25.35 |
| `hybrid` | 480x360 | 3.2 | 2.5 | 1.75 | 6.7% | 1.7 | 21.20 |
| `hybrid` | 800x600 | 1.8 | 1.0 | 3.56 | 21.9% | 5.8 | 75.13 |
| `hybrid` | 800x600 | 3.2 | 2.5 | 2.36 | 6.8% | 1.7 | 48.05 |
| `predictive` | 480x360 | 1.8 | 1.0 | 1.00 | 22.0% | 5.8 | 12.58 |
| `predictive` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 20.62 |
| `predictive` | 800x600 | 1.8 | 1.0 | 1.00 | 22.0% | 5.8 | 22.83 |
| `predictive` | 800x600 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 27.78 |
| `block_transform` | 480x360 | 1.8 | 1.0 | 2.00 | 22.0% | 5.8 | 9.79 |
| `block_transform` | 480x360 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 14.16 |
| `block_transform` | 800x600 | 1.8 | 1.0 | 2.00 | 22.0% | 5.8 | 36.93 |
| `block_transform` | 800x600 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 36.68 |
| `gpu_texture` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.7 | 16.31 |
| `gpu_texture` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 12.53 |
| `gpu_texture` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.7 | 51.16 |
| `gpu_texture` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 34.53 |
| `lifting_wavelet` | 480x360 | 1.8 | 1.0 | 2.00 | 22.0% | 5.8 | 22.89 |
| `lifting_wavelet` | 480x360 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 11.01 |
| `lifting_wavelet` | 800x600 | 1.8 | 1.0 | 2.00 | 22.0% | 5.8 | 38.31 |
| `lifting_wavelet` | 800x600 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 31.49 |
| `tensor_train` | 480x360 | 1.8 | 1.0 | 1.00 | 22.0% | 5.8 | 16.21 |
| `tensor_train` | 480x360 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 12.72 |
| `tensor_train` | 800x600 | 1.8 | 1.0 | 1.00 | 22.0% | 5.8 | 29.07 |
| `tensor_train` | 800x600 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 35.51 |
| `adaptive` | 480x360 | 1.8 | 1.0 | 3.43 | 21.6% | 28.6 | 137.96 |
| `adaptive` | 480x360 | 3.2 | 2.5 | 1.83 | 6.4% | 9.5 | 51.41 |
| `adaptive` | 800x600 | 1.8 | 1.0 | 3.71 | 21.6% | 28.5 | 301.37 |
| `adaptive` | 800x600 | 3.2 | 2.5 | 2.38 | 6.5% | 9.2 | 136.19 |
| `neural_evolutionary` | 480x360 | 1.8 | 1.0 | 4.28 | 22.0% | 55.3 | 561.28 |
| `neural_evolutionary` | 480x360 | 3.2 | 2.5 | 3.53 | 6.8% | 18.2 | 212.24 |
| `neural_evolutionary` | 800x600 | 1.8 | 1.0 | 4.28 | 22.0% | 55.3 | 1079.07 |
| `neural_evolutionary` | 800x600 | 3.2 | 2.5 | 3.96 | 6.8% | 17.3 | 450.38 |
| `neural_lod_mimic` | 480x360 | 1.8 | 1.0 | 3.55 | 14.5% | 31.3 | 433.91 |
| `neural_lod_mimic` | 640x480 | 1.8 | 1.0 | 3.55 | 14.5% | 31.3 | 644.52 |
| `neural_lod_mimic_normal` | 480x360 | 1.8 | 1.0 | 3.55 | 14.5% | 31.4 | 444.90 |
| `neural_lod_mimic_normal` | 640x480 | 1.8 | 1.0 | 3.55 | 14.5% | 31.4 | 656.20 |
| `neural_lod_mimic_lipschitz` | 480x360 | 1.8 | 1.0 | 3.55 | 14.3% | 14.6 | 459.27 |
| `neural_lod_mimic_lipschitz` | 640x480 | 1.8 | 1.0 | 3.55 | 14.3% | 14.6 | 694.18 |
| `neural_lod_mimic_lipschitz_interp` | 480x360 | 1.8 | 1.0 | 3.55 | 14.5% | 16.8 | 533.32 |
| `neural_lod_mimic_lipschitz_interp` | 640x480 | 1.8 | 1.0 | 3.55 | 14.5% | 16.8 | 802.72 |
| `neural_evolutionary_lod_mimic` | 480x360 | 1.8 | 1.0 | 4.28 | 14.6% | 39.7 | 1299.68 |
| `neural_evolutionary_lod_mimic` | 640x480 | 1.8 | 1.0 | 4.28 | 14.6% | 39.7 | 1945.74 |
| `neural_evolutionary_mixed_lod_mimic` | 480x360 | 1.8 | 1.0 | 4.28 | 14.6% | 26.2 | 1889.59 |
| `neural_evolutionary_mixed_lod_mimic` | 640x480 | 1.8 | 1.0 | 4.28 | 14.6% | 26.2 | 2828.04 |
| `neural_evolutionary_skeleton_lod_mimic` | 480x360 | 1.8 | 1.0 | 4.28 | 14.6% | 23.0 | 2450.73 |
| `neural_evolutionary_skeleton_lod_mimic` | 640x480 | 1.8 | 1.0 | 4.28 | 14.6% | 23.0 | 3631.46 |

*The `neural_lod_mimic`, `neural_lod_mimic_normal`, `neural_lod_mimic_lipschitz`, `neural_lod_mimic_lipschitz_interp`, `neural_evolutionary_lod_mimic`, `neural_evolutionary_mixed_lod_mimic` and `neural_evolutionary_skeleton_lod_mimic` sensitivity rows report measured 480x360 and 640x480 auto-LOD renders at the default camera distance and 1.0 px target.*

## 5. Observations

- `none` is the uncompressed dense FP32 SDF grid (trilinear interpolation). It defines the accuracy baseline and costs 8192.1 KB of field storage (ratio 1.00x vs itself).
- `analytical` is a purely procedural primitive expression graph (a few KB) with no residual data; it is very small but fails the geometry/normal thresholds on the complex bunny mesh, demonstrating the need for residual/correction data.
- `uniform16` halves the dense grid to FP16 with negligible accuracy change; `deflate16` adds entropy coding of the FP16 grid (smaller stored file, but the GPU still needs the inflated dense grid at runtime).
- `narrowband` stores only 8^3-cell bricks intersecting the surface band as FP16 plus brick sign bits; surface metrics remain at the dense-grid baseline while far-field volume error (volume SDF RMS) reflects the band clamping.
- `wavelet` is a sparse 3D Haar/Walsh-Hadamard wavelet representation with per-level int8 quantized details and bitset/prefix-rank indexing. It supports progressive LOD reconstruction and achieves a compact, accurate surface; its per-sample cost is higher than dense trilinear lookup because of the multi-level sparse traversal.
- `hybrid` is the analytical primitive base plus adaptive octree shared-vertex trilinear residuals; it provides the richest LOD hierarchy (5 LODs on the balanced preset) and the most accurate normals.
- `self_optimizing` automatically discovers per-region models among analytical primitives, composed analytical functions, linear/quadratic polynomials, local cosine spectral, wavelet/trilinear cells and parent-predicted residuals: 272238 logical coefficients (544816 B unique pool), 29681 descriptors, 153291 candidate evaluations, 133013 Pareto-frontier evaluations, shared nodes=0 (saved 0 B), symmetry/repetition reuse transformed nodes=0, decisions leaf=25971 subdiv=3710 globalCompare=49 globalSubdiv=0 depth-limited=43 budget-limited=0, global status=bounded_dp, fit 7.299s, optimize 3.575s, spectral prediction MAE=0.000222 (30073 spectral candidates); models const=138 linear=840 quad=19440 spectral=3219 wavelet=6011 primitive=26 composed=6 expr=1; certified-bound nodes=29680, empirical-only=1.
- `symbol` learns a shared dictionary of normalized local SDF patterns from the reference field (reconstructed 4^3 blocks and sparse 3D cosine symbols) and encodes regions via dictionary references, signed-axis-permutation rotations/reflections, local offsets/amplitude, optional progressive cosine residuals and local block/polynomial fallbacks: 52 entries (block=30 cosine=22, 6.1 KB headers+coeffs), 3745 node descriptors, 600 patches, 41647 candidate matches, nodes block=1255 cosine=136 residual=1391 fallbackBlock=1200 fallbackPoly=1154, residual layers L1/L2/L3=4/187/1200, decisions leaf=3277 subdiv=468 depthLim=0 budgetLim=0, certified=3745 empirical=0 classified=2167, pruned=12 merged=0 split=16 reassigned=15, entropy 2.22 bits/node, status=bounded_greedy, fit 14.009s optimize 0.025s; 16-bit quantized, blend 0.040, stored field 350.0 KB vs runtime 435.1 KB (zlib-compressed disk payload inflated once at load).
- `recursive` stores per-region compact models selected among constant/linear/quadratic/windowed-spectral/analytical-root candidates in a parent-predicted octree: 156757 coefficients (324.2 KB coefficient words), 29161 node descriptors, classified leaves=18928, budget-limited=0, 16-bit quantized, smooth blend delta 0.040; memory is dominated by octree metadata (2391202 bytes) and descriptors/coefficients (1265216 bytes). Its certified Lipschitz+covering bounds are conservative and reported separately from empirical errors.
- `neural_evolutionary` uses a hierarchical analytical expression-tree representation with shape-dictionary references and local polynomial residuals (no runtime neural inference): 2 primitives, 2803 instructions, 0 dictionary entries / 0 references, 2801 nodes (2451 leaves, 350 subdivided), depth 5, 6 LODs, 16-bit params, source=trainer, format=nevs-v1, selection=balanced, generations=5, population=10, candidates=50, Pareto=7, error-map max 0.36226, neural guidance delta 1.83518, training 218.647s.
- `neural_lod_mimic` trains one compact neural student per octree LOD (depth cutoffs 0, 1, 2, 4, 5, 6) against the original exact-triangle SDF with LOD-progressive near-surface weighting, uses student-ensemble disagreement to prioritize adaptive octree refinement, and distills local quadratic residuals into an executable FLDD type-14 analytical hierarchy (1,793 leaves, 256 subdivided, 4 primitives, 2,044 instructions, 16-bit parameters): core 345.1 KB (23.74x vs grid, 6.82x vs OBJ), on-disk 349.7 KB, 6 LODs, student average validation surface RMS 0.02341, finest surface RMS 0.001700 / max 0.007521 / normal 11.40 deg / IoU 0.9983, thresholds satisfied, training 10.16 s CPU, finest/auto ray time 644.73/433.91 ms (fresh full-raymarch profiling with extended type-14 convergence budget); runtime performs no neural inference. The committed rabbit artifact warm-starts its hierarchy from the EHSC balanced prior while retraining all neural students and revalidating every LOD.
- `neural_lod_mimic_normal` builds on `neural_lod_mimic` by adding an auxiliary surface-normal head to every per-LOD neural student (200 epochs, normal loss weight 1.0) and normal-constrained leaf residual refits (60,000 exact surface samples + 30,000 exact near-surface probes; 850 leaves fitted, 66 rejected, 363 skipped). It keeps the same 345.1 KB core (2,049 nodes, 4 primitives, 6 LODs) and improves finest surface RMS 0.001700 → 0.001477, max 0.007521 → 0.006808, mean normal error 11.40° → 9.63° (8.98° at LOD 4), gradient deviation 0.095 → 0.081, IoU 0.9983 → 1.0000 and thin recall 0.969 → 0.990; training 37.80 s CPU, fresh basic ray time 655.23/444.90 ms finest/auto, glass 8+8 2064.60 ms. Runtime performs no neural inference.
- `neural_lod_mimic_lipschitz` adds analytic 1-Lipschitz/eikonal student gradient penalties, conservative 1-Lipschitz ellipsoid root bounds, value+normal-gradient+1-Lipschitz hinge refits of all 2,037 internal/leaf residual nodes (60,000 surface + 30,000 near + 30,555 lattice probes; analytic non-blended gradient max 1.0019, p99 0.9984, 0% >1.05), linear octree blending (delta 0.15), residual scale 0.80 and an audited conservative descriptor lip of 1.7133 (empirical blended gradient max 1.6634 across LODs, finest 1.3553/p99 1.1465, >1.05 fraction 4.65% at finest). The strict constraint holds on the analytical residual blocks/root; the blended field is honestly reported as Lipschitz-bounded by the conservative descriptor so sphere tracing never overshoots. It keeps the same 345.1 KB core / 2,049 nodes / 4 primitives / 6 LODs with surface RMS 0.004779, max 0.017240, normal 12.70° and IoU 0.9884 (standalone validation, thresholds satisfied); training 107.72 s CPU, fresh basic ray time 693.97/459.27 ms finest/auto, glass 8+8 3122.59 ms.
- `neural_lod_mimic_lipschitz_interp` extends the Lipschitz-constrained normal-aware mode with an interpolation-optimized six-LOD cutoff schedule (0, 2, 3, 4, 5, 6; dropping the near-redundant depth-1 level), smoothstep C1 spatial octree blending at blend delta 0.15 (temporal adjacent-LOD field blending remains linear), a coupled adjacent-LOD linear interpolation blend loss during 80 joint student fine-tuning epochs (validation mean student interpolation surface RMS 0.042957→0.040699, SDF RMS 0.098993→0.094719), and four-pass endpoint/interpolation residual refits (endpoint weight 1.0, interpolation weight 0.5, lattice value weight 0.85, five α samples; 2,037 nodes fitted per pass with 0 rejects, 8,148 fits total; analytic non-blended gradient max 1.0020, p99 0.9984, 0% >1.05). It keeps the same 345.1 KB core / 2,049 nodes / 4 primitives / 6 LODs and conservative 1-Lipschitz ellipsoid root. Continuous validation over all five adjacent pairs and nine α samples improves mean surface RMS from 0.009104 to 0.006525 before→after refit on the optimized schedule (28.3% lower), and 0.011917→0.006525 versus the previous Lipschitz NLM (45.2% lower); mean SDF RMS improves 0.016004→0.010589 (versus 0.021797, 51.4% lower). Finest dense validation reaches surface RMS 0.001547, max 0.007482, normal 10.36°, IoU 0.9983 and thin recall 0.969 (thresholds satisfied); per-LOD surface RMS is 0.020528/0.011090/0.004110/0.002047/0.001544/0.001547 with normal 34.40°/25.43°/16.59°/12.27°/10.38°/10.36° at cutoffs 0/2/3/4/5/6. The audited interpolated-field gradient max is 2.3614 (p99 1.5624, >1.05 fraction 13.89%) and endpoint blended max is 2.5549 at LOD 1 (finest 2.0583); the exported conservative descriptor lip is 2.6315 covering both endpoints and interpolations. Training takes 297.41 s CPU (2.9 s mesh/BVH, 24.7 s students, 167.6 s four-pass refit, 62.5 s evaluation); fresh basic ray time is 944.73/628.06 ms finest/auto-LOD (avg LOD 3.43), per-LOD basic times 119.92/369.23/612.51/841.53/945.31/945.63 ms, and glass 8+8 3776.49 ms. Model artifacts live in `models/rabbit_lod_mimic_lipschitz_interp/`.
- `neural_evolutionary_lod_mimic` warm-starts the committed Neural Evolutionary octree hierarchy (`models/rabbit_evolved/model.json`; 2,801 nodes, 6 LODs at cutoffs 0/1/2/3/4/5), distills an NLM multi-ellipsoid LOD-0 root (8 conservative 1-Lipschitz ellipsoids; root gradient max 0.9985, p99 0.9309), and applies all NLM techniques: six four-output per-level students trained 300 epochs with SDF + unit-normal heads, analytic 1-Lipschitz/eikonal and unit-normal penalties, 120-epoch coupled adjacent-LOD linear interpolation fine-tuning (student mean interp surface RMS 0.039445->0.037547, SDF RMS 0.091439->0.088006), smoothstep C1 spatial blending (`blend_delta=0.08`; linear temporal LOD blend), six-pass value+normal-gradient+1-Lipschitz hinge refits with endpoint (weight 1.0) and interpolation (weight 0.5) constraints over 90,000 surface + 45,000 near + 42,000 lattice/domain probes (lattice weight 0.85; 2,795/2,798/2,800/2,800/2,800/2,800 fitted, 5/2/0/0/0/0 rejected, 16,793 fits total, 302.0 s), and conservative descriptor lip 6.8820 covering endpoint blended audit max 6.6816 at LOD 2 (finest 3.9879) and interpolated-field audit max 5.5961 (p99 2.0795). Dense-surface finest validation: surface RMS 0.001244, max 0.009887, mean 0.000903, normal 9.67 deg, grad dev 0.150, IoU 1.0000, thin recall 0.958, SDF RMS 0.004636 / max 0.052065, thresholds satisfied; per-LOD surface RMS 0.017003/0.015748/0.009016/0.003943/0.001921/0.001244 with normal 42.54/39.35/32.01/22.42/13.46/9.67 deg and max 0.061877/0.065607/0.038635/0.018126/0.021090/0.009887. Continuous interpolation validation over all five adjacent pairs and nine alpha samples improves mean surface RMS from 0.094379 to 0.009563 before->after refit (89.9% lower; versus the pure evolved baseline 0.025506 it is 62.5% lower) and mean SDF RMS from 0.105135 to 0.022883 (78.2% lower; vs evolved baseline 0.029240, 21.7% lower); training takes 384.05 s CPU (2.9 s mesh/BVH, 33.4 s students, 2.8 s NLM root fit, 302.0 s six-pass refit, 23.7 s evaluation); fresh basic ray time is 1947.22/1299.68 ms finest/auto-LOD (avg LOD 4.28 at 480x360), 640x480 auto 1945.74 ms, per-LOD basic times 684.11/719.21/931.08/1311.86/1740.81/1948.09 ms, and glass 8+8 5520.04 ms. Runtime performs no neural inference.
- `neural_evolutionary_mixed_lod_mimic` warm-starts the committed Neural Evolutionary octree hierarchy (`models/rabbit_evolved/model.json`; 2,801 nodes, 6 LODs at cutoffs 0/1/2/3/4/5) and fits a mixed-shape LOD-0 root with all nine basic SDF primitive types (3 ellipsoids, 2 spheres, 3 rounded boxes, 2 boxes, 2 capsules, 1 cylinder, 2 cones, 1 torus, 1 smooth-subtracted plane; 17 primitives, 17 non-uniform scales, 16 rotated quaternions; 20,000 deterministic hill-climb iterations, k=0.0576, loss 2.827e-4). The root is projected conservatively (3 flagged 1-Lipschitz ellipsoids plus 14 exact 1-Lipschitz basic primitives; root gradient max 1.0000, p99 1.0000, violation 0) and then undergoes all NLM techniques: six four-output per-LOD students trained 300 epochs with analytic 1-Lipschitz/eikonal and unit-normal penalties, 120-epoch coupled adjacent-LOD interpolation fine-tuning (student mean interp surface RMS 0.039445->0.037547, SDF RMS 0.091439->0.088006), smoothstep C1 spatial blending (`blend_delta=0.08`; linear temporal LOD blend), six-pass endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refits over 90,000 surface + 45,000 near + 42,000 lattice/domain probes (lattice weight 0.85; 2,796/2,798/2,799/2,799/2,799/2,799 fitted, 4/2/1/1/1/1 rejected, 16,790 fits total, 447.1 s), and conservative descriptor lip 4.1806 covering endpoint blended audit max 4.0588 at LOD 4/5 (finest 4.0588) and interpolated-field audit max 4.0588 (p99 1.6016, >1.05 fraction 9.82%). Post-refit non-blended analytic audit: gradient max 1.6779, p99 0.9984, violation fraction 0.0003 over 178,400 samples. Dense-surface finest validation: surface RMS 0.001441, max 0.008127, mean 0.001036, normal 12.94 deg, grad dev 0.120, IoU 1.0000, thin recall 0.969, SDF RMS 0.003443 / max 0.029453, thresholds satisfied; per-LOD surface RMS 0.010257/0.010499/0.007876/0.004200/0.002050/0.001441 with normal 23.84/23.90/23.07/22.44/16.94/12.94 deg and max 0.040160/0.039993/0.038690/0.020610/0.018878/0.008127. Continuous interpolation over all five adjacent pairs and nine alpha samples improves mean surface RMS from 0.091667 to 0.007069 before->after refit (92.3% lower; versus the pure evolved baseline 0.025506 it is 72.3% lower) and mean SDF RMS from 0.095762 to 0.011358 (88.1% lower; vs evolved baseline 0.029240, 61.2% lower); per-pair after refit surface RMS 0.011645/0.010215/0.006949/0.004084/0.002451. Training takes 803.23 s CPU (3.0 s mesh/BVH, 52.0 s students, 212.9 s mixed root fit, 447.1 s six-pass refit, 46.7 s evaluation); fresh basic ray time is 2828.75/1889.59 ms finest/auto-LOD (avg LOD 4.28 at 480x360), 640x480 auto 2828.04 ms, per-LOD basic times 597.37/879.66/1299.48/1919.10/2498.25/2828.03 ms, and glass 8+8 9878.38 ms (17-primitive root evaluation cost; averages 26.23 steps / 41.17 correction evals / 143.47 traversal steps per pixel with 14.58% hits). Runtime performs no neural inference.
- `neural_evolutionary_skeleton_lod_mimic` warm-starts the committed Neural Evolutionary octree hierarchy (`models/rabbit_evolved/model.json`; 2,801 nodes, 6 LODs at cutoffs 0/1/2/3/4/5) and builds a detailed articulated rabbit skeleton (69 joints, 68 bones: 19-vertebra vertebral column with 3 sacral/5 lumbar/7 thoracic/4 cervical segments, five rib pairs, skull/jaw/snout, two 3-joint ears, forelimbs with shoulder/elbow/wrist/paw, hindlimbs with hip/knee/hock/foot/toe and a tail, stored head yaw/pitch/roll pose rotation plus shoulder/elbow/wrist and hip/knee/hock pose quaternions, and 11 animation rules). Twenty-five shapes are placed around skeleton bones using all nine basic SDF types (4 ellipsoids, 3 rounded boxes, 9 capsules, 1 sphere, 3 cones, 1 cylinder, 2 boxes, 1 torus, 1 plane) with 24 non-unit scales and 24 rotated quaternions; 12,000 deterministic hill-climb iterations keep every center within a 0.12 anchor radius (25 anchored, mean offset 0.0426, max 0.12; k=0.03594, loss 2.467e-4 from 4.369e-3, 69.0 s) and the root is projected conservatively (4 flagged 1-Lipschitz ellipsoids + 21 exact primitives; root gradient max 1.0000, violation 0). All NLM techniques apply: six four-output per-LOD students trained 300 epochs with analytic 1-Lipschitz/eikonal and unit-normal penalties, 120-epoch coupled adjacent-LOD interpolation fine-tuning, smoothstep C1 spatial blending (`blend_delta=0.08`; linear temporal LOD blend), six-pass endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refits over 90,000 surface + 45,000 near + 42,000 lattice/domain probes (2,797/2,800/2,800/2,800/2,800/2,800 fitted, 3/0/0/0/0/0 rejected, 16,797 fits total, 582.6 s), and conservative descriptor lip 3.6118 covering endpoint blended audit max 3.5066 at LOD 3 (finest 3.2070) and interpolated-field audit max 3.2070 (p99 1.7011, >1.05 fraction 9.90%). Post-refit non-blended analytic audit: gradient max 1.0019, p99 0.9992, violation fraction 0 over 178,400 samples. Dense-surface finest validation: surface RMS 0.001323, max 0.007760, mean 0.000953, normal 10.08 deg, grad dev 0.124, IoU 0.9983, thin recall 0.958, SDF RMS 0.003763 / max 0.049114, thresholds satisfied; per-LOD surface RMS 0.010341/0.009794/0.007477/0.004152/0.001917/0.001323 with normal 22.64/22.84/21.33/19.08/13.95/10.08 deg and max 0.042944/0.043815/0.036469/0.025180/0.017316/0.007760. Continuous interpolation over all five pairs and nine alpha samples improves mean surface RMS 0.090009->0.007101 before->after refit (92.1% lower; versus evolved baseline 0.025506->0.007101, 72.2% lower) and mean SDF RMS 0.093140->0.010683 (88.5% lower; vs evolved baseline 0.029240, 63.5% lower); per-pair after refit surface RMS 0.011621/0.010023/0.007115/0.004221/0.002525. Training takes 815.67 s CPU (2.9 s mesh/BVH, 34.2 s students, 69.1 s skeleton root fit, 582.6 s six-pass refit, 67.5 s evaluation); fresh basic ray time is 3629.60/2450.73 ms finest/auto-LOD (avg LOD 4.28 at 480x360), 640x480 auto 3631.46 ms, per-LOD basic times 767.20/1153.54/1650.97/2279.72/3256.36/3631.75 ms, and glass 8+8 13858.14 ms (best of three two-band tiled renders (--tile-bands 2) because the ~13.86 s full frame exceeds the RADV ~10 s per-submission watchdog). Its skeleton overlay (69 joints, 68 bones, 11 rules) is drawn over basic renders and embedded in both Basic and Glass 8+8 MP4 videos; runtime performs no neural inference.
- Glass 8+8 experiment: every algorithm variant was rendered with `--material glass --reflection-steps 8 --refraction-steps 8 --eval-effort 2`; glass ray times range from 18.02 ms (deflate16) to 13858.14 ms (neural_evolutionary_skeleton_lod_mimic; best of three two-band tiled renders (--tile-bands 2)), with neural_evolutionary_mixed_lod_mimic at 9878.38 ms, neural_evolutionary_lod_mimic at 5520.04 ms, neural_lod_mimic_lipschitz_interp at 3776.49 ms, neural_lod_mimic_lipschitz at 3122.59 ms, neural_lod_mimic_normal at 2064.60 ms, neural_lod_mimic at 2049.63 ms, neural_evolutionary at 1636.48 ms and Hybrid at 98.09 ms. Full table in section 3b and per-image WebP/PNG in `docs/report/figures/algorithms/*_glass.png`.
- `predictive` (predictive, evaluator 8): disk 3255.5 KB vs runtime 8192.1 KB, 4096 blocks of size 8, 8-bit quant, 2 LODs, transform= wavelet= texture= runtimeMode=cache, formatFallback=0, RLE blocks=153, sparse blocks=4096.
- `block_transform` (block_transform, evaluator 9): disk 504.3 KB vs runtime 12288.1 KB, 4096 blocks of size 8, 12-bit quant, 3 LODs, transform=dct wavelet= texture= runtimeMode=cache, formatFallback=0, RLE blocks=0, sparse blocks=4096.
- `gpu_texture` (gpu_texture, evaluator 10): disk 1024.1 KB vs runtime 1024.1 KB, 131072 blocks of size 4, 0-bit quant, 1 LODs, transform= wavelet= texture=bc4_snorm runtimeMode=direct-buffer-bc4, formatFallback=0, RLE blocks=0, sparse blocks=0.
- `lifting_wavelet` (lifting_wavelet, evaluator 11): disk 583.1 KB vs runtime 12288.1 KB, 4096 blocks of size 8, 12-bit quant, 3 LODs, transform=cdf53 wavelet=cdf53 texture= runtimeMode=cache, formatFallback=0, RLE blocks=0, sparse blocks=4096.
- `tensor_train` (tensor_train, evaluator 12): disk 578.6 KB vs runtime 8192.1 KB, 4096 blocks of size 8, 16-bit quant, 2 LODs, transform= wavelet= texture= runtimeMode=cache, formatFallback=0, RLE blocks=0, sparse blocks=0.
- `adaptive` mixes per-region codecs (analytical=0, hybrid=1581, recursive=288, predictive=4351, block_transform=0, gpu_texture=237, lifting_wavelet=0, symbol=0, tensor_train=0, direct_fallback=0): 6457 regions (5650 leaves, 807 subdivided), 59481 candidate evaluations, 44751 Pareto sum, dictionary 0 entries (0 B), fallback regions 0, status=bounded_dp, search 6.334s, optimize 0.009s, disk 719.5 KB vs runtime 1027.9 KB.
- Finest-LOD basic renders (the rabbit-skeleton codec basic render and per-LOD basic views include the color-coded skeleton overlay), glass 8+8 renders, reference-vs-compressed difference maps and auto-LOD maps for every algorithm are in `docs/report/figures/algorithms` (`<name>_render.png`, `<name>_glass.png`, `<name>_diff.png`, `<name>_lodmap.png` for all 24 codecs). Per-LOD difference maps and glass 8+8 renders for non-finest levels, plus the manual basic renders for every exported level, are in `docs/report/figures/lod`; together with the finest result images they form the 378-image gallery. All views are interactive in the unified web viewer panel (Render / Difference map / LOD map / Material Lab, Basic/Glass material).

