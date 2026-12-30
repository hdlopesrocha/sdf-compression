# Algorithm Comparison Report — SDF Compression Methods

Generated automatically on `rabbit.obj` (preset `balanced`, validation samples 12000). All measurements are from this GPU.

## Setup

- GPU: `AMD Radeon Graphics (RADV REMBRANDT)`
- Source mesh: `rabbit.obj` (35952 vertices, 69674 triangles, 2352.0 KB OBJ file)
- No-compression SDF reference: dense 128^3 FP32 grid = 8192.0 KB (stored trilinearly as algorithm `none`)
- Algorithms compared: 25 (including the uncompressed `none` baseline)
- Rendering benchmark: 640x480, camera distance 2.2, primary rays only (sampling effort 1), finest LOD; auto-LOD column uses 480x360, target 1.0 px.

## 1. Compression and storage comparison

| Algorithm | Description | Core payload (KB) | Ratio vs uncompressed grid | Ratio vs OBJ | On-disk file (KB) | Stored field (KB) | Runtime field (KB) | Runtime GPU asset buffers (MB) | Compress time (s) | LODs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | Uncompressed dense FP32 SDF grid (trilinear interpolation) - no-compression baseline | 8193.1 | 1.00x | 0.29x | 8571.2 | 8192.1 | 8192.1 | 8.00 | 0.88 | 1 |
| `uniform16` | Dense FP16 uniform SDF grid with trilinear interpolation | 4097.1 | 2.00x | 0.57x | 4475.2 | 4096.1 | 4096.1 | 4.00 | 0.79 | 1 |
| `deflate16` | Dense FP16 grid entropy-coded with zlib/deflate on disk and inflated into a GPU grid at load time | 3182.5 | 2.57x | 0.74x | 3560.7 | 3181.5 | 4096.1 | 4.00 | 1.08 | 1 |
| `narrowband` | Sparse narrow-band level set: 8^3-cell bricks around the zero isosurface stored as FP16 + brick sign bits | 2337.1 | 3.51x | 1.01x | 2715.4 | 2336.1 | 2336.1 | 2.28 | 0.75 | 1 |
| `wavelet` | Sparse 3D Haar/Walsh-Hadamard wavelet transform with 26-neighbour detail-cell dilation: per-level presence bitsets + popcount prefix ranks + per-level int8 quantized coefficients; progressive reconstruction LODs | 1911.1 | 4.29x | 1.23x | 2290.9 | 1910.1 | 1910.1 | 1.87 | 0.90 | 5 |
| `recursive` | Recursive parent-predicted hierarchical SDF: per-region compact local polynomial/spectral/classification approximations, children store quantized corrections relative to parent, smooth hierarchical blending, certified conservative classification and explicit empirical/certified error bounds | 3573.2 | 2.29x | 0.66x | 3954.8 | 1235.6 | 1235.6 | 3.66 | 6.40 | 5 |
| `self_optimizing` | Self-optimizing hierarchical SDF: automatic per-region mathematical function discovery (analytic primitives, composed analytical functions, linear/quadratic, local spectral, wavelet/trilinear cells, parent-predicted residuals), rate-distortion/Pareto selection, bounded global hierarchy optimization, shared/symmetry reuse, certified vs empirical bounds and GPU compact type-tagged evaluation | 4070.8 | 2.01x | 0.58x | 4452.7 | 1691.5 | 1691.5 | 4.15 | 10.10 | 5 |
| `symbol` | JPEG-inspired learned SDF symbol dictionary: automatically discovers reusable normalized local SDF patterns (reconstructed 4^3 blocks and sparse 3D cosine coefficients), encodes octree regions as symbol references with signed-axis-permutation rotations/reflections, offsets, amplitude scaling and optional progressive residual layers, with local block/polynomial fallbacks and global dictionary pruning/merging/reassignment | 650.9 | 12.58x | 3.61x | 1032.0 | 350.0 | 435.1 | 0.74 | 5.20 | 5 |
| `analytical` | Procedural analytical SDF: shared primitive dictionary + postfix CSG expression graph, no residual storage | 2.5 | 3294.82x | 945.96x | 382.2 | 0.0 | 0.0 | 0.00 | 0.72 | 1 |
| `hybrid` | Analytical primitive expression graph (LOD 0) + adaptive octree with progressive shared-vertex trilinear residuals (higher LODs) | 6753.2 | 1.21x | 0.35x | 7134.9 | 0.0 | 0.0 | 6.94 | 1.01 | 5 |
| `predictive` | Vector transform predictor codec for spatially correlated SDF fields: independently decodable blocks with first-order, fitted linear, gradient, second-order and adaptive causal predictors, signed per-block adaptive quantization/bias, variable 8/10/12/16/24-bit packing, zero-run sparse residuals, optional zlib and progressive residual layers; GPU runtime uses decoded per-LOD FP16 cache | 3256.6 | 2.52x | 0.72x | 3635.6 | 3255.5 | 8192.1 | 8.00 | 3.35 | 2 |
| `block_transform` | Block-adaptive 3D transform codec: per-block JPEG-style 3D DCT, normalized Haar or lifting transform with configurable quantization matrix, surface-aware coefficient selection, sparse index/value coding and progressive coefficient layers; GPU runtime uses per-LOD reconstructed cache | 505.4 | 16.21x | 4.65x | 884.5 | 504.3 | 12288.1 | 12.00 | 3.45 | 3 |
| `gpu_texture` | Hardware-style BC4 (BC4_SNORM / BC4_UNORM with affine range mapping) 4x4 slice block compression with exact shader-side BC4 decoding, device format capability query, per-asset scale/offset and error validation; direct buffer-backed GPU evaluator | 1025.1 | 7.99x | 2.29x | 1403.5 | 1024.1 | 1024.1 | 1.00 | 1.00 | 1 |
| `lifting_wavelet` | Multilevel separable CDF 5/3 or CDF 9/7 lifting wavelet blocks with symmetric/periodic boundary handling, surface-aware sparse coefficient selection, adaptive scale thresholds, quantization and progressive layers; GPU runtime uses per-LOD reconstructed cache | 584.2 | 14.02x | 4.03x | 963.6 | 583.1 | 12288.1 | 12.00 | 6.57 | 3 |
| `tensor_train` | Low-rank tensor-train SDF codec: per-block TT-SVD with adaptive ranks, quantized tensor cores, rank-refinement progressive LODs and selectable direct GPU tensor contraction or per-LOD cache runtime | 579.7 | 14.13x | 4.06x | 958.6 | 578.6 | 8192.1 | 8.00 | 0.73 | 2 |
| `adaptive` | Adaptive 2.0 multi-codec hierarchical SDF: hardware-calibrated GPU cost model, measurable regional feature descriptors and bounded diverse portfolio over analytical, hybrid residual, parent-predicted recursive/XDF-style cell, predictive, block-transform, BC4 texture, lifting-wavelet, shared symbol-dictionary, tensor-train or fallback models; complete 10-objective local/root Pareto records, deterministic bounded-beam global hierarchical optimization, homogeneous 256-word execution pages, dictionary pruning/lookup locality, LOD-aware schedules, gradient/blending/topology/quantization safety and legacy FLDD type-13 v1 compatibility | 596.4 | 13.74x | 3.94x | 978.2 | 353.0 | 506.8 | 0.75 | 10.62 | 5 |
| `neural_evolutionary` | Neural-guided evolutionary hierarchical analytical SDF: evolved spatial octree regions store bounded postfix expression trees over analytical primitives, CSG/smooth operators, reusable shape-dictionary references and local polynomial residuals; intersection of neural proposal training, NSGA-II structural evolution, adaptive error-driven refinement and progressive LOD, exported as compact executable FLDD without runtime neural inference | 471.6 | 17.37x | 4.99x | 853.2 | 229.9 | 229.9 | 0.47 | 0.68 | 6 |
| `neural_lod_mimic` | Neural LOD mimic: per-octree-LOD neural students are trained to mimic the original reference SDF and minimize weighted SDF error; their disagreement guides adaptive octree refinement and local quadratic residuals are distilled at every LOD into compact executable FLDD type-14 analytical hierarchies (no runtime neural inference) | 345.1 | 23.74x | 6.82x | 726.7 | 168.0 | 168.0 | 0.35 | 0.80 | 6 |
| `neural_lod_mimic_normal` | Neural LOD mimic + normal: per-octree-LOD neural students jointly minimize weighted original-SDF error and surface normal-vector error through an auxiliary normal head; student disagreement guides adaptive octree refinement and leaf local quadratic residuals are distilled/refined with normal-vector constraints into compact executable FLDD type-14 analytical hierarchies (no runtime neural inference) | 345.1 | 23.74x | 6.82x | 726.7 | 168.0 | 168.0 | 0.35 | 0.85 | 6 |
| `neural_lod_mimic_lipschitz` | Neural LOD mimic + normal + Lipschitz: per-octree-LOD normal-aware neural students also minimize analytic 1-Lipschitz/eikonal input-gradient penalties; the LOD-0 primitive root is projected to conservative 1-Lipschitz ellipsoid bounds and internal/leaf quadratic residuals are refit with value + normal-gradient + 1-Lipschitz hinge constraints on dense surface/near/lattice probes, with linear octree blending, damped residuals and a conservative audited descriptor Lipschitz bound for safe sphere tracing (no runtime neural inference) | 345.1 | 23.74x | 6.82x | 726.7 | 168.0 | 168.0 | 0.35 | 1.03 | 6 |
| `neural_lod_mimic_lipschitz_interp` | Interpolation-aware Neural LOD mimic + normal + Lipschitz: extends the Lipschitz-constrained normal-aware codec with an interpolation-optimized six-LOD cutoff schedule, a coupled adjacent-LOD linear interpolation blend loss in per-LOD student training and multi-pass internal/leaf quadratic residual refits that jointly minimize endpoint LOD fields and continuous adjacent-LOD interpolations across alpha samples, while preserving conservative 1-Lipschitz ellipsoid root projection, value+normal+Lipschitz hinge constraints, smoothstep C1 octree blending, damped residuals and an audited conservative descriptor Lipschitz bound covering interpolated fields (no runtime neural inference) | 345.1 | 23.74x | 6.82x | 726.7 | 168.0 | 168.0 | 0.35 | 1.02 | 6 |
| `neural_evolutionary_lod_mimic` | Neural evolutionary + NLM (all NLM techniques): warm-starts the evolved hierarchical analytical SDF, distills an NLM multi-ellipsoid LOD-0 root while retaining the evolved octree, and applies normal-aware per-octree-LOD neural students with 1-Lipschitz/eikonal constraints and coupled adjacent-LOD interpolation fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 octree blending, multi-pass endpoint/interpolation Lipschitz-hinge residual refits on dense surface/near/lattice probes, and an audited conservative descriptor Lipschitz bound covering endpoints and interpolated fields (no runtime neural inference) | 472.1 | 17.35x | 4.98x | 853.7 | 230.4 | 230.4 | 0.47 | 0.96 | 6 |
| `neural_evolutionary_mixed_lod_mimic` | Neural evolutionary + mixed-shape NLM (all NLM techniques): warm-starts the evolved hierarchical analytical SDF, fits a mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with optimized non-uniform scale and quaternion rotations to capture sharp features, retains and refits the evolved octree, and applies normal-aware per-octree-LOD neural students with 1-Lipschitz/eikonal constraints and coupled adjacent-LOD interpolation fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 octree blending, multi-pass endpoint/interpolation Lipschitz-hinge residual refits on dense surface/near/lattice probes, and an audited conservative descriptor Lipschitz bound covering endpoints and interpolated fields (no runtime neural inference) | 472.8 | 17.33x | 4.97x | 854.5 | 231.1 | 231.1 | 0.47 | 1.31 | 6 |
| `neural_evolutionary_skeleton_lod_mimic` | Neural evolutionary + rabbit-skeleton NLM (all NLM techniques): warm-starts the evolved hierarchical analytical SDF, constructs a detailed articulated rabbit skeleton (69 joints, 68 bones, 19-vertebra vertebral column, five rib pairs, skull/jaw/snout, two 3-joint ears, forelimbs, hindlimbs and tail with stored head/shoulder/elbow/wrist/hip/knee/hock rotations), places 25 skeleton-anchored shapes around its bones using all nine basic SDF primitive types with non-uniform scale and quaternion rotations, jointly refines the skeleton-anchored LOD-0 root within bounded bone anchor offsets, retains and refits the evolved octree, and applies normal-aware per-octree-LOD neural students with 1-Lipschitz/eikonal constraints and coupled adjacent-LOD interpolation fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 octree blending, multi-pass endpoint/interpolation Lipschitz-hinge residual refits on dense surface/near/lattice probes, and an audited conservative descriptor Lipschitz bound covering endpoints and interpolated fields (no runtime neural inference); skeleton JSON and overlay are serialized for render/video visualization | 473.4 | 17.30x | 4.97x | 855.1 | 231.7 | 231.7 | 0.47 | 1.54 | 6 |
| `xdf` | Execution-Aware Predictive Cell Hierarchy (XDF): paged sparse octree of parent-predicted quantized local quadratic corrections with adaptive sparse coefficient masks, shared page scales, Morton-ordered spatial pages, bounded state-carrying GPU traversal, analytic gradients and certified trilinear-model error/Lipschitz bounds | 2875.1 | 2.85x | 0.82x | 3255.8 | 848.7 | 848.7 | 3.02 | 4.77 | 4 |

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
| `adaptive` | 0.002092 | 0.073322 | 0.001262 | 0.001735 | 0.009043 | 8.81 | 0.059 | 0.9826 | 2/2 | 0.971 | SATISFIED |
| `neural_evolutionary` | 0.002938 | 0.046529 | 0.000792 | 0.001121 | 0.009030 | 9.45 | 0.088 | 0.9910 | 2/1 | 0.992 | SATISFIED |
| `neural_lod_mimic` | 0.006174 | 0.161157 | 0.001265 | 0.001693 | 0.008400 | 10.92 | 0.090 | 0.9860 | 2/1 | 0.984 | SATISFIED |
| `neural_lod_mimic_normal` | 0.007721 | 0.161157 | 0.001077 | 0.001486 | 0.008984 | 9.79 | 0.076 | 0.9884 | 2/1 | 0.988 | SATISFIED |
| `neural_lod_mimic_lipschitz` | 0.021572 | 0.090949 | 0.003793 | 0.004765 | 0.017872 | 11.39 | 0.119 | 0.9552 | 2/1 | 0.963 | SATISFIED |
| `neural_lod_mimic_lipschitz_interp` | 0.007267 | 0.047009 | 0.001139 | 0.001555 | 0.007987 | 9.09 | 0.089 | 0.9862 | 2/1 | 0.986 | SATISFIED |
| `neural_evolutionary_lod_mimic` | 0.008648 | 0.101237 | 0.000874 | 0.001201 | 0.007048 | 9.22 | 0.107 | 0.9889 | 2/1 | 0.988 | SATISFIED |
| `neural_evolutionary_mixed_lod_mimic` | 0.004500 | 0.041777 | 0.001023 | 0.001444 | 0.009850 | 10.60 | 0.108 | 0.9878 | 2/1 | 0.986 | SATISFIED |
| `neural_evolutionary_skeleton_lod_mimic` | 0.006359 | 0.073902 | 0.000946 | 0.001318 | 0.008707 | 9.90 | 0.104 | 0.9890 | 2/1 | 0.988 | SATISFIED |
| `xdf` | 0.001161 | 0.005536 | 0.000991 | 0.001274 | 0.006283 | 9.58 | 0.071 | 0.9889 | 2/1 | 0.987 | SATISFIED |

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
- `adaptive` threshold report: geometry: surface max=0.00904 (limit 0.02500), rms=0.00173, sdf rms=0.00209 | normal: mean=8.81 deg (limit 35.00), max=177.98 deg | topology: components ref=2 comp=2, IoU=0.9826, thinRecall=0.9710 | certified leaf bounds (Lipschitz+covering certified / mixed codecs (adaptive), leaves 659 near/1974 far, classified=846): near-surface max=0.31388 (target 0.00400 -> NOT met), far-field max=0.41303 | empirical leaf max near=0.00597 far=0.00598 | measured thresholds SATISFIED | conservative refinement target NOT MET
- `neural_evolutionary` threshold report: geometry: surface max=0.00903 (limit 0.02500), rms=0.00112, sdf rms=0.00294 | normal: mean=9.45 deg (limit 35.00), max=174.85 deg | topology: components ref=2 comp=1, IoU=0.9910, thinRecall=0.9918 | topology component count differs (ref=2 comp=1); leaf bounds (empirical/conservative local polynomial bounds (neural-evolutionary), leaves 1180 near/1271 far, classified=0): near-surface max=0.05076 (target 0.00400 -> NOT met), far-field max=0.05936 | empirical leaf max near=0.05076 far=0.05936conservative leaf bounds: near-surface max=0.05076 (1180 leaves, target 0.00400 -> NOT met), far-field max=0.05936 (1271 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET
- `neural_lod_mimic` threshold report: geometry: surface max=0.00840 (limit 0.02500), rms=0.00169, sdf rms=0.00617 | normal: mean=10.92 deg (limit 35.00), max=173.97 deg | topology: components ref=2 comp=1, IoU=0.9860, thinRecall=0.9842 | topology component count differs (ref=2 comp=1); leaf bounds (empirical/conservative local polynomial bounds (neural-evolutionary), leaves 1376 near/417 far, classified=0): near-surface max=0.03939 (target 0.00400 -> NOT met), far-field max=0.09396 | empirical leaf max near=0.03939 far=0.09396conservative leaf bounds: near-surface max=0.03939 (1376 leaves, target 0.00400 -> NOT met), far-field max=0.09396 (417 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET
- `neural_lod_mimic_normal` threshold report: geometry: surface max=0.00898 (limit 0.02500), rms=0.00149, sdf rms=0.00772 | normal: mean=9.79 deg (limit 35.00), max=171.42 deg | topology: components ref=2 comp=1, IoU=0.9884, thinRecall=0.9882 | topology component count differs (ref=2 comp=1); leaf bounds (empirical/conservative local polynomial bounds (neural-evolutionary), leaves 1376 near/417 far, classified=0): near-surface max=0.03939 (target 0.00400 -> NOT met), far-field max=0.09396 | empirical leaf max near=0.03939 far=0.09396conservative leaf bounds: near-surface max=0.03939 (1376 leaves, target 0.00400 -> NOT met), far-field max=0.09396 (417 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET
- `neural_lod_mimic_lipschitz` threshold report: geometry: surface max=0.01787 (limit 0.02500), rms=0.00476, sdf rms=0.02157 | normal: mean=11.39 deg (limit 35.00), max=173.42 deg | topology: components ref=2 comp=1, IoU=0.9552, thinRecall=0.9633 | topology component count differs (ref=2 comp=1); leaf bounds (empirical/conservative local polynomial bounds (neural-evolutionary), leaves 1376 near/417 far, classified=0): near-surface max=0.03939 (target 0.00400 -> NOT met), far-field max=0.09396 | empirical leaf max near=0.03939 far=0.09396conservative leaf bounds: near-surface max=0.03939 (1376 leaves, target 0.00400 -> NOT met), far-field max=0.09396 (417 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET
- `neural_lod_mimic_lipschitz_interp` threshold report: geometry: surface max=0.00799 (limit 0.02500), rms=0.00155, sdf rms=0.00727 | normal: mean=9.09 deg (limit 35.00), max=176.25 deg | topology: components ref=2 comp=1, IoU=0.9862, thinRecall=0.9860 | topology component count differs (ref=2 comp=1); leaf bounds (empirical/conservative local polynomial bounds (neural-evolutionary), leaves 1376 near/417 far, classified=0): near-surface max=0.03939 (target 0.00400 -> NOT met), far-field max=0.09396 | empirical leaf max near=0.03939 far=0.09396conservative leaf bounds: near-surface max=0.03939 (1376 leaves, target 0.00400 -> NOT met), far-field max=0.09396 (417 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET
- `neural_evolutionary_lod_mimic` threshold report: geometry: surface max=0.00705 (limit 0.02500), rms=0.00120, sdf rms=0.00865 | normal: mean=9.22 deg (limit 35.00), max=175.20 deg | topology: components ref=2 comp=1, IoU=0.9889, thinRecall=0.9882 | topology component count differs (ref=2 comp=1); leaf bounds (empirical/conservative local polynomial bounds (neural-evolutionary), leaves 1180 near/1271 far, classified=0): near-surface max=0.05076 (target 0.00400 -> NOT met), far-field max=0.05936 | empirical leaf max near=0.05076 far=0.05936conservative leaf bounds: near-surface max=0.05076 (1180 leaves, target 0.00400 -> NOT met), far-field max=0.05936 (1271 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET
- `neural_evolutionary_mixed_lod_mimic` threshold report: geometry: surface max=0.00985 (limit 0.02500), rms=0.00144, sdf rms=0.00450 | normal: mean=10.60 deg (limit 35.00), max=173.62 deg | topology: components ref=2 comp=1, IoU=0.9878, thinRecall=0.9864 | topology component count differs (ref=2 comp=1); leaf bounds (empirical/conservative local polynomial bounds (neural-evolutionary), leaves 1180 near/1271 far, classified=0): near-surface max=0.05076 (target 0.00400 -> NOT met), far-field max=0.05936 | empirical leaf max near=0.05076 far=0.05936conservative leaf bounds: near-surface max=0.05076 (1180 leaves, target 0.00400 -> NOT met), far-field max=0.05936 (1271 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET
- `neural_evolutionary_skeleton_lod_mimic` threshold report: geometry: surface max=0.00871 (limit 0.02500), rms=0.00132, sdf rms=0.00636 | normal: mean=9.90 deg (limit 35.00), max=175.96 deg | topology: components ref=2 comp=1, IoU=0.9890, thinRecall=0.9882 | topology component count differs (ref=2 comp=1); leaf bounds (empirical/conservative local polynomial bounds (neural-evolutionary), leaves 1180 near/1271 far, classified=0): near-surface max=0.05076 (target 0.00400 -> NOT met), far-field max=0.05936 | empirical leaf max near=0.05076 far=0.05936conservative leaf bounds: near-surface max=0.05076 (1180 leaves, target 0.00400 -> NOT met), far-field max=0.05936 (1271 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET
- `xdf` threshold report: geometry: surface max=0.00628 (limit 0.02500), rms=0.00127, sdf rms=0.00116 | normal: mean=9.58 deg (limit 35.00), max=176.39 deg | topology: components ref=2 comp=1, IoU=0.9889, thinRecall=0.9872 | topology component count differs (ref=2 comp=1); certified leaf bounds (certified trilinear-reference expanded-cell bounds (XDF), leaves 9066 near/14812 far, classified=19493): near-surface max=0.01058 (target 0.00400 -> NOT met), far-field max=0.01611 | empirical leaf max near=0.01039 far=0.01593 | measured thresholds SATISFIED | conservative refinement target NOT MET

## 3. Rendering performance (640x480, camera distance 2.2, primary rays only)

| Algorithm | Finest LOD hit rate | Avg march steps | Avg correction/model evaluations | Avg traversal steps | Fallback hit frac | Est. traffic (MB/frame) | Est. evaluator bandwidth (GB/s) | Ray time finest (ms) | Total GPU pass finest (ms) | Auto-LOD avg (480x360, 1 px) | Auto ray time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 5.53 | 4.22 | 4.23 | 0.00 | 2.56 |
| `uniform16` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 5.55 | 4.20 | 4.21 | 0.00 | 2.39 |
| `deflate16` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 5.50 | 4.24 | 4.25 | 0.00 | 2.66 |
| `narrowband` | 14.5% | 3.94 | 0.00 | 1.62 | 0.000 | 22.82 | 5.50 | 4.35 | 4.36 | 0.00 | 2.67 |
| `wavelet` | 14.6% | 3.77 | 0.00 | 1.59 | 0.000 | 22.34 | 0.89 | 26.34 | 26.35 | 4.00 | 16.74 |
| `recursive` | 14.5% | 4.52 | 14.18 | 16.15 | 0.000 | 407.34 | 6.91 | 61.80 | 62.01 | 3.24 | 41.18 |
| `self_optimizing` | 14.5% | 8.36 | 33.66 | 38.13 | 1.000 | 1032.70 | 8.11 | 133.49 | 133.73 | 3.25 | 90.09 |
| `symbol` | 14.2% | 17.18 | 15.70 | 61.20 | 1.000 | 1334.32 | 9.28 | 150.85 | 150.88 | 1.83 | 114.58 |
| `analytical` | 15.0% | 4.10 | 0.00 | 1.75 | 0.000 | 24.56 | 2.52 | 10.21 | 10.22 | 0.00 | 6.38 |
| `hybrid` | 14.5% | 3.80 | 8.74 | 10.29 | 0.000 | 226.69 | 19.62 | 12.12 | 12.50 | 3.09 | 7.13 |
| `predictive` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 5.04 | 4.64 | 4.65 | 1.00 | 2.89 |
| `block_transform` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.23 | 5.10 | 4.57 | 4.58 | 2.00 | 2.57 |
| `gpu_texture` | 14.6% | 3.74 | 0.00 | 1.58 | 0.000 | 22.25 | 3.73 | 6.25 | 6.26 | 0.00 | 3.74 |
| `lifting_wavelet` | 14.6% | 3.76 | 0.00 | 1.58 | 0.000 | 22.27 | 5.30 | 4.41 | 4.41 | 2.00 | 2.69 |
| `tensor_train` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.24 | 5.06 | 4.61 | 4.62 | 1.00 | 2.74 |
| `adaptive` | 14.2% | 19.14 | 14.87 | 57.19 | 1.000 | 943.69 | 14.63 | 67.64 | 67.67 | 3.28 | 45.05 |
| `neural_evolutionary` | 14.6% | 36.11 | 36.78 | 148.51 | 1.000 | 4287.43 | 7.11 | 631.91 | 631.93 | 4.28 | 426.05 |
| `neural_lod_mimic` | 14.5% | 31.29 | 31.37 | 118.52 | 1.000 | 3541.15 | 5.65 | 657.09 | 657.12 | 3.55 | 442.84 |
| `neural_lod_mimic_normal` | 14.5% | 31.37 | 31.45 | 118.80 | 1.000 | 3549.91 | 5.56 | 669.89 | 669.91 | 3.55 | 455.01 |
| `neural_lod_mimic_lipschitz` | 14.3% | 14.62 | 40.81 | 111.51 | 1.000 | 4006.67 | 6.04 | 695.86 | 695.88 | 3.55 | 459.99 |
| `neural_lod_mimic_lipschitz_interp` | 14.5% | 20.19 | 54.00 | 149.43 | 1.000 | 5328.11 | 5.91 | 945.75 | 945.77 | 3.43 | 628.15 |
| `neural_evolutionary_lod_mimic` | 14.6% | 39.71 | 58.75 | 203.96 | 1.000 | 6383.37 | 3.44 | 1947.01 | 1947.04 | 4.28 | 1300.40 |
| `neural_evolutionary_mixed_lod_mimic` | 14.6% | 26.23 | 41.17 | 143.47 | 1.000 | 4483.82 | 1.66 | 2827.09 | 2827.11 | 4.28 | 1889.21 |
| `neural_evolutionary_skeleton_lod_mimic` | 14.6% | 23.02 | 36.42 | 127.07 | 1.000 | 3971.52 | 1.15 | 3631.95 | 3631.98 | 4.28 | 2449.47 |
| `xdf` | 14.5% | 6.16 | 23.24 | 26.43 | 1.000 | 588.14 | 18.80 | 32.80 | 33.02 | 2.53 | 22.77 |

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
| `adaptive` | 0 | 0.028704 | 0.123166 | 42.60 | 0.036 | 0.6900 | 0.705 |
| `adaptive` | 1 | 0.027107 | 0.123166 | 39.38 | 0.058 | 0.7323 | 0.728 |
| `adaptive` | 2 | 0.010811 | 0.066195 | 19.45 | 0.134 | 0.9186 | 0.896 |
| `adaptive` | 3 | 0.002019 | 0.018437 | 9.53 | 0.067 | 0.9788 | 0.964 |
| `adaptive` | 4 | 0.001735 | 0.009043 | 8.81 | 0.059 | 0.9826 | 0.971 |
| `neural_evolutionary` | 0 | 0.103794 | 0.345392 | 58.41 | 0.065 | 0.3232 | 0.517 |
| `neural_evolutionary` | 1 | 0.061179 | 0.345392 | 56.04 | 0.316 | 0.4311 | 0.669 |
| `neural_evolutionary` | 2 | 0.010099 | 0.122124 | 34.37 | 0.370 | 0.8181 | 0.808 |
| `neural_evolutionary` | 3 | 0.004349 | 0.071458 | 18.24 | 0.255 | 0.9546 | 0.949 |
| `neural_evolutionary` | 4 | 0.001863 | 0.035653 | 11.40 | 0.131 | 0.9892 | 0.990 |
| `neural_evolutionary` | 5 | 0.001121 | 0.009030 | 9.45 | 0.088 | 0.9910 | 0.992 |
| `neural_lod_mimic` | 0 | 0.025712 | 0.115519 | 29.87 | 0.106 | 0.7696 | 0.766 |
| `neural_lod_mimic` | 1 | 0.025231 | 0.115519 | 29.82 | 0.116 | 0.7751 | 0.782 |
| `neural_lod_mimic` | 2 | 0.011956 | 0.069269 | 26.14 | 0.229 | 0.8815 | 0.868 |
| `neural_lod_mimic` | 3 | 0.002246 | 0.013786 | 12.45 | 0.118 | 0.9826 | 0.981 |
| `neural_lod_mimic` | 4 | 0.001716 | 0.010709 | 11.02 | 0.092 | 0.9860 | 0.984 |
| `neural_lod_mimic` | 5 | 0.001693 | 0.008400 | 10.92 | 0.090 | 0.9860 | 0.984 |
| `neural_lod_mimic_normal` | 0 | 0.025712 | 0.115519 | 29.87 | 0.106 | 0.7696 | 0.766 |
| `neural_lod_mimic_normal` | 1 | 0.025231 | 0.115519 | 29.82 | 0.116 | 0.7751 | 0.782 |
| `neural_lod_mimic_normal` | 2 | 0.011956 | 0.069269 | 26.14 | 0.229 | 0.8815 | 0.868 |
| `neural_lod_mimic_normal` | 3 | 0.002116 | 0.013786 | 11.79 | 0.109 | 0.9844 | 0.984 |
| `neural_lod_mimic_normal` | 4 | 0.001511 | 0.010709 | 9.90 | 0.078 | 0.9884 | 0.988 |
| `neural_lod_mimic_normal` | 5 | 0.001486 | 0.008984 | 9.79 | 0.076 | 0.9884 | 0.988 |
| `neural_lod_mimic_lipschitz` | 0 | 0.020853 | 0.064079 | 31.10 | 0.298 | 0.7492 | 0.827 |
| `neural_lod_mimic_lipschitz` | 1 | 0.020783 | 0.064079 | 30.97 | 0.292 | 0.7523 | 0.827 |
| `neural_lod_mimic_lipschitz` | 2 | 0.013331 | 0.046778 | 23.79 | 0.258 | 0.8562 | 0.857 |
| `neural_lod_mimic_lipschitz` | 3 | 0.005026 | 0.018629 | 12.52 | 0.137 | 0.9527 | 0.961 |
| `neural_lod_mimic_lipschitz` | 4 | 0.004766 | 0.017787 | 11.39 | 0.119 | 0.9552 | 0.963 |
| `neural_lod_mimic_lipschitz` | 5 | 0.004765 | 0.017872 | 11.39 | 0.119 | 0.9552 | 0.963 |
| `neural_lod_mimic_lipschitz_interp` | 0 | 0.020853 | 0.064079 | 31.10 | 0.298 | 0.7492 | 0.827 |
| `neural_lod_mimic_lipschitz_interp` | 1 | 0.011081 | 0.047077 | 22.59 | 0.255 | 0.8794 | 0.863 |
| `neural_lod_mimic_lipschitz_interp` | 2 | 0.004170 | 0.021647 | 14.80 | 0.167 | 0.9563 | 0.945 |
| `neural_lod_mimic_lipschitz_interp` | 3 | 0.001999 | 0.011435 | 10.29 | 0.106 | 0.9828 | 0.983 |
| `neural_lod_mimic_lipschitz_interp` | 4 | 0.001552 | 0.007987 | 9.09 | 0.090 | 0.9864 | 0.986 |
| `neural_lod_mimic_lipschitz_interp` | 5 | 0.001555 | 0.007987 | 9.09 | 0.089 | 0.9862 | 0.986 |
| `neural_evolutionary_lod_mimic` | 0 | 0.016739 | 0.063390 | 34.00 | 0.434 | 0.7181 | 0.917 |
| `neural_evolutionary_lod_mimic` | 1 | 0.015321 | 0.065614 | 34.14 | 0.361 | 0.7803 | 0.753 |
| `neural_evolutionary_lod_mimic` | 2 | 0.008919 | 0.040475 | 25.43 | 0.310 | 0.8752 | 0.843 |
| `neural_evolutionary_lod_mimic` | 3 | 0.004101 | 0.022303 | 17.40 | 0.209 | 0.9527 | 0.944 |
| `neural_evolutionary_lod_mimic` | 4 | 0.001840 | 0.013905 | 11.12 | 0.134 | 0.9843 | 0.984 |
| `neural_evolutionary_lod_mimic` | 5 | 0.001201 | 0.007048 | 9.22 | 0.107 | 0.9889 | 0.988 |
| `neural_evolutionary_mixed_lod_mimic` | 0 | 0.010203 | 0.043597 | 22.33 | 0.224 | 0.8875 | 0.898 |
| `neural_evolutionary_mixed_lod_mimic` | 1 | 0.010375 | 0.043557 | 22.16 | 0.184 | 0.8921 | 0.862 |
| `neural_evolutionary_mixed_lod_mimic` | 2 | 0.007686 | 0.042245 | 20.58 | 0.179 | 0.9163 | 0.895 |
| `neural_evolutionary_mixed_lod_mimic` | 3 | 0.004213 | 0.027120 | 16.84 | 0.164 | 0.9583 | 0.952 |
| `neural_evolutionary_mixed_lod_mimic` | 4 | 0.002032 | 0.013711 | 12.12 | 0.124 | 0.9837 | 0.982 |
| `neural_evolutionary_mixed_lod_mimic` | 5 | 0.001444 | 0.009850 | 10.60 | 0.108 | 0.9878 | 0.986 |
| `neural_evolutionary_skeleton_lod_mimic` | 0 | 0.010385 | 0.045211 | 20.50 | 0.159 | 0.9029 | 0.886 |
| `neural_evolutionary_skeleton_lod_mimic` | 1 | 0.009844 | 0.043963 | 20.48 | 0.151 | 0.8984 | 0.869 |
| `neural_evolutionary_skeleton_lod_mimic` | 2 | 0.007436 | 0.038668 | 19.46 | 0.157 | 0.9155 | 0.889 |
| `neural_evolutionary_skeleton_lod_mimic` | 3 | 0.004192 | 0.026900 | 16.22 | 0.153 | 0.9580 | 0.951 |
| `neural_evolutionary_skeleton_lod_mimic` | 4 | 0.001892 | 0.018990 | 11.56 | 0.122 | 0.9852 | 0.983 |
| `neural_evolutionary_skeleton_lod_mimic` | 5 | 0.001318 | 0.008707 | 9.90 | 0.104 | 0.9890 | 0.988 |
| `xdf` | 0 | 0.006654 | 0.028328 | 17.96 | 0.145 | 0.9388 | 0.910 |
| `xdf` | 1 | 0.002395 | 0.015622 | 11.62 | 0.095 | 0.9815 | 0.977 |
| `xdf` | 2 | 0.001313 | 0.007217 | 9.59 | 0.071 | 0.9884 | 0.986 |
| `xdf` | 3 | 0.001274 | 0.006283 | 9.58 | 0.071 | 0.9889 | 0.987 |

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
| `adaptive` | Lipschitz+covering certified / mixed codecs (adaptive) | 0.31388 | 0.41303 | 659/1974 | 846 | yes | empirical leaf max 0.00597 near / 0.00598 far |
| `neural_evolutionary` | neural-evolutionary empirical/conservative local bounds | 0.05076 | 0.05936 | 1180/1271 | 0 | no/untested | empirical leaf max 0.05076 near / 0.05936 far |
| `neural_lod_mimic` | neural-LOD-mimic empirical/conservative local bounds | 0.03939 | 0.09396 | 1376/417 | 0 | no/untested | empirical leaf max 0.03939 near / 0.09396 far |
| `neural_lod_mimic_normal` | neural-LOD-mimic-normal empirical/conservative local bounds | 0.03939 | 0.09396 | 1376/417 | 0 | no/untested | empirical leaf max 0.03939 near / 0.09396 far |
| `neural_lod_mimic_lipschitz` | neural-LOD-mimic-lipschitz 1-Lipschitz-constrained analytical hierarchy with conservative descriptor bound | 0.03939 | 0.09396 | 1376/417 | 0 | yes | empirical leaf max 0.03939 near / 0.09396 far |
| `neural_lod_mimic_lipschitz_interp` | neural-LOD-mimic-lipschitz-interp 1-Lipschitz-constrained interpolation-aware analytical hierarchy with conservative descriptor bound | 0.03939 | 0.09396 | 1376/417 | 0 | yes | empirical leaf max 0.03939 near / 0.09396 far |
| `neural_evolutionary_lod_mimic` | neural-evolutionary-lod-mimic 1-Lipschitz-constrained all-NLM-techniques analytical hierarchy with conservative descriptor bound | 0.05076 | 0.05936 | 1180/1271 | 0 | yes | empirical leaf max 0.05076 near / 0.05936 far |
| `neural_evolutionary_mixed_lod_mimic` | neural-evolutionary-mixed-lod-mimic 1-Lipschitz-constrained all-NLM-techniques mixed-shape analytical hierarchy with conservative descriptor bound | 0.05076 | 0.05936 | 1180/1271 | 0 | yes | empirical leaf max 0.05076 near / 0.05936 far |
| `neural_evolutionary_skeleton_lod_mimic` | neural-evolutionary-skeleton-lod-mimic 1-Lipschitz-constrained all-NLM-techniques rabbit-skeleton-anchored analytical hierarchy with conservative descriptor bound | 0.05076 | 0.05936 | 1180/1271 | 0 | yes | empirical leaf max 0.05076 near / 0.05936 far |
| `xdf` | certified trilinear-reference expanded-cell XDF bounds (with empirical node maxima) | 0.01058 | 0.01611 | 9066/14812 | 19493 | yes | empirical leaf max 0.01039 near / 0.01593 far |

## 4c. Auto-LOD sensitivity across resolution, distance and target error

| Algorithm | Resolution | Distance | Target px | Avg selected LOD | Hit rate | Avg steps | Ray time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `none` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 3.73 |
| `none` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 2.80 |
| `none` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 7.24 |
| `none` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 6.08 |
| `uniform16` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 3.71 |
| `uniform16` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 2.75 |
| `uniform16` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 8.03 |
| `uniform16` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 5.85 |
| `deflate16` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 3.57 |
| `deflate16` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 2.72 |
| `deflate16` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 6.83 |
| `deflate16` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 5.88 |
| `narrowband` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 6.0 | 3.05 |
| `narrowband` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.8 | 3.06 |
| `narrowband` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 6.0 | 8.44 |
| `narrowband` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.8 | 6.39 |
| `wavelet` | 480x360 | 1.8 | 1.0 | 4.00 | 22.0% | 5.8 | 23.18 |
| `wavelet` | 480x360 | 3.2 | 2.5 | 3.00 | 6.9% | 1.6 | 7.70 |
| `wavelet` | 800x600 | 1.8 | 1.0 | 4.00 | 22.0% | 5.8 | 52.15 |
| `wavelet` | 800x600 | 3.2 | 2.5 | 4.00 | 6.8% | 1.7 | 23.27 |
| `recursive` | 480x360 | 1.8 | 1.0 | 3.48 | 22.0% | 6.9 | 58.22 |
| `recursive` | 480x360 | 3.2 | 2.5 | 2.70 | 6.8% | 2.1 | 22.25 |
| `recursive` | 800x600 | 1.8 | 1.0 | 3.82 | 22.0% | 6.9 | 118.64 |
| `recursive` | 800x600 | 3.2 | 2.5 | 2.90 | 6.8% | 2.1 | 47.49 |
| `self_optimizing` | 480x360 | 1.8 | 1.0 | 3.49 | 21.9% | 12.8 | 117.29 |
| `self_optimizing` | 480x360 | 3.2 | 2.5 | 2.71 | 6.7% | 4.7 | 59.42 |
| `self_optimizing` | 800x600 | 1.8 | 1.0 | 3.69 | 21.9% | 12.8 | 246.54 |
| `self_optimizing` | 800x600 | 3.2 | 2.5 | 2.89 | 6.8% | 4.4 | 118.63 |
| `symbol` | 480x360 | 1.8 | 1.0 | 2.15 | 21.3% | 26.5 | 135.28 |
| `symbol` | 480x360 | 3.2 | 2.5 | 1.00 | 6.2% | 9.5 | 56.16 |
| `symbol` | 800x600 | 1.8 | 1.0 | 2.81 | 21.4% | 26.2 | 269.79 |
| `symbol` | 800x600 | 3.2 | 2.5 | 1.16 | 6.3% | 9.4 | 120.12 |
| `analytical` | 480x360 | 1.8 | 1.0 | 0.00 | 22.5% | 6.3 | 9.26 |
| `analytical` | 480x360 | 3.2 | 2.5 | 0.00 | 7.1% | 1.9 | 4.58 |
| `analytical` | 800x600 | 1.8 | 1.0 | 0.00 | 22.5% | 6.3 | 20.53 |
| `analytical` | 800x600 | 3.2 | 2.5 | 0.00 | 7.1% | 1.9 | 10.60 |
| `hybrid` | 480x360 | 1.8 | 1.0 | 3.24 | 21.9% | 5.8 | 9.83 |
| `hybrid` | 480x360 | 3.2 | 2.5 | 1.75 | 6.7% | 1.7 | 4.96 |
| `hybrid` | 800x600 | 1.8 | 1.0 | 3.56 | 21.9% | 5.8 | 23.63 |
| `hybrid` | 800x600 | 3.2 | 2.5 | 2.36 | 6.8% | 1.7 | 11.21 |
| `predictive` | 480x360 | 1.8 | 1.0 | 1.00 | 22.0% | 5.8 | 4.01 |
| `predictive` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 2.26 |
| `predictive` | 800x600 | 1.8 | 1.0 | 1.00 | 22.0% | 5.8 | 8.45 |
| `predictive` | 800x600 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 6.52 |
| `block_transform` | 480x360 | 1.8 | 1.0 | 2.00 | 22.0% | 5.8 | 3.77 |
| `block_transform` | 480x360 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 2.76 |
| `block_transform` | 800x600 | 1.8 | 1.0 | 2.00 | 22.0% | 5.8 | 7.62 |
| `block_transform` | 800x600 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 6.38 |
| `gpu_texture` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.7 | 5.28 |
| `gpu_texture` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 3.55 |
| `gpu_texture` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.7 | 11.68 |
| `gpu_texture` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 7.59 |
| `lifting_wavelet` | 480x360 | 1.8 | 1.0 | 2.00 | 22.0% | 5.8 | 3.21 |
| `lifting_wavelet` | 480x360 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 3.11 |
| `lifting_wavelet` | 800x600 | 1.8 | 1.0 | 2.00 | 22.0% | 5.8 | 8.14 |
| `lifting_wavelet` | 800x600 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 6.18 |
| `tensor_train` | 480x360 | 1.8 | 1.0 | 1.00 | 22.0% | 5.8 | 3.90 |
| `tensor_train` | 480x360 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 2.90 |
| `tensor_train` | 800x600 | 1.8 | 1.0 | 1.00 | 22.0% | 5.8 | 8.36 |
| `tensor_train` | 800x600 | 3.2 | 2.5 | 1.00 | 6.8% | 1.7 | 6.59 |
| `adaptive` | 480x360 | 1.8 | 1.0 | 3.39 | 21.4% | 29.1 | 61.28 |
| `adaptive` | 480x360 | 3.2 | 2.5 | 2.25 | 6.4% | 9.5 | 22.43 |
| `adaptive` | 800x600 | 1.8 | 1.0 | 3.64 | 21.4% | 29.1 | 121.80 |
| `adaptive` | 800x600 | 3.2 | 2.5 | 2.65 | 6.5% | 9.2 | 54.71 |
| `neural_evolutionary` | 480x360 | 1.8 | 1.0 | 4.28 | 22.0% | 55.3 | 572.00 |
| `neural_evolutionary` | 480x360 | 3.2 | 2.5 | 3.53 | 6.8% | 18.2 | 217.04 |
| `neural_evolutionary` | 800x600 | 1.8 | 1.0 | 4.28 | 22.0% | 55.3 | 1100.89 |
| `neural_evolutionary` | 800x600 | 3.2 | 2.5 | 3.96 | 6.8% | 17.3 | 459.63 |
| `neural_lod_mimic` | 480x360 | 1.8 | 1.0 | 3.55 | 22.0% | 47.9 | 610.41 |
| `neural_lod_mimic` | 480x360 | 3.2 | 2.5 | 3.19 | 6.8% | 14.5 | 241.69 |
| `neural_lod_mimic` | 800x600 | 1.8 | 1.0 | 3.55 | 22.0% | 47.9 | 1154.24 |
| `neural_lod_mimic` | 800x600 | 3.2 | 2.5 | 3.53 | 6.8% | 14.3 | 510.79 |
| `neural_lod_mimic_normal` | 480x360 | 1.8 | 1.0 | 3.55 | 22.0% | 47.9 | 605.07 |
| `neural_lod_mimic_normal` | 480x360 | 3.2 | 2.5 | 3.19 | 6.8% | 14.6 | 255.22 |
| `neural_lod_mimic_normal` | 800x600 | 1.8 | 1.0 | 3.55 | 22.0% | 48.0 | 1160.93 |
| `neural_lod_mimic_normal` | 800x600 | 3.2 | 2.5 | 3.53 | 6.8% | 14.4 | 523.69 |
| `neural_lod_mimic_lipschitz` | 480x360 | 1.8 | 1.0 | 3.55 | 21.6% | 22.4 | 640.05 |
| `neural_lod_mimic_lipschitz` | 480x360 | 3.2 | 2.5 | 3.19 | 6.6% | 6.8 | 264.55 |
| `neural_lod_mimic_lipschitz` | 800x600 | 1.8 | 1.0 | 3.55 | 21.6% | 22.4 | 1291.20 |
| `neural_lod_mimic_lipschitz` | 800x600 | 3.2 | 2.5 | 3.53 | 6.7% | 6.7 | 597.16 |
| `neural_lod_mimic_lipschitz_interp` | 480x360 | 1.8 | 1.0 | 3.43 | 22.0% | 31.0 | 845.79 |
| `neural_lod_mimic_lipschitz_interp` | 480x360 | 3.2 | 2.5 | 2.90 | 6.8% | 9.5 | 345.79 |
| `neural_lod_mimic_lipschitz_interp` | 800x600 | 1.8 | 1.0 | 3.43 | 22.0% | 30.9 | 1702.44 |
| `neural_lod_mimic_lipschitz_interp` | 800x600 | 3.2 | 2.5 | 3.40 | 6.8% | 9.2 | 745.99 |
| `neural_evolutionary_lod_mimic` | 480x360 | 1.8 | 1.0 | 4.28 | 22.0% | 60.7 | 1751.42 |
| `neural_evolutionary_lod_mimic` | 480x360 | 3.2 | 2.5 | 3.53 | 6.8% | 21.5 | 719.69 |
| `neural_evolutionary_lod_mimic` | 800x600 | 1.8 | 1.0 | 4.28 | 22.0% | 60.7 | 3380.39 |
| `neural_evolutionary_lod_mimic` | 800x600 | 3.2 | 2.5 | 3.96 | 6.8% | 19.4 | 1447.04 |
| `neural_evolutionary_mixed_lod_mimic` | 480x360 | 1.8 | 1.0 | 4.28 | 22.0% | 40.2 | 2519.33 |
| `neural_evolutionary_mixed_lod_mimic` | 480x360 | 3.2 | 2.5 | 3.53 | 6.8% | 13.9 | 1024.23 |
| `neural_evolutionary_mixed_lod_mimic` | 800x600 | 1.8 | 1.0 | 4.28 | 22.0% | 40.2 | 4954.69 |
| `neural_evolutionary_mixed_lod_mimic` | 800x600 | 3.2 | 2.5 | 3.96 | 6.8% | 12.7 | 2117.29 |
| `neural_evolutionary_skeleton_lod_mimic` | 480x360 | 1.8 | 1.0 | 4.28 | 22.0% | 35.2 | 3359.82 |
| `neural_evolutionary_skeleton_lod_mimic` | 480x360 | 3.2 | 2.5 | 3.53 | 6.8% | 12.2 | 1337.46 |
| `neural_evolutionary_skeleton_lod_mimic` | 800x600 | 1.8 | 1.0 | 4.28 | 22.0% | 35.3 | 6234.03 |
| `neural_evolutionary_skeleton_lod_mimic` | 800x600 | 3.2 | 2.5 | 3.96 | 6.8% | 11.1 | 2653.05 |
| `xdf` | 480x360 | 1.8 | 1.0 | 2.70 | 21.9% | 9.4 | 31.51 |
| `xdf` | 480x360 | 3.2 | 2.5 | 0.95 | 6.7% | 3.2 | 15.16 |
| `xdf` | 800x600 | 1.8 | 1.0 | 2.94 | 21.9% | 9.4 | 60.16 |
| `xdf` | 800x600 | 3.2 | 2.5 | 1.58 | 6.8% | 3.0 | 28.57 |

## 5. Observations

- `none` is the uncompressed dense FP32 SDF grid (trilinear interpolation). It defines the accuracy baseline and costs 8192.1 KB of field storage (ratio 1.00x vs itself).
- `analytical` is a purely procedural primitive expression graph (a few KB) with no residual data; it is very small but fails the geometry/normal thresholds on the complex bunny mesh, demonstrating the need for residual/correction data.
- `uniform16` halves the dense grid to FP16 with negligible accuracy change; `deflate16` adds entropy coding of the FP16 grid (smaller stored file, but the GPU still needs the inflated dense grid at runtime).
- `narrowband` stores only 8^3-cell bricks intersecting the surface band as FP16 plus brick sign bits; surface metrics remain at the dense-grid baseline while far-field volume error (volume SDF RMS) reflects the band clamping.
- `wavelet` is a sparse 3D Haar/Walsh-Hadamard wavelet representation with per-level int8 quantized details and bitset/prefix-rank indexing. It supports progressive LOD reconstruction and achieves a compact, accurate surface; its per-sample cost is higher than dense trilinear lookup because of the multi-level sparse traversal.
- `hybrid` is the analytical primitive base plus adaptive octree shared-vertex trilinear residuals; it provides the richest LOD hierarchy (5 LODs on the balanced preset) and the most accurate normals.
- `self_optimizing` automatically discovers per-region models among analytical primitives, composed analytical functions, linear/quadratic polynomials, local cosine spectral, wavelet/trilinear cells and parent-predicted residuals: 272238 logical coefficients (544816 B unique pool), 29681 descriptors, 153291 candidate evaluations, 133013 Pareto-frontier evaluations, shared nodes=0 (saved 0 B), symmetry/repetition reuse transformed nodes=0, decisions leaf=25971 subdiv=3710 globalCompare=49 globalSubdiv=0 depth-limited=43 budget-limited=0, global status=bounded_dp, fit 6.367s, optimize 2.805s, spectral prediction MAE=0.000222 (30073 spectral candidates); models const=138 linear=840 quad=19440 spectral=3219 wavelet=6011 primitive=26 composed=6 expr=1; certified-bound nodes=29680, empirical-only=1.
- `symbol` learns a shared dictionary of normalized local SDF patterns from the reference field (reconstructed 4^3 blocks and sparse 3D cosine symbols) and encodes regions via dictionary references, signed-axis-permutation rotations/reflections, local offsets/amplitude, optional progressive cosine residuals and local block/polynomial fallbacks: 52 entries (block=30 cosine=22, 6.1 KB headers+coeffs), 3745 node descriptors, 600 patches, 41647 candidate matches, nodes block=1255 cosine=136 residual=1391 fallbackBlock=1200 fallbackPoly=1154, residual layers L1/L2/L3=4/187/1200, decisions leaf=3277 subdiv=468 depthLim=0 budgetLim=0, certified=3745 empirical=0 classified=2167, pruned=12 merged=0 split=16 reassigned=15, entropy 2.22 bits/node, status=bounded_greedy, fit 22.059s optimize 0.049s; 16-bit quantized, blend 0.040, stored field 350.0 KB vs runtime 435.1 KB (zlib-compressed disk payload inflated once at load).
- `recursive` stores per-region compact models selected among constant/linear/quadratic/windowed-spectral/analytical-root candidates in a parent-predicted octree: 156757 coefficients (324.2 KB coefficient words), 29161 node descriptors, classified leaves=18928, budget-limited=0, 16-bit quantized, smooth blend delta 0.040; memory is dominated by octree metadata (2391202 bytes) and descriptors/coefficients (1265216 bytes). Its certified Lipschitz+covering bounds are conservative and reported separately from empirical errors.
- `neural_evolutionary` uses a hierarchical analytical expression-tree representation with shape-dictionary references and local polynomial residuals (no runtime neural inference): 2 primitives, 2803 instructions, 0 dictionary entries / 0 references, 2801 nodes (2451 leaves, 350 subdivided), depth 5, 6 LODs, 16-bit params, source=trainer, format=nevs-v1, selection=balanced, generations=5, population=10, candidates=50, Pareto=7, error-map max 0.36226, neural guidance delta 1.83518, training 218.647s.
- `neural_lod_mimic` trains one neural student per octree LOD to mimic the original reference SDF with LOD-progressive near-surface weighting, then distills the ensemble into compact analytical FLDD type-14 local quadratic residuals; 2049 nodes (1793 leaves, 256 subdivided), 2044 instructions, 4 primitives, 6 LODs, depth 6, 16-bit params, source=trainer format=nevs-v1 selection=balanced, training 10.161s, error-map max 0.18984. Runtime executes only analytical FLDD instructions (no neural inference).
- `neural_lod_mimic_normal` adds surface-normal vector supervision to the per-octree-LOD neural students (auxiliary normal head) and normal-constrained leaf quadratic refits, then exports the same analytical FLDD type-14 hierarchy; 2049 nodes (1793 leaves, 256 subdivided), 2044 instructions, 4 primitives, 6 LODs, depth 6, 16-bit params, source=trainer format=nevs-v1 selection=balanced, training 37.804s, error-map max 0.18984. Runtime executes only analytical FLDD instructions (no neural inference).
- `neural_lod_mimic_lipschitz` adds analytic 1-Lipschitz/eikonal input-gradient penalties to the normal-aware per-LOD neural students, projects the LOD-0 root to conservative 1-Lipschitz ellipsoid bounds, and refits every internal/leaf quadratic residual node with normal-gradient and 1-Lipschitz hinge constraints, linear octree blending and an audited conservative descriptor Lipschitz bound; 2049 nodes (1793 leaves, 256 subdivided), 2044 instructions, 4 primitives, 6 LODs, depth 6, 16-bit params, source=trainer format=nevs-v1 selection=balanced, training 107.721s, error-map max 0.18984. Runtime executes only analytical FLDD type-14 instructions (no neural inference).
- `neural_evolutionary_lod_mimic` warm-starts the Neural Evolutionary octree hierarchy, distills an NLM multi-ellipsoid LOD-0 root over it, and applies all NLM techniques: normal-aware per-LOD students with 1-Lipschitz/eikonal penalties and coupled adjacent-LOD fine-tuning, conservative root projection, smoothstep C1 spatial blending, multi-pass endpoint/interpolation Lipschitz-hinge residual refits and an audited conservative descriptor lip covering endpoints and interpolated fields; 2801 nodes (2451 leaves, 350 subdivided), 2815 instructions, 8 primitives, 6 LODs, depth 5, 16-bit params, source=trainer format=nevs-v1 selection=balanced, training 384.055s, error-map max 0.36226. Runtime executes only analytical FLDD type-14 instructions (no neural inference).
- `neural_evolutionary_skeleton_lod_mimic` warm-starts the Neural Evolutionary octree hierarchy, constructs the detailed articulated rabbit skeleton (69 joints, 68 bones, 19-vertebra vertebral column, five rib pairs, skull/jaw/snout, two 3-joint ears, forelimbs, hindlimbs and tail with stored head/shoulder/elbow/wrist/hip/knee/hock pose rotations), places 25 shapes around its bones using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with non-uniform scale and quaternion rotations, jointly optimizes the skeleton-anchored LOD-0 root within bounded bone anchor offsets, applies all NLM techniques (normal-aware Lipschitz/eikonal per-LOD students, coupled adjacent-LOD fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 spatial blending, six-pass endpoint/interpolation residual refits and audited conservative descriptor lip) and serializes skeleton JSON + overlay for render/video visualization; 2801 nodes (2451 leaves, 350 subdivided), 2849 instructions, 25 primitives, 6 LODs, depth 5, 16-bit params, source=trainer format=nevs-v1 selection=balanced, training 815.666s, error-map max 0.36226. Runtime executes only analytical FLDD type-14 instructions (no neural inference).
- `neural_evolutionary_mixed_lod_mimic` warm-starts the Neural Evolutionary octree hierarchy, fits a mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with deterministic optimization of non-uniform scales and quaternion rotations to capture sharp features, and applies all NLM techniques (normal-aware Lipschitz/eikonal per-LOD students, coupled adjacent-LOD fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 spatial blending, six-pass endpoint/interpolation residual refits and audited conservative descriptor lip); 2801 nodes (2451 leaves, 350 subdivided), 2833 instructions, 17 primitives, 6 LODs, depth 5, 16-bit params, source=trainer format=nevs-v1 selection=balanced, training 803.229s, error-map max 0.36226. Runtime executes only analytical FLDD type-14 instructions (no neural inference).
- `xdf` (Execution-Aware Predictive Cell Hierarchy, evaluator type 15, format v1.7): 27289 cells (3411 internal, 23878 leaves) in 1007 Morton pages (64 cells/page), 16-bit page-shared quantization, blend delta 0.040, 80469 active coefficients in 49134 pool words; hot paged payload 847.2 KB (31.8 B/cell) + cold OCTREE bounds 1918.8 KB (72.0 B/cell); certified outside/inside leaves=15029/4464, build 4.015s. Finest render: 6.31 field evals/px, 48.77 node visits/px, 6.31 gradient evals/px (analytic gradient reused for normals), 1.06 uncertain-bound steps/px, load/upload 4.44 ms.
- `neural_lod_mimic_lipschitz_interp` extends `neural_lod_mimic_lipschitz` by optimizing the six-LOD cutoff schedule to 0/2/3/4/5/6, using smoothstep C1 octree blending, and jointly minimizing adjacent-LOD linear interpolation blend errors in coupled student fine-tuning and four-pass endpoint/interpolation residual refits, while preserving conservative 1-Lipschitz root/refit constraints and an audited conservative descriptor Lipschitz bound covering interpolated fields; 2049 nodes (1793 leaves, 256 subdivided), 2044 instructions, 4 primitives, 6 LODs, depth 6, 16-bit params, source=trainer format=nevs-v1 selection=balanced, training 297.405s, error-map max 0.18984. Runtime executes only analytical FLDD type-14 instructions (no neural inference).
- `predictive` (predictive, evaluator 8): disk 3255.5 KB vs runtime 8192.1 KB, 4096 blocks of size 8, 8-bit quant, 2 LODs, transform= wavelet= texture= runtimeMode=cache, formatFallback=0, RLE blocks=153, sparse blocks=4096.
- `block_transform` (block_transform, evaluator 9): disk 504.3 KB vs runtime 12288.1 KB, 4096 blocks of size 8, 12-bit quant, 3 LODs, transform=dct wavelet= texture= runtimeMode=cache, formatFallback=0, RLE blocks=0, sparse blocks=4096.
- `gpu_texture` (gpu_texture, evaluator 10): disk 1024.1 KB vs runtime 1024.1 KB, 131072 blocks of size 4, 0-bit quant, 1 LODs, transform= wavelet= texture=bc4_snorm runtimeMode=direct-buffer-bc4, formatFallback=0, RLE blocks=0, sparse blocks=0.
- `lifting_wavelet` (lifting_wavelet, evaluator 11): disk 583.1 KB vs runtime 12288.1 KB, 4096 blocks of size 8, 12-bit quant, 3 LODs, transform=cdf53 wavelet=cdf53 texture= runtimeMode=cache, formatFallback=0, RLE blocks=0, sparse blocks=4096.
- `tensor_train` (tensor_train, evaluator 12): disk 578.6 KB vs runtime 8192.1 KB, 4096 blocks of size 8, 16-bit quant, 2 LODs, transform= wavelet= texture= runtimeMode=cache, formatFallback=0, RLE blocks=0, sparse blocks=0.
- `adaptive` mixes per-region codecs (analytical=114, hybrid=348, recursive=126, predictive=2202, block_transform=1, gpu_texture=200, lifting_wavelet=1, symbol=9, tensor_train=8, direct_fallback=0): 3009 regions (2633 leaves, 376 subdivided), 82956 candidate evaluations, 34332 Pareto sum, dictionary 6 entries (768 B), fallback regions 0, status=bounded_dp, search 7.870s, optimize 1.997s, disk 353.0 KB vs runtime 506.8 KB.
- `adaptive` 2.0 (mode G): calibrated GPU cost model (vulkan-timestamp-microbenchmark, validation R² 0.9830, MAE 0.0342 ns), 10-objective local/global Pareto frontiers (79234 local frontier entries, 83240 global states, beam 16, root frontier 16), regional feature descriptor (3009 regions), execution grouping (161 homogeneous pages, 8 families, 349.2 KB hot runtime field + 258.6 KB cold metadata), gradient/blending-safe bounds (C1=3009, gradient-safe=3009, topology-safe=2861, quantization-safe=3009, conservative fallbacks=19), LOD schedule [0,2,3,4,5], mean LOD max error 0.07495.
- Visual renders and reference-vs-compressed difference maps for each algorithm are in `docs/report/figures/algorithms` (`<name>_render.png`, `<name>_diff.png`, and `<name>_lodmap.png` for multi-LOD representations). Manual per-LOD renders for every exported level of every algorithm (98 images across all 25 assets) are in `docs/report/figures/lod` (`<name>_lod<level>.png`).

