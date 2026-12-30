# SDF Compression Algorithms — Investigation and Implementation

This document summarizes the algorithms investigated and the subset implemented in this
repository, with measured results on the Stanford bunny (`rabbit.obj`). A full scientific
treatment with equations, citations, public-domain figures, and plots is in
[`report/technical_report.pdf`](report/technical_report.pdf) — the single unified scientific paper integrating all specialist design and benchmark sections plus complete algorithm/all-LOD picture galleries (source:
[`report/technical_report.tex`](report/technical_report.tex), bibliography:
[`report/references.bib`](report/references.bib)). The raw measured benchmark is in
[`ALGORITHM_BENCHMARK.md`](ALGORITHM_BENCHMARK.md) and `assets/algorithms/comparison.json`.

## Implemented representations (selectable with `--algorithm`)

| Name | Idea | LODs | Storage / payload | Primary references |
|---|---|---:|---|---|
| `none` | No compression: dense 128³ FP32 grid, trilinear GPU lookup | 1 | 8,192.1 KB field (8,193.1 KB core) | baseline |
| `uniform16` | Dense 128³ FP16 grid, trilinear GPU lookup | 1 | 4,096.1 KB field (4,097.1 KB core) | IEEE 754-2019 |
| `deflate16` | FP16 grid compressed with zlib/DEFLATE on disk, inflated at load | 1 | 3,181.5 KB stored → 4,096.1 KB runtime | RFC 1950/1951 |
| `narrowband` | Sparse 8³-cell bricks intersecting a ±0.10 surface band; FP16 corners + brick sign bitmap + 32³ FP16 far-field proxy | 1 | 2,336.1 KB field (1,582 / 4,096 bricks + 64 KB proxy) | Narrow-band level sets (DT-Grid, H-RLE, OpenVDB, Nielsen et al. 2007) |
| `wavelet` | Sparse 3D Haar/Walsh–Hadamard wavelet: 26-neighbour detail-cell dilation, presence bitsets, popcount prefix ranks, per-level int8 details, threshold 0.0038 | 5 (cutoffs 3–7) | 1,910.1 KB field (268,691 of 299,593 detail cells) | Haar 1910; Mallat 1989; Laney et al. 2002; Jones 2004 |
| `recursive` | Parent-predicted octree of quantized local models (constant/linear/quadratic/windowed spectral/root CSG); smooth octant blending; certified classification/bounds; memory budget | 5 (cutoffs 0,2,3,5,6) | 3,570.6 KB core: 1,233.1 KB FLDD descriptors+coeffs (155,366 coefficients, 29,161 descriptors) + 2,335.2 KB octree/bounds | Recursive SDF correction; ADF/octree ideas (Frisken 2000; Museth 2013); GPU FFT spectral guidance |
| `self_optimizing` | Self-optimizing function-discovery tree: per-region automatic choice of analytic primitive/composed CSG, linear/quadratic, local cosine spectral, Haar/WHT trilinear cell, or root expression; Pareto rate-distortion selection; bounded global hierarchy optimization; canonical shared templates; certified vs empirical bounds; Lipschitz-aware stepping | 5 (cutoffs 0,2,3,5,6) | 4,070.8 KB core: 1,691.5 KB FLDD descriptors+deduplicated coeff pool (272,238 logical coefficients, 29,681 descriptors) + 2,376.8 KB octree/bounds + 1.4 KB expression | Modular mathematical function discovery; parent-predicted residuals; Pareto/rate-distortion optimization; ADF/octree/spectral/wavelet ideas |
| `symbol` | JPEG-inspired learned SDF symbol dictionary: reference patches clustered into 4³ reconstructed block symbols and sparse 3³ cosine transform-domain symbols; regions reference shared symbols through signed-permutation/quaternion rotation, offset, amplitude and optional progressive sparse 4³ DCT residual layers; local block, quadratic and root coarse-block fallbacks; bounded global dictionary splitting/pruning/merging/reassignment; certified vs empirical bounds | 5 (cutoffs 0,3,4,5,6) | 650.9 KB core: 6.1 KB dictionary headers+coeffs (52 symbols: 30 block, 22 cosine) + 259.5 KB node fallback/residual coeff words (3,745 descriptors) + 299.9 KB octree/bounds; stored disk 350.0 KB zlib ↔ 435.1 KB runtime words | JPEG/DCT transform coding (Ahmed 1974; Taubman 2002), vector quantization/dictionary learning, adaptive SDFs (Frisken 2000; Museth 2013), gradient-aligned quaternion transforms |
| `predictive` | Causal/adaptive block predictor codec (8/10/12/16/24-bit residuals, first-order/linear/gradient/second-order predictors, RLE/zero-run and optional zlib disk streams, progressive residual layers) with compact disk blocks and deterministic FP16 runtime cache | 1–3 layers | compact bitstream descriptors+pool on disk ↔ per-LOD FP16 cache at runtime | Vector prediction/DCPCM; Taubman & Marcellin 2002 |
| `block_transform` | Block-adaptive 3D DCT-II/Haar/lifting transform with frequency quantization matrix, surface-aware sparse coefficient selection, sparse index/coefficient coding and progressive layers | 1–3 layers | sparse quantized coefficients+indices on disk ↔ per-LOD FP16 cache | JPEG/3D DCT (Ahmed 1974); wavelet/source coding |
| `gpu_texture` | Hardware BC4_UNORM / BC4_SNORM 4×4 slice-block texture codec with exact shader-side BC4 decoding, device Vulkan format capability query, affine scale/offset and fallback metadata; direct buffer-backed GPU decoding without dense cache | 1 | 8 bytes per 4×4 slice block | BC4/DXT-style block textures; GPU texture compression |
| `lifting_wavelet` | Multilevel separable CDF 5/3, CDF 9/7 or Haar lifting blocks with symmetric/periodic boundaries, surface-aware sparse selection, adaptive scaling, quantization and progressive layers | 1–3 layers | sparse lifting coefficients on disk ↔ per-LOD FP16 cache | Sweldens 1998; Cohen–Daubechies–Feauveau 1992 |
| `tensor_train` | Per-block TT-SVD low-rank tensor trains with adaptive ranks, quantized cores, rank-refinement progressive LODs and selectable direct GPU contraction or cache runtime | 1–3 layers | quantized TT cores on disk ↔ direct float cores or per-LOD FP16 cache | Oseledets 2011 |
| `adaptive` | Adaptive Compression 2.0 calibrated multi-objective multi-codec hierarchy (FLDD type 13 v2, legacy v1 compatible): Vulkan-timestamp cost model with held-out validation and portable fallback, 14-field regional features, bounded diverse portfolio over analytical/hybrid/XDF-style recursive constant-linear-quadratic/predictive/block-transform/BC4/lifting/wavelet/symbol/tensor-train/fallback families, complete 10-objective local Pareto records, deterministic bounded-beam global hierarchical optimization over child frontiers and internal coarse choices, shared dictionary pruning/frequency-sorted lookup, homogeneous 256-word execution pages with page metadata and hot/cold accounting, LOD-aware cutoff schedule, gradient/blending/topology/quantization safety bounds and smooth mixed-codec blending | up to 5 (LOD-aware schedule) | adaptive descriptors (16 words/node, v2 flags) + pruned dictionary + compact payloads packed into homogeneous 256-word pages; deterministic grouped runtime payloads; calibration metadata stored separately under assets/calibration/ | Recursive/adaptive SDFs; rate–distortion/multi-objective optimization; Pareto frontiers; symbol dictionaries; low-rank/tensor approximation; hardware-calibrated execution costs |
| `analytical` | Shared primitive dictionary + postfix CSG expression graph (10 primitives, 19 ops), no residuals | 1 | 2.5 KB core (1.4 KB expression) | Ricci 1973; constructive solid geometry |
| `hybrid` | Analytical expression as LOD 0 + adaptive octree (60,641 nodes) with progressive shared-vertex trilinear residuals, spectral guidance, symmetry folding | 5 (depth cutoffs 0,3,4,5,6) | 6,753.2 KB core (1,894.7 KB residuals + 4,856.0 KB octree/bounds) | ADFs (Frisken et al. 2000); level sets (Osher & Fedkiw 2003); Museth 2013 |
| `neural_evolutionary` | Standalone neural-guided hybrid evolutionary trainer (NumPy/PyTorch, exact triangle-BVH dataset with curvature/thin/cavity sampling, neural proposal field + classifier guidance, selectable NSGA-II/NSGA-III/MOEA-D, CMA-ES/DE/Adam/L-BFGS continuous refinement, UCB1/Thompson/contextual mutation, MAP-Elites/novelty/islands/historical Pareto archives, SIREN/hash-MLP/ensemble, active learning/multi-fidelity/LOD/topology-aware quantization-aware fitness, compression-aware simplification, adaptive exact-probe refinement, Pareto/LOD exports) producing a hierarchical analytical expression tree evaluated by FLDD type 14 on the GPU with no runtime neural inference | 6 (cutoffs 0–5 at depth 5) | 471.6 KB core (229.9 KB FLDD type-14 descriptors/instructions/params + 240.7 KB octree/bounds); 2,801 nodes, 2,803 instructions, 2 root primitives + 2,800 local quadratic residuals | Neural-guided evolutionary program synthesis; analytical SDF primitives/CSG; multi-objective/quality-diversity optimization |
| `neural_lod_mimic` | New neuronal distillation algorithm: trains one compact neural student per octree LOD against the original exact-triangle SDF with LOD-progressive near-surface weighting, uses student disagreement to guide adaptive octree refinement, and distills local quadratic residuals into a progressive analytical FLDD type-14 hierarchy (2,049 nodes, 4 primitives, 6 LODs) with no runtime neural inference | 6 (cutoffs 0, 1, 2, 4, 5, 6) | 345.1 KB core (168.0 KB FLDD type-14 descriptors/instructions/params + 176.1 KB octree/bounds); 1,793 leaves, 256 subdivided, 2,044 instructions; runtime executes analytical FLDD type 14 only | Per-LOD neural SDF distillation; neural-guided adaptive octree refinement; analytical executable SDF compression |
| `neural_lod_mimic_normal` | Normal-aware per-octree-LOD neural SDF mimic: auxiliary surface-normal head per neural student plus normal-constrained leaf quadratic residual refits against 60,000 exact surface samples and 30,000 near-surface probes (2,049 nodes, 4 primitives, 6 LODs) with no runtime neural inference | 6 (cutoffs 0, 1, 2, 4, 5, 6) | 345.1 KB core (168.0 KB FLDD type-14 + 176.1 KB octree/bounds); improves finest surface RMS 0.001693→0.001486, max 0.008400→0.008984, normal 10.92°→9.79°, IoU 1.0000 | Neural surface-normal distillation; value+gradient leaf refit; analytical executable SDF compression |
| `neural_lod_mimic_lipschitz` | Lipschitz-constrained normal-aware per-octree-LOD neural SDF mimic: analytic 1-Lipschitz/eikonal student gradient penalties, conservative 1-Lipschitz ellipsoid root, value+normal-gradient+1-Lipschitz hinge refits of all 2,037 residual nodes on 60,000 surface + 30,000 near + 30,555 lattice probes, linear octree blending + residual damping, and conservative audited descriptor lip bound for safe sphere tracing | 6 (cutoffs 0, 1, 2, 4, 5, 6) | 345.1 KB core (168.0 KB FLDD type-14 + 176.1 KB octree/bounds); analytic non-blended gradient max 1.0019/p99 0.9984 (0% >1.05); empirical blended gradient max 1.6634/p99 1.2640 over LODs (finest 1.3553/1.1465), descriptor lip 1.7133; surface RMS 0.004765, max 0.017872, normal 11.39°, IoU 0.9884 | 1-Lipschitz/eikonal constrained neural distillation; conservative root and residual hinge refit; conservative Lipschitz descriptor sphere tracing |
| `neural_lod_mimic_lipschitz_interp` | Interpolation-aware Lipschitz normal-aware per-octree-LOD neural SDF mimic: interpolation-optimized six-LOD cutoffs (0/2/3/4/5/6), smoothstep C1 octree blending, coupled adjacent-LOD linear interpolation blend loss in 80-epoch joint student fine-tuning and four-pass endpoint/interpolation 1-Lipschitz-hinge residual refits (endpoint weight 1.0, interpolation 0.5, lattice 0.85) with conservative 1-Lipschitz root and descriptor lip covering endpoints and interpolated fields | 6 (cutoffs 0, 2, 3, 4, 5, 6) | 345.1 KB core (168.0 KB FLDD type-14 + 176.1 KB octree/bounds); continuous interp mean surface RMS 0.011917→0.006525 (−45.2%), SDF RMS 0.021797→0.010589 (−51.4%); surface RMS 0.001555, max 0.007987, normal 9.09°, IoU 0.9983; descriptor lip 2.6315 | Interpolation-aware neural distillation; coupled adjacent-LOD blend loss; smoothstep C1 blending; multi-pass Lipschitz-hinge refit |
| `neural_evolutionary_lod_mimic` | Neural Evolutionary octree warm start + NLM multi-ellipsoid root distillation + all NLM techniques: six four-output per-LOD students with SDF + normal heads (300 epochs), analytic 1-Lipschitz/eikonal/unit-normal penalties, 120-epoch coupled adjacent-LOD interpolation fine-tuning, conservative root projection (8 flagged conservative 1-Lipschitz ellipsoids), smoothstep C1 spatial blending (delta 0.08), six-pass endpoint/interpolation residual refits over 90,000 surface + 45,000 near + 42,000 lattice/domain probes (2,795/2,798/2,800/2,800/2,800/2,800 fitted; 5/2/0/0/0/0 rejected; 16,793 fits, 7 rejects), and audited conservative descriptor lip 6.8820 covering endpoints and interpolated fields (no runtime neural inference) | 6 (cutoffs 0, 1, 2, 3, 4, 5) | 472.1 KB core (230.4 KB FLDD type-14 + 240.7 KB octree/bounds); 2,801 nodes (2,451 leaves, 350 subdivided), 2,815 instructions, 8 root primitives + 2,800 quadratic residuals; surface RMS 0.001200, max 0.007047, normal 9.22°, IoU 1.0000; continuous interp mean surface RMS 0.094379→0.009563 (−89.9%; vs evolved baseline 0.025506→0.009563, −62.5%) | Neural Evolutionary warm start; NLM root distillation; all Neural LOD Mimic techniques; conservative 1-Lipschitz sphere tracing |
| `neural_evolutionary_mixed_lod_mimic` | Neural Evolutionary octree warm start + mixed-shape LOD-0 root distillation using all nine basic SDF primitive types (3 ellipsoids, 2 spheres, 3 rounded boxes, 2 boxes, 2 capsules, 1 cylinder, 2 cones, 1 torus, 1 plane) with deterministic optimization of non-uniform scale, quaternion rotation, center, shape, amplitude and bias, plus all NLM techniques: six four-output per-LOD students (300 epochs), 120-epoch coupled adjacent-LOD fine-tuning, conservative root projection (3 flagged conservative 1-Lipschitz ellipsoids + 14 1-Lipschitz basic primitives), smoothstep C1 blending (delta 0.08), six-pass endpoint/interpolation residual refits over 90,000 surface + 45,000 near + 42,000 lattice/domain probes and audited conservative descriptor lip 4.1806 covering endpoints and interpolated fields (no runtime neural inference) | 6 (cutoffs 0, 1, 2, 3, 4, 5) | 472.8 KB core (231.1 KB FLDD type-14 + 240.7 KB octree/bounds); 2,801 nodes (2,451 leaves, 350 subdivided), 2,833 instructions, 17 root primitives + 2,800 quadratic residuals; surface RMS 0.001444, max 0.009850, normal 10.60°, IoU 1.0000; continuous interp mean surface RMS 0.091667→0.007069 (−92.3%; vs evolved baseline 0.025506→0.007069, −72.3%) | Mixed-shape analytical root fitting (all nine basic SDF primitives with non-uniform scale and quaternion rotations); Neural Evolutionary warm start; all Neural LOD Mimic techniques; conservative 1-Lipschitz sphere tracing |
| `neural_evolutionary_skeleton_lod_mimic` | Neural Evolutionary octree warm start + rabbit-skeleton-anchored LOD-0 root: detailed 69-joint/68-bone skeleton with 19-vertebra vertebral column (3 sacral, 5 lumbar, 7 thoracic, 4 cervical), five rib pairs, skull/jaw/snout, two 3-joint ears, forelimbs, hindlimbs and tail, stored head/shoulder/elbow/wrist/hip/knee/hock pose rotations and 11 animation rules; 25 shapes placed around named bones using all nine basic SDF primitive types (4 ellipsoids, 3 rounded boxes, 9 capsules, 1 sphere, 3 cones, 1 cylinder, 2 boxes, 1 torus, 1 plane) with 24 non-unit scales and 24 rotated quaternions refined within a 0.12 bone-anchor radius (mean offset 0.0426; loss 2.467e-4), conservative root projection (4 flagged 1-Lipschitz ellipsoids + 21 exact 1-Lipschitz primitives), plus all NLM techniques: six four-output per-LOD students (300 epochs), 120-epoch coupled adjacent-LOD fine-tuning, smoothstep C1 blending (delta 0.08), six-pass endpoint/interpolation residual refits over 90,000 surface + 45,000 near + 42,000 lattice/domain probes and audited conservative descriptor lip 3.6118; skeleton JSON + overlay serialized and drawn in renders and videos (no runtime neural inference) | 6 (cutoffs 0, 1, 2, 3, 4, 5) | 473.4 KB core (231.7 KB FLDD type-14 + 240.7 KB octree/bounds); 2,801 nodes (2,451 leaves, 350 subdivided), 2,849 instructions, 25 root primitives + 2,800 quadratic residuals; surface RMS 0.001318, max 0.008707, normal 9.90°, IoU 0.9983; continuous interp mean surface RMS 0.090009→0.007101 (−92.1%; vs evolved baseline 0.025506→0.007101, −72.2%) | Rabbit-skeleton-guided shape placement (69 joints / 68 bones / 19 vertebrae / five rib pairs / rotated head, arms and legs); skeleton-anchored mixed-shape root fitting; skeleton overlay visualization in renders and videos; Neural Evolutionary warm start; all Neural LOD Mimic techniques; conservative 1-Lipschitz sphere tracing |
| `xdf` | Execution-Aware Predictive Cell Hierarchy (FLDD evaluator type 15, format v1.7): parent-predicted quantized sparse quadratic residuals with adaptive per-cell term masks, deterministic Morton-ordered 64-cell pages, fixed 24-byte cell records, level presence bitsets/prefix ranks and sparse page directories, page-shared 8/16/32-bit quantization scales, packed coefficient pool, bounded state-carrying GPU traversal, smooth sibling blending with blend-gradient term, bounded C1 local extension, analytic gradients reused for normals, certified expanded-cell error/Lipschitz bounds, interval sign classification and conservative safe stepping; specialized lazy-compiled XDF shaders and detailed instrumentation | 4 (depth cutoffs 3/4/5/6) | 2,875.1 KB core: 848.7 KB FLDD paged payload (847.2 KB hot LOD cells; 27,289 cells = 3,411 internal + 23,878 leaves in 1,007 pages; 80,469 active 16-bit coefficients in 49,134 pool words) + ~1,918.8 KB cold OCTREE/BOUNDS selection metadata | Execution-aware predictive cell hierarchy; sparse quadratic parent-predicted residuals; paged GPU runtime; analytic gradients and certified conservative bounds |

All algorithms produce the same versioned `.sdfc` asset format (format v1.7 adds FLDD evaluator type 15 XDF paged runtime payloads plus guarded XDF statistics in `META`/`CDEC`; format v1.6 added FLDD evaluator type 14 neural-evolutionary, neural-LOD-mimic, normal-aware, Lipschitz, interpolation-aware Lipschitz, evolutionary all-NLM, evolutionary mixed-shape all-NLM and rabbit-skeleton evolutionary all-NLM analytical payloads and optional neural metadata; all remain backward compatible with v1.1–v1.6, preserving optional `CDEC` metadata and evaluator types 8–15) and share one GPU runtime evaluator, validation pipeline and interactive editor. The codecs below are registered through `CodecRegistry`; their measured bunny values are from the generated v1.7 `sdfc compare` run (`assets/algorithms/comparison.json`, `docs/ALGORITHM_BENCHMARK.md`): stored/runtime field sizes are 3255.5/8192.1 KB (predictive), 504.3/12288.1 KB (block_transform), 1024.1/1024.1 KB (gpu_texture direct), 583.1/12288.1 KB (lifting_wavelet), 578.6/8192.1 KB (tensor_train), 353.0/506.8 KB (adaptive), 229.9/229.9 KB (neural_evolutionary, plus 240.7 KB octree/bounds) 168.0/168.0 KB (neural_lod_mimic, plus 176.1 KB octree/bounds) and 168.0/168.0 KB (neural_lod_mimic_normal, plus 176.1 KB octree/bounds) 168.0/168.0 KB (neural_lod_mimic_lipschitz, plus 176.1 KB octree/bounds) 230.4/230.4 KB (neural_evolutionary_lod_mimic, plus 240.7 KB octree/bounds) and 231.1/231.1 KB (neural_evolutionary_mixed_lod_mimic, plus 240.7 KB octree/bounds) 231.7/231.7 KB (neural_evolutionary_skeleton_lod_mimic, plus 240.7 KB octree/bounds) and 848.7/848.7 KB (xdf direct paged runtime, plus 1,918.8 KB cold octree/bounds selection metadata); Adaptive 2.0 selected 3009 regions (2633 leaves, 376 subdivided; analytical=114, hybrid=348, recursive=126, predictive=2202, block_transform=1, gpu_texture=200, lifting_wavelet=1, symbol=9, tensor_train=8), 82956 candidate evaluations, 79234 local frontier records, 6 dictionary entries (768 B), 161 homogeneous pages, calibration R² 0.9830, certified near bound 0.31388 vs empirical 0.00597, safe transitions and measured thresholds SATISFIED. The Vulkan device capability query reports BC4_UNORM/BC4_SNORM support on the RADV test device; the benchmark uses `bc4_snorm` with no format fallback.

## Key measured results (AMD RADV Rembrandt, 128³ reference grid, 12,000 validation samples)

| Algorithm | Core KB | Ratio vs grid | Surface RMS | Surface max | Normal mean | IoU | Finest ray ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 8193.1 | 1.00× | 0.000300 | 0.004590 | 4.47° | 1.0000 | 4.25 |
| `uniform16` | 4097.1 | 2.00× | 0.000300 | 0.004590 | 4.47° | 1.0000 | 4.02 |
| `deflate16` | 3182.5 | 2.57× | 0.000300 | 0.004590 | 4.47° | 1.0000 | 3.98 |
| `narrowband` | 2337.1 | 3.51× | 0.000300 | 0.004590 | 4.47° | 1.0000 | 4.31 |
| `wavelet` | 1911.1 | 4.29× | 0.001057 | 0.006452 | 5.35° | 0.9907 | 26.40 |
| `recursive` | 3570.6 | 2.29× | 0.001166 | 0.006015 | 10.75° | 0.9887 | 62.02 |
| `self_optimizing` | 4070.8 | 2.01× | 0.000922 | 0.006015 | 8.69° | 0.9930 | 133.45 |
| `symbol` | 650.9 | 12.58× | 0.001540 | 0.008353 | 9.87° | 0.9870 | 150.74 |
| `analytical` | 2.5 | 3294.82× | 0.028705 | 0.123166 | 42.60° | 0.6900 | 10.33 |
| `hybrid` | 6753.2 | 1.21× | 0.001511 | 0.013071 | 9.13° | 0.9898 | 11.91 |
| `predictive` | 3256.6 | 2.52× | 0.000300 | 0.004590 | 4.47° | 0.9999 | 4.56 |
| `block_transform` | 505.4 | 16.21× | 0.000526 | 0.005066 | 6.08° | 0.9964 | 4.27 |
| `gpu_texture` | 1025.1 | 7.99× | 0.000740 | 0.004749 | 9.27° | 0.9942 | 6.09 |
| `lifting_wavelet` | 584.2 | 14.02× | 0.000670 | 0.005465 | 6.78° | 0.9955 | 4.55 |
| `tensor_train` | 579.7 | 14.13× | 0.000430 | 0.005133 | 5.44° | 0.9984 | 4.70 |
| `adaptive` | 596.4 | 13.74× | 0.001735 | 0.009043 | 8.81° | 0.9826 | 67.57 |
| `neural_evolutionary` | 471.6 | 17.37× | 0.001121 | 0.009030 | 9.45° | 0.9910 | 631.91 |
| `neural_lod_mimic` | 345.1 | 23.74× | 0.001693 | 0.008400 | 10.92° | 0.9860 | 656.78 |
| `neural_lod_mimic_normal` | 345.1 | 23.74× | 0.001486 | 0.008984 | 9.79° | 0.9884 | 669.69 |
| `neural_lod_mimic_lipschitz` | 345.1 | 23.74× | 0.004765 | 0.017872 | 11.39° | 0.9552 | 695.69 |
| `neural_lod_mimic_lipschitz_interp` | 345.1 | 23.74× | 0.001555 | 0.007987 | 9.09° | 0.9862 | 945.57 |
| `neural_evolutionary_lod_mimic` | 472.1 | 17.35× | 0.001200 | 0.007047 | 9.22° | 0.9889 | 1947.11 |
| `neural_evolutionary_mixed_lod_mimic` | 472.8 | 17.33× | 0.001444 | 0.009850 | 10.60° | 0.9878 | 2827.02 |
| `neural_evolutionary_skeleton_lod_mimic` | 473.4 | 17.30× | 0.001318 | 0.008707 | 9.90° | 0.9890 | 3630.91 |
| `xdf` | 2875.1 | 2.85× | 0.001274 | 0.006283 | 9.58° | 0.9889 | 32.62 |

Honest notes:
- `recursive` builds on the CPU over the existing GPU reference SDF grid and reuses GPU spectral analysis, primitive discovery, validation, LOD selection/activation and rendering. Its octree has 29,161 nodes / 25,516 leaves; 25,502 leaves have valid Lipschitz+covering certified error descriptors, 18,048 are conservatively classified (verified with no sign crossings on synthetic test grids), and memory-budget overloads are flagged (`budgetLimited`). Following the Prompt 05 true covering-radius correction the certified upper bounds are valid but very loose (near-surface 0.18133, far-field 0.19625 vs empirical leaf maxima 0.00495 / 0.00410), so the report states `conservative refinement target NOT met` while measured thresholds pass. Smooth blending uses octant weights over a local band δ=0.04 and a bounded shared-memory iterative stack; typical points take a single path, but near-midplane branching plus near-hit finest full-quality fallback make ray time slower than hybrid/wavelet (see compare JSON traversal/evaluation/bandwidth metrics). Timings on the shared test machine vary with external load.
- `self_optimizing` also builds on the CPU over the reference grid and shares the spectral/primitive
  discovery, validation, LOD and runtime plumbing. Its octree has 29,681 nodes / 25,971 leaves;
  29,680 nodes carry valid Lipschitz+covering certified error bounds and one expression root is
  explicitly empirical-only, while 20,265 leaves are conservatively classified (verified with no
  sign crossings on test grids). Certified bounds are valid but very loose after the corrected true
  covering radius (near-surface 0.17744, far-field 0.19625 vs empirical leaf maxima 0.01042 / 0.00943), so the report states
  `conservative refinement target NOT met` while measured thresholds pass. Canonical template
  sharing is exact-equality based (0 shared on the bunny; 24--71 templates with 416--1,352 B saved
  on synthetic repeated/symmetric cases). Multi-family type dispatch, Lipschitz-aware stepping and
  near-hit fallback make rendering slower than hybrid/wavelet (see compare JSON traversal,
  evaluation, fallback and bandwidth counters); batching/tighter local bounds are future work.
- `symbol` is a deterministic learned dictionary of normalized local SDF patterns. On the bunny its
  dictionary has 52 entries (30 reconstructed 4³ blocks, 22 sparse 3³ cosine entries, 6.1 KB total)
  shared by 1,391 referenced nodes (1,255 block + 136 cosine; maximum symbol usage 112) while 1,200
  local/root coarse-block fallbacks and 1,154 quadratic fallbacks cover irregular/far-field regions;
  1,391 dictionary nodes use additive residual layers (4 with 1 layer, 187 with 2, 1,200 with 3) and
  all 3,745 nodes have certified Lipschitz+covering bounds (certified near 0.2564 / far 0.2097 vs
  empirical leaf max 0.0040 / 0.0040, so `conservative refinement target NOT met` is reported while
  measured thresholds pass). It has the smallest accurate core among all multi-LOD compressed
  algorithms (650.9 KB, 12.58× vs grid), but its multi-family type dispatch, conservative stepping,
  near-hit fallback and 4³ residual/DCT evaluation make ray marching the slowest measured (final
  shared-load run 203.5 ms finest / 156.7 ms auto, 17.18 avg steps, 15.70 model evals, fallback hit
  fraction 1.0 because certified bounds exceed the empirical fallback threshold). Dictionary
  optimization is bounded greedy (split 16, pruned 12, reassigned 15, merged 0 at default tolerance;
  tighter/looser merge tolerance is configurable); disk payload is zlib-compressed (350.0 KB stored
  vs 435.1 KB runtime words). Synthetic tests cover sphere, box, rounded box, capsule, cylinder,
  torus, thin slab, high-curvature, disconnected, repeated, symmetric and irregular smooth geometry.
- `neural_lod_mimic` is a distinct per-octree-LOD neural distillation codec (FLDD evaluator type 14, alias `lod_mimic`/`neural_mimic`/`nlm`). On the bunny it has 2,049 nodes (1,793 leaves, 256 subdivided), 4 shared root primitives, 2,044 instructions, 6 LODs at depth cutoffs 0/1/2/4/5/6, core 345.1 KB (23.74× vs grid, 6.82× vs OBJ; 168.0 KB FLDD + 176.1 KB octree/bounds), surface RMS 0.001693, max 0.008400, normal 10.92°, IoU 0.9983, thin recall 0.969, components 2/2, measured thresholds satisfied. Per-LOD validation: surface RMS 0.025758 → 0.025210 → 0.012021 → 0.002273 → 0.001717 → 0.001693. Its per-LOD neural students (6 × 16-feature two-layer tanh MLPs, width 32, 60 epochs) achieve 0.02341 average validation surface RMS; the rabbit artifact warm-starts the hierarchy from the EHSC balanced prior while retraining students and revalidating each LOD. The committed asset's validation and per-LOD metrics come from the deterministic standalone CPU/dense-surface evaluator; fresh GPU imagery and hardware-timestamp timings were measured with the full raymarch pipeline on RADV using the extended type-14 convergence budget (1024 primary / up to 256 secondary iterations): 657.57 ms finest, 443.01 ms auto-LOD 480×360, 644.52 ms auto-LOD 640×480, avg selected LOD 3.55. Certified bounds are not available (empirical/local bounds: near 0.02912, far 0.06954), and LOD transition blending is marked unsafe/untested (discrete switching). Full GPU validation can be regenerated on a working Vulkan host via `sdfc compare`.
- `neural_lod_mimic_normal` is the normal-aware neural mode (19th codec, FLDD evaluator type 14, aliases `neural_lod_normal`/`lod_mimic_normal`/`nlm_normal`). Each per-LOD student has four outputs (SDF + unit surface normal) trained with weighted SDF MSE plus normal-vector MSE (200 epochs, normal weight 1.0), and after warm-starting from the Neural LOD Mimic hierarchy, 850 leaf quadratic residuals are refit with value+normal-gradient least squares against 60,000 exact surface samples and 30,000 near-surface probes (gradient weight 0.15, ridge 0.005; 66 leaves rejected by guard, 363 skipped). The committed artifact keeps the identical 345.1 KB core / 2,049 nodes / 4 primitives / 6 LODs and improves surface RMS 0.001693→0.001486, max 0.008400→0.008984, normal mean 10.92°→9.79° (LOD4 8.98°), grad deviation 0.095→0.081, IoU 0.9983→1.0000, thin recall 0.969→0.990; training takes 37.80 s CPU and fresh basic ray time is 669.89 ms finest / 455.18 ms auto-LOD. Glass 8+8 render time is 2079.39 ms. The all-algorithm glass experiment renders all 25 variants with material glass, 8 reflection steps and 8 refraction steps (full table in `docs/ALGORITHM_BENCHMARK.md` section 3b and the consolidated report).
- `neural_lod_mimic_lipschitz_interp` is the 21st codec (FLDD evaluator type 14, aliases `neural_lod_lipschitz_interp`/`lod_mimic_lipschitz_interp`/`nlm_lipschitz_interp`/`nlml_interp`/`nlmli`). It extends `neural_lod_mimic_lipschitz` rather than replacing it with three complementary interpolation-aware changes: (1) an interpolation-optimized six-LOD cutoff schedule **0, 2, 3, 4, 5, 6** that drops the near-redundant depth-1 refinement level (8 octants, which barely moved the root field) so every LOD is closer to the reference and transitions are smoother; (2) **smoothstep C1 octree blending** (`blend_delta 0.15`, linear spatial blending disabled) while the temporal adjacent-LOD blend remains exactly linear; and (3) six four-output per-LOD students that keep their SDF+normal+analytic 1-Lipschitz/eikonal objectives and are then jointly fine-tuned for 80 epochs with a coupled adjacent-LOD linear interpolation blend loss over five fractional α samples (validation mean student interpolation surface RMS 0.042957→0.040699, SDF RMS 0.098993→0.094719). The conservative 1-Lipschitz root and residual scale 1.0 are retained. The refit runs **four passes** over the 60,000 surface + 30,000 near + 30,555 lattice probes with reduced lattice value weight 0.85, adding endpoint-LOD (weight 1.0) and adjacent-LOD (weight 0.5) blend constraints over five α samples to the 2,037 value+normal-gradient+1-Lipschitz-hinge internal/leaf fits; every pass fits 2,037 nodes with 0 rejects (8,148 fits total; analytic non-blended gradient max 1.0020, p99 0.9984, 0% >1.05 on 121,955 samples). Continuous validation interpolation across all adjacent pairs and nine α samples improves mean surface RMS from 0.009104 to 0.006525 before→after refit on the optimized schedule (−28.3%), and versus the previous Lipschitz NLM (0.011917→0.006525, −45.2%); mean SDF RMS goes 0.016004→0.010589 (versus 0.021797, −51.4%). Per-pair surface RMS changes 0.017457→0.015759 (L0→L1 at depths 0→2), 0.010872→0.008263 (2→3), 0.006704→0.004067 (3→4), 0.005379→0.002423 (4→5), 0.005109→0.002113 (5→6). The interpolated-field gradient audit is max 2.3614 (p99 1.5624, >1.05 fraction 13.89%); the endpoint audit max is 2.5549 at LOD 1 (finest 2.0583), covered by the exported conservative descriptor lip **2.6315** (1.03 × max); sphere tracing uses `d/lip`. Finest dense validation gives surface RMS 0.001555, max 0.007987, mean 0.001140, normal 9.09°, grad dev 0.1110, IoU 0.9983, thin recall 0.969, SDF RMS 0.003988 / max 0.028996, thresholds SATISFIED; per-LOD surface RMS 0.020528→0.011090→0.004110→0.002047→0.001544→0.001555, normal 34.40°→25.43°→16.59°→12.27°→10.38°→9.09°. Same 345.1 KB core (23.74× vs grid, 6.82× vs OBJ), 2,049 nodes (1,793 leaves, 256 subdivided), 4 root primitives, 2,044 instructions, 6 LODs at cutoffs 0/2/3/4/5/6, 168.0 KB FLDD + 176.1 KB octree/bounds, 354.6 KB on disk. Training takes 297.41 s CPU (2.9 s mesh/BVH, 24.7 s students including coupled fine-tuning, 167.6 s four-pass refit, 62.5 s evaluation); fresh GPU basic times are 119.92, 369.23, 612.51, 841.53, 945.31 and 945.63 ms per LOD, 944.92 ms finest render, 628.43 ms auto-LOD at 480×360 (avg LOD 3.43), 945.81 ms auto 640×480, 3763.39 ms glass 8+8. The trainer exposes `train-lod-mimic-lipschitz-interp` (alias `lod-mimic-lipschitz-interp`) with `--interp-weight`, `--interp-epochs`, `--interp-lr`, `--interp-alphas`, `--interp-refit-weight` (default 0.5), `--interp-endpoint-weight` (default 1.0), `--interp-refit-passes` (default 4), `--interp-eval-alphas`, `--interp-mode`, and `--lipschitz-domain-weight` (default 0.85 for this variant); the codec accepts `--algorithm neural_lod_mimic_lipschitz_interp` and `--neural-model`. Full per-pair and alpha details are in `models/rabbit_lod_mimic_lipschitz_interp/` and the consolidated report.
- `neural_evolutionary_lod_mimic` is the 22nd codec (FLDD evaluator type 14, enum 21, aliases `neural_evolutionary_nlm`/`evolved_lod_mimic`/`evolved_nlm`/`nevo_lod_mimic`/`nevo_nlm`/`nelm`, trainer `train-neural-evolutionary-lod-mimic`). It warm-starts the committed Neural Evolutionary octree hierarchy (`models/rabbit_evolved/model.json`: 2,801 nodes, depth 5, 6 LODs at cutoffs 0/1/2/3/4/5) and distills an NLM multi-ellipsoid LOD-0 root (8 ellipsoids, all flagged `FOLD_LIPSCHITZ_ELLIPSOID`; root audit gradient max 0.9985, p99 0.9309, violation fraction 0) while retaining the evolved residual octree. It applies all NLM techniques: six four-output per-LOD students (SDF + unit normal) trained 300 epochs with analytic 1-Lipschitz/eikonal + unit-normal penalties; 120-epoch coupled adjacent-LOD linear-interpolation fine-tuning (student validation mean interpolation surface RMS 0.039445→0.037547, SDF RMS 0.091439→0.088006); smoothstep C1 spatial octree blending (`blend_delta 0.08`, temporal LOD blending stays linear); and a six-pass internal/leaf residual refit with value + normal-gradient + 1-Lipschitz hinge rows plus endpoint (weight 1.0) and interpolation (weight 0.5) blend constraints over 90,000 surface + 45,000 near-surface + 42,000 lattice/domain probes (lattice weight 0.85, five α samples). Passes fit 2,795/2,798/2,800/2,800/2,800/2,800 of 2,800 nodes (5/2/0/0/0/0 rejected; 16,793 fits, 7 rejects) in 302.0 s; the non-blended analytic audit after refit has gradient max 1.0020, p99 0.9978, 0% >1.05 over 178,400 samples. Dense-surface finest validation: surface RMS 0.001200, max 0.007047, mean 0.000903, normal 9.22°, grad dev 0.1495, IoU 1.0000, thin recall 0.958, SDF RMS 0.004636 / max 0.052065, thresholds SATISFIED; per-LOD surface RMS 0.017003→0.015748→0.009016→0.003943→0.001921→0.001200 and normal 42.54°→39.35°→32.01°→22.42°→13.46°→9.22°. Continuous interpolation validation over all five pairs and nine α samples improves mean surface RMS 0.094379→0.009563 before→after refit (−89.9%) and mean SDF RMS 0.105135→0.022883 (−78.2%); versus the pure evolved baseline (0.025506 mean surface RMS, 0.029240 SDF RMS) final surface RMS is −62.5% and SDF RMS −21.7%, with after-refit per-pair surface RMS 0.018209, 0.014463, 0.008429, 0.004362, 0.002350. Endpoint blended audit max is 6.6816 at LOD 2 (finest 3.9879) and interpolated audit max 5.5961 (p99 2.0795, >1.05 fraction 11.90%); conservative descriptor lip 6.8820 covers both. Training takes 384.05 s CPU (2.9 s mesh/BVH, 33.4 s students, 2.8 s NLM root fit, 302.0 s six-pass refit, 23.7 s evaluation); fresh GPU basic times 684.11, 719.21, 931.08, 1311.86, 1740.81 and 1948.09 ms per LOD, 1947.56 ms finest, 1301.55 ms auto-LOD at 480×360 (avg LOD 4.28), 1945.74 ms auto 640×480, 5489.62 ms glass 8+8. Complete per-LOD and interpolation figures are in `models/rabbit_neural_evolutionary_lod_mimic/` and the consolidated report.
- `neural_evolutionary_mixed_lod_mimic` is the 23rd codec (FLDD evaluator type 14, enum 22; aliases `neural_evolutionary_mixed_nlm`/`evolved_mixed_lod_mimic`/`evolved_mixed_nlm`/`nevo_mixed_lod_mimic`/`nevo_mixed_nlm`/`mixed_shape_nlm`/`mixed_nlm`/`nevo_mixed_shapes`, trainer `train-neural-evolutionary-mixed-lod-mimic`). It warm-starts the committed Neural Evolutionary octree (`models/rabbit_evolved/model.json`; 2,801 nodes, 6 LODs at cutoffs 0/1/2/3/4/5) and fits a mixed-shape LOD-0 root with all nine basic SDF shape types: 3 ellipsoids, 2 spheres, 3 rounded boxes, 2 boxes, 2 capsules, 1 cylinder, 2 cones, 1 torus and 1 smooth-subtracted plane (17 primitives; 17 non-uniform scales and 16 rotated quaternions, 20,000 deterministic hill-climb iterations, k=0.0576, loss 2.827e-4). The mixed root is projected conservatively: 3 ellipsoids flagged `FOLD_LIPSCHITZ_ELLIPSOID`, 14 other exact 1-Lipschitz primitives scaled by min(scale), amplitudes capped at 1; root gradient audit max 1.0000, p99 1.0000, violation fraction 0. It then applies all NLM techniques: six four-output per-LOD students (300 epochs) with 1-Lipschitz/eikonal and unit-normal penalties, 120-epoch coupled adjacent-LOD interpolation fine-tuning (student validation mean interpolation surface RMS 0.039445→0.037547, SDF RMS 0.091439→0.088006), smoothstep C1 spatial blending (`blend_delta 0.08`; temporal LOD blend remains linear), and six-pass endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refits over 90,000 surface + 45,000 near-surface + 42,000 lattice/domain probes (lattice weight 0.85). Passes fit 2,796/2,798/2,799/2,799/2,799/2,799 of 2,800 nodes (4/2/1/1/1/1 rejected; 16,790 fits, 10 rejects) in 447.1 s; the non-blended analytic audit after refit has gradient max 1.6779, p99 0.9984, violation fraction 0.0003 (about 0.03% >1.05) over 178,400 samples, while the endpoint blended audit max is 4.0588 (LOD 4/5) and the interpolated-field audit max is 4.0588 (p99 1.6016, >1.05 fraction 9.82%). Dense-surface finest validation: surface RMS 0.001444, max 0.009850, mean 0.001036, normal 10.60°, grad dev 0.1197, IoU 1.0000, thin recall 0.969, SDF RMS 0.003443 / max 0.029453, thresholds SATISFIED; per-LOD surface RMS 0.010257→0.010499→0.007876→0.004200→0.002050→0.001444 (coarse LODs improve over the ellipsoid-root Nevo + NLM variant; LOD 1 is slightly above LOD 0 rather than strictly monotone), max 0.040160→0.039993→0.038690→0.020610→0.018878→0.009850, normal 23.84°→23.90°→23.07°→22.44°→16.94°→10.60°, IoU 0.9203→0.9103→0.9369→0.9751→0.9934→1.0000. Continuous interpolation validation over all five adjacent pairs and nine α samples improves mean surface RMS 0.091667→0.007069 before→after refit (−92.3%) and mean SDF RMS 0.095762→0.011358 (−88.1%); versus the pure evolved baseline (surface 0.025506, SDF 0.029240) final surface RMS improves 72.3% and SDF RMS 61.2%; per-pair after-refit surface RMS is 0.011645 (L0→L1), 0.010215 (1→2), 0.006949 (2→3), 0.004084 (3→4), 0.002451 (4→5). The exported conservative descriptor lip is 4.1806 (1.03× max audit), lower than Nevo + NLM's 6.8820, but the 17-primitive mixed root has a higher per-step evaluation cost: fresh GPU basic ray times are 597.37, 879.66, 1299.48, 1919.10, 2498.25 and 2828.03 ms per LOD, 2827.50 ms finest, 1889.84 ms auto-LOD 480×360 (avg LOD 4.28), 2828.04 ms auto 640×480, and 9846.28 ms glass 8+8; it averages 26.23 steps / 41.17 correction evals / 143.47 traversal steps per pixel with 14.58% hits. Training takes 803.23 s CPU (3.0 s mesh/BVH, 52.0 s students, 212.9 s mixed-shape root fit, 447.1 s six-pass refit, 46.7 s evaluation). Complete per-LOD and interpolation figures are in `models/rabbit_neural_evolutionary_mixed_lod_mimic/` and the consolidated report.
- `neural_evolutionary_skeleton_lod_mimic` is the 24th codec (FLDD evaluator type 14, enum 23; aliases `neural_evolutionary_skeleton_nlm`/`evolved_skeleton_lod_mimic`/`evolved_skeleton_nlm`/`nevo_skeleton_lod_mimic`/`nevo_skeleton_nlm`/`skeleton_shape_nlm`/`rabbit_skeleton_nlm`/`skeleton_nlm`/`nesm`, trainer `train-neural-evolutionary-skeleton-lod-mimic`). It warm-starts the evolved octree (2,801 nodes, 6 LODs at cutoffs 0/1/2/3/4/5) and constructs a detailed articulated rabbit skeleton: 69 joints, 68 bones, 19-vertebra vertebral column (3 sacral, 5 lumbar, 7 thoracic, 4 cervical), five rib pairs, skull/jaw/snout, two 3-joint ears, forelimbs (shoulder/elbow/wrist/paw), hindlimbs (hip/knee/hock/foot/toe) and tail, with stored pose quaternions rotating the head (yaw 12°, pitch −6°, roll 4°), shoulders/elbows/wrists and hips/knees/hocks, plus 11 animation rules. It places 25 shapes around named bones using all nine basic SDF types: 4 ellipsoids, 3 rounded boxes, 9 capsules, 1 sphere, 3 cones, 1 cylinder, 2 boxes, 1 torus and 1 smooth-subtracted plane, with 24 non-unit scales and 24 rotated quaternions; 12,000 deterministic hill-climb iterations keep every center within 0.12 of its bone anchor (25/25 anchored, mean offset 0.0426, max 0.119999; k=0.03594, loss 2.467e-4 from initial 4.369e-3; 69.0 s) and the root is projected conservatively (4 flagged `FOLD_LIPSCHITZ_ELLIPSOID` ellipsoids + 21 exact 1-Lipschitz primitives; root gradient max 1.0000, violation 0). All NLM techniques then run: 300-epoch normal-aware 1-Lipschitz/eikonal students, 120-epoch coupled adjacent-LOD fine-tuning, smoothstep C1 spatial blending (`delta 0.08`), and six-pass endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refits over 90,000 surface + 45,000 near + 42,000 lattice/domain probes (2,797/2,800/2,800/2,800/2,800/2,800 fitted; 3/0/0/0/0/0 rejected; 16,797 fits, 3 rejects; 582.6 s). The post-refit non-blended analytic audit reports gradient max 1.0019, p99 0.9992, violation 0 over 178,400 samples; endpoint blended audit max is 3.5066 at LOD 3 (finest 3.2070, p99 2.0410) and interpolated-field audit max is 3.2070 (p99 1.7011, >1.05 fraction 9.90%), covered by conservative descriptor lip 3.6118. The exported hierarchy has 2,801 nodes (2,451 leaves, 350 subdivided), 25 root primitives, 2,849 instructions, depth 5, 6 LODs at cutoffs 0/1/2/3/4/5, 16-bit params, 473.4 KB core (231.7 KB FLDD + 240.7 KB octree/bounds; 487.5 KB file; 17.30× vs grid, 4.97× vs OBJ) and emits `skeleton.json` + `skeleton.overlay`. Dense-surface validation: surface RMS 0.001318, max 0.008707, mean 0.000953, normal 9.90°, grad dev 0.1245, IoU 0.9983, thin recall 0.958, SDF RMS 0.003763 / max 0.049114, thresholds SATISFIED; per-LOD surface RMS 0.010341→0.009794→0.007477→0.004152→0.001917→0.001318, max 0.042944→0.043815→0.036469→0.025180→0.017316→0.008707, normal 22.64°→22.84°→21.33°→19.08°→13.95°→9.90°, IoU 0.9186→0.9219→0.9402→0.9801→0.9934→0.9983. Continuous interpolation over five pairs and nine α samples improves mean surface RMS 0.090009→0.007101 (−92.1%) and SDF RMS 0.093140→0.010683 (−88.5%); versus evolved baseline (0.025506 surface, 0.029240 SDF) final surface RMS is −72.2% and SDF RMS −63.5%; per-pair after-refit surface RMS 0.011621/0.010023/0.007115/0.004221/0.002525. Fresh basic GPU ray times are 767.20, 1153.54, 1650.97, 2279.72, 3256.36, 3631.75 ms per LOD, 3632.32 ms finest, 2448.64 ms auto-LOD 480×360 (avg LOD 4.28), 3631.46 ms auto 640×480, and 14805.70 ms glass 8+8. Training takes 815.67 s CPU (2.9 s mesh/BVH, 34.2 s students, 69.1 s skeleton root fit, 582.6 s six-pass refit, 67.5 s evaluation). The skeleton overlay is drawn over basic renders (not diff/LOD maps) and embedded in both Basic and Glass 8+8 MP4 videos; runtime executes only analytical FLDD type-14 instructions with no neural inference. Full per-LOD/skeleton artifacts live in `models/rabbit_neural_evolutionary_skeleton_lod_mimic/` and the unified paper.
- `xdf` is the 25th production codec (FLDD evaluator type 15, format v1.7, enum 24, aliases `execution_aware_predictive`/`execution_aware`/`paged_xdf`). On the bunny it builds 27,289 cells (3,411 internal, 23,878 leaves) in 1,007 Morton-ordered 64-cell pages, with 80,469 active 16-bit page-shared coefficients in 49,134 pool words (848.7 KB FLDD paged payload (847.2 KB hot LOD cells) plus cold OCTREE/BOUNDS selection metadata (~1,918.8 KB) and 2,875.1 KB core (2.85× vs grid, 0.82× vs OBJ), 4 LODs at depth cutoffs 3/4/5/6, build 1.392 s, and certified outside/inside leaves 15,029/4,464. Validation: surface RMS 0.001274, max 0.006283, SDF RMS 0.001161/max 0.005536, normal 9.58°, grad dev 0.071, IoU 0.9889, thin recall 0.987, components 2/1, thresholds SATISFIED; transition blending LOD 2↔3 SAFE (0% sign flips). Certified leaf bounds: near 0.010578 vs empirical 0.010392, far 0.016105 vs empirical 0.015935 (target 0.004 → conservative refinement target NOT met, reported honestly). Finest basic render 32.87 ms (auto 22.79 ms at 480×360, avg LOD 2.53), instrumentation: 6.31 field evals/px, 48.77 node visits/px, 410.00 coefficient loads/px, 6.31 analytic gradient evals/px (equal to field evals, one traversal per normal), 1.06 uncertain-bound steps/px, max depth 6, load/upload 4.76 ms, 3,162,792 B GPU asset buffers; glass 8+8 131.00 ms. Dedicated tests in `tests/test_xdf.py` (20 checks) plus `tests/run_tests.py` XDF integration checks cover synthetic geometry/topology, header/layout/child/mask/scale/bounds invariants, deterministic bytes, malformed payloads, quantization modes, node budgets, classification safety, finite-difference gradients, LOD interpolation, debug modes, glass secondary rays and re-validation.
- `neural_lod_mimic_lipschitz` is the 20th codec (FLDD evaluator type 14, aliases `neural_lod_lipschitz`/`lod_mimic_lipschitz`/`nlm_lipschitz`/`nlml`). Each per-LOD four-output student adds an analytic 1-Lipschitz hinge (`||grad f|| <= 1`, weight 2.0), an eikonal gradient target (0.35) and a unit-normal-head penalty (0.1); the four root ellipsoids are conservative 1-Lipschitz primitives audited at max gradient 0.9999. All 2,037 internal/leaf quadratic residuals are refit top-down with value + normal-gradient rows and a damped-Newton 1-Lipschitz hinge over 343 local probes per node (all 2,037 fitted, 0 rejected), giving analytic non-blended gradient max 1.0019, p99 0.9984 and 0% >1.05 over 121,955 samples. The exported hierarchy uses linear blend weights, blend delta 0.15 and residual scale 0.80; empirical blended gradient audit is max 1.6634 across LODs (finest 1.3553, p99 1.1465, 4.65% >1.05) and the descriptor lip is set to 1.7133 so sphere tracing steps are conservatively bounded for the blended field. The strict 1-Lipschitz constraint is enforced on the individual analytical residual blocks/root; the blended field is honestly reported as Lipschitz-bounded by the conservative descriptor rather than claiming an exact global unit-gradient bound at every blended octree boundary. Finest standalone validation: surface RMS 0.004765, max 0.017872, normal 11.39°, IoU 0.9884, thin recall 0.854, thresholds SATISFIED; 107.72 s CPU training, 696.29 ms finest basic ray, 460.61 ms auto-LOD, 3113.12 ms glass 8+8. Full per-LOD and gradient audit details are in the consolidated report and `models/rabbit_lod_mimic_lipschitz/`.
- `narrowband` stores a 32³ FP16 far-field proxy (64 KB extra) evaluated conservatively (0.95 scale)
  when a brick is absent. Volume SDF RMS is now 0.0201 (max 0.1323; previously 0.1906 / 0.6638
  with constant ±0.10), average ray steps dropped from 6.22 to 3.94, and far-field queries track the
  dense field within ~0.02 at 0.4088 (0.3893 returned). Near-surface stored bricks remain clamped
  to ±0.10.
- `wavelet` applies one 26-neighbour detail-cell dilation pass per level, fixing most visible
  cell-boundary artifacts: surface RMS 0.001057, surface max 0.006452, normal mean 4.11° (was
  16.34°), gradient deviation 0.031, IoU 0.9907; payload grew from 1,506.3 to 1,910.1 KB. Multi-level
  sparse traversal remains ~8× slower than dense trilinear lookup.
- `analytical` alone fails the measured geometry/normal thresholds (0.025 / 35°) and is reported
  as UNSATISFIED.
- `hybrid` satisfies measured thresholds but explicitly reports
  `conservative refinement target NOT met` (conservative near-surface bound 0.02327 vs target
  0.00400); conservative bounds are sampled maxima with a margin, not a formal proof. Its payload
  is dominated by octree metadata/bounds (4.86 MB of 6.75 MB) rather than residuals (1.89 MB).
- Ratios are versus the 8,192,000-byte 128³ FP32 grid; the raw OBJ is 2,352 KB, so dense/grid
  compressed assets can be larger than the raw OBJ (ratio vs OBJ < 1×); the table in
  `ALGORITHM_BENCHMARK.md` reports both ratios.

## Investigation findings: recursive parent-predicted compression (new algorithm)

The recursive algorithm (`--algorithm recursive`, aliases `parent_predicted`/`parent-predicted`) was
specified in the recursive parent-predicted design section integrated into the unified
`docs/report/technical_report.pdf` before implementation. Each region stores the simplest compact local correction relative to the inherited
parent field, $S_{child}=S_{parent}+R_{child}$: candidates are constant (1 coefficient), linear (4),
quadratic (10), windowed tensor-cosine spectral (adaptive mode mask, up to the spectral budget,
modulated by global GPU FFT statistics) and, at the root, the existing GPU-discovered CSG expression
graph. Coefficients are quantized with 8/16/32-bit signed fixed point or FP32 and evaluated exactly
from decoded values; a memory budget is enforced during construction. Conservative classification
outside/inside uses the 5³ lattice covering radius and reference-grid Lipschitz bound; a zero-crossing
region can never be classified. Empirical errors drive model selection/LOD bounds, while a separate
Lipschitz+covering certified upper bound is stored per node. Child regions blend with octant
smoothstep weights over a small band around node midplanes, giving continuous fields across
adaptive-depth boundaries and LOD/transition activation. LOD depth cutoffs use the existing
`lod_select`/`lod_activate` pipeline; evaluation `residualTerms` 0/1/2 truncates model degree,
`reducedPrecision` half-quantizes decoded coefficients, and near-hit full-quality/finer fallback is
controlled per operation. The flattened payload is `FLDD` evaluator type 5 (16-word header, 8-word
descriptors, shared quantized coefficient pool) and v1.2 metadata remains backward compatible with
v1.1 assets.

## Investigation findings: self-optimizing SDF (new experimental algorithm)

The self-optimizing algorithm (`--algorithm self_optimizing`, aliases `self-optimizing`, `selfopt`,
`self`) is an independently selectable experimental implementation specified in
`docs/report/self_optimizing_sdf.tex`. It treats compression as automatic mathematical representation
discovery and rate--distortion hierarchy optimization:
* For each octree region it fits a modular set of candidate families relative to the inherited parent
  approximation: constant, linear, quadratic, adaptive windowed tensor-cosine spectral, Haar/WHT
  trilinear wavelet cells, local analytical primitives (sphere, ellipsoid, box, rounded box, capsule,
  cylinder, cone, torus, plane with local translation/uniform scale), compact two-primitive composed
  analytical functions, and the existing GPU-discovered CSG expression graph at the root.
* Every candidate is evaluated consistently for volume max/RMS error, near-surface/zero error,
  normal angle deviation, gradient magnitude deviation, boundary error, parameter count, exact
  serialized bytes and estimated GPU evaluation cost. Hard constraints reject non-finite/unstable
  gradients, unsafe sign changes away from the zero crossing, excessive boundary error and invalid
  leaf accuracy. A Pareto frontier of non-dominated candidates is recorded per region
  (`candidateCount`, `paretoCount`) and a configurable weighted objective
  $J=\lambda_E E/E_{target}+\lambda_S S/S_0+\lambda_C C/C_0+\lambda_M M/M_0+\lambda_B B/E_{target}$
  selects among non-dominated candidates (balanced/accuracy/size/speed/memory presets plus CLI/UI
  weights).
* Children store only parent-predicted residuals. A bounded dynamic-programming/branch-and-bound
  pass compares optimized leaves against simpler-parent-plus-optimized-children, chooses internal
  parent models by the objective, and compares shared/reused canonical coefficient templates under
  local axis-flip transforms; a post-pass deduplicates coefficient pools and records bytes saved.
  Hard limits cover maximum depth, node count, memory, GPU path evaluation cost, candidate fit time
  and total compression time; when a budget expires the algorithm deterministically stops expanding
  and reports `bounded_heuristic` instead of claiming global optimality (`bounded_dp` when the
  bounded optimization completed).
* Error metadata separates empirical sampled maxima/RMS from Lipschitz+covering upper bounds
  computed from per-family model Lipschitz bounds, the trilinear reference-grid Lipschitz bound,
  local lattice covering radius and quantization-aware decoded parameters; expression-root models
  are explicitly empirical-only. Conservative classification guarantees no zero-crossing region is
  classified inside/outside. Ray marching uses a field-Lipschitz-aware conservative step and falls
  back to the finest full-quality hierarchy near uncertain hits; the certified bound is used when
  usable and otherwise an empirical error margin with fallback is flagged.
* The flattened GPU payload uses `FLDD` evaluator type 6: 16-word header, 10-word descriptors per
  node, deduplicated packed quantized coefficients, shared-memory iterative traversal (no shader
  recursion), smooth octant blending, and type-switched evaluation for all families. Format v1.3
  appends self-optimizing metadata and keeps v1.1/v1.2 assets loadable; malformed self-optimizing
  payloads (bad ids/counts/ranges/steps/parents/expression) are rejected descriptively.
* Editor integration: `self_optimizing` in algorithm selector/comparison, controls for all candidate
  families, budgets, objective weights, Pareto preset, sharing, global optimization, quantization
  and LOD, per-region candidate/Pareto/model/bounds/transform/coefficient/cost inspection, and debug
  modes 13--22 (representation, candidate/Pareto count, bounds, sharing, optimization decision,
  estimated cost, memory, LOD, fallback).

Measured on the Stanford bunny (balanced preset, 12,000 validation samples, 128³ reference grid):
core 4,070.8 KB (2.01× vs uncompressed grid; 4,451.8 KB on-disk file including validation samples),
5 LODs, surface RMS 0.000922, surface max 0.006015, normal mean 8.69°, gradient deviation 0.064,
IoU 0.9930, thin recall 0.992, components 2/2, measured thresholds satisfied, transition validation
safe. The selected model mix is constant 138, linear 840, quadratic 19,440, spectral 3,219,
wavelet/trilinear 6,011, local primitive 26, composed analytical 6, expression 1; 29,681 tree nodes
(25,971 leaves, 3,710 subdivided, 43 depth-limited), 272,238 logical coefficients in a 544,816-byte
unique coefficient pool (plus 1,187,240 bytes of descriptors), 153,291 candidate evaluations,
133,013 Pareto-frontier evaluations, 20,265 conservatively classified leaves, 29,680 certified-bound
nodes and one empirical-only expression node. Global optimization compared 49 leaf-vs-subdivision
alternatives and retained optimized leaves (`bounded_dp`), fit time ~6.32 s and optimization time
~2.77 s; local spectral truncation prediction MAE 0.000222 over 30,073 spectral candidates. Certified
bounds are valid but very conservative after the corrected covering radius (near 0.177443, far 0.196245 vs empirical leaf maxima 0.010421
/ 0.009432), so the report states `conservative refinement target NOT met` while measured thresholds
pass. Shared template reuse is shape-dependent (bunny 0 shared with canonicalization; synthetic
repeated/symmetric cases 24--71 shared nodes with 416--1,352 B saved and 3.4e-5 cross-depth
continuity). Rendering is more expensive than recursive/hybrid (average 8.66 march steps, 32.50
model evaluations/pixel, estimated evaluator traffic 998.1 MB/frame; 133.45 ms finest under the
shared-machine load of the final benchmark run, with auto-LOD 90.53 ms and avg LOD 3.25), reflecting
multi-family branching, conservative stepping and near-hit fallback.

## Investigation findings: JPEG-inspired SDF symbol dictionary (new experimental algorithm)

The symbol algorithm (`--algorithm symbol`, aliases `symbols`, `dictionary`, `codebook`, `sym`) is an
independent implementation specified in `docs/report/sdf_symbol_dictionary_design.tex` (compiled PDF
before implementation). It treats the SDF as a vocabulary of reusable local patterns:
* **Training:** normalized 4³ reference patches are extracted deterministically at several octree
  scales, centered at the local zero plane using mean/gradient translation, and clustered with
  deterministic farthest-first $K$-means, surface-aware distance weighting and adaptive cluster
  splitting up to `symbolMaxSymbols`. Every cluster produces both a quantized reconstructed-block
  symbol (family 0, 4³ normalized values; Approach A) and a sparse 3×3×3 tensor-cosine transform
  symbol (family 1, energy-selected mode mask up to 27 coefficients; Approach B). The rate-distortion
  objective chooses between them per region; bunny statistics show block symbols dominate selection
  (1,255 nodes) with cosine symbols used where smooth spectral patterns win (136 nodes), so the
  implementation supports and measures both rather than assuming one universal family.
* **Matching and transforms:** each region samples a 4³ lattice plus interior 3³ points and 7 gradient
  probes. A rotation-invariant descriptor (amplitude-normalized mean/range/gradient magnitude/
  Laplacian/zero-crossing) shortlists dictionary entries. Matching searches all 48 signed-axis
  permutations/reflections, aligns the permutation gradient to the target gradient with a continuous
  quaternion rotation (quantized signed bytes in descriptor word 11), aligns the zero plane with an
  analytic translation offset (normalized int8 /64, range ±~2) plus local perturbation search, and
  fits a quantized positive amplitude. This preserves local signed-distance meaning; anisotropic
  scaling is intentionally not used. Transform tests on synthetic and bunny data exercise rotations,
  reflections, offsets and amplitudes.
* **Residuals and mixed fallbacks:** after symbol quantization, residual target samples are transformed
  with an orthonormal 4³ DCT-II; selected modes (64-bit mask stored in the pool, up to 64 coefficients
  ordered by importance/ascending mode) are quantized and split into up to three progressive layers.
  The smallest layer satisfying the target or the best rate-distortion objective is chosen; evaluation
  `terms` 0/1/2 truncates within the stored layer independent of geometric LOD. If a region remains
  poorly represented, local 4³ block (normalized residual), quadratic polynomial, or a root coarse
  block fallback (8³ on tight memory, 16³ normally; root block is chosen by best error for LOD0 to
  stabilize transitions) is selected and its fallback reason/decision code recorded. Regions are not
  forced into the dictionary and the mixed strategy is measurable in metadata.
* **Global dictionary optimization:** construction tracks usage and applies bounded global
  splitting (deterministic adaptive growth), near-duplicate merging (configurable tolerance),
  unused-symbol pruning, frequency-descending dictionary ordering and bounded leaf reassignment with
  dictionary amortization; time budgets stop deterministically and report `bounded_greedy`,
  `bounded_heuristic`, `budget_limited` or `disabled`. Splitting/pruning/merging/reassignment counts
  are serialized; dictionary learning is deterministic.
* **Bounds, safety and LOD:** every model stores a local Lipschitz derivative bound (block slopes,
  cosine frequency sum, DCT polynomial derivative bound, fallback derivative bounds) and a
  Lipschitz+covering certified bound separate from empirical error; conservative classification uses
  the covering margin and zero-crossing regions are never classified. Descriptors carry FP16 field
  Lipschitz metadata; ray marching uses certified bounds when usable, otherwise empirical margins with
  finest/full-quality fallback near uncertain hits and explicit fallback flags. Regional absolute
  models replace coarser regions at higher LOD (`0,3,4,5,6` cutoffs for maxDepth6/5 LODs) with smooth
  product-octant spatial blending near midplanes and forced fine-field temporal mixing at the first
  fractional activation boundary; continuity is validated across adaptive-depth faces and temporal
  shifts, and transition validation reports safe.
* **GPU/runtime and format:** `FLDD` evaluator type 7 uses a 16-word header, 12-word descriptors
  (kind/flags/transform/offsets/amplitude/quaternion/residual metadata + pool offset/count/step/
  bounds/cost/candidate metadata), 8-word dictionary entries (family/offset/count/step/Lipschitz/
  mode-mask/error/usage) and a shared packed coefficient pool; bounded iterative traversal uses the
  shared-memory stack with no shader recursion. On-disk payloads support `raw` and `zlib` entropy
  modes; the latter inflates once at load into random-access runtime words (no per-sample entropy
  decoding). Format v1.4 appends symbol metadata and validates dictionary families/counts/masks,
  descriptor kinds, transforms, bounds, coefficient ranges, residual masks, node counts, CRC and
  zlib payloads while keeping v1.1–v1.3 assets loadable.
* **CLI/editor:** full compress/info/validate/render/query/selftest/compare/benchmark/JSON integration;
  CLI flags for symbol targets, dictionary size/patches/iterations/shortlist/coeffs/residual
  terms/layers/quantization/memory/error-weight/merge-tolerance/entropy/family/fallback/global toggles;
  editor controls, per-region dictionary/model inspection and debug modes 23–35 (symbol index,
  frequency, dictionary entry visualization, reconstruction error, original-vs-reconstructed patch
  indicator, residual magnitude, quantization error, boundaries, reuse, encoded storage, evaluation
  cost, certified-vs-empirical error, active refinement level).

Measured on the Stanford bunny (balanced preset, 12,000 validation samples, 128³ grid, default zlib
disk mode): core 650.9 KB (12.58× vs grid; file 1,031.2 KB including validation samples), stored field
350.0 KB zlib vs 435.1 KB runtime words, 5 LODs with monotone refinement: LOD0 surface RMS 0.009053 /
max 0.039097 / normal 18.90° / IoU 0.9167; LOD1 0.003701 / 0.020017 / 13.44° / 0.9685; LOD2 0.001653 /
0.008353 / 10.12° / 0.9851; LOD3 0.001540 / 0.008353 / 9.87° / 0.9870; LOD4 same (tree depth5).
Finest: surface RMS 0.001540, max 0.008353, SDF RMS 0.001218, normal mean 9.87°, gradient deviation
0.081, IoU 0.9870, components 2/2, thin recall 0.9824, thresholds SATISFIED, transition safe. Tree:
3,745 nodes (3,277 leaves, 468 subdivided; depth-limited 0, budget-limited 0), 3,745 descriptors,
52 dictionary entries (30 block/22 cosine, 6,208 B headers+coeffs), 600 training patches, 41,647
candidate matches, 1,255 block + 136 cosine nodes, 1,391 residual nodes (layers L1/L2/L3 = 4/187/1,200),
1,200 local/root block fallbacks, 1,154 quadratic fallbacks, 2,167 classified leaves, 3,745
certified-bound nodes/0 empirical-only, entropy 2.22 bits/node; global optimization: split 16,
pruned 12, merged 0, reassigned 15, status `bounded_greedy` (fit 15.84 s, optimize 0.034 s under
shared load). Certified logical bounds near 0.2564 / far 0.2097 vs empirical leaf max 0.0040 /
0.0040; the report explicitly states the conservative refinement target is NOT met. Runtime is the
slowest measured due to multi-family dispatch, 61.2 avg traversal steps, 17.18 avg march steps, 15.70
model evaluations/pixel, fallbackHitFrac 1.0 (certified bounds exceed fallback threshold) and
estimated traffic 1,334 MB/frame: final shared-load run 203.5 ms finest / 156.7 ms auto (avg LOD 1.83);
timings vary with load. Synthetic tests (sphere, box, rounded box, capsule, cylinder, torus, thin
slab, high-curvature, disconnected/symmetric/repeated, irregular smooth) pass measured thresholds and
topology with shared symbols reused up to 112 regions, cross-depth continuity ≤4.2×10⁻⁵, hard memory
and node budgets enforced, 8/32-bit quantization valid, deterministic FLDD/OCTREE, and 6 malformed
FLDD/CRC cases rejected. Honest tradeoffs: root coarse block adds ~8 KB; certified bounds are very
loose; fallback dominates irregular/far-field cells rather than forcing dictionary fit; ray marching
is slower; dictionary merging is tolerance-based and global reassignment is bounded-sample greedy;
generalization beyond tested meshes and shared dictionaries across assets remain future work.

## Investigation findings: better algorithms and recommended optimizations

Implemented in this pass:
- **Narrow-band far-field proxy**: added a 32³ FP16 coarse distance grid to narrow-band payloads,
  sampled trilinearly with a conservative 0.95 scale in absent bricks. Fixes the constant-band
  far-field error (volume SDF RMS 0.1906 -> 0.0201; max 0.6638 -> 0.1323), reduces average ray steps
  from 6.22 to 3.94, and makes far-field collision/physics queries meaningful at +64 KB.
- **Wavelet detail dilation**: 26-neighbour dilation of significant wavelet cells (one pass per
  level) fixes cell-boundary normal/crack artifacts. Surface max 0.01360 -> 0.00645, normal mean
  16.34° -> 4.11°, IoU 0.9839 -> 0.9907 at +~404 KB (still 4.29× smaller than the uncompressed grid).
- **Reflection normal bug fix**: reflected rays previously evaluated the normal at
  `p + rdir * (rr.t - hit.t)`; fixed to the true reflected hit point `rOrigin + rdir * rr.t` and
  covered by a sampling-effort-3 regression test.
- **Benchmark robustness**: comparisons average 5-frame GPU timestamp batches and take the best of
  three batches to suppress shared-machine load spikes; report text/tables regenerated from the
  measured JSON.

Recommended next algorithms/optimizations (not yet implemented; see the technical report for
references and discussion):
1. **Lorenzo / vector-transform prediction + arithmetic coding** for narrow-band brick values and
   topology (Jones 2004; Ibarria et al. 2003; Nielsen et al. 2007). Values dominate narrow-band
   memory; prediction + entropy coding could reduce payloads further, decoded per brick or at load.
2. **B-spline/lifting wavelets and zerotree/EZW coding** (Sweldens 1998; Laney et al. 2002):
   smoother basis removes residual boundary effects; zerotree coding compresses significance maps
   better than per-level bitsets/prefix ranks.
3. **Compact sparse-brick/trilinear hybrid storage**: hybrid is dominated by 52 B/node metadata and
   per-node per-LOD bounds (4.86 MB of 6.75 MB). Sparse regular bricks, a 32-byte runtime node
   layout, delta/quantized bounds, and compact leaf tables could cut size substantially.
4. **Hardware BC4/RGTC block-compressed textures** for dense/far-field fields: 0.5 byte/voxel
   (~4× smaller than FP16) with hardware trilinear filtering, or as a replacement for the 32³ proxy.
5. **Tensor-train / low-rank far-field decomposition** (Oseledets 2011) combined with sparse
   near-surface residuals for extreme compression.
6. **Neural implicit models** (DeepSDF, occupancy networks, hash encodings) for approximate learned
   models; surveyed only, since they require training and lack deterministic error bounds.

## Investigated but not implemented (future work)
- **Lossless vector-transform / Lorenzo predictors** for narrow-band distance values
  (Jones, WSCG 2004; Nielsen et al., ACM TOG 2007): predict distances from previously coded
  voxels and entropy-code residuals; strong lossless/near-lossless ratios but sequential decode,
  not direct random access. Could be stored alongside narrow-band bricks and decoded on load.
- **Zerotree / EZW-style progressive wavelet coding** (Laney et al., 3DPVT 2002): better
  location coding than our per-cell presence bitsets and prefix ranks.
- **B-spline / lifting wavelets** (Sweldens 1998): smoother reconstruction and fewer boundary
  artifacts than piecewise-constant Haar.
- **Hierarchical RLE / DT-Grid / VDB-style topology codecs** (Houston et al. 2006;
  Nielsen & Museth 2006; Museth 2013): more compact narrow-band topology than our brick lookup.
- **Neural implicit representations** (DeepSDF, Occupancy Networks, NeRF, Neural Geometric LOD,
  Instant NGP): compact learned representations but require training and lack deterministic
  conservative bounds; not claimed as implemented here.

## Runtime optimizations (applied and measured)

The GPU evaluators were profiled and optimized without changing compressed payload layouts or validation
metrics (surface RMS/max/normal/IoU unchanged to printed precision):

1. **Tetrahedral 4-tap normals** in the ray marcher (`evalNormal`) instead of 6 central-difference
   taps: 33% fewer normal field evaluations.
2. **Wavelet evaluator**:
   - levels whose wavelet child cell is shared by all eight trilinear corners are added once
     (common at coarse levels); only non-shared levels evaluate all 8 corners;
   - seven packed int8 coefficients are decoded from 3 words instead of 7 byte loads
     (two guard words appended to the wavelet payload for safe vectorized reads).
3. **Expression evaluator**: compiler-generated CSG graphs are left-deep chains, validated at load
   time; `evalExpression` uses a two-register chain evaluator instead of a dynamically indexed
   postfix stack. Ellipsoid inverse radii are precomputed in unused primitive parameter lanes, and
   the common FP32 residual path avoids copying the eight-corner array.

Back-to-back A/B shader benchmarks on the same 640×480 frame (20-frame GPU timestamp averages):

| Algorithm | Before optimizations | After optimizations | Speed-up |
|---|---:|---:|---:|
| `wavelet` | 10.19 ms | 6.23 ms | 1.6× |
| `hybrid` | 4.15 ms | 2.47 ms | 1.7× |
| `analytical` | 3.45 ms | 1.86 ms | 1.9× |
| `narrowband` | 0.57 ms | 0.50 ms | 1.1× |
| `none` | 0.48 ms | 0.51 ms | ~1.0× (noise) |

Clean best-of-three 5-frame benchmark results (also in the table above and the technical report):
`none` 0.52 ms, `uniform16` 0.62 ms, `deflate16` 0.33 ms, `narrowband` 0.51 ms, `wavelet` 6.96 ms,
`analytical` 2.13 ms, `hybrid` 2.52 ms at 640×480 finest LOD (shared-machine timing variance ~10–30%). Timings on the shared test machine
vary with external CPU/GPU load, so the benchmark uses best-of-three 5-frame batches and reports
the methodology explicitly.

Further optimization opportunities: auto-LOD is already cheaper than finest LOD for multi-LOD assets;
compacting runtime octree nodes to 32 bytes, early traversal termination at active residual depth,
expression specialization/primitive culling, aligned 8-byte wavelet coefficients with shared-memory
caching, and moving the alternative packers/transforms onto GPU compute.

## Commands

```bash
# Compress any single algorithm
./build/sdfc compress --input rabbit.obj --output rabbit_wavelet.sdfc --algorithm wavelet
./build/sdfc compress --input rabbit.obj --output rabbit_nb.sdfc --algorithm narrowband --band-width 0.10
./build/sdfc compress --input rabbit.obj --output rabbit_none.sdfc --algorithm none

# Benchmark every algorithm (writes assets, JSON, Markdown report and per-algorithm images)
./build/sdfc compare --input rabbit.obj --preset balanced \
    --out-assets assets/algorithms --out docs/ALGORITHM_BENCHMARK.md \
    --images docs/report/figures/algorithms

# Real-time GUI comparison (single / split / wipe)
./build/sdfc view --compare-dir assets/algorithms --compare-view split \
    --compare-a hybrid --compare-b wavelet --lod manual --manual-lod 4
```


## Neural evolutionary hierarchical analytical SDF (v1.6)

The `neural_evolutionary` codec (aliases `neural`, `neural_evolution`, `neuroevolution`, `evoneural`;
FLDD evaluator type 14) joins a standalone Python trainer with a pure-FLDD GPU runtime. The trainer
never ships a neural network for inference: it uses a coordinate-conditioned NumPy/PyTorch MLP
(16 engineered/Fourier features, two tanh hidden layers, SDF plus auxiliary normal output) only to
propose initial population geometry and measure neural-vs-random guidance ablation. It loads/normalizes
OBJ meshes, caps boundary loops, builds an exact triangle-BVH closest-point + 3-ray parity SDF query
engine (parallel fork workers for large batches), and generates deterministic multi-strategy
training/validation datasets. NSGA-II evolution optimizes nine objectives (SDF RMS/max, normal error,
primitives, active-path expression complexity, dictionary bytes, serialized bytes, per-query GPU cost
and memory) over hierarchical postfix expression trees containing the nine analytical primitives,
CSG/smooth operators, primitive-template dictionary references and local quadratic residuals.
Structural/continuous mutations, subtree crossover, dictionary extract/reuse/merge/prune, Pareto
exports (`maximum_accuracy`, `balanced`, `maximum_compression`, `minimum_gpu_cost`, `minimum_memory`,
`custom_budget`), checkpoints, resume/pause/stop and a stdlib HTTP visualization dashboard are included.

Dataset sampler version 3 uses balanced solid interior/exterior volume sampling and explicit
stratum weights (35% solid-volume mass), and all neural architectures use a balanced solid SDF +
near-surface + sign-margin geometry loss rather than surface-only emphasis.

Multi-generation evolution evaluates every offspring before survivor selection, preserves champion
elites for balanced/accuracy/lowest-error/fewest-primitive/smallest-size trade-offs, adds targeted
accuracy and parsimony challenger offspring plus always-on semantics-preserving simplification,
records monotonic per-generation error/parsimony/fitness history with improvement flags, and feeds
offspring mutation outcomes back to the adaptive mutation learner. `history` includes the final
selected generation; default runtime is 600 s with 6 generations.

Adaptive refinement splits the highest-priority octree leaves and fits regularized weighted
ten-coefficient local quadratics relative to the accumulated parent field. Each child uses balanced
dataset points, a deterministic 27-point quadratic design evaluated through exact triangle-BVH
probes (prefix 15/9 under tight budgets, cached and bounded by `--probe-budget`) and dense exact
zero-level surface samples drawn directly from mesh triangles whose combined per-cell weight is
capped relative to local solid/probe mass. Sign-violating confident samples are upweighted in IRLS
refits, a homogeneous-sign stencil guard rejects phantom sign islands, and corrections that worsen
occupancy sign errors or weighted error fall back to inheritance. `evaluate_metrics()` reports
solid `volume_rms`, interior/exterior RMS and sign-mismatch/volume-sign-accuracy metrics used by
fitness, Pareto accuracy, custom-budget and multi-fidelity promotion selection. Training and
independent validation metrics are reported separately. The trainer writes compact `.nevs` binaries (96-byte
header + JSON metadata + FLDD words + per-node records), JSON models, independent LOD variants
(`lods/lodX.nevs` with compact summaries), Pareto variants, training summary and checkpoint.

The C++ builder imports `.nevs`/model directories (`--neural-model`, `--neural-pareto`), verifies the
domain against the reference grid, validates every descriptor/instruction stack/parameter range/
dictionary entry/bound/parent-child relation and packs FLDD type 14 (16-word header, 12-word node
descriptors, 4-word postfix instructions, 8-word primitive-template dictionary entries, 16/32-bit
parameter pool). Without a model, or with `--builtin-neural`, it builds a deterministic hierarchy from
the reference grid. `shaders/common/neural_field.glsl` evaluates absolute root expressions plus
relative corrections along bounded ancestor chains, primitive/dictionary/polynomial leaves, bounded
shared-memory stacks (16 values, 64 invocations/workgroup) and smooth octant blending with LOD
activation. The runtime requires no Python/PyTorch/ONNX. Format v1.6 appends backward-compatible neural
statistics to `META` and optional `CDEC`; malformed NEVS/FLDD payloads are rejected descriptively.
CLI `train-neural` invokes the trainer; `inspect-neural` reports the NEVS header/metadata; the editor
adds algorithm #17, neural controls, per-node/dictionary inspection and debug modes 42–48 (family,
complexity, dictionary reuse, refinement/error heatmap, candidate/Pareto count, storage, cost/bounds).

Measured on the bunny (committed `models/rabbit_evolved`, 5 generations, population 10, 50 candidates,
7 Pareto solutions, 1,400/800 samples, 45 epochs, target 0.003, 42,000 probes, 218.6 s CPU training,
neural guidance Δ = 1.835): 2,801 nodes (2,451 leaves, 350 subdivided), depth 5, 6 LODs, 2,803
instructions (2 root primitives + 2,800 quadratic residuals), zero dictionary entries on this run,
16-bit parameters, 471.6 KB core (17.37× vs grid), surface RMS 0.001121 / max 0.009030, normal mean
9.45°, IoU 0.9910, thin recall 0.992, volume SDF RMS 0.002938, measured geometry/normal thresholds
SATISFIED. LOD surface RMS decreases 0.1038 → 0.0612 → 0.0101 → 0.00435 → 0.00186 → 0.00112.
Topology components count as 2/1 while IoU > 0.99; conservative leaf bounds are labelled empirical
(near 0.0508 / far 0.0594 vs 0.004 target, conservative target NOT met); validated LOD4–5 transition
blending is unsafe and falls back to discrete switching. Fine ray time is 632.32 ms / auto 426.40 ms
(avg LOD 4.28) because the empirical bounds trigger near-hit fallback; standalone trainer unit tests
and C++ neural integration/negative tests cover the pipeline.

## Neural LOD Mimic — per-octree-LOD neural SDF distillation (v1.6)

The `neural_lod_mimic` codec (aliases `neural_lod`, `lod_mimic`, `neural_mimic`, `nlm`; the 18th
registered algorithm, FLDD evaluator type 14) is a new neuronal compression algorithm whose
training objective is to mimic the original exact-triangle SDF at every octree LOD while directly
minimizing SDF error. It reuses the analytical FLDD type-14 runtime, so runtime ray marching
performs **no neural inference**; all neural students are training-time teachers and refinement
guides. The distinct algorithm ID, codec name, metadata, trainer (`tools/neural_sdf_trainer/lod_mimic.py`)
and per-LOD outputs are separate from `neural_evolutionary`.

* **Per-LOD neural students:** the trainer builds a mixed original-SDF dataset (balanced
  interior/exterior + surface samples, exact zero-level surface samples, and exact near-surface
  probes at 0.004--0.045 normal offsets) and trains one compact 16-feature, two-hidden-layer tanh
  MLP student per octree LOD depth cutoff (width 32, Adam, 60 epochs; `--lod-heads`, `--hidden`,
  `--epochs`, `--lr`). The loss is weighted MSE against the original reference SDF with the balanced
  solid-volume mass retained (35% volume share); finer LODs progressively tighten the near-surface
  weighting scale `max(0.62/2^d, 0.015)` so each LOD learns its own surface-error profile.
* **Neural-guided distillation:** student-ensemble disagreement (`subdivision_prob`/`expected_error`)
  increases adaptive octree split priority, while every leaf is distilled into a compact local
  quadratic residual fitted to the original SDF with balanced solid-volume and dense-surface
  constraints. The output is exported as NEVS v1 plus `.sdfc` FLDD type-14 analytical descriptors,
  instructions and 16/32-bit parameter pool; per-LOD NEVS/JSON variants, JSON model, cached datasets
  and `training_summary.json` are written under `--output-dir`.
* **Warm start and standalone path:** `--warm-start PATH` can initialize the hierarchy from an
  analytical prior (the committed rabbit artifact uses `models/rabbit_ehsc/model.json`) while still
  retraining every neural student against the original SDF and revalidating every LOD. The standalone
  path without warm start is implemented and covered by trainer tests; the rabbit run required
  warm-start accuracy to satisfy the deepest-LOD threshold with the current probe budget.
* **CLI and C++ integration:** `PYTHONPATH=tools python3 -m neural_sdf_trainer train-lod-mimic`
  (or `lod-mimic`) trains the model; `./build/sdfc compress --algorithm neural_lod_mimic
  --neural-model models/rabbit_lod_mimic/model.nevs` is the full GPU path on a working Vulkan host;
  `./build/sdfc import-neural --model ... --output ... [--metrics validation.txt] [--input rabbit.obj]
  --build-time 10.2` builds the committed asset from standalone validation metrics on hosts where the
  full compute pipeline compiler is unavailable. `sdfc info`, compare JSON/Markdown, the editor
  algorithm list (20 entries) and all per-LOD galleries include it.

Measured on the bunny (committed `models/rabbit_lod_mimic/`): 2,049 nodes (1,793 leaves, 256
subdivided), depth 6, 6 LODs at cutoffs 0/1/2/4/5/6, 4 shared root primitives, 2,044 instructions,
16-bit parameters, core 345.1 KB (168.0 KB FLDD + 176.1 KB octree/bounds; 23.74× vs 8,192 KB grid,
6.82× vs 2,352 KB OBJ), on-disk 349.7 KB, training 10.16 s CPU (neural students 1.78 s), student
average validation surface RMS 0.02341. Finest validation (standalone CPU/dense-surface evaluator
with 3,000 exact surface samples and 800 validation samples): surface RMS 0.001693, max 0.008400,
mean 0.001278, normal mean 10.92°, grad deviation 0.095, IoU 0.9983, thin recall 0.969, volume SDF
RMS 0.003358, max 0.032630, components 2/2, measured thresholds **SATISFIED**. Per-LOD model surface
RMS decreases 0.025758 → 0.025210 → 0.012021 → 0.002273 → 0.001717 → 0.001693. Fresh full-raymarch
profiling at 640×480: per-LOD 47.73, 85.54, 213.00, 567.72, 641.80 and 644.64 ms; auto-LOD
443.01 ms at 480×360 (avg selected LOD 3.55) and 644.52 ms at 640×480; estimated
~1.27 GFLOP finest-LOD frame. Validation provenance: the committed asset's metrics were computed
by the deterministic standalone CPU/dense-surface evaluator and exported with `import-neural`;
fresh GPU imagery and timings were measured with the full raymarch pipeline on the RADV device.
Glass 8+8 ray time is 2067.60 ms. A working Vulkan host can regenerate the full GPU validation
table with `sdfc compare --algorithms all`.

## Normal-aware Neural LOD Mimic (neural_lod_mimic_normal)

The normal-aware variant builds directly on `neural_lod_mimic` and targets normal-vector accuracy
in addition to SDF error. Trainer mode `train-lod-mimic-normal` (or `train-lod-mimic
--normal-weight > 0`) trains each per-LOD student with an auxiliary surface-normal head while
keeping the balanced SDF objective, then applies a normal-constrained leaf refit to the distilled
FLDD type-14 hierarchy. It is wired as the 19th registry codec (`neural_lod_mimic_normal`, enum 18,
evaluator type 14), accepted offline by `import-neural --algorithm neural_lod_mimic_normal`, and
reported by `sdfc info`, compare JSON/Markdown, the editor and the 22-algorithm galleries.

Measured on the bunny (`models/rabbit_lod_mimic_normal/`): 2,049 nodes (1,793 leaves, 256
subdivided), 4 primes, 2,044 instructions, 6 LODs at depth cutoffs 0,1,2,4,5,6, 16-bit parameters,
345.1 KB core (168.0 KB FLDD + 176.1 KB octree/bounds; same size as the base mode), training 37.80 s
CPU (normal-aware students 4.60 s, refit 23.75 s), student average surface RMS 0.02170 and
normal-head error 25.62°. Finest standalone CPU/dense-surface validation: surface RMS 0.001486,
max 0.008984, mean 0.001085, normal mean 9.79°, grad deviation 0.081, IoU 1.0000, thin recall
0.990, SDF RMS 0.003955, max 0.034206, thresholds SATISFIED. Per-LOD surface RMS:
0.025758 → 0.025210 → 0.012021 → 0.002140 → 0.001496 → 0.001486; normal mean:
33.71° → 32.92° → 29.27° → 15.02° → 8.98° → 9.79°. Fresh basic per-LOD ray times:
47.62, 85.19, 212.46, 577.55, 654.48 and 655.94 ms; auto-LOD 455.18 ms at 480×360 and 656.20 ms at
640×480; glass 8+8 2079.39 ms. Validation uses the same standalone deterministic evaluator as the
base Neural LOD Mimic asset; GPU runtime images and timings use the full raymarch pipeline on RADV.

## Lipschitz-constrained Neural LOD Mimic (neural_lod_mimic_lipschitz)

`neural_lod_mimic_lipschitz` extends the normal-aware mode with explicit Lipschitz/eikonal
constraints at the student, root, residual-refit and runtime-descriptor levels. CLI
`train-lod-mimic --lipschitz-weight > 0`, `train-lod-mimic-normal --lipschitz-weight > 0`, or the
dedicated `train-lod-mimic-lipschitz` (alias `lod-mimic-lipschitz`) configure the mode; codec
aliases are `neural_lod_lipschitz`, `lod_mimic_lipschitz`, `nlm_lipschitz` and `nlml`.
The trainer adds an analytic input-gradient hinge on the scalar SDF output of every per-LOD
student (`||grad f|| <= lip_cap`, default 1.0), an eikonal pull toward unit gradient on the
normal-valid band and a unit-normal-head penalty; gradients of this penalty are back-propagated
through the tanh MLP and verified against finite differences in the unit tests. The LOD-0 root
smooth-union is projected onto conservative 1-Lipschitz ellipsoid primitives
`(||q/r|| - 1) * min(r)` (exact zero set, gradient norm <= 1 everywhere, flagged by fold bit 128
in Python and shader). Internal and leaf quadratic residuals are refit top-down with value +
reference-normal gradient rows and a damped-Newton hinge on the total field gradient (`root +
ancestors + residual <= lip_cap`) over 60,000 exact surface samples, 30,000 near-surface probes,
the balanced training set and a deterministic 15-point per-node lattice/domain set; 343 local
hinge probes per node cover the quadratic cube including corners and octree blending bands.
Final export applies linear octree blend weights with `blend_delta=0.15` and residual safety scale
0.80; descriptor `lip` is set to `1.03 * max audited empirical gradient` (1.7133). The model
format extension is backward compatible: the conservative ellipsoid fold bit and the linear-blend
header flag are ignored by non-constrained assets, and CPU/GPU query values agree to <1e-5 across
LODs.

Measured on the bunny (`models/rabbit_lod_mimic_lipschitz/`): 2,049 nodes (1,793 leaves, 256
subdivided), 4 root primitives, 2,044 instructions, 6 LODs at cutoffs 0,1,2,4,5,6, 345.1 KB core
(168.0 KB FLDD + 176.1 KB octree/bounds; 353.2 KB on disk), 107.72 s CPU training (2.7 s mesh/BVH,
16.6 s students, 67.4 s refit, 16.4 s evaluation). All 2,037 residual nodes fitted with 0 rejects;
analytic non-blended sample audit max 1.0019, p99 0.9984, 0% >1.05 over 121,955 samples; root
audit max 0.9999. Finest standalone validation: surface RMS 0.004765, max 0.017872, surface mean
0.003796, normal mean 11.39°, grad deviation 0.130, IoU 0.9884, thin recall 0.854, SDF RMS
0.010335 / max 0.074097, measured geometry/normal thresholds SATISFIED. Per-LOD model surface RMS:
0.020528 -> 0.020440 -> 0.013219 -> 0.005032 -> 0.004780 -> 0.004765; normal mean: 34.40° -> 34.12°
-> 28.40° -> 13.95° -> 12.73° -> 11.39°. Empirical blended-field gradient audit per LOD max/p99:
0.999/0.973, 1.157/0.988, 1.663/1.264, 1.406/1.166, 1.355/1.146, 1.355/1.146 with >1.05 fraction
0%, 0.25%, 5.05%, 4.9%, 4.65%, 4.65%; exported descriptor lip is 1.7133, covering every audited
LOD. Fresh GPU ray times: 88.23, 161.11, 276.07, 598.71, 693.18, 693.77 ms per LOD; 696.29 ms
finest, 460.61 ms auto-LOD at 480x360 (avg LOD 3.55), 694.18 ms 640x480 auto, 3113.12 ms glass
8+8. Validation uses the shared deterministic standalone CPU/dense-surface evaluator; GPU imagery
and timings use the full raymarch pipeline on RADV.

## Interpolation-aware Lipschitz Neural LOD Mimic (neural_lod_mimic_lipschitz_interp)

`neural_lod_mimic_lipschitz_interp` extends `neural_lod_mimic_lipschitz` by optimizing the
continuous LOD timeline and its residual fit rather than only the endpoints. Three complementary
changes are applied at training time, with no runtime neural inference and no change to
`RuntimeParams` or the binary format:
1. **Interpolation-optimized LOD schedule:** the six LOD slots use octree depth cutoffs
   `0, 2, 3, 4, 5, 6` instead of `0, 1, 2, 4, 5, 6`. Depth 1 (8 octants) barely changed the root
   field (validation surface RMS 0.021586→0.021557) while skipping depth 3 forced a two-level
   jump; dropping depth 1 puts every later LOD on a finer level and makes every transition smoother
   (per-LOD surface RMS becomes 0.020528, 0.011090, 0.004110, 0.002047, 0.001544, 0.001555).
2. **Smoothstep C1 octree blending:** the spatial hierarchy uses smoothstep blend weights at
   `blend_delta = 0.15` (`linear_blend = false`), lowering surface error relative to linear blend
   weights at the same width; the temporal blend between adjacent LOD fields remains exactly linear
   `(1-α) F_l(p) + α F_{l+1}(p)`.
3. **Coupled student fine-tuning and four-pass refit:** after independent 200-epoch per-LOD student
   distillation (SDF + normal + 1-Lipschitz/eikonal penalties), all six heads are jointly fine-tuned
   for 80 epochs with a coupled adjacent-LOD blend loss (`--interp-weight 0.75`, lr 0.01, five
   fractional α samples per adjacent pair; validation mean student interpolation surface RMS
   0.042957→0.040699, SDF RMS 0.098993→0.094719). The internal/leaf quadratic refit runs four passes
   over the dense 60,000 surface + 30,000 near-surface + 30,555 lattice/domain probes with reduced
   lattice value weight 0.85 and adds endpoint-LOD (`--interp-endpoint-weight 1.0`) and adjacent-LOD
   (`--interp-refit-weight 0.5`) blend rows over five α samples to the value + reference-normal
   gradient + damped-Newton 1-Lipschitz hinge fits; every pass fits 2,037 nodes with 0 rejects
   (8,148 fits, analytic non-blended gradient max 1.0020, p99 0.9984, 0% >1.05 on 121,955 samples).

Measured on the bunny (`models/rabbit_lod_mimic_lipschitz_interp/`, warm-started from the committed
`rabbit_lod_mimic_lipschitz` model): 2,049 nodes (1,793 leaves, 256 subdivided), 4 root primitives,
2,044 instructions, 6 LODs at cutoffs 0/2/3/4/5/6, 16-bit parameters, 345.1 KB core (168.0 KB FLDD
+ 176.1 KB octree/bounds; 354.6 KB on disk). Continuous validation over all five adjacent pairs and
nine α samples improves mean surface RMS 0.009104→0.006525 before→after refit on the optimized
schedule (−28.3%) and 0.011917→0.006525 versus the previous Lipschitz NLM (−45.2%); mean SDF RMS
improves 0.016004→0.010589 (versus 0.021797, −51.4%). Per-pair surface RMS changes
0.017457→0.015759 (L0→L1 at depths 0→2), 0.010872→0.008263 (2→3), 0.006704→0.004067 (3→4),
0.005379→0.002423 (4→5), 0.005109→0.002113 (5→6). The audited interpolated-field gradient max is
2.3614 (p99 1.5624, >1.05 fraction 13.89%); endpoint audit max is 2.5549 at LOD 1 (finest 2.0583),
covered by the exported conservative descriptor lip **2.6315** (1.03× max), so sphere tracing steps
remain bounded by `d/lip` for endpoints and interpolations. Finest dense-surface validation: surface
RMS 0.001555, max 0.007987, mean 0.001140, normal 9.09°, grad deviation 0.1110, IoU 0.9983, thin
recall 0.969, SDF RMS 0.003988 / max 0.028996, thresholds SATISFIED; per-LOD normal error
34.40°→25.43°→16.59°→12.27°→10.38°→9.09°. Training takes 297.41 s CPU (2.9 s mesh/BVH, 24.7 s
students, 167.6 s four-pass refit, 62.5 s evaluation). Fresh GPU basic ray times are 119.92, 369.23,
612.51, 841.53, 945.31 and 945.63 ms per LOD; 944.92 ms finest, 628.43 ms auto-LOD at 480×360
(avg LOD 3.43), 945.81 ms auto 640×480, and 3763.39 ms glass 8+8. The complete 50-clip animation set
adds its Basic and Glass 8+8 ping-pong MP4 loops (`neural_lod_mimic_lipschitz_interp_lod.mp4` and
`_lod_glass.mp4`).

## Neural evolutionary + all NLM techniques (neural_evolutionary_lod_mimic)

`neural_evolutionary_lod_mimic` is the 22nd codec (FLDD evaluator type 14, enum 21; aliases
`neural_evolutionary_nlm`, `evolved_lod_mimic`, `evolved_nlm`, `nevo_lod_mimic`, `nevo_nlm`, `nelm`).
It extends/warm-starts Neural Evolutionary (`models/rabbit_evolved/model.json`) and applies all
Neural LOD Mimic techniques:
1. **Normal-aware Lipschitz/eikonal per-LOD students:** six four-output (SDF + unit normal) students
   are trained for 300 epochs with the SDF + normal-vector objective plus analytic input-gradient
   1-Lipschitz hinge, eikonal target and unit-normal-head penalty.
2. **NLM root distillation and conservative 1-Lipschitz root projection:** the evolved two-primitive
   root is replaced by a multi-ellipsoid smooth union fitted to the original SDF (8 ellipsoids,
   `root_opt_iters=3000`); all 8 are flagged (`FOLD_LIPSCHITZ_ELLIPSOID`) with the conservative
   formula, and the root audit gradient max is 0.9985 (p99 0.9309, violation fraction 0).
3. **Smoothstep C1 spatial blending:** `blend_delta = 0.08`, `linear_blend = false`; the temporal
   adjacent-LOD blend remains linear `(1-α) F_k + α F_{k+1}`.
4. **Coupled interpolation fine-tuning and six-pass refit:** fine-tuning runs 120 epochs with the
   coupled adjacent-LOD blend loss over five α samples (student validation mean interpolation
   surface RMS 0.039445→0.037547, SDF RMS 0.091439→0.088006). Residual refit runs six passes over
   90,000 surface + 45,000 near-surface + 42,000 lattice/domain probes with value +
   reference-normal-gradient + damped-Newton 1-Lipschitz hinge rows plus endpoint-LOD (weight 1.0)
   and adjacent-LOD (weight 0.5) constraints over five α samples, lattice weight 0.85, residual
   scale 1.0. All 2,800 residual nodes are fitted over the passes: 2,795/2,798/2,800/2,800/2,800/2,800
   fitted, 5/2/0/0/0/0 rejected (16,793 fits, 7 rejects), 302.0 s total; analytic non-blended audit
   max 1.0020, p99 0.9978, 0% >1.05 over 178,400 samples.
5. **Audited conservative descriptor lip:** endpoint blended audit max 6.6816 (LOD 2; finest 3.9879)
   and interpolated-field audit max 5.5961 (p99 2.0795, >1.05 fraction 11.90%), covered by
   descriptor lip 6.8820.

Measured on the bunny (`models/rabbit_neural_evolutionary_lod_mimic/`): 2,801 nodes (2,451 leaves,
350 subdivided), 8 root primitives, 2,815 instructions, depth 5, 6 LODs at cutoffs 0/1/2/3/4/5,
16-bit parameters, 472.1 KB core (230.4 KB FLDD + 240.7 KB octree/bounds; 493.9 KB file, 17.35× vs
grid, 4.98× vs OBJ), 384.05 s CPU training (2.9 s mesh/BVH, 33.4 s students, 2.8 s NLM root fit,
302.0 s six-pass refit, 23.7 s evaluation). Dense-surface finest validation: surface RMS 0.001200,
max 0.007047, mean 0.000903, normal 9.22°, grad deviation 0.1495, IoU 1.0000, thin recall 0.958,
SDF RMS 0.004636 / max 0.052065, thresholds SATISFIED; per-LOD surface RMS
0.017003→0.015748→0.009016→0.003943→0.001921→0.001200, max 0.061877→0.065607→0.038635→0.018126→
0.021090→0.007047, normal 42.54°→39.35°→32.01°→22.42°→13.46°→9.22°. Continuous interpolation
validation over all five adjacent pairs and nine α samples improves mean surface RMS
0.094379→0.009563 before→after refit (−89.9%) and mean SDF RMS 0.105135→0.022883 (−78.2%);
versus the pure evolved baseline (surface 0.025506, SDF 0.029240) final surface RMS improves 62.5%
and SDF RMS 21.7%; per-pair after-refit surface RMS is 0.018209 (L0→L1), 0.014463 (1→2),
0.008429 (2→3), 0.004362 (3→4), 0.002350 (4→5). Fresh GPU basic ray times are 684.11, 719.21,
931.08, 1311.86, 1740.81 and 1948.09 ms per LOD; 1947.56 ms finest, 1301.55 ms auto-LOD 480×360
(avg LOD 4.28), 1945.74 ms auto 640×480, 5489.62 ms glass 8+8. The complete 50-clip animation set
adds Basic and Glass 8+8 ping-pong MP4 loops (`neural_evolutionary_lod_mimic_lod.mp4`,
`neural_evolutionary_lod_mimic_lod_glass.mp4`). The trainer exposes
`train-neural-evolutionary-lod-mimic` (aliases `neural-evolutionary-lod-mimic`, `train-evolved-nlm`,
`evolved-nlm`); the codec accepts `--algorithm neural_evolutionary_lod_mimic` and `--neural-model`,
and `import-neural` builds the offline asset.

## Neural evolutionary + mixed-shape NLM (neural_evolutionary_mixed_lod_mimic)

`neural_evolutionary_mixed_lod_mimic` is the 23rd codec (FLDD evaluator type 14, enum 22;
aliases `neural_evolutionary_mixed_nlm`, `evolved_mixed_lod_mimic`, `evolved_mixed_nlm`,
`nevo_mixed_lod_mimic`, `nevo_mixed_nlm`, `mixed_shape_nlm`, `mixed_nlm`, `nevo_mixed_shapes`;
trainer `train-neural-evolutionary-mixed-lod-mimic`). It extends the Nevo + NLM pipeline with a
mixed-shape LOD-0 root fitted to all nine basic analytical SDF primitive types:
ellipsoid, sphere, box, rounded box, capsule, cylinder, cone, torus and plane. Every primitive
carries a full 3-D non-uniform `scale` and quaternion rotation plus optimized center, shape
dimensions, amplitude and bias; the root expression is a smooth union of 16 closed shapes followed
by a smooth plane subtraction. The deterministic hill-climb (20,000 iterations; 1,000 dense
exact-surface samples plus the balanced training set; smooth-union radius `k = 0.0576`, loss
`2.827e-4`) yields 17 primitives: 3 ellipsoids, 2 spheres, 3 rounded boxes, 2 boxes, 2 capsules,
1 cylinder, 2 cones, 1 torus and 1 plane, with 17 non-uniform scales and 16 rotated quaternions.
The root is then projected conservatively (3 ellipsoids flagged `FOLD_LIPSCHITZ_ELLIPSOID`; the 14
other basic SDFs are 1-Lipschitz in local space and scaled by `min(scale)`), giving a root audit
gradient max 1.0000 / p99 1.0000 / violation fraction 0. All NLM training techniques are then
applied on top of the evolved octree residual hierarchy: 300-epoch normal-aware 1-Lipschitz/eikonal
per-LOD students, 120-epoch coupled adjacent-LOD interpolation fine-tuning, smoothstep C1 spatial
blending (`delta 0.08`, temporal LOD blending remains linear), and six-pass endpoint/interpolation
value+normal-gradient+1-Lipschitz hinge refits over 90,000 surface + 45,000 near + 42,000
lattice/domain probes. Passes fit 2,796/2,798/2,799/2,799/2,799/2,799 nodes (4/2/1/1/1/1 rejected;
16,790 fits, 10 rejects; 447.1 s). The post-refit non-blended analytic audit reports gradient max
1.6779, p99 0.9984 and violation fraction 0.0003 over 178,400 samples; the endpoint blended audit
max is 4.0588 (LOD 4/5) and the interpolated-field audit max is 4.0588 (p99 1.6016, >1.05 fraction
9.82%), covered by the conservative descriptor lip 4.1806. The exported hierarchy keeps 2,801 nodes
(2,451 leaves, 350 subdivided), 17 root primitives, 2,833 instructions, depth 5, 6 LODs at cutoffs
0/1/2/3/4/5, 16-bit parameters, 472.8 KB core (231.1 KB FLDD + 240.7 KB octree/bounds; 496.2 KB
file; 17.33× vs grid, 4.97× vs OBJ). Dense-surface finest validation gives surface RMS 0.001444,
max 0.009850, mean 0.001036, normal 10.60°, grad dev 0.1197, IoU 1.0000, thin recall 0.969, SDF
RMS 0.003443 / max 0.029453, thresholds SATISFIED; per-LOD surface RMS is 0.010257, 0.010499,
0.007876, 0.004200, 0.002050, 0.001444 (the mixed root improves LOD 0–2 over Nevo + NLM; LOD 1 is
slightly above LOD 0 rather than strictly monotone), max 0.040160, 0.039993, 0.038690, 0.020610,
0.018878, 0.009850, normal 23.84°, 23.90°, 23.07°, 22.44°, 16.94°, 10.60°, IoU 0.9203, 0.9103,
0.9369, 0.9751, 0.9934, 1.0000. Continuous interpolation validation over all five adjacent pairs
and nine α samples improves mean surface RMS 0.091667→0.007069 before→after refit (−92.3%) and
mean SDF RMS 0.095762→0.011358 (−88.1%); versus the pure evolved baseline (surface 0.025506, SDF
0.029240) final surface RMS is 72.3% lower and SDF RMS 61.2% lower; per-pair after-refit surface
RMS is 0.011645 (L0→L1), 0.010215 (1→2), 0.006949 (2→3), 0.004084 (3→4), 0.002451 (4→5). Fresh
GPU basic ray times are 597.37, 879.66, 1299.48, 1919.10, 2498.25 and 2828.03 ms per LOD; 2827.50
ms finest, 1889.84 ms auto-LOD 480×360 (avg LOD 4.28), 2828.04 ms auto 640×480, and 9846.28 ms
glass 8+8. Training takes 803.23 s CPU (3.0 s mesh/BVH, 52.0 s students, 212.9 s mixed root fit,
447.1 s six-pass refit, 46.7 s evaluation). The complete 50-clip animation set adds Basic and
Glass 8+8 ping-pong MP4 loops (`neural_evolutionary_mixed_lod_mimic_lod.mp4`,
`neural_evolutionary_mixed_lod_mimic_lod_glass.mp4`). The trainer exposes
`train-neural-evolutionary-mixed-lod-mimic` (aliases `neural-evolutionary-mixed-lod-mimic`,
`train-evolved-mixed-nlm`, `evolved-mixed-nlm`, `train-nevo-mixed-nlm`, `nevo-mixed-nlm`);
the codec accepts `--algorithm neural_evolutionary_mixed_lod_mimic` and `--neural-model`, and
`import-neural` builds the offline asset.

## Neural evolutionary + rabbit-skeleton NLM (neural_evolutionary_skeleton_lod_mimic)

`neural_evolutionary_skeleton_lod_mimic` is the 24th codec (FLDD evaluator type 14, enum 23;
aliases `neural_evolutionary_skeleton_nlm`, `evolved_skeleton_lod_mimic`, `evolved_skeleton_nlm`,
`nevo_skeleton_lod_mimic`, `nevo_skeleton_nlm`, `skeleton_shape_nlm`, `rabbit_skeleton_nlm`,
`skeleton_nlm`, `nesm`; trainer `train-neural-evolutionary-skeleton-lod-mimic` with aliases
`neural-evolutionary-skeleton-lod-mimic`, `train-evolved-skeleton-nlm`, `evolved-skeleton-nlm`,
`train-nevo-skeleton-nlm`, `nevo-skeleton-nlm`, `train-neural-evolutionary-skeleton-nlm`,
`neural-evolutionary-skeleton-nlm`). It extends the Nevo + NLM pipeline with a detailed
rabbit-skeleton-guided root. `tools/neural_sdf_trainer/skeleton.py` constructs 69 joints and 68
bones: a 19-vertebra vertebral column sampled along a dorsal Bezier curve (3 sacral, 5 lumbar,
7 thoracic, 4 cervical), five rib pairs (two curved bones each), skull/jaw/snout, two 3-joint
ears, forelimbs (shoulder/elbow/wrist/paw), hindlimbs (hip/knee/hock/foot/toe) and a three-joint
tail. Each joint stores a bone-aligned quaternion; the skull additionally stores head pose rotation
(yaw 12°, pitch −6°, roll 4°) and the shoulder/elbow/wrist plus hip/knee/hock joints store
articulated pose quaternions, with 11 animation rules serialized alongside the skeleton. Twenty-five
shapes are placed around named bones/joints using all nine basic analytical primitive types — 4
ellipsoids (torso, chest, two thighs), 3 rounded boxes (pelvis, two paws), 9 capsules (neck,
two lower ears, upper/forelimbs, shins), 1 sphere (skull), 3 cones (snout + two upper ears),
1 cylinder (jaw), 2 boxes (feet), 1 torus (tail) and 1 smoothed ground plane — with per-primitive
quaternion rotations derived from the bone directions. The root expression is a smooth union of the
24 closed shapes followed by a smooth plane subtraction. A deterministic hill climb (12,000
iterations; 1,000 dense exact surface samples plus the balanced 1,400-sample training set; soft
anchor weight 0.015) jointly optimizes shape dimensions, non-uniform scale, quaternion rotation,
amplitude, bias and smooth-union radius while clamping each shape center within `0.12` of its bone
anchor. All 25 shapes remain anchored (mean center offset 0.0426, max 0.119999), with 24 non-unit
scales and 24 rotated quaternions; smooth-union radius `k = 0.03594`, loss drops from `4.369e-3`
to `2.467e-4` in 69.0 s. Root projection marks the 4 ellipsoids `FOLD_LIPSCHITZ_ELLIPSOID` and
leaves the 21 other exact basic primitives 1-Lipschitz scaled by `min(scale)`; root audit gradient
max is 1.0000, p99 1.0000, violation fraction 0.

All NLM techniques apply on top of the evolved octree: 300-epoch normal-aware 1-Lipschitz/eikonal
per-LOD students, 120-epoch coupled adjacent-LOD interpolation fine-tuning, smoothstep C1 spatial
blending (`delta 0.08`, temporal LOD blending stays linear), and six-pass endpoint/interpolation
value+normal-gradient+1-Lipschitz hinge refits over 90,000 surface + 45,000 near-surface + 42,000
lattice/domain probes. Passes fit 2,797/2,800/2,800/2,800/2,800/2,800 nodes (3/0/0/0/0/0 rejected;
16,797 fits, 3 rejects) in 582.6 s. Post-refit non-blended analytic audit: gradient max 1.0019,
p99 0.9992, violation fraction 0 over 178,400 samples; endpoint blended audit max 3.5066 at LOD 3
(finest 3.2070, p99 2.0410) and interpolated-field audit max 3.2070 (p99 1.7011, >1.05 fraction
9.90%), covered by exported conservative descriptor lip **3.6118**. The hierarchy keeps 2,801
nodes (2,451 leaves, 350 subdivided), 25 root primitives, 2,849 instructions, depth 5, 6 LODs at
cutoffs 0/1/2/3/4/5, 16-bit parameters, 473.4 KB core (231.7 KB FLDD + 240.7 KB octree/bounds;
487.5 KB file; 17.30× vs grid, 4.97× vs OBJ). Dense-surface finest validation: surface RMS
0.001318, max 0.008707, mean 0.000953, normal 9.90°, grad dev 0.1245, IoU 0.9983, thin recall
0.958, SDF RMS 0.003763 / max 0.049114, thresholds SATISFIED. Per-LOD surface RMS is 0.010341,
0.009794, 0.007477, 0.004152, 0.001917 and 0.001318; max 0.042944, 0.043815, 0.036469, 0.025180,
0.017316 and 0.008707; normal 22.64°, 22.84°, 21.33°, 19.08°, 13.95° and 9.90°; IoU 0.9186,
0.9219, 0.9402, 0.9801, 0.9934 and 0.9983. Continuous interpolation over five pairs and nine α
samples improves mean surface RMS 0.090009→0.007101 (−92.1%) and mean SDF RMS 0.093140→0.010683
(−88.5%); versus the pure evolved baseline (0.025506 surface, 0.029240 SDF) final surface RMS is
−72.2% and SDF RMS −63.5%; per-pair after-refit surface RMS is 0.011621 (L0→L1), 0.010023 (1→2),
0.007115 (2→3), 0.004221 (3→4) and 0.002525 (4→5). The trainer writes `skeleton.json` and the
compact `skeleton.overlay` (69 `J` joint lines, 68 `B` bone lines, 11 `R` animation-rule lines);
`sdfc render/animate --skeleton-overlay PATH` projects them with the exact camera basis used by the
Vulkan shader and draws a color-coded, dark-outlined skeleton over the frame (spine/body cyan,
ribs light blue, head yellow, ears pink, forelimbs green, hindlimbs orange, tail violet).
`scripts/render_lod_animations.py` embeds the overlay in both Basic and Glass 8+8 MP4s of this
codec and `scripts/probe_lod_mimic_render.py --skeleton-overlay` draws it over the basic still and
per-LOD images (not difference or LOD-selector maps). Fresh GPU basic ray times are
767.20, 1153.54, 1650.97, 2279.72, 3256.36, 3631.75 ms per LOD; 3632.32 ms finest, 2448.64 ms auto-LOD 480×360
(avg LOD 4.28), 3631.46 ms auto 640×480, and 14805.70 ms glass 8+8.
Training takes 815.67 s CPU (2.9 s mesh/BVH, 34.2 s students, 69.1 s skeleton root fit, 582.6 s
six-pass refit, 67.5 s evaluation). Complete artifacts live in
`models/rabbit_neural_evolutionary_skeleton_lod_mimic/` and the unified paper.

## Glass 8+8 material rendering experiment

`scripts/measure_glass_experiment.py` renders every one of the 25 algorithm variants at its
finest LOD with `--material glass --reflection-steps 8 --refraction-steps 8 --eval-effort 2`,
photosphere sky, 640×480, and records measured GPU-timestamp timings and reflection/transmission
work in `assets/algorithms/comparison.json` (`glassExperiment` and per-algorithm `glass`), plus
`docs/report/figures/algorithms/<name>_glass.png`. Glass ray time ranges from 13.84 ms (deflate16) to 14798.19 ms (neural_evolutionary_skeleton_lod_mimic), with neural_evolutionary_mixed_lod_mimic at 9840.01 ms, neural_evolutionary_lod_mimic at 5484.74 ms, neural_lod_mimic_lipschitz_interp at 3759.04 ms, neural_lod_mimic_lipschitz at 3113.32 ms, neural_lod_mimic_normal at 2077.16 ms, Hybrid at 93.69 ms, Neural LOD mimic at 2062.72 ms, Neural evolutionary at 1648.89 ms and XDF at 131.00 ms. FLDD type-14 neural codecs use extended sphere-tracing budgets (>=1024 primary, up to 256 secondary steps) so conservative Lipschitz/error bounds converge to complete surfaces.

## Continuous LOD interpolation and MP4 animation export

The runtime supports a continuous linear LOD timeline in seconds (`RuntimeConfig::useLodInterpolation` + `lodTime`): for an asset with `N` LODs, `t in [k, k+1)` blends `D_k(p)` and `D_{k+1}(p)` as `(1-alpha) D_k + alpha D_{k+1}` with `alpha = t-k` (one second per transition; times clamp at `LOD 0` and finest). `lod_select.comp` mode 3 carries the adjacent LOD indices and alpha using only the reserved `lodInfo.w` and `refInfo.y` lanes (the 656-byte `RuntimeParams` layout is unchanged). Additive/hybrid evaluators weight nodes between the two cutoffs by alpha, absolute-model evaluators use their fractional parent/fine activation blend, and progressive grid codecs mix the two LOD field values in `raymarch.comp` and `field_query.comp` by alpha. Ray marching, normals and shading evaluate the interpolated SDF itself — not an image cross-fade. The editor exposes enable/Play/Pause/Reset/Finest and an LOD-time slider; `sdfc render --lod-time T` renders one frame, `sdfc query --lod-time T` evaluates the interpolated field, and `sdfc animate --out file.mp4 [--pingpong]` exports the full timeline through the Vulkan pipeline to H.264 MP4 via ffmpeg (ping-pong appends the reverse L0→Ln→L0 loop). `scripts/render_lod_animations.py` exports all 25 codecs in both **Basic material** and **Glass 8+8** (50 ping-pong MP4 clips at 480×360, 24 fps, 1 s per transition), with the rabbit-skeleton codec clips embedding the 69-joint/68-bone skeleton overlay via `--skeleton-overlay`, writes `assets/algorithms/lod_animation_metrics.json`, and builds Basic and Glass storyboard figures. See `docs/LOD_ANIMATION.md` for the timeline, flags and verification details. The web showcase aggregates every interactive view in one unified viewer panel — **LOD animation** is the default mode, playing the looping ping-pong video for the selected material (Basic or Glass 8+8) with synchronized timeline overlay, clickable LOD frames that pause at each LOD, and a Play loop button; Render, Difference map, LOD map and Material Lab modes remain available with a Basic/Glass switch and per-algorithm remembered LOD, and no separate image grids. Full per-codec numbers are in `docs/ALGORITHM_BENCHMARK.md` section 3b and the consolidated report.

## EHSC — Evolved Hierarchical SDF Compression (training strategy, v1.6 runtime)

EHSC is a new independent training strategy (`tools/neural_sdf_trainer/ehsc.py`) that produces
standard `neural_evolutionary` FLDD type-14 artifacts; it adds no new runtime inference and does
not modify existing codecs. It targets the smallest actual serialized analytical model satisfying
configured geometric, normal and topology guards.

- **Neural geometry scout:** 29-output training-time MLP predicts SDF, normals, curvature,
  complexity, symmetry/repetition probabilities, expected error, subdivision benefit, primitive
  family probabilities (9), primitive centers/orientations/dimensions. It seeds proposals and
  guides mutations/subdivision; an ablation compares neural vs random proposals. No network is
  exported.
- **Adaptive mixed sampling:** deterministic nine-category dataset (balanced interior/exterior
  uniform volume, surface, near, high-curvature, thin, sharp-edge, high-error feedback,
  feature/CSG intersection, uncertain topology) with explicit 35% solid-volume weight share, plus
  weight-capped exact dense surface and near-surface normal-offset constraints, sign-guarded
  weighted quadratic fits and error-driven exact BVH probes in adaptive refinement.
- **Structural evolution:** canonicalization, stable structural hashes, primitive/subtree
  remove/replace/merge/fit, CSG/smooth simplification, tree reorganization, primitive-family
  swap, symmetry/repetition folds, composite-dictionary extraction/reuse and parameter polishing.
  Initial root proposals are selected by preferring the simplest expression (instructions and
  primitives) within a 20\% relative root-accuracy margin of the best proposal, which leaves
  smoother quadratic residuals and improves final accuracy, transition stability and GPU cost.
  Nine cooperating strategy populations (accuracy, primitive reduction, structural compression,
  dictionary, octree pruning, residual, quantization, symmetry/repetition, hybrid) migrate elites
  and deduplicate candidates with structural-hash evaluation caching.
- **Composite dictionary and residual compression:** FLDD type-14 dictionary entries are extended
  backward-compatibly with kind 1 composite expressions and kind 2 residual polynomial templates,
  plus opcode 10 compact local polynomial template references. Entries are canonicalized,
  duplicated-merged, pruned and accepted only when compiled serialized bytes actually decrease.
  Residual corrections use hierarchy inheritance, quantization-aware solid+surface weighted fits
  with capped dense surface mass and sign guards, IRLS max-error polish, inherit-node pruning and
  template clustering.
- **Rate–distortion and profiles:** exact serialized core bytes
  `1024 + nodes*(52+6*maxLods) + 4*FLDD_words` enter the objective; hard constraints are enforced
  independently on the validation set. Profiles: `maximum_accuracy`, `high_accuracy`, `balanced`,
  `high_compression`, `extreme_compression`, `custom_budget`; infeasible profiles choose a
  geometry-feasible fallback and record the unmet constraint explicitly.
- **Symmetry/repetition and quantization:** batched exact BVH symmetry/repetition detection drives
  fold/reuse mutations; 16/32-bit pools and optional 8-bit effective-significand quantization are
  evaluated/refined against the actual decoded model.
- **Progressive LODs and export:** main model carries depth-cutoff LODs; standalone per-LOD
  variants report own serialized sizes and independent metrics. Runtime accepts `--algorithm ehsc`
  as an alias for `neural_evolutionary`; the C++ validator accepts composite dictionary entries and
  opcode 10 in stored FLDD, and the GPU payload packer deterministically lowers them (template
  instantiation: transformed primitive/operator expansion and folded `OP_POLY` coefficients) into
  the bounded non-recursive type-14 shader instruction stream without changing stored bytes.
  Arbitrary finite composite rotation quaternions with uniform positive scale and zero fold flags
  are supported (rotations are composed into template primitives); folded or non-uniform-scale
  references, malformed kinds, nested dictionary references and non-finite parameters are rejected
  descriptively.

Usage: `PYTHONPATH=tools python3 -m neural_sdf_trainer train-ehsc ...` (or `ehsc`) and
`./build/sdfc train-ehsc ...`; see `docs/EHSC.md` for options and outputs. The design report is
the unified `docs/report/technical_report.pdf` (EHSC design and benchmark sections).

## Multi-codec codecs and adaptive region selection (v1.5)

The repository exposes twenty-four `--algorithm` choices through the central `CodecRegistry`
(`src/compression/Codec.hpp`, `CodecRegistry.cpp`): the ten original algorithms plus
`predictive`, `block_transform`, `gpu_texture`, `lifting_wavelet`, `tensor_train`,
`adaptive`, `neural_evolutionary`, `neural_lod_mimic`, `neural_lod_mimic_normal`, `neural_lod_mimic_lipschitz`, `neural_lod_mimic_lipschitz_interp`, `neural_evolutionary_lod_mimic`, `neural_evolutionary_mixed_lod_mimic` and `neural_evolutionary_skeleton_lod_mimic`. `symbol` remains the existing dictionary implementation, with the
`--dictionary-size` alias added to its configuration.

### Standalone codecs (FLDD types 8–12)

* **Predictive** (`predictive`, evaluator 8): partitions the reference grid into independent
  blocks (`--block-size`/`--predictive-block-size`, default 8³, power-of-two fractions of the
  grid). Each block tries first-order, fitted linear (signed quantized weights), gradient and
  second-order causal predictors (`--predictor auto|first|linear|gradient|second`), adaptive
  quantization/bias and 8/10/12/16/24-bit residual packing (`--predictive-quant-bits`). Zero
  runs/RLE (`--no-predictive-rle`/`--no-predictive-sparse`) and optional zlib disk pooling
  (`--predictive-entropy zlib`) are supported; progressive layers (`--predictive-lods 1..3`)
  are decoded at load into a packed FP16 cache. Compact disk descriptors and bitstreams are
  fully range-validated before decoding.
* **Block transform** (`block_transform`, evaluator 9): per-block separable 3D DCT-II, Haar or
  lifting transforms (`--transform dct|haar|lifting`, `--block-size 2|4|8|16`), a configurable
  frequency quantization matrix (`--transform-quant-matrix`), surface-aware frequency ordering,
  sparse `uint16` index + bit-packed coefficient streams and progressive coefficient layers
  (`--transform-layers`). Reconstruction caches FP16 grids per LOD.
* **GPU texture** (`gpu_texture`, evaluator 10): encodes each z slice as 4×4 BC4 blocks
  (`--texture-format auto|bc4_snorm|bc4_unorm`) with affine offset/scale mapping, palette
  endpoint search and exact BC4 decoding in `block_field.glsl`. Vulkan `VkFormatProperties`
  support for `BC4_UNORM`/`BC4_SNORM` is queried at runtime; unavailable formats fall back
  according to `--no-texture-fallback` and record capability/fallback flags in `CDEC`. The
  shader decodes blocks directly from the GPU buffer (no dense cache).
* **Lifting wavelet** (`lifting_wavelet`, evaluator 11): separable CDF 5/3, CDF 9/7 or Haar
  lifting transforms (`--wavelet cdf53|cdf97|haar_lifting`, `--lifting-boundary
  symmetric|periodic`, `--lifting-levels`), sparse surface-aware coefficient selection,
  adaptive per-level scaling, quantization (`--lifting-quant-bits`) and progressive layers,
  with deterministic per-LOD cache reconstruction.
* **Tensor train** (`tensor_train`, evaluator 12): per-block tensor-train SVD using
  deterministic Jacobi symmetric eigensolvers, adaptive rank selection from
  `--tensor-rank`/`--tensor-rank-tolerance`, per-block core quantization
  (`--tensor-quant-bits 8|16|32`) and rank-refinement LODs (`--tensor-lods`). Runtime supports
  both `--tensor-runtime cache` (packed FP16 grids) and `--tensor-runtime direct` (bounded
  GPU tensor contraction on the raw cores; no dense cache).

All five standalone codecs store compact disk words in `FLDD` and reconstruct their runtime
layout deterministically on load; `storedFieldBytes` and `runtimeFieldBytes` (and `CDEC`'s
`codecDiskBytes`/`codecRuntimeBytes`) are reported separately in `info`, `compare` JSON and
the editor statistics panel.

### Adaptive multi-codec codec (FLDD type 13, Adaptive 2.0)

`adaptive` builds an absolute octree whose regions choose independently among candidate
families enabled by `--adaptive-codecs` (comma-separated names or `all`): analytical expression,
hybrid expression + local quadratic residual, parent-predicted recursive/XDF-style quadratic
corrections (term-limited constant/linear/quadratic variants), local 4³ predictive lattice,
sparse continuous cosine block transform, local BC4 blocks, lifting-wavelet lattice, shared
dictionary symbols (signed-axis permutation/reflection, amplitude/bias plus optional sparse
continuous-cosine residual), local tensor-train cores and direct quantized fallback.

**Adaptive 2.0 (default, FLDD type 13 v2; `--adaptive-mode A..G`, `--adaptive-version 2`)**
adds: (i) a separate Vulkan timestamp calibration (`sdfc calibrate-gpu`, 45 measured
microbenchmark rows over 19 model/memory/divergence/gradient/blend operations, batches
65k–1M and working sets 4/64/512 KB) fitted to a non-negative 12-feature cost model with held-out
validation and a documented portable fallback; (ii) measurable per-region features (curvature,
gradient variation, surface proximity, complexity, thin-feature/topology risk, sign distribution,
difficulty, repetition, symmetry, parent prediction quality, neighbour properties, expected
evaluation frequency) driving a bounded diverse candidate portfolio; (iii) complete 10-objective
local Pareto records (RMS, surface max, normal deviation, topology risk, disk bytes, runtime GPU
bytes, calibrated/time-weighted predicted GPU ns, boundary discontinuity, LOD refinement cost,
deterministic build cost) with optional raw dump (`--adaptive-dump-pareto`); (iv) deterministic
bounded-beam global hierarchical optimization over child frontiers and internal coarse choices
(no internal model locking) with shared dictionary accounting and cumulative budgets
(`--adaptive-beam`, `--adaptive-frontier`, `--adaptive-search`); (v) execution-coherent
256-word homogeneous pages with Morton-ordered payloads, page metadata/shared-scale counts,
hot/cold byte separation and runtime repacking (`--adaptive-mode E+`); (vi) gradient/blending,
topology and quantization safety flags with conservative bounds including blend-weight
derivatives (`--adaptive-mode F+`); (vii) LOD-aware cutoff schedule search and actual per-LOD
error bounds (`--adaptive-mode G`), plus legacy v1 payload compatibility (`--adaptive-version 1`
or `--adaptive-mode A`). Ablations A–G, calibration, regional frontier records and the
search-strategy study are reported in `docs/report/adaptive_compression_2.pdf` and
`docs/PROTOTYPE_RESULTS.md`; raw experiment JSON lives under `assets/calibration/` and
`assets/prototypes/adaptive2_*`.

A shared symbol dictionary is trained from deterministic multi-scale surface-aware patches,
clustered by farthest-first + Lloyd iterations and pruned/remapped by actual selected usage
then frequency-sorted for lookup locality, with dictionary bytes accounted exactly at the root.
Tree expansion respects depth/node/candidate/memory/time budgets and uses a cost-aware
affordable-candidate refinement rule; regions remain labeled for budget/depth/fallback status.
Runtime uses bounded iterative shared-stack traversal (no shader recursion), smooth midplane
octant blending, temporal activation mixing, conservative classification clamps and separate
empirical/certified bounds; legacy v1 assets load and render unchanged.

CLI examples:

```bash
./build/sdfc compress --input rabbit.obj --output rabbit_pred.sdfc --algorithm predictive
./build/sdfc compress --input rabbit.obj --output rabbit_bt.sdfc --algorithm block_transform --transform dct --block-size 8
./build/sdfc compress --input rabbit.obj --output rabbit_bc4.sdfc --algorithm gpu_texture --texture-format bc4_snorm
./build/sdfc compress --input rabbit.obj --output rabbit_lift.sdfc --algorithm lifting_wavelet --wavelet cdf53
./build/sdfc compress --input rabbit.obj --output rabbit_tt.sdfc --algorithm tensor_train --tensor-rank 16 --tensor-runtime cache
./build/sdfc compress --input rabbit.obj --output rabbit_sym.sdfc --algorithm symbol --dictionary-size 256
./build/sdfc compress --input rabbit.obj --output rabbit_adapt.sdfc --algorithm adaptive     --adaptive-codecs analytical,hybrid,recursive,predictive,block_transform,gpu_texture,lifting_wavelet,symbol,tensor_train     --adaptive-error 0.004 --adaptive-mode G --adaptive-calibration assets/calibration/current.json
./build/sdfc calibrate-gpu --out assets/calibration/current.json --portable-fallback assets/calibration/portable_fallback.json
```

Debug modes 36–41 visualize adaptive-selected codec, candidate/Pareto counts, region storage,
evaluation cost, certified-vs-empirical bounds, and decision/fallback/parent-predicted/blend
state; neural modes 42–48 visualize neural family, expression complexity, dictionary reuse,
refinement/error heatmap, candidate/Pareto count, storage and cost/bound status. `sdfc compare --algorithms all` now covers all twenty-four algorithms (including `neural_evolutionary`, `neural_lod_mimic`, `neural_lod_mimic_normal`, `neural_lod_mimic_lipschitz`, `neural_lod_mimic_lipschitz_interp`, `neural_evolutionary_lod_mimic`, `neural_evolutionary_mixed_lod_mimic` and `neural_evolutionary_skeleton_lod_mimic`), including separate
stored/runtime sizes, codec metadata and adaptive region/dictionary statistics in JSON, and
the editor exposes per-algorithm controls and adaptive region inspection.


## Shared geometry & topology certification (Prompt 05)

Certification is a shared capability rather than a separate codec. The C++20
module `src/compression/Certification.{hpp,cpp}` provides outward-rounded
interval arithmetic, degree-2 Bernstein conversion/elevation, rigorous Taylor
models with sqrt composition, true lattice covering geometry
(`sqrt(3)H/(N-1)`), quantization-aware decoded coefficients (FP32/FP16/INT16/
INT8), conservative sign classification and safe stepping, complete
blending-gradient and LOD interpolation bounds, explicit status levels from
`empirical` through `topology_certified`, six certification profiles
(`--certification-profile`) and a compact 32-byte cold record. The production
recursive and self-optimizing builders now use the corrected covering radius;
adaptive and XDF builders can filter candidates/leaves and emit sidecar
manifests via `--certification-profile` and `--certification-sidecar`, rejecting
unresolved regions under strict profiles instead of silently accepting them.
`docs/report/certified_geometry_topology.pdf` and
`assets/prototypes/certtopo_results.json` document the 28-shape geometry suite,
adversarial quantization/LOD/isotopy counterexamples, GPU query checks and
ablations A-K. Empirical voxel Betti/Euler metrics remain resolution-dependent
estimates, not global topology proofs.

## Research prototype: hierarchical shape intelligence (Prompt 06)

The standalone structural-compression prototype under
`tools/report_prototypes/structure/` explores geometry discovery and executable
SDF programs without changing any production codec. It implements a typed
bounded SDF grammar (nine arbitrary-orientation primitives, boolean/smooth CSG,
exact/conservative transforms, reflection/repetition/symmetry folds,
parameter-slotted definitions and call instances, local polynomial residuals,
analytic gradients, deterministic hash-consing/canonicalization and validated
CRC-protected serialization); PCA/feature-based multi-family primitive
discovery; arbitrary-plane/axis symmetry discovery with approximate
inlier/outlier residual domains; connected-component repetition/instancing
(linear, circular, radial, nested grid, varying-scale and deformed);
hierarchical feature-space segmentation; bounded evolutionary and neural-guided
search; composite dictionary extraction with quantization/residual correction;
residual-guided primitive proposals; a C1-blended quadratic octree residual
hierarchy; structure/residual LOD and interpolation checks; and a compiler that
reports instruction/register/type-14 lowering metrics. The common experiment
uses 26 analytic shapes plus the rabbit reference and reports primitive/symmetry/
repetition accuracy (7/7, 17/17, 6/6), controlled dictionary savings (429 to
359 B, FP16 quantization 1.86e-5 -> 1.37e-5 with residual correction), ablation
medians F-M over 27 inputs (structure+residual 0.0131 field RMSE at 213 B vs
residual-only 0.0309 at 552 B), and same-point production rabbit queries for
context. No production codec/format/benchmark changed; the standalone report is
`docs/report/hierarchical_shape_intelligence.pdf` and raw data are in
`assets/prototypes/structure_results.json`.


## Research prototype: multi-resolution SDF intelligence (Prompt 07)

The standalone prototype under `tools/report_prototypes/multiresolution/` studies cross-scale
representation selection without modifying any production codec. It adds an original deterministic
procedural aircraft benchmark (low 8 parts / 4,128 triangles; medium 13 parts / 8,484 triangles;
high 34 parts / 15,748 triangles with winglets, wingtip pods, inlet recesses/lips, exhausts,
control gaps, antennae, nose probe and an intentionally disconnected sensor pod; all watertight
marching-tetrahedra meshes), a 14-shape common dataset with disjoint splits, Gaussian scale-space
probes with separately reported sign/component changes, high-frequency basis benchmarking
(quadratic/sparse cubic/Hermite/Chebyshev/Bernstein/Wendland/Haar/TT/dictionary/adaptive fine
cells), global analytical/quadratic and discovered structural ellipsoid bases, exact cross-scale
value/gradient/curvature polynomial transport, isotropic octrees versus anisotropic kd-trees with
oriented PCA local frames, overlapping C1 smooth leaf-support blending, sparse int8/int16/FP16
adaptive quantization, certification-aware precision allocation, shared leaf residual dictionary,
Morton-page byte accounting, deterministic CRC-protected serialization and progressive packed LOD
states. Under identical splits and a 2,048 B budget over 14 inputs, complete adaptive M reaches
median field/surface RMSE 0.0092/0.0141, normal 9.9 degrees, IoU 0.929 and thin-feature recall
0.953; aircraft high M field RMSE is 0.0156 at 2,046 B; ablation 2 base+medium reaches 0.0302 at
114 B vs 0.0471 global base; anisotropic L 0.0155 vs isotropic I 0.0186; 14/14 LOD interpolation
series finite; quantization-certified leaf coverage median 98.4% (stored-field bound only;
reference-fit error unresolved). No production codec/format/benchmark changed; report is
`docs/report/multiresolution_sdf_intelligence.pdf`, raw JSON in
`assets/prototypes/multiresolution_results.json`.
