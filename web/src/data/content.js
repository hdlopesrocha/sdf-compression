// Static explanatory content for the showcase. Measured metrics come from
// assets/algorithms/comparison.json (single same-experiment 25-codec benchmark);
// the tables and descriptions below mirror README.md / docs/*.md.

export const REPO_URL = 'https://github.com/hdlopesrocha/sdf-compression'
export const PAGES_URL = 'https://hdlopesrocha.github.io/sdf-compression/'
export const REPORT_URL = `${PAGES_URL}report/technical_report.pdf`
export const REPO_BLOB = `${REPO_URL}/blob/main`

export const FAMILIES = {
  baseline: {
    label: 'Grid & sparse baselines',
    short: 'Baseline',
    color: '#93a9c9',
  },
  transform: {
    label: 'Transform & block codecs',
    short: 'Transform',
    color: '#5bc8ff',
  },
  hierarchical: {
    label: 'Hierarchical & learned',
    short: 'Hierarchical',
    color: '#45f0d0',
  },
  adaptive: {
    label: 'Adaptive multi-codec',
    short: 'Adaptive',
    color: '#ff6ea9',
  },
  analytical: {
    label: 'Analytical only',
    short: 'Analytical',
    color: '#ff9d57',
  },
  neural: {
    label: 'Neural & evolutionary',
    short: 'Neural',
    color: '#c58cff',
  },
}

export const ALGORITHM_META = {
  none: {
    label: 'None (FP32 grid)',
    family: 'baseline',
    tagline: 'No-compression baseline',
    description:
      'Uncompressed dense 128³ FP32 signed distance grid sampled trilinearly on the GPU — the reference the compression ratios are measured against.',
  },
  uniform16: {
    label: 'Uniform16',
    family: 'baseline',
    tagline: 'Dense half-precision grid',
    description:
      'Dense 128³ FP16 grid with trilinear reconstruction. Half the storage of the FP32 baseline with virtually identical surface accuracy.',
  },
  deflate16: {
    label: 'Deflate16',
    family: 'baseline',
    tagline: 'FP16 grid + zlib on disk',
    description:
      'Entropy-coded FP16 grid stored with zlib/DEFLATE on disk and inflated once into a full GPU grid at load time.',
  },
  narrowband: {
    label: 'Narrow-band',
    family: 'baseline',
    tagline: 'Sparse surface bricks + far-field proxy',
    description:
      'Sparse 8³-cell FP16 bricks around a ±0.10 surface band with brick sign bits, plus a 32³ FP16 far-field proxy sampled conservatively for absent bricks.',
  },
  wavelet: {
    label: 'Wavelet',
    family: 'transform',
    tagline: 'Sparse 3D Haar / Walsh–Hadamard · 5 LODs',
    description:
      'Sparse 3D Haar/WHT transform with 26-neighbour detail-cell dilation, per-level presence bitsets, popcount prefix ranks and int8 quantized coefficients across five progressive LODs.',
  },
  recursive: {
    label: 'Recursive (parent-predicted)',
    family: 'hierarchical',
    tagline: 'Quantized local models + residuals · 5 LODs',
    description:
      'Each octree node adds a compact local correction to its parent field — constant, linear, quadratic, windowed cosine spectral or root CSG — quantized to 8/16/32-bit, smoothly blended across octants and paired with certified Lipschitz+covering bounds.',
  },
  self_optimizing: {
    label: 'Self-optimizing',
    family: 'hierarchical',
    tagline: 'Automatic function discovery · 5 LODs',
    description:
      'Per-region automatic selection among analytical primitives, composed CSG, polynomial, spectral and wavelet cells on a Pareto rate–distortion frontier, with bounded global hierarchy optimization and canonical template sharing.',
  },
  symbol: {
    label: 'Symbol dictionary',
    family: 'hierarchical',
    tagline: 'JPEG-inspired learned SDF vocabulary · 5 LODs',
    description:
      'A deterministic learned dictionary of shared 4³ block and sparse 3³ cosine symbols. Regions reference symbols through signed-axis permutations, gradient-aligned quaternion rotations, offsets, amplitudes and progressive 4³ DCT residual layers, with local fallbacks for irregular cells.',
  },
  analytical: {
    label: 'Analytical CSG',
    family: 'analytical',
    tagline: 'Shared primitive dictionary + expression graph',
    description:
      'A compact shared primitive dictionary and postfix CSG expression graph with no residual storage. Tiny (2.5 KB) and forms the LOD 0 base of hybrid, but fails measured geometry/normal thresholds on its own.',
  },
  hybrid: {
    label: 'Hybrid (CSG + octree)',
    family: 'hierarchical',
    tagline: 'Analytical base + progressive trilinear residuals · 5 LODs',
    description:
      'The original representation: a GPU-discovered analytical CSG expression graph at LOD 0 plus an adaptive octree carrying shared-vertex trilinear residual corrections at higher LODs, with spectral guidance and optional symmetry folding.',
  },
  predictive: {
    label: 'Predictive',
    family: 'transform',
    tagline: 'Causal/adaptive block vector prediction · 2 LODs',
    description:
      'Independently decodable blocks with first-order, fitted linear, gradient, second-order and adaptive causal predictors, signed per-block quantization, variable 8–24 bit residuals and RLE/zlib streams with a per-LOD FP16 runtime cache.',
  },
  block_transform: {
    label: 'Block transform',
    family: 'transform',
    tagline: 'Sparse 3D DCT / Haar / lifting · 3 LODs',
    description:
      'Per-block JPEG-style 3D DCT, normalized Haar or lifting transform with a frequency quantization matrix, surface-aware sparse coefficient selection and progressive coefficient layers.',
  },
  gpu_texture: {
    label: 'GPU texture (BC4)',
    family: 'transform',
    tagline: 'Direct BC4 4×4 slice-block decoding',
    description:
      'Hardware-style BC4_SNORM / BC4_UNORM 4×4 slice-block compression with affine range mapping, Vulkan format-capability queries and exact shader-side decoding directly from the packed buffer.',
  },
  lifting_wavelet: {
    label: 'Lifting wavelet',
    family: 'transform',
    tagline: 'CDF 5/3 · CDF 9/7 · Haar · 3 LODs',
    description:
      'Multilevel separable lifting wavelet blocks with symmetric or periodic boundaries, surface-aware sparse coefficient selection, adaptive thresholds, quantization and progressive cache layers.',
  },
  tensor_train: {
    label: 'Tensor train (TT-SVD)',
    family: 'transform',
    tagline: 'Low-rank quantized tensor cores · 2 LODs',
    description:
      'Per-block TT-SVD with adaptive ranks, quantized tensor cores, rank-refinement progressive LODs and selectable direct GPU contraction or per-LOD cache runtime.',
  },
  adaptive: {
    label: 'Adaptive multi-codec',
    family: 'adaptive',
    tagline: 'Adaptive 2.0 · calibrated multi-objective · 5 LODs',
    description:
      'Adaptive Compression 2.0 evolves the mixed-codec hierarchy into a hardware-calibrated multi-objective optimizer: a 12-feature Vulkan-timestamp cost model with held-out validation and portable fallback, measurable regional feature descriptors driving a bounded diverse candidate portfolio, complete 10-objective local Pareto candidate records, deterministic bounded-beam global hierarchical optimization over child frontiers and dictionary costs, 256-word homogeneous execution pages with shared-scale/page metadata and hot/cold accounting, LOD-aware cutoff schedules, gradient/blending-aware certified bounds and sign/topology safety, plus shared dictionary pruning/frequency-sorted lookup. Backward compatible with legacy FLDD type-13 v1 payloads. In the same-experiment rabbit benchmark (balanced preset, 12,000 validation samples) it reduces core and runtime storage by ~52%, GPU asset buffers by ~51% and finest 640×480 ray time by ~20% versus the previous adaptive release, while still satisfying the measured geometry/normal/topology thresholds and honestly reporting conservative bounds.',
  },
  neural_evolutionary: {
    label: 'Neural evolutionary',
    family: 'neural',
    tagline: 'Hybrid evolutionary optimization · 6 LODs',
    description:
      'A standalone Python/NumPy trainer with advanced hybrid learning: multi-generation evolution that evaluates offspring before selection, preserves error/accuracy/parsimony champion elites, adds fewer-shape and lower-error challengers each generation with monotonic best-so-far history and mutation-outcome learning, balanced solid-volume and surface dataset/neural/refinement fitting with explicit interior/exterior sign-margin and volume-RMS safeguards, NSGA-II/NSGA-III/MOEA-D structural evolution, CMA-ES/differential-evolution/L-BFGS/Adam continuous parameter refinement, UCB1/Thompson/contextual adaptive mutation, MAP-Elites/novelty/island diversity and historical Pareto archives, MLP/SIREN/hash-MLP/ensemble neural proposal models with classifier-guided proposals, active learning, multi-fidelity and quantization-aware exact-size evaluation, LOD/topology-aware selection, compression-aware simplification and versioned deterministic checkpoints. The GPU runtime executes only the exported analytical FLDD type-14 hierarchy — no neural inference at runtime.',
  },
  neural_lod_mimic: {
    label: 'Neural LOD mimic',
    family: 'neural',
    tagline: 'Per-octree-LOD neural SDF mimic · 6 LODs',
    description:
      'A new neuronal distillation algorithm that trains one compact MLP student per octree LOD (depth cutoffs 0, 1, 2, 4, 5, 6) against the original exact-triangle SDF, minimizing weighted SDF error with progressively tighter surface/near-surface emphasis and preserving balanced solid-volume mass. Student disagreement prioritizes adaptive octree refinement; the resulting local quadratic corrections are distilled into a 2,049-node, 4-primitive analytical FLDD type-14 hierarchy (345.1 KB core, 23.74× vs grid). Runtime executes only the analytical FLDD instructions — no neural inference per ray.',
  },
  neural_lod_mimic_normal: {
    label: 'Neural LOD mimic + normal',
    family: 'neural',
    tagline: 'Normal-aware per-LOD neural SDF distillation · 6 LODs',
    description:
      'A normal-aware extension of Neural LOD Mimic. Every per-LOD neural student adds an auxiliary surface-normal head trained with the original SDF normals, and leaf local quadratic residuals are refined with value-plus-gradient constraints against dense exact surface and near-surface probes, minimizing normal-vector error alongside SDF error. The exported 345.1 KB analytical FLDD type-14 hierarchy keeps 2,049 nodes, 4 primitives and 6 LODs, improves surface RMS to 0.001486, max error to 0.008984, mean normal error to 9.79° and IoU to 0.9884, and executes no neural inference at runtime.',
  },
  neural_lod_mimic_lipschitz: {
    label: 'Neural LOD mimic + Lipschitz',
    family: 'neural',
    tagline: '1-Lipschitz / eikonal-constrained normal-aware NLM · 6 LODs',
    description:
      'A Lipschitz-constrained extension of normal-aware Neural LOD Mimic. Every per-LOD four-output neural student adds an analytic input-gradient 1-Lipschitz hinge and eikonal surface-gradient penalty plus a unit-normal-head penalty. The LOD-0 primitive root is projected to conservative 1-Lipschitz ellipsoid bounds (exact zero surface, gradient norm ≤ 1 everywhere), and all 2,037 internal/leaf quadratic residual nodes are refit with value + reference-normal-gradient + 1-Lipschitz hinge constraints against 60,000 exact surface samples, 30,000 near-surface probes and a deterministic 15-point per-node lattice/domain set, using linear octree blending, conservative residual damping and an audited conservative descriptor Lipschitz bound so ray marching never overshoots. The exported 345.1 KB FLDD type-14 hierarchy keeps 2,049 nodes, 4 primitives and 6 LODs with no runtime neural inference.',
  },
  neural_lod_mimic_lipschitz_interp: {
    label: 'Neural LOD mimic + Lipschitz + interp',
    family: 'neural',
    tagline: 'Interpolation-aware 1-Lipschitz normal-aware NLM · 6 LODs',
    description:
      'An interpolation-aware extension of Lipschitz-constrained normal-aware Neural LOD Mimic. It optimizes the six-LOD octree cutoff schedule to 0, 2, 3, 4, 5 and 6 — replacing the near-redundant depth-1 refinement level with a finer LOD 1 so every transition is closer to the reference — and switches spatial octree blending to smoothstep C1 weights at blend delta 0.15 while keeping the temporal adjacent-LOD field blend exactly linear. The six four-output per-LOD students keep their SDF + normal + analytic 1-Lipschitz/eikonal objectives and are then fine-tuned jointly for 80 epochs with a coupled adjacent-LOD linear interpolation blend loss over fractional alpha samples. All 2,037 internal/leaf quadratic residuals are refit over four passes with value + reference-normal-gradient + 1-Lipschitz hinge rows plus explicit endpoint-LOD and adjacent-LOD interpolation blend constraints on dense surface, near-surface and lattice probes. The exported 345.1 KB analytical FLDD type-14 hierarchy keeps 2,049 nodes, 4 primitives and 6 LODs, reaches dense-surface validation 0.001555 RMS / 0.007987 max / 9.09° normal / IoU 0.9862, lowers continuous interpolation mean surface RMS from 0.011917 to 0.006525 and mean SDF RMS from 0.021887 to 0.010589, and audits an interpolated-field Lipschitz bound covered by a conservative descriptor lip of 2.6315 for safe sphere tracing — with no runtime neural inference.',
  },
  neural_evolutionary_lod_mimic: {
    label: 'Neural evolutionary + NLM',
    family: 'neural',
    tagline: 'Evolved octree + NLM root + all NLM techniques · 6 LODs',
    description:
      'A new neural codec built on top of Neural Evolutionary: it warm-starts the evolved octree hierarchy (2,801 nodes, depth 5, 6 LODs at depth cutoffs 0–5) and distills an NLM multi-ellipsoid LOD-0 root (8 conservative 1-Lipschitz ellipsoids, root gradient max 0.9985) over it, then applies all Neural LOD Mimic techniques. Six four-output per-LOD students train for 300 epochs against the exact SDF with an auxiliary normal head and analytic 1-Lipschitz/eikonal and unit-normal penalties, followed by 120 epochs of coupled adjacent-LOD interpolation fine-tuning (student mean interp RMS 0.039445 → 0.037547). Spatial octree blending uses smoothstep C1 weights at blend delta 0.08 (temporal LOD blending stays linear), and all 2,800 residual nodes are refit over six passes with value + normal-gradient + 1-Lipschitz hinge constraints plus explicit endpoint-LOD and adjacent-LOD interpolation blend rows over 90,000 surface, 45,000 near-surface and 42,000 lattice/domain probes (16,793 fits, 7 rejects). The exported 472.1 KB analytical FLDD type-14 hierarchy (17.35× vs grid, 2,815 instructions, 8 root primitives) reaches dense-surface validation 0.001200 RMS / 0.007047 max / 9.22° normal / IoU 0.9889, lowers continuous interpolation mean surface RMS 0.094379 → 0.009563 before→after refit (vs evolved baseline 0.025506 → 0.009563 surface, 0.029240 → 0.022883 SDF), and audits a conservative descriptor lip of 6.8820 covering endpoints and interpolated fields — with no runtime neural inference.',
  },
  neural_evolutionary_mixed_lod_mimic: {
    label: 'Neural evolutionary + mixed-shape NLM',
    family: 'neural',
    tagline: 'Evolved octree + mixed-shape root (9 basic SDF types, scale + rotation) + all NLM techniques · 6 LODs',
    description:
      'A new neural codec built on top of Neural Evolutionary: it warm-starts the evolved octree hierarchy (2,801 nodes, depth 5, 6 LODs at depth cutoffs 0–5) and fits a mixed-shape LOD-0 root using all nine basic SDF primitive types — 3 ellipsoids, 2 spheres, 3 rounded boxes, 2 boxes, 2 capsules, 1 cylinder, 2 cones, 1 torus and 1 smooth-subtracted plane (17 primitives; 17 non-uniform scales, 16 rotated quaternions; 20,000 deterministic iterations, k 0.0576, loss 2.827e-4). The root is projected conservatively (3 flagged 1-Lipschitz ellipsoids plus 14 exact 1-Lipschitz basic primitives; root gradient max 1.0000, violation fraction 0), then all Neural LOD Mimic techniques apply: six four-output per-LOD students trained 300 epochs with SDF + normal heads and analytic 1-Lipschitz/eikonal/unit-normal penalties, 120 epochs of coupled adjacent-LOD interpolation fine-tuning (student interp surface RMS 0.039445 → 0.037547), smoothstep C1 spatial blending at blend delta 0.08 (temporal LOD blending stays linear), and six-pass endpoint/interpolation residual refits over 2,800 nodes on 90,000 surface + 45,000 near-surface + 42,000 lattice/domain probes (2,796/2,798/2,799/2,799/2,799/2,799 fitted; 4/2/1/1/1/1 rejected; 16,790 fits, 10 rejects; 447.1 s). Dense-surface validation reaches 0.001444 surface RMS, 0.009850 max, 10.60° normal mean, IoU 0.9878 and thin recall 0.986 with thresholds satisfied; continuous interpolation mean surface RMS improves 0.091667 → 0.007069 before→after refit (vs evolved baseline 0.025506 → 0.007069 surface, −72.3%, and 0.029240 → 0.011358 SDF, −61.2%). Endpoint blended audit max 4.0588 and interpolated-field audit max 4.0588 (p99 1.6016) are covered by the exported conservative descriptor lip 4.1806; the post-refit non-blended analytic audit has gradient max 1.6779, p99 0.9984 and violation fraction 0.0003. The 17-primitive mixed root is heavier per step: 2827.50 ms finest basic, 1889.84 ms auto-LOD 480×360 (avg LOD 4.28), 2828.04 ms auto 640×480 and 9846.28 ms glass 8+8; runtime executes only analytical FLDD type-14 instructions with no per-ray neural inference.',
  },
  neural_evolutionary_skeleton_lod_mimic: {
    label: 'Neural evolutionary + rabbit-skeleton NLM',
    family: 'neural',
    tagline: 'Evolved octree + detailed 69-joint/68-bone rabbit skeleton (19-vertebra spine, ribs, rotated head/arms/legs) + 25 bone-anchored shapes + all NLM techniques · 6 LODs + skeleton-overlay videos',
    description:
      'A new neural codec built on top of Neural Evolutionary that uses a detailed articulated rabbit skeleton: 69 joints and 68 bones with a 19-vertebra vertebral column (3 sacral, 5 lumbar, 7 thoracic, 4 cervical), five rib pairs, skull/jaw/snout, two 3-joint ears, four-joint forelimbs (shoulder/elbow/wrist/paw), five-joint hindlimbs (hip/knee/hock/foot/toe) and a tail, with stored pose quaternions rotating the head (yaw 12°, pitch −6°, roll 4°), shoulders/elbows/wrists and hips/knees/hocks, plus 11 animation rules. It warm-starts the evolved octree hierarchy (2,801 nodes, depth 5, 6 LODs at depth cutoffs 0–5) and places 25 shapes around skeleton bones using all nine basic SDF primitive types — 4 ellipsoids, 3 rounded boxes, 9 capsules, 1 sphere, 3 cones, 1 cylinder, 2 boxes, 1 torus and 1 smooth-subtracted plane — each with non-uniform scale (24 non-unit) and quaternion rotation (24 rotated). A deterministic 12,000-iteration hill climb keeps every shape center within 0.12 of its bone anchor (25/25 anchored; mean offset 0.0426, max 0.12; loss 4.369e-3 → 2.467e-4, k 0.0359, 69.1 s), followed by conservative root projection (4 flagged 1-Lipschitz ellipsoids + 21 exact 1-Lipschitz basic primitives; root gradient max 1.0000, violation fraction 0). The skeleton is serialized as skeleton.json + skeleton.overlay and drawn as a color-coded bone/joint overlay in the basic renders and in both Basic and Glass 8+8 LOD videos. All Neural LOD Mimic techniques then apply: six four-output per-LOD students trained 300 epochs with SDF + normal heads and analytic 1-Lipschitz/eikonal/unit-normal penalties, 120 epochs of coupled adjacent-LOD interpolation fine-tuning, smoothstep C1 spatial blending at blend delta 0.08 (temporal LOD blending stays linear), and six-pass endpoint/interpolation residual refits over 2,800 nodes on 90,000 surface + 45,000 near-surface + 42,000 lattice/domain probes (2,797/2,800/2,800/2,800/2,800/2,800 fitted; 3/0/0/0/0/0 rejected; 16,797 fits, 3 rejects; 582.6 s). Dense-surface validation reaches 0.001318 surface RMS, 0.008707 max, 0.000953 mean, 9.90° normal mean, 0.1245 grad dev, IoU 0.9890 and thin recall 0.958 with thresholds satisfied; per-LOD surface RMS is 0.010341/0.009794/0.007477/0.004152/0.001917/0.001318 with max 0.042944/0.043815/0.036469/0.025180/0.017316/0.008707, normal 22.64°/22.84°/21.33°/19.08°/13.95°/9.90° and IoU 0.9029/0.8984/0.9155/0.9580/0.9852/0.9890. Continuous interpolation mean surface RMS improves 0.090009 → 0.007101 before→after refit (−92.1%) and mean SDF RMS 0.093140 → 0.010683 (−88.5%); versus the pure evolved baseline (0.025506 surface, 0.029240 SDF) final surface RMS is −72.2% and SDF RMS −63.5%; per-pair after-refit surface RMS is 0.011621/0.010023/0.007115/0.004221/0.002525. Endpoint blended audit max 3.5066 at LOD 3 (finest 3.2070, p99 2.0410) and interpolated-field audit max 3.2070 (p99 1.7011, 9.90% >1.05) are covered by the exported conservative descriptor lip 3.6118; the post-refit non-blended analytic audit has gradient max 1.0019, p99 0.9992 and violation fraction 0. The skeleton root has 25 primitives (473.4 KB core: 231.7 KB FLDD + 240.7 KB octree/bounds). Fresh basic ray times are 767.20/1153.54/1650.97/2279.72/3256.36/3631.75 ms per LOD, 3632.32 ms finest, 2448.64 ms auto-LOD 480×360 (avg LOD 4.28), 3631.46 ms auto 640×480 and 14805.70 ms glass 8+8 (best of three two-band tiled renders (--tile-bands 2) because the ~13.86 s full frame exceeds the RADV ~10 s per-submission watchdog). Training takes 815.67 s CPU (2.9 s mesh/BVH, 34.2 s students, 69.1 s skeleton root fit, 582.6 s six-pass refit, 67.5 s evaluation); runtime executes only analytical FLDD type-14 instructions with no per-ray neural inference.',
  },
  xdf: {
    label: 'XDF (paged GPU runtime)',
    family: 'hierarchical',
    tagline: 'Paged sparse quadratic cells · analytic normals · 4 LODs',
    description:
      'Execution-Aware Predictive Cell Hierarchy (FLDD evaluator type 15, format v1.7): a Morton-ordered sparse octree of parent-predicted quantized quadratic residuals with adaptive sparse term masks, page-shared quantization scales, fixed 24-byte cell records, bounded state-carrying GPU traversal, smooth blend-gradient-correct sibling blending, analytic gradients reused for normals, certified conservative error/Lipschitz bounds and safe sphere-tracing steps. 27,289 cells (3,411 internal, 23,878 leaves) in 1,007 pages with 80,469 active 16-bit coefficients in 49,134 pool words; 848.7 KB FLDD payload (847.2 KB hot LOD cells) plus cold octree selection metadata, 4 LODs (depth cutoffs 3/4/5/6), surface RMS 0.00129, max 0.00628, normal 9.58°, IoU 0.9889, thresholds SATISFIED with safe transitions.',
  },
}

// Algorithm display order follows the benchmark report.
export const ALGORITHM_ORDER = [
  'none',
  'uniform16',
  'deflate16',
  'narrowband',
  'wavelet',
  'recursive',
  'self_optimizing',
  'symbol',
  'analytical',
  'hybrid',
  'predictive',
  'block_transform',
  'gpu_texture',
  'lifting_wavelet',
  'tensor_train',
  'adaptive',
  'neural_evolutionary',
  'neural_lod_mimic',
  'neural_lod_mimic_normal',
  'neural_lod_mimic_lipschitz',
  'neural_lod_mimic_lipschitz_interp',
  'neural_evolutionary_lod_mimic',
  'neural_evolutionary_mixed_lod_mimic',
  'neural_evolutionary_skeleton_lod_mimic',
  'xdf',
]

// Codecs with a rendered LOD colour map in docs/report/figures/algorithms.
export const LOD_MAP_ALGORITHMS = new Set([
  'none',
  'uniform16',
  'deflate16',
  'narrowband',
  'wavelet',
  'recursive',
  'self_optimizing',
  'symbol',
  'analytical',
  'hybrid',
  'predictive',
  'block_transform',
  'gpu_texture',
  'lifting_wavelet',
  'tensor_train',
  'adaptive',
  'neural_evolutionary',
  'neural_lod_mimic',
  'neural_lod_mimic_normal',
  'neural_lod_mimic_lipschitz',
  'neural_lod_mimic_lipschitz_interp',
  'neural_evolutionary_lod_mimic',
  'neural_evolutionary_mixed_lod_mimic',
  'neural_evolutionary_skeleton_lod_mimic',
  'xdf',
])

const LOD_SHORT = {
  none: 'None',
  uniform16: 'Uniform16',
  deflate16: 'Deflate16',
  narrowband: 'Narrow-band',
  wavelet: 'Wavelet',
  recursive: 'Recursive',
  self_optimizing: 'Self-opt.',
  symbol: 'Symbol',
  analytical: 'Analytical',
  hybrid: 'Hybrid',
  predictive: 'Predictive',
  block_transform: 'Block transform',
  gpu_texture: 'BC4 texture',
  lifting_wavelet: 'Lifting wavelet',
  tensor_train: 'Tensor train',
  adaptive: 'Adaptive',
  neural_evolutionary: 'Neural evol.',
  neural_lod_mimic: 'Neural LOD mimic',
  neural_lod_mimic_normal: 'NLM + normal',
  neural_lod_mimic_lipschitz: 'NLM + Lipschitz',
  neural_lod_mimic_lipschitz_interp: 'NLM + Lipschitz + interp.',
  neural_evolutionary_lod_mimic: 'Nevo + NLM',
  neural_evolutionary_mixed_lod_mimic: 'Nevo + mixed NLM',
  neural_evolutionary_skeleton_lod_mimic: 'Nevo + skeleton NLM',
  xdf: 'XDF',
}

const LOD_DETAILS = {
  hybrid: 'LOD 0 is purely analytical (10 primitives, 19 expression ops). Each higher LOD activates residual octree depths ≤ 3, 4, 5 and 6; at LOD 4 the 60,631 sparse shared-vertex residuals refine the bunny to a 0.0015 surface RMS.',
  recursive: '29,161 octree nodes store compact quantized corrections relative to the inherited parent field. Smooth octant blending keeps depth and LOD transitions continuous; Lipschitz+covering certified bounds are stored separately from empirical error.',
  wavelet: 'Per-level int8 details with 26-neighbour dilation and presence bitsets. LOD cutoffs progressively enable the sparse wavelet levels; LOD 4 reaches the finest compressed surface.',
  self_optimizing: 'Per-region model choices are stored per octree depth; LOD cutoffs activate depths ≤ 3, 4, 5 and 6, replacing coarse ancestors with finer polynomial, spectral, wavelet and primitive cells.',
  symbol: 'The dictionary-patched octree exposes five progressive levels. On the balanced bunny asset LODs 3 and 4 export identical finest-field metrics (surface RMS 0.001540).',
  predictive: 'Two progressive residual layers: LOD 0 reconstructs the coarse cached field (surface RMS 0.000681) and LOD 1 adds refinement to reach dense-grid accuracy (0.000300).',
  block_transform: 'Three progressive coefficient layers: LOD 0 is the coarsest sparse transform layer (surface RMS 0.001764) and LODs 1–2 refine toward 0.000526.',
  lifting_wavelet: 'Three progressive lifting layers: LOD 0 carries the coarsest sparse coefficients (surface RMS 0.003090), refining through LOD 1 to 0.000670 at LOD 2.',
  tensor_train: 'Two rank-refinement levels: LOD 0 uses lower-rank TT cores (surface RMS 0.004590) and LOD 1 raises rank to reach 0.000430.',
  adaptive: 'Adaptive 2.0 optimizes the mixed-codec octree with calibrated GPU costs, regional features, complete local/root 10-objective Pareto frontiers, bounded global beam search, homogeneous 256-word execution pages and LOD-aware depth cutoffs; deeper regions replace coarse ancestors while dictionary entries are pruned and frequency-sorted by usage.',
  neural_evolutionary: 'Six progressive depth cutoffs build from the evolved root expression (LOD 0, surface RMS 0.104) through deeper local quadratic residual models to LOD 5 (surface RMS 0.001121).',
  neural_lod_mimic: 'Six octree LODs at depth cutoffs 0, 1, 2, 4, 5 and 6. Per-LOD neural students mimic the original SDF (student validation surface RMS 0.0199–0.0294, average 0.0234); the distilled analytical FLDD hierarchy reaches 0.00170 surface RMS and 0.00752 max error at LOD 5.',
  neural_lod_mimic_normal: 'Six octree LODs at depth cutoffs 0, 1, 2, 4, 5 and 6 with auxiliary normal-vector student loss and normal-constrained leaf refits: 0.001477 surface RMS, 0.006808 max error, 9.63° normal mean and IoU 0.9884 at LOD 5 in the same 345.1 KB core.',
  neural_lod_mimic_lipschitz: 'Six octree LODs at depth cutoffs 0, 1, 2, 4, 5 and 6 with normal-aware students plus analytic 1-Lipschitz/eikonal gradient penalties, conservative 1-Lipschitz root bounds and Lipschitz-constrained value/normal residual refits. Linear octree blending and an audited conservative descriptor Lipschitz bound keep sphere tracing safe; same 2,049-node, 345.1 KB FLDD type-14 hierarchy.',
  neural_lod_mimic_lipschitz_interp: 'Six octree LODs at interpolation-optimized depth cutoffs 0, 2, 3, 4, 5 and 6 with smoothstep C1 octree blending. Extends the Lipschitz-constrained students with a coupled adjacent-LOD interpolation blend loss and four-pass endpoint/interpolation residual refits with 1-Lipschitz hinge constraints (endpoint weight 1.0, interpolation weight 0.5, lattice weight 0.85). Continuous interp mean surface RMS falls 0.011917 → 0.006525 and mean SDF RMS 0.021887 → 0.010589; finest dense validation reaches 0.001547 surface RMS, 0.007482 max, 10.36° normal and IoU 0.9862, with a 2.6315 conservative descriptor lip covering the endpoint and interpolated-field gradient audits in the same 2,049-node, 345.1 KB FLDD type-14 hierarchy.',
  neural_evolutionary_lod_mimic: 'Six octree LODs at depth cutoffs 0, 1, 2, 3, 4 and 5 over the 2,801-node evolved octree, with an NLM-distilled 8-ellipsoid conservative root and six-pass all-NLM refinement: normal-aware Lipschitz/eikonal per-LOD students (300 epochs), coupled adjacent-LOD fine-tuning (120 epochs), smoothstep blending at delta 0.08, endpoint/interpolation residual refit over 90,000 surface + 45,000 near + 42,000 lattice/domain probes and an audited 6.8820 descriptor lip. Dense-surface validation reaches 0.001244 surface RMS, 0.009887 max, 9.67° normal and IoU 0.9889; continuous interpolation mean surface RMS improves 0.094379 → 0.009563 before→after refit (0.025506 → 0.009563 surface and 0.029240 → 0.022883 SDF versus the evolved baseline).',
  neural_evolutionary_mixed_lod_mimic: 'Six octree LODs at depth cutoffs 0, 1, 2, 3, 4 and 5 over the 2,801-node evolved octree, with a mixed-shape LOD-0 root using all nine basic SDF primitive types (3 ellipsoids, 2 spheres, 3 rounded boxes, 2 boxes, 2 capsules, 1 cylinder, 2 cones, 1 torus, 1 smooth-subtracted plane; 17 primitives with 17 non-uniform scales and 16 rotated quaternions) fitted by 20,000 deterministic iterations. Applies all NLM techniques: normal-aware Lipschitz/eikonal per-LOD students (300 epochs), coupled adjacent-LOD fine-tuning (120 epochs), conservative 1-Lipschitz root projection, smoothstep blending at delta 0.08, six-pass endpoint/interpolation residual refit over 90,000 surface + 45,000 near + 42,000 lattice/domain probes and an audited 4.1806 descriptor lip. Dense-surface validation reaches 0.001441 surface RMS (LOD 0 0.010202 vs 0.016739 for Nevo + NLM), 0.008127 max, 12.94° normal and IoU 0.9878; continuous interpolation mean surface RMS improves 0.091667 → 0.007069 before→after refit (vs evolved baseline 0.025506 → 0.007069 surface and 0.029240 → 0.011358 SDF). Fresh basic ray time is 2828.75 ms finest / 1889.59 ms auto-LOD 480×360 and glass 8+8 is 9878.38 ms.',
  neural_evolutionary_skeleton_lod_mimic: 'Six octree LODs at depth cutoffs 0, 1, 2, 3, 4 and 5 over the 2,801-node evolved octree, with a rabbit-skeleton-anchored LOD-0 root: 69 joints / 68 bones (19-vertebra vertebral column, five rib pairs, skull/jaw/snout, two 3-joint ears, forelimbs, hindlimbs and tail; stored head, shoulder/elbow/wrist and hip/knee/hock pose rotations) and 25 shapes placed around bones using all nine basic SDF primitive types (4 ellipsoids, 3 rounded boxes, 9 capsules, 1 sphere, 3 cones, 1 cylinder, 2 boxes, 1 torus, 1 plane; 24 non-unit scales, 24 rotated quaternions), refined by 12,000 deterministic iterations within a 0.12 bone-anchor radius (mean offset 0.0426, loss 2.467e-4, k 0.0359) and projected conservatively (4 flagged 1-Lipschitz ellipsoids + 21 exact 1-Lipschitz primitives; root gradient max 1.0000). Applies all NLM techniques: normal-aware Lipschitz/eikonal per-LOD students (300 epochs), coupled adjacent-LOD fine-tuning (120 epochs), smoothstep blending at delta 0.08, six-pass endpoint/interpolation residual refit over 90,000 surface + 45,000 near + 42,000 lattice/domain probes (16,797 fits, 3 rejects) and an audited 3.6118 descriptor lip. Dense-surface validation reaches 0.001323 surface RMS (LOD 0 0.010385 vs 0.016739 for Nevo + NLM), 0.007760 max, 10.08° normal and IoU 0.9890; continuous interpolation mean surface RMS improves 0.090009 → 0.007101 before→after refit (vs evolved baseline 0.025506 → 0.007101 surface and 0.029240 → 0.010683 SDF). The color-coded skeleton overlay is drawn over basic renders and embedded in both Basic and Glass 8+8 MP4 videos.',
  xdf: 'Four depth-cutoff LODs (3, 4, 5 and 6) over the 27,289-cell Morton-paged hierarchy. LOD 0 activates the compact base levels; each later LOD enables deeper residuals. Certified conservative bounds propagate through the bounded state-carrying traversal, while analytic gradients reuse the same traversal for normals (one evaluation instead of four finite-difference taps).',
}

export const LOD_ALGORITHMS = ALGORITHM_ORDER.map((id) => {
  const meta = ALGORITHM_META[id]
  return {
    id,
    label: meta.label,
    short: LOD_SHORT[id] ?? meta.label,
    subtitle: meta.tagline,
    detail: LOD_DETAILS[id] ?? meta.description,
    levels: id === 'hybrid'
      ? [
          { depth: '—', memoryKB: 1.7, residuals: 0, rayMs: 2.79 },
          { depth: '≤ 3', memoryKB: 49.0, residuals: 576, rayMs: 2.92 },
          { depth: '≤ 4', memoryKB: 280.6, residuals: 3400, rayMs: 2.54 },
          { depth: '≤ 5', memoryKB: 1257.1, residuals: 15303, rayMs: 2.31 },
          { depth: '≤ 6', memoryKB: 4975.8, residuals: 60631, rayMs: 2.86 },
        ]
      : null,
  }
})

// Hybrid per-LOD payload/memory numbers reported in docs/BENCHMARK.md.
export const OPERATION_CONFIGS = [
  { op: 'Primary', terms: 2, precision: 'FP32', stepScale: 0.85, maxSteps: 192, epsilon: 0.00015, effort: 2 },
  { op: 'Secondary', terms: 2, precision: 'FP32', stepScale: 0.72, maxSteps: 128, epsilon: 0.00015, effort: 1 },
  { op: 'Reflection', terms: 1, precision: 'FP32', stepScale: 0.70, maxSteps: 96, epsilon: 0.00015, effort: 1 },
  { op: 'Refraction', terms: 1, precision: 'FP32', stepScale: 0.70, maxSteps: 96, epsilon: 0.00015, effort: 1 },
  { op: 'Shadow', terms: 1, precision: 'FP32', stepScale: 0.50, maxSteps: 48, epsilon: 0.00025, effort: 1 },
  { op: 'Collision', terms: 2, precision: 'FP32', stepScale: 0.80, maxSteps: 256, epsilon: 0.00005, effort: 2 },
  { op: 'Physics', terms: 1, precision: 'FP32', stepScale: 0.65, maxSteps: 128, epsilon: 0.00010, effort: 1 },
]

export const PRESETS = [
  { name: 'extreme', prims: 5, lods: 4, depth: 5, target: '0.010', memory: '0.5 MB', half: 'validated FP16', thresholds: '0.045 / 50°' },
  { name: 'balanced', prims: 10, lods: 5, depth: 6, target: '0.004', memory: '8 MB', half: 'off', thresholds: '0.025 / 35°', default: true },
  { name: 'high', prims: 16, lods: 6, depth: 7, target: '0.0015', memory: '16 MB', half: 'off', thresholds: '0.010 / 25°' },
  { name: 'reference', prims: 16, lods: 8, depth: 8, target: '0.0005', memory: '32 MB', half: 'off · 160³ reference', thresholds: '0.004 / 15°' },
]

export const DEBUG_MODES = [
  'Normal shaded SDF',
  'Analytical base / LOD0 root',
  'Octree wireframe overlay',
  'Octree depth',
  'LOD index',
  'Per-region empirical error',
  'Residual / correction magnitude',
  'Primitive or coefficient count',
  'Screen-space error',
  'Symmetry / repetition',
  'Reference vs compressed diff',
  'LOD transition highlight',
  'Selected representation family',
  'Parent vs child contribution',
  'Local spectral / wavelet distribution',
  'Conservative certified bounds',
  'Uncertain-hit fallback',
  'Candidate / Pareto count',
  'Shared / transform reuse',
  'Hierarchy optimization decision',
  'Estimated GPU evaluation cost',
  'Per-region memory usage',
  'Symbol index per region',
  'Symbol frequency distribution',
  'Dictionary entry visualization',
  'Symbol reconstruction error',
  'Original vs reconstructed patch',
  'Residual magnitude',
  'Quantization error',
  'Symbol boundaries',
  'Dictionary reuse',
  'Per-region encoded storage',
  'Per-region evaluation cost',
  'Certified vs empirical error',
  'Active refinement level',
  'Adaptive codec per region',
  'Adaptive candidate / Pareto count',
  'Adaptive per-region storage',
  'Adaptive evaluation cost',
  'Adaptive certified vs empirical error',
  'Adaptive decision / fallback / blend',
  'Neural primitive / operator family',
  'Neural active expression complexity',
  'Neural dictionary reuse',
  'Neural refinement / error heatmap',
  'Neural candidate / Pareto count',
  'Neural per-region storage',
  'Neural evaluation cost / bound status',
]

export const MATERIALS = [
  { name: 'Neutral', slug: 'neutral', swatch: '#b8b0a4', note: 'Warm grey reference surface' },
  { name: 'Glass', slug: 'glass', swatch: '#eaf7fa', note: 'Clear dielectric, IOR 1.50, transmission 1.0' },
  { name: 'Water', slug: 'water', swatch: '#a8d6eb', note: 'Analytic ripples, IOR 1.333, absorption' },
  { name: 'Stone', slug: 'stone', swatch: '#756e63', note: 'Mineral layers, pores, fracture veins' },
  { name: 'Earth / Soil', slug: 'earth', swatch: '#4d3320', note: 'Clumpy layers, grains, cavities' },
  { name: 'Sand', slug: 'sand', swatch: '#bd944f', note: 'Fine grains and directional ripples' },
  { name: 'Mud', slug: 'mud', swatch: '#2e241a', note: 'Wet/dry roughness and cracks' },
  { name: 'Metal', slug: 'metal', swatch: '#b8b8c2', note: 'Brushed anisotropy, roughness 0.22' },
  { name: 'Wood', slug: 'wood', swatch: '#754a29', note: 'Growth rings and fibre relief' },
  { name: 'Ceramic', slug: 'ceramic', swatch: '#d1ccc2', note: 'Glaze clearcoat and sparse speckle' },
  { name: 'Ice', slug: 'ice', swatch: '#b8dbef', note: 'Crystalline frost, transmission 0.72' },
  { name: 'Snow', slug: 'snow', swatch: '#dce0eb', note: 'Granular sparkle and subsurface wrap' },
  { name: 'Grass / Vegetation', slug: 'grass', swatch: '#3a7a29', note: 'Organic clumps, blade-like streaks' },
]

export const PIPELINE_STAGES = [
  {
    step: '01',
    title: 'Mesh preprocessing',
    text: 'Normalize the OBJ, check winding, close boundary loops into a watertight solid and build area-weighted surface samples.',
  },
  {
    step: '02',
    title: 'GPU BVH + reference SDF',
    text: 'Morton-coded GPU bitonic sort builds a balanced AABB tree; closest-point distance plus 3-ray majority parity fills a 128³ reference grid.',
  },
  {
    step: '03',
    title: 'GPU field analysis',
    text: '3D Stockham FFT spectral power, Haar detail energy, symmetry/repetition correlation and batched primitive discovery with fitting.',
  },
  {
    step: '04',
    title: 'Hierarchical compression',
    text: 'One CodecRegistry routes to all twenty-five strategies: octree residuals, parent-predicted models, learned symbols, block transforms, BC4, adaptive selection, neural-evolved/per-LOD neural-mimic analytical FLDD and the XDF paged execution-aware runtime.',
  },
  {
    step: '05',
    title: 'Error bounds + validation',
    text: 'Per-leaf per-LOD conservative bounds and bottom-up aggregation, then GPU checks for geometry, normals, topology, thin features and transition blending.',
  },
  {
    step: '06',
    title: 'Versioned .sdfc asset',
    text: 'INFO, EXPR, OCTREE, BOUNDS, META, VALID, REFSURF/REFGRID and FLDD sections with CRC32; format v1.6 adds FLDD type 14 and stays readable back to v1.1.',
  },
  {
    step: '07',
    title: 'GPU runtime + LOD interpolation',
    text: 'lod_select, lod_activate, raymarch and field_query evaluate every algorithm through one runtime — including neural-evolutionary FLDD type 14 and continuous linear field interpolation between adjacent LODs (one second per transition), with no mesh reconstruction or CPU readback.',
  },
  {
    step: '08',
    title: 'Interactive editor + MP4 export',
    text: 'GLFW + Vulkan + ImGui viewer with live recompression, per-region inspection, split/wipe A/B comparison, L0→Ln→L0 playback, Basic/Glass MP4 export via sdfc animate and the Photosphere & Material Lab.',
  },
]

export const COMMANDS = [
  {
    id: 'compress',
    label: 'Compress',
    prompt: '$',
    lines: [
      './build/sdfc compress --input rabbit.obj --output rabbit.sdfc \\',
      '    --preset balanced --embed-reference --report docs/COMPRESSION_REPORT.md',
    ],
  },
  {
    id: 'symbol',
    label: 'Symbol codec',
    prompt: '$',
    lines: [
      './build/sdfc compress --input rabbit.obj --output rabbit_symbol.sdfc \\',
      '    --algorithm symbol --preset balanced --symbol-target 0.004 \\',
      '    --symbol-max-symbols 64 --symbol-memory 6 --symbol-entropy zlib',
    ],
  },
  {
    id: 'neural',
    label: 'Neural trainer',
    prompt: '$',
    lines: [
      'PYTHONPATH=tools python3 -m neural_sdf_trainer train --input rabbit.obj \\',
      '    --output-dir models/rabbit_evolved --probe-budget 42000 --max-nodes 3200',
      './build/sdfc compress --input rabbit.obj --output rabbit_neural.sdfc \\',
      '    --algorithm neural_evolutionary --neural-model models/rabbit_evolved/model.nevs',
    ],
  },
  {
    id: 'lodmimic',
    label: 'LOD mimic trainer',
    prompt: '$',
    lines: [
      'PYTHONPATH=tools python3 -m neural_sdf_trainer train-lod-mimic --input rabbit.obj \\',
      '    --output-dir models/rabbit_lod_mimic --warm-start models/rabbit_ehsc/model.json \\',
      '    --max-depth 6 --max-lods 6 --lod-heads 6 --epochs 60',
      './build/sdfc compress --input rabbit.obj --output rabbit_lod_mimic.sdfc \\',
      '    --algorithm neural_lod_mimic --neural-model models/rabbit_lod_mimic/model.nevs',
    ],
  },
  {
    id: 'lodmimicnormal',
    label: 'LOD mimic + normal',
    prompt: '$',
    lines: [
      'PYTHONPATH=tools python3 -m neural_sdf_trainer train-lod-mimic-normal --input rabbit.obj \\',
      '    --output-dir models/rabbit_lod_mimic_normal --warm-start models/rabbit_lod_mimic/model.json \\',
      '    --max-depth 6 --max-lods 6 --lod-heads 6 --normal-weight 1.0',
      './build/sdfc compress --input rabbit.obj --output rabbit_lod_mimic_normal.sdfc \\',
      '    --algorithm neural_lod_mimic_normal --neural-model models/rabbit_lod_mimic_normal/model.nevs',
    ],
  },
  {
    id: 'lodmimiclip',
    label: 'LOD mimic + Lipschitz',
    prompt: '$',
    lines: [
      'PYTHONPATH=tools python3 -m neural_sdf_trainer train-lod-mimic-lipschitz --input rabbit.obj \\',
      '    --output-dir models/rabbit_lod_mimic_lipschitz --warm-start models/rabbit_lod_mimic_normal/model.json \\',
      '    --max-depth 6 --max-lods 6 --lod-heads 6 --normal-weight 1.0 --lipschitz-weight 2.0',
      './build/sdfc compress --input rabbit.obj --output rabbit_lod_mimic_lipschitz.sdfc \\',
      '    --algorithm neural_lod_mimic_lipschitz --neural-model models/rabbit_lod_mimic_lipschitz/model.nevs',
    ],
  },
  {
    id: 'lodmimiclipinterp',
    label: 'Interpolation-aware Lipschitz NLM',
    prompt: '$',
    lines: [
      'PYTHONPATH=tools python3 -m neural_sdf_trainer train-lod-mimic-lipschitz-interp --input rabbit.obj \\',
      '    --output-dir models/rabbit_lod_mimic_lipschitz_interp \\',
      '    --warm-start models/rabbit_lod_mimic_lipschitz/model.json \\',
      '    --interp-weight 0.75 --interp-epochs 80 --interp-alphas 5',
      './build/sdfc compress --input rabbit.obj --output rabbit_lod_mimic_lipschitz_interp.sdfc \\',
      '    --algorithm neural_lod_mimic_lipschitz_interp \\',
      '    --neural-model models/rabbit_lod_mimic_lipschitz_interp/model.nevs',
    ],
  },
  {
    id: 'nevonlm',
    label: 'Neural evolutionary + NLM',
    prompt: '$',
    lines: [
      'PYTHONPATH=tools python3 -m neural_sdf_trainer train-neural-evolutionary-lod-mimic --input rabbit.obj \\',
      '    --output-dir models/rabbit_neural_evolutionary_lod_mimic',
      './build/sdfc compress --input rabbit.obj --output rabbit_neural_evolutionary_lod_mimic.sdfc \\',
      '    --algorithm neural_evolutionary_lod_mimic \\',
      '    --neural-model models/rabbit_neural_evolutionary_lod_mimic/model.nevs',
    ],
  },
  {
    id: 'nevomixednlm',
    label: 'Evolved + mixed-shape NLM',
    prompt: '$',
    lines: [
      'PYTHONPATH=tools python3 -m neural_sdf_trainer train-neural-evolutionary-mixed-lod-mimic --input rabbit.obj \\',
      '    --output-dir models/rabbit_neural_evolutionary_mixed_lod_mimic',
      './build/sdfc compress --input rabbit.obj --output rabbit_neural_evolutionary_mixed_lod_mimic.sdfc \\',
      '    --algorithm neural_evolutionary_mixed_lod_mimic \\',
      '    --neural-model models/rabbit_neural_evolutionary_mixed_lod_mimic/model.nevs',
    ],
  },
  {
    id: 'nevomeskelnlm',
    label: 'Evolved + rabbit-skeleton NLM',
    prompt: '$',
    lines: [
      'PYTHONPATH=tools python3 -m neural_sdf_trainer train-neural-evolutionary-skeleton-lod-mimic --input rabbit.obj \\',
      '    --output-dir models/rabbit_neural_evolutionary_skeleton_lod_mimic',
      './build/sdfc compress --input rabbit.obj --output rabbit_neural_evolutionary_skeleton_lod_mimic.sdfc \\',
      '    --algorithm neural_evolutionary_skeleton_lod_mimic \\',
      '    --neural-model models/rabbit_neural_evolutionary_skeleton_lod_mimic/model.nevs',
      '# skeleton overlay in stills or videos:',
      './build/sdfc animate --asset rabbit_neural_evolutionary_skeleton_lod_mimic.sdfc --out skeleton.mp4 \\',
      '    --skeleton-overlay models/rabbit_neural_evolutionary_skeleton_lod_mimic/skeleton.overlay --pingpong',
    ],
  },
  {
    id: 'xdf',
    label: 'XDF paged runtime',
    prompt: '$',
    lines: [
      './build/sdfc compress --input rabbit.obj --output rabbit_xdf.sdfc \\',
      '    --algorithm xdf --preset balanced --xdf-error 0.004 --xdf-max-depth 6 \\',
      '    --xdf-lods 5 --xdf-quant-bits 16 --xdf-blend 0.04',
      './build/sdfc query rabbit_xdf.sdfc --manual-lod 3 --gradient \\',
      '    --points "-0.13,0.35,0.01;0.11,-0.48,0.28"',
      './build/sdfc render --asset rabbit_xdf.sdfc --out xdf.png --debug 1',
    ],
  },
  {
    id: 'certify',
    label: 'Certification',
    prompt: '$',
    lines: [
      './build/sdfc certification-selftest --out /tmp/certification_selftest.json',
      './build/sdfc certification-audit assets/algorithms/xdf.sdfc --out /tmp/xdf_cert_manifest.json',
      './build/sdfc compress --input rabbit.obj --output rabbit_certified.sdfc \\',
      '    --algorithm adaptive --certification-profile balanced_safe \\',
      '    --certification-sidecar /tmp/rabbit_cert_manifest.json',
    ],
  },
  {
    id: 'render',
    label: 'Render lab',
    prompt: '$',
    lines: [
      './build/sdfc render --asset rabbit.sdfc --out rabbit_glass.png \\',
      '    --material glass --sky photosphere --width 1280 --height 720',
    ],
  },
  {
    id: 'animate',
    label: 'LOD animation',
    prompt: '$',
    lines: [
      '# linear field interpolation: t in [0,1) L0->L1, [1,2) L1->L2, ... (1 s per transition)',
      './build/sdfc render --asset rabbit.sdfc --out rabbit_lod_f1p5.png --lod-time 1.5',
      '# ping-pong MP4 loop (Basic material); add --material glass --reflection-steps 8 --refraction-steps 8 --eval-effort 2 for Glass 8+8:',
      './build/sdfc animate --asset rabbit.sdfc --out rabbit_lod.mp4 \\',
      '    --width 480 --height 360 --fps 24 --material neutral --sky photosphere --eval-effort 1 --pingpong',
      'python3 scripts/render_lod_animations.py   # all 25 codecs x Basic + Glass 8+8 -> docs/web/media/animations/',
    ],
  },
  {
    id: 'view',
    label: 'Editor',
    prompt: '$',
    lines: [
      './build/sdfc view --compare-dir assets/algorithms --compare-view split \\',
      '    --compare-a hybrid --compare-b wavelet --lod manual --manual-lod 4',
    ],
  },
  {
    id: 'compare',
    label: 'Compare all',
    prompt: '$',
    lines: [
      './build/sdfc compare --input rabbit.obj --preset balanced \\',
      '    --validation-samples 12000 --out-assets assets/algorithms \\',
      '    --out docs/ALGORITHM_BENCHMARK.md --images docs/report/figures/algorithms',
    ],
  },
  {
    id: 'advanced',
    label: 'Advanced trainer',
    prompt: '$',
    lines: [
      'PYTHONPATH=tools python3 -m neural_sdf_trainer train --input rabbit.obj \\',
      '    --output-dir runs/rabbit_advanced --preset balanced \\',
      '    --evolution nsga3 --parameter-optimizer hybrid --mutation-policy contextual \\',
      '    --diversity islands --neural-architecture ensemble \\',
      '    --evaluation multi-fidelity --active-learning true \\',
      '    --topology-loss true --optimize-lods true --simplify-candidates true',
      '# comparative multi-seed benchmark + C++ runtime import verification:',
      'PYTHONPATH=tools python3 -m neural_sdf_trainer benchmark-advanced \\',
      '    --shapes torus --seeds 11,23 --verify-runtime',
    ],
  },
  {
    id: 'test',
    label: 'Tests',
    prompt: '$',
    lines: ['make test   # runs run_tests.py, test_xdf.py, test_adaptive2.py, test_certification.py, test_structure.py, test_multiresolution.py, test_evolution.py, test_universal_compiler.py, test_runtime_scheduler.py, test_autonomous_research.py',
            '# trainer suites (54 tests):', 'PYTHONPATH=tools python3 -m unittest discover -s tools/neural_sdf_trainer/tests -v'],
  },
]

export const REPORT_LINKS = [
  {
    title: 'Complete SDF compression paper',
    file: 'docs/report/technical_report.pdf',
    url: REPORT_URL,
    kind: 'PDF · unified scientific paper with integrated specialist sections · 284 pages',
    desc: 'Single unified scientific paper with one title, abstract, linear table of contents and bibliography: a complete visual gallery of every algorithm result (basic and glass 8+8 renders, difference maps and auto-LOD maps) and every exported LOD for all 25 codecs in basic, difference-map and glass views (394 individual gallery images, compact PDF), continuous L0→Ln→L0 ping-pong linear field-interpolation MP4 animations for all twenty-five codecs in both Basic material and Glass 8+8 (50 clips, 1 s per transition), the XDF paged GPU runtime with analytic gradients and certified bounds, the Adaptive Compression 2.0 calibrated multi-objective hierarchy, the Prompt 05 certified geometry/topology preservation subsystem, the Hierarchical Shape Intelligence & Structural Compression structural prototype, the Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression structural prototype, the Neural Structural Evolution prototype, the Universal SDF Representation Compiler prototype, the SDF Runtime Scheduler & Execution Planner prototype, the Autonomous SDF Research & Compression Intelligence prototype, the Universal Geometric Representation Discovery prototype, the Universal Geometry Compiler & Representation Interoperability prototype, the Geometry Compression at the Information-Theoretic Limit prototype, the Universal Procedural Geometry Discovery and Synthesis prototype, the Universal Geometry Evolution and Self-Improving Representations prototype, the Matched-Cost GPU Rendering Benchmark (isolated Vulkan hardware mesh rasterizer vs dense-buffer, hardware-texture and analytic SDF execution), the Neural LOD Mimic, normal-aware, Lipschitz-constrained, interpolation-aware Lipschitz Neural LOD Mimic and Neural evolutionary + all NLM, Neural evolutionary + mixed-shape NLM and Neural evolutionary + rabbit-skeleton NLM sections, glass 8+8 experiment, interactive unified-viewer documentation, and all specialist designs and benchmarks integrated as internal sections: Neural Evolutionary SDF, Advanced Hybrid Optimization, EHSC design and benchmark, Recursive parent-predicted SDF, Self-optimizing SDF, Symbol dictionary, Multi-codec v1.5, Adaptive Compression 2.0, Certified Geometry & Topology Preservation, Hierarchical Shape Intelligence & Structural Compression, Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression, Neural Structural Evolution, Universal SDF Representation Compiler, SDF Runtime Scheduler and Execution Planner, Autonomous SDF Research and Compression Intelligence, Universal Geometric Representation Discovery, Universal Geometry Compiler and Representation Interoperability, Geometry Compression at the Information-Theoretic Limit, Universal Procedural Geometry Discovery and Synthesis, Universal Geometry Evolution and Self-Improving Representations, Matched-Cost GPU Rendering Benchmark, Photosphere & Material Lab, XDF GPU Runtime Revolution and the Local SDF Mathematical Basis Frontier. A measured Research Prototype Algorithms section covers all twenty-eight follow-on design/prototype entries (CASL, MESP, GLDCL, CPSR, HRRC, SAIT, PRDL, SDF-IR, OER, SRHP, TACP, MVT, XDF, BASIS, Adaptive 2.0 ablations/search studies, Certified Geometry & Topology Preservation, Hierarchical Shape Intelligence & Structural Compression, Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression, Neural Structural Evolution, Universal SDF Representation Compiler, SDF Runtime Scheduler & Execution Planner, Autonomous SDF Research & Compression Intelligence, Universal Geometric Representation Discovery and Universal Geometry Compiler & Representation Interoperability, Geometry Compression at the Information-Theoretic Limit, Universal Procedural Geometry Discovery & Synthesis, Universal Geometry Evolution & Self-Improving Representations and Matched-Cost GPU Rendering Benchmark) with 218 prototype figures, 449 reported metrics, methods and limitations.',
  },
  {
    title: 'XDF GPU runtime revolution',
    file: 'docs/report/xdf_gpu_runtime.pdf',
    url: `${PAGES_URL}report/xdf_gpu_runtime.pdf`,
    kind: 'PDF · implementation and benchmark report · 13 pages',
    desc: 'Production XDF GPU runtime (FLDD evaluator type 15, format v1.7): parent-predicted sparse quadratic residuals in Morton-ordered 64-cell pages with fixed 24-byte cell records, bitsets/prefix ranks/page directories, page-shared 8/16/32-bit quantization, packed coefficient pool, bounded state-carrying traversal, smooth blend-gradient-correct sibling blending, analytic gradients reused for normals, certified conservative bounds and safe stepping, instrumentation, deterministic serialization/malformed-payload rejection, automated tests and same-experiment 25-codec rabbit results.',
  },
  {
    title: 'Adaptive Compression 2.0',
    file: 'docs/report/adaptive_compression_2.pdf',
    url: `${PAGES_URL}report/adaptive_compression_2.pdf`,
    kind: 'PDF · implementation, ablation and search study · 13 pages',
    desc: 'Adaptive Compression 2.0 (FLDD type 13 v2): Vulkan-timestamp GPU calibration (19 kernel families, device/driver metadata, held-out-validated 12-feature cost model and portable fallback), measurable regional features, bounded diverse portfolio, complete 10-objective local/root Pareto records, deterministic bounded-beam global optimization without locked internal choices, homogeneous 256-word execution pages, dictionary pruning/frequency-sorted lookup, LOD-aware schedules, gradient/blending/topology/quantization safety bounds, controlled A–G ablations on the shared rabbit experiment, 12-strategy search/checkpoint study and verification within the current 1581-check automated suite.',
  },
  {
    title: 'Certified Geometry & Topology Preservation',
    file: 'docs/report/certified_geometry_topology.pdf',
    url: `${PAGES_URL}report/certified_geometry_topology.pdf`,
    kind: 'PDF · certification, topology and ablation report · 13 pages',
    desc: 'Prompt 05 shared certification subsystem: outward-rounded interval arithmetic, Bernstein and Taylor enclosures, FP32/FP16/INT16/INT8 quantization-aware bounds, conservative sign classification and safe stepping, blending-gradient and LOD interpolation bounds, explicit statuses and six profiles, 32-byte cold records, zero-set isotopy conditions, adversarial geometry suite, robust mesh topology audit, 0D persistence diagnostics, actual Vulkan numerical validation and controlled ablations A-K. Reports corrected recursive/self-optimizing covering radius and honestly separates empirical evidence, formal local certificates, conditional topology and unresolved regions.',
  },
  {
    title: 'Hierarchical Shape Intelligence & Structural Compression',
    file: 'docs/report/hierarchical_shape_intelligence.pdf',
    url: `${PAGES_URL}report/hierarchical_shape_intelligence.pdf`,
    kind: 'PDF · structural discovery, grammar, dictionary and LOD report · 18 pages',
    desc: 'Prompt 06 standalone research prototype: mandatory audit of MESP/GLDCL/SDF-IR/Symbol/Self-Optimizing/Neural-Evolutionary/EHSC/primitive/symmetry/certification systems; typed typed structural SDF grammar (primitives, CSG, exact/conservative transforms, bounded parameter-slotted definitions/calls, local residuals, analytic gradients); geometry features, arbitrary-orientation primitive fitting, symmetry discovery with approximate residual domains, repetition/instancing, hierarchical segmentation, MDL/Pareto structural synthesis, composite dictionaries, residual-guided primitive proposal, neural-guided search, local residual hierarchy, structural LOD/interpolation and controlled ablations F-M across 26 analytic shapes plus the bunny; 7 figures, 34 tests and honest offline/prototype boundaries.',
  },
  {
    title: 'Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression',
    file: 'docs/report/multiresolution_sdf_intelligence.pdf',
    url: `${PAGES_URL}report/multiresolution_sdf_intelligence.pdf`,
    kind: 'PDF · cross-scale geometry, anisotropic cells and progressive LOD report · 20 pages',
    desc: 'Prompt 07 standalone research prototype: audit of XDF/CPSR/Adaptive 2.0/CASL/TACP/MESP/GLDCL/Symbol/recursive/wavelets/block transforms/tensor train/neural LOD/IR/evaluators; original deterministic procedural aircraft benchmark at low/medium/high complexity with watertight meshes (4,128/8,484/15,748 triangles; 8/13/34 CSG parts, intentional disconnected pod in high); Gaussian scale-space probes; global analytical/quadratic and discovered structural ellipsoid bases; ten-way high-frequency residual basis comparison (Hermite, Chebyshev, Bernstein, Wendland, Haar, TT, dictionary, adaptive cells); exact cross-scale value/gradient/curvature polynomial transport; isotropic octree vs anisotropic kd-tree with oriented PCA bases; overlapping C1 smooth leaf support blending; sparse int8/int16/FP16 adaptive quantization; certification-aware precision allocation; Morton-page byte accounting and CRC serialization; progressive packed LOD/interpolation; methods A–M and ablations 1–10 across 14 shapes under identical splits and the 2,048 B budget; 7 figures and 34 tests; honest CPU-prototype, certification and production-gate boundaries.',
  },
  {
    title: 'Neural Structural Evolution',
    file: 'docs/report/neural_structural_evolution.pdf',
    url: `${PAGES_URL}report/neural_structural_evolution.pdf`,
    kind: 'PDF · evolutionary program synthesis, neural guidance and ablations report · 21 pages',
    desc: 'Prompt 08 standalone research prototype: canonical typed SDF candidates compiled to bounded DAGs with analytic gradients and CRC32 EVO1 serialization; deterministic diverse initialization; 20 structural + 5 multi-resolution + 9 numerical operators; safe AST crossover; NSGA-II / MAP-Elites / Pareto / novelty archives; offline neural MLP + empirical operation prior trained from measured pilot parent-child changes (no runtime neural inference); failure classification and counterexample targeting; multi-fidelity F1-F3 promotion with query-savings accounting; training-only transfer archive with geometry-scaled template adaptation and residual refit; multi-resolution LOD integration; Vulkan-calibrated GPU cost surrogate; methods A-K and controlled K-minus-one/structural/numerical ablations across 15 shapes (9 train / 6 held-out); 9 figures, 82 tests and honest positive/negative results including mixed neural guidance and held-out generalization.',
  },
  {
    title: 'Universal SDF Representation Compiler',
    file: 'docs/report/universal_sdf_representation_compiler.pdf',
    url: `${PAGES_URL}report/universal_sdf_representation_compiler.pdf`,
    kind: 'PDF · compiler, contracts, GPU cost model and planner report · 25 pages',
    desc: 'Prompt 09 standalone research prototype: typed contract-bearing USIR covering analytical/CSG, structural, region-polynomial, sampled-grid, wavelet, symbol-dictionary, tensor-train, RBF, neural-compiled and hybrid families; deterministic USIR1/USC1 serialization and cache; bounded canonicalization/algebraic/CSE-DCE/factoring/precision/error-trim/e-graph passes; CPU and GLSL/SPIR-V compilation; standalone Vulkan timestamp runner; 28-kernel calibrated cost model (held-out R2 0.795 eval / 0.954 march); strict semantic-contract error-budget planner; 14/14 valid GPU families, 10/12 feasible budget runs, selected test topology exact 7/8, mean ray IoU 0.973 and ten controlled experiments/ablations with honest negative precision and empirical-downgrade findings. No production codec, shader or .sdfc format changed.',
  },
  {
    title: 'SDF Runtime Scheduler & Execution Planner',
    file: 'docs/report/sdf_runtime_scheduler_execution_planner.pdf',
    url: `${PAGES_URL}report/sdf_runtime_scheduler_execution_planner.pdf`,
    kind: 'PDF · runtime scheduling, GPU mappings and budget planning report · 21 pages',
    desc: 'Prompt 10 standalone research prototype: production runtime audit (node-parallel LOD select/activate plus per-pixel raymarch inline secondary queries) and separate-protocol rabbit profiles; runtime work model and dependency/priority classes; ten controlled procedural CSG scenes at 256×192 with stable/static/rapid camera sequences; actual Vulkan timestamp measurements and RADV register/spill statistics for ten scheduling strategies (baseline, front-to-back traversal, conservative hierarchical interval pruning, projected-error adaptive LOD with hysteresis, active-ray compaction, persistent work queues, wavefront secondary queues, validated temporal reuse/invalidation, frame-budget planning and combined scheduling); smooth-camera stability, workgroup-size 32/64/128 and persistent-group 16/64/256 mapping sweeps, queue-overflow/adversarial fallbacks, calibrated ridge plan/pass cost model and held-out budget sweep. Reports explicit negative results (persistent/wavefront/compaction slower; hierarchy loses on ten-primitive transparent scene; plan held-out R2 0.420 with 14/20 budgets compliant) and leaves production codecs, shaders, runtime and .sdfc compatibility unchanged.',
  },
  {
    title: 'Autonomous SDF Research & Compression Intelligence',
    file: 'docs/report/autonomous_sdf_research_compression_intelligence.pdf',
    url: `${PAGES_URL}report/autonomous_sdf_research_compression_intelligence.pdf`,
    kind: 'PDF · autonomous research, experiments and promotion gate report · 19 pages',
    desc: 'Prompt 11 standalone research prototype: algorithm catalogue from the actual repository (46 entries: 25 production codecs + 21 research prototypes, provenance and overlap analysis), deterministic 12-shape dataset (8 development / 4 held-out geometry classes), declarative candidate composition over actual USIR encoders with compatibility rejection, isolated checkpointable experiment engine with explicit resource budgets and append-only archive, eight falsifiable hybrid hypotheses, matched-budget comparison of ten discovery strategies (manual, parameter optimization, evolutionary, grammar synthesis, neural-guided, hybrid composition, failure-informed with ablation, cross-geometry transfer, Pareto NSGA-II and combined pipeline), failure analysis, actual Vulkan/SPIR-V finalist validation (10/10 CPU/GPU consistent, max diff 1.15e-7) and strict promotion gate requiring explicit human review with production codecs, shaders and .sdfc assets unchanged.',
  },
  {
    title: 'Universal Geometric Representation Discovery',
    file: 'docs/report/universal_geometric_representation_discovery.pdf',
    url: `${PAGES_URL}report/universal_geometric_representation_discovery.pdf`,
    kind: 'PDF · representation families, conversions, decomposition, LOD, compression and GPU report · 23 pages',
    desc: 'Prompt 12 standalone research prototype: eleven representation families beyond SDFs (existing USIR SDF baseline; polynomial, rational and Fourier spectral implicits; compact Wendland RBF; local Hermite cells; sparse volumetric octrees; parametric Bezier patches; structural CSG programs; hybrids; and validation-constrained adaptive region selection) on a deterministic 14-shape dataset with identical splits/targets, complete UGR/UGRH byte accounting, zero-set vs distance-field semantics, implicit-mesh conversion audits and fitted zero-set exports, automatic decomposition/adaptive selection, representation-specific LOD topology/silhouette transitions, fp16/int16 quantization, shared patch dictionaries (41.6% patch-corpus saving), joint Pareto search and 33 actual Vulkan/SPIR-V representative kernel rows plus composite adaptive-region timings and RADV statistics (max CPU/GPU diff 9.94e-6). The USIR SDF baseline passes target on 14/14 validation and 14/14 test shapes and remains on the test Pareto front on 7/14, while alternatives win validation-feasible bytes on 11/14 and test RMS on 7/14 shapes; patches/seams, sparse occupancy and global implicit limitations are reported honestly, production codecs/shaders/.sdfc assets and Prompt 11 artifacts are unchanged, and 212 dedicated checks were included in the 921-check suite at publication (172 additional Prompt 13 checks bring the current suite to 1093).',
  },
  {
    title: 'Universal Geometry Compiler & Representation Interoperability',
    file: 'docs/report/universal_geometry_compiler_interoperability.pdf',
    url: `${PAGES_URL}report/universal_geometry_compiler_interoperability.pdf`,
    kind: 'PDF · contracts, conversion graph, IR, hybrid boundaries, GPU dispatch report · 18 pages',
    desc: 'Prompt 13 standalone research prototype: typed representation capability/result contracts, 142-edge conversion graph with metadata and capability-gap planning, five cooperating IR layers, ten-stage compiler with cross-representation passes, hybrid spatial composition/boundary contracts validated on canonical 4-family and volume+surface objects (4/4 and 1/1 links passed), automatic validation-constrained region selection with Pareto archives (16 candidates/shape; 5/14 test target pass, 25/56 auto boundary links passed), calibrated execution planner (strategy changed on 3/5 objects, mean speedup 0.736x vs fixed field-march), deterministic versioned UGC1 serialization with lazy loading/unknown-feature/corruption checks, representation-specific LOD and 16-case FP16 precision study (5/16 validation feasible), and actual Vulkan/SPIR-V unified vs specialized GPU execution (unified 0.7725 ms / specialized 0.3243 ms mean, 0/4 vs 4/4 faster, spatial and CPU sampled-ray hit-mask IoU 1.0). The existing USIR SDF-only baseline passes 13/14 at 0.0062 RMS; the universal system reports its mixed-representation interoperability honestly rather than claiming uniform SDF replacement. Production codecs/shaders/.sdfc and prior Prompt 09/12 artifacts remain unchanged; 172 dedicated checks are included in the 1093-check suite.',
  },
  {
    title: 'Geometry Compression at the Information-Theoretic Limit',
    file: 'docs/report/geometry_compression_information_theoretic_limits.pdf',
    url: `${PAGES_URL}report/geometry_compression_information_theoretic_limits.pdf`,
    kind: 'PDF · information theory, conditional lower bounds, MDL, entropy coding and GPU execution report · 17 pages',
    desc: 'Prompt 14 standalone research prototype: information-theoretic foundations (Shannon/conditional entropy, mutual information, source coding, rate-distortion, MDL, Kolmogorov limitations), multi-coordinate geometric rate-distortion model, conditional parameter and C0/C2 bump packing lower-bound constructions (explicit assumptions/constants, not universal tight limits), complete-container MDL representation selection with optional residual corrections (E2: 1,577 B mean vs 5,097 B error-only, saving 3,519 B; 14/14 validation feasible, 9/14 test pass), entropy-aware structural bytecode and repeated-block dictionary coding (E3), conditional spatial coding with plug-in/Miller-Madow/Chao-Shen/order-1/conditional entropy estimates and actual Huffman/arithmetic/context/zlib streams (E4), adaptive bit-packed quantization (E5: mean-4 feature RMS 0.0088 vs uniform 0.0334) and sensitivity-driven allocation (E6: mean-5 sensitivity 0.0090 RMS at 3,841 B vs uniform5 0.0130 at 4,185 B), predictive residual/sparse coding (E7), hierarchical multiresolution entropy coding (E8, honest negative result after per-level metadata), joint rate-distortion optimization (E9: 1,196 B target-feasible vs 3,136 B existing baseline; saving 1,940 B), and actual Vulkan/SPIR-V storage/GPU execution trade-offs for fp32/fp16/int8/int4 packed grid formats (E10: fp32 0.0853 ms accurate vs int4 4,596 B slower at 0.4477 ms, min hit IoU 0.949). A practical estimator separates conditional bounds (9.40 B mean), statistical entropy estimates (5,879 B), USIR baseline (6,684 B), best practical codec (1,033 B), context predictability 24.2% and structural reuse 8.3%, explicitly not claiming optimality. 15 figures, 128 dedicated checks (1,221 at Prompt 14 publication; 1,581 in the current suite), production codecs/shaders/runtime/.sdfc and prior artifacts unchanged.',
  },
  {
    title: 'Universal Procedural Geometry Discovery & Synthesis',
    file: 'docs/report/universal_procedural_geometry_discovery.pdf',
    url: `${PAGES_URL}report/universal_procedural_geometry_discovery.pdf`,
    kind: 'PDF · procedural language, discovery, optimization, library, GPU and selection report · 19 pages',
    desc: 'Prompt 15 standalone research prototype: typed hash-consed procedural DAG with 53 operators and explicit exact/conservative/approximate/generic/residual semantics, deterministic PDG1/PDA1 binary serialization and malformed-stream rejection; automatic primitive/rule discovery with multi-view clustering and greedy CSG assembly (16/25 test target passes, mean 0.0191 RMS), symbolic regression (sparse polynomial/Fourier/RBF/spline), recursive kd-tree decomposition, symmetry/repetition detection and verified folding (86/462 raw bytes saved), hybrid local-polynomial and grid residuals, linear + bounded e-graph optimization (11,282 raw bytes saved on redundant equivalent programs), cross-object PDL1 skeleton library (6,302 zlib bytes saved, 16% cross-object shared-skeleton reuse, verified reconstruction), offline synthetic MLP guidance with zero runtime neural parameters, actual Vulkan/SPIR-V compilation/execution of all 25 discovered programs (max CPU/GPU difference 4.4e-7, hit-mask IoU 1.0), and validation-based automatic representation selection against seven existing codecs (procedural selected on 19/25; 1,226.6 B mean vs 4,275.8 B best existing, with 19/25 vs 25/25 test passes and all six validation/test gaps reported). Includes multi-seed variance, ablations, confidence/calibration, honest failure cases on organic/high-curvature/adversarial shapes, 15 figures, 162 dedicated checks (1,383 at Prompt 15 publication; 1,581 in the current suite), no production codec/shader/runtime/.sdfc or prior artifact modified.',
  },
  {
    title: 'Universal Geometry Evolution & Self-Improving Representations',
    file: 'docs/report/universal_geometry_evolution_self_improving_representations.pdf',
    url: `${PAGES_URL}report/universal_geometry_evolution_self_improving_representations.pdf`,
    kind: 'PDF · typed algorithm graphs, evolution, transfer, hypotheses, CEGIS, composition, promotion gate report · 17 pages',
    desc: 'Prompt 16 standalone research prototype on a deterministic 25-shape protocol: 19 contract-bearing typed operations with input/output/semantics/accuracy/memory/complexity/CPU/GPU/serialization/compatibility fields, deterministic CRC32/SHA-256 GEA1 containers and malformed-stream rejection; constrained six-objective NSGA-II-style Pareto search, novelty and QD archives, typed mutation and safe crossover, geometry-conditioned specialization, knowledge transfer, structured hypothesis generation/testing, counterexample-guided refinement, mathematical composition, resource-aware multi-fidelity search and offline NumPy MLP proposals with zero runtime neural weights. Main evolution evaluated 96 candidates over 8 generations (Pareto archive 48, feasible 64, novelty 64, QD bins 33) producing 11 finalists benchmarked against 10 existing codecs; 11 compositions yielded 3 meaningful advantages and 2 base dominances; 8 hypotheses were tested (1 supported / 7 rejected) with 3 follow-ups; CEGIS reached feasibility; transfer showed mixed byte/RMS trade-offs; 10 single-seed ablations were mixed. All 21 actual Vulkan/SPIR-V finalist rows agree CPU/GPU after correcting an RBF data-layout defect found by differential testing (surrogate/actual eval correlation 0.293), and the strict promotion gate never auto-promotes: two evolved finalists failed automated checks while a reference candidate passed 15/15 checks yet remains pending human review with no production integration. Includes reusable algorithm library (11 verified), 15 figures, 131 dedicated checks (1,581 total), no production codec/shader/runtime/.sdfc or prior Prompt 09-15 artifact modified; production inventory b9a7c03822460a01... unchanged.',
  },
  {
    title: 'Matched-Cost GPU Rendering Benchmark: Original Mesh vs Compressed Executable SDF',
    file: 'docs/report/matched_gpu_rendering_benchmark.pdf',
    url: `${PAGES_URL}report/matched_gpu_rendering_benchmark.pdf`,
    kind: 'PDF · architecture audit, matched GPU benchmark design, isolated measurements and production architecture recommendations · 15 pages',
    desc: 'Prompt-matched benchmark study auditing the 25 production codecs, 27 prior research prototypes, Vulkan compute ray-marching runtime, GPU memory/upload paths, validation metrics and LOD hierarchy. Implements an isolated Vulkan hardware triangle rasterizer and matched compute SDF ray-marchers under identical legacy shading, cameras (medium/close/distant/grazing/back), resolutions (320x240/640x480/1280x720) and RGBA8 output, plus a hardware 3D-texture execution representation and analytic torus SDF. Measured rabbit 69,674-triangle mesh 0.0828 ms vs dense SDF buffer 0.6077 ms and FP16 hardware-texture SDF 0.1054 ms at 640x480 (5.77x texture-vs-buffer speedup, 55.6 dB PSNR agreement, 34.5 dB mesh-vs-SDF PSNR, 0.9982 silhouette IoU); torus 1,048,576-triangle mesh 0.4115 ms vs analytic SDF 0.0756 ms (5.45x SDF faster), 18.9 MB mesh vertex/position+index storage vs 32 B analytic parameters, 46.1 dB PSNR / 0.9990 IoU, crossover around 118k triangles at 640x480. Production Material Lab codec timings remain separately reported (4.0-3631 ms); full PBR-matched mesh rasterizer and shaded runtime of evolved Prompt 16 graphs are explicit gaps. No production codec, shader, runtime or .sdfc asset modified; production inventory unchanged.',
  },
  {
    title: 'Mathematical basis benchmark laboratory',
    file: 'docs/report/mathematical_basis_benchmark.pdf',
    url: `${PAGES_URL}report/mathematical_basis_benchmark.pdf`,
    kind: 'PDF · measured CPU prototype report · 17 pages',
    desc: 'Reproducible identical-protocol CPU benchmark of 10 local SDF representations (constant/linear/quadratic/parent-quadratic baselines, shared/tricubic Hermite, Chebyshev, Legendre, Bernstein, compact Wendland RBF and local tensor-train) across 8 geometries (rabbit + sphere/box/torus/capsule/thin slab/disconnected/high curvature), with adaptive partitions, 5^3 local training, held-out validation, actual serialized bytes, FP32/FP16/INT16/INT8/sparse quantization, hierarchical residual experiments, conservative bounds, analytic gradients, 15 tests and 10 figures. No production codec, shader, format or comparison benchmark was changed.',
  },
  {
    title: 'Local SDF mathematical basis frontier',
    file: 'docs/report/local_sdf_basis_research.pdf',
    url: `${PAGES_URL}report/local_sdf_basis_research.pdf`,
    kind: 'PDF · research report · 35 pages',
    desc: 'Deep research and mathematical analysis of five local SDF approximation families — adaptive Hermite, Chebyshev/Legendre, compact Wendland RBF, Bernstein and local low-rank tensors (TT/HT/CP) — audited against the current quadratic parent-predicted XDF hierarchy. Derives normalized-coordinate residual representations, coefficient storage, analytic-gradient and evaluation complexity, quantization sensitivity, conditioning tables, conservative derivative/range bounds, boundary-continuity conditions, certification requirements and hierarchical integration opportunities. Ranks sparse parent-predicted Chebyshev/Legendre local models (first implementation target), Bernstein control-net certificates and local hierarchical low-rank tensor residuals; clearly separates verified facts, established mathematics, hypotheses and proposed same-experiment validation. No codec, shader, format or production benchmark was changed.',
  },
]

export const DOC_LINKS = [
  { label: 'README', file: 'README.md' },
  { label: 'Architecture', file: 'docs/ARCHITECTURE.md' },
  { label: 'Algorithms survey', file: 'docs/ALGORITHMS.md' },
  { label: 'Algorithm benchmark', file: 'docs/ALGORITHM_BENCHMARK.md' },
  { label: 'LOD benchmark', file: 'docs/BENCHMARK.md' },
  { label: 'Binary format', file: 'docs/FORMAT.md' },
  { label: 'Photosphere & Material Lab', file: 'docs/PHOTOSPHERE_MATERIAL_LAB.md' },
  { label: 'EHSC guide', file: 'docs/EHSC.md' },
  { label: 'LOD interpolation & MP4 animations', file: 'docs/LOD_ANIMATION.md' },
  { label: 'Results gallery (all algos & all LODs)', file: 'docs/RESULTS.md' },
  { label: 'Research prototype results (28 prototypes)', file: 'docs/PROTOTYPE_RESULTS.md' },
  { label: 'Testing (1581 automated checks + 54 trainer tests)', file: 'docs/TESTING.md' },
  { label: 'Advanced optimization guide', file: 'docs/ADVANCED_OPTIMIZATION.md' },
  { label: 'Execution-aware compression design', file: 'docs/EXECUTION_AWARE_COMPRESSION.md' },
  { label: 'Local SDF mathematical basis research (PDF)', file: 'docs/report/local_sdf_basis_research.pdf' },
  { label: 'Mathematical basis benchmark laboratory (PDF)', file: 'docs/report/mathematical_basis_benchmark.pdf' },
  { label: 'Compression report', file: 'docs/COMPRESSION_REPORT.md' },
  { label: 'Comparison JSON (25-codec benchmark)', file: 'assets/algorithms/comparison.json' },
  { label: 'XDF GPU runtime report (PDF)', file: 'docs/report/xdf_gpu_runtime.pdf' },
  { label: 'Adaptive Compression 2.0 report (PDF)', file: 'docs/report/adaptive_compression_2.pdf' },
  { label: 'Adaptive 2.0 calibration metadata', file: 'assets/calibration/current.json' },
  { label: 'Certified Geometry & Topology report (PDF)', file: 'docs/report/certified_geometry_topology.pdf' },
  { label: 'Hierarchical Shape Intelligence & Structural Compression report (PDF)', file: 'docs/report/hierarchical_shape_intelligence.pdf' },
  { label: 'Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression report (PDF)', file: 'docs/report/multiresolution_sdf_intelligence.pdf' },
  { label: 'Neural Structural Evolution report (PDF)', file: 'docs/report/neural_structural_evolution.pdf' },
  { label: 'Universal SDF Representation Compiler report (PDF)', file: 'docs/report/universal_sdf_representation_compiler.pdf' },
  { label: 'SDF Runtime Scheduler & Execution Planner report (PDF)', file: 'docs/report/sdf_runtime_scheduler_execution_planner.pdf' },
  { label: 'Autonomous SDF Research & Compression Intelligence report (PDF)', file: 'docs/report/autonomous_sdf_research_compression_intelligence.pdf' },
  { label: 'Universal Geometric Representation Discovery report (PDF)', file: 'docs/report/universal_geometric_representation_discovery.pdf' },
  { label: 'Universal Geometry Compiler & Representation Interoperability report (PDF)', file: 'docs/report/universal_geometry_compiler_interoperability.pdf' },
  { label: 'Geometry Compression at the Information-Theoretic Limit report (PDF)', file: 'docs/report/geometry_compression_information_theoretic_limits.pdf' },
  { label: 'Universal Procedural Geometry Discovery & Synthesis report (PDF)', file: 'docs/report/universal_procedural_geometry_discovery.pdf' },
  { label: 'Universal Geometry Evolution & Self-Improving Representations report (PDF)', file: 'docs/report/universal_geometry_evolution_self_improving_representations.pdf' },
  { label: 'Matched-Cost GPU Rendering Benchmark report (PDF)', file: 'docs/report/matched_gpu_rendering_benchmark.pdf' },
]
