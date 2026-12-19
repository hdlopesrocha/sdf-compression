// Static explanatory content for the showcase. Measured metrics come from
// assets/algorithms/comparison.json (synced into benchmark.generated.json);
// the tables and descriptions below mirror README.md / docs/*.md.

export const REPO_URL = 'https://github.com/hdlopesrocha/sdf-compression'
export const PAGES_URL = 'https://hdlopesrocha.github.io/sdf-compression/'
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
    tagline: 'Per-region codec selection · 5 LODs',
    description:
      'A hierarchy of octree regions where each region independently selects an analytical, hybrid, recursive, predictive, block-transform, BC4, lifting, symbol, tensor-train or direct fallback model — chosen with Pareto frontiers, shared dictionary accounting and bounded global DP.',
  },
  neural_evolutionary: {
    label: 'Neural evolutionary',
    family: 'neural',
    tagline: 'Hybrid evolutionary optimization · 6 LODs',
    description:
      'A standalone Python/NumPy trainer with advanced hybrid learning: multi-generation evolution that evaluates offspring before selection, preserves error/accuracy/parsimony champion elites, adds fewer-shape and lower-error challengers each generation with monotonic best-so-far history and mutation-outcome learning, balanced solid-volume and surface dataset/neural/refinement fitting with explicit interior/exterior sign-margin and volume-RMS safeguards, NSGA-II/NSGA-III/MOEA-D structural evolution, CMA-ES/differential-evolution/L-BFGS/Adam continuous parameter refinement, UCB1/Thompson/contextual adaptive mutation, MAP-Elites/novelty/island diversity and historical Pareto archives, MLP/SIREN/hash-MLP/ensemble neural proposal models with classifier-guided proposals, active learning, multi-fidelity and quantization-aware exact-size evaluation, LOD/topology-aware selection, compression-aware simplification and versioned deterministic checkpoints. The GPU runtime executes only the exported analytical FLDD type-14 hierarchy — no neural inference at runtime.',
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
]

// Codecs with a rendered LOD colour map in docs/report/figures/algorithms.
export const LOD_MAP_ALGORITHMS = new Set([
  'wavelet',
  'recursive',
  'self_optimizing',
  'symbol',
  'hybrid',
  'predictive',
  'block_transform',
  'lifting_wavelet',
  'tensor_train',
  'adaptive',
  'neural_evolutionary',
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
  adaptive: 'Mixed-codec octree with backward-filled depth cutoffs {0, 3, 4, 5, 6}; deeper regions replace coarse ancestors and switch among analytical, hybrid, recursive, predictive and BC4 models.',
  neural_evolutionary: 'Six progressive depth cutoffs build from the evolved root expression (LOD 0, surface RMS 0.104) through deeper local quadratic residual models to LOD 5 (surface RMS 0.001121).',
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
  { name: 'Glass', slug: 'glass', swatch: '#eaf7fa', note: 'Pale cyan, clearcoat, transmission 0.94' },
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
    text: 'One CodecRegistry routes to all seventeen strategies: octree residuals, parent-predicted models, learned symbols, block transforms, BC4, adaptive selection or neural-evolved analytical FLDD.',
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
    title: 'GPU runtime',
    text: 'lod_select, lod_activate, raymarch and field_query shaders evaluate every algorithm through one runtime — including neural-evolutionary FLDD type 14 — with no mesh reconstruction or CPU readback.',
  },
  {
    step: '08',
    title: 'Interactive editor',
    text: 'GLFW + Vulkan + ImGui viewer with live recompression, per-region inspection, split/wipe A/B comparison and the Photosphere & Material Lab.',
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
    id: 'render',
    label: 'Render lab',
    prompt: '$',
    lines: [
      './build/sdfc render --asset rabbit.sdfc --out rabbit_glass.png \\',
      '    --material glass --sky photosphere --width 1280 --height 720',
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
    lines: ['make test   # builds app + shaders, then runs python3 tests/run_tests.py',
            '# trainer suites (43 tests):', 'PYTHONPATH=tools python3 -m unittest discover -s tools/neural_sdf_trainer/tests -v'],
  },
]

export const REPORT_LINKS = [
  {
    title: 'Technical report',
    file: 'docs/report/technical_report.pdf',
    kind: 'PDF · main report',
    desc: 'Full LaTeX treatment with literature citations, public-domain figures, benchmark tables and measured results across all seventeen codecs.',
  },
  {
    title: 'Neural Evolutionary SDF',
    file: 'docs/neural_evolutionary_sdf.pdf',
    kind: 'PDF · design & implementation report',
    desc: 'Standalone neural/evolutionary trainer, hierarchical analytical expression trees, shape dictionary, NSGA-II Pareto search, adaptive refinement, progressive LOD and GPU FLDD type-14 execution.',
  },
  {
    title: 'Advanced hybrid optimization',
    file: 'docs/neural_evolution_advanced_optimization.pdf',
    kind: 'PDF · design, implementation & benchmark report',
    desc: 'Audit of baseline limitations, solid-volume/surface co-fitting and gap prevention, evaluated-offspring multi-generation learning with non-worsening champion elites and adaptive mutation feedback, module architecture, CMA-ES/DE/L-BFGS, NSGA-III/MOEA-D, MAP-Elites/novelty/islands, adaptive mutation bandits, SIREN/hash/ensemble neural learning, active learning, multi-fidelity evaluation, LOD/topology objectives, checkpoint reproducibility, comparative benchmarks and limitations.',
  },
  {
    title: 'Advanced optimization benchmark',
    file: 'docs/neural_evolution_advanced_benchmark.md',
    kind: 'Markdown · comparative measurements',
    desc: 'Multi-seed comparative trainer benchmark across evolution, continuous optimizer, mutation, neural, evaluation/active-learning and diversity configurations on controlled shapes and repository assets with medians, variability, solid-volume/sign metrics and per-run quantized model metrics.',
  },
  {
    title: 'EHSC — Evolved Hierarchical SDF Compression',
    file: 'docs/evolved_hierarchical_sdf_compression.pdf',
    kind: 'PDF · design report',
    desc: 'Independent EHSC training strategy: 29-output neural geometry scout, balanced solid-volume and surface nine-category sampling, structural expression evolution, composite dictionaries, residual templates, sign-guarded quantization-aware fitting, multi-profile rate–distortion selection and progressive LODs.',
  },
  {
    title: 'EHSC benchmark',
    file: 'docs/ehsc_benchmark.pdf',
    kind: 'PDF · benchmark report',
    desc: 'Extended 160,000-probe rabbit.obj EHSC run: maximum-accuracy, balanced, high-compression and extreme profiles, C++/GPU validation, baseline comparisons, rate–distortion frontier, symmetric_blob check and remaining limitations.',
  },
  {
    title: 'Recursive parent-predicted SDF',
    file: 'docs/report/recursive_design_report.pdf',
    kind: 'PDF · design report',
    desc: 'Specification of the parent correction hierarchy, quantized local models, smooth octant blending and certified covering bounds.',
  },
  {
    title: 'Self-optimizing SDF',
    file: 'docs/report/self_optimizing_sdf.pdf',
    kind: 'PDF · design report',
    desc: 'Automatic mathematical representation discovery, Pareto rate–distortion selection and bounded global hierarchy optimization.',
  },
  {
    title: 'Symbol dictionary design',
    file: 'docs/report/sdf_symbol_dictionary_design.pdf',
    kind: 'PDF · design report',
    desc: 'JPEG-inspired learned SDF vocabulary: patch clustering, transform alignment, sparse DCT residual layers and dictionary optimization.',
  },
  {
    title: 'Multi-codec v1.5 design',
    file: 'docs/report/multi_codec_sdf_compression_design.pdf',
    kind: 'PDF · design report',
    desc: 'Predictive, block transform, BC4 texture, lifting wavelet, tensor-train and adaptive per-region mixed-codec hierarchy.',
  },
  {
    title: 'Photosphere & Material Lab',
    file: 'docs/report/photosphere_material_lab_design.pdf',
    kind: 'PDF · implementation report',
    desc: 'Procedural cosmic environment, thirteen PBR materials, multi-step refraction, multi-bounce reflection and the live two-layer mixer.',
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
  { label: 'Testing (211 C++/GPU + 43 trainer tests)', file: 'docs/TESTING.md' },
  { label: 'Advanced optimization guide', file: 'docs/ADVANCED_OPTIMIZATION.md' },
  { label: 'Compression report', file: 'docs/COMPRESSION_REPORT.md' },
  { label: 'Comparison JSON', file: 'assets/algorithms/comparison.json' },
]
