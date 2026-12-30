// Copies the web-optimised media into web/public/media and generates the
// typed benchmark dataset imported by the Vue app.
//
// Source media: docs/web/media/*.webp (regenerate with
//   python3 scripts/optimize_web_images.py)
// Source metrics: assets/algorithms/comparison.json (written by `sdfc compare`)
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const here = path.dirname(fileURLToPath(import.meta.url))
const webRoot = path.resolve(here, '..')
const repoRoot = path.resolve(webRoot, '..')

const mediaSrc = path.join(repoRoot, 'docs', 'web', 'media')
const mediaDst = path.join(webRoot, 'public', 'media')
const benchmarkSrc = path.join(repoRoot, 'assets', 'algorithms', 'comparison.json')
const imageMetricsSrc = path.join(repoRoot, 'assets', 'algorithms', 'image_metrics.json')
const animationMetricsSrc = path.join(repoRoot, 'assets', 'algorithms', 'lod_animation_metrics.json')
const benchmarkDst = path.join(webRoot, 'src', 'data', 'benchmark.generated.json')

if (!fs.existsSync(mediaSrc)) {
  throw new Error(
    `Missing optimised media in ${mediaSrc}. Run: python3 scripts/optimize_web_images.py`
  )
}
if (!fs.existsSync(benchmarkSrc)) {
  throw new Error(`Missing benchmark data in ${benchmarkSrc}`)
}

fs.rmSync(mediaDst, { recursive: true, force: true })
fs.mkdirSync(mediaDst, { recursive: true })

let imageCount = 0
let videoCount = 0
function copyTree(srcDir, dstDir) {
  fs.mkdirSync(dstDir, { recursive: true })
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    const src = path.join(srcDir, entry.name)
    const dst = path.join(dstDir, entry.name)
    if (entry.isDirectory()) {
      copyTree(src, dst)
    } else if (entry.name.endsWith('.webp')) {
      fs.copyFileSync(src, dst)
      imageCount++
    } else if (entry.name.endsWith('.mp4')) {
      fs.copyFileSync(src, dst)
      videoCount++
    }
  }
}
copyTree(mediaSrc, mediaDst)

const benchmark = JSON.parse(fs.readFileSync(benchmarkSrc, 'utf8'))
if (!Array.isArray(benchmark.algorithms) || benchmark.algorithms.length === 0) {
  throw new Error('comparison.json does not contain an algorithms list')
}

// Merge per-image render-time and estimated-FLOPs metrics derived from
// comparison.json by scripts/generate_image_metrics.py.
if (fs.existsSync(imageMetricsSrc)) {
  const metrics = JSON.parse(fs.readFileSync(imageMetricsSrc, 'utf8'))
  benchmark.costModel = metrics.model
  for (const alg of benchmark.algorithms) {
    const m = metrics.algorithms?.[alg.name]
    if (!m) continue
    alg.flopsEst = m.finest.flops
    alg.renderMsEst = m.finest.renderMs
    alg.imageMetrics = m.images
    for (const p of alg.perLod ?? []) {
      const lm = m.lods?.find((x) => x.lod === p.lod)
      if (!lm) continue
      p.renderMs = lm.renderMs
      p.renderEstimated = lm.renderEstimated
      p.compressSec = lm.compressSec
      p.flops = lm.flops
      p.flopsEstimated = lm.flopsEstimated
      if (lm.diff) p.diff = lm.diff
      if (lm.glass) p.glass = lm.glass
    }
  }
} else {
  console.warn(`Missing ${imageMetricsSrc}; run python3 scripts/generate_image_metrics.py`)
}

// Merge continuous LOD animation MP4 metadata (scripts/render_lod_animations.py).
if (fs.existsSync(animationMetricsSrc)) {
  const animation = JSON.parse(fs.readFileSync(animationMetricsSrc, 'utf8'))
  benchmark.lodAnimation = animation
  for (const alg of benchmark.algorithms) {
    const entry = animation.algorithms?.[alg.name]
    if (!entry) continue
    alg.animation = entry
  }
} else {
  console.warn(`Missing ${animationMetricsSrc}; run python3 scripts/render_lod_animations.py`)
}

// Merge the measured research-prototype results (one JSON per report) into a
// compact generated dataset for the web prototype section.
const prototypesDir = path.join(repoRoot, 'assets', 'prototypes')
const prototypeOrder = [
  'certified', 'mesp', 'gldcl', 'cpsr', 'hrrc', 'traversal',
  'perceptual', 'compiler', 'runtime', 'self_refining', 'topology',
  'temporal', 'xdf', 'basis', 'adaptive2', 'certtopo', 'structure', 'multiresolution', 'evolution',
  'universal_compiler', 'runtime_scheduler', 'autonomous_research', 'universal_geometry',
  'universal_geometry_compiler', 'information_theory', 'procedural_discovery', 'geometry_evolution',
]
const prototypeMeta = {
  certified: {
    short: 'CASL', title: 'Certificate-Aware SDF Layer', report: 'certified_sdf_compression.tex',
    group: 'Certification & compiler', problemClass: 'Certified bounds',
    comparison: 'Interval, corrected-Lipschitz and Bernstein bounds versus dense error and certificate bytes.',
  },
  mesp: {
    short: 'MESP', title: 'Minimal Executable SDF Programs', report: 'evolutionary_minimal_sdf.tex',
    group: 'Representation synthesis', problemClass: 'Program synthesis',
    comparison: 'Minimal executable programs versus target size and held-out field and surface error.',
  },
  gldcl: {
    short: 'GLDCL', title: 'Geometric Language Discovery & Compilation', report: 'geometric_language_discovery.tex',
    group: 'Representation synthesis', problemClass: 'Language discovery',
    comparison: 'Discovered operator programs versus fixed vocabulary in bytes and held-out error.',
  },
  cpsr: {
    short: 'CPSR', title: 'Compiled Paged SDF Runtime', report: 'gpu_native_sdf_architecture.tex',
    group: 'Hierarchical & runtime representation', problemClass: 'Paged runtime',
    comparison: 'Compiled paged bundles versus original runtime payload and upload bytes across 11 assets.',
  },
  hrrc: {
    short: 'HRRC', title: 'Heterogeneous Regional Representation Compiler', report: 'heterogeneous_sdf_representation.tex',
    group: 'Hierarchical & runtime representation', problemClass: 'Regional compression',
    comparison: 'Feature-guided regional portfolio versus baseline across fixed byte budgets.',
  },
  traversal: {
    short: 'SAIT', title: 'Surface-Aware Interval Traversal', report: 'intelligent_sdf_traversal.tex',
    group: 'Traversal & runtime policy', problemClass: 'Interval traversal',
    comparison: 'Hierarchy-first versus baseline sphere traversal: field evaluations, steps, agreement and PSNR.',
  },
  perceptual: {
    short: 'PRDL', title: 'Perceptual Rate-Distortion Layer', report: 'perceptual_sdf_compression.tex',
    group: 'Perceptual & topology', problemClass: 'Perceptual allocation',
    comparison: 'Perceptual versus geometric allocation across multi-view and multi-material renders.',
  },
  compiler: {
    short: 'SDF-IR', title: 'SDF Compiler IR, Passes & Derivatives', report: 'sdf_compiler_architecture.tex',
    group: 'Certification & compiler', problemClass: 'Compiler & derivatives',
    comparison: 'Baseline versus optimized SDF-IR nodes, serialized bytes, equivalence and timing.',
  },
  runtime: {
    short: 'OER', title: 'Self-Optimizing Runtime Policy', report: 'self_optimizing_sdf_runtime.tex',
    group: 'Traversal & runtime policy', problemClass: 'Runtime policy',
    comparison: 'Tensor-train direct versus cached GPU execution: latency, memory and break-even frames.',
  },
  self_refining: {
    short: 'SRHP', title: 'Self-Refining Hierarchical Program', report: 'self_refining_sdf_architecture.tex',
    group: 'Hierarchical & runtime representation', problemClass: 'Self-refining representation',
    comparison: 'Foundation plus staged detail: bytes versus field and surface RMS and on-demand coverage.',
  },
  topology: {
    short: 'TACP', title: 'Topology-Aware Compression Policy', report: 'topology_aware_sdf_compression.tex',
    group: 'Perceptual & topology', problemClass: 'Topology-aware compression',
    comparison: 'Topology-aware versus uniform refinement: exact Betti matches and semantic score.',
  },
  temporal: {
    short: 'MVT', title: 'Continuous-Time Temporal SDF Runtime', report: 'temporal_sdf_compression.tex',
    group: 'Temporal motion', problemClass: 'Continuous-time motion',
    comparison: 'Rigid/similarity motion: storage, GPU timings, field and normal error with live clips.',
  },
  xdf: {
    short: 'XDF', title: 'Execution-Aware Predictive Cell Hierarchy', report: '../EXECUTION_AWARE_COMPRESSION.md',
    group: 'Hierarchical & runtime representation', problemClass: 'Execution-aware hierarchy',
    comparison: 'State-carrying versus ancestor re-evaluation: model evaluations, timing, bytes and cost model.',
  },
  basis: {
    short: 'BASIS', title: 'Mathematical Basis Benchmark Laboratory', report: 'mathematical_basis_benchmark.tex',
    group: 'Representation synthesis', problemClass: 'Local mathematical basis lab',
    comparison: 'Hermite, Chebyshev/Legendre, Bernstein, compact RBF, local tensor-train and baselines under one local/hierarchical/quantization protocol.',
  },
  adaptive2: {
    short: 'ADP2', title: 'Adaptive Compression 2.0', report: 'adaptive_compression_2.tex',
    group: 'Hierarchical & runtime representation', problemClass: 'Adaptive 2.0 ablations',
    comparison: 'Controlled A-G ablations and search strategies on calibrated regional Pareto records for the production adaptive codec.',
  },
  certtopo: {
    short: 'CGTP', title: 'Certified Geometry & Topology Preservation', report: 'certified_geometry_topology.tex',
    group: 'Certification & compiler', problemClass: 'Certified geometry & topology',
    comparison: 'Interval/Bernstein/Taylor bounds, quantization, sign/isotopy conditions, adversarial geometry suite, LOD transitions, GPU numerical checks and ablations A-K.',
  },
  structure: {
    short: 'STRC', title: 'Hierarchical Shape Intelligence & Structural Compression', report: 'hierarchical_shape_intelligence.tex',
    group: 'Structural shape intelligence', problemClass: 'Structural compression',
    comparison: 'Primitive/symmetry/repetition discovery, typed SDF grammar, composite dictionary, neural-guided search, local residual hierarchy and structural LOD ablations F-M.',
  },
  multiresolution: {
    short: 'MRSC', title: 'Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression', report: 'multiresolution_sdf_intelligence.tex',
    group: 'Multi-resolution representation', problemClass: 'Multi-resolution compression',
    comparison: 'Procedural aircraft benchmark, scale-space probes, cross-scale prediction, anisotropic cells, adaptive representation selection, certification-aware allocation and progressive LOD in methods A-M and ablations 1-10.',
  },
  evolution: {
    short: 'NSE', title: 'Neural Structural Evolution', report: 'neural_structural_evolution.tex',
    group: 'Evolutionary & neural synthesis', problemClass: 'Neural structural evolution',
    comparison: 'Methods A-K and ablations: evolved typed SDF programs under one 15-shape protocol, mutation success, Pareto fronts, query savings and held-out accuracy/storage/GPU-surrogate trade-offs.',
  },
  universal_compiler: {
    short: 'USIR', title: 'Universal SDF Representation Compiler', report: 'universal_sdf_representation_compiler.tex',
    group: 'Certification & compiler', problemClass: 'Universal representation compilation',
    comparison: 'Multi-family USIR contracts, bounded passes/e-graph, CPU/GLSL/SPIR-V compilation, calibrated GPU cost model, strict semantic error-budget planning and ten controlled experiments.',
  },
  runtime_scheduler: {
    short: 'RSP', title: 'SDF Runtime Scheduler & Execution Planner', report: 'sdf_runtime_scheduler_execution_planner.tex',
    group: 'Traversal & runtime policy', problemClass: 'Runtime scheduling & execution planning',
    comparison: 'Controlled 10-scene benchmark of 10 runtime scheduling strategies with actual Vulkan timestamps, RADV register stats, temporal stability, GPU mapping sweeps and frame-budget planning.',
  },
  autonomous_research: {
    short: 'ASRI', title: 'Autonomous SDF Research & Compression Intelligence', report: 'autonomous_sdf_research_compression_intelligence.tex',
    group: 'Research & discovery intelligence', problemClass: 'Autonomous research & compression intelligence',
    comparison: 'Controlled 12-shape comparison of ten discovery strategies with catalogue/hypotheses, failure analysis, transfer, actual Vulkan finalists and strict production promotion gating.',
  },
  universal_geometry: {
    short: 'UGR', title: 'Universal Geometric Representation Discovery', report: 'universal_geometric_representation_discovery.tex',
    group: 'Representation synthesis', problemClass: 'Universal geometric representation families',
    comparison: 'Eleven representation families beyond SDFs on one 14-shape protocol: equivalent-error accuracy, complete bytes, CPU/GPU execution, conversions, decomposition, LOD and joint compression.',
  },
  universal_geometry_compiler: {
    short: 'UGC', title: 'Universal Geometry Compiler & Representation Interoperability', report: 'universal_geometry_compiler_interoperability.tex',
    group: 'Certification & compiler', problemClass: 'Universal geometry compilation & interoperability',
    comparison: 'Typed contracts, conversion planning, multi-level IR, hybrid spatial composition/boundaries, region Pareto selection, execution planner, UGC1 serialization, precision/LOD and actual unified vs specialized Vulkan dispatch on one 14-shape protocol.',
  },
  information_theory: {
    short: 'IT14', title: 'Geometry Compression at the Information-Theoretic Limit', report: 'geometry_compression_information_theoretic_limits.tex',
    group: 'Information-theoretic limits', problemClass: 'Information-theoretic geometry compression',
    comparison: 'Conditional packing bounds, entropy estimates, MDL selection, entropy-aware structural/spatial/predictive/hierarchical coding, adaptive quantization, joint rate-distortion and actual Vulkan storage/execution trade-offs on one 14-shape protocol.',
  },
  procedural_discovery: {
    short: 'PDG', title: 'Universal Procedural Geometry Discovery & Synthesis', report: 'universal_procedural_geometry_discovery.tex',
    group: 'Representation synthesis', problemClass: 'Procedural geometry discovery',
    comparison: 'Typed procedural synthesis, symbolic/recursive/symmetry/repetition/hybrid discovery, e-graph/library/neural offline guidance and actual Vulkan execution versus validation-based procedural-vs-codec selection on one 25-shape protocol.',
  },
  geometry_evolution: {
    short: 'GEA', title: 'Universal Geometry Evolution & Self-Improving Representations', report: 'universal_geometry_evolution_self_improving_representations.tex',
    group: 'Evolutionary & neural synthesis', problemClass: 'Self-improving representation evolution',
    comparison: 'Typed algorithm-graph evolution under one deterministic 25-shape protocol: multiobjective/Pareto/novelty/QD search, domain specialization, knowledge transfer, hypotheses, CEGIS refinement, composition, resource-aware orchestration, actual Vulkan checks and human-reviewed promotion.',
  },
}

function formatMetricValue(v) {
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return String(v)
    if (Number.isInteger(v)) return v.toLocaleString('en-US')
    const a = Math.abs(v)
    if (a >= 1000) return v.toFixed(1)
    if (a >= 10) return v.toFixed(2)
    if (a >= 0.01) return v.toFixed(4).replace(/0+$/, '').replace(/\.$/, '')
    if (a === 0) return '0'
    return v.toExponential(3).replace('e+', 'e')
  }
  if (typeof v === 'boolean') return v ? 'true' : 'false'
  if (typeof v === 'string') return v.length > 96 ? v.slice(0, 93) + '…' : v
  return null
}

function flattenMetrics(obj, prefix = '', out = [], depth = 0) {
  if (out.length >= 28 || depth > 4) return out
  if (obj == null) return out
  if (typeof obj !== 'object') {
    const val = formatMetricValue(obj)
    if (val !== null) out.push({ label: prefix || 'value', value: val })
    return out
  }
  if (Array.isArray(obj)) return out
  for (const [k, v] of Object.entries(obj)) {
    if (out.length >= 28) break
    if (v !== null && typeof v === 'object' && !Array.isArray(v)) {
      flattenMetrics(v, prefix ? `${prefix} · ${k}` : k, out, depth + 1)
    } else if (!Array.isArray(v) && typeof v !== 'object') {
      const val = formatMetricValue(v)
      if (val !== null) out.push({ label: prefix ? `${prefix} · ${k}` : k, value: val })
    }
  }
  return out
}

function toList(v) {
  if (Array.isArray(v)) return v.map((x) => String(x)).filter(Boolean)
  if (v && typeof v === 'object') {
    return Object.entries(v)
      .filter(([, x]) => x == null || typeof x !== 'object')
      .map(([k, x]) => `${k.replace(/_/g, ' ')}: ${x}`)
  }
  if (typeof v === 'string' && v.trim()) return [v.trim()]
  return []
}

function normalizeReportPath(raw) {
  let r = String(raw || '').trim()
  if (r.startsWith('docs/report/')) r = r.slice('docs/report/'.length)
  else if (r.startsWith('docs/')) r = `../${r.slice('docs/'.length)}`
  return r
}

function algorithmText(raw, fallback) {
  if (raw && typeof raw === 'object') {
    return String(raw.name || raw.title || raw.form || JSON.stringify(raw).slice(0, 180))
  }
  return String(raw || fallback)
}

function mediaWebPath(raw) {
  const s = String(raw || '').replace(/\\/g, '/').replace(/^\/+/, '')
  if (!s) return ''
  if (s.startsWith('docs/web/media/')) return `media/${s.slice('docs/web/media/'.length)}`
  if (s.startsWith('media/')) return s
  if (s.startsWith('docs/report/')) return `media/${s.slice('docs/report/'.length).replace(/\.png$/i, '.webp')}`
  return s
}

function normalizeAnimations(list) {
  if (!Array.isArray(list)) return []
  return list.map((a) => ({
    id: String(a.id || a.slug || ''),
    title: String(a.title || ''),
    description: String(a.description || ''),
    src: mediaWebPath(a.path || a.src || a.file),
    poster: mediaWebPath(a.poster || ''),
    width: Number(a.width) || 480,
    height: Number(a.height) || 360,
    fps: Number(a.fps) || 24,
    frames: Number(a.frames) || 0,
    durationSec: Number(a.duration_sec ?? a.durationSec) || 0,
    bytes: Number(a.bytes) || 0,
    loop: a.loop !== false,
  })).filter((a) => a.src)
}

const prototypes = []
const curatedIndexPath = path.join(prototypesDir, 'index.json')
if (fs.existsSync(curatedIndexPath)) {
  const curated = JSON.parse(fs.readFileSync(curatedIndexPath, 'utf8'))
  for (const p of curated.prototypes || []) {
    const meta = prototypeMeta[p.slug] || {}
    const figures = (p.figures || []).map((f) => {
      const raw = typeof f === 'string' ? f : (f?.path || f?.file || f?.src || '')
      const stem = path.basename(String(raw)).replace(/\.[^.]+$/, '')
      return {
        src: stem ? `media/prototypes/${stem}.webp` : '',
        caption: typeof f === 'object' ? (f.caption || f.title || '') : '',
      }
    }).filter((f) => f.src)
    prototypes.push({
      slug: p.slug,
      short: p.short || meta.short || String(p.slug).toUpperCase(),
      title: p.title || meta.title || p.slug,
      report: normalizeReportPath(p.report || meta.report || ''),
      group: p.group || meta.group || 'Other problem classes',
      problemClass: p.problemClass || meta.problemClass || 'Research prototype',
      comparison: p.comparison || meta.comparison || '',
      status: String(p.status || 'measured prototype').replace(/_/g, ' '),
      metrics: (p.metrics || []).map((m) => ({
        label: String(m.label || 'metric'),
        value: String(m.value ?? ''),
      })),
      figures,
      animations: normalizeAnimations(p.animations),
    })
  }
} else if (fs.existsSync(prototypesDir)) {
  const files = fs.readdirSync(prototypesDir).filter((f) => f.endsWith('_results.json'))
  const slugOf = (f) => f.replace(/_results\.json$/, '')
  const ordered = [
    ...prototypeOrder.filter((s) => files.includes(`${s}_results.json`)),
    ...files.map(slugOf).filter((s) => !prototypeOrder.includes(s)).sort(),
  ]
  for (const slug of ordered) {
    const src = path.join(prototypesDir, `${slug}_results.json`)
    let data
    try {
      data = JSON.parse(fs.readFileSync(src, 'utf8'))
    } catch {
      continue
    }
    const meta = prototypeMeta[slug] || { short: slug.toUpperCase(), title: data.algorithm || slug, report: data.report || '' }
    let figures = data.figures || []
    if (!Array.isArray(figures)) figures = figures ? [figures] : []
    figures = figures.map((f) => {
      const raw = typeof f === 'string' ? f : (f?.path || f?.file || f?.src || '')
      const stem = path.basename(String(raw)).replace(/\.[^.]+$/, '')
      return {
        src: stem ? `media/prototypes/${stem}.webp` : '',
        caption: typeof f === 'object' ? (f.caption || f.title || '') : '',
      }
    }).filter((f) => f.src)
    const metrics = flattenMetrics(data.metrics || {})
    prototypes.push({
      slug,
      short: meta.short,
      title: meta.title,
      report: normalizeReportPath(data.report || meta.report),
      group: meta.group || 'Other problem classes',
      problemClass: meta.problemClass || 'Research prototype',
      comparison: meta.comparison || '',
      status: String(data.status || 'measured prototype').replace(/_/g, ' '),
      metrics,
      figures,
      animations: normalizeAnimations(data.animations),
    })
  }
}
const prototypeDst = path.join(webRoot, 'src', 'data', 'prototypes.generated.json')
fs.writeFileSync(prototypeDst, JSON.stringify({ prototypes }, null, 2) + '\n', 'utf8')

fs.mkdirSync(path.dirname(benchmarkDst), { recursive: true })
fs.writeFileSync(benchmarkDst, JSON.stringify(benchmark, null, 2) + '\n', 'utf8')

const lodVideoCount = Math.max(videoCount - 2, 0)
console.log(
  `Synced ${imageCount} WebP images and ${videoCount} MP4s (${lodVideoCount} LOD loops + 2 prototype motion clips) -> web/public/media, ` +
    `${benchmark.algorithms.length} benchmark algorithms -> benchmark.generated.json, ` +
    `${prototypes.length} research prototypes (` +
    `${prototypes.reduce((n, p) => n + p.animations.length, 0)} animations) -> prototypes.generated.json`
)
