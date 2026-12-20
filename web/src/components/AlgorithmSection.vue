<script setup>
import { computed, nextTick, ref, watch } from 'vue'
import { asset } from '../utils/asset.js'
import {
  ALGORITHM_META,
  ALGORITHM_ORDER,
  FAMILIES,
  LOD_MAP_ALGORITHMS,
  REPO_BLOB,
} from '../data/content.js'
import { kb, ratio, fixed, deg, ms, integer, flops, approxMs, approxFlops } from '../utils/format.js'

const props = defineProps({
  benchmark: { type: Object, required: true },
})

const algos = computed(() =>
  ALGORITHM_ORDER.map((name, order) => {
    const data = props.benchmark.algorithms.find((a) => a.name === name)
    const meta = ALGORITHM_META[name]
    return { ...data, ...meta, name, order }
  }).filter((a) => a.coreBytes != null)
)

const byName = computed(() => {
  const map = {}
  for (const a of algos.value) map[a.name] = a
  return map
})

const filters = [
  { id: 'all', label: 'All 19' },
  { id: 'baseline', label: 'Grid baselines' },
  { id: 'transform', label: 'Transforms' },
  { id: 'hierarchical', label: 'Hierarchical' },
  { id: 'adaptive', label: 'Adaptive' },
  { id: 'analytical', label: 'Analytical' },
  { id: 'neural', label: 'Neural' },
]

const activeFilter = ref('all')
const selectedName = ref('symbol')
const activeView = ref('render')
const materialMode = ref('basic')
const hovered = ref(null)
const sortKey = ref('order')
const sortDir = ref('asc')
const inspectorEl = ref(null)

const galleryModes = [
  { id: 'render', label: 'Renders' },
  { id: 'diff', label: 'Difference maps' },
  { id: 'lodmap', label: 'LOD maps' },
]
const materialModes = [
  { id: 'basic', label: 'Basic material' },
  { id: 'glass', label: 'Glass · 8+8 bounces' },
]
const galleryMode = ref('render')
const galleryAlgorithms = computed(() =>
  galleryMode.value === 'lodmap'
    ? algos.value.filter((a) => LOD_MAP_ALGORITHMS.has(a.name))
    : algos.value
)

function galleryImageKey(a) {
  if (galleryMode.value === 'render' && materialMode.value === 'glass' && a.imageMetrics?.glass) return 'glass'
  return galleryMode.value
}

function galleryMetric(a) {
  const key = galleryImageKey(a)
  return a.imageMetrics?.[key] ?? a.imageMetrics?.render ?? null
}

function galleryCost(a) {
  const m = galleryMetric(a)
  if (!m) return ''
  return `${approxMs(m.renderMs, m.renderEstimated)} · compress ${fixed(a.compressSec, 2)} s · ${approxFlops(m.flops)} est.`
}

function galleryCostTitle(a) {
  const m = galleryMetric(a)
  if (!m) return `Inspect ${a.label} ${galleryMode.value} screenshot`
  return `${m.renderEstimated ? 'Estimated' : 'Measured'} ray time ${approxMs(m.renderMs, m.renderEstimated)}; measured compression time ${fixed(a.compressSec, 2)} s; estimated ${flops(m.flops)} per 640×480 frame (${m.basis})`
}

const filtered = computed(() => {
  const list =
    activeFilter.value === 'all'
      ? algos.value
      : algos.value.filter((a) => a.family === activeFilter.value)
  const key = sortKey.value
  const dir = sortDir.value === 'asc' ? 1 : -1
  return [...list].sort((a, b) => {
    if (key === 'order') return a.order - b.order
    if (key === 'name') return a.label.localeCompare(b.label) * dir
    if (key === 'thresholdSatisfied') {
      return (Number(a.thresholdSatisfied) - Number(b.thresholdSatisfied)) * dir || a.order - b.order
    }
    const av = key === 'glassMs' ? (a.glassMs ?? 0) : a[key]
    const bv = key === 'glassMs' ? (b.glassMs ?? 0) : b[key]
    return (av - bv) * dir || a.order - b.order
  })
})

const selected = computed(() => byName.value[selectedName.value] ?? algos.value[0])

const views = computed(() => {
  const list = [
    { id: 'render', label: 'Render' },
    { id: 'diff', label: 'Difference map' },
  ]
  if (LOD_MAP_ALGORITHMS.has(selected.value.name)) {
    list.push({ id: 'lodmap', label: 'LOD map' })
  }
  return list
})

watch(selectedName, () => {
  if (activeView.value === 'lodmap' && !LOD_MAP_ALGORITHMS.has(selectedName.value)) {
    activeView.value = 'render'
  }
})

const viewCaption = computed(() => {
  if (activeView.value === 'diff') {
    return 'Reference vs compressed difference (debug mode 11); bright pixels show where the field deviates from the embedded reference grid.'
  }
  if (activeView.value === 'lodmap') {
    return 'Per-region selected LOD colour map (debug mode 5) across the compressed asset.'
  }
  if (materialMode.value === 'glass') {
    return 'GPU ray-marched glass render at the finest LOD (640×480, photosphere sky, effort 2, 8 reflection steps and 8 refraction steps) — rendered without recompressing the asset.'
  }
  return 'GPU ray-marched render of the compressed .sdfc asset at the finest LOD (640×480, basic neutral material, primary rays only).'
})

const selectedImageMetric = computed(() => {
  const a = selected.value
  if (!a) return null
  const key = activeView.value === 'lodmap' ? 'lodmap' : activeView.value === 'diff' ? 'diff'
    : (materialMode.value === 'glass' && a.imageMetrics?.glass ? 'glass' : 'render')
  return a.imageMetrics?.[key] ?? a.imageMetrics?.render ?? null
})

const selectedImageSrc = computed(() => {
  const suffix = activeView.value === 'render' && materialMode.value === 'glass' ? 'glass' : activeView.value
  return `media/algorithms/${selected.value.name}_${suffix}.webp`
})

function select(name) {
  selectedName.value = name
  activeView.value = 'render'
}

function inspectFromGallery(name) {
  selectedName.value = name
  activeView.value = galleryMode.value
  nextTick(() => {
    const el = inspectorEl.value
    if (!el) return
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    window.scrollTo({
      top: el.getBoundingClientRect().top + window.scrollY - 78,
      behavior: reduced ? 'auto' : 'smooth',
    })
  })
}

function setFilter(id) {
  activeFilter.value = id
  if (id !== 'all' && selected.value.family !== id) {
    const first = algos.value.find((a) => a.family === id)
    if (first) select(first.name)
  }
}

function toggleSort(key) {
  if (sortKey.value === key) {
    sortDir.value = sortDir.value === 'asc' ? 'desc' : 'asc'
  } else {
    sortKey.value = key
    sortDir.value = 'asc'
  }
}

const sortableColumns = [
  { key: 'name', label: 'Algorithm', type: 'text' },
  { key: 'coreBytes', label: 'Core KB', type: 'num' },
  { key: 'ratioVsGrid', label: 'Vs grid', type: 'num' },
  { key: 'surfaceRms', label: 'Surface RMS', type: 'num' },
  { key: 'surfaceMax', label: 'Surface max', type: 'num' },
  { key: 'normalMeanDeg', label: 'Normal', type: 'num' },
  { key: 'iou', label: 'IoU', type: 'num' },
  { key: 'lods', label: 'LODs', type: 'num' },
  { key: 'finestRayMs', label: 'Ray ms', type: 'num' },
  { key: 'glassMs', label: 'Glass ms', type: 'num' },
  { key: 'flopsEst', label: 'FLOP est.', type: 'num' },
  { key: 'compressSec', label: 'Compress s', type: 'num' },
  { key: 'thresholdSatisfied', label: 'Status', type: 'text' },
]

/* ---------- Compression frontier scatter (log–log) ---------- */
const chart = { w: 780, h: 340, ml: 64, mr: 22, mt: 24, mb: 46 }

const plot = computed(() => {
  const innerW = chart.w - chart.ml - chart.mr
  const innerH = chart.h - chart.mt - chart.mb
  const xMin = Math.log10(0.85)
  const xMax = Math.log10(4200)
  const yMin = Math.log10(0.00024)
  const yMax = Math.log10(0.04)
  const sx = (v) => chart.ml + ((Math.log10(v) - xMin) / (xMax - xMin)) * innerW
  const sy = (v) => chart.mt + (1 - (Math.log10(v) - yMin) / (yMax - yMin)) * innerH
  const points = algos.value.map((a) => {
    const x = sx(a.ratioVsGrid)
    const y = sy(a.surfaceRms)
    return { ...a, x, y, color: FAMILIES[a.family].color }
  })
  const pointByName = {}
  for (const p of points) pointByName[p.name] = p
  const xTicks = [1, 10, 100, 1000].map((v) => ({ v, x: sx(v), label: v === 1000 ? '1000×' : `${v}×` }))
  const yTicks = [0.0003, 0.001, 0.003, 0.01, 0.03].map((v) => ({
    v,
    y: sy(v),
    label: String(v),
  }))
  return {
    points,
    pointByName,
    xTicks,
    yTicks,
    xMin,
    xMax,
    yMin,
    yMax,
    innerW,
    innerH,
    sx,
    sy,
    hoverPoint: hovered.value ? pointByName[hovered.value] : null,
    selectedPoint: pointByName[selectedName.value],
  }
})

function tooltipBox(p) {
  const w = 196
  const h = 54
  const left = p.x + 14 + w > chart.w - 10 ? p.x - 14 - w : p.x + 14
  const top = Math.max(10, Math.min(chart.h - chart.mb - h, p.y - h / 2))
  return { x: left, y: top, w, h }
}

/* ---------- Algorithm-specific facts & honest caveats ---------- */
const extraFacts = computed(() => {
  const a = selected.value
  if (!a) return []
  const facts = []
  const add = (label, value) => {
    if (value !== undefined && value !== null && value !== '') facts.push({ label, value })
  }
  if (a.name === 'symbol') {
    add('Dictionary', `${a.symbolBlockSymbols + a.symbolCosineSymbols} symbols (${a.symbolBlockSymbols} block + ${a.symbolCosineSymbols} cosine)`)
    add('Dictionary refs', `${integer(a.symbolBlockNodes + a.symbolCosineNodes)} nodes`)
    add('Residual layers', `${integer(a.symbolResidualNodes)} nodes`)
    add('Local fallbacks', `${integer(a.symbolFallbackBlockNodes + a.symbolFallbackPolyNodes)}`)
    add('Entropy', `${fixed(a.symbolEntropyBits, 2)} bits/node`)
    add('Global pass', `${a.symbolOptimizationStatus} · pruned ${a.symbolPrunedSymbols}`)
  } else if (a.name === 'recursive') {
    add('Quantization', `${a.recursiveQuantBits}-bit`)
    add('Coefficients', integer(a.recursiveCoeffCount))
    add('Model mix', `${integer(a.recursiveConstantNodes)} const · ${integer(a.recursiveLinearNodes)} linear · ${integer(a.recursiveQuadraticNodes)} quad · ${integer(a.recursiveSpectralNodes)} spectral`)
    add('Nodes', integer(a.codecBlockCount))
  } else if (a.name === 'self_optimizing') {
    add('Coefficients', integer(a.selfOptCoeffCount))
    add('Candidates', `${integer(a.selfOptCandidateEvaluations)} evals · ${integer(a.selfOptParetoFrontierTotal)} Pareto`)
    add('Selected mix', `${integer(a.selfOptQuadraticNodes)} quad · ${integer(a.selfOptWaveletNodes)} wavelet · ${integer(a.selfOptSpectralNodes)} spectral`)
    add('Global pass', `${a.selfOptGlobalStatus}`)
    add('Certified nodes', integer(a.selfOptBoundCertifiedNodes))
  } else if (a.name === 'hybrid') {
    add('Octree nodes', integer(a.octreeNodeCount))
    add('Leaves', integer(a.octreeLeafCount))
    add('Expression bytes', `${kb(a.expressionBytes)} KB`)
    add('Residual bytes', `${kb(a.residualBytes)} KB`)
    add('Octree + bounds', `${kb(a.octreeBytes)} KB`)
  } else if (a.name === 'predictive') {
    add('Blocks', `${integer(a.codecBlockCount)} × ${a.codecBlockSize}³`)
    add('Quantization', `${a.codecQuantBits}-bit`)
    add('Layers', a.codecLayerCount)
    add('RLE blocks', integer(a.rleBlocks))
    add('Runtime', a.codecRuntimeMode)
  } else if (a.name === 'block_transform') {
    add('Blocks', `${integer(a.codecBlockCount)} × ${a.codecBlockSize}³`)
    add('Transform', a.codecTransform?.toUpperCase())
    add('Quantization', `${a.codecQuantBits}-bit`)
    add('Layers', a.codecLayerCount)
    add('Runtime', a.codecRuntimeMode)
  } else if (a.name === 'gpu_texture') {
    add('Format', a.codecTextureFormat?.toUpperCase())
    add('Blocks', `${integer(a.codecBlockCount)} × ${a.codecBlockSize}×${a.codecBlockSize}`)
    add('BC4 UNORM / SNORM', `${a.bc4UnormSupported ? 'supported' : 'no'} / ${a.bc4SnormSupported ? 'supported' : 'no'}`)
    add('Runtime', a.codecRuntimeMode)
  } else if (a.name === 'lifting_wavelet') {
    add('Blocks', `${integer(a.codecBlockCount)} × ${a.codecBlockSize}³`)
    add('Wavelet', a.codecWavelet?.toUpperCase())
    add('Boundary', a.codecBoundaryMode)
    add('Quantization', `${a.codecQuantBits}-bit`)
    add('Layers', a.codecLayerCount)
  } else if (a.name === 'tensor_train') {
    add('Blocks', `${integer(a.codecBlockCount)} × ${a.codecBlockSize}³`)
    add('Max rank', a.codecMaxRank)
    add('Quantization', `${a.codecQuantBits}-bit`)
    add('Layers', a.codecLayerCount)
    add('Runtime', a.codecRuntimeMode)
  } else if (a.name === 'neural_evolutionary') {
    add('Model', `${a.neuralModelSource === 1 ? 'trainer NEVS' : 'built-in C++'} · ${a.neuralModelFormat}`)
    add('Nodes', `${integer(a.neuralNodeCount)} (${integer(a.neuralLeafNodes)} leaves · depth ${a.neuralMaxDepth})`)
    add('Instructions', `${integer(a.neuralInstructionCount)} · ${integer(a.neuralPrimitiveCount)} primitives`)
    add('Dictionary', `${integer(a.neuralDictionaryEntries)} entries · ${integer(a.neuralDictionaryRefs)} refs`)
    add('Evolution', `${a.neuralGenerationCount} gens · pop ${a.neuralPopulationSize} · ${integer(a.neuralCandidateCount)} candidates`)
    add('Pareto', `${a.neuralParetoCount} solutions · selected ${a.neuralSelection}`)
    add('Guidance ablation', `Δ ${fixed(a.neuralGuidanceDelta, 3)}`)
    add('Trainer time', `${fixed(a.neuralTrainingTimeSec, 1)} s`)
    add('Params', `${a.neuralQuantBits}-bit`)
  } else if (a.name === 'adaptive') {
    add('Regions', `${integer(a.adaptiveRegions)} (${integer(a.adaptiveLeaves)} leaves)`)
    add('Selected codecs', `${a.adaptiveCodecUsage.hybrid} hybrid · ${a.adaptiveCodecUsage.recursive} recursive · ${a.adaptiveCodecUsage.predictive} predictive · ${a.adaptiveCodecUsage.gpu_texture} BC4`)
    add('Candidates', `${integer(a.adaptiveCandidateCount)} · ${integer(a.adaptiveParetoTotal)} Pareto`)
    add('Fallbacks', `${a.adaptiveFallbackRegions} · ${a.adaptiveStatus}`)
    add('Certified near', `${fixed(a.boundNear, 5)} vs empirical ${fixed(a.boundNearEmpirical, 5)}`)
  } else if (a.name === 'wavelet') {
    add('Detail cells', integer(a.keptDetailCells))
    add('Threshold', a.waveletThreshold)
    add('Bound kind', a.boundKind)
  } else if (a.name === 'narrowband') {
    add('Kept bricks', integer(a.keptBricks))
    add('Band width', a.bandWidth)
    add('Bound kind', a.boundKind)
  } else if (a.name === 'neural_lod_mimic' || a.name === 'neural_lod_mimic_normal') {
    const m = a.neuralLodMimic || {}
    add('LOD students', `${m.studentLods?.length ?? 6} neural students · ${m.studentEpochs ?? (m.normalAware ? 200 : 60)} epochs · hidden ${m.studentHidden ?? 32}${m.normalAware ? ' · normal head' : ''}`)
    add('Student RMS', `${fixed(m.studentAverageSurfaceRms, 5)} average surface RMS`)
    if (m.normalAware) add('Student normal', `${fixed(m.studentAverageNormalDeg, 2)}° mean normal head error`)
    if (m.normalAware) add('Normal refit', `${m.normalRefit?.fitted ?? 0} leaves fitted · ${m.normalRefit?.rejected ?? 0} rejected · w ${fixed(m.normalRefit?.gradient_weight ?? m.normalLossWeight, 2)}`)
    add('Warm start', m.warmStart || '—')
    add('LOD cutoffs', (a.perLod || []).map((p) => p.lod).join(', '))
    add('Runtime', m.runtimeNote || 'analytical FLDD type-14 only')
  }
  if (!facts.length && a.storedFieldBytes !== a.runtimeFieldBytes) {
    add('Stored field', `${kb(a.storedFieldBytes)} KB`)
    add('Runtime field', `${kb(a.runtimeFieldBytes)} KB`)
  } else if (facts.length && a.storedFieldBytes !== a.runtimeFieldBytes) {
    add('Stored / runtime field', `${kb(a.storedFieldBytes)} / ${kb(a.runtimeFieldBytes)} KB`)
  }
  return facts
})

const caution = computed(() => {
  const a = selected.value
  if (!a) return ''
  switch (a.name) {
    case 'neural_evolutionary':
      return 'The neural network, classifiers, ensembles and adaptive optimizer are training-time only: the exported artifact stores compact analytical expressions and local quadratic residuals (no per-ray neural inference). Current training balances solid interior/exterior volume with surface fitting (35% volume weight, sign-margin loss, weighted sign-guarded refinement and volume/sign metrics) so surface-only shells do not create holes or phantom solids; multi-generation evolution evaluates offspring before selection, preserves accuracy/parsimony/balanced champion elites, adds lower-error and fewer-shape challengers each generation and records monotonic best-so-far history; the committed rabbit artifact predates sampler v3 and meets measured geometry/normal thresholds, while certified leaf bounds stay loose (conservative refinement target NOT met) and topology component counting differs on some LODs while IoU stays above 0.98.'
    case 'neural_lod_mimic':
      return 'The per-LOD neural students are training-time teachers only: the exported 345.1 KB artifact is an analytical FLDD type-14 hierarchy (4 primitives, 2,049 nodes, 6 LODs) with no per-ray neural inference. It reaches 0.00170 surface RMS and 0.00752 max error with 11.40° mean normal error, IoU 0.9983 and thresholds satisfied; standalone CPU validation is used for its committed metrics. The rabbit artifact warm-starts its octree from the EHSC analytical prior while retraining the neural LOD students and revalidating every LOD; certified bounds remain empirical/local.'
    case 'neural_lod_mimic_normal':
      return 'Normal-aware Neural LOD Mimic adds an auxiliary surface-normal head to every per-LOD neural student and refits leaf quadratic residuals with value-plus-normal-gradient constraints against 60,000 exact surface samples and 30,000 near-surface probes. The exported 345.1 KB FLDD type-14 hierarchy keeps the same 2,049 nodes and 6 LODs with no per-ray neural inference, improving surface RMS from 0.00170 to 0.001477, max error from 0.00752 to 0.006808, normal error from 11.40° to 9.63° and IoU to 1.0000 while thresholds remain satisfied; standalone CPU validation is used for its committed metrics and certified bounds remain empirical/local.'
    case 'analytical':
      return 'Analytical CSG alone fails the measured geometry and normal thresholds (surface max 0.123 vs 0.025 limit, normal mean 42.6° vs 35°) and is reported as UNSATISFIED. It is kept as the LOD 0 base of hybrid.'
    case 'symbol':
      return 'Smallest accurate multi-LOD core, but the slowest ray march measured: multi-family dispatch, conservative Lipschitz-aware stepping and near-hit fallback raise traversal cost. Certified bounds are valid but very loose (0.256 vs ≈0.004 empirical).'
    case 'recursive':
      return 'Certified Lipschitz+covering bounds are valid but intentionally loose (near-surface 0.091 vs ≈0.005 empirical), so the conservative refinement target is reported NOT met while measured thresholds pass.'
    case 'self_optimizing':
      return 'Certified bounds are valid but very conservative (0.090 vs ≈0.010 empirical); candidate fitting and multi-family evaluation make it one of the slower codecs on the shared test GPU.'
    case 'adaptive':
      return 'Per-region codec selection pays off in storage (1,239 KB, 6.61×) with no fallback regions, but certified bounds are loose (0.195 vs 0.005 empirical) and mixed traversal costs more than single-codec transforms.'
    case 'hybrid':
      return 'Satisfies measured thresholds, while the conservative leaf-bound target is explicitly reported NOT met (0.0233 sampled bound vs 0.004 target). Most of the payload is octree metadata and bounds, not residuals.'
    case 'narrowband':
      return 'Near-surface bricks are clamped to ±0.10; far-field queries rely on the conservative 32³ proxy, which dominates volume SDF error (0.020 RMS) while surface accuracy stays identical to the dense grid.'
    case 'wavelet':
      return 'Sparse multi-level traversal is slower than dense trilinear lookup; 26-neighbour detail-cell dilation removes most boundary artifacts at the cost of extra detail cells.'
    case 'none':
    case 'uniform16':
    case 'deflate16':
      return 'Ratios are measured against the 8,192,000-byte 128³ FP32 grid. The raw OBJ is 2,352 KB, so dense representations can be larger than the source mesh (ratio vs OBJ below 1×).'
    default:
      return ''
  }
})

const chartAria = computed(() => {
  const best = algos.value.reduce((m, a) => (a.ratioVsGrid > m.ratioVsGrid ? a : m), algos.value[0])
  return `Log-log scatter of compression ratio versus surface RMS for 19 algorithms. Hover or focus a codec to inspect it. Highest ratio: ${best.label}.`
})
</script>

<template>
  <section id="algorithms" class="section" aria-labelledby="algorithms-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow eyebrow--amber">02 — Algorithm benchmark</p>
        <h2 id="algorithms-title" class="section-title">One format, <em>nineteen strategies</em></h2>
        <p class="section-lede">
          Every codec is compressed from the same Stanford bunny and measured by the same GPU
          validation pipeline: 12,000 surface samples, geometry, normals, topology and exact
          serialized sizes. Pick a point or a row to inspect its render, difference map and metrics.
        </p>
      </div>

      <!-- Frontier scatter -->
      <div class="frontier panel" v-reveal>
        <div class="frontier-head">
          <div>
            <span class="tag mono">Compression frontier</span>
            <h3>Core size <span class="vs">vs</span> surface RMS</h3>
            <p class="mono hint">log–log scale · smaller is better ↙</p>
          </div>
          <div class="legend">
            <span v-for="(fam, key) in FAMILIES" :key="key" class="legend-item mono">
              <i :style="{ background: fam.color }"></i>{{ fam.short }}
            </span>
          </div>
        </div>

        <div class="chart-wrap">
          <svg :viewBox="`0 0 ${chart.w} ${chart.h}`" class="chart" role="img" :aria-label="chartAria">
            <!-- plot background -->
            <rect
              :x="chart.ml"
              :y="chart.mt"
              :width="chart.w - chart.ml - chart.mr"
              :height="chart.h - chart.mt - chart.mb"
              rx="10"
              fill="rgba(5,9,18,0.65)"
              stroke="rgba(128,170,225,0.14)"
            />

            <!-- vertical grid + x labels -->
            <g v-for="t in plot.xTicks" :key="`x${t.v}`">
              <line :x1="t.x" :x2="t.x" :y1="chart.mt" :y2="chart.h - chart.mb" stroke="rgba(128,170,225,0.11)" stroke-dasharray="3 5" />
              <text :x="t.x" :y="chart.h - chart.mb + 20" text-anchor="middle" class="axis-label">{{ t.label }}</text>
            </g>
            <!-- horizontal grid + y labels -->
            <g v-for="t in plot.yTicks" :key="`y${t.v}`">
              <line :x1="chart.ml" :x2="chart.w - chart.mr" :y1="t.y" :y2="t.y" stroke="rgba(128,170,225,0.11)" stroke-dasharray="3 5" />
              <text :x="chart.ml - 10" :y="t.y + 3.5" text-anchor="end" class="axis-label">{{ t.label }}</text>
            </g>

            <!-- axis titles -->
            <text :x="chart.ml + (chart.w - chart.ml - chart.mr) / 2" :y="chart.h - 8" text-anchor="middle" class="axis-title">Core compression ratio vs 128³ FP32 grid (×)</text>
            <text :x="15" :y="chart.mt + (chart.h - chart.mt - chart.mb) / 2" text-anchor="middle" class="axis-title" :transform="`rotate(-90 15 ${chart.mt + (chart.h - chart.mt - chart.mb) / 2})`">Surface RMS error</text>

            <!-- selected vertical/horizontal guides -->
            <g v-if="plot.selectedPoint" opacity="0.55">
              <line :x1="plot.selectedPoint.x" :x2="plot.selectedPoint.x" :y1="chart.mt" :y2="chart.h - chart.mb" stroke="#45f0d0" stroke-width="0.8" stroke-dasharray="2 5" />
              <line :x1="chart.ml" :x2="plot.selectedPoint.x" :y1="plot.selectedPoint.y" :y2="plot.selectedPoint.y" stroke="#45f0d0" stroke-width="0.8" stroke-dasharray="2 5" />
            </g>

            <!-- points -->
            <g
              v-for="p in plot.points"
              :key="p.name"
              class="point"
              :class="{ selected: selectedName === p.name, hovered: hovered === p.name }"
              :transform="`translate(${p.x} ${p.y})`"
              tabindex="0"
              role="button"
              :aria-label="`${p.label}: ${kb(p.coreBytes)} KB, ${ratio(p.ratioVsGrid)} times smaller than grid, surface RMS ${fixed(p.surfaceRms, 6)}`"
              @mouseenter="hovered = p.name"
              @mouseleave="hovered = null"
              @focus="hovered = p.name"
              @blur="hovered = null"
              @click="select(p.name)"
              @keydown.enter.prevent="select(p.name)"
              @keydown.space.prevent="select(p.name)"
            >
              <circle r="16" fill="transparent" />
              <circle v-if="selectedName === p.name" r="12" fill="none" :stroke="p.color" stroke-opacity="0.6" stroke-width="1.4" />
              <circle :r="selectedName === p.name ? 7 : 5.5" :fill="p.color" :fill-opacity="selectedName === p.name ? 1 : 0.82" stroke="#05070f" stroke-width="1.5" />
            </g>

            <!-- labels for selected and hovered -->
            <g v-if="plot.selectedPoint" class="point-label">
              <text
                :x="plot.selectedPoint.x + 13"
                :y="plot.selectedPoint.y - 9"
                :text-anchor="plot.selectedPoint.x > chart.w - 190 ? 'end' : 'start'"
                :transform="plot.selectedPoint.x > chart.w - 190 ? `translate(${-26} 0)` : undefined"
              >{{ plot.selectedPoint.name }}</text>
            </g>

            <!-- tooltip -->
            <g v-if="plot.hoverPoint" :transform="`translate(${tooltipBox(plot.hoverPoint).x} ${tooltipBox(plot.hoverPoint).y})`" class="tooltip">
              <rect :width="tooltipBox(plot.hoverPoint).w" :height="tooltipBox(plot.hoverPoint).h" rx="9" fill="#08101d" stroke="rgba(140,190,245,0.35)" />
              <text x="12" y="18" class="tt-title">{{ plot.hoverPoint.name }}</text>
              <text x="12" y="35" class="tt-line">{{ kb(plot.hoverPoint.coreBytes) }} KB · {{ ratio(plot.hoverPoint.ratioVsGrid) }}× · RMS {{ fixed(plot.hoverPoint.surfaceRms, 5) }}</text>
              <text x="12" y="48" class="tt-line">{{ plot.hoverPoint.lods }} LOD{{ plot.hoverPoint.lods > 1 ? 's' : '' }} · {{ plot.hoverPoint.thresholdSatisfied ? 'thresholds satisfied' : 'thresholds UNSATISFIED' }}</text>
            </g>
          </svg>
        </div>
      </div>

      <!-- Family filters -->
      <div class="filter-row" role="group" aria-label="Filter algorithms by family" v-reveal>
        <button
          v-for="f in filters"
          :key="f.id"
          type="button"
          class="chip"
          :class="{ 'is-active': activeFilter === f.id }"
          :aria-pressed="activeFilter === f.id ? 'true' : 'false'"
          @click="setFilter(f.id)"
        >
          {{ f.label }}
        </button>
      </div>

      <!-- Selected algorithm inspector -->
      <div ref="inspectorEl" class="inspector panel" v-reveal>
        <div class="inspector-media">
          <div class="media-head">
            <div class="media-tabs" role="tablist" aria-label="Algorithm visualization">
              <button
                v-for="v in views"
                :key="v.id"
                type="button"
                role="tab"
                class="media-tab mono"
                :class="{ active: activeView === v.id }"
                :aria-selected="activeView === v.id ? 'true' : 'false'"
                @click="activeView = v.id"
              >
                {{ v.label }}
              </button>
            </div>
            <div v-if="activeView === 'render'" class="material-switch" role="group" aria-label="Render material">
              <button
                v-for="m in materialModes"
                :key="m.id"
                type="button"
                class="material-btn mono"
                :class="{ active: materialMode === m.id }"
                :aria-pressed="materialMode === m.id ? 'true' : 'false'"
                @click="materialMode = m.id"
              >
                {{ m.label }}
              </button>
            </div>
          </div>
          <div class="media-frame">
            <img
              :src="asset(selectedImageSrc)"
              :alt="`${selected.label} ${activeView} of the compressed SDF${activeView === 'render' && materialMode === 'glass' ? ' with glass material' : ''}`"
              width="640"
              height="480"
              decoding="async"
            />
            <span class="media-badge mono">{{ selected.name }}{{ activeView === 'render' && materialMode === 'glass' ? ' · glass 8+8' : '' }}</span>
            <span v-if="selectedImageMetric" class="media-cost mono">
              {{ approxMs(selectedImageMetric.renderMs, selectedImageMetric.renderEstimated) }} · compress {{ fixed(selected.compressSec, 2) }} s · {{ approxFlops(selectedImageMetric.flops) }} est.
            </span>
          </div>
          <p class="media-caption">{{ viewCaption }}</p>
        </div>

        <div class="inspector-info">
          <div class="inspector-head">
            <span class="family-pill mono" :style="{ '--fam': FAMILIES[selected.family].color }">
              <i></i>{{ FAMILIES[selected.family].short }}
            </span>
            <span
              class="threshold-pill mono"
              :class="selected.thresholdSatisfied ? 'ok' : 'bad'"
            >
              <i class="status-dot"></i>
              {{ selected.thresholdSatisfied ? 'Thresholds satisfied' : 'Thresholds unsatisfied' }}
            </span>
          </div>

          <h3 class="algo-title">{{ selected.label }}</h3>
          <p class="algo-tagline mono">{{ selected.tagline }}</p>
          <p class="algo-desc">{{ selected.description }}</p>

          <div class="metrics-grid">
            <div class="metric">
              <span class="mono m-label">Core payload</span>
              <strong>{{ kb(selected.coreBytes) }} <small>KB</small></strong>
            </div>
            <div class="metric">
              <span class="mono m-label">vs 128³ grid</span>
              <strong>{{ ratio(selected.ratioVsGrid) }}<small>×</small></strong>
            </div>
            <div class="metric">
              <span class="mono m-label">vs OBJ mesh</span>
              <strong>{{ ratio(selected.ratioVsMesh) }}<small>×</small></strong>
            </div>
            <div class="metric">
              <span class="mono m-label">Surface RMS</span>
              <strong>{{ fixed(selected.surfaceRms, 6) }}</strong>
            </div>
            <div class="metric">
              <span class="mono m-label">Surface max</span>
              <strong>{{ fixed(selected.surfaceMax, 6) }}</strong>
            </div>
            <div class="metric">
              <span class="mono m-label">Normal mean</span>
              <strong>{{ deg(selected.normalMeanDeg) }}</strong>
            </div>
            <div class="metric">
              <span class="mono m-label">Topology IoU</span>
              <strong>{{ fixed(selected.iou, 4) }}</strong>
            </div>
            <div class="metric">
              <span class="mono m-label">LOD levels</span>
              <strong>{{ selected.lods }}</strong>
            </div>
            <div class="metric">
              <span class="mono m-label">Finest ray</span>
              <strong>{{ ms(selected.finestRayMs) }}</strong>
            </div>
            <div class="metric">
              <span class="mono m-label">Auto-LOD ray</span>
              <strong>{{ ms(selected.autoRayMs) }}</strong>
            </div>
            <div class="metric">
              <span class="mono m-label">Glass ray (8+8)</span>
              <strong>{{ selected.glass ? ms(selected.glass.renderMs) : '—' }}</strong>
            </div>
            <div class="metric">
              <span class="mono m-label">Est. FLOPs / frame</span>
              <strong>{{ approxFlops(selected.flopsEst) }}</strong>
            </div>
            <div class="metric">
              <span class="mono m-label">Compress time</span>
              <strong>{{ fixed(selected.compressSec, 2) }} <small>s</small></strong>
            </div>
            <div class="metric">
              <span class="mono m-label">On-disk file</span>
              <strong>{{ kb(selected.fileBytes) }} <small>KB</small></strong>
            </div>
          </div>

          <dl v-if="extraFacts.length" class="extra-facts">
            <div v-for="f in extraFacts" :key="f.label" class="extra-fact">
              <dt class="mono">{{ f.label }}</dt>
              <dd>{{ f.value }}</dd>
            </div>
          </dl>

          <div v-if="caution" class="note-box">
            <span class="mono note-icon" aria-hidden="true">!</span>
            <p><strong>Honest note.</strong> {{ caution }}</p>
          </div>

          <a
            class="doc-link mono"
            :href="`${REPO_BLOB}/docs/ALGORITHM_BENCHMARK.md`"
            target="_blank"
            rel="noopener noreferrer"
          >
            Full benchmark report →
          </a>
        </div>
      </div>

      <!-- Compression screenshot gallery -->
      <div class="shots-block" v-reveal>
        <div class="shots-head">
          <div>
            <span class="tag mono">Compression screenshots</span>
            <h3>All {{ algos.length }} compressed SDFs, side by side</h3>
            <p>
              Every codec rendered on the same Stanford bunny at 640×480. Switch between shaded
              renders, reference difference maps and per-region LOD maps — every image shows its
              GPU ray-march time, compression time and estimated FLOPs per frame. Click a screenshot
              to inspect its metrics, storage and caveats above.
            </p>
          </div>
          <div class="shot-controls">
            <div v-if="galleryMode === 'render'" class="material-switch" role="group" aria-label="Gallery render material">
              <button
                v-for="m in materialModes"
                :key="`g-${m.id}`"
                type="button"
                class="material-btn mono"
                :class="{ active: materialMode === m.id }"
                :aria-pressed="materialMode === m.id ? 'true' : 'false'"
                @click="materialMode = m.id"
              >
                {{ m.label }}
              </button>
            </div>
            <div class="shot-modes mono" role="tablist" aria-label="Compression screenshot type">
              <button
                v-for="mode in galleryModes"
                :key="mode.id"
                type="button"
                role="tab"
                class="shot-mode"
                :class="{ active: galleryMode === mode.id }"
                :aria-selected="galleryMode === mode.id ? 'true' : 'false'"
                @click="galleryMode = mode.id"
              >
                {{ mode.label }}
              </button>
            </div>
          </div>
        </div>
        <div class="shot-grid">
          <button
            v-for="a in galleryAlgorithms"
            :key="`${galleryMode}-${a.name}`"
            type="button"
            class="algo-shot"
            :class="{ active: selectedName === a.name }"
            :aria-pressed="selectedName === a.name ? 'true' : 'false'"
            :aria-label="`Inspect ${a.label} ${galleryImageKey(a)} screenshot`"
            :title="galleryCostTitle(a)"
            @click="inspectFromGallery(a.name)"
          >
            <span class="as-frame">
              <img
                :src="asset(`media/algorithms/${a.name}_${galleryImageKey(a)}.webp`)"
                :alt="`${a.label} ${galleryImageKey(a)} of the compressed SDF`"
                width="640"
                height="480"
                loading="lazy"
                decoding="async"
              />
              <span class="as-family mono" :style="{ '--fam': FAMILIES[a.family].color }">
                <i></i>{{ FAMILIES[a.family].short }}
              </span>
              <span v-if="galleryMode === 'render' && materialMode === 'glass'" class="as-lods mono">glass 8+8</span>
              <span v-else-if="galleryMode === 'render'" class="as-lods mono">{{ a.lods }} LOD{{ a.lods > 1 ? 's' : '' }}</span>
            </span>
            <span class="as-meta">
              <strong class="mono">{{ a.name }}</strong>
              <span class="as-stats mono">{{ kb(a.coreBytes) }} KB · {{ ratio(a.ratioVsGrid) }}× · RMS {{ fixed(a.surfaceRms, 5) }}</span>
              <span class="as-cost mono">{{ galleryCost(a) }}</span>
            </span>
          </button>
        </div>
      </div>

      <!-- Sortable table -->
      <div class="table-head" v-reveal>
        <div>
          <span class="tag mono">All codecs</span>
          <h3>Measured comparison table</h3>
        </div>
        <p class="mono hint">Click a column to sort · click a row to inspect</p>
      </div>
      <div class="table-wrap" v-reveal>
        <table class="data-table algo-table">
          <thead>
            <tr>
              <th
                v-for="col in sortableColumns"
                :key="col.key"
                :class="{ num: col.type === 'num', sorted: sortKey === col.key }"
                :aria-sort="sortKey === col.key ? (sortDir === 'asc' ? 'ascending' : 'descending') : 'none'"
              >
                <button type="button" class="sort-btn" @click="toggleSort(col.key)">
                  {{ col.label }}
                  <span class="sort-arrow" aria-hidden="true">{{ sortKey === col.key ? (sortDir === 'asc' ? '↑' : '↓') : '↕' }}</span>
                </button>
              </th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="a in filtered"
              :key="a.name"
              :class="{ selected: selectedName === a.name }"
              @click="select(a.name)"
            >
              <td>
                <button
                  type="button"
                  class="algo-link"
                  :aria-pressed="selectedName === a.name ? 'true' : 'false'"
                  @click.stop="select(a.name)"
                >
                  <i class="fam-dot" :style="{ background: FAMILIES[a.family].color }"></i>
                  <span class="mono">{{ a.name }}</span>
                  <em>{{ a.label }}</em>
                </button>
              </td>
              <td class="num">{{ kb(a.coreBytes) }}</td>
              <td class="num">{{ ratio(a.ratioVsGrid) }}×</td>
              <td class="num">{{ fixed(a.surfaceRms, 6) }}</td>
              <td class="num">{{ fixed(a.surfaceMax, 6) }}</td>
              <td class="num">{{ fixed(a.normalMeanDeg, 2) }}°</td>
              <td class="num">{{ fixed(a.iou, 4) }}</td>
              <td class="num">{{ a.lods }}</td>
              <td class="num">{{ fixed(a.finestRayMs, 2) }}</td>
              <td class="num">{{ a.glassMs != null ? fixed(a.glassMs, 2) : '—' }}</td>
              <td class="num">{{ approxFlops(a.flopsEst) }}</td>
              <td class="num">{{ fixed(a.compressSec, 2) }}</td>
              <td>
                <span class="status-chip mono" :class="a.thresholdSatisfied ? 'ok' : 'bad'">
                  {{ a.thresholdSatisfied ? 'SATISFIED' : 'UNSATISFIED' }}
                </span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="note-box limitations-note" v-reveal>
        <span class="mono note-icon" aria-hidden="true">§</span>
        <p>
          <strong>Measured, not assumed.</strong> All numbers come from
          <span class="mono">assets/algorithms/comparison.json</span> generated by
          <span class="mono">sdfc compare --algorithms all</span> on an AMD Radeon (RADV Rembrandt)
          with the balanced preset, 12,000 validation samples and 640×480 primary rays. Shared-machine
          timings vary between runs; ratios are against the 8,192,000-byte 128³ FP32 grid.
        </p>
      </div>
    </div>
  </section>
</template>

<style scoped>
.frontier {
  padding: 20px 22px 12px;
  margin-bottom: 18px;
}

.frontier-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 18px;
  flex-wrap: wrap;
  margin-bottom: 6px;
}

.frontier-head h3 {
  margin-top: 9px;
  font-size: 20px;
  letter-spacing: -0.02em;
}

.frontier-head .vs {
  color: var(--faint);
  font-weight: 400;
}

.hint {
  margin-top: 5px;
  font-size: 10.5px;
  color: var(--faint);
}

.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 12px;
  max-width: 420px;
  justify-content: flex-end;
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 10.5px;
  color: var(--muted);
}

.legend-item i {
  width: 8px;
  height: 8px;
  border-radius: 50%;
}

.chart-wrap {
  width: 100%;
  overflow: hidden;
}

.chart {
  width: 100%;
  height: auto;
  display: block;
  overflow: visible;
}

.axis-label {
  font-family: var(--font-mono);
  font-size: 10px;
  fill: var(--faint);
}

.axis-title {
  font-family: var(--font-mono);
  font-size: 10px;
  fill: var(--muted);
  letter-spacing: 0.03em;
}

.point {
  cursor: pointer;
  outline: none;
}

.point:hover circle:nth-of-type(2),
.point:focus-visible circle:nth-of-type(2) {
  filter: drop-shadow(0 0 8px currentColor);
}

.point-label text {
  font-family: var(--font-mono);
  font-size: 10.5px;
  fill: var(--cyan);
  font-weight: 600;
}

.tooltip {
  pointer-events: none;
}

.tt-title {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  fill: #eef5ff;
}

.tt-line {
  font-family: var(--font-mono);
  font-size: 9.5px;
  fill: var(--muted);
}

.filter-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 0 0 18px;
}

.inspector {
  display: grid;
  grid-template-columns: minmax(0, 0.92fr) minmax(0, 1.08fr);
  overflow: hidden;
  margin-bottom: 42px;
}

.inspector-media {
  padding: 16px;
  border-right: 1px solid var(--stroke);
  background: rgba(4, 8, 16, 0.45);
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.media-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.media-tabs {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}

.material-switch {
  display: inline-flex;
  gap: 3px;
  padding: 3px;
  border-radius: 10px;
  border: 1px solid var(--stroke);
  background: rgba(5, 9, 18, 0.65);
}

.material-btn {
  padding: 6px 9px;
  border-radius: 7px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--muted);
  font-size: 10px;
  cursor: pointer;
  transition: all 0.16s ease;
  white-space: nowrap;
}

.material-btn:hover { color: var(--text); }
.material-btn.active {
  color: var(--cyan);
  border-color: rgba(69, 240, 208, 0.35);
  background: rgba(69, 240, 208, 0.09);
}

.media-tab {
  padding: 7px 11px;
  border-radius: 8px;
  border: 1px solid var(--stroke);
  background: transparent;
  color: var(--muted);
  font-size: 10.5px;
  cursor: pointer;
  transition: all 0.16s ease;
}

.media-tab:hover { color: var(--text); border-color: var(--stroke-strong); }
.media-tab.active {
  color: var(--cyan);
  border-color: rgba(69, 240, 208, 0.4);
  background: rgba(69, 240, 208, 0.08);
}

.media-frame {
  position: relative;
  aspect-ratio: 4 / 3;
  border-radius: 14px;
  overflow: hidden;
  border: 1px solid var(--stroke);
  background: #03060d;
}

.media-frame img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.media-badge {
  position: absolute;
  left: 10px;
  top: 10px;
  padding: 4px 8px;
  border-radius: 7px;
  background: rgba(4, 8, 17, 0.78);
  border: 1px solid rgba(140, 190, 245, 0.24);
  font-size: 9.5px;
  color: var(--cyan);
}

.media-cost {
  position: absolute;
  right: 10px;
  bottom: 10px;
  padding: 4px 7px;
  border-radius: 6px;
  background: rgba(4, 8, 17, 0.8);
  border: 1px solid rgba(69, 240, 208, 0.28);
  color: var(--cyan);
  font-size: 9px;
  line-height: 1;
  backdrop-filter: blur(6px);
}

.media-caption {
  font-size: 12px;
  line-height: 1.5;
  color: var(--faint);
}

.inspector-info {
  padding: 22px 24px 22px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.inspector-head {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}

.family-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid color-mix(in srgb, var(--fam) 40%, transparent);
  background: color-mix(in srgb, var(--fam) 10%, transparent);
  color: var(--fam);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

.family-pill i {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
}

.threshold-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 10px;
  border-radius: 999px;
  font-size: 10.5px;
  border: 1px solid var(--stroke);
}

.threshold-pill.ok { color: var(--ok); border-color: rgba(101, 245, 156, 0.28); background: rgba(101, 245, 156, 0.06); }
.threshold-pill.bad { color: var(--bad); border-color: rgba(255, 122, 138, 0.3); background: rgba(255, 122, 138, 0.07); }

.algo-title {
  font-size: clamp(24px, 2.4vw, 32px);
  letter-spacing: -0.03em;
  line-height: 1.1;
  margin-top: 2px;
}

.algo-tagline {
  font-size: 12px;
  color: var(--cyan);
}

.algo-desc {
  color: var(--muted);
  font-size: 14px;
  line-height: 1.6;
}

.metrics-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 7px;
  margin-top: 4px;
}

.metric {
  display: flex;
  flex-direction: column;
  gap: 3px;
  padding: 9px 10px;
  border-radius: 10px;
  border: 1px solid var(--stroke);
  background: rgba(5, 9, 18, 0.5);
}

.m-label {
  font-size: 8.5px;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--faint);
}

.metric strong {
  font-size: 14px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  color: #e9f4ff;
}

.metric small {
  font-size: 10.5px;
  font-weight: 400;
  color: var(--muted);
}

.extra-facts {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 7px 16px;
  margin: 6px 0 2px;
  padding: 12px 14px;
  border-radius: 12px;
  border: 1px solid var(--stroke);
  background: rgba(6, 10, 20, 0.5);
}

.extra-fact {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.extra-fact dt {
  font-size: 9px;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--faint);
}

.extra-fact dd {
  margin: 0;
  font-size: 12.5px;
  color: #cfdcee;
  line-height: 1.45;
}

.note-icon {
  display: grid;
  place-items: center;
  width: 20px;
  height: 20px;
  flex: none;
  border-radius: 50%;
  border: 1px solid currentColor;
  font-size: 11px;
  margin-top: 1px;
}

.note-box p {
  margin: 0;
}

.doc-link {
  margin-top: 4px;
  font-size: 11.5px;
  color: var(--cyan);
  align-self: flex-start;
}

.doc-link:hover {
  text-decoration: underline;
}

/* ---------- Compression screenshot gallery ---------- */
.shots-block {
  margin-bottom: 44px;
}

.shots-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 18px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}

.shots-head h3 {
  margin-top: 8px;
  font-size: 22px;
  letter-spacing: -0.02em;
}

.shots-head p {
  margin-top: 6px;
  max-width: 72ch;
  font-size: 13px;
  line-height: 1.55;
  color: var(--muted);
}

.shot-controls {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  justify-content: flex-end;
}

.shot-modes {
  display: inline-flex;
  padding: 3px;
  gap: 3px;
  border-radius: 11px;
  border: 1px solid var(--stroke);
  background: rgba(5, 9, 18, 0.65);
}

.shot-mode {
  padding: 7px 11px;
  border-radius: 8px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--muted);
  font-family: var(--font-mono);
  font-size: 10.5px;
  cursor: pointer;
  transition: all 0.16s ease;
  white-space: nowrap;
}

.shot-mode:hover { color: var(--text); }

.shot-mode.active {
  color: var(--amber);
  border-color: rgba(255, 190, 85, 0.35);
  background: rgba(255, 190, 85, 0.09);
}

.shot-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 10px;
}

.algo-shot {
  display: flex;
  flex-direction: column;
  align-items: stretch;
  gap: 7px;
  padding: 7px;
  border-radius: 13px;
  border: 1px solid var(--stroke);
  background: rgba(8, 14, 26, 0.62);
  color: inherit;
  font: inherit;
  text-align: left;
  cursor: pointer;
  transition: transform 0.18s var(--ease-out), border-color 0.18s, background 0.18s;
}

.algo-shot:hover {
  transform: translateY(-3px);
  border-color: rgba(69, 240, 208, 0.45);
  background: rgba(69, 240, 208, 0.045);
}

.algo-shot.active {
  border-color: rgba(69, 240, 208, 0.68);
  background: rgba(69, 240, 208, 0.09);
  box-shadow: inset 0 0 0 1px rgba(69, 240, 208, 0.14);
}

.as-frame {
  position: relative;
  display: block;
  aspect-ratio: 4 / 3;
  border-radius: 9px;
  overflow: hidden;
  border: 1px solid rgba(128, 170, 225, 0.13);
  background: #03060d;
}

.as-frame img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transition: transform 0.35s var(--ease-out);
}

.algo-shot:hover .as-frame img {
  transform: scale(1.045);
}

.as-family,
.as-lods {
  position: absolute;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 6px;
  border-radius: 6px;
  background: rgba(4, 8, 17, 0.8);
  border: 1px solid rgba(140, 190, 245, 0.24);
  font-size: 8.5px;
  line-height: 1;
  color: var(--fam, var(--muted));
  backdrop-filter: blur(6px);
}

.as-family {
  left: 6px;
  top: 6px;
}

.as-family i {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: currentColor;
}

.as-lods {
  right: 6px;
  bottom: 6px;
  color: var(--cyan);
}

.as-meta {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 2px 3px 3px;
  min-width: 0;
}

.as-meta strong {
  font-size: 11.5px;
  font-weight: 600;
  color: #e9f4ff;
}

.as-stats {
  font-size: 9px;
  color: var(--faint);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.as-cost {
  font-size: 8px;
  line-height: 1.45;
  color: rgba(69, 240, 208, 0.78);
  white-space: normal;
}

.table-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}

.table-head h3 {
  margin-top: 8px;
  font-size: 22px;
  letter-spacing: -0.02em;
}

.sort-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 0;
  background: transparent;
  color: inherit;
  font: inherit;
  letter-spacing: inherit;
  text-transform: inherit;
  cursor: pointer;
  padding: 0;
}

.sort-btn:hover { color: var(--cyan); }
.sorted .sort-btn { color: var(--cyan); }
.sort-arrow { font-size: 10px; opacity: 0.65; }

.algo-link {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  border: 0;
  background: transparent;
  color: inherit;
  font: inherit;
  cursor: pointer;
  padding: 0;
  text-align: left;
  white-space: nowrap;
}

.algo-link .mono {
  color: var(--text);
  font-size: 12px;
}

.algo-link em {
  font-style: normal;
  color: var(--faint);
  font-size: 11.5px;
}

.fam-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex: none;
}

.algo-table tbody tr {
  cursor: pointer;
  transition: background 0.15s;
}

.algo-table tbody tr:hover {
  background: rgba(140, 190, 245, 0.055);
}

.algo-table tbody tr.selected {
  background: rgba(69, 240, 208, 0.075);
  box-shadow: inset 2px 0 0 var(--cyan);
}

.status-chip {
  display: inline-flex;
  padding: 3px 7px;
  border-radius: 999px;
  font-size: 9px;
  letter-spacing: 0.05em;
  border: 1px solid var(--stroke);
}

.status-chip.ok { color: var(--ok); border-color: rgba(101, 245, 156, 0.25); }
.status-chip.bad { color: var(--bad); border-color: rgba(255, 122, 138, 0.28); }

.limitations-note {
  margin-top: 18px;
}

.limitations-note .mono {
  color: var(--amber);
}

@media (max-width: 1020px) {
  .inspector {
    grid-template-columns: 1fr;
  }
  .inspector-media {
    border-right: 0;
    border-bottom: 1px solid var(--stroke);
  }
  .media-frame {
    max-width: 560px;
  }
}

@media (max-width: 720px) {
  .shot-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .metrics-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .extra-facts {
    grid-template-columns: 1fr;
  }
  .frontier {
    padding: 16px 14px 8px;
  }
  .legend {
    justify-content: flex-start;
  }
  .inspector-info {
    padding: 18px 16px;
  }
}
</style>
