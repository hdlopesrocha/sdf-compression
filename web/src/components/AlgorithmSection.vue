<script setup>
import { computed, nextTick, ref } from 'vue'
import {
  ALGORITHM_META,
  ALGORITHM_ORDER,
  FAMILIES,
  REPO_BLOB,
} from '../data/content.js'
import ScatterChart from './ScatterChart.vue'
import { asset } from '../utils/asset.js'
import { selectViewerAlgorithm, viewerState } from '../state/viewer.js'
import { kb, ratio, fixed, deg, ms, approxFlops } from '../utils/format.js'

const props = defineProps({
  benchmark: { type: Object, required: true },
  prototypes: { type: Array, default: () => [] },
})

const protoFigureCount = computed(() =>
  props.prototypes.reduce((n, p) => n + (p.figures?.length ?? 0), 0)
)
function previewFigure(p) {
  const src = p.figures?.[0]?.src || ''
  return src ? asset(src) : ''
}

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
  { id: 'all', label: 'All 24 codecs' },
  { id: 'baseline', label: 'Grid baselines' },
  { id: 'transform', label: 'Transforms' },
  { id: 'hierarchical', label: 'Hierarchical' },
  { id: 'adaptive', label: 'Adaptive' },
  { id: 'analytical', label: 'Analytical' },
  { id: 'neural', label: 'Neural' },
]

const activeFilter = ref('all')
const selectedName = computed(() => viewerState.algorithm)
const sortKey = ref('order')
const sortDir = ref('asc')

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

function scrollToViewer() {
  nextTick(() => {
    const el = document.getElementById('viewer-panel')
    if (!el) return
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    window.scrollTo({
      top: el.getBoundingClientRect().top + window.scrollY - 78,
      behavior: reduced ? 'auto' : 'smooth',
    })
  })
}

function select(name, { scroll = true } = {}) {
  selectViewerAlgorithm(name, { mode: 'anim' })
  if (scroll) scrollToViewer()
}

function setFilter(id) {
  activeFilter.value = id
  if (id !== 'all') {
    const current = byName.value[viewerState.algorithm]
    if (!current || current.family !== id) {
      const first = algos.value.find((a) => a.family === id)
      if (first) select(first.name, { scroll: false })
    }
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

/* ---------- Scatter plots (log–log) ---------- */
const chart = { w: 780, h: 340, ml: 64, mr: 22, mt: 24, mb: 46 }

function buildPlot({ xField, xMin, xMax, xTicks, formatXTick }) {
  const innerW = chart.w - chart.ml - chart.mr
  const innerH = chart.h - chart.mt - chart.mb
  const xLo = Math.log10(xMin)
  const xHi = Math.log10(xMax)
  const yLo = Math.log10(0.00024)
  const yHi = Math.log10(0.04)
  const sx = (v) => chart.ml + ((Math.log10(v) - xLo) / (xHi - xLo)) * innerW
  const sy = (v) => chart.mt + (1 - (Math.log10(v) - yLo) / (yHi - yLo)) * innerH
  const points = algos.value
    .filter((a) => a[xField] > 0 && a.surfaceRms > 0)
    .map((a) => ({
      ...a,
      x: sx(a[xField]),
      y: sy(a.surfaceRms),
      color: FAMILIES[a.family].color,
    }))
  const pointByName = {}
  for (const p of points) pointByName[p.name] = p
  return {
    points,
    pointByName,
    xTicks: xTicks.map((v) => ({ v, x: sx(v), label: formatXTick(v) })),
    yTicks: [0.0003, 0.001, 0.003, 0.01, 0.03].map((v) => ({
      v,
      y: sy(v),
      label: String(v),
    })),
  }
}

const sizePlot = computed(() =>
  buildPlot({
    xField: 'ratioVsGrid',
    xMin: 0.85,
    xMax: 4200,
    xTicks: [1, 10, 100, 1000],
    formatXTick: (v) => (v === 1000 ? '1000×' : `${v}×`),
  })
)

const renderPlot = computed(() =>
  buildPlot({
    xField: 'finestRayMs',
    xMin: 4,
    xMax: 5000,
    xTicks: [5, 10, 50, 100, 500, 1000, 3000],
    formatXTick: (v) => String(v),
  })
)

function lodStatusLine(p) {
  return `${p.lods} LOD${p.lods > 1 ? 's' : ''} · ${p.thresholdSatisfied ? 'thresholds satisfied' : 'thresholds UNSATISFIED'}`
}

const sizeAria = computed(() => {
  const best = algos.value.reduce((m, a) => (a.ratioVsGrid > m.ratioVsGrid ? a : m), algos.value[0])
  return `Log-log scatter of compression ratio versus surface RMS for 24 production codecs. Hover or focus a codec to inspect it. Highest ratio: ${best.label}.`
})

const renderAria = computed(() => {
  const fastest = algos.value.reduce((m, a) => (a.finestRayMs < m.finestRayMs ? a : m), algos.value[0])
  return `Log-log scatter of finest-LOD GPU render time versus surface RMS for 24 production codecs. Hover or focus a codec to inspect it. Fastest: ${fastest.label}.`
})

function sizePointAria(p) {
  return `${p.label}: ${kb(p.coreBytes)} KB, ${ratio(p.ratioVsGrid)} times smaller than grid, surface RMS ${fixed(p.surfaceRms, 6)}`
}

function renderPointAria(p) {
  return `${p.label}: ${ms(p.finestRayMs)} finest-LOD render, surface RMS ${fixed(p.surfaceRms, 6)}`
}

function sizeTooltip(p) {
  return [
    `${kb(p.coreBytes)} KB · ${ratio(p.ratioVsGrid)}× · RMS ${fixed(p.surfaceRms, 5)}`,
    lodStatusLine(p),
  ]
}

function renderTooltip(p) {
  return [
    `${ms(p.finestRayMs)} · RMS ${fixed(p.surfaceRms, 5)}`,
    lodStatusLine(p),
  ]
}
</script>

<template>
  <section id="algorithms" class="section" aria-labelledby="algorithms-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow eyebrow--amber">02 — Algorithm benchmark</p>
        <h2 id="algorithms-title" class="section-title">One benchmark, <em>37 measured algorithms</em></h2>
        <p class="section-lede">
          Twenty-four production codecs are compressed from the same Stanford bunny and measured by
          the same GPU validation pipeline: 12,000 surface samples, geometry, normals, topology and
          exact serialized sizes. Thirteen additional research-prototype algorithms are implemented
          and measured with their own protocols, figures and raw JSON in the next sections. Two
          log–log frontiers compare the 24 codecs' compressed size and finest-LOD render time against
          surface RMS — pick a point or row to open it in the unified viewer panel above.
        </p>
      </div>

      <div class="algo-union panel" v-reveal>
        <div class="union-stats">
          <div class="union-stat"><strong>{{ algos.length }}</strong><span class="mono">production codecs</span></div>
          <span class="union-op mono">+</span>
          <div class="union-stat"><strong>{{ prototypes.length }}</strong><span class="mono">research prototypes</span></div>
          <span class="union-op mono">=</span>
          <div class="union-stat union-stat--accent"><strong>{{ algos.length + prototypes.length }}</strong><span class="mono">measured algorithms</span></div>
        </div>
        <div class="union-copy">
          <span class="tag mono">24 production codecs + 13 measured research prototypes</span>
          <p>
            The frontier charts and sortable GPU comparison table below cover the 24 production
            <span class="mono">.sdfc</span> codecs. The 13 follow-on algorithms from the research
            reports — with {{ protoFigureCount }} measured figures, raw JSON and method notes — are
            previewed here and reported in full in the
            <a class="inline-link" href="#prototypes">Research prototypes section ↓</a>.
          </p>
        </div>
        <div class="union-chips">
          <a v-for="p in prototypes" :key="p.slug" class="chip" :href="`#prototype-${p.slug}`">{{ p.short }}</a>
        </div>
      </div>

      <div class="proto-preview-head" v-reveal>
        <div>
          <span class="tag mono">Research prototype algorithms · 13</span>
          <h3>Thirteen more measured algorithms, with figures</h3>
        </div>
        <a class="btn btn--sm" href="#prototypes">Jump to full prototype results ↓</a>
      </div>
      <div class="proto-preview-grid" v-reveal>
        <a
          v-for="p in prototypes"
          :key="`preview-${p.slug}`"
          class="proto-preview-card panel"
          :href="`#prototype-${p.slug}`"
        >
          <div class="proto-preview-media">
            <img v-if="previewFigure(p)" :src="previewFigure(p)" :alt="`${p.short} measured prototype figure`" loading="lazy" decoding="async" />
          </div>
          <div class="proto-preview-body">
            <span class="mono proto-preview-tag">{{ p.short }}</span>
            <strong>{{ p.title }}</strong>
            <small v-if="p.metrics?.length" class="mono">{{ p.metrics[0].label }}: {{ p.metrics[0].value }}</small>
          </div>
        </a>
      </div>

      <!-- Scatter plots -->
      <ScatterChart
        :chart="chart"
        :plot="sizePlot"
        :selected-name="selectedName"
        :legend="FAMILIES"
        tag="Compression frontier"
        title-left="Core size"
        title-right="surface RMS"
        hint="log–log scale · smaller is better ↙"
        x-title="Core compression ratio vs 128³ FP32 grid (×)"
        y-title="Surface RMS error"
        :aria-label="sizeAria"
        :point-aria="sizePointAria"
        :tooltip-lines="sizeTooltip"
        @select="select"
      />

      <ScatterChart
        :chart="chart"
        :plot="renderPlot"
        :selected-name="selectedName"
        :legend="FAMILIES"
        tag="Render frontier"
        title-left="Render Time"
        title-right="surface RMS"
        hint="log–log scale · faster and more accurate is better ↙"
        x-title="Finest-LOD GPU render time (ms · 640×480 primary rays)"
        y-title="Surface RMS error"
        :aria-label="renderAria"
        :point-aria="renderPointAria"
        :tooltip-lines="renderTooltip"
        @select="select"
      />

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

      <!-- Sortable table -->
      <div class="table-head" v-reveal>
        <div>
          <span class="tag mono">All codecs</span>
          <h3>Measured comparison table</h3>
        </div>
        <p class="mono hint">Click a column to sort · click a row to open it in the unified viewer</p>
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
.algo-union {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  gap: 18px 26px;
  align-items: center;
  padding: 20px 22px;
  margin-bottom: 20px;
  border-color: rgba(69, 240, 208, 0.22);
  background: linear-gradient(115deg, rgba(69, 240, 208, 0.055), rgba(255, 190, 85, 0.035));
}
.union-stats {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.union-stat {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 78px;
}
.union-stat strong {
  font-size: clamp(26px, 2.8vw, 36px);
  line-height: 1;
  letter-spacing: -0.04em;
  color: #f4fbff;
}
.union-stat span {
  font-size: 9px;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--faint);
}
.union-stat--accent strong { color: var(--cyan); }
.union-op {
  font-size: 22px;
  color: var(--faint);
}
.union-copy p {
  margin: 7px 0 0;
  color: var(--muted);
  font-size: 12.5px;
  line-height: 1.55;
  max-width: 78ch;
}
.union-copy .inline-link { color: var(--cyan); text-decoration: underline; text-underline-offset: 2px; }
.union-chips {
  grid-column: 1 / -1;
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.proto-preview-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  margin: 26px 0 12px;
}
.proto-preview-head h3 {
  margin: 7px 0 0;
  font-size: 19px;
  letter-spacing: -0.02em;
}
.proto-preview-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
  gap: 10px;
  margin-bottom: 30px;
}
.proto-preview-card {
  display: flex;
  flex-direction: column;
  overflow: hidden;
  padding: 0;
  text-decoration: none;
  transition: transform 0.18s var(--ease-out), border-color 0.18s, background 0.18s;
}
.proto-preview-card:hover {
  transform: translateY(-3px);
  border-color: rgba(69, 240, 208, 0.42);
  background: rgba(69, 240, 208, 0.04);
}
.proto-preview-media {
  aspect-ratio: 16 / 9;
  background: #03060d;
  border-bottom: 1px solid var(--stroke);
  overflow: hidden;
}
.proto-preview-media img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.proto-preview-body {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 10px 11px 11px;
  min-width: 0;
}
.proto-preview-tag {
  font-size: 9.5px;
  color: var(--cyan);
  letter-spacing: 0.08em;
}
.proto-preview-body strong {
  font-size: 12.5px;
  line-height: 1.3;
  color: var(--text);
  font-weight: 600;
}
.proto-preview-body small {
  font-size: 9.5px;
  color: var(--faint);
  line-height: 1.35;
  overflow-wrap: anywhere;
}
@media (max-width: 820px) {
  .algo-union {
    grid-template-columns: 1fr;
  }
}
.hint {
  margin-top: 5px;
  font-size: 10.5px;
  color: var(--faint);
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
  .metrics-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .extra-facts {
    grid-template-columns: 1fr;
  }
  .inspector-info {
    padding: 18px 16px;
  }
}
</style>
