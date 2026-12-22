<script setup>
import { computed, nextTick, ref } from 'vue'
import {
  ALGORITHM_META,
  ALGORITHM_ORDER,
  FAMILIES,
  REPO_BLOB,
} from '../data/content.js'
import { selectViewerAlgorithm, viewerState } from '../state/viewer.js'
import { kb, ratio, fixed, deg, ms, approxFlops } from '../utils/format.js'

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
  { id: 'all', label: 'All 23' },
  { id: 'baseline', label: 'Grid baselines' },
  { id: 'transform', label: 'Transforms' },
  { id: 'hierarchical', label: 'Hierarchical' },
  { id: 'adaptive', label: 'Adaptive' },
  { id: 'analytical', label: 'Analytical' },
  { id: 'neural', label: 'Neural' },
]

const activeFilter = ref('all')
const selectedName = computed(() => viewerState.algorithm)
const hovered = ref(null)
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

const chartAria = computed(() => {
  const best = algos.value.reduce((m, a) => (a.ratioVsGrid > m.ratioVsGrid ? a : m), algos.value[0])
  return `Log-log scatter of compression ratio versus surface RMS for 23 algorithms. Hover or focus a codec to inspect it. Highest ratio: ${best.label}.`
})
</script>

<template>
  <section id="algorithms" class="section" aria-labelledby="algorithms-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow eyebrow--amber">02 — Algorithm benchmark</p>
        <h2 id="algorithms-title" class="section-title">One format, <em>twenty-three strategies</em></h2>
        <p class="section-lede">
          Every codec is compressed from the same Stanford bunny and measured by the same GPU
          validation pipeline: 12,000 surface samples, geometry, normals, topology and exact
          serialized sizes. Pick a point or row to open it in the unified viewer panel above, with render, difference-map, LOD-map, Basic/Glass and Material Lab views.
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
