<script setup>
import { computed, ref } from 'vue'
import { asset } from '../utils/asset.js'
import {
  ALGORITHM_META,
  ALGORITHM_ORDER,
  REPORT_URL,
  REPO_BLOB,
} from '../data/content.js'
import { kb, ratio, fixed, deg, ms, approxMs, approxFlops } from '../utils/format.js'

const props = defineProps({
  benchmark: { type: Object, required: true },
})

const byName = computed(() => {
  const map = {}
  for (const a of props.benchmark.algorithms) map[a.name] = a
  return map
})

const rows = computed(() =>
  ALGORITHM_ORDER.map((name) => byName.value[name])
    .filter(Boolean)
    .map((a) => ({ ...a, meta: ALGORITHM_META[a.name] ?? { label: a.name } }))
)

const lodImageCount = computed(() =>
  rows.value.reduce((total, a) => total + (a.perLod?.length ?? 0), 0)
)

const renderMaterial = ref('basic')
const materialModes = [
  { id: 'basic', label: 'Basic material' },
  { id: 'glass', label: 'Glass · 8+8 bounces' },
]
const totalGalleryImages = computed(() =>
  rows.value.reduce(
    (total, a) => total + 3 + (a.lods > 1 ? 1 : 0) + (a.perLod?.length ?? 0),
    0
  )
)
const resultsUrl = `${REPO_BLOB}/docs/RESULTS.md`
</script>

<template>
  <section id="results" class="section" aria-labelledby="results-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow eyebrow--amber">03 — Results &amp; complete report</p>
        <h2 id="results-title" class="section-title">All algorithms. All LODs. <em>One report.</em></h2>
        <p class="section-lede">
          The complete comparison for all nineteen codecs, every exported LOD screenshot and every
          specialist report is now in one place. Open the 162-page consolidated PDF, browse the
          results index on GitHub, or jump straight to the complete render and LOD galleries.
        </p>
      </div>

      <div class="results-hero panel" v-reveal>
        <div class="results-hero-copy">
          <span class="tag mono">Single consolidated report</span>
          <h3>162 pages · all specialist reports merged · compact 4.7 MB PDF</h3>
          <p>
            Main technical report + Neural Evolutionary SDF + Advanced Hybrid Optimization + EHSC
            design &amp; benchmark + Recursive + Self-optimizing + Symbol dictionary + Multi-codec
            v1.5 + Photosphere &amp; Material Lab, with a complete appendix containing
            {{ totalGalleryImages }} labeled result images.
          </p>
          <div class="results-actions">
            <a class="btn btn--primary" :href="REPORT_URL" target="_blank" rel="noopener noreferrer">
              Open complete report (PDF)
            </a>
            <a class="btn" :href="resultsUrl" target="_blank" rel="noopener noreferrer">
              Results index on GitHub
            </a>
            <a class="btn btn--ghost" href="#lod">
              All {{ lodImageCount }} LOD screenshots
            </a>
            <a class="btn btn--ghost" href="#algorithms">
              All {{ rows.length }} algorithm galleries
            </a>
          </div>
        </div>
        <div class="results-stats">
          <div class="result-stat">
            <strong>{{ rows.length }}</strong>
            <span class="mono">algorithms compared</span>
          </div>
          <div class="result-stat">
            <strong>{{ lodImageCount }}</strong>
            <span class="mono">LOD screenshots</span>
          </div>
          <div class="result-stat">
            <strong>{{ totalGalleryImages }}</strong>
            <span class="mono">gallery images</span>
          </div>
          <div class="result-stat">
            <strong>162</strong>
            <span class="mono">report pages</span>
          </div>
        </div>
      </div>

      <div class="results-block panel" v-reveal>
        <div class="results-block-head">
          <div>
            <span class="tag mono">Comparison table</span>
            <h3>All 19 algorithms — measured on the same Stanford bunny</h3>
          </div>
          <span class="mono hint">12,000 GPU validation surface samples</span>
        </div>
        <div class="results-table-wrap">
          <table class="results-table">
            <thead>
              <tr>
                <th>Algorithm</th>
                <th class="num">Core KB</th>
                <th class="num">× grid</th>
                <th class="num">Surface RMS</th>
                <th class="num">Surface max</th>
                <th class="num">Normal</th>
                <th class="num">IoU</th>
                <th class="num">LODs</th>
                <th class="num">Finest ray</th>
                <th class="num">Glass 8+8</th>
                <th class="num">Compress</th>
                <th class="num">FLOP est.</th>
                <th>Thresholds</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="a in rows" :key="a.name">
                <td>
                  <a class="result-algo-link" href="#algorithms">
                    <span class="mono">{{ a.name }}</span>
                    <em>{{ a.meta.label }}</em>
                  </a>
                </td>
                <td class="num">{{ kb(a.coreBytes) }}</td>
                <td class="num">{{ ratio(a.ratioVsGrid) }}×</td>
                <td class="num">{{ fixed(a.surfaceRms, 6) }}</td>
                <td class="num">{{ fixed(a.surfaceMax, 6) }}</td>
                <td class="num">{{ deg(a.normalMeanDeg) }}</td>
                <td class="num">{{ fixed(a.iou, 4) }}</td>
                <td class="num">{{ a.lods }}</td>
                <td class="num">{{ ms(a.finestRayMs) }}</td>
                <td class="num">{{ a.glass ? ms(a.glass.renderMs) : '—' }}</td>
                <td class="num">{{ fixed(a.compressSec, 2) }} s</td>
                <td class="num">{{ approxFlops(a.flopsEst) }}</td>
                <td>
                  <span class="mono status" :class="a.thresholdSatisfied ? 'ok' : 'bad'">
                    {{ a.thresholdSatisfied ? 'SATISFIED' : 'UNSATISFIED' }}
                  </span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="results-block panel" v-reveal>
        <div class="results-block-head">
          <div>
            <span class="tag mono">Finest-LOD renders</span>
            <h3>Every algorithm at a glance</h3>
          </div>
          <div class="material-switch" role="group" aria-label="Results render material">
            <button
              v-for="m in materialModes"
              :key="`r-${m.id}`"
              type="button"
              class="material-btn mono"
              :class="{ active: renderMaterial === m.id }"
              :aria-pressed="renderMaterial === m.id ? 'true' : 'false'"
              @click="renderMaterial = m.id"
            >
              {{ m.label }}
            </button>
          </div>
          <span class="mono hint">Measured ray &amp; compression times · estimated FLOPs per 640×480 frame · click to inspect</span>
        </div>
        <div class="results-render-grid">
          <a
            v-for="a in rows"
            :key="`result-render-${a.name}`"
            class="result-render-card"
            href="#algorithms"
          >
            <img
              :src="asset(`media/algorithms/${a.name}_${renderMaterial === 'glass' ? 'glass' : 'render'}.webp`)"
              :alt="`${a.meta.label} finest-LOD ${renderMaterial === 'glass' ? 'glass' : 'basic'} render`"
              width="640"
              height="480"
              loading="lazy"
              decoding="async"
            />
            <span class="result-render-meta">
              <strong>{{ a.meta.label }}</strong>
              <span class="mono">{{ kb(a.coreBytes) }} KB · {{ fixed(a.surfaceRms, 5) }} RMS · {{ a.lods }} LOD{{ a.lods > 1 ? 's' : '' }}{{ renderMaterial === 'glass' ? ' · glass 8+8' : '' }}</span>
              <span class="mono result-render-perf">
                {{ (renderMaterial === 'glass' ? a.imageMetrics?.glass : a.imageMetrics?.render) ? approxMs((renderMaterial === 'glass' ? a.imageMetrics.glass : a.imageMetrics.render).renderMs, renderMaterial === 'glass' ? false : a.imageMetrics.render.renderEstimated) : '—' }} ray ·
                {{ fixed(a.compressSec, 2) }} s compress ·
                {{ (renderMaterial === 'glass' ? a.imageMetrics?.glass : a.imageMetrics?.render) ? approxFlops((renderMaterial === 'glass' ? a.imageMetrics.glass : a.imageMetrics.render).flops) : '—' }} est.
              </span>
            </span>
          </a>
        </div>
      </div>

      <div class="results-links panel" v-reveal>
        <div>
          <span class="tag mono">Full visual galleries</span>
          <h3>All 64 LOD screenshots and all result images are in the report and on this page</h3>
          <p>
            Every algorithm has its basic and glass 8+8 finest renders, signed difference map and
            auto-LOD map in the Algorithm benchmark gallery. Every exported LOD image (all 64
            images: 58 levels across the thirteen multi-LOD codecs plus LOD 0 for the six
            single-LOD codecs) is in the LOD gallery and in Appendix C of the consolidated report.
          </p>
        </div>
        <div class="results-links-actions">
          <a class="btn btn--primary" href="#lod">View all {{ lodImageCount }} LOD images</a>
          <a class="btn" href="#algorithms">View algorithm galleries</a>
          <a class="btn" :href="resultsUrl" target="_blank" rel="noopener noreferrer">Open results index ↗</a>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.results-hero {
  display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(0, 0.85fr);
  gap: 22px;
  padding: 24px;
  margin-bottom: 18px;
}
.results-hero-copy h3 {
  margin: 10px 0 8px;
  font-size: 22px;
  letter-spacing: -0.02em;
}
.results-hero-copy p {
  color: var(--muted);
  font-size: 13px;
  line-height: 1.6;
  max-width: 74ch;
}
.results-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 16px;
}
.results-stats {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}
.result-stat {
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 4px;
  padding: 14px;
  border: 1px solid var(--stroke);
  border-radius: 12px;
  background: rgba(5, 9, 18, 0.45);
}
.result-stat strong {
  font-size: 26px;
  letter-spacing: -0.03em;
  color: var(--amber);
}
.result-stat span {
  font-size: 10px;
  color: var(--faint);
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.results-block {
  padding: 20px;
  margin-bottom: 18px;
}
.results-block-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 14px;
  margin-bottom: 14px;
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
  color: var(--amber);
  border-color: rgba(255, 190, 85, 0.35);
  background: rgba(255, 190, 85, 0.09);
}

.results-block-head h3 {
  margin-top: 6px;
  font-size: 20px;
  letter-spacing: -0.02em;
}
.results-table-wrap {
  overflow-x: auto;
}
.results-table {
  width: 100%;
  border-collapse: collapse;
  min-width: 980px;
}
.results-table th,
.results-table td {
  padding: 8px 9px;
  border-bottom: 1px solid var(--stroke);
  text-align: left;
  font-size: 12px;
}
.results-table th {
  color: var(--faint);
  font-family: var(--mono);
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-weight: 500;
}
.results-table td.num,
.results-table th.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.results-table tbody tr:hover {
  background: rgba(255, 190, 85, 0.035);
}
.result-algo-link {
  display: inline-flex;
  align-items: baseline;
  gap: 7px;
  color: var(--text);
  text-decoration: none;
}
.result-algo-link em {
  color: var(--muted);
  font-style: normal;
  font-size: 11.5px;
}
.result-algo-link:hover em {
  color: var(--amber);
}
.status {
  display: inline-flex;
  padding: 2px 6px;
  border-radius: 999px;
  font-size: 9px;
  border: 1px solid var(--stroke);
}
.status.ok {
  color: var(--lime);
  border-color: rgba(182, 255, 92, 0.35);
  background: rgba(182, 255, 92, 0.06);
}
.status.bad {
  color: #ff9ba8;
  border-color: rgba(255, 122, 138, 0.4);
  background: rgba(255, 122, 138, 0.07);
}
.results-render-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}
.result-render-card {
  display: flex;
  flex-direction: column;
  border: 1px solid var(--stroke);
  border-radius: 12px;
  overflow: hidden;
  background: rgba(5, 9, 18, 0.45);
  text-decoration: none;
  color: var(--text);
  transition: transform 0.18s var(--ease-out), border-color 0.18s;
}
.result-render-card:hover {
  transform: translateY(-2px);
  border-color: rgba(255, 190, 85, 0.45);
}
.result-render-card img {
  width: 100%;
  aspect-ratio: 4 / 3;
  object-fit: cover;
  display: block;
  background: #050912;
}
.result-render-meta {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 9px 10px 10px;
}
.result-render-meta strong {
  font-size: 12px;
}
.result-render-meta span {
  font-size: 9.5px;
  color: var(--muted);
}
.result-render-meta .result-render-perf {
  color: rgba(69, 240, 208, 0.8);
  font-size: 9px;
}
.results-links {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 20px;
  padding: 20px;
  flex-wrap: wrap;
}
.results-links h3 {
  margin: 8px 0 6px;
  font-size: 19px;
}
.results-links p {
  margin: 0;
  color: var(--muted);
  font-size: 12.5px;
  max-width: 78ch;
  line-height: 1.55;
}
.results-links-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
@media (max-width: 980px) {
  .results-hero {
    grid-template-columns: 1fr;
  }
  .results-render-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
@media (max-width: 560px) {
  .results-render-grid {
    grid-template-columns: 1fr;
  }
}
</style>
