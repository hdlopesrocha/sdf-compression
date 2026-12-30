<script setup>
import { computed } from 'vue'
import { asset } from '../utils/asset.js'
import {
  ALGORITHM_META,
  ALGORITHM_ORDER,
  REPORT_URL,
  REPO_BLOB,
} from '../data/content.js'
import { ms, approxFlops } from '../utils/format.js'

const props = defineProps({
  benchmark: { type: Object, required: true },
  prototypes: { type: Array, default: () => [] },
})

const prototypeCount = computed(() => props.prototypes.length)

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

const totalGalleryImages = computed(() =>
  rows.value.reduce(
    (total, a) => total + 4 + (a.perLod?.length ?? 0) * 3,
    0
  )
)
const resultsUrl = `${REPO_BLOB}/docs/RESULTS.md`
</script>

<template>
  <section id="results" class="section" aria-labelledby="results-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow eyebrow--amber">03 — Results &amp; complete paper</p>
        <h2 id="results-title" class="section-title">All algorithms. All LODs. <em>One paper.</em></h2>
        <p class="section-lede">
          The complete comparison for all 25 production codecs, every exported LOD in basic,
          difference-map and glass views, continuous L0→Ln→L0 ping-pong field-interpolation MP4
          animations for both Basic and Glass 8+8 materials, and the measured results for all
          {{ prototypeCount }} research prototypes are integrated into one unified scientific paper
          with one title, abstract, table of contents and bibliography. Open the PDF, browse the
          results indexes on GitHub, or jump straight to the unified viewer and galleries.
        </p>
      </div>

      <div class="results-hero panel" v-reveal>
        <div class="results-hero-copy">
          <span class="tag mono">Single unified scientific paper</span>
          <h3>234 · unified scientific paper · compact PDF</h3>
          <p>
            One title, abstract, table of contents and bibliography, integrating the technical report,
            the Neural Evolutionary SDF, Advanced Hybrid Optimization, EHSC design &amp; benchmark,
            Recursive parent-predicted, Self-optimizing, Symbol dictionary, Multi-codec v1.5,
            XDF GPU Runtime Revolution, Photosphere &amp; Material Lab, the Local SDF Mathematical Basis Frontier and measured Research Prototype studies as internal
            sections, with 50 continuous LOD interpolation MP4 loops for all 25 production codecs
            (Basic + Glass 8+8) and a complete appendix containing {{ totalGalleryImages }} labeled
            result images.
          </p>
          <div class="results-actions">
            <a class="btn btn--primary" :href="REPORT_URL" target="_blank" rel="noopener noreferrer">
              Open unified paper (PDF)
            </a>
            <a class="btn" :href="resultsUrl" target="_blank" rel="noopener noreferrer">
              Results index on GitHub
            </a>
            <a class="btn btn--ghost" href="#lod">
              All {{ lodImageCount }} exported LOD levels
            </a>
            <a class="btn btn--ghost" href="#algorithms">
              Open unified viewer
            </a>
            <a class="btn btn--ghost" href="#prototypes">
              Prototype comparisons
            </a>
          </div>
        </div>
        <div class="results-stats">
          <div class="result-stat">
            <strong>{{ rows.length + prototypeCount }}</strong>
            <span class="mono">algorithms measured</span>
          </div>
          <div class="result-stat">
            <strong>{{ lodImageCount }}</strong>
            <span class="mono">LOD levels</span>
          </div>
          <div class="result-stat">
            <strong>{{ totalGalleryImages }}</strong>
            <span class="mono">gallery images</span>
          </div>
          <div class="result-stat">
            <strong>234</strong>
            <span class="mono">paper pages</span>
          </div>
        </div>
      </div>

      <div class="results-links panel" v-reveal>
        <div>
          <span class="tag mono">Full visual galleries</span>
          <h3>All {{ lodImageCount }} exported LOD levels across basic, difference and glass views are in the unified paper and unified viewer</h3>
          <p>
            The unified viewer panel above is the interactive home for every algorithm, LOD,
            LOD animation, difference map, auto-LOD map, Basic/Glass switch and Material Lab
            preset — with no separate image grids. All {{ lodImageCount }} exported levels (92 levels across the
            nineteen multi-LOD codecs plus LOD 0 for the six single-LOD codecs), every basic,
            difference-map and glass 8+8 variant, and 50 continuous LOD animation MP4 loops
            (25 Basic + 25 Glass 8+8) are also included in the unified paper and the public web bundle.
          </p>
        </div>
        <div class="results-links-actions">
          <a class="btn btn--primary" href="#lod">Open unified viewer</a>
          <a class="btn" href="#algorithms">Algorithm benchmark table</a>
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
}
@media (max-width: 560px) {
}
</style>
