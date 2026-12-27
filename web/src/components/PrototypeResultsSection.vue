<script setup>
import { computed } from 'vue'
import { asset } from '../utils/asset.js'
import { REPO_BLOB } from '../data/content.js'

const props = defineProps({
  prototypes: { type: Array, required: true },
})

const totalFigures = computed(() =>
  props.prototypes.reduce((n, p) => n + (p.figures?.length ?? 0), 0)
)
const totalMetrics = computed(() =>
  props.prototypes.reduce((n, p) => n + (p.metrics?.length ?? 0), 0)
)
const totalAnimations = computed(() =>
  props.prototypes.reduce((n, p) => n + (p.animations?.length ?? 0), 0)
)
const animations = computed(() =>
  props.prototypes.flatMap((p) =>
    (p.animations ?? []).map((a) => ({ ...a, slug: p.slug, short: p.short, titleFallback: p.title }))
  )
)

function figureSrc(fig) {
  const path = typeof fig === 'string' ? fig : fig?.src || ''
  return asset(String(path).replace(/^\/+/, ''))
}
function figureCaption(fig) {
  return typeof fig === 'string' ? '' : fig?.caption || ''
}
function reportHref(p) {
  const r = String(p.report || '')
  const rel = r.startsWith('../') ? `docs/${r.slice(3)}` : `docs/report/${r}`
  return `${REPO_BLOB}/${rel}`
}
</script>

<template>
  <section id="prototypes" class="section" aria-labelledby="prototypes-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow eyebrow--cyan">04 — Research prototypes &amp; measured results</p>
        <h2 id="prototypes-title" class="section-title">Thirteen missing algorithms. <em>Measured prototypes.</em></h2>
        <p class="section-lede">
          Every research/design report proposed a new algorithm or runtime layer but deliberately stopped at
          architecture. This section reports the implemented prototype runs for all thirteen proposals:
          {{ prototypes.length }} algorithms, {{ totalMetrics }} recorded metrics, {{ totalFigures }}
          generated figures and {{ totalAnimations }} GPU motion clips from real experiments, source assets,
          decoded reference data and the Vulkan runtime. Each card links to its standalone result JSON and
          Markdown evidence; the unified PDF paper contains the same measured results and figures in its
          prototype section.
        </p>
      </div>

      <div class="proto-summary panel" v-reveal>
        <div class="proto-stat"><strong>{{ prototypes.length }}</strong><span class="mono">prototype algorithms</span></div>
        <div class="proto-stat"><strong>{{ totalFigures }}</strong><span class="mono">measured figures</span></div>
        <div class="proto-stat"><strong>{{ totalMetrics }}</strong><span class="mono">reported metrics</span></div>
        <div class="proto-stat"><strong>{{ totalAnimations }}</strong><span class="mono">GPU motion clips</span></div>
        <div class="proto-stat"><strong>13 / 13</strong><span class="mono">reports with results</span></div>
        <div class="proto-summary-actions">
          <a class="btn btn--primary" :href="`${REPO_BLOB}/docs/PROTOTYPE_RESULTS.md`" target="_blank" rel="noopener noreferrer">
            Results index on GitHub
          </a>
          <a class="btn" :href="`${REPO_BLOB}/assets/prototypes`" target="_blank" rel="noopener noreferrer">
            Raw prototype JSON
          </a>
        </div>
      </div>

      <div v-if="animations.length" class="proto-animation-block" v-reveal>
        <div class="proto-preview-head">
          <div>
            <span class="tag mono">Prototype GPU animations · {{ animations.length }}</span>
            <h3>Continuous-time motion rendered live by the Vulkan runtime</h3>
          </div>
          <a class="btn btn--sm" :href="`${REPO_BLOB}/tools/report_prototypes/temporal/render_temporal_animation.py`" target="_blank" rel="noopener noreferrer">
            Reproduce animation script ↗
          </a>
        </div>
        <div class="proto-animation-grid">
          <article v-for="a in animations" :key="`${a.slug}-${a.id}`" class="proto-animation-card panel">
            <div class="proto-animation-head">
              <span class="tag mono">{{ a.short }} · GPU motion loop</span>
              <span class="mono">{{ a.frames }} frames · {{ a.fps }} fps · {{ a.durationSec.toFixed(1) }} s loop</span>
            </div>
            <video
              :src="asset(a.src)"
              :poster="a.poster ? asset(a.poster) : undefined"
              :width="a.width"
              :height="a.height"
              controls
              muted
              loop
              playsinline
              autoplay
              preload="metadata"
              :aria-label="a.title"
            ></video>
            <h4>{{ a.title }}</h4>
            <p>{{ a.description }}</p>
            <span class="mono proto-animation-size">{{ (a.bytes / 1024).toFixed(1) }} KB · {{ a.frames }}-frame deterministic GPU render</span>
          </article>
        </div>
      </div>

      <div class="proto-grid">
        <article
          v-for="(p, i) in prototypes"
          :key="p.slug"
          class="proto-card panel"
          v-reveal="(i % 3) * 55"
          :id="`prototype-${p.slug}`"
        >
          <header class="proto-head">
            <span class="tag mono">{{ p.short || p.slug.toUpperCase() }}</span>
            <span class="proto-status mono" :class="{ ok: /pass|complete|ok|measured/.test(String(p.status || '').toLowerCase()) }">
              {{ p.status || 'prototype measured' }}
            </span>
          </header>
          <h3>{{ p.title }}</h3>
          <p class="proto-algo">{{ p.algorithm }}</p>
          <p v-if="p.description" class="proto-desc">{{ p.description }}</p>

          <div v-if="p.metrics?.length" class="proto-metrics">
            <span v-for="m in p.metrics.slice(0, 8)" :key="m.label" class="metric-chip">
              <b class="mono">{{ m.value }}</b>
              <small>{{ m.label }}</small>
            </span>
          </div>

          <div v-if="p.figures?.length" class="proto-figures" :class="{ single: p.figures.length === 1 }">
            <figure v-for="(fig, fi) in p.figures" :key="fi" class="proto-figure">
              <a :href="figureSrc(fig)" target="_blank" rel="noopener noreferrer">
                <img :src="figureSrc(fig)" :alt="figureCaption(fig) || `${p.short} figure ${fi + 1}`" loading="lazy" />
              </a>
              <figcaption v-if="figureCaption(fig)">{{ figureCaption(fig) }}</figcaption>
            </figure>
          </div>

          <details v-if="p.notes?.length || p.limitations?.length || p.metrics?.length > 8" class="proto-details">
            <summary class="mono">method, evidence &amp; limitations</summary>
            <ul v-if="p.notes?.length" class="proto-notes">
              <li v-for="(n, ni) in p.notes" :key="ni">{{ n }}</li>
            </ul>
            <div v-if="p.metrics?.length > 8" class="proto-more-metrics">
              <span v-for="m in p.metrics.slice(8)" :key="`all-${m.label}`" class="metric-line mono">
                {{ m.label }}: {{ m.value }}
              </span>
            </div>
            <p v-if="p.limitations?.length" class="proto-limits">
              <strong>Limitations:</strong>
              <span v-for="(l, li) in p.limitations" :key="li">{{ li }}<template v-if="li < p.limitations.length - 1">; </template></span>
            </p>
          </details>

          <footer class="proto-links">
            <a :href="reportHref(p)" target="_blank" rel="noopener noreferrer">source report ↗</a>
            <a :href="`${REPO_BLOB}/assets/prototypes/${p.slug}_results.json`" target="_blank" rel="noopener noreferrer">results JSON ↗</a>
            <a :href="`${REPO_BLOB}/tools/report_prototypes/${p.slug}/RESULTS.md`" target="_blank" rel="noopener noreferrer">method &amp; commands ↗</a>
          </footer>
        </article>
      </div>
    </div>
  </section>
</template>

<style scoped>
.proto-summary {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 22px;
  padding: 22px 24px;
  margin-bottom: 20px;
}
.proto-stat {
  display: flex;
  flex-direction: column;
  gap: 3px;
  min-width: 130px;
}
.proto-stat strong {
  font-size: 26px;
  line-height: 1;
  color: var(--cyan);
  letter-spacing: -0.03em;
}
.proto-stat span {
  font-size: 10px;
  color: var(--faint);
  text-transform: uppercase;
  letter-spacing: 0.07em;
}
.proto-summary-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-left: auto;
}
.proto-animation-block {
  margin-bottom: 22px;
}
.proto-preview-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
  margin-bottom: 12px;
}
.proto-preview-head h3 {
  margin: 7px 0 0;
  font-size: 19px;
  letter-spacing: -0.02em;
}
.proto-animation-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}
.proto-animation-card {
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 9px;
}
.proto-animation-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  font-size: 9.5px;
  color: var(--faint);
}
.proto-animation-card video {
  width: 100%;
  height: auto;
  aspect-ratio: 4 / 3;
  border-radius: 11px;
  border: 1px solid var(--stroke);
  background: #03060d;
  object-fit: cover;
}
.proto-animation-card h4 {
  margin: 2px 0 0;
  font-size: 16px;
  letter-spacing: -0.015em;
}
.proto-animation-card p {
  margin: 0;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.5;
}
.proto-animation-size {
  margin-top: auto;
  font-size: 9.5px;
  color: var(--faint);
}
.proto-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
}
.proto-card {
  padding: 20px 20px 16px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-width: 0;
}
.proto-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}
.proto-status {
  font-size: 10px;
  color: var(--faint);
  border: 1px solid var(--stroke);
  border-radius: 99px;
  padding: 3px 8px;
}
.proto-status.ok {
  color: var(--ok);
  border-color: rgba(101, 245, 156, 0.32);
  background: rgba(101, 245, 156, 0.06);
}
.proto-card h3 {
  margin: 2px 0 0;
  font-size: 20px;
  letter-spacing: -0.02em;
}
.proto-algo {
  margin: 0;
  font-size: 12.5px;
  color: var(--text);
  line-height: 1.5;
}
.proto-desc {
  margin: 0;
  font-size: 12px;
  color: var(--muted);
  line-height: 1.55;
}
.proto-metrics {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.metric-chip {
  display: inline-flex;
  flex-direction: column;
  gap: 1px;
  padding: 6px 8px;
  border-radius: 8px;
  border: 1px solid var(--stroke);
  background: rgba(5, 9, 18, 0.48);
  max-width: 100%;
}
.metric-chip b {
  font-size: 11px;
  color: var(--cyan);
  font-weight: 600;
  white-space: nowrap;
}
.metric-chip small {
  font-size: 9px;
  color: var(--faint);
  overflow-wrap: anywhere;
}
.proto-figures {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.proto-figures.single {
  grid-template-columns: 1fr;
}
.proto-figure {
  margin: 0;
  border: 1px solid var(--stroke);
  border-radius: 10px;
  overflow: hidden;
  background: rgba(2, 5, 12, 0.55);
}
.proto-figure img {
  display: block;
  width: 100%;
  height: auto;
}
.proto-figure figcaption {
  padding: 6px 8px;
  font-size: 10px;
  line-height: 1.35;
  color: var(--faint);
}
.proto-details {
  border-top: 1px dashed var(--stroke);
  padding-top: 8px;
}
.proto-details summary {
  cursor: pointer;
  font-size: 10px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.proto-notes {
  margin: 8px 0 0;
  padding-left: 18px;
  color: var(--muted);
  font-size: 11.5px;
  line-height: 1.5;
}
.proto-more-metrics {
  display: flex;
  flex-direction: column;
  gap: 3px;
  margin-top: 8px;
}
.metric-line {
  font-size: 10px;
  color: var(--muted);
  overflow-wrap: anywhere;
}
.proto-limits {
  margin: 8px 0 0;
  font-size: 11px;
  color: var(--faint);
  line-height: 1.5;
}
.proto-links {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: auto;
  padding-top: 8px;
  border-top: 1px solid var(--stroke);
  font-family: var(--font-mono, monospace);
  font-size: 10px;
}
.proto-links a {
  color: var(--muted);
}
.proto-links a:hover {
  color: var(--cyan);
}
@media (max-width: 980px) {
  .proto-grid,
  .proto-animation-grid {
    grid-template-columns: 1fr;
  }
}
@media (max-width: 640px) {
  .proto-summary-actions {
    margin-left: 0;
  }
  .proto-figures {
    grid-template-columns: 1fr;
  }
}
</style>
