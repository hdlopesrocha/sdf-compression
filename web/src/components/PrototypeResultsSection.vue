<script setup>
import { computed, ref, watch } from 'vue'
import { asset } from '../utils/asset.js'
import { REPO_BLOB } from '../data/content.js'

const props = defineProps({
  prototypes: { type: Array, required: true },
})

const GROUP_ORDER = [
  'Representation synthesis',
  'Structural shape intelligence',
  'Multi-resolution representation',
  'Evolutionary & neural synthesis',
  'Certification & compiler',
  'Hierarchical & runtime representation',
  'Traversal & runtime policy',
  'Perceptual & topology',
  'Temporal motion',
  'Matched-cost rendering',
]
const groups = computed(() => {
  const byGroup = new Map()
  for (const p of props.prototypes) {
    const name = p.group || 'Other problem classes'
    if (!byGroup.has(name)) byGroup.set(name, [])
    byGroup.get(name).push(p)
  }
  const ordered = GROUP_ORDER.filter((name) => byGroup.has(name)).map((name) => ({
    name,
    prototypes: byGroup.get(name),
  }))
  for (const [name, prototypes] of byGroup) {
    if (!GROUP_ORDER.includes(name)) ordered.push({ name, prototypes })
  }
  return ordered
})
const activeGroup = ref(groups.value[0]?.name ?? '')
const activeSlug = ref(groups.value[0]?.prototypes?.[0]?.slug ?? props.prototypes[0]?.slug ?? '')
const activeFigure = ref(0)
const classProtos = computed(
  () => groups.value.find((g) => g.name === activeGroup.value)?.prototypes ?? props.prototypes
)
const activeProto = computed(
  () => classProtos.value.find((p) => p.slug === activeSlug.value) ?? classProtos.value[0]
)
const activeFigureObj = computed(
  () => activeProto.value?.figures?.[activeFigure.value] ?? activeProto.value?.figures?.[0] ?? null
)
const totalFigures = computed(() =>
  props.prototypes.reduce((n, p) => n + (p.figures?.length ?? 0), 0)
)
const totalAnimations = computed(() =>
  props.prototypes.reduce((n, p) => n + (p.animations?.length ?? 0), 0)
)

watch(activeSlug, () => {
  activeFigure.value = 0
})
watch(activeGroup, () => {
  activeSlug.value = classProtos.value[0]?.slug ?? ''
})

function selectGroup(name) {
  activeGroup.value = name
}
function select(slug) {
  activeSlug.value = slug
}

function reportHref(p) {
  const r = String(p.report || '')
  const rel = r.startsWith('../') ? `docs/${r.slice(3)}` : `docs/report/${r}`
  return `${REPO_BLOB}/${rel}`
}
function methodsHref(p) {
  if (p.slug === 'universal_compiler') {
    return `${REPO_BLOB}/tools/report_prototypes/compiler/UNIVERSAL_RESULTS.md`
  }
  if (p.slug === 'universal_geometry_compiler') {
    return `${REPO_BLOB}/tools/report_prototypes/universal_compiler/RESULTS.md`
  }
  return `${REPO_BLOB}/tools/report_prototypes/${p.slug}/RESULTS.md`
}
</script>

<template>
  <section id="prototypes" class="section" aria-labelledby="prototypes-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow">Research prototypes · different problem classes</p>
        <h2 id="prototypes-title" class="section-title">{{ props.prototypes.length }} follow-on prototypes. <em>Compared by problem class.</em></h2>
        <p class="section-lede">
          The {{ props.prototypes.length }} research prototypes solve problems beyond the 25-codec
          SDF-compression benchmark. Each tab is a compact comparison of its measured charts, GPU
          clips and key numbers. Methods, full investigations and limitations live in the reports.
        </p>
      </div>

      <div class="proto-groups" role="tablist" aria-label="Prototype problem classes" v-reveal>
        <button
          v-for="g in groups"
          :key="g.name"
          type="button"
          role="tab"
          class="chip proto-group-chip"
          :class="{ 'is-active': g.name === activeGroup }"
          :aria-selected="g.name === activeGroup ? 'true' : 'false'"
          @click="selectGroup(g.name)"
        >
          {{ g.name }}
          <span class="mono">{{ g.prototypes.length }}</span>
        </button>
      </div>
      <div class="proto-tabs" role="tablist" aria-label="Algorithms in selected problem class" v-reveal>
        <button
          v-for="p in classProtos"
          :key="p.slug"
          type="button"
          role="tab"
          class="proto-tab"
          :class="{ active: p.slug === activeSlug }"
          :aria-selected="p.slug === activeSlug ? 'true' : 'false'"
          :title="p.title"
          @click="select(p.slug)"
        >
          <strong class="mono">{{ p.short }}</strong>
          <span>{{ p.problemClass }}</span>
        </button>
      </div>

      <div v-if="activeProto" class="proto-panel panel" v-reveal>
        <div class="proto-head">
          <div class="proto-head-copy">
            <span class="tag mono">{{ activeProto.problemClass }}</span>
            <h3>{{ activeProto.title }}</h3>
            <p>{{ activeProto.comparison }}</p>
          </div>
          <div class="proto-links">
            <a :href="reportHref(activeProto)" target="_blank" rel="noopener noreferrer">report ↗</a>
            <a :href="`${REPO_BLOB}/assets/prototypes/${activeProto.slug}_results.json`" target="_blank" rel="noopener noreferrer">results JSON ↗</a>
            <a :href="methodsHref(activeProto)" target="_blank" rel="noopener noreferrer">methods ↗</a>
          </div>
        </div>

        <div v-if="activeProto.animations?.length" class="proto-videos">
          <figure v-for="a in activeProto.animations" :key="a.id" class="proto-video-card">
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
            <figcaption class="mono">{{ a.title }} · {{ a.frames }} frames · {{ a.fps }} fps</figcaption>
          </figure>
        </div>

        <div class="proto-grid">
          <figure v-if="activeFigureObj" class="proto-chart">
            <a :href="asset(activeFigureObj.src)" target="_blank" rel="noopener noreferrer">
              <img
                :src="asset(activeFigureObj.src)"
                :alt="activeFigureObj.caption || `${activeProto.short} measured comparison chart`"
                loading="lazy"
                decoding="async"
              />
            </a>
            <figcaption class="mono">
              {{ activeFigureObj.caption }}
              <span v-if="activeProto.figures?.length > 1"> · {{ activeFigure + 1 }} / {{ activeProto.figures.length }}</span>
            </figcaption>
          </figure>

          <aside class="proto-metrics" aria-label="Key measurements">
            <span class="tag mono">Key measurements</span>
            <table class="proto-metric-table">
              <tbody>
                <tr v-for="m in activeProto.metrics" :key="m.label">
                  <th>{{ m.label }}</th>
                  <td class="mono">{{ m.value }}</td>
                </tr>
              </tbody>
            </table>
          </aside>
        </div>

        <div v-if="activeProto.figures?.length > 1" class="proto-chart-strip" role="group" aria-label="Prototype charts">
          <button
            v-for="(f, i) in activeProto.figures"
            :key="`${activeProto.slug}-fig-${i}`"
            type="button"
            class="proto-thumb"
            :class="{ active: i === activeFigure }"
            :aria-pressed="i === activeFigure ? 'true' : 'false'"
            :title="f.caption || `Chart ${i + 1}`"
            @click="activeFigure = i"
          >
            <img :src="asset(f.src)" :alt="f.caption || `Chart ${i + 1}`" loading="lazy" decoding="async" />
          </button>
        </div>

        <p class="proto-foot mono">
          {{ prototypes.length }} prototypes · {{ totalFigures }} charts · {{ totalAnimations }} GPU motion
          clips · full investigation in the reports
        </p>
      </div>
    </div>
  </section>
</template>

<style scoped>
.proto-groups {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 10px;
}
.proto-group-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 10.5px;
}
.proto-group-chip span {
  color: var(--faint);
  font-size: 9.5px;
}
.proto-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 16px;
}
.proto-tab {
  display: inline-flex;
  align-items: baseline;
  gap: 6px;
  padding: 7px 11px;
  border-radius: 9px;
  border: 1px solid var(--stroke);
  background: rgba(10, 17, 31, 0.5);
  color: var(--muted);
  font-size: 10.5px;
  cursor: pointer;
  transition: all 0.16s ease;
}
.proto-tab strong {
  color: var(--cyan);
  font-size: 10px;
  letter-spacing: 0.04em;
}
.proto-tab span {
  color: var(--faint);
  font-size: 10px;
}
.proto-tab:hover {
  color: var(--text);
  border-color: var(--stroke-strong);
}
.proto-tab.active {
  border-color: rgba(69, 240, 208, 0.42);
  background: rgba(69, 240, 208, 0.08);
}
.proto-tab.active span { color: var(--muted); }

.proto-panel {
  padding: 20px;
}
.proto-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}
.proto-head-copy {
  min-width: 0;
}
.proto-head h3 {
  margin: 8px 0 5px;
  font-size: 22px;
  letter-spacing: -0.02em;
}
.proto-head p {
  margin: 0;
  color: var(--muted);
  font-size: 12.5px;
  line-height: 1.5;
  max-width: 78ch;
}
.proto-links {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  font-family: var(--font-mono);
  font-size: 10px;
}
.proto-links a { color: var(--muted); }
.proto-links a:hover { color: var(--cyan); }

.proto-videos {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 14px;
}
.proto-video-card {
  margin: 0;
  border: 1px solid var(--stroke);
  border-radius: 11px;
  overflow: hidden;
  background: rgba(2, 5, 12, 0.55);
}
.proto-video-card video {
  display: block;
  width: 100%;
  height: auto;
  aspect-ratio: 4 / 3;
  object-fit: cover;
  background: #03060d;
}
.proto-video-card figcaption {
  padding: 7px 9px;
  font-size: 9.5px;
  color: var(--faint);
}

.proto-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) minmax(0, 0.65fr);
  gap: 16px;
  align-items: start;
}
.proto-chart {
  margin: 0;
  min-width: 0;
  border: 1px solid var(--stroke);
  border-radius: 11px;
  overflow: hidden;
  background: rgba(2, 5, 12, 0.55);
}
.proto-chart a { display: block; }
.proto-chart img {
  display: block;
  width: 100%;
  max-height: 430px;
  object-fit: contain;
  background: #03060d;
}
.proto-chart figcaption {
  padding: 7px 9px;
  font-size: 9.5px;
  color: var(--faint);
  line-height: 1.4;
}
.proto-metrics {
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
}
.proto-metric-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 10.5px;
}
.proto-metric-table tr {
  border-bottom: 1px solid rgba(128, 170, 225, 0.12);
}
.proto-metric-table tr:last-child { border-bottom: 0; }
.proto-metric-table th {
  text-align: left;
  font-weight: 400;
  color: var(--faint);
  padding: 5px 8px 5px 0;
  vertical-align: top;
  line-height: 1.35;
}
.proto-metric-table td {
  text-align: right;
  color: #dce9f8;
  padding: 5px 0;
  white-space: nowrap;
  font-size: 10px;
}

.proto-chart-strip {
  display: flex;
  gap: 6px;
  margin-top: 12px;
  padding-top: 12px;
  border-top: 1px solid var(--stroke);
  overflow-x: auto;
  scrollbar-width: thin;
}
.proto-thumb {
  flex: 0 0 88px;
  height: 56px;
  padding: 0;
  border-radius: 7px;
  border: 1px solid var(--stroke);
  background: #03060d;
  overflow: hidden;
  cursor: pointer;
  opacity: 0.58;
  transition: opacity 0.16s, border-color 0.16s;
}
.proto-thumb:hover { opacity: 0.85; }
.proto-thumb.active {
  opacity: 1;
  border-color: var(--cyan);
}
.proto-thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.proto-foot {
  margin: 12px 0 0;
  font-size: 9.5px;
  color: var(--faint);
}
@media (max-width: 900px) {
  .proto-grid { grid-template-columns: 1fr; }
  .proto-chart img { max-height: none; }
}
@media (max-width: 640px) {
  .proto-videos { grid-template-columns: 1fr; }
}
</style>
