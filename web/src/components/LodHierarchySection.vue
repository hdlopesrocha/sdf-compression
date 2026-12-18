<script setup>
import { computed, ref } from 'vue'
import { asset } from '../utils/asset.js'
import { LOD_ALGORITHMS } from '../data/content.js'
import { fixed, deg } from '../utils/format.js'

const props = defineProps({
  benchmark: { type: Object, required: true },
})

const activeAlgId = ref('hybrid')
const lod = ref(4)

const byName = computed(() => {
  const map = {}
  for (const a of props.benchmark.algorithms) map[a.name] = a
  return map
})

const activeMeta = computed(
  () => LOD_ALGORITHMS.find((a) => a.id === activeAlgId.value) ?? LOD_ALGORITHMS[0]
)

const perLod = computed(() => byName.value[activeAlgId.value]?.perLod ?? [])
const current = computed(() => perLod.value[lod.value] ?? perLod.value[perLod.value.length - 1])
const lod0Rms = computed(() => perLod.value[0]?.surfaceRms || 1)
const hybridLevel = computed(() =>
  activeAlgId.value === 'hybrid' ? activeMeta.value.levels?.[lod.value] : null
)

function selectAlg(id) {
  activeAlgId.value = id
}

function barWidth(entry) {
  const fraction = Math.sqrt(Math.max(entry.surfaceRms, 1e-8) / lod0Rms.value)
  return `${Math.max(7, Math.min(100, fraction * 100))}%`
}

const features = [
  {
    tag: 'Geometric LOD',
    title: 'Chosen per region, every frame',
    text:
      'lod_select.comp projects each leaf’s error to screen space — err × H / (2·d·tan(fov/2)) — and picks the lowest satisfying LOD, with min/max clamps, hysteresis, distance fallback, per-node overrides along ancestor paths and temporal transitions.',
    tone: 'cyan',
  },
  {
    tag: 'Evaluation LOD',
    title: 'Independent query effort budgets',
    text:
      'The same geometric LOD can be evaluated at different cost: residual term budgets, reduced precision, step scale, max steps, epsilon, sampling effort and conservative near-hit fallback are configured separately for primary, secondary, reflection, refraction, shadow, collision and physics queries.',
    tone: 'lime',
  },
  {
    tag: 'Progressive residuals',
    title: 'Continuous across depths and LOD cuts',
    text:
      'LOD 0 is a genuine analytical expression graph. Higher LODs add sparse shared-vertex trilinear corrections: exposed faces are constrained to zero, refinement is dilated by one face-neighbour, and shared vertices keep adjacent cells C0-continuous with Lipschitz-limited gradients.',
    tone: 'amber',
  },
]
</script>

<template>
  <section id="lod" class="section" aria-labelledby="lod-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow">01 — Hierarchical representation</p>
        <h2 id="lod-title" class="section-title">LOD is built into the <em>compressed field</em></h2>
        <p class="section-lede">
          The asset is not a decimated mesh or a mip chain of voxels. It is an executable
          hierarchy: an analytical base plus progressive sparse residual models that are selected
          independently per octree region and evaluated directly during sphere tracing.
        </p>
      </div>

      <div class="lod-layout">
        <div class="viewer panel" v-reveal>
          <div class="viewer-top">
            <div class="alg-switch" role="group" aria-label="LOD showcase algorithm">
              <button
                v-for="a in LOD_ALGORITHMS"
                :key="a.id"
                type="button"
                class="chip"
                :class="{ 'is-active': activeAlgId === a.id }"
                :aria-pressed="activeAlgId === a.id ? 'true' : 'false'"
                @click="selectAlg(a.id)"
              >
                {{ a.label }}
              </button>
            </div>
            <span class="mono lod-badge">LOD {{ lod }} / {{ perLod.length - 1 }}</span>
          </div>

          <div class="lod-image-wrap">
            <img
              :src="asset(`media/lod/${activeAlgId}_lod${lod}.webp`)"
              :alt="`${activeMeta.label} SDF rendered at LOD ${lod}`"
              width="640"
              height="480"
              class="lod-image"
              loading="lazy"
              decoding="async"
            />
            <span class="mono image-tag">{{ activeAlgId }} · LOD {{ lod }}</span>
          </div>

          <div class="lod-controls">
            <button
              class="step-btn mono"
              type="button"
              :disabled="lod === 0"
              aria-label="Previous LOD"
              @click="lod = Math.max(0, lod - 1)"
            >−</button>
            <div class="lod-slider-wrap">
              <input
                v-model.number="lod"
                class="lod-slider"
                type="range"
                min="0"
                :max="perLod.length - 1"
                step="1"
                aria-label="Select LOD level"
              />
              <div class="lod-ticks mono">
                <button
                  v-for="(p, i) in perLod"
                  :key="p.lod"
                  type="button"
                  :class="{ active: lod === i }"
                  @click="lod = i"
                >
                  L{{ i }}
                </button>
              </div>
            </div>
            <button
              class="step-btn mono"
              type="button"
              :disabled="lod === perLod.length - 1"
              aria-label="Next LOD"
              @click="lod = Math.min(perLod.length - 1, lod + 1)"
            >+</button>
          </div>

          <div class="lod-bars" aria-label="Surface RMS by LOD">
            <button
              v-for="(p, i) in perLod"
              :key="p.lod"
              type="button"
              class="lod-bar-row"
              :class="{ active: lod === i }"
              @click="lod = i"
            >
              <span class="mono bar-label">L{{ i }}</span>
              <span class="bar-track"><span class="bar-fill" :style="{ width: barWidth(p) }"></span></span>
              <span class="mono bar-value">{{ fixed(p.surfaceRms, 4) }}</span>
            </button>
          </div>

          <div class="metric-row">
            <div class="mini-metric">
              <span class="mono mm-label">Surface RMS</span>
              <strong>{{ fixed(current?.surfaceRms, 4) }}</strong>
            </div>
            <div class="mini-metric">
              <span class="mono mm-label">Surface max</span>
              <strong>{{ fixed(current?.surfaceMax, 4) }}</strong>
            </div>
            <div class="mini-metric">
              <span class="mono mm-label">Normal mean</span>
              <strong>{{ deg(current?.normalMeanDeg) }}</strong>
            </div>
            <div class="mini-metric">
              <span class="mono mm-label">Topology IoU</span>
              <strong>{{ fixed(current?.iou, 4) }}</strong>
            </div>
            <template v-if="hybridLevel">
              <div class="mini-metric">
                <span class="mono mm-label">Octree residuals</span>
                <strong>{{ hybridLevel.residuals.toLocaleString('en-US') }}</strong>
              </div>
              <div class="mini-metric">
                <span class="mono mm-label">Residual memory</span>
                <strong>{{ hybridLevel.memoryKB }} KB</strong>
              </div>
            </template>
          </div>

          <p class="viewer-note">
            <strong>{{ activeMeta.subtitle }}.</strong> {{ activeMeta.detail }}
            <template v-if="hybridLevel">
              This LOD activates octree residuals at depth {{ hybridLevel.depth }} of the balanced
              bunny asset.
            </template>
          </p>
        </div>

        <div class="lod-side">
          <article
            v-for="(f, i) in features"
            :key="f.tag"
            class="feature-card panel"
            :class="`tone-${f.tone}`"
            v-reveal="i * 80"
          >
            <span class="tag mono">{{ f.tag }}</span>
            <h3>{{ f.title }}</h3>
            <p>{{ f.text }}</p>
          </article>

          <figure class="side-figure panel" v-reveal="160">
            <img
              :src="asset('media/figures/octree_residual.webp')"
              alt="Diagram of the adaptive octree and progressive shared-vertex residual field"
              width="1297"
              height="761"
              loading="lazy"
              decoding="async"
            />
            <figcaption class="mono">
              Octree cells + continuous piecewise-trilinear residual lattice
            </figcaption>
          </figure>
        </div>
      </div>

      <div class="note-box note-box--cyan lod-note" v-reveal>
        <span class="mono note-icon" aria-hidden="true">i</span>
        <p>
          <strong>Five LODs, monotone refinement.</strong> On the balanced Stanford bunny the hybrid
          surface RMS drops from <span class="mono">0.0287</span> at LOD 0 (analytical only) to
          <span class="mono">0.0015</span> at LOD 4 across 60,631 residuals — and transition-blend
          validation confirms the LOD 3↔4 cross-fade is safe.
        </p>
      </div>
    </div>
  </section>
</template>

<style scoped>
.lod-layout {
  display: grid;
  grid-template-columns: minmax(0, 1.12fr) minmax(0, 0.88fr);
  gap: 20px;
  align-items: start;
}

.viewer {
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.viewer-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.alg-switch {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}

.lod-badge {
  font-size: 11px;
  color: var(--cyan);
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid rgba(69, 240, 208, 0.3);
  background: rgba(69, 240, 208, 0.07);
}

.lod-image-wrap {
  position: relative;
  aspect-ratio: 4 / 3;
  border-radius: 14px;
  overflow: hidden;
  border: 1px solid var(--stroke);
  background: #03060d;
}

.lod-image {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.image-tag {
  position: absolute;
  left: 12px;
  top: 12px;
  padding: 5px 9px;
  border-radius: 8px;
  background: rgba(4, 8, 17, 0.76);
  border: 1px solid rgba(140, 190, 245, 0.22);
  font-size: 10px;
  color: #d6e4f6;
}

.lod-controls {
  display: flex;
  align-items: center;
  gap: 12px;
}

.step-btn {
  width: 34px;
  height: 34px;
  flex: none;
  border-radius: 10px;
  border: 1px solid var(--stroke-strong);
  background: rgba(10, 17, 31, 0.8);
  color: var(--text);
  cursor: pointer;
  font-size: 16px;
  transition: all 0.16s ease;
}

.step-btn:hover:not(:disabled) {
  border-color: var(--cyan);
  color: var(--cyan);
}

.step-btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.lod-slider-wrap {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.lod-slider {
  width: 100%;
  accent-color: var(--cyan);
  cursor: pointer;
}

.lod-ticks {
  display: flex;
  justify-content: space-between;
  gap: 6px;
}

.lod-ticks button {
  flex: 1;
  padding: 4px 0;
  border-radius: 6px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--faint);
  font-size: 10.5px;
  cursor: pointer;
}

.lod-ticks button:hover { color: var(--text); }
.lod-ticks button.active {
  color: var(--cyan);
  border-color: rgba(69, 240, 208, 0.3);
  background: rgba(69, 240, 208, 0.07);
}

.lod-bars {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.lod-bar-row {
  display: grid;
  grid-template-columns: 28px 1fr 64px;
  align-items: center;
  gap: 10px;
  padding: 5px 8px;
  border-radius: 8px;
  border: 1px solid transparent;
  background: transparent;
  cursor: pointer;
  text-align: left;
}

.lod-bar-row:hover { background: rgba(140, 190, 245, 0.05); }
.lod-bar-row.active {
  border-color: rgba(69, 240, 208, 0.25);
  background: rgba(69, 240, 208, 0.06);
}

.bar-label { font-size: 10.5px; color: var(--muted); }
.bar-track {
  height: 6px;
  border-radius: 99px;
  background: rgba(140, 190, 245, 0.1);
  overflow: hidden;
}
.bar-fill {
  display: block;
  height: 100%;
  border-radius: 99px;
  background: linear-gradient(90deg, var(--amber), var(--cyan));
  transition: width 0.35s var(--ease-out);
}
.bar-value { font-size: 10.5px; color: var(--muted); text-align: right; }

.metric-row {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
}

.mini-metric {
  padding: 10px 11px;
  border-radius: 10px;
  border: 1px solid var(--stroke);
  background: rgba(5, 9, 18, 0.55);
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.mm-label {
  font-size: 9px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--faint);
}

.mini-metric strong {
  font-size: 15px;
  font-weight: 600;
  color: #e8f4ff;
  font-variant-numeric: tabular-nums;
}

.viewer-note {
  font-size: 13px;
  line-height: 1.6;
  color: var(--muted);
  padding-top: 2px;
}

.viewer-note strong {
  color: #d9e8f8;
}

.lod-side {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.feature-card {
  padding: 18px 20px;
  display: flex;
  flex-direction: column;
  gap: 9px;
}

.feature-card h3 {
  font-size: 18px;
  letter-spacing: -0.02em;
}

.feature-card p {
  font-size: 13.5px;
  color: var(--muted);
  line-height: 1.58;
}

.feature-card.tone-cyan .tag { color: var(--cyan); border-color: rgba(69, 240, 208, 0.3); }
.feature-card.tone-lime .tag { color: var(--lime); border-color: rgba(182, 255, 92, 0.3); }
.feature-card.tone-amber .tag { color: var(--amber); border-color: rgba(255, 190, 85, 0.3); }

.side-figure {
  overflow: hidden;
  background: #08101d;
}

.side-figure img {
  width: 100%;
  aspect-ratio: 1297 / 761;
  object-fit: cover;
  padding: 8px;
  background: #f5f8fc;
  border-bottom: 1px solid var(--stroke);
}

.side-figure figcaption {
  padding: 10px 14px;
  font-size: 10.5px;
  color: var(--faint);
  letter-spacing: 0.02em;
  background: rgba(8, 16, 29, 0.9);
}

.lod-note {
  margin-top: 20px;
  align-items: flex-start;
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

.lod-note p {
  margin: 0;
}

.lod-note .mono {
  color: var(--cyan);
  font-size: 0.92em;
}

@media (max-width: 1020px) {
  .lod-layout {
    grid-template-columns: 1fr;
  }
  .lod-side {
    display: grid;
    grid-template-columns: 1fr 1fr;
  }
  .side-figure {
    grid-column: 1 / -1;
  }
}

@media (max-width: 680px) {
  .metric-row {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .lod-side {
    grid-template-columns: 1fr;
  }
}
</style>
