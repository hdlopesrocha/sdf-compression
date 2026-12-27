<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { asset } from '../utils/asset.js'
import { REPO_BLOB, REPORT_URL, REPO_URL } from '../data/content.js'
import { kb, ratio, fixed, deg, ms } from '../utils/format.js'

const props = defineProps({
  benchmark: { type: Object, required: true },
  prototypes: { type: Array, default: () => [] },
})

const byName = computed(() => {
  const map = {}
  for (const a of props.benchmark.algorithms) map[a.name] = a
  return map
})

const symbol = computed(() => byName.value.symbol)
const hybrid = computed(() => byName.value.hybrid)
const neural = computed(() => byName.value.neural_evolutionary)
const lodMimic = computed(() => byName.value.neural_lod_mimic)
const lodNormal = computed(() => byName.value.neural_lod_mimic_normal)
const lodLipschitz = computed(() => byName.value.neural_lod_mimic_lipschitz)
const lodInterp = computed(() => byName.value.neural_lod_mimic_lipschitz_interp)
const nevoNlm = computed(() => byName.value.neural_evolutionary_lod_mimic)
const nevoMixedNlm = computed(() => byName.value.neural_evolutionary_mixed_lod_mimic)
const nevoSkeletonNlm = computed(() => byName.value.neural_evolutionary_skeleton_lod_mimic)
const prototypeCount = computed(() => props.prototypes.length)
const prototypeFigureCount = computed(() =>
  props.prototypes.reduce((n, p) => n + (p.figures?.length ?? 0), 0)
)
const prototypeMetricCount = computed(() =>
  props.prototypes.reduce((n, p) => n + (p.metrics?.length ?? 0), 0)
)
const prototypeAnimationCount = computed(() =>
  props.prototypes.reduce((n, p) => n + (p.animations?.length ?? 0), 0)
)
const totalAlgorithmCount = computed(() => props.benchmark.algorithms.length + prototypeCount.value)
const stats = computed(() => [
  {
    value: String(totalAlgorithmCount.value),
    label: 'algorithms measured',
    detail: `${props.benchmark.algorithms.length} production GPU codecs + ${prototypeCount.value} measured research prototypes in one showcase`,
  },
  {
    value: String(prototypeCount.value),
    label: 'research prototypes',
    detail: `${prototypeFigureCount.value} measured figures · ${prototypeMetricCount.value} recorded metrics · ${prototypeAnimationCount.value} GPU motion clips`,
  },
  {
    value: `${ratio(symbol.value?.ratioVsGrid)}×`,
    label: 'vs 128³ FP32 grid',
    detail: `Symbol dictionary — ${kb(symbol.value?.coreBytes)} KB accurate multi-LOD core · up to ${Math.max(...props.benchmark.algorithms.map((a) => a.lods))} LOD levels`,
  },
  {
    value: '241',
    label: 'automated checks',
    detail: '241 passed, 0 failed — includes all 24 production codecs, continuous LOD interpolation, Basic/Glass ping-pong MP4 export and neural NLM variants; 13 prototype result suites are measured separately',
  },
])

const showcase = [
  {
    id: 'hybrid',
    label: 'Hybrid',
    chip: 'LOD 4 · CSG + octree',
    image: 'media/algorithms/hybrid_render.webp',
    alt: 'Stanford bunny ray-marched from the compressed hybrid SDF asset',
    live: `${fixed(hybrid.value?.surfaceRms, 4)} RMS · ${kb(hybrid.value?.coreBytes)} KB`,
  },
  {
    id: 'symbol',
    label: 'Symbol dictionary',
    chip: 'LOD 4 · learned 52-symbol dictionary',
    image: 'media/algorithms/symbol_render.webp',
    alt: 'Stanford bunny ray-marched from the symbol-dictionary compressed SDF asset',
    live: `${ratio(symbol.value?.ratioVsGrid)}× vs grid · ${kb(symbol.value?.coreBytes)} KB`,
  },
  {
    id: 'neural_evolutionary',
    label: 'Neural evolutionary',
    chip: 'LOD 5 · evolved analytical hierarchy',
    image: 'media/algorithms/neural_evolutionary_render.webp',
    alt: 'Stanford bunny ray-marched from the neural-evolutionary compressed SDF asset',
    live: `${ratio(neural.value?.ratioVsGrid)}× vs grid · ${kb(neural.value?.coreBytes)} KB`,
  },
  {
    id: 'temporal_motion',
    label: 'Temporal motion',
    chip: 'MVT prototype · continuous rigid/similarity motion · live GPU loop',
    image: 'media/prototypes/animations/temporal_motion_rabbit_poster.webp',
    video: 'media/prototypes/animations/temporal_motion_rabbit.mp4',
    alt: 'Continuous-time rigid motion of the compressed rabbit hybrid asset decoded from a 185-byte motion sidecar',
    live: '0 sign mismatches · 185 B sidecar · 5.9999× modeled storage reduction',
    foot: 'MVT research prototype · closed-form 0.5 Hz oscillator · 48 GPU frames · 480×360',
  },
  {
    id: 'proto_self_refining',
    label: 'SRHP self-refining',
    chip: 'SRHP prototype · compact foundation + staged refinement',
    image: 'media/prototypes/self_refining_value_slices.webp',
    alt: 'Self-refining hierarchical program value slices and staged refinement results',
    live: '7,212 B foundation · full INT8 RMS 1.53e-5 · on-demand 7.35% blocks',
    foot: 'SRHP research prototype · measured figures and raw JSON in prototype section',
  },
  {
    id: 'proto_perceptual',
    label: 'PRDL perceptual',
    chip: 'PRDL prototype · perceptual rate–distortion layer',
    image: 'media/prototypes/perceptual_codec_renders.webp',
    alt: 'Perceptual multi-view codec renders comparing geometry-guided and perceptual allocation',
    live: '312 renders · Spearman −0.934 · 500 KB budget PQS 0.758',
    foot: 'PRDL research prototype · multi-view/material perceptual measurements',
  },
  {
    id: 'proto_traversal',
    label: 'SAIT traversal',
    chip: 'SAIT prototype · conservative octree interval traversal',
    image: 'media/prototypes/traversal_cpu_renders.webp',
    alt: 'Surface-aware interval traversal CPU reference renders and hierarchy-first comparison',
    live: '44.0% fewer field evals · 99.9997% hit agreement · 61.25 dB PSNR',
    foot: 'SAIT research prototype · CPU octree interval traversal benchmark',
  },
  {
    id: 'proto_topology',
    label: 'TACP topology',
    chip: 'TACP prototype · topology-aware compression policy',
    image: 'media/prototypes/topology_rabbit_slices.webp',
    alt: 'Topology-aware compression rabbit slices and Betti-number preservation results',
    live: '7/7 exact topology · 414-leaf semantic score 0.945 vs 0.441',
    foot: 'TACP research prototype · topology metrics, sampling and protected features',
  },
  {
    id: 'neural_evolutionary_lod_mimic',
    label: 'Neural evolutionary + NLM',
    chip: 'LOD 5 · evolved hierarchy + all NLM techniques',
    image: 'media/algorithms/neural_evolutionary_lod_mimic_render.webp',
    alt: 'Stanford bunny ray-marched from the neural-evolutionary plus all-NLM-techniques compressed SDF asset',
    live: `${fixed(nevoNlm.value?.surfaceRms, 5)} RMS · ${fixed(nevoNlm.value?.normalMeanDeg, 2)}° normal · ${kb(nevoNlm.value?.coreBytes)} KB`,
  },
  {
    id: 'neural_evolutionary_mixed_lod_mimic',
    label: 'Neural evolutionary + mixed-shape NLM',
    chip: 'LOD 5 · all 9 basic SDF types · scale + rotation root',
    image: 'media/algorithms/neural_evolutionary_mixed_lod_mimic_render.webp',
    alt: 'Stanford bunny ray-marched from the neural-evolutionary plus mixed-shape NLM compressed SDF asset',
    live: `${fixed(nevoMixedNlm.value?.surfaceRms, 5)} RMS · ${fixed(nevoMixedNlm.value?.normalMeanDeg, 2)}° normal · ${kb(nevoMixedNlm.value?.coreBytes)} KB`,
  },
  {
    id: 'neural_evolutionary_skeleton_lod_mimic',
    label: 'Neural evolutionary + rabbit-skeleton NLM',
    chip: 'LOD 5 · 69-joint/68-bone rabbit skeleton · 25 bone-anchored shapes',
    image: 'media/algorithms/neural_evolutionary_skeleton_lod_mimic_render.webp',
    alt: 'Stanford bunny ray-marched from the neural-evolutionary plus rabbit-skeleton NLM compressed SDF asset with skeleton overlay',
    live: `${fixed(nevoSkeletonNlm.value?.surfaceRms, 5)} RMS · ${fixed(nevoSkeletonNlm.value?.normalMeanDeg, 2)}° normal · ${kb(nevoSkeletonNlm.value?.coreBytes)} KB`,
  },
  {
    id: 'neural_lod_mimic',
    label: 'Neural LOD mimic',
    chip: 'LOD 5 · per-LOD neural distillation',
    image: 'media/algorithms/neural_lod_mimic_render.webp',
    alt: 'Stanford bunny ray-marched from the neural LOD mimic compressed SDF asset',
    live: `${ratio(lodMimic.value?.ratioVsGrid)}× vs grid · ${kb(lodMimic.value?.coreBytes)} KB`,
  },
  {
    id: 'neural_lod_mimic_normal',
    label: 'Neural LOD mimic + normal',
    chip: 'LOD 5 · normal-aware distillation · 9.63° normal error',
    image: 'media/algorithms/neural_lod_mimic_normal_render.webp',
    alt: 'Stanford bunny ray-marched from the normal-aware neural LOD mimic compressed SDF asset',
    live: `${fixed(lodNormal.value?.surfaceRms, 5)} RMS · ${fixed(lodNormal.value?.normalMeanDeg, 2)}° normal · ${kb(lodNormal.value?.coreBytes)} KB`,
  },
  {
    id: 'neural_lod_mimic_lipschitz',
    label: 'Neural LOD mimic + Lipschitz',
    chip: 'LOD 5 · 1-Lipschitz/eikonal constrained',
    image: 'media/algorithms/neural_lod_mimic_lipschitz_render.webp',
    alt: 'Stanford bunny ray-marched from the Lipschitz-constrained neural LOD mimic compressed SDF asset',
    live: `${fixed(lodLipschitz.value?.surfaceRms, 5)} RMS · ${fixed(lodLipschitz.value?.normalMeanDeg, 2)}° normal · ${kb(lodLipschitz.value?.coreBytes)} KB`,
  },
  {
    id: 'neural_lod_mimic_lipschitz_interp',
    label: 'Neural LOD mimic + Lipschitz + interp',
    chip: 'LOD 5 · interpolation-aware continuous LOD blend',
    image: 'media/algorithms/neural_lod_mimic_lipschitz_interp_render.webp',
    alt: 'Stanford bunny ray-marched from the interpolation-aware Lipschitz-constrained neural LOD mimic compressed SDF asset',
    live: `${fixed(lodInterp.value?.surfaceRms, 5)} RMS · ${fixed(lodInterp.value?.normalMeanDeg, 2)}° normal · ${kb(lodInterp.value?.coreBytes)} KB`,
  },
  {
    id: 'photosphere',
    label: 'Photosphere lab',
    chip: 'Render-only material lab',
    image: 'media/lab/default_photosphere.webp',
    alt: 'Bunny ray-marched in front of a procedural photosphere with PBR materials',
    live: '13 PBR materials · 8 refraction steps',
  },
]

const activeShowcase = ref(0)
let timer = null

function startTimer() {
  stopTimer()
  if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return
  timer = window.setInterval(() => {
    activeShowcase.value = (activeShowcase.value + 1) % showcase.length
  }, 6500)
}

function stopTimer() {
  if (timer) window.clearInterval(timer)
  timer = null
}

function pick(index) {
  activeShowcase.value = index
  startTimer()
}

onMounted(startTimer)
onBeforeUnmount(stopTimer)
</script>

<template>
  <section id="overview" class="hero" aria-labelledby="hero-title">
    <div class="container hero-grid">
      <div class="hero-copy">
        <p class="eyebrow" v-reveal>C++20 · Vulkan 1.2 · GPU compute · GLSL 450</p>
        <h1 id="hero-title" class="hero-title" v-reveal="60">
          LOD-aware hierarchical <em>SDF compression</em>
        </h1>
        <p class="hero-lede" v-reveal="120">
          A GPU-accelerated framework that turns a triangle mesh into a compact,
          <strong>executable signed distance field</strong> — ray-marched directly on the GPU,
          never reconstructed as a mesh. <strong>Twenty-four production compression codecs and
          thirteen measured research-prototype algorithms</strong> now share one versioned
          <code class="inline-code">.sdfc</code> story: per-region level of detail, continuous
          L0→Ln linear field interpolation, Basic and Glass 8+8 ping-pong MP4 loops, a live
          Vulkan editor, continuous-time rigid/similarity motion and measured prototype results.
        </p>

        <div class="hero-ctas" v-reveal="180">
          <a class="btn btn--primary" href="#algorithms">
            Explore all {{ totalAlgorithmCount }} algorithms
            <svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 8h10M9 4l4 4-4 4" /></svg>
          </a>
          <a class="btn" href="#prototypes">
            {{ prototypeCount }} measured prototypes
          </a>
          <a class="btn" :href="REPORT_URL" target="_blank" rel="noopener noreferrer">
            <svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 1.5h5l3 3v10H4zM9 1.5v3h3M6 8h4M6 10.5h4" /></svg>
            Unified paper · 213 pages
          </a>
          <a class="btn btn--ghost" :href="REPO_URL" target="_blank" rel="noopener noreferrer">
            Source on GitHub
          </a>
        </div>

        <ul class="hero-badges" v-reveal="220">
          <li>Vulkan compute</li>
          <li>ImGui + GLFW editor</li>
          <li>24 production codecs + 13 measured prototypes</li>
          <li>Continuous LOD interpolation · Basic + Glass MP4 loops</li>
          <li>Continuous-time rigid/similarity motion prototype</li>
          <li>Versioned <span class="mono">.sdfc</span> v1.6 · backward-compatible v1.1+</li>
        </ul>
      </div>

      <div class="hero-stage" v-reveal="140">
        <div class="viewport panel" @mouseenter="stopTimer" @mouseleave="startTimer">
          <div class="viewport-bar">
            <span class="dots" aria-hidden="true"><i></i><i></i><i></i></span>
            <span class="mono viewport-title">sdfc view --asset rabbit.sdfc</span>
            <span class="mono live-pill"><i class="status-dot"></i>LIVE</span>
          </div>

          <div class="viewport-image">
            <template v-for="(item, i) in showcase" :key="item.id">
              <video
                v-if="item.video"
                :src="asset(item.video)"
                :poster="asset(item.image)"
                :aria-label="item.alt"
                width="640"
                height="480"
                class="shot"
                :class="{ active: activeShowcase === i }"
                autoplay
                muted
                loop
                playsinline
                preload="metadata"
              ></video>
              <img
                v-else
                :src="asset(item.image)"
                :alt="item.alt"
                width="640"
                height="480"
                class="shot"
                :class="{ active: activeShowcase === i }"
                :loading="i === 0 ? 'eager' : 'lazy'"
                decoding="async"
              />
            </template>
            <div class="hud hud-tl mono" aria-hidden="true">
              <span>{{ showcase[activeShowcase].chip }}</span>
            </div>
            <div class="hud hud-tr mono" aria-hidden="true">
              <span>{{ showcase[activeShowcase].live }}</span>
            </div>
            <div class="corner corner-tl" aria-hidden="true"></div>
            <div class="corner corner-tr" aria-hidden="true"></div>
            <div class="corner corner-bl" aria-hidden="true"></div>
            <div class="corner corner-br" aria-hidden="true"></div>
          </div>

          <div class="viewport-tabs" role="tablist" aria-label="Hero showcase">
            <button
              v-for="(item, i) in showcase"
              :key="item.id"
              type="button"
              role="tab"
              class="shot-tab mono"
              :class="{ active: activeShowcase === i }"
              :aria-selected="activeShowcase === i ? 'true' : 'false'"
              @click="pick(i)"
            >
              {{ item.label }}
            </button>
          </div>

          <div class="viewport-foot mono">
            <template v-if="showcase[activeShowcase].foot">
              <span>{{ showcase[activeShowcase].foot }}</span>
            </template>
            <template v-else>
              <span>GPU <strong>AMD RADV Rembrandt</strong></span>
              <span>rabbit.obj · 69,674 tris</span>
              <span>640×480</span>
            </template>
          </div>
        </div>

        <div class="floating-card floating-card--a panel mono" aria-hidden="true">
          <span class="fc-label">LOD hierarchy</span>
          <div class="lod-pips"><i class="on"></i><i class="on"></i><i class="on"></i><i class="on"></i><i class="on"></i></div>
          <span class="fc-value">L0 analytical → L4 sparse residuals</span>
        </div>
        <div class="floating-card floating-card--b panel mono" aria-hidden="true">
          <span class="fc-label">Per-region selection</span>
          <span class="fc-value"><span class="accent">{{ ms(hybrid?.autoRayMs) }}</span> auto-LOD ray time</span>
        </div>
      </div>
    </div>

    <div class="container">
      <div class="stats-grid" v-reveal="120">
        <article v-for="(s, i) in stats" :key="s.label" class="stat-card panel">
          <span class="stat-index mono">0{{ i + 1 }}</span>
          <strong class="stat-value">{{ s.value }}</strong>
          <span class="stat-label">{{ s.label }}</span>
          <p class="stat-detail">{{ s.detail }}</p>
        </article>
      </div>
    </div>
  </section>
</template>

<style scoped>
.hero {
  position: relative;
  padding: 74px 0 72px;
}

.hero-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.03fr) minmax(0, 0.97fr);
  gap: clamp(32px, 5vw, 70px);
  align-items: center;
}

.hero-copy {
  display: flex;
  flex-direction: column;
  gap: 22px;
}

.hero-title {
  font-size: clamp(42px, 5.7vw, 78px);
  line-height: 0.98;
  letter-spacing: -0.045em;
  font-weight: 700;
}

.hero-title em {
  display: inline;
  font-style: normal;
  background: linear-gradient(118deg, var(--cyan) 5%, var(--lime) 55%, var(--amber) 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.hero-lede {
  color: var(--muted);
  font-size: clamp(16px, 1.35vw, 18.5px);
  line-height: 1.62;
  max-width: 60ch;
}

.hero-lede strong {
  color: #dff7f2;
  font-weight: 600;
}

.inline-code {
  font-family: var(--font-mono);
  font-size: 0.86em;
  color: var(--cyan);
  background: rgba(69, 240, 208, 0.08);
  border: 1px solid rgba(69, 240, 208, 0.18);
  border-radius: 6px;
  padding: 1px 5px;
}

.hero-ctas {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 4px;
}

.btn--ghost {
  border-color: transparent;
  color: var(--muted);
}

.btn--ghost:hover {
  color: var(--text);
  border-color: var(--stroke-strong);
  background: rgba(140, 190, 245, 0.06);
}

.hero-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 6px;
}

.hero-badges li {
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid var(--stroke);
  background: rgba(10, 17, 31, 0.5);
  font-family: var(--font-mono);
  font-size: 10.5px;
  color: var(--muted);
  letter-spacing: 0.02em;
}

.hero-stage {
  position: relative;
  min-width: 0;
}

.viewport {
  overflow: hidden;
  background: rgba(7, 12, 23, 0.86);
  box-shadow: 0 34px 100px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(69, 240, 208, 0.06);
}

.viewport-bar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 11px 14px;
  border-bottom: 1px solid var(--stroke);
  background: rgba(10, 16, 30, 0.78);
}

.dots {
  display: flex;
  gap: 5px;
}

.dots i {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: rgba(154, 169, 194, 0.35);
}

.dots i:first-child { background: rgba(255, 110, 169, 0.65); }
.dots i:nth-child(2) { background: rgba(255, 190, 85, 0.65); }
.dots i:nth-child(3) { background: rgba(69, 240, 208, 0.65); }

.viewport-title {
  font-size: 10.5px;
  color: var(--muted);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.live-pill {
  margin-left: auto;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 9.5px;
  letter-spacing: 0.1em;
  color: var(--cyan);
}

.viewport-image {
  position: relative;
  aspect-ratio: 4 / 3;
  background: #03060d;
  overflow: hidden;
}

.shot {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
  background: #03060d;
  opacity: 0;
  transform: scale(1.025);
  transition: opacity 0.7s var(--ease-out), transform 1.1s var(--ease-out);
}

.shot.active {
  opacity: 1;
  transform: scale(1);
}

.hud {
  position: absolute;
  z-index: 2;
  padding: 6px 10px;
  border-radius: 8px;
  border: 1px solid rgba(140, 190, 245, 0.22);
  background: rgba(4, 8, 17, 0.74);
  backdrop-filter: blur(8px);
  font-size: 9.5px;
  color: #d6e4f6;
  letter-spacing: 0.03em;
}

.hud-tl { left: 12px; top: 12px; }
.hud-tr { right: 12px; top: 12px; color: var(--lime); border-color: rgba(182, 255, 92, 0.25); }

.corner {
  position: absolute;
  width: 18px;
  height: 18px;
  border: 1.5px solid rgba(69, 240, 208, 0.55);
  z-index: 2;
  pointer-events: none;
}
.corner-tl { left: 8px; top: 8px; border-right: 0; border-bottom: 0; }
.corner-tr { right: 8px; top: 8px; border-left: 0; border-bottom: 0; }
.corner-bl { left: 8px; bottom: 8px; border-right: 0; border-top: 0; }
.corner-br { right: 8px; bottom: 8px; border-left: 0; border-top: 0; }

.viewport-tabs {
  display: flex;
  gap: 6px;
  padding: 10px 12px;
  border-top: 1px solid var(--stroke);
  background: rgba(8, 13, 25, 0.72);
  overflow-x: auto;
  scrollbar-width: thin;
  scrollbar-color: rgba(140, 190, 245, 0.3) transparent;
}

.shot-tab {
  flex: 0 0 auto;
  padding: 8px 10px;
  border-radius: 9px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--muted);
  font-size: 10.5px;
  cursor: pointer;
  transition: all 0.16s ease;
  white-space: nowrap;
}

.shot-tab:hover {
  color: var(--text);
  background: rgba(140, 190, 245, 0.06);
}

.shot-tab.active {
  color: var(--text);
  border-color: rgba(69, 240, 208, 0.4);
  background: rgba(69, 240, 208, 0.09);
}

.viewport-foot {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 14px;
  padding: 10px 14px;
  border-top: 1px solid var(--stroke);
  font-size: 10px;
  color: var(--faint);
}

.viewport-foot strong {
  color: var(--muted);
  font-weight: 500;
}

.floating-card {
  position: absolute;
  z-index: 3;
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding: 11px 13px;
  border-radius: 13px;
  background: rgba(8, 13, 26, 0.9);
  box-shadow: 0 16px 42px rgba(0, 0, 0, 0.45);
}

.floating-card--a {
  left: -24px;
  bottom: 126px;
  animation: floaty 7s ease-in-out infinite alternate;
}

.floating-card--b {
  right: -18px;
  top: 78px;
  animation: floaty 8.5s ease-in-out -2s infinite alternate-reverse;
}

.fc-label {
  font-size: 8.5px;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--faint);
}

.fc-value {
  font-size: 10px;
  color: #d3e2f4;
}

.fc-value .accent { color: var(--lime); }

.lod-pips {
  display: flex;
  gap: 4px;
}

.lod-pips i {
  width: 18px;
  height: 5px;
  border-radius: 99px;
  background: var(--cyan);
  box-shadow: 0 0 10px rgba(69, 240, 208, 0.5);
}

.lod-pips i:nth-child(2) { opacity: 0.85; }
.lod-pips i:nth-child(3) { opacity: 0.7; }
.lod-pips i:nth-child(4) { opacity: 0.55; }
.lod-pips i:nth-child(5) { background: var(--lime); box-shadow: 0 0 12px rgba(182, 255, 92, 0.55); }

@keyframes floaty {
  from { transform: translateY(-4px); }
  to { transform: translateY(5px); }
}

.stats-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-top: 62px;
}

.stat-card {
  padding: 20px 20px 18px;
  display: flex;
  flex-direction: column;
  gap: 3px;
  overflow: hidden;
}

.stat-card::after {
  content: '';
  position: absolute;
  inset: 0 auto 0 0;
  width: 2px;
  background: linear-gradient(180deg, var(--cyan), transparent 80%);
  opacity: 0.65;
}

.stat-index {
  position: absolute;
  top: 14px;
  right: 16px;
  font-size: 10px;
  color: var(--faint);
}

.stat-value {
  font-size: clamp(28px, 3vw, 38px);
  line-height: 1.05;
  letter-spacing: -0.035em;
  font-weight: 700;
  color: #f4fbff;
}

.stat-label {
  font-size: 13.5px;
  font-weight: 600;
  color: #d6e4f6;
}

.stat-detail {
  margin-top: 6px;
  font-size: 12px;
  line-height: 1.45;
  color: var(--faint);
}

@media (max-width: 1040px) {
  .hero-grid {
    grid-template-columns: 1fr;
  }
  .hero-stage {
    max-width: 660px;
  }
  .floating-card--a { left: 8px; }
  .floating-card--b { right: 8px; }
  .stats-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 580px) {
  .hero {
    padding-top: 46px;
  }
  .hero-grid {
    gap: 32px;
  }
  .stats-grid {
    grid-template-columns: 1fr;
    margin-top: 44px;
  }
  .floating-card {
    display: none;
  }
  .viewport-foot span:nth-child(3) {
    display: none;
  }
}
</style>
