<script setup>
import { computed, ref, watch } from 'vue'
import { asset } from '../utils/asset.js'
import {
  ALGORITHM_META,
  FAMILIES,
  LOD_ALGORITHMS,
  MATERIALS,
  REPO_BLOB,
} from '../data/content.js'
import { buildExtraFacts, algorithmCaution } from '../data/algorithmDetails.js'
import { selectViewerAlgorithm, setViewerLod, viewerState } from '../state/viewer.js'
import { kb, ratio, fixed, deg, ms, flops, approxMs, approxFlops } from '../utils/format.js'

const props = defineProps({
  benchmark: { type: Object, required: true },
})

const byName = computed(() => {
  const map = {}
  for (const a of props.benchmark.algorithms) map[a.name] = a
  return map
})

const activeAlgId = computed(() => viewerState.algorithm)
const activeMeta = computed(
  () => LOD_ALGORITHMS.find((a) => a.id === activeAlgId.value) ?? LOD_ALGORITHMS[0]
)
const activeAlg = computed(() => byName.value[activeAlgId.value])
const selected = computed(() => {
  const data = byName.value[activeAlgId.value] ?? {}
  const meta = ALGORITHM_META[activeAlgId.value] ?? {}
  return { ...data, ...meta, name: activeAlgId.value }
})
const perLod = computed(() => byName.value[activeAlgId.value]?.perLod ?? [])
const materialKey = computed(() => viewerState.material === 'glass' ? 'glass' : 'basic')
const materialLabel = computed(() => viewerState.material === 'glass' ? 'Glass 8+8' : 'Basic material')
const activeAnimation = computed(() => activeAlg.value?.animation ?? props.benchmark.lodAnimation?.algorithms?.[activeAlgId.value] ?? null)
const activeMaterialAnimation = computed(() => {
  const mats = activeAnimation.value?.materials
  if (mats && mats[materialKey.value]) return mats[materialKey.value]
  // Backward-compatible fallback for older single-material metrics.
  if (materialKey.value === 'glass') return null
  return activeAnimation.value
})
const transitionSec = computed(() => Number(activeAnimation.value?.transitionSec) > 0 ? Number(activeAnimation.value.transitionSec) : 1)
const timelineDuration = computed(() => {
  const lods = perLod.value.length
  if (lods <= 1) return 0
  if (Number(activeAnimation.value?.timelineDurationSec) > 0) return Number(activeAnimation.value.timelineDurationSec)
  return (lods - 1) * transitionSec.value
})
const animationDuration = computed(() => {
  const mat = activeMaterialAnimation.value
  if (mat && Number(mat.durationSec) > 0) return Number(mat.durationSec)
  if (Number(activeAnimation.value?.durationSec) > 0) return Number(activeAnimation.value.durationSec)
  const lods = perLod.value.length
  return lods > 1 ? timelineDuration.value * (activeAnimation.value?.pingPong === false ? 1 : 2) : 1
})
const animTime = ref(0)
const animPaused = ref(false)
const animVideoEl = ref(null)
const lodAnimState = computed(() => {
  const lods = perLod.value.length
  if (lods <= 1) {
    return { single: true, t: 0, lodA: 0, lodB: 0, alpha: 0, dir: 'static', text: 'LOD 0 · single LOD (static)' }
  }
  const base = Math.max(0.001, timelineDuration.value)
  const pingPong = activeAnimation.value?.pingPong !== false
  const vt = Math.max(0, animTime.value)
  let t
  let dir = 'forward'
  if (pingPong) {
    const period = Math.max(0.001, animationDuration.value || (2 * base))
    const phase = vt % period
    if (phase <= base) { t = phase; dir = 'forward' }
    else { t = Math.max(0, base - Math.min(phase - base, base)); dir = 'reverse' }
  } else {
    t = vt % base
  }
  t = Math.max(0, Math.min(t, base))
  const pos = t / transitionSec.value
  let lodA = Math.min(Math.floor(pos + 1e-9), lods - 1)
  let lodB = Math.min(lodA + 1, lods - 1)
  let alpha = lodA >= lods - 1 ? 0 : Math.max(0, Math.min(1, pos - lodA))
  if (alpha <= 0.005) { lodB = lodA; alpha = 0 }
  const text = lodA >= lods - 1
    ? `LOD ${lodA} · finest`
    : (alpha <= 0.005 ? `LOD ${lodA}` : `L${lodA} → L${lodB} · α ${alpha.toFixed(2)}`)
  return { single: false, t, lodA, lodB, alpha, dir, text }
})
const animatedLod = computed(() => lodAnimState.value.lodA)
const displayLod = computed(() =>
  viewerState.mode === 'anim'
    ? Math.min(animatedLod.value, Math.max(0, perLod.value.length - 1))
    : Math.min(viewerState.lod, Math.max(0, perLod.value.length - 1))
)
const current = computed(() => perLod.value[displayLod.value] ?? perLod.value[perLod.value.length - 1])
const lod0Rms = computed(() => perLod.value[0]?.surfaceRms || 1)
const singleLod = computed(() => perLod.value.length <= 1)
const hybridLevel = computed(() =>
  activeAlgId.value === 'hybrid' && viewerState.mode !== 'anim' ? activeMeta.value.levels?.[displayLod.value] : null
)
const animationSrc = computed(() => {
  const mat = activeMaterialAnimation.value
  if (mat?.video) return mat.video
  const suffix = materialKey.value === 'glass' ? '_lod_glass' : '_lod'
  return `media/animations/${activeAlgId.value}${suffix}.mp4`
})
const animationPoster = computed(() => {
  const mat = activeMaterialAnimation.value
  if (mat?.poster) return mat.poster
  if (materialKey.value === 'glass') {
    return singleLod.value
      ? `media/algorithms/${activeAlgId.value}_glass.webp`
      : `media/lod/${activeAlgId.value}_lod0_glass.webp`
  }
  return variantPath(activeAlgId.value, 0, 'render', 'basic')
})
const animationWidth = computed(() => Number(activeMaterialAnimation.value?.width ?? activeAnimation.value?.width) || 480)
const animationHeight = computed(() => Number(activeMaterialAnimation.value?.height ?? activeAnimation.value?.height) || 360)
const animationFps = computed(() => Number(activeMaterialAnimation.value?.fps ?? activeAnimation.value?.fps) || 24)
const animationFrames = computed(() => Number(activeMaterialAnimation.value?.frames ?? activeAnimation.value?.frames) || 0)
const animationVideoKB = computed(() => Number(activeMaterialAnimation.value?.videoKB ?? activeAnimation.value?.videoKB) || 0)
const animationOverlay = computed(() => {
  const st = lodAnimState.value
  const arrow = st.single ? '' : (st.dir === 'reverse' ? ' ◀ reverse' : ' ▶ forward')
  return `t = ${st.t.toFixed(2)} s${arrow} · ${st.text}${animPaused.value ? ' · paused' : ''}`
})
const animProgress = computed(() => {
  const lods = perLod.value.length
  if (lods <= 1) return 0
  const base = Math.max(0.001, timelineDuration.value)
  return Math.max(0, Math.min(1, lodAnimState.value.t / base))
})

function onAnimTime(event) {
  animTime.value = Number(event?.target?.currentTime) || 0
  animPaused.value = Boolean(event?.target?.paused)
}
function onAnimPlay() { animPaused.value = false }
function onAnimPause() { animPaused.value = true }

function seekAnimation(index) {
  const lods = perLod.value.length
  const clampedIndex = Math.max(0, Math.min(index, Math.max(0, lods - 1)))
  const targetTime = Math.max(0, Math.min(clampedIndex * transitionSec.value, Math.max(0, timelineDuration.value)))
  const video = animVideoEl.value
  if (video) {
    video.pause()
    const maxT = Number.isFinite(video.duration) && video.duration > 0 ? video.duration - 0.001 : targetTime
    try { video.currentTime = Math.max(0, Math.min(targetTime, maxT)) } catch { /* non-fatal */ }
  }
  animTime.value = targetTime
  animPaused.value = true
  setViewerLod(clampedIndex)
}

async function toggleAnimPlayback() {
  const video = animVideoEl.value
  if (!video) return
  if (video.paused) {
    try { await video.play(); animPaused.value = false } catch { /* autoplay policy */ }
  } else {
    video.pause()
    animPaused.value = true
  }
}

watch(
  () => [activeAlgId.value, viewerState.mode, viewerState.material],
  () => {
    animTime.value = 0
    animPaused.value = false
    if (viewerState.mode === 'anim') {
      // Re-created <video> autoplays; keep the UI state in sync when it does.
      animPaused.value = false
    }
  }
)

const viewModes = [
  { id: 'render', label: 'Render' },
  { id: 'anim', label: 'LOD animation' },
  { id: 'diff', label: 'Difference map' },
  { id: 'lodmap', label: 'LOD map' },
  { id: 'lab', label: 'Material Lab' },
]
const materialModes = [
  { id: 'basic', label: 'Basic material' },
  { id: 'glass', label: 'Glass · 8+8 bounces' },
]
const showLodControls = computed(() => !['lodmap', 'lab', 'anim'].includes(viewerState.mode))
const labItems = [
  {
    id: 'photosphere',
    label: 'Photosphere default',
    image: 'media/lab/default_photosphere.webp',
    note: 'Default photosphere render — limb darkening, granulation, corona, prominences, stars, nebula and dust lanes in one deterministic sky function.',
    swatch: '#ffd18a',
  },
  ...MATERIALS.map((m) => ({
    id: m.slug,
    label: m.name,
    image: `media/lab/materials/${m.slug}.webp`,
    note: `${m.note} — world-space procedural detail, no UVs or textures.`,
    swatch: m.swatch,
  })),
  {
    id: 'transmission',
    label: 'Refraction · 0–8 steps',
    image: 'media/lab/transmission_demo.webp',
    note: 'True dielectric glass — Fresnel reflection, Snell refraction, bounded interior traversal to the exit surface with oriented normals, TIR and Beer–Lambert coloured absorption. Basic/neutral is strictly opaque (transmission 0, no sky show-through).',
    swatch: '#8fd8ff',
    wide: true,
  },
  {
    id: 'mixer',
    label: 'Material mixer',
    image: 'media/lab/mixer_demo.webp',
    note: 'Two independent layers, five mask types — blend raw optical parameters and detailed albedo/roughness/bump results by uniform weight or height, slope, curvature and 3D fBm noise masks.',
    swatch: '#d7a86e',
    wide: true,
  },
]
const labItem = computed(() => labItems.find((m) => m.id === viewerState.lab) ?? labItems[0])
const labFacts = [
  { value: '13', label: 'PBR material presets', detail: 'GGX · Smith · Schlick · clearcoat · anisotropy · subsurface' },
  { value: '0–8', label: 'refraction interfaces', detail: 'Fresnel, Snell, TIR, Beer–Lambert absorption' },
  { value: '0–32', label: 'reflection bounces', detail: 'Smooth and transmissive surfaces reflect themselves' },
  { value: '5', label: 'mixer mask modes', detail: 'Uniform, height, slope, curvature and procedural noise' },
  { value: '528 B', label: 'GPU settings buffer', detail: 'Binding 14 · layout verified by static_assert' },
  { value: '0', label: 'asset recompressions', detail: 'Pure render-time state — .sdfc stays untouched' },
]
const extraFacts = computed(() => buildExtraFacts(selected.value))
const caution = computed(() => algorithmCaution(selected.value))

watch(
  () => viewerState.algorithm,
  (id) => {
    const entries = byName.value[id]?.perLod ?? []
    const maxLod = Math.max(0, entries.length - 1)
    const saved = viewerState.lodByAlgorithm[id]
    const desired = Number.isInteger(saved) ? saved : viewerState.lod
    setViewerLod(Math.max(0, Math.min(maxLod, desired)))
  },
  { immediate: true }
)

function selectAlg(id, targetLod = null) {
  selectViewerAlgorithm(id, Number.isInteger(targetLod) ? { lod: targetLod } : {})
}

function selectLod(index) {
  setViewerLod(Math.max(0, Math.min(Math.max(0, perLod.value.length - 1), index)))
}

function variantPath(name, lodIndex, mode, material) {
  const alg = byName.value[name]
  const finest = Math.max(0, (alg?.perLod?.length ?? 1) - 1)
  if (mode === 'lodmap') return `media/algorithms/${name}_lodmap.webp`
  if (mode === 'diff') {
    return lodIndex === finest
      ? `media/algorithms/${name}_diff.webp`
      : `media/lod/${name}_lod${lodIndex}_diff.webp`
  }
  if (material === 'glass') {
    return lodIndex === finest
      ? `media/algorithms/${name}_glass.webp`
      : `media/lod/${name}_lod${lodIndex}_glass.webp`
  }
  return `media/lod/${name}_lod${lodIndex}.webp`
}

function metricForLod(index) {
  const a = selected.value
  const p = perLod.value[index]
  if (!a || !p) return null
  if (viewerState.mode === 'diff') return p.diff ?? a.imageMetrics?.diff ?? null
  if (viewerState.mode === 'render' && viewerState.material === 'glass') {
    return p.glass ?? a.imageMetrics?.glass ?? null
  }
  return p
}

const viewerImageSrc = computed(() =>
  viewerState.mode === 'lab'
    ? labItem.value.image
    : variantPath(activeAlgId.value, displayLod.value, viewerState.mode, viewerState.material)
)

const selectedImageMetric = computed(() => {
  const a = selected.value
  if (!a || viewerState.mode === 'lab' || viewerState.mode === 'anim') return null
  if (viewerState.mode === 'lodmap') return a.imageMetrics?.lodmap ?? null
  return metricForLod(displayLod.value) ?? a.imageMetrics?.render ?? null
})

const viewerImageTag = computed(() => {
  if (viewerState.mode === 'lab') return `Material Lab · ${labItem.value.label}`
  if (viewerState.mode === 'anim') return `${activeAlgId.value} · LOD animation · ${materialLabel.value}`
  if (viewerState.mode === 'lodmap') return `${activeAlgId.value} · auto-LOD map`
  if (viewerState.mode === 'diff') return `${activeAlgId.value} · LOD ${displayLod.value} · diff`
  if (viewerState.material === 'glass') return `${activeAlgId.value} · LOD ${displayLod.value} · glass 8+8`
  return `${activeAlgId.value} · LOD ${displayLod.value}`
})

const lodBadge = computed(() => {
  if (viewerState.mode === 'lab') return 'Render-only · 13 materials + demos'
  if (viewerState.mode === 'lodmap') return 'Auto-LOD · 1.0 px'
  if (viewerState.mode === 'anim') {
    return singleLod.value
      ? `LOD 0 · static single-LOD clip · ${materialLabel.value}`
      : `${materialLabel.value} · ping-pong loop · ${transitionSec.value.toFixed(2)} s / LOD transition`
  }
  return singleLod.value
    ? `LOD 0 / 0 · single LOD`
    : `LOD ${displayLod.value} / ${perLod.value.length - 1}`
})

const viewCaption = computed(() => {
  if (viewerState.mode === 'lab') return labItem.value.note
  if (viewerState.mode === 'anim') {
    if (singleLod.value) {
      return `Static MP4 LOD animation for a single-LOD representation in ${materialLabel.value} (LOD 0 only, ${animationWidth.value}×${animationHeight.value} @ ${animationFps.value} fps): there is no adjacent LOD field to blend, so the clip holds LOD 0.`
    }
    const loop = activeAnimation.value?.pingPong !== false
      ? 'Each clip is a seamless ping-pong loop: LOD 0→LOD N-1, then reversed LOD N-1→LOD 0, repeating.'
      : 'The clip loops through the continuous LOD interpolation timeline.'
    return `Continuous SDF interpolation rendered on the GPU in ${materialLabel.value}: time t in seconds linearly blends the SDF values of adjacent LODs (LOD 0→1 during the first second, LOD 1→2 during the second, …, LOD ${perLod.value.length - 2}→${perLod.value.length - 1}). Ray marching, normals and shading evaluate the blended field itself — not a cross-fade of two images. ${loop}`
  }
  if (viewerState.mode === 'diff') {
    return `Reference-grid vs compressed difference map (debug mode 11) at LOD ${displayLod.value}: bright pixels show where the compressed field deviates from the embedded $128^3$ reference grid.`
  }
  if (viewerState.mode === 'lodmap') {
    return 'Automatic screen-space LOD-selection colour map (debug mode 5, 1.0 px target) across the compressed asset. The auto-LOD map is independent of the manual LOD slider used by the Render and Difference map tabs.'
  }
  if (viewerState.material === 'glass') {
    return `GPU ray-marched dielectric glass render at LOD ${displayLod.value} (640×480, photosphere sky, effort 2, 8 reflection steps and 8 refraction steps): smooth entry/exit refraction, Fresnel reflection and Beer–Lambert tint — rendered without recompressing the asset.`
  }
  return `GPU ray-marched opaque neutral render at LOD ${displayLod.value} (640×480, photosphere sky, primary rays, effort 1); transmission is 0 and no sky is blended into the surface.`
})

const lodNote = computed(() => {
  if (viewerState.mode === 'lodmap') {
    return 'The auto-LOD map shows how the runtime selects geometric LOD per region at the 640×480 benchmark camera and 1.0 px target. Select Render or Difference map to step through manual LOD levels.'
  }
  if (viewerState.mode === 'anim') {
    if (singleLod.value) {
      return 'This representation exports a single LOD (LOD 0); the exported MP4 is a static 1 s clip in both Basic and Glass materials, and no field interpolation is possible.'
    }
    return `The video is the default view for each material (Basic material or Glass 8+8) and plays in a ping-pong loop: ${timelineDuration.value.toFixed(1)} s forward L0→L${perLod.value.length - 1}, then reverse back to L0 (${animationDuration.value.toFixed(1)} s full clip, ${transitionSec.value.toFixed(2)} s per transition). Click any LOD below to pause at that LOD; press Play loop to resume, or switch to Render for the 640×480 static per-LOD frame.`
  }
  if (singleLod.value) {
    return 'This representation exports a single LOD (LOD 0); its finest field is evaluated at all distances.'
  }
  if (hybridLevel.value) {
    return `This LOD activates octree residuals at depth ${hybridLevel.value.depth} of the balanced bunny asset. Each algorithm remembers its own selected LOD when you switch back and forth.`
  }
  return `${activeMeta.value.detail} Each algorithm remembers its own selected LOD when you switch back and forth.`
})

function barWidth(entry) {
  const fraction = Math.sqrt(Math.max(entry.surfaceRms, 1e-8) / lod0Rms.value)
  return `${Math.max(7, Math.min(100, fraction * 100))}%`
}

const features = [
  {
    tag: 'Geometric LOD + interpolation',
    title: 'Per region, and continuously over time',
    text:
      'lod_select.comp projects each leaf’s error to screen space — err × H / (2·d·tan(fov/2)) — and picks the lowest satisfying LOD, with min/max clamps, hysteresis, distance fallback, per-node overrides along ancestor paths and temporal transitions. The continuous LOD mode linearly interpolates adjacent SDF fields: one second per transition from L0 to Ln, exported as ping-pong MP4 loop videos in both Basic and Glass 8+8 materials.',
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
        <p class="eyebrow">01 — Unified viewer &amp; hierarchical representation</p>
        <h2 id="lod-title" class="section-title">One viewer for <em>every algorithm and LOD</em></h2>
        <p class="section-lede">
          The asset is not a decimated mesh or a mip chain of voxels. Inspect any of the twenty-four
          codecs across every exported LOD and every view mode: Basic material and Glass 8+8
          continuous L0→Ln→L0 ping-pong MP4 loops (the default per-material view, with clickable
          LOD frames), static per-LOD renders, reference-grid difference maps and auto-LOD maps.
          Every metric, fact and caveat from the algorithm inspector now lives in this single
          viewer panel.
        </p>
      </div>

      <div id="viewer-panel" class="viewer panel" v-reveal>
        <div class="viewer-top">
          <div v-if="viewerState.mode !== 'lab'" class="alg-switch" role="group" aria-label="Unified viewer algorithm">
            <button
              v-for="a in LOD_ALGORITHMS"
              :key="a.id"
              type="button"
              class="chip"
              :class="{ 'is-active': activeAlgId === a.id }"
              :aria-pressed="activeAlgId === a.id ? 'true' : 'false'"
              :title="a.label"
              @click="selectAlg(a.id)"
            >
              {{ a.short || a.label }}
            </button>
          </div>
          <span class="mono lod-badge">{{ lodBadge }}</span>
        </div>

        <div class="viewer-body">
          <div class="viewer-stage">
            <div class="media-head">
              <div class="media-tabs" role="tablist" aria-label="Viewer image mode">
                <button
                  v-for="v in viewModes"
                  :key="v.id"
                  type="button"
                  role="tab"
                  class="media-tab mono"
                  :class="{ active: viewerState.mode === v.id }"
                  :aria-selected="viewerState.mode === v.id ? 'true' : 'false'"
                  @click="viewerState.mode = v.id"
                >
                  {{ v.label }}
                </button>
              </div>
              <div v-if="viewerState.mode === 'render' || viewerState.mode === 'anim'" class="material-switch" role="group" aria-label="Viewer material">
                <button
                  v-for="m in materialModes"
                  :key="m.id"
                  type="button"
                  class="material-btn mono"
                  :class="{ active: viewerState.material === m.id }"
                  :aria-pressed="viewerState.material === m.id ? 'true' : 'false'"
                  @click="viewerState.material = m.id"
                >
                  {{ m.label }}
                </button>
              </div>
            </div>

            <div v-if="viewerState.mode === 'lab'" class="lab-switch" role="group" aria-label="Material Lab item">
              <button
                v-for="item in labItems"
                :key="item.id"
                type="button"
                class="chip"
                :class="{ 'is-active': viewerState.lab === item.id }"
                :aria-pressed="viewerState.lab === item.id ? 'true' : 'false'"
                :title="item.note"
                @click="viewerState.lab = item.id"
              >
                <i class="lab-dot" :style="{ background: item.swatch }"></i>{{ item.label }}
              </button>
            </div>

            <div v-if="viewerState.mode === 'anim'" class="lod-image-wrap lod-video-wrap">
              <video
                :key="`anim-${activeAlgId}-${materialKey}`"
                ref="animVideoEl"
                class="lod-image lod-video"
                :src="asset(animationSrc)"
                :poster="asset(animationPoster)"
                :width="animationWidth"
                :height="animationHeight"
                controls
                muted
                loop
                playsinline
                autoplay
                preload="metadata"
                :aria-label="`${selected.label} continuous LOD interpolation MP4 animation in ${materialLabel}`"
                @timeupdate="onAnimTime"
                @loadedmetadata="onAnimTime"
                @seeked="onAnimTime"
                @play="onAnimPlay"
                @pause="onAnimPause"
              ></video>
              <span class="mono image-tag">{{ viewerImageTag }}</span>
              <span class="mono image-cost anim-overlay">{{ animationOverlay }}</span>
            </div>
            <div v-else class="lod-image-wrap" :class="{ 'is-wide': viewerState.mode === 'lab' && labItem.wide }">
              <img
                :src="asset(viewerImageSrc)"
                :alt="`${selected.label} ${viewerState.mode === 'render' && viewerState.material === 'glass' ? 'glass 8+8' : viewerState.mode} view at ${viewerState.mode === 'lodmap' ? 'auto LOD' : `LOD ${displayLod}`}`"
                width="640"
                height="480"
                class="lod-image"
                loading="lazy"
                decoding="async"
              />
              <span class="mono image-tag">{{ viewerImageTag }}</span>
              <span v-if="selectedImageMetric" class="mono image-cost">
                {{ approxMs(selectedImageMetric.renderMs, selectedImageMetric.renderEstimated) }} · compress {{ fixed(current?.compressSec ?? selected.compressSec, 2) }} s · {{ approxFlops(selectedImageMetric.flops) }} est.
              </span>
            </div>
            <p class="media-caption">{{ viewCaption }}</p>

            <template v-if="viewerState.mode === 'anim'">
              <div class="lod-anim-info">
                <div class="anim-meta">
                  <button
                    type="button"
                    class="anim-play-btn mono"
                    :aria-pressed="animPaused ? 'false' : 'true'"
                    @click="toggleAnimPlayback"
                  >{{ animPaused ? '▶ Play loop' : '⏸ Pause loop' }}</button>
                  <span class="mono chip">{{ materialLabel }}</span>
                  <span class="mono chip">MP4 · H.264 · {{ animationWidth }}×{{ animationHeight }} · {{ animationFps }} fps</span>
                  <span class="mono chip">{{ transitionSec.toFixed(2) }} s / LOD transition</span>
                  <span class="mono chip">{{ animationDuration.toFixed(2) }} s clip</span>
                  <span v-if="animationFrames" class="mono chip">{{ animationFrames }} frames · {{ animationVideoKB }} KB</span>
                  <span class="mono chip">{{ singleLod ? 'single LOD · static' : (activeAnimation?.pingPong !== false ? 'ping-pong L0 → Ln → L0' : 'linear field interpolation') }}</span>
                </div>
                <div class="anim-timeline" aria-label="LOD animation timeline">
                  <div class="anim-timeline-head mono">
                    <span>Choose a LOD to pause at that LOD (forward frame)</span>
                    <span>{{ lodAnimState.single ? 'static' : lodAnimState.dir === 'reverse' ? 'reverse ◀' : 'forward ▶' }}</span>
                  </div>
                  <div class="anim-track"><span class="anim-progress" :style="{ width: `${animProgress * 100}%` }"></span></div>
                  <div class="anim-ticks mono">
                    <button
                      v-for="(p, i) in perLod"
                      :key="`anim-l${i}`"
                      type="button"
                      :class="{ active: lodAnimState.lodA === i }"
                      :title="`Pause the loop at LOD ${i}`"
                      @click="seekAnimation(i)"
                    >L{{ i }}</button>
                  </div>
                </div>
                <div class="metric-row">
                  <div class="mini-metric">
                    <span class="mono mm-label">Current time</span>
                    <strong>{{ lodAnimState.t.toFixed(2) }} s</strong>
                  </div>
                  <div class="mini-metric">
                    <span class="mono mm-label">Interpolated field</span>
                    <strong>{{ lodAnimState.single ? 'LOD 0' : `L${lodAnimState.lodA} → L${lodAnimState.lodB} · α ${lodAnimState.alpha.toFixed(2)}` }}</strong>
                  </div>
                  <div class="mini-metric">
                    <span class="mono mm-label">Playback</span>
                    <strong>{{ animPaused ? 'Paused' : (lodAnimState.single ? 'Static' : (lodAnimState.dir === 'reverse' ? 'Reverse ◀' : 'Forward ▶')) }}</strong>
                  </div>
                  <div class="mini-metric">
                    <span class="mono mm-label">Video</span>
                    <strong>{{ animationVideoKB ? `${animationVideoKB} KB` : 'MP4' }}</strong>
                  </div>
                </div>
              </div>
            </template>

            <template v-if="showLodControls">
              <div class="lod-controls">
                <button
                  class="step-btn mono"
                  type="button"
                  :disabled="displayLod === 0"
                  aria-label="Previous LOD"
                  @click="selectLod(displayLod - 1)"
                >−</button>
                <div class="lod-slider-wrap">
                  <input
                    :value="displayLod"
                    class="lod-slider"
                    type="range"
                    min="0"
                    :max="perLod.length - 1"
                    step="1"
                    aria-label="Select LOD level"
                    @input="selectLod(Number($event.target.value))"
                  />
                  <div class="lod-ticks mono">
                    <button
                      v-for="(p, i) in perLod"
                      :key="p.lod"
                      type="button"
                      :class="{ active: displayLod === i }"
                      @click="selectLod(i)"
                    >
                      L{{ i }}
                    </button>
                  </div>
                </div>
                <button
                  class="step-btn mono"
                  type="button"
                  :disabled="displayLod === perLod.length - 1"
                  aria-label="Next LOD"
                  @click="selectLod(displayLod + 1)"
                >+</button>
              </div>

              <div class="lod-bars" aria-label="Surface RMS by LOD">
                <button
                  v-for="(p, i) in perLod"
                  :key="p.lod"
                  type="button"
                  class="lod-bar-row"
                  :class="{ active: displayLod === i }"
                  @click="selectLod(i)"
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
                <div class="mini-metric">
                  <span class="mono mm-label">{{ selectedImageMetric?.renderEstimated ? 'Est. render' : 'Render (ray)' }}</span>
                  <strong>{{ approxMs(selectedImageMetric?.renderMs, selectedImageMetric?.renderEstimated) }}</strong>
                </div>
                <div class="mini-metric">
                  <span class="mono mm-label">Est. FLOPs / frame</span>
                  <strong>{{ approxFlops(selectedImageMetric?.flops) }}</strong>
                </div>
                <div class="mini-metric">
                  <span class="mono mm-label">Compress time</span>
                  <strong>{{ fixed(current?.compressSec ?? selected.compressSec, 2) }} s</strong>
                </div>
                <template v-if="hybridLevel && viewerState.mode === 'render' && viewerState.material === 'basic'">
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
            </template>

            <p v-if="viewerState.mode !== 'lab'" class="viewer-note">
              <strong>{{ activeMeta.subtitle }}.</strong> {{ lodNote }}
            </p>
          </div>

          <aside class="viewer-info" :aria-label="viewerState.mode === 'lab' ? 'Material Lab details' : 'Selected algorithm details'">
            <template v-if="viewerState.mode === 'lab'">
              <div class="inspector-head">
                <span class="family-pill mono" style="--fam: #c58cff"><i></i>Material Lab</span>
                <span class="threshold-pill ok mono"><i class="status-dot"></i>Render-only</span>
              </div>
              <h3 class="algo-title">{{ labItem.label }}</h3>
              <p class="algo-tagline mono">Procedural PBR · Photosphere sky · 640×480 · no asset recompression</p>
              <p class="algo-desc">{{ labItem.note }}</p>
              <div class="metrics-grid lab-metrics">
                <div v-for="f in labFacts" :key="f.label" class="metric">
                  <span class="mono m-label">{{ f.label }}</span>
                  <strong>{{ f.value }}</strong>
                  <small>{{ f.detail }}</small>
                </div>
              </div>
              <div class="note-box">
                <span class="mono note-icon" aria-hidden="true">i</span>
                <p><strong>Render-only by design.</strong> Every edit is render-time GPU state in a persistent 528-byte <span class="mono">RenderSettingsGpu</span> buffer at binding 14; the geometry, octree and <span class="mono">.sdfc</span> asset never change. Switch back to Render, Difference map or LOD map for algorithm metrics.</p>
              </div>
            </template>
            <template v-else>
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
                <span class="mono m-label">LOD animation</span>
                <strong>{{ animationDuration.toFixed(1) }} <small>s {{ materialKey === 'glass' ? 'Glass' : 'Basic' }} MP4</small></strong>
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
            </template>
          </aside>
        </div>

        <p class="viewer-note cost-note">
          <strong>Per-image cost.</strong> Finest-LOD ray times are measured GPU hardware
          timestamps at 640×480; per-LOD basic, difference-map and glass times are measured where
          recorded in <span class="mono">image_metrics.json</span> and otherwise estimated from the
          modelled workload. Glass 8+8 uses material glass, 8 reflection steps, 8 refraction steps,
          photosphere sky and effort 2. Compression time is the measured per-asset build time from
          <span class="mono">sdfc compare</span> and is shared by all images of that algorithm.
          <strong>LOD animation</strong> clips are exported by <span class="mono">sdfc animate</span>
          (480×360, 24 fps, H.264 MP4) for both Basic material and Glass 8+8: continuous field-level
          linear interpolation with one second per adjacent LOD transition, exported as a seamless
          ping-pong loop (L0→Ln→L0) with the video as the default per-material view and clickable LOD
          frames; video sizes and render times are recorded in
          <span class="mono">lod_animation_metrics.json</span>.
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

        <figure class="side-figure side-figure--storyboard panel" v-reveal="200">
          <img
            :src="asset('media/figures/lod_animation_storyboard.webp')"
            alt="Basic material storyboard of continuous LOD interpolation field blends for recursive, adaptive, neural-evolutionary, Lipschitz neural LOD mimic, interpolation-aware Lipschitz neural LOD mimic, neural-evolutionary + NLM, mixed-shape NLM and rabbit-skeleton NLM codecs (with skeleton overlay)"
            width="2378"
            height="2292"
            loading="lazy"
            decoding="async"
          />
          <figcaption class="mono">
            Basic material · continuous L0→Ln→L0 linear field interpolation sampled from the exported ping-pong MP4s · 1 s per transition
          </figcaption>
        </figure>

        <figure class="side-figure side-figure--storyboard panel" v-reveal="240">
          <img
            :src="asset('media/figures/lod_animation_storyboard_glass.webp')"
            alt="Glass 8+8 material storyboard of continuous LOD interpolation field blends for recursive, adaptive, neural-evolutionary, Lipschitz neural LOD mimic, interpolation-aware Lipschitz neural LOD mimic, neural-evolutionary + NLM, mixed-shape NLM and rabbit-skeleton NLM codecs (with skeleton overlay)"
            width="2378"
            height="2292"
            loading="lazy"
            decoding="async"
          />
          <figcaption class="mono">
            Glass 8+8 material · continuous L0→Ln→L0 linear field interpolation sampled from the exported ping-pong MP4s · 1 s per transition
          </figcaption>
        </figure>
      </div>

      <div class="note-box note-box--cyan lod-note" v-reveal>
        <span class="mono note-icon" aria-hidden="true">i</span>
        <p>
          <strong>24 assets · 94 exported LOD levels · 48 LOD animation MP4s · 378 gallery images.</strong>
          Every representation is rendered at every exported LOD in basic neutral, difference-map and
          glass 8+8 modes, alongside automatic LOD maps for all twenty-four codecs and continuous
          L0→Ln→L0 ping-pong MP4 loops for both <strong>Basic material</strong> and
          <strong>Glass 8+8</strong> (24 basic + 24 glass clips). The rabbit-skeleton codec's Basic and Glass videos additionally draw its color-coded 69-joint/68-bone skeleton overlay. The video is the default view for
          each material; six single-LOD codecs show a static LOD 0 clip, while the other eighteen
          expose 2–6 independently validated levels with one second per linear LOD transition and
          clickable LOD frames that pause the loop at each LOD. (For hybrid, surface RMS drops from
          <span class="mono">0.0287</span> at LOD 0 to <span class="mono">0.0015</span> at LOD 4
          across 60,631 residuals, with safe LOD 3↔4 transition blending.) The older standalone
          algorithm inspector has been merged into this viewer panel.
        </p>
      </div>

    </div>
  </section>
</template>

<style scoped>
.viewer {
  padding: 18px;
  display: flex;
  flex-direction: column;
  gap: 16px;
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

.viewer-body {
  display: grid;
  grid-template-columns: minmax(0, 1.08fr) minmax(0, 0.92fr);
  gap: 20px;
  align-items: start;
}

.viewer-stage {
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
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

.lab-switch {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.lab-dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  margin-right: 5px;
  vertical-align: 0;
  border: 1px solid rgba(255, 255, 255, 0.25);
}

.lod-image-wrap.is-wide {
  aspect-ratio: 4 / 1;
}

.lod-image-wrap.is-wide .lod-image {
  object-fit: contain;
  background: #03060d;
}

.lab-metrics small {
  font-size: 9px;
  line-height: 1.35;
  color: var(--muted);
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

.image-cost {
  position: absolute;
  right: 12px;
  bottom: 12px;
  padding: 5px 9px;
  border-radius: 8px;
  background: rgba(4, 8, 17, 0.82);
  border: 1px solid rgba(69, 240, 208, 0.32);
  color: var(--cyan);
  font-size: 10px;
  backdrop-filter: blur(6px);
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

.lod-video-wrap {
  background: #03060d;
}

.lod-video {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: cover;
  background: #03060d;
}

.anim-overlay {
  top: 12px;
  bottom: auto;
  max-width: calc(100% - 230px);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  pointer-events: none;
}

.lod-anim-info {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.anim-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.anim-meta .chip {
  padding: 5px 8px;
  border-radius: 8px;
  border: 1px solid var(--stroke);
  background: rgba(5, 9, 18, 0.55);
  color: var(--muted);
  font-size: 10px;
}

.anim-play-btn {
  padding: 5px 10px;
  border-radius: 8px;
  border: 1px solid rgba(69, 240, 208, 0.38);
  background: rgba(69, 240, 208, 0.1);
  color: var(--cyan);
  font-size: 10px;
  cursor: pointer;
  transition: all 0.16s ease;
}

.anim-play-btn:hover {
  background: rgba(69, 240, 208, 0.18);
  border-color: var(--cyan);
}

.anim-timeline-head {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  font-size: 10px;
  color: var(--faint);
}

.anim-timeline {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.anim-track {
  height: 6px;
  border-radius: 99px;
  overflow: hidden;
  background: rgba(140, 190, 245, 0.12);
}

.anim-progress {
  display: block;
  height: 100%;
  border-radius: 99px;
  background: linear-gradient(90deg, var(--amber), var(--cyan));
  transition: width 0.08s linear;
}

.anim-ticks {
  display: flex;
  justify-content: space-between;
  gap: 6px;
}

.anim-ticks button {
  flex: 1;
  padding: 4px 0;
  border-radius: 6px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--faint);
  font-size: 10.5px;
  cursor: pointer;
}

.anim-ticks button:hover { color: var(--text); }
.anim-ticks button.active {
  color: var(--cyan);
  border-color: rgba(69, 240, 208, 0.3);
  background: rgba(69, 240, 208, 0.07);
}

.media-caption {
  font-size: 12px;
  line-height: 1.5;
  color: var(--faint);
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

.viewer-info {
  padding: 18px;
  border: 1px solid var(--stroke);
  border-radius: 14px;
  background: rgba(5, 9, 18, 0.42);
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-width: 0;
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
  font-size: 13.5px;
  line-height: 1.6;
}

.metrics-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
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
  font-size: 13.5px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  color: #e9f4ff;
}

.metric small {
  font-size: 10px;
  font-weight: 400;
  color: var(--muted);
}

.extra-facts {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 7px 14px;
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
  font-size: 12px;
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

.cost-note {
  margin-top: -4px;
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
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
  margin-top: 18px;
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
  grid-column: 1 / -1;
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

.side-figure--storyboard img {
  aspect-ratio: 2378 / 2292;
  object-fit: contain;
  padding: 0;
  background: #08101d;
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

.lod-note p {
  margin: 0;
}

.lod-note .mono {
  color: var(--cyan);
  font-size: 0.92em;
}

@media (max-width: 1100px) {
  .viewer-body {
    grid-template-columns: 1fr;
  }
  .lod-side {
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
  .metrics-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .extra-facts {
    grid-template-columns: 1fr;
  }
  .lod-side {
    grid-template-columns: 1fr;
  }
  .viewer {
    padding: 14px;
  }
}
</style>
