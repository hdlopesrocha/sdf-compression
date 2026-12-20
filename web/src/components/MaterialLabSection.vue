<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { asset } from '../utils/asset.js'
import { MATERIALS } from '../data/content.js'

const activeMaterial = ref('Glass')
const heroMaterial = ref('basic')
const lightboxOpen = ref(false)

const currentMaterial = computed(
  () => MATERIALS.find((m) => m.name === activeMaterial.value) ?? MATERIALS[0]
)
const currentIndex = computed(() => {
  const index = MATERIALS.findIndex((m) => m.name === activeMaterial.value)
  return index < 0 ? 0 : index
})

function openMaterial(name) {
  activeMaterial.value = name
  lightboxOpen.value = true
  if (typeof document !== 'undefined') document.body.style.overflow = 'hidden'
}

function closeLightbox() {
  lightboxOpen.value = false
  if (typeof document !== 'undefined') document.body.style.overflow = ''
}

function stepMaterial(delta) {
  const next = (currentIndex.value + delta + MATERIALS.length) % MATERIALS.length
  activeMaterial.value = MATERIALS[next].name
}

function onKeydown(event) {
  if (!lightboxOpen.value) return
  if (event.key === 'Escape') closeLightbox()
  else if (event.key === 'ArrowRight') stepMaterial(1)
  else if (event.key === 'ArrowLeft') stepMaterial(-1)
}

onMounted(() => window.addEventListener('keydown', onKeydown))
onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKeydown)
  if (typeof document !== 'undefined') document.body.style.overflow = ''
})

const facts = [
  { value: '13', label: 'PBR material presets', detail: 'GGX · Smith · Schlick · clearcoat · anisotropy · subsurface' },
  { value: '0–8', label: 'refraction interfaces', detail: 'Fresnel, Snell, TIR, Beer–Lambert absorption' },
  { value: '0–32', label: 'reflection bounces', detail: 'Smooth and transmissive surfaces reflect themselves' },
  { value: '5', label: 'mixer mask modes', detail: 'Uniform, height, slope, curvature and procedural noise' },
  { value: '528 B', label: 'GPU settings buffer', detail: 'Binding 14 · layout verified by static_assert' },
  { value: '0', label: 'asset recompressions', detail: 'Pure render-time state — .sdfc stays untouched' },
]
</script>

<template>
  <section id="lab" class="section" aria-labelledby="lab-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow eyebrow--violet">05 — Photosphere &amp; Material Lab</p>
        <h2 id="lab-title" class="section-title">Look development for <em>compressed geometry</em></h2>
        <p class="section-lede">
          The Vulkan viewer renders every compressed asset in front of a procedural cosmic
          environment and a library of physically based procedural materials. Every edit is
          render-time GPU state: the geometry, octree and .sdfc asset never change.
        </p>
      </div>

      <div class="lab-hero">
        <figure class="hero-shot panel" v-reveal>
          <img
            :src="asset(heroMaterial === 'glass' ? 'media/algorithms/hybrid_glass.webp' : 'media/lab/default_photosphere.webp')"
            :alt="heroMaterial === 'glass' ? 'Hybrid-compressed bunny rendered with glass material, 8 reflection steps and 8 refraction steps' : 'Hybrid-compressed bunny rendered in front of a procedural photosphere with the material lab'"
            width="640"
            height="480"
            loading="lazy"
            decoding="async"
          />
          <div class="shot-hud mono">
            <span><i class="status-dot"></i>mode 1 · material lab</span>
            <span>{{ heroMaterial === 'glass' ? '--material glass --reflection-steps 8 --refraction-steps 8' : '--sky photosphere' }}</span>
          </div>
          <div class="hero-material-row" role="group" aria-label="Material Lab preview material">
            <button type="button" class="material-btn mono" :class="{ active: heroMaterial === 'basic' }" :aria-pressed="heroMaterial === 'basic' ? 'true' : 'false'" @click="heroMaterial = 'basic'">Basic material</button>
            <button type="button" class="material-btn mono" :class="{ active: heroMaterial === 'glass' }" :aria-pressed="heroMaterial === 'glass' ? 'true' : 'false'" @click="heroMaterial = 'glass'">Glass · 8+8 bounces</button>
          </div>
          <figcaption class="mono">
            {{ heroMaterial === 'glass' ? 'Glass render with 8 reflection bounces and 8 refraction steps — Fresnel, Snell, total internal reflection and Beer–Lambert absorption, rendered without recompressing the asset.' : 'Default photosphere render — limb darkening, granulation, corona, prominences, stars, nebula and dust lanes in one deterministic sky function.' }}
          </figcaption>
        </figure>

        <div class="facts-grid">
          <article v-for="(f, i) in facts" :key="f.label" class="fact panel" v-reveal="i * 55">
            <strong>{{ f.value }}</strong>
            <span class="fact-label">{{ f.label }}</span>
            <p>{{ f.detail }}</p>
          </article>
        </div>
      </div>

      <div class="materials-block" v-reveal>
        <div class="materials-head">
          <div>
            <span class="tag mono">13 preset screenshots</span>
            <h3>Material screenshots — click to enlarge</h3>
          </div>
          <p class="hint mono">Rendered on rabbit.sdfc · Photosphere sky · 640×480</p>
        </div>
        <div class="material-shot-grid">
          <button
            v-for="m in MATERIALS"
            :key="m.name"
            type="button"
            class="material-shot"
            :class="{ active: activeMaterial === m.name }"
            :aria-label="`Open ${m.name} material screenshot`"
            @click="openMaterial(m.name)"
          >
            <span class="ms-image">
              <img
                :src="asset(`media/lab/materials/${m.slug}.webp`)"
                :alt="`Compressed bunny rendered with the ${m.name} procedural material`"
                width="640"
                height="480"
                loading="lazy"
                decoding="async"
              />
              <span class="ms-zoom mono" aria-hidden="true">⤢</span>
            </span>
            <span class="ms-meta">
              <i class="ms-dot" :style="{ background: m.swatch }"></i>
              <span class="ms-name">{{ m.name }}</span>
            </span>
            <span class="ms-note">{{ m.note }}</span>
          </button>
        </div>
      </div>

      <div class="demos-grid">
        <figure class="demo-item panel" v-reveal>
          <img
            :src="asset('media/lab/transmission_demo.webp')"
            alt="Glass refraction comparison showing single-step and multi-step transmission"
            width="960"
            height="240"
            loading="lazy"
            decoding="async"
          />
          <figcaption>
            <span class="mono cap-tag">Refraction · 0–8 steps</span>
            <strong>Fresnel, Snell &amp; total internal reflection</strong>
            <p>Bounded interior traversal to the exit surface with oriented normals, Beer–Lambert coloured absorption and a graceful thin-surface fallback.</p>
          </figcaption>
        </figure>
        <figure class="demo-item panel" v-reveal="80">
          <img
            :src="asset('media/lab/mixer_demo.webp')"
            alt="Two-layer material mixer blending stone and sand with a procedural noise mask"
            width="960"
            height="240"
            loading="lazy"
            decoding="async"
          />
          <figcaption>
            <span class="mono cap-tag">Material mixer</span>
            <strong>Two independent layers, five mask types</strong>
            <p>Blend raw optical parameters and detailed albedo/roughness/bump results by uniform weight or height, slope, curvature and 3D fBm noise masks.</p>
          </figcaption>
        </figure>
      </div>

      <div class="note-box note-box--cyan lab-note" v-reveal>
        <span class="mono note-icon" aria-hidden="true">i</span>
        <p>
          <strong>Render-only by design.</strong> The lab adds one persistent 528-byte
          <span class="mono">RenderSettingsGpu</span> buffer at descriptor binding 14 and reuses
          <span class="mono">evaluateSky()</span> for primary misses, reflection misses,
          transmission lookups and environment specular. Debug modes 2–35 keep their diagnostic
          colours; only normal mode 1 applies materials and sky shading.
        </p>
      </div>
    </div>

    <!-- Material screenshot lightbox -->
    <div
      v-if="lightboxOpen"
      class="lightbox"
      role="dialog"
      aria-modal="true"
      aria-labelledby="material-modal-title"
      @click.self="closeLightbox"
    >
      <div class="lightbox-panel">
        <div class="lightbox-head">
          <span class="mono lb-index">{{ String(currentIndex + 1).padStart(2, '0') }} / {{ MATERIALS.length }}</span>
          <h3 id="material-modal-title">{{ currentMaterial.name }}</h3>
          <button type="button" class="lb-close" aria-label="Close material screenshot" @click="closeLightbox">✕</button>
        </div>
        <div class="lightbox-media">
          <img
            :src="asset(`media/lab/materials/${currentMaterial.slug}.webp`)"
            :alt="`Compressed bunny rendered with the ${currentMaterial.name} procedural material`"
            width="640"
            height="480"
          />
        </div>
        <div class="lb-body">
          <div class="lb-note">
            <span class="mono lb-label">Procedural material screenshot</span>
            <p>{{ currentMaterial.note }} — world-space procedural detail, no UVs or textures.</p>
          </div>
          <div class="lb-nav">
            <button type="button" class="lb-nav-btn mono" aria-label="Previous material" @click="stepMaterial(-1)">← Prev</button>
            <button type="button" class="lb-nav-btn mono" aria-label="Next material" @click="stepMaterial(1)">Next →</button>
          </div>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.lab-hero {
  display: grid;
  grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr);
  gap: 18px;
  align-items: stretch;
  margin-bottom: 38px;
}

.hero-shot {
  overflow: hidden;
  display: flex;
  flex-direction: column;
  position: relative;
}

.hero-shot > img {
  width: 100%;
  flex: 1;
  object-fit: cover;
  aspect-ratio: 4 / 3;
  border-bottom: 1px solid var(--stroke);
  background: #03060d;
}

.shot-hud {
  position: absolute;
  top: 12px;
  left: 12px;
  right: 12px;
  display: flex;
  justify-content: space-between;
  gap: 8px;
  pointer-events: none;
}

.hero-material-row {
  display: flex;
  gap: 4px;
  padding: 8px 10px;
  border-top: 1px solid var(--stroke);
  background: rgba(4, 8, 16, 0.45);
}

.hero-material-row .material-btn {
  padding: 6px 9px;
  border-radius: 7px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--muted);
  font-family: var(--font-mono);
  font-size: 10px;
  cursor: pointer;
  transition: all 0.16s ease;
}

.hero-material-row .material-btn:hover { color: var(--text); }
.hero-material-row .material-btn.active {
  color: var(--cyan);
  border-color: rgba(69, 240, 208, 0.35);
  background: rgba(69, 240, 208, 0.09);
}

.shot-hud span {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 9px;
  border-radius: 8px;
  background: rgba(4, 8, 17, 0.76);
  border: 1px solid rgba(140, 190, 245, 0.22);
  font-size: 9.5px;
  color: #d5e4f6;
  backdrop-filter: blur(8px);
}

.shot-hud .status-dot { color: var(--ok); }

.hero-shot figcaption {
  padding: 11px 15px;
  font-size: 10.5px;
  line-height: 1.55;
  color: var(--faint);
}

.facts-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}

.fact {
  padding: 15px 15px 13px;
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.fact strong {
  font-size: clamp(22px, 2.2vw, 29px);
  line-height: 1.05;
  letter-spacing: -0.03em;
  color: var(--violet);
}

.fact:nth-child(2n) strong { color: var(--cyan); }
.fact:nth-child(3n) strong { color: var(--lime); }

.fact-label {
  font-size: 12.5px;
  font-weight: 600;
  color: #dce8f7;
}

.fact p {
  margin-top: 4px;
  font-size: 11.5px;
  line-height: 1.45;
  color: var(--faint);
}

.materials-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}

.materials-head h3 {
  margin-top: 8px;
  font-size: 22px;
  letter-spacing: -0.02em;
}

.hint {
  font-size: 10.5px;
  color: var(--faint);
}

.materials-block {
  margin-bottom: 34px;
}

.material-shot-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(206px, 1fr));
  gap: 10px;
}

.material-shot {
  display: flex;
  flex-direction: column;
  align-items: stretch;
  gap: 6px;
  padding: 8px;
  border-radius: 13px;
  border: 1px solid var(--stroke);
  background: rgba(8, 14, 26, 0.62);
  cursor: pointer;
  text-align: left;
  color: inherit;
  font: inherit;
  transition: transform 0.18s var(--ease-out), border-color 0.18s, background 0.18s;
}

.material-shot:hover {
  transform: translateY(-3px);
  border-color: rgba(163, 146, 255, 0.52);
  background: rgba(163, 146, 255, 0.055);
}

.material-shot.active {
  border-color: rgba(163, 146, 255, 0.66);
  background: rgba(163, 146, 255, 0.09);
}

.ms-image {
  position: relative;
  display: block;
  aspect-ratio: 4 / 3;
  border-radius: 9px;
  overflow: hidden;
  border: 1px solid rgba(128, 170, 225, 0.12);
  background: #03060d;
}

.ms-image img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transition: transform 0.35s var(--ease-out);
}

.material-shot:hover .ms-image img {
  transform: scale(1.055);
}

.ms-zoom {
  position: absolute;
  right: 7px;
  bottom: 7px;
  padding: 3px 6px;
  border-radius: 6px;
  background: rgba(4, 8, 17, 0.78);
  border: 1px solid rgba(140, 190, 245, 0.26);
  font-size: 10px;
  color: #d8e6f8;
  opacity: 0.88;
}

.ms-meta {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 2px 2px 0;
}

.ms-dot {
  width: 9px;
  height: 9px;
  border-radius: 3px;
  border: 1px solid rgba(255, 255, 255, 0.25);
  flex: none;
}

.ms-name {
  font-size: 12.5px;
  font-weight: 600;
  color: #e8f2ff;
}

.ms-note {
  font-size: 10.5px;
  line-height: 1.35;
  color: var(--faint);
  padding: 0 2px 2px;
}

.demos-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
  margin-bottom: 18px;
}

.demo-item {
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.demo-item > img {
  width: 100%;
  height: auto;
  border-bottom: 1px solid var(--stroke);
  background: #03060d;
}

.demo-item figcaption {
  padding: 13px 15px 15px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.cap-tag {
  font-size: 9.5px;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: var(--cyan);
}

.demo-item figcaption strong {
  font-size: 15px;
  letter-spacing: -0.01em;
}

.demo-item figcaption p {
  font-size: 12.5px;
  line-height: 1.52;
  color: var(--muted);
}

.lab-note {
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

.lab-note p { margin: 0; }
.lab-note .mono { color: var(--cyan); font-size: 0.92em; }

/* ---------- Lightbox ---------- */
.lightbox {
  position: fixed;
  inset: 0;
  z-index: 300;
  display: grid;
  place-items: center;
  padding: 22px;
  background: rgba(2, 5, 12, 0.84);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
}

.lightbox-panel {
  width: min(720px, 100%);
  max-height: calc(100vh - 44px);
  display: flex;
  flex-direction: column;
  overflow: hidden;
  border-radius: var(--radius);
  border: 1px solid var(--stroke-strong);
  background: var(--panel-strong);
  box-shadow: 0 34px 100px rgba(0, 0, 0, 0.68);
}

.lightbox-head {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 13px 16px;
  border-bottom: 1px solid var(--stroke);
  background: rgba(8, 13, 25, 0.8);
}

.lb-index {
  font-size: 10px;
  color: var(--faint);
}

.lightbox-head h3 {
  flex: 1;
  font-size: 19px;
  letter-spacing: -0.02em;
}

.lb-close {
  width: 32px;
  height: 32px;
  display: grid;
  place-items: center;
  border-radius: 9px;
  border: 1px solid var(--stroke);
  background: rgba(10, 17, 31, 0.72);
  color: var(--text);
  font-size: 14px;
  cursor: pointer;
  transition: all 0.16s ease;
}

.lb-close:hover {
  border-color: var(--magenta);
  color: var(--magenta);
}

.lightbox-media {
  background: #03060d;
  display: flex;
  justify-content: center;
  overflow: hidden;
  min-height: 0;
}

.lightbox-media img {
  width: 100%;
  max-height: min(60vh, 520px);
  object-fit: contain;
  background: #03060d;
}

.lb-body {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
  padding: 13px 16px 15px;
  border-top: 1px solid var(--stroke);
}

.lb-note {
  flex: 1;
  min-width: 200px;
}

.lb-label {
  display: block;
  font-size: 9px;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: var(--faint);
  margin-bottom: 4px;
}

.lb-note p {
  font-size: 12.5px;
  line-height: 1.5;
  color: var(--muted);
}

.lb-nav {
  display: flex;
  gap: 7px;
}

.lb-nav-btn {
  padding: 8px 12px;
  border-radius: 9px;
  border: 1px solid var(--stroke);
  background: rgba(8, 14, 26, 0.68);
  color: var(--text);
  font-size: 11px;
  cursor: pointer;
  transition: all 0.16s ease;
}

.lb-nav-btn:hover {
  border-color: rgba(163, 146, 255, 0.55);
  color: #d7ccff;
}

@media (max-width: 1020px) {
  .lab-hero {
    grid-template-columns: 1fr;
  }
  .material-shot-grid {
    grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  }
}

@media (max-width: 640px) {
  .facts-grid,
  .demos-grid {
    grid-template-columns: 1fr;
  }
  .material-shot-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }
  .ms-note {
    display: none;
  }
  .lightbox {
    padding: 12px;
  }
}
</style>
