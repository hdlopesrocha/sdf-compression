<script setup>
import { ref } from 'vue'
import { asset } from '../utils/asset.js'
import { MATERIALS } from '../data/content.js'

const activeMaterial = ref('Glass')
const currentMaterial = () => MATERIALS.find((m) => m.name === activeMaterial.value) ?? MATERIALS[0]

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
        <p class="eyebrow eyebrow--violet">04 — Photosphere &amp; Material Lab</p>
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
            :src="asset('media/lab/default_photosphere.webp')"
            alt="Hybrid-compressed bunny rendered in front of a procedural photosphere with the material lab"
            width="640"
            height="480"
            loading="lazy"
            decoding="async"
          />
          <div class="shot-hud mono">
            <span><i class="status-dot"></i>mode 1 · material lab</span>
            <span>--sky photosphere</span>
          </div>
          <figcaption class="mono">
            Default photosphere render — limb darkening, granulation, corona, prominences, stars, nebula and dust lanes in one deterministic sky function.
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

      <div class="gallery">
        <figure class="gallery-item gallery-item--wide panel" v-reveal>
          <img
            :src="asset('media/lab/materials_montage.webp')"
            alt="Montage of the thirteen procedural PBR materials applied to the compressed bunny"
            width="1280"
            height="960"
            loading="lazy"
            decoding="async"
          />
          <figcaption>
            <span class="mono cap-tag">Material library</span>
            <strong>Thirteen world-space procedural materials</strong>
            <p>No UVs, tangents or texture lookups: each preset evaluates an analytic 3D pattern and perturbed shading normal while keeping the geometric SDF normal separate.</p>
          </figcaption>
        </figure>

        <div class="gallery-col">
          <figure class="gallery-item panel" v-reveal="80">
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
          <figure class="gallery-item panel" v-reveal="140">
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
      </div>

      <div class="materials-block" v-reveal>
        <div class="materials-head">
          <div>
            <span class="tag mono">13 presets</span>
            <h3>Pick a material to inspect</h3>
          </div>
          <p class="selected-note mono">
            <i :style="{ background: currentMaterial().swatch }"></i>
            {{ currentMaterial().name }} — {{ currentMaterial().note }}
          </p>
        </div>
        <div class="swatch-grid" role="group" aria-label="Material presets">
          <button
            v-for="m in MATERIALS"
            :key="m.name"
            type="button"
            class="swatch-card"
            :class="{ active: activeMaterial === m.name }"
            :aria-pressed="activeMaterial === m.name ? 'true' : 'false'"
            @click="activeMaterial = m.name"
          >
            <span class="swatch" :style="{ background: m.swatch }"></span>
            <span class="swatch-name">{{ m.name }}</span>
            <span class="swatch-note">{{ m.note }}</span>
          </button>
        </div>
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
  </section>
</template>

<style scoped>
.lab-hero {
  display: grid;
  grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr);
  gap: 18px;
  align-items: stretch;
  margin-bottom: 18px;
}

.hero-shot {
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.hero-shot > img {
  width: 100%;
  flex: 1;
  object-fit: cover;
  aspect-ratio: 4 / 3;
  border-bottom: 1px solid var(--stroke);
  background: #03060d;
}

.hero-shot {
  position: relative;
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

.gallery {
  display: grid;
  grid-template-columns: minmax(0, 1.02fr) minmax(0, 0.98fr);
  gap: 18px;
  margin-bottom: 36px;
}

.gallery-col {
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.gallery-item {
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.gallery-item > img {
  width: 100%;
  height: auto;
  border-bottom: 1px solid var(--stroke);
  background: #03060d;
}

.gallery-item--wide > img {
  flex: 1;
  object-fit: cover;
}

.gallery-item figcaption {
  padding: 14px 16px 16px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.cap-tag {
  font-size: 9.5px;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: var(--cyan);
}

.gallery-item figcaption strong {
  font-size: 15px;
  letter-spacing: -0.01em;
}

.gallery-item figcaption p {
  font-size: 12.5px;
  line-height: 1.52;
  color: var(--muted);
}

.materials-block {
  margin-bottom: 18px;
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

.selected-note {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 11.5px;
  color: var(--muted);
}

.selected-note i {
  width: 12px;
  height: 12px;
  border-radius: 4px;
  border: 1px solid rgba(255, 255, 255, 0.25);
}

.swatch-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
}

.swatch-card {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 5px;
  padding: 11px;
  border-radius: 12px;
  border: 1px solid var(--stroke);
  background: rgba(8, 14, 26, 0.62);
  text-align: left;
  cursor: pointer;
  transition: all 0.16s ease;
}

.swatch-card:hover {
  border-color: var(--stroke-strong);
  transform: translateY(-2px);
}

.swatch-card.active {
  border-color: rgba(163, 146, 255, 0.55);
  background: rgba(163, 146, 255, 0.08);
}

.swatch {
  width: 22px;
  height: 22px;
  border-radius: 7px;
  border: 1px solid rgba(255, 255, 255, 0.24);
  box-shadow: inset 0 0 0 1px rgba(0, 0, 0, 0.25);
}

.swatch-name {
  font-size: 12.5px;
  font-weight: 600;
  color: #e5f0fc;
}

.swatch-note {
  font-size: 10.5px;
  line-height: 1.35;
  color: var(--faint);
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

@media (max-width: 1020px) {
  .lab-hero,
  .gallery {
    grid-template-columns: 1fr;
  }
  .swatch-grid {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}

@media (max-width: 620px) {
  .facts-grid {
    grid-template-columns: 1fr;
  }
  .swatch-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>
