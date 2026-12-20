<script setup>
import { selectViewerAlgorithm } from '../state/viewer.js'

function openLab() {
  selectViewerAlgorithm('hybrid', { mode: 'lab', lab: 'glass' })
  const el = document.getElementById('viewer-panel')
  if (!el) return
  const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  window.scrollTo({
    top: el.getBoundingClientRect().top + window.scrollY - 78,
    behavior: reduced ? 'auto' : 'smooth',
  })
}

const facts = [
  { value: '13', label: 'PBR material presets', detail: 'GGX · Smith · Schlick · clearcoat · anisotropy · subsurface' },
  { value: '0–8', label: 'refraction interfaces', detail: 'Fresnel, Snell, TIR, Beer–Lambert absorption' },
  { value: '0–32', label: 'reflection bounces', detail: 'Smooth and transmissive surfaces reflect themselves' },
  { value: '5', label: 'mixer mask modes', detail: 'Uniform, height, slope, curvature and procedural noise' },
  { value: '528 B', label: 'GPU settings buffer', detail: 'Binding 14 · layout verified by static_assert' },
  { value: '0', label: 'asset recompressions', detail: 'Pure render-time state — .sdfc stays untouched' },
]

const notes = [
  {
    tag: 'Refraction · 0–8 steps',
    title: 'Fresnel, Snell & total internal reflection',
    text: 'True clear glass: Fresnel reflection, Snell refraction and bounded interior traversal to the exit surface with oriented normals, TIR and Beer–Lambert absorption. The basic neutral material stays strictly opaque with no sky show-through.',
  },
  {
    tag: 'Material mixer',
    title: 'Two independent layers, five mask types',
    text: 'Blend raw optical parameters and detailed albedo/roughness/bump results by uniform weight or height, slope, curvature and 3D fBm noise masks.',
  },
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
          render-time GPU state: the geometry, octree and .sdfc asset never change. All material
          presets, the photosphere default, refraction and mixer demos now live in the unified
          viewer panel above — select the <strong>Material Lab</strong> tab to browse them
          interactively.
        </p>
      </div>

      <div class="lab-cta panel" v-reveal>
        <div>
          <span class="tag mono">Interactive material lab</span>
          <h3>13 PBR materials · photosphere · refraction &amp; mixer demos</h3>
          <p>
            No static screenshot grid: the unified viewer resolves every material, demo and
            algorithm view in one interactive panel, with details and facts alongside the image.
          </p>
        </div>
        <button type="button" class="btn btn--primary" @click="openLab">
          Open Material Lab in viewer ↑
        </button>
      </div>

      <div class="facts-grid" v-reveal>
        <article v-for="(f, i) in facts" :key="f.label" class="fact panel" v-reveal="i * 55">
          <strong>{{ f.value }}</strong>
          <span class="fact-label">{{ f.label }}</span>
          <p>{{ f.detail }}</p>
        </article>
      </div>

      <div class="lab-notes">
        <article v-for="n in notes" :key="n.tag" class="lab-note-card panel" v-reveal>
          <span class="tag mono">{{ n.tag }}</span>
          <h3>{{ n.title }}</h3>
          <p>{{ n.text }}</p>
        </article>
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
.lab-cta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  padding: 22px 24px;
  margin-bottom: 18px;
  border-color: rgba(197, 140, 255, 0.28);
  background: linear-gradient(135deg, rgba(197, 140, 255, 0.08), rgba(5, 9, 18, 0.55));
}

.lab-cta h3 {
  margin: 8px 0 6px;
  font-size: 21px;
  letter-spacing: -0.02em;
}

.lab-cta p {
  margin: 0;
  color: var(--muted);
  font-size: 13.5px;
  line-height: 1.55;
  max-width: 68ch;
}

.facts-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}

.fact {
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.fact strong {
  font-size: 24px;
  letter-spacing: -0.03em;
  color: #eef6ff;
}

.fact-label {
  font-family: var(--font-mono);
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--cyan);
}

.fact p {
  margin: 2px 0 0;
  font-size: 12px;
  line-height: 1.5;
  color: var(--muted);
}

.lab-notes {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}

.lab-note-card {
  padding: 18px 20px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.lab-note-card h3 {
  font-size: 18px;
  letter-spacing: -0.02em;
}

.lab-note-card p {
  margin: 0;
  font-size: 13px;
  line-height: 1.58;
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

@media (max-width: 900px) {
  .lab-cta {
    flex-direction: column;
    align-items: flex-start;
  }
  .facts-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .lab-notes {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 560px) {
  .facts-grid {
    grid-template-columns: 1fr;
  }
}
</style>
