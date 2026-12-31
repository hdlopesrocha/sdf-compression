<script setup>
import { computed } from 'vue'
import { DOC_LINKS, REPO_BLOB, REPO_URL, REPORT_LINKS } from '../data/content.js'
import { kb, integer } from '../utils/format.js'

const props = defineProps({
  benchmark: { type: Object, required: true },
  prototypes: { type: Array, default: () => [] },
})

const source = computed(() => props.benchmark.source ?? 'rabbit.obj')
const gpu = computed(() => props.benchmark.gpu ?? 'AMD Radeon (RADV Rembrandt)')
const gridKB = computed(() => kb(props.benchmark.uncompressedGridBytes))
const meshKB = computed(() => kb(props.benchmark.originalMeshBytes))
const count = computed(() => props.benchmark.algorithms.length)
</script>

<template>
  <section id="reports" class="section" aria-labelledby="reports-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow eyebrow--amber">07 — Reports &amp; resources</p>
        <h2 id="reports-title" class="section-title">Read the <em>full technical story</em></h2>
        <p class="section-lede">
          Every design decision, algorithm derivation, benchmark table and honest limitation is
          written down in one consolidated LaTeX report with complete all-algorithm and all-LOD
          picture galleries, plus Markdown engineering docs and raw JSON measurements in the public
          repository.
        </p>
      </div>

      <div class="reports-grid">
        <a
          v-for="(r, i) in REPORT_LINKS"
          :key="r.file"
          class="report-card panel"
          :href="r.url || `${REPO_BLOB}/${r.file}`"
          target="_blank"
          rel="noopener noreferrer"
          v-reveal="i * 45"
        >
          <div class="report-top">
            <span class="pdf-icon mono" aria-hidden="true">{{ r.file.endsWith('.pdf') ? 'PDF' : 'MD' }}</span>
            <span class="mono report-kind">{{ r.kind }}</span>
            <span class="report-arrow" aria-hidden="true">↗</span>
          </div>
          <h3>{{ r.title }}</h3>
          <p>{{ r.desc }}</p>
        </a>
      </div>

      <div class="resources-lower">
        <div class="docs-card panel" v-reveal>
          <span class="tag mono">Engineering documentation</span>
          <h3>Markdown docs &amp; data</h3>
          <div class="doc-links">
            <a
              v-for="d in DOC_LINKS"
              :key="d.file"
              class="doc-pill mono"
              :href="`${REPO_BLOB}/${d.file}`"
              target="_blank"
              rel="noopener noreferrer"
            >
              {{ d.label }} <span aria-hidden="true">↗</span>
            </a>
          </div>
        </div>

        <div class="method-card panel" v-reveal="80">
          <span class="tag mono">Methodology</span>
          <h3>How the numbers were measured</h3>
          <dl class="method-list">
            <div><dt class="mono">GPU</dt><dd>{{ gpu }}</dd></div>
            <div><dt class="mono">Source mesh</dt><dd>{{ source }} · {{ meshKB }} KB OBJ</dd></div>
            <div><dt class="mono">Reference grid</dt><dd>128³ FP32 · {{ gridKB }} KB uncompressed</dd></div>
            <div><dt class="mono">Validation</dt><dd>12,000 area-weighted surface samples</dd></div>
            <div><dt class="mono">Render bench</dt><dd>640×480, camera distance 2.2, primary rays, finest LOD</dd></div>
            <div><dt class="mono">LOD animation</dt><dd>480×360 · 24 fps · H.264 ping-pong MP4 · Basic + Glass 8+8 · 1 s linear field blend per transition</dd></div>
            <div><dt class="mono">Codecs compared</dt><dd>{{ count }} including the uncompressed baseline</dd></div>
            <div><dt class="mono">Research prototypes</dt><dd>{{ prototypes.length }} follow-on algorithms · compact comparisons on this page, investigation in the paper and raw JSON</dd></div>
          </dl>
        </div>
      </div>

      <div class="note-box limitations-note" v-reveal>
        <span class="mono note-icon" aria-hidden="true">!</span>
        <p>
          <strong>Limitations are reported, not hidden.</strong> Conservative bounds for
          recursive, self-optimizing, symbol-dictionary, adaptive and neural-evolutionary assets are valid but
          intentionally loose; analytical CSG alone fails measured thresholds; symbol compression
          trades ray-march speed for the smallest accurate multi-LOD payload; alternative field
          codecs are built CPU-side from the GPU reference grid, while BVH/SDF construction,
          hybrid compression, validation, LOD and rendering stay on the GPU. Timings vary under
          shared-machine load. Full caveats live in
          <a class="inline-link mono" :href="`${REPO_BLOB}/docs/ALGORITHMS.md`" target="_blank" rel="noopener noreferrer">docs/ALGORITHMS.md</a>.
        </p>
      </div>

      <div class="cta-band panel" v-reveal>
        <div>
          <span class="eyebrow">Public repository · deterministic benchmarks · reproducible build</span>
          <h3>Build it, compress the bunny, inspect every region.</h3>
          <p>
            Source, .sdfc assets, benchmark JSON, figures and the consolidated LaTeX report are all in the
            repository. <span class="mono">make -j6 &amp;&amp; make test</span> builds the CLI,
            shaders and editor, then runs the automated suite (1581 checks in the current full run, including Adaptive 2.0 calibration/fallback, regional Pareto/global beam, page packing, dictionary and legacy-v1 compatibility checks, Prompt 05 certification checks, Prompt 06 structural grammar/dictionary/residual/LOD checks, Prompt 07 multi-resolution aircraft/scale-space/cross-scale/anisotropic/serialization checks, Prompt 08 evolutionary/neural/transfer/multifidelity/serialization checks, Prompt 09 compiler checks, Prompt 12 universal-geometry checks, Prompt 13 universal-geometry-compiler contract/conversion/IR/boundary/serialization/Vulkan checks, Prompt 14 information-theory entropy/MDL/lower-bound/adaptive/GPU checks, Prompt 15 procedural-geometry grammar/discovery/e-graph/library/Vulkan/selection checks, Prompt 16 geometry-evolution typed-contract/serialization/multiobjective/novelty/QD/transfer/hypothesis/CEGIS/composition/promotion-gate/library/Vulkan checks, matched-cost GPU rendering protocol/measurement/quality/RADV/WebP/report/prototype checks, XDF paged-runtime checks, continuous LOD interpolation, MP4 export, normal-aware, Lipschitz-constrained, interpolation-aware, evolutionary all-NLM, mixed-shape NLM and rabbit-skeleton NLM neural-LOD-mimic, skeleton-overlay render/video and glass-render checks); the standalone trainer adds 54
            Python tests covering legacy, EHSC, advanced hybrid optimization and Neural LOD Mimic training (including the normal-aware, Lipschitz-constrained, interpolation-aware, evolutionary all-NLM, mixed-shape NLM and rabbit-skeleton NLM modes), solid-volume/surface fitting, sign regression and multi-generation improvement checks.
          </p>
        </div>
        <div class="cta-actions">
          <a class="btn btn--primary" :href="REPO_URL" target="_blank" rel="noopener noreferrer">
            <svg width="15" height="15" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
              <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z" />
            </svg>
            hdlopesrocha/sdf-compression
          </a>
          <a class="btn" :href="`${REPO_BLOB}/README.md`" target="_blank" rel="noopener noreferrer">
            Read the README
          </a>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.reports-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 18px;
}

.report-card {
  padding: 18px 18px 17px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  transition: transform 0.18s var(--ease-out), border-color 0.18s, background 0.18s;
}

.report-card:hover {
  transform: translateY(-3px);
  border-color: rgba(255, 190, 85, 0.42);
  background: rgba(255, 190, 85, 0.045);
}

.report-top {
  display: flex;
  align-items: center;
  gap: 8px;
}

.pdf-icon {
  display: inline-flex;
  padding: 3px 6px;
  border-radius: 6px;
  border: 1px solid rgba(255, 122, 138, 0.35);
  background: rgba(255, 122, 138, 0.09);
  color: #ff9ba8;
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.06em;
}

.report-kind {
  font-size: 9.5px;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--faint);
}

.report-arrow {
  margin-left: auto;
  color: var(--faint);
  font-size: 14px;
  transition: color 0.16s, transform 0.16s;
}

.report-card:hover .report-arrow {
  color: var(--amber);
  transform: translate(2px, -2px);
}

.report-card h3 {
  font-size: 17px;
  letter-spacing: -0.015em;
}

.report-card p {
  font-size: 12.5px;
  line-height: 1.52;
  color: var(--muted);
}

.resources-lower {
  display: grid;
  grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr);
  gap: 16px;
  margin-bottom: 18px;
}

.docs-card,
.method-card {
  padding: 20px 20px;
}

.docs-card h3,
.method-card h3 {
  margin-top: 8px;
  font-size: 20px;
  letter-spacing: -0.02em;
}

.doc-links {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-top: 14px;
}

.doc-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 7px 11px;
  border-radius: 9px;
  border: 1px solid var(--stroke);
  background: rgba(5, 9, 18, 0.5);
  color: var(--muted);
  font-size: 11px;
  transition: all 0.16s ease;
}

.doc-pill:hover {
  color: var(--text);
  border-color: rgba(69, 240, 208, 0.4);
  background: rgba(69, 240, 208, 0.06);
}

.doc-pill span { color: var(--faint); font-size: 10px; }

.method-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin: 14px 0 0;
}

.method-list > div {
  display: grid;
  grid-template-columns: 112px 1fr;
  gap: 10px;
  padding-bottom: 8px;
  border-bottom: 1px solid rgba(128, 170, 225, 0.08);
}

.method-list > div:last-child {
  border-bottom: 0;
  padding-bottom: 0;
}

.method-list dt {
  font-size: 9.5px;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--faint);
  margin: 0;
}

.method-list dd {
  margin: 0;
  font-size: 12.5px;
  color: #cfdcee;
  line-height: 1.45;
}

.limitations-note {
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

.limitations-note p { margin: 0; }
.limitations-note .mono { color: var(--amber); }
.inline-link {
  color: var(--cyan);
  text-decoration: underline;
  text-underline-offset: 3px;
}

.cta-band {
  margin-top: 30px;
  padding: 30px 30px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 26px;
  flex-wrap: wrap;
  background:
    radial-gradient(600px 240px at 90% 20%, rgba(69, 240, 208, 0.12), transparent 70%),
    radial-gradient(480px 220px at 10% 90%, rgba(163, 146, 255, 0.1), transparent 70%),
    var(--panel-strong);
}

.cta-band h3 {
  margin-top: 11px;
  font-size: clamp(22px, 2.7vw, 32px);
  letter-spacing: -0.03em;
  line-height: 1.1;
}

.cta-band p {
  margin-top: 10px;
  max-width: 62ch;
  font-size: 13.5px;
  line-height: 1.58;
  color: var(--muted);
}

.cta-band p .mono {
  color: var(--lime);
}

.cta-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

@media (max-width: 1020px) {
  .reports-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .resources-lower {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 640px) {
  .reports-grid {
    grid-template-columns: 1fr;
  }
  .method-list > div {
    grid-template-columns: 1fr;
    gap: 2px;
  }
  .cta-band {
    padding: 24px 20px;
  }
}
</style>
