<script setup>
import { asset } from '../utils/asset.js'
import { DEBUG_MODES, OPERATION_CONFIGS } from '../data/content.js'

const cards = [
  {
    tag: 'LOD selection',
    title: 'Screen-space error, hysteresis & overrides',
    text:
      'lod_select.comp computes err × viewportHeight / (2·distance·tan(fov/2)), selects the lowest satisfying LOD, and supports orthographic projection, distance fallback, min/max clamps, manual global LOD, per-node overrides along ancestor paths, temporal cross-fades and continuous L0→Ln field interpolation (one second per transition; render via --lod-time or export MP4s with sdfc animate).',
    tone: 'cyan',
  },
  {
    tag: 'Evaluation budgets',
    title: 'Different effort for different queries',
    text:
      'Primary, secondary, reflection, refraction, shadow, collision and physics queries each carry their own residual-term limit, precision mode, step scale, max steps, epsilon, sampling effort and near-hit full-quality fallback.',
    tone: 'lime',
  },
  {
    tag: 'A/B comparison',
    title: 'Two runtimes, one synchronized camera',
    text:
      'Load any compressed asset into viewport A and B, swap them, and choose Single A, Split A|B or Wipe A↔B with a live slider. “Run all & compare side-by-side” recompresses every representation from the current input and renders both every frame.',
    tone: 'amber',
  },
  {
    tag: 'Per-region inspection',
    title: 'Click the surface, inspect the model',
    text:
      'Picking exposes leaf LOD, per-LOD bounds and RMS, memory, eval cost, gradient/curvature stats, residual corners, and codec-specific model descriptors, transforms, quantization steps, certified vs empirical bounds and candidate/Pareto counts.',
    tone: 'magenta',
  },
]

const shaders = [
  { name: 'lod_select.comp', role: 'Screen-space LOD + hysteresis + overrides' },
  { name: 'lod_activate.comp', role: 'Per-node residual activation weights' },
  { name: 'raymarch.comp', role: 'Sphere tracing, FLDD dispatch, shading, picking' },
  { name: 'field_query.comp', role: 'Collision & physics SDF / sign queries' },
]
</script>

<template>
  <section id="runtime" class="section" aria-labelledby="runtime-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow eyebrow--magenta">06 — Runtime &amp; editor</p>
        <h2 id="runtime-title" class="section-title">Per-region LOD, <em>ray-marched on the GPU</em></h2>
        <p class="section-lede">
          One shared evaluator renders every codec without reconstructing the mesh. The interactive
          GLFW + Vulkan + ImGui editor exposes the full compression and evaluation state, live
          statistics, algorithm comparison and 48 debug views.
        </p>
      </div>

      <div class="runtime-top">
        <figure class="gui-figure panel" v-reveal>
          <img
            :src="asset('media/figures/gui_comparison.webp')"
            alt="Interactive Vulkan editor showing two compressed algorithms side by side with live statistics"
            width="1440"
            height="860"
            loading="lazy"
            decoding="async"
          />
          <figcaption class="mono">
            Real-time split-view comparison: synchronized camera, runtime settings and material lab across two compressed runtimes.
          </figcaption>
        </figure>

        <div class="shader-column">
          <div class="shader-card panel" v-reveal="80">
            <span class="tag mono">Compute shaders</span>
            <h3>Runtime evaluator</h3>
            <ul class="shader-list">
              <li v-for="s in shaders" :key="s.name">
                <span class="mono shader-name">{{ s.name }}</span>
                <span class="shader-role">{{ s.role }}</span>
              </li>
            </ul>
          </div>
          <div class="equation-card panel mono" v-reveal="140">
            <span class="eq-label">screen-space projection error</span>
            <p class="equation">err · H / (2 · d · tan(fov / 2))</p>
            <span class="eq-sub">orthographic: err · H / orthoHeight</span>
          </div>
        </div>
      </div>

      <div class="cards-grid">
        <article
          v-for="(c, i) in cards"
          :key="c.tag"
          class="runtime-card panel"
          :class="`tone-${c.tone}`"
          v-reveal="i * 70"
        >
          <span class="tag mono">{{ c.tag }}</span>
          <h3>{{ c.title }}</h3>
          <p>{{ c.text }}</p>
        </article>
      </div>

      <div class="config-block">
        <div class="config-head" v-reveal>
          <div>
            <span class="tag mono">Operation configs</span>
            <h3>Independent evaluation LOD defaults</h3>
          </div>
          <p class="mono hint">Same geometric LOD, different evaluation budgets per query</p>
        </div>
        <div class="table-wrap" v-reveal>
          <table class="data-table ops-table">
            <thead>
              <tr>
                <th>Operation</th>
                <th class="num">Residual terms</th>
                <th>Precision</th>
                <th class="num">Step scale</th>
                <th class="num">Max steps</th>
                <th class="num">Epsilon</th>
                <th class="num">Sampling effort</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="op in OPERATION_CONFIGS" :key="op.op">
                <td><span class="op-name">{{ op.op }}</span></td>
                <td class="num">{{ op.terms }}</td>
                <td><span class="mono">{{ op.precision }}</span></td>
                <td class="num">{{ op.stepScale.toFixed(2) }}</td>
                <td class="num">{{ op.maxSteps }}</td>
                <td class="num">{{ op.epsilon.toFixed(5) }}</td>
                <td class="num">{{ op.effort }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="debug-block">
        <div class="debug-head" v-reveal>
          <div>
            <span class="tag mono">Debug visualization</span>
            <h3>48 diagnostic modes, shared by every codec</h3>
            <p>
              Per-region error, LOD cuts, fallback flags, representation families, candidate and
              Pareto counts, symbol reuse, neural family/dictionary/error diagnostics, quantization error, certified vs empirical bounds and
              active refinement level — all rendered by the same runtime shader.
            </p>
          </div>
          <span class="debug-count mono">01 → 48</span>
        </div>
        <ol class="debug-grid" v-reveal>
          <li v-for="(mode, i) in DEBUG_MODES" :key="mode" class="debug-item">
            <span class="mono dbg-num">{{ String(i + 1).padStart(2, '0') }}</span>
            <span class="dbg-name">{{ mode }}</span>
          </li>
        </ol>
      </div>

      <div class="note-box editor-note" v-reveal>
        <span class="mono note-icon" aria-hidden="true">⌘</span>
        <p>
          <strong>Editor workflow.</strong> Compress &amp; load, inspect a picked region, lock or
          compare region LODs, play the continuous L0→Ln interpolation timeline (L0→L1 in the first
          second, L1→L2 in the second, …), adjust compression or evaluation controls, then save the
          asset — or sweep the full parameter space live in <span class="mono">Single / Split / Wipe</span>
          comparison without restarting the viewer.
        </p>
      </div>
    </div>
  </section>
</template>

<style scoped>
.runtime-top {
  display: grid;
  grid-template-columns: minmax(0, 1.18fr) minmax(0, 0.82fr);
  gap: 18px;
  margin-bottom: 18px;
  align-items: stretch;
}

.gui-figure {
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.gui-figure img {
  width: 100%;
  flex: 1;
  min-height: 0;
  object-fit: contain;
  border-bottom: 1px solid var(--stroke);
  background: #050912;
}

.gui-figure figcaption {
  padding: 11px 15px;
  font-size: 10.5px;
  line-height: 1.5;
  color: var(--faint);
}

.shader-column {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.shader-card {
  padding: 18px 18px;
  flex: 1;
}

.shader-card h3 {
  margin-top: 8px;
  font-size: 19px;
  letter-spacing: -0.02em;
}

.shader-list {
  display: flex;
  flex-direction: column;
  gap: 9px;
  margin-top: 13px;
}

.shader-list li {
  display: flex;
  flex-direction: column;
  gap: 1px;
  padding-bottom: 9px;
  border-bottom: 1px solid rgba(128, 170, 225, 0.08);
}

.shader-list li:last-child {
  border-bottom: 0;
  padding-bottom: 0;
}

.shader-name {
  font-size: 11.5px;
  color: var(--cyan);
}

.shader-role {
  font-size: 12px;
  color: var(--muted);
}

.equation-card {
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
  gap: 5px;
  background: linear-gradient(135deg, rgba(69, 240, 208, 0.07), rgba(10, 17, 31, 0.75));
}

.eq-label {
  font-size: 9px;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: var(--faint);
}

.equation {
  font-size: 15px;
  color: #e8f5ff;
}

.eq-sub {
  font-size: 10px;
  color: var(--faint);
}

.cards-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 38px;
}

.runtime-card {
  padding: 17px 17px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.runtime-card h3 {
  font-size: 16px;
  line-height: 1.25;
  letter-spacing: -0.015em;
}

.runtime-card p {
  font-size: 12.5px;
  line-height: 1.55;
  color: var(--muted);
}

.runtime-card.tone-cyan .tag { color: var(--cyan); border-color: rgba(69, 240, 208, 0.3); }
.runtime-card.tone-lime .tag { color: var(--lime); border-color: rgba(182, 255, 92, 0.3); }
.runtime-card.tone-amber .tag { color: var(--amber); border-color: rgba(255, 190, 85, 0.3); }
.runtime-card.tone-magenta .tag { color: var(--magenta); border-color: rgba(255, 110, 169, 0.3); }

.config-block {
  margin-bottom: 38px;
}

.config-head,
.debug-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}

.config-head h3,
.debug-head h3 {
  margin-top: 8px;
  font-size: 22px;
  letter-spacing: -0.02em;
}

.hint {
  font-size: 10.5px;
  color: var(--faint);
}

.op-name {
  font-weight: 600;
  color: var(--text);
}

.debug-head p {
  margin-top: 7px;
  max-width: 72ch;
  font-size: 13.5px;
  color: var(--muted);
}

.debug-count {
  font-size: 11px;
  color: var(--magenta);
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid rgba(255, 110, 169, 0.3);
  background: rgba(255, 110, 169, 0.07);
  white-space: nowrap;
}

.debug-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 6px;
}

.debug-item {
  display: flex;
  align-items: baseline;
  gap: 8px;
  padding: 8px 10px;
  border-radius: 9px;
  border: 1px solid var(--stroke);
  background: rgba(8, 14, 26, 0.52);
  transition: border-color 0.16s, background 0.16s;
}

.debug-item:hover {
  border-color: rgba(255, 110, 169, 0.32);
  background: rgba(255, 110, 169, 0.055);
}

.dbg-num {
  font-size: 9.5px;
  color: var(--magenta);
  flex: none;
}

.dbg-name {
  font-size: 11.5px;
  line-height: 1.35;
  color: #c8d6e9;
}

.editor-note {
  margin-top: 22px;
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

.editor-note p { margin: 0; }
.editor-note .mono { color: var(--amber); }

@media (max-width: 1060px) {
  .runtime-top {
    grid-template-columns: 1fr;
  }
  .shader-column {
    display: grid;
    grid-template-columns: 1fr 1fr;
  }
  .cards-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .debug-grid {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}

@media (max-width: 640px) {
  .shader-column {
    display: flex;
  }
  .cards-grid {
    grid-template-columns: 1fr;
  }
  .debug-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>
