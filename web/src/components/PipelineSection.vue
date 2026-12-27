<script setup>
import { computed, onBeforeUnmount, ref } from 'vue'
import { COMMANDS, PIPELINE_STAGES, PRESETS } from '../data/content.js'
import { copyText } from '../utils/clipboard.js'

const activeId = ref('compress')
const copied = ref('')
let copyTimer = null

const activeCommand = computed(
  () => COMMANDS.find((c) => c.id === activeId.value) ?? COMMANDS[0]
)

const commandText = computed(() => activeCommand.value.lines.join('\n'))

async function copyCommand() {
  const ok = await copyText(commandText.value)
  if (!ok) return
  copied.value = activeId.value
  window.clearTimeout(copyTimer)
  copyTimer = window.setTimeout(() => {
    copied.value = ''
  }, 1800)
}

function selectCommand(id) {
  activeId.value = id
  copied.value = ''
}

onBeforeUnmount(() => window.clearTimeout(copyTimer))
</script>

<template>
  <section id="pipeline" class="section" aria-labelledby="pipeline-title">
    <div class="container">
      <div class="section-head" v-reveal>
        <p class="eyebrow eyebrow--lime">05 — Pipeline &amp; tooling</p>
        <h2 id="pipeline-title" class="section-title">From triangle mesh to <em>GPU-executable SDF</em></h2>
        <p class="section-lede">
          Reference construction, primitive discovery, spectral analysis, validation and runtime
          selection run as Vulkan compute passes; codec payloads are packed into one versioned
          container and evaluated through a single shader runtime.
        </p>
      </div>

      <div class="stages" v-reveal>
        <article v-for="s in PIPELINE_STAGES" :key="s.step" class="stage panel">
          <span class="stage-num mono">{{ s.step }}</span>
          <h3>{{ s.title }}</h3>
          <p>{{ s.text }}</p>
        </article>
      </div>

      <div class="lower-grid">
        <div class="terminal panel" v-reveal>
          <div class="term-tabs" role="tablist" aria-label="Example commands">
            <button
              v-for="c in COMMANDS"
              :key="c.id"
              type="button"
              role="tab"
              class="term-tab mono"
              :class="{ active: activeId === c.id }"
              :aria-selected="activeId === c.id ? 'true' : 'false'"
              @click="selectCommand(c.id)"
            >
              {{ c.label }}
            </button>
          </div>
          <div class="term-body">
            <div class="term-bar">
              <span class="mono term-path">~/sdf-compression</span>
              <button
                type="button"
                class="copy-btn"
                :class="{ 'is-copied': copied === activeId }"
                @click="copyCommand"
              >
                <svg v-if="copied !== activeId" width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="5" y="5" width="8" height="8" rx="1.5" /><path d="M3 11V3.5A1.5 1.5 0 0 1 4.5 2H11" /></svg>
                <svg v-else width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 8.5l3.2 3.2L13 4.5" /></svg>
                {{ copied === activeId ? 'Copied ✓' : 'Copy' }}
              </button>
            </div>
            <pre class="code-block"><span v-for="(line, i) in activeCommand.lines" :key="i" class="cmd-line" :class="{ 'tok-cmd': i === 0 }">{{ line }}</span></pre>
          </div>
          <p class="term-foot">
            Requires Linux, <span class="mono">g++</span> (C++20), <span class="mono">make</span>,
            <span class="mono">glslc</span>, Vulkan loader + headers, GLFW3, zlib and Python 3 + numpy/Pillow
            for the automated suite. ImGui is vendored under <span class="mono">third_party/</span>.
          </p>
        </div>

        <div class="side-stack">
          <article class="callout-card panel" v-reveal="80">
            <span class="tag mono">.sdfc container · v1.6</span>
            <h3>Self-describing and backward compatible</h3>
            <p>
              A 20-byte header with magic, version and CRC32 guards sections:
              <span class="mono">INFO</span>, <span class="mono">EXPR</span>,
              <span class="mono">OCTREE</span>, <span class="mono">BOUNDS</span>,
              <span class="mono">META</span>, <span class="mono">VALID</span>,
              <span class="mono">REFSURF</span>/<span class="mono">REFGRID</span> and
              <span class="mono">FLDD</span>. Format v1.6 adds optional CDEC metadata and evaluator
              types 8–14 (including neural-evolutionary and neural-LOD-mimic FLDD) while loading v1.1–v1.5 assets unchanged.
            </p>
          </article>

          <article class="callout-card panel" v-reveal="150">
            <span class="tag mono">Verification</span>
            <h3>241 checks, 0 failures</h3>
            <p>
              <span class="mono">make test</span> exercises end-to-end compression, asset-only
              validation, CRC corruption, all 48 debug views, LOD selection and transitions,
              continuous L0→Ln field interpolation and MP4 export, overrides, progressive assets,
              every codec, synthetic geometry suites, format compatibility, interactive editor
              smoke tests and the material lab. The 13 prototype experiments are reproduced
              separately by scripts under <span class="mono">tools/report_prototypes/</span>,
              with raw JSON results in <span class="mono">assets/prototypes/</span>.
            </p>
          </article>
        </div>
      </div>

      <div class="presets-head" v-reveal>
        <div>
          <span class="tag mono">Compression presets</span>
          <h3>Quality tiers for the balanced pipeline</h3>
        </div>
        <p class="mono hint">Every CLI option is also a live editor control</p>
      </div>
      <div class="table-wrap" v-reveal>
        <table class="data-table presets-table">
          <thead>
            <tr>
              <th>Preset</th>
              <th class="num">Max primitives</th>
              <th class="num">LODs</th>
              <th class="num">Max depth</th>
              <th class="num">Residual target</th>
              <th class="num">Residual memory</th>
              <th>Half residuals</th>
              <th class="num">Geometry / normal</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="p in PRESETS" :key="p.name" :class="{ 'is-default': p.default }">
              <td>
                <span class="mono preset-name">{{ p.name }}</span>
                <span v-if="p.default" class="default-tag mono">default</span>
              </td>
              <td class="num">{{ p.prims }}</td>
              <td class="num">{{ p.lods }}</td>
              <td class="num">{{ p.depth }}</td>
              <td class="num">{{ p.target }}</td>
              <td class="num">{{ p.memory }}</td>
              <td>{{ p.half }}</td>
              <td class="num">{{ p.thresholds }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>
</template>

<style scoped>
.stages {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 20px;
}

.stage {
  padding: 18px 17px;
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.stage-num {
  font-size: 11px;
  color: var(--cyan);
  letter-spacing: 0.08em;
}

.stage h3 {
  font-size: 15.5px;
  letter-spacing: -0.015em;
}

.stage p {
  font-size: 12.5px;
  line-height: 1.52;
  color: var(--muted);
}

.lower-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.25fr) minmax(0, 0.75fr);
  gap: 16px;
  margin-bottom: 40px;
}

.terminal {
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.term-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  padding: 10px 12px;
  border-bottom: 1px solid var(--stroke);
  background: rgba(8, 13, 25, 0.7);
}

.term-tab {
  padding: 6px 10px;
  border-radius: 8px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--muted);
  font-size: 10.5px;
  cursor: pointer;
  transition: all 0.16s ease;
}

.term-tab:hover { color: var(--text); background: rgba(140, 190, 245, 0.06); }
.term-tab.active {
  color: var(--lime);
  border-color: rgba(182, 255, 92, 0.32);
  background: rgba(182, 255, 92, 0.07);
}

.term-body {
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.term-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.term-path {
  font-size: 10.5px;
  color: var(--faint);
}

.term-body .code-block {
  background: #030710;
  min-height: 112px;
  color: #cfe3f8;
}

.term-body .tok-cmd {
  color: var(--lime);
}

.term-body .cmd-line {
  display: block;
}

.term-foot {
  padding: 0 16px 16px;
  font-size: 11.5px;
  line-height: 1.55;
  color: var(--faint);
}

.term-foot .mono {
  color: var(--muted);
}

.side-stack {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.callout-card {
  padding: 19px 20px;
  display: flex;
  flex-direction: column;
  gap: 9px;
  flex: 1;
}

.callout-card h3 {
  font-size: 18px;
  letter-spacing: -0.02em;
}

.callout-card p {
  font-size: 13px;
  line-height: 1.58;
  color: var(--muted);
}

.callout-card .mono {
  color: #cfe3f8;
  font-size: 0.9em;
}

.presets-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}

.presets-head h3 {
  margin-top: 8px;
  font-size: 22px;
  letter-spacing: -0.02em;
}

.hint {
  font-size: 10.5px;
  color: var(--faint);
}

.preset-name {
  color: var(--text);
}

.default-tag {
  display: inline-flex;
  margin-left: 8px;
  padding: 2px 6px;
  border-radius: 999px;
  border: 1px solid rgba(69, 240, 208, 0.3);
  background: rgba(69, 240, 208, 0.08);
  color: var(--cyan);
  font-size: 8.5px;
  text-transform: uppercase;
  letter-spacing: 0.07em;
}

.presets-table tr.is-default {
  background: rgba(69, 240, 208, 0.045);
}

@media (max-width: 1020px) {
  .stages {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .lower-grid {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 560px) {
  .stages {
    grid-template-columns: 1fr;
  }
}
</style>
