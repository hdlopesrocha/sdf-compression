<script setup>
import { computed, ref } from 'vue'

const props = defineProps({
  chart: { type: Object, required: true },
  plot: { type: Object, required: true },
  selectedName: { type: String, default: null },
  tag: { type: String, required: true },
  titleLeft: { type: String, required: true },
  titleRight: { type: String, required: true },
  hint: { type: String, required: true },
  xTitle: { type: String, required: true },
  yTitle: { type: String, required: true },
  ariaLabel: { type: String, required: true },
  pointAria: { type: Function, required: true },
  tooltipLines: { type: Function, required: true },
  legend: { type: Object, required: true },
})

const emit = defineEmits(['select'])

const hovered = ref(null)
const selectedPoint = computed(() => props.plot.pointByName[props.selectedName] || null)
const hoverPoint = computed(() =>
  hovered.value ? props.plot.pointByName[hovered.value] || null : null
)

function tooltipBox(p) {
  const w = 206
  const h = 54
  const rawLeft = p.x + 14 + w > props.chart.w - 10 ? p.x - 14 - w : p.x + 14
  const left = Math.max(10, Math.min(props.chart.w - w - 10, rawLeft))
  const top = Math.max(10, Math.min(props.chart.h - props.chart.mb - h, p.y - h / 2))
  return { x: left, y: top, w, h }
}
</script>

<template>
  <div class="frontier panel" v-reveal>
    <div class="frontier-head">
      <div>
        <span class="tag mono">{{ tag }}</span>
        <h3>{{ titleLeft }} <span class="vs">vs</span> {{ titleRight }}</h3>
        <p class="mono hint">{{ hint }}</p>
      </div>
      <div class="legend">
        <span v-for="(fam, key) in legend" :key="key" class="legend-item mono">
          <i :style="{ background: fam.color }"></i>{{ fam.short }}
        </span>
      </div>
    </div>

    <div class="chart-wrap">
      <svg :viewBox="`0 0 ${chart.w} ${chart.h}`" class="chart" role="img" :aria-label="ariaLabel">
        <!-- plot background -->
        <rect
          :x="chart.ml"
          :y="chart.mt"
          :width="chart.w - chart.ml - chart.mr"
          :height="chart.h - chart.mt - chart.mb"
          rx="10"
          fill="rgba(5,9,18,0.65)"
          stroke="rgba(128,170,225,0.14)"
        />

        <!-- vertical grid + x labels -->
        <g v-for="t in plot.xTicks" :key="`x${t.v}`">
          <line :x1="t.x" :x2="t.x" :y1="chart.mt" :y2="chart.h - chart.mb" stroke="rgba(128,170,225,0.11)" stroke-dasharray="3 5" />
          <text :x="t.x" :y="chart.h - chart.mb + 20" text-anchor="middle" class="axis-label">{{ t.label }}</text>
        </g>
        <!-- horizontal grid + y labels -->
        <g v-for="t in plot.yTicks" :key="`y${t.v}`">
          <line :x1="chart.ml" :x2="chart.w - chart.mr" :y1="t.y" :y2="t.y" stroke="rgba(128,170,225,0.11)" stroke-dasharray="3 5" />
          <text :x="chart.ml - 10" :y="t.y + 3.5" text-anchor="end" class="axis-label">{{ t.label }}</text>
        </g>

        <!-- axis titles -->
        <text :x="chart.ml + (chart.w - chart.ml - chart.mr) / 2" :y="chart.h - 8" text-anchor="middle" class="axis-title">{{ xTitle }}</text>
        <text :x="15" :y="chart.mt + (chart.h - chart.mt - chart.mb) / 2" text-anchor="middle" class="axis-title" :transform="`rotate(-90 15 ${chart.mt + (chart.h - chart.mt - chart.mb) / 2})`">{{ yTitle }}</text>

        <!-- selected vertical/horizontal guides -->
        <g v-if="selectedPoint" opacity="0.55">
          <line :x1="selectedPoint.x" :x2="selectedPoint.x" :y1="chart.mt" :y2="chart.h - chart.mb" stroke="#45f0d0" stroke-width="0.8" stroke-dasharray="2 5" />
          <line :x1="chart.ml" :x2="selectedPoint.x" :y1="selectedPoint.y" :y2="selectedPoint.y" stroke="#45f0d0" stroke-width="0.8" stroke-dasharray="2 5" />
        </g>

        <!-- points -->
        <g
          v-for="p in plot.points"
          :key="p.name"
          class="point"
          :class="{ selected: selectedName === p.name, hovered: hovered === p.name }"
          :transform="`translate(${p.x} ${p.y})`"
          tabindex="0"
          role="button"
          :aria-label="pointAria(p)"
          @mouseenter="hovered = p.name"
          @mouseleave="hovered = null"
          @focus="hovered = p.name"
          @blur="hovered = null"
          @click="emit('select', p.name)"
          @keydown.enter.prevent="emit('select', p.name)"
          @keydown.space.prevent="emit('select', p.name)"
        >
          <circle r="16" fill="transparent" />
          <circle v-if="selectedName === p.name" r="12" fill="none" :stroke="p.color" stroke-opacity="0.6" stroke-width="1.4" />
          <circle :r="selectedName === p.name ? 7 : 5.5" :fill="p.color" :fill-opacity="selectedName === p.name ? 1 : 0.82" stroke="#05070f" stroke-width="1.5" />
        </g>

        <!-- label for selected -->
        <g v-if="selectedPoint" class="point-label">
          <text
            :x="selectedPoint.x + 13"
            :y="selectedPoint.y - 9"
            :text-anchor="selectedPoint.x > chart.w - 190 ? 'end' : 'start'"
            :transform="selectedPoint.x > chart.w - 190 ? `translate(${-26} 0)` : undefined"
          >{{ selectedPoint.name }}</text>
        </g>

        <!-- tooltip -->
        <g v-if="hoverPoint" :transform="`translate(${tooltipBox(hoverPoint).x} ${tooltipBox(hoverPoint).y})`" class="tooltip">
          <rect :width="tooltipBox(hoverPoint).w" :height="tooltipBox(hoverPoint).h" rx="9" fill="#08101d" stroke="rgba(140,190,245,0.35)" />
          <text x="12" y="18" class="tt-title">{{ hoverPoint.name }}</text>
          <text
            v-for="(line, idx) in tooltipLines(hoverPoint)"
            :key="idx"
            x="12"
            :y="35 + idx * 13"
            class="tt-line"
          >{{ line }}</text>
        </g>
      </svg>
    </div>
  </div>
</template>

<style scoped>
.frontier {
  padding: 20px 22px 12px;
  margin-bottom: 18px;
}

.frontier-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 18px;
  flex-wrap: wrap;
  margin-bottom: 6px;
}

.frontier-head h3 {
  margin-top: 9px;
  font-size: 20px;
  letter-spacing: -0.02em;
}

.frontier-head .vs {
  color: var(--faint);
  font-weight: 400;
}

.hint {
  margin-top: 5px;
  font-size: 10.5px;
  color: var(--faint);
}

.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 12px;
  max-width: 420px;
  justify-content: flex-end;
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 10.5px;
  color: var(--muted);
}

.legend-item i {
  width: 8px;
  height: 8px;
  border-radius: 50%;
}

.chart-wrap {
  width: 100%;
  overflow: hidden;
}

.chart {
  width: 100%;
  height: auto;
  display: block;
  overflow: visible;
}

.axis-label {
  font-family: var(--font-mono);
  font-size: 10px;
  fill: var(--faint);
}

.axis-title {
  font-family: var(--font-mono);
  font-size: 10px;
  fill: var(--muted);
  letter-spacing: 0.03em;
}

.point {
  cursor: pointer;
  outline: none;
}

.point:hover circle:nth-of-type(2),
.point:focus-visible circle:nth-of-type(2) {
  filter: drop-shadow(0 0 8px currentColor);
}

.point-label text {
  font-family: var(--font-mono);
  font-size: 10.5px;
  fill: var(--cyan);
  font-weight: 600;
}

.tooltip {
  pointer-events: none;
}

.tt-title {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  fill: #eef5ff;
}

.tt-line {
  font-family: var(--font-mono);
  font-size: 9.5px;
  fill: var(--muted);
}

@media (max-width: 720px) {
  .frontier {
    padding: 16px 14px 8px;
  }
  .legend {
    justify-content: flex-start;
  }
}
</style>
