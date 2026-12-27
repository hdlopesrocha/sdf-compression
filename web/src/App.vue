<script setup>
import { nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import benchmarkData from './data/benchmark.generated.json'
import prototypesData from './data/prototypes.generated.json'
import SiteHeader from './components/SiteHeader.vue'
import HeroSection from './components/HeroSection.vue'
import LodHierarchySection from './components/LodHierarchySection.vue'
import AlgorithmSection from './components/AlgorithmSection.vue'
import ResultsSection from './components/ResultsSection.vue'
import PrototypeResultsSection from './components/PrototypeResultsSection.vue'
import PipelineSection from './components/PipelineSection.vue'
import MaterialLabSection from './components/MaterialLabSection.vue'
import RuntimeSection from './components/RuntimeSection.vue'
import ResourcesSection from './components/ResourcesSection.vue'
import SiteFooter from './components/SiteFooter.vue'

// The benchmark JSON is generated from assets/algorithms/comparison.json by
// scripts/sync-assets.mjs before every dev/build run and bundled at compile time.
const benchmark = ref(benchmarkData)
const prototypes = ref(prototypesData.prototypes ?? [])

let deepLinkTimer = 0

function jumpToHash() {
  const id = window.location.hash.slice(1)
  if (!id) return
  const el = document.getElementById(id)
  if (el) el.scrollIntoView({ behavior: 'instant', block: 'start' })
}

onMounted(() => {
  if (!window.location.hash) return
  // The target exists only after Vue mounts; also opt out of browser scroll
  // restoration so a reload/deep-link lands on the requested section.
  try {
    if ('scrollRestoration' in history) history.scrollRestoration = 'manual'
  } catch {
    /* non-fatal */
  }
  nextTick(jumpToHash)
  requestAnimationFrame(jumpToHash)
  deepLinkTimer = window.setTimeout(jumpToHash, 120)
})

onBeforeUnmount(() => window.clearTimeout(deepLinkTimer))
</script>

<template>
  <div id="top" class="site">
    <div class="site-bg" aria-hidden="true">
      <div class="site-bg__grid"></div>
      <div class="site-bg__glow site-bg__glow--one"></div>
      <div class="site-bg__glow site-bg__glow--two"></div>
      <div class="site-bg__glow site-bg__glow--three"></div>
    </div>

    <SiteHeader />

    <main>
      <HeroSection :benchmark="benchmark" :prototypes="prototypes" />
      <LodHierarchySection :benchmark="benchmark" :prototypes="prototypes" />
      <AlgorithmSection :benchmark="benchmark" :prototypes="prototypes" />
      <ResultsSection :benchmark="benchmark" :prototypes="prototypes" />
      <PrototypeResultsSection :prototypes="prototypes" />
      <PipelineSection />
      <MaterialLabSection />
      <RuntimeSection />
      <ResourcesSection :benchmark="benchmark" :prototypes="prototypes" />
    </main>

    <SiteFooter />
  </div>
</template>

<style scoped>
.site {
  position: relative;
  min-height: 100vh;
  display: flex;
  flex-direction: column;
  isolation: isolate;
}

main {
  flex: 1;
}
</style>
