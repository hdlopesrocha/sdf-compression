<script setup>
import { PAGES_URL, REPO_BLOB, REPO_URL } from '../data/content.js'
</script>

<template>
  <footer class="footer">
    <div class="container footer-inner">
      <div class="footer-brand">
        <span class="mono footer-mark">sdf-compression</span>
        <p class="mono">
          LOD-aware hierarchical signed distance fields · C++20 · Vulkan · GPU compute ·
          {{ new Date().getFullYear() }}
        </p>
      </div>
      <div class="footer-links mono">
        <a :href="REPO_URL" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
        <a :href="`${REPO_BLOB}/docs/report/technical_report.pdf`" target="_blank" rel="noopener noreferrer">Technical report ↗</a>
        <a :href="PAGES_URL">Project site</a>
        <a href="#top">Back to top ↑</a>
      </div>
    </div>
  </footer>
</template>

<style scoped>
.footer {
  border-top: 1px solid var(--stroke);
  background: rgba(4, 7, 15, 0.7);
  padding: 28px 0 34px;
}

.footer-inner {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 22px;
  flex-wrap: wrap;
}

.footer-brand {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.footer-mark {
  font-size: 13px;
  color: var(--cyan);
  font-weight: 600;
}

.footer-brand p {
  font-size: 10.5px;
  color: var(--faint);
}

.footer-links {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 18px;
  font-size: 11px;
  color: var(--muted);
}

.footer-links a {
  transition: color 0.16s;
}

.footer-links a:hover {
  color: var(--cyan);
}
</style>
