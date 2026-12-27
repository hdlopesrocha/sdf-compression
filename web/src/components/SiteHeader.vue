<script setup>
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { REPO_URL } from '../data/content.js'

const links = [
  { id: 'overview', label: 'Overview' },
  { id: 'lod', label: 'LOD' },
  { id: 'algorithms', label: 'Algorithms' },
  { id: 'results', label: 'Results' },
  { id: 'prototypes', label: 'Prototypes' },
  { id: 'pipeline', label: 'Pipeline' },
  { id: 'lab', label: 'Lab' },
  { id: 'runtime', label: 'Runtime' },
  { id: 'reports', label: 'Reports' },
]

const active = ref('overview')
const menuOpen = ref(false)
const scrolled = ref(false)
let observer = null
let onScroll = null

function closeMenu() {
  menuOpen.value = false
  document.body.classList.remove('no-scroll')
}

function toggleMenu() {
  menuOpen.value = !menuOpen.value
  document.body.classList.toggle('no-scroll', menuOpen.value)
}

function onKey(e) {
  if (e.key === 'Escape' && menuOpen.value) closeMenu()
}

onMounted(() => {
  const sections = links
    .map((l) => document.getElementById(l.id))
    .filter(Boolean)
  if ('IntersectionObserver' in window) {
    observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) active.value = entry.target.id
        }
      },
      { rootMargin: '-38% 0px -54% 0px', threshold: 0 }
    )
    sections.forEach((s) => observer.observe(s))
  }
  onScroll = () => {
    scrolled.value = window.scrollY > 12
  }
  onScroll()
  window.addEventListener('scroll', onScroll, { passive: true })
  window.addEventListener('keydown', onKey)
})

onBeforeUnmount(() => {
  if (observer) observer.disconnect()
  if (onScroll) window.removeEventListener('scroll', onScroll)
  window.removeEventListener('keydown', onKey)
  document.body.classList.remove('no-scroll')
})
</script>

<template>
  <header class="header" :class="{ 'is-scrolled': scrolled, 'is-open': menuOpen }">
    <div class="container header-inner">
      <a class="brand" href="#top" aria-label="SDF Compression — back to top" @click="closeMenu">
        <span class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 64 64" width="32" height="32">
            <path d="M32 7 54 19v26L32 57 10 45V19Z" fill="none" stroke="currentColor" stroke-width="3" />
            <path d="M32 7v25m0 0L10 19m22 13 22-13M32 32v25m0 0L10 45m22 12 22-12" fill="none" stroke="currentColor" stroke-opacity=".45" stroke-width="1.8" />
            <path d="M32 20c8 0 13 6 13 13 0 6-5 10-13 10" fill="none" stroke="#b6ff5c" stroke-width="3.4" stroke-linecap="round" />
            <circle cx="32" cy="32" r="3.2" fill="#ffbe55" />
          </svg>
        </span>
        <span class="brand-text">
          <strong class="mono">sdf-compression</strong>
          <small class="mono">C++20 · Vulkan · GPU</small>
        </span>
      </a>

      <nav class="nav" aria-label="Section navigation">
        <a
          v-for="link in links"
          :key="link.id"
          :href="`#${link.id}`"
          class="nav-link mono"
          :class="{ active: active === link.id }"
          :aria-current="active === link.id ? 'location' : undefined"
        >
          {{ link.label }}
        </a>
      </nav>

      <div class="header-actions">
        <a class="btn btn--sm header-github" :href="REPO_URL" target="_blank" rel="noopener noreferrer">
          <svg width="15" height="15" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
            <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z" />
          </svg>
          GitHub
        </a>
        <button
          class="menu-btn"
          type="button"
          :aria-expanded="menuOpen ? 'true' : 'false'"
          aria-controls="mobile-nav"
          aria-label="Toggle navigation menu"
          @click="toggleMenu"
        >
          <span></span><span></span><span></span>
        </button>
      </div>
    </div>

    <div id="mobile-nav" class="mobile-nav" :class="{ open: menuOpen }">
      <a
        v-for="link in links"
        :key="link.id"
        :href="`#${link.id}`"
        class="mobile-link mono"
        :class="{ active: active === link.id }"
        @click="closeMenu"
      >
        {{ link.label }}
      </a>
      <a class="btn btn--primary mobile-github" :href="REPO_URL" target="_blank" rel="noopener noreferrer" @click="closeMenu">
        View on GitHub
      </a>
    </div>
  </header>
</template>

<style scoped>
.header {
  position: sticky;
  top: 0;
  z-index: 100;
  background: rgba(4, 7, 15, 0.55);
  border-bottom: 1px solid transparent;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  transition: background 0.25s, border-color 0.25s;
}

.header.is-scrolled,
.header.is-open {
  background: rgba(4, 7, 15, 0.88);
  border-bottom-color: var(--stroke);
}

.header-inner {
  display: flex;
  align-items: center;
  gap: 22px;
  height: 68px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 11px;
  flex: none;
}

.brand-mark {
  display: grid;
  place-items: center;
  width: 38px;
  height: 38px;
  border-radius: 11px;
  border: 1px solid rgba(69, 240, 208, 0.3);
  background: rgba(69, 240, 208, 0.07);
  color: var(--cyan);
}

.brand-text {
  display: flex;
  flex-direction: column;
  line-height: 1.15;
}

.brand-text strong {
  font-size: 13.5px;
  letter-spacing: -0.01em;
}

.brand-text small {
  font-size: 9.5px;
  color: var(--faint);
  letter-spacing: 0.06em;
  text-transform: uppercase;
}

.nav {
  display: flex;
  align-items: center;
  gap: 4px;
  margin-left: auto;
}

.nav-link {
  padding: 8px 10px;
  border-radius: 8px;
  font-size: 12px;
  color: var(--muted);
  transition: color 0.16s, background 0.16s;
}

.nav-link:hover {
  color: var(--text);
  background: rgba(140, 190, 245, 0.07);
}

.nav-link.active {
  color: var(--cyan);
  background: rgba(69, 240, 208, 0.08);
}

.header-actions {
  display: flex;
  align-items: center;
  gap: 10px;
}

.header-github {
  white-space: nowrap;
}

.menu-btn {
  display: none;
  flex-direction: column;
  justify-content: center;
  gap: 5px;
  width: 42px;
  height: 38px;
  padding: 0 10px;
  border-radius: 10px;
  border: 1px solid var(--stroke);
  background: rgba(10, 17, 31, 0.7);
  cursor: pointer;
}

.menu-btn span {
  display: block;
  height: 1.5px;
  background: var(--text);
  border-radius: 2px;
  transition: transform 0.2s, opacity 0.2s;
}

.header.is-open .menu-btn span:nth-child(1) { transform: translateY(6.5px) rotate(45deg); }
.header.is-open .menu-btn span:nth-child(2) { opacity: 0; }
.header.is-open .menu-btn span:nth-child(3) { transform: translateY(-6.5px) rotate(-45deg); }

.mobile-nav {
  display: none;
  flex-direction: column;
  gap: 4px;
  padding: 8px 16px 18px;
  border-top: 1px solid var(--stroke);
  background: rgba(4, 7, 15, 0.97);
}

.mobile-link {
  padding: 12px 10px;
  border-radius: 10px;
  font-size: 13px;
  color: var(--muted);
}

.mobile-link.active {
  color: var(--cyan);
  background: rgba(69, 240, 208, 0.08);
}

.mobile-github {
  margin-top: 10px;
}

@media (max-width: 1020px) {
  .nav {
    display: none;
  }
  .header-actions {
    margin-left: auto;
  }
  .menu-btn {
    display: flex;
  }
  .mobile-nav.open {
    display: flex;
  }
}

@media (max-width: 480px) {
  .header-inner {
    height: 62px;
  }
  .brand-text small {
    display: none;
  }
  .header-github {
    display: none;
  }
}
</style>
