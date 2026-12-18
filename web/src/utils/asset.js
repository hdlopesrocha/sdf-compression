// Resolve a public asset relative to Vite's base URL so the static build
// works under any sub-path (GitHub Pages project site, domain root, file://).
export function asset(path) {
  const base = import.meta.env.BASE_URL || './'
  return `${base}${String(path).replace(/^\/+/, '')}`
}
