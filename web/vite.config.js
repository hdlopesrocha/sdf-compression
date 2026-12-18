import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// Relative base: the static build works at a domain root, at
// https://hdlopesrocha.github.io/sdf-compression/ or from any sub-folder.
export default defineConfig({
  base: './',
  plugins: [vue()],
  server: { host: '0.0.0.0', port: 5173 },
  preview: { host: '0.0.0.0', port: 4173 },
  build: {
    target: 'es2022',
    outDir: 'dist',
    assetsInlineLimit: 4096,
    chunkSizeWarningLimit: 700,
  },
})
