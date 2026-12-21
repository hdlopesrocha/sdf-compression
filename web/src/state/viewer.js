import { reactive } from 'vue'

export const DEFAULT_VIEWER_LOD = 4

// Shared between the unified viewer (section 01) and the algorithm benchmark
// gallery/table (section 02) so selecting an algorithm, LOD, view mode or
// material anywhere updates the single viewer panel. Each algorithm keeps its
// own selected LOD so switching back and forth preserves the comparison level.
export const viewerState = reactive({
  algorithm: 'hybrid',
  lod: DEFAULT_VIEWER_LOD,
  lodByAlgorithm: { hybrid: DEFAULT_VIEWER_LOD },
  mode: 'anim', // anim (default video) | render | diff | lodmap | lab
  material: 'basic', // basic | glass
  lab: 'photosphere', // Material Lab item id
})

export function setViewerLod(lod) {
  if (!Number.isInteger(lod)) return
  viewerState.lod = lod
  viewerState.lodByAlgorithm[viewerState.algorithm] = lod
}

export function selectViewerAlgorithm(name, patch = {}) {
  if (!name) return
  viewerState.algorithm = name
  if (patch.mode) viewerState.mode = patch.mode
  if (patch.material) viewerState.material = patch.material
  if (patch.lab) viewerState.lab = patch.lab
  if (Number.isInteger(patch.lod)) {
    setViewerLod(patch.lod)
  } else {
    const saved = viewerState.lodByAlgorithm[name]
    viewerState.lod = Number.isInteger(saved) ? saved : DEFAULT_VIEWER_LOD
  }
}
