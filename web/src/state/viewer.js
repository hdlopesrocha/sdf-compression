import { reactive } from 'vue'

// Shared between the unified viewer (section 01) and the algorithm benchmark
// gallery/table (section 02) so selecting an algorithm, LOD, view mode or
// material anywhere updates the single viewer panel.
export const viewerState = reactive({
  algorithm: 'hybrid',
  lod: 4,
  mode: 'render', // render | diff | lodmap
  material: 'basic', // basic | glass
  lab: 'photosphere', // Material Lab item id
})

export function selectViewerAlgorithm(name, patch = {}) {
  viewerState.algorithm = name
  if (patch.mode) viewerState.mode = patch.mode
  if (patch.material) viewerState.material = patch.material
  if (patch.lab) viewerState.lab = patch.lab
  if (Number.isInteger(patch.lod)) viewerState.lod = patch.lod
}
