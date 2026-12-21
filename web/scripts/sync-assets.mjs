// Copies the web-optimised media into web/public/media and generates the
// typed benchmark dataset imported by the Vue app.
//
// Source media: docs/web/media/*.webp (regenerate with
//   python3 scripts/optimize_web_images.py)
// Source metrics: assets/algorithms/comparison.json (written by `sdfc compare`)
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const here = path.dirname(fileURLToPath(import.meta.url))
const webRoot = path.resolve(here, '..')
const repoRoot = path.resolve(webRoot, '..')

const mediaSrc = path.join(repoRoot, 'docs', 'web', 'media')
const mediaDst = path.join(webRoot, 'public', 'media')
const benchmarkSrc = path.join(repoRoot, 'assets', 'algorithms', 'comparison.json')
const imageMetricsSrc = path.join(repoRoot, 'assets', 'algorithms', 'image_metrics.json')
const animationMetricsSrc = path.join(repoRoot, 'assets', 'algorithms', 'lod_animation_metrics.json')
const benchmarkDst = path.join(webRoot, 'src', 'data', 'benchmark.generated.json')

if (!fs.existsSync(mediaSrc)) {
  throw new Error(
    `Missing optimised media in ${mediaSrc}. Run: python3 scripts/optimize_web_images.py`
  )
}
if (!fs.existsSync(benchmarkSrc)) {
  throw new Error(`Missing benchmark data in ${benchmarkSrc}`)
}

fs.rmSync(mediaDst, { recursive: true, force: true })
fs.mkdirSync(mediaDst, { recursive: true })

let imageCount = 0
let videoCount = 0
function copyTree(srcDir, dstDir) {
  fs.mkdirSync(dstDir, { recursive: true })
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    const src = path.join(srcDir, entry.name)
    const dst = path.join(dstDir, entry.name)
    if (entry.isDirectory()) {
      copyTree(src, dst)
    } else if (entry.name.endsWith('.webp')) {
      fs.copyFileSync(src, dst)
      imageCount++
    } else if (entry.name.endsWith('.mp4')) {
      fs.copyFileSync(src, dst)
      videoCount++
    }
  }
}
copyTree(mediaSrc, mediaDst)

const benchmark = JSON.parse(fs.readFileSync(benchmarkSrc, 'utf8'))
if (!Array.isArray(benchmark.algorithms) || benchmark.algorithms.length === 0) {
  throw new Error('comparison.json does not contain an algorithms list')
}

// Merge per-image render-time and estimated-FLOPs metrics derived from
// comparison.json by scripts/generate_image_metrics.py.
if (fs.existsSync(imageMetricsSrc)) {
  const metrics = JSON.parse(fs.readFileSync(imageMetricsSrc, 'utf8'))
  benchmark.costModel = metrics.model
  for (const alg of benchmark.algorithms) {
    const m = metrics.algorithms?.[alg.name]
    if (!m) continue
    alg.flopsEst = m.finest.flops
    alg.renderMsEst = m.finest.renderMs
    alg.imageMetrics = m.images
    for (const p of alg.perLod ?? []) {
      const lm = m.lods?.find((x) => x.lod === p.lod)
      if (!lm) continue
      p.renderMs = lm.renderMs
      p.renderEstimated = lm.renderEstimated
      p.compressSec = lm.compressSec
      p.flops = lm.flops
      p.flopsEstimated = lm.flopsEstimated
      if (lm.diff) p.diff = lm.diff
      if (lm.glass) p.glass = lm.glass
    }
  }
} else {
  console.warn(`Missing ${imageMetricsSrc}; run python3 scripts/generate_image_metrics.py`)
}

// Merge continuous LOD animation MP4 metadata (scripts/render_lod_animations.py).
if (fs.existsSync(animationMetricsSrc)) {
  const animation = JSON.parse(fs.readFileSync(animationMetricsSrc, 'utf8'))
  benchmark.lodAnimation = animation
  for (const alg of benchmark.algorithms) {
    const entry = animation.algorithms?.[alg.name]
    if (!entry) continue
    alg.animation = entry
  }
} else {
  console.warn(`Missing ${animationMetricsSrc}; run python3 scripts/render_lod_animations.py`)
}

fs.mkdirSync(path.dirname(benchmarkDst), { recursive: true })
fs.writeFileSync(benchmarkDst, JSON.stringify(benchmark, null, 2) + '\n', 'utf8')

console.log(
  `Synced ${imageCount} WebP images and ${videoCount} LOD animation MP4s -> web/public/media and ` +
    `${benchmark.algorithms.length} algorithms -> web/src/data/benchmark.generated.json`
)
