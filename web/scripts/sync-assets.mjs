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
    }
  }
}
copyTree(mediaSrc, mediaDst)

const benchmark = JSON.parse(fs.readFileSync(benchmarkSrc, 'utf8'))
if (!Array.isArray(benchmark.algorithms) || benchmark.algorithms.length === 0) {
  throw new Error('comparison.json does not contain an algorithms list')
}
fs.mkdirSync(path.dirname(benchmarkDst), { recursive: true })
fs.writeFileSync(benchmarkDst, JSON.stringify(benchmark, null, 2) + '\n', 'utf8')

console.log(
  `Synced ${imageCount} WebP images -> web/public/media and ` +
    `${benchmark.algorithms.length} algorithms -> web/src/data/benchmark.generated.json`
)
