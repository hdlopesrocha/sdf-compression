# SDF Compression — Vue 3 showcase

A self-contained **Vue 3 + Vite** site describing the **LOD-Aware Hierarchical SDF Compression**
framework. It is a static build with no backend, published to GitHub Pages from the `gh-pages`
branch.

- **Live:** https://hdlopesrocha.github.io/sdf-compression/
- **Repository:** https://github.com/hdlopesrocha/sdf-compression
- **Unified paper:** [`../docs/report/technical_report.pdf`](../docs/report/technical_report.pdf) (one title, abstract, table of contents and bibliography; all specialist designs/benchmarks integrated as internal sections plus complete algorithm and all-LOD picture galleries)

## What's on the site

- **Hero** — interactive viewport switching between hybrid, symbol-dictionary, neural-evolutionary, neural-LOD-mimic, neural-LOD-mimic+normal and Photosphere lab renders, live metric strip from the benchmark JSON (53 measured entries: 25 production codecs + 28 research prototypes including the BASIS mathematical-basis laboratory, Adaptive 2.0 ablations/search, Certified Geometry & Topology Preservation, Hierarchical Shape Intelligence & Structural Compression, Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression, Neural Structural Evolution, Universal SDF Representation Compiler, SDF Runtime Scheduler & Execution Planner, Autonomous SDF Research & Compression Intelligence, Universal Geometric Representation Discovery and Universal Geometry Compiler & Representation Interoperability, Geometry Compression at the Information-Theoretic Limit, Universal Procedural Geometry Discovery & Synthesis, Universal Geometry Evolution & Self-Improving Representations and the Matched-Cost GPU Rendering Benchmark), and links to source / report.
- **Unified viewer & LOD hierarchy** — one interactive viewer panel aggregates everything that used to live in the separate algorithm inspector, gallery grids and Material Lab hero: all 25 algorithm chips, per-LOD slider/bars, Render / **LOD animation** (default) / Difference map / LOD map / Material Lab mode tabs, a Basic material / Glass · 8+8 bounces switch, measured per-LOD metrics and costs, selected-algorithm facts/caveats, and 13 PBR material presets plus photosphere/refraction/mixer demos as interactive chips. The **LOD animation** tab is the default view and plays the exported ping-pong MP4 loop for each material (Basic material or Glass 8+8), with a synced timeline overlay (`t` in seconds, linear field interpolation L0→L1→…→Ln→L0, 1 s per transition), clickable LOD ticks that pause at each LOD, and a Play/Pause loop button. Each algorithm remembers its own selected LOD independently, so switching codecs back and forth preserves the chosen comparison level. No separate image grids or lists.
- **Algorithm benchmark** — dual log–log frontier scatter plots across all 25 production codecs (core size vs surface RMS and finest-LOD render time vs surface RMS), family filters, sortable comparison table and measured storage/accuracy cards; selecting any point in either plot, a row, or a filter updates the unified viewer panel directly.
- **Research prototype comparisons** — compact problem-class selector (representation synthesis, structural shape intelligence, multi-resolution representation, evolutionary & neural synthesis, certification & compiler, hierarchical & runtime representation, traversal & runtime policy, perceptual & topology, temporal motion) and one selected algorithm panel at a time with chart strip, key measurements, live temporal-motion clips and links to the full report/results JSON; full investigations stay in the reports and Markdown/JSON results rather than the page.
- **Results & complete paper** — unified-paper hero with report/gallery stats and direct links to the single PDF paper, GitHub results index and unified viewer (no duplicate results tables or render grids). The Reports & resources section also links the XDF GPU Runtime Revolution production report, the standalone Local SDF Mathematical Basis Frontier research report (35 pages, no codec/format change), the Mathematical Basis Benchmark Laboratory report (17 pages, measured CPU prototype benchmark) the Hierarchical Shape Intelligence & Structural Compression report (structural prototype study with geometry discovery, typed grammar, dictionary, neural-guided search, residuals and LOD) the Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression report (procedural aircraft benchmark, scale-space probes, cross-scale prediction, anisotropic cells, adaptive selection and progressive LOD) and the Neural Structural Evolution report (evolutionary SDF program synthesis, offline neural guidance, failure targeting, multi-fidelity, transfer, multi-resolution, GPU-calibrated selection and methods A-K) and the Universal SDF Representation Compiler report (contract-preserving multi-family USIR, deterministic assets, bounded passes/e-graph, CPU/GLSL/SPIR-V targets, calibrated GPU cost model, strict semantic planner and ten experiments) the SDF Runtime Scheduler & Execution Planner report (10 controlled scenes/strategies, actual Vulkan timestamps, RADV register stats, temporal reuse/invalidation, mapping sweeps and frame-budget planning) and the Universal Geometric Representation Discovery report (11 representation families, conversions, decomposition/adaptive selection, LOD, joint compression and actual Vulkan/RADV execution on a 14-shape equivalent-error protocol) and the Universal Geometry Compiler & Representation Interoperability report (typed contracts, conversion planning, layered IR, hybrid spatial boundaries, region Pareto selection, UGC1 serialization, precision/LOD and actual unified vs specialized Vulkan dispatch on a 14-shape interoperability protocol) and the Geometry Compression at the Information-Theoretic Limit report (conditional packing bounds, entropy estimation, MDL selection, entropy-aware structural/spatial/predictive/hierarchical coding, adaptive quantization, joint rate-distortion and actual Vulkan storage/execution trade-offs) and the Universal Procedural Geometry Discovery & Synthesis report (typed procedural programs, primitive/symbolic/recursive/symmetry-repetition/hybrid discovery, DAG/e-graph optimization, cross-object skeleton library, offline neural guidance, Vulkan execution and procedural-versus-codec selection on a 25-shape protocol) the Universal Geometry Evolution & Self-Improving Representations report (19 typed contracts, deterministic GEA1 serialization, Pareto/novelty/QD evolution, domain specialization, transfer, hypotheses, CEGIS, composition, resource-aware search, Vulkan validation, human-reviewed promotion gate and reusable library) and the Matched-Cost GPU Rendering Benchmark report (architecture audit, matched rasterization-versus-SDF GPU benchmark design, isolated hardware/texture/analytic measurements and production architecture recommendations).
- **Pipeline & tooling** — eight-stage compression pipeline, tabbed copyable CLI commands, `.sdfc` format notes, verification summary and compression presets table.
- **Photosphere & Material Lab** — text/facts overview of the render-only PBR library, multi-step refraction, multi-bounce reflection, mixer and procedural photosphere; all visuals and presets open in the unified viewer's Material Lab tab.
- **Runtime & editor** — GPU compute shader roles, screen-space LOD equation, independent per-operation evaluation configs, 48 debug visualisation modes and comparison workflow.
- **Reports & resources** — a single unified paper link (all specialist designs/benchmarks integrated as internal sections with the complete 394-image algorithm/LOD gallery), Markdown engineering docs, methodology and an honest limitations note.
- **Responsive glass UI** — sticky scroll-spy header, mobile drawer, self-hosted Space Grotesk & JetBrains Mono, dark technical theme, `prefers-reduced-motion` support.

## Quick start

Requires Node 20.19+ / 22.12+.

```bash
cd web
npm install          # once (node_modules is git-ignored)
npm run dev          # syncs assets, starts Vite at http://localhost:5173
npm run build        # syncs assets, emits static production site in web/dist
npm run preview      # serves web/dist at http://localhost:4173
```

## Asset pipeline

`npm run dev` / `npm run build` run `scripts/sync-assets.mjs` first. It copies the optimised WebP
figures and LOD-animation MP4s from `../docs/web/media/` into `web/public/media/`, merges the
continuous-LOD animation metadata from `../assets/algorithms/lod_animation_metrics.json`, and
generates `src/data/benchmark.generated.json` from `../assets/algorithms/comparison.json`.

Regenerate the WebP derivatives from the committed report figures with:

```bash
cd ..
python3 scripts/optimize_web_images.py   # Pillow required; writes docs/web/media/
```

| Source | Destination | Notes |
|---|---|---|
| `docs/web/media/algorithms/*.webp` | `public/media/algorithms/` | finest basic/glass 8+8 renders, difference maps and auto-LOD maps for all 25 codecs |
| `docs/web/media/lod/*.webp` | `public/media/lod/` | per-LOD basic renders (98 levels) and non-finest difference-map/glass 8+8 variants (72 each, 144 images; 242 total) |
| `docs/web/media/lab/*.webp` | `public/media/lab/` | Photosphere & Material Lab captures |
| `docs/web/media/lab/materials/*.webp` | `public/media/lab/materials/` | 13 individual material screenshots sliced from `materials_montage.png` |
| `docs/web/media/figures/*.webp` | `public/media/figures/` | architecture, editor, octree and progression figures, including the LOD-animation storyboard |
| `docs/web/media/animations/*.mp4` | `public/media/animations/` | 50 continuous L0→Ln→L0 ping-pong linear field-interpolation MP4s (H.264, 480×360, 24 fps): Basic material and Glass 8+8 per codec, generated by `scripts/render_lod_animations.py` |
| `assets/algorithms/comparison.json` | `src/data/benchmark.generated.json` | canonical same-experiment 25-codec benchmark imported at build time |
| `assets/algorithms/image_metrics.json` + `lod_variant_metrics.json` | merged into `src/data/benchmark.generated.json` | per-image and per-LOD render time, compression time and estimated FLOPs derived by `scripts/generate_image_metrics.py` |
| `assets/algorithms/lod_animation_metrics.json` | merged into `src/data/benchmark.generated.json` | per-algorithm video path, LOD count, duration, fps, frames, resolution, size and render wall time |

Both generated destinations are git-ignored; the build works from a fresh checkout because
`docs/web/media/` and `assets/algorithms/comparison.json` are committed.

## Deployment

`web/dist/` is a static bundle built with `base: './'`, so it works from a domain root, a GitHub
Pages project sub-path or any static host. No server-side routing is required.

Keep the site synchronised with code changes: see [`../AGENTS.md`](../AGENTS.md) for the mandatory
update checklist.

### Automatic deployment (GitHub Actions)

`.github/workflows/pages.yml` runs on pushes to `main` touching `web/**`, `docs/web/**`,
`assets/algorithms/comparison.json`, report figures or the workflow itself:

1. `npm ci && npm run build` inside `web/`
2. pushes `web/dist` to the `gh-pages` branch via `peaceiris/actions-gh-pages@v4`

GitHub Pages should be configured (Settings → Pages → **Deploy from a branch**) to publish
`gh-pages` at `/ (root)`, which serves <https://hdlopesrocha.github.io/sdf-compression/>.
