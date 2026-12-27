# SDF Compression — Vue 3 showcase

A self-contained **Vue 3 + Vite** site describing the **LOD-Aware Hierarchical SDF Compression**
framework. It is a static build with no backend, published to GitHub Pages from the `gh-pages`
branch.

- **Live:** https://hdlopesrocha.github.io/sdf-compression/
- **Repository:** https://github.com/hdlopesrocha/sdf-compression
- **Unified paper:** [`../docs/report/technical_report.pdf`](../docs/report/technical_report.pdf) (one title, abstract, table of contents and bibliography; all specialist designs/benchmarks integrated as internal sections plus complete algorithm and all-LOD picture galleries)

## What's on the site

- **Hero** — interactive viewport switching between production codecs (hybrid, symbol-dictionary, neural-evolutionary, neural-LOD-mimic variants, Photosphere lab) and measured research prototypes (live temporal-motion video, self-refining slices, perceptual renders, interval-traversal renders and topology slices), live metric strip covering 37 measured algorithms (24 codecs + 13 prototypes), and links to source / report.
- **Unified viewer & LOD hierarchy** — one interactive viewer panel aggregates everything that used to live in the separate algorithm inspector, gallery grids and Material Lab hero: all 24 algorithm chips, per-LOD slider/bars, Render / **LOD animation** (default) / Difference map / LOD map / Material Lab mode tabs, a Basic material / Glass · 8+8 bounces switch, measured per-LOD metrics and costs, selected-algorithm facts/caveats, and 13 PBR material presets plus photosphere/refraction/mixer demos as interactive chips. The **LOD animation** tab is the default view and plays the exported ping-pong MP4 loop for each material (Basic material or Glass 8+8), with a synced timeline overlay (`t` in seconds, linear field interpolation L0→L1→…→Ln→L0, 1 s per transition), clickable LOD ticks that pause at each LOD, and a Play/Pause loop button. Each algorithm remembers its own selected LOD independently, so switching codecs back and forth preserves the chosen comparison level. No separate image grids or lists.
- **Research prototypes** — measured results for the thirteen missing algorithms/layers proposed by the research reports (CASL certificates, MESP minimal programs, GLDCL language/operator discovery, CPSR compiled paged runtime, HRRC heterogeneous regional compiler, SAIT interval traversal, PRDL perceptual compression, SDF-IR compiler/derivatives, OER runtime policy, SRHP self-refining hierarchy, TACP topology policy, MVT continuous-time motion and XDF execution-aware hierarchy): per-prototype metric cards, 63 generated figures, 2 live Vulkan GPU motion clips for the temporal prototype (rabbit rigid and analytical similarity loops, 48 frames each), method/limitation details, links to raw JSON and Markdown evidence, and a summary index at `docs/PROTOTYPE_RESULTS.md`.
- **Algorithm benchmark** — a 24-codec + 13-prototype union summary, a 13-card thumbnail preview of the measured research prototypes, dual log–log frontier scatter plots across all 24 production codecs (core size vs surface RMS and finest-LOD render time vs surface RMS), family filters, sortable comparison table and measured storage/accuracy cards; selecting any point in either plot, a row, or a filter updates the unified viewer panel directly.
- **Results & complete paper** — unified-paper hero with page/gallery/prototype stats (37 algorithms total, 94 exported LOD levels, 378 codec/LOD images + 63 prototype figures, 213 pages) and direct links to the single PDF paper, GitHub results indexes, unified viewer, galleries and measured prototypes.
- **Pipeline & tooling** — eight-stage compression pipeline, tabbed copyable CLI commands, `.sdfc` format notes, verification summary and compression presets table.
- **Photosphere & Material Lab** — text/facts overview of the render-only PBR library, multi-step refraction, multi-bounce reflection, mixer and procedural photosphere; all visuals and presets open in the unified viewer's Material Lab tab.
- **Runtime & editor** — GPU compute shader roles, screen-space LOD equation, independent per-operation evaluation configs, 48 debug visualisation modes and comparison workflow.
- **Reports & resources** — a single unified paper link (all specialist designs/benchmarks integrated as internal sections with the complete 378-image algorithm/LOD gallery), Markdown engineering docs, methodology and an honest limitations note.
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
| `docs/web/media/algorithms/*.webp` | `public/media/algorithms/` | finest basic/glass 8+8 renders, difference maps and auto-LOD maps for all 24 codecs |
| `docs/web/media/lod/*.webp` | `public/media/lod/` | per-LOD basic renders (94 levels) and non-finest difference-map/glass 8+8 variants (70 each, 140 images; 234 total) |
| `docs/web/media/lab/*.webp` | `public/media/lab/` | Photosphere & Material Lab captures |
| `docs/web/media/lab/materials/*.webp` | `public/media/lab/materials/` | 13 individual material screenshots sliced from `materials_montage.png` |
| `docs/web/media/figures/*.webp` | `public/media/figures/` | architecture, editor, octree and progression figures, including the LOD-animation storyboard |
| `docs/web/media/prototypes/*.webp` | `public/media/prototypes/` | generated figures for the thirteen measured research prototypes |
| `docs/web/media/prototypes/animations/*.mp4` + `*_poster.webp` | `public/media/prototypes/animations/` | 2 live Vulkan GPU motion loops (48 frames, 2 s, 480×360) for the temporal prototype, generated by `tools/report_prototypes/temporal/render_temporal_animation.py` |
| `assets/prototypes/*_results.json` + `temporal_animations.json` | `src/data/prototypes.generated.json` | normalized research-prototype metrics/notes/limitations/figure and animation references |
| `docs/web/media/animations/*.mp4` | `public/media/animations/` | 48 continuous L0→Ln→L0 ping-pong linear field-interpolation MP4s (H.264, 480×360, 24 fps): Basic material and Glass 8+8 per codec, generated by `scripts/render_lod_animations.py` |
| `assets/algorithms/comparison.json` | `src/data/benchmark.generated.json` | full measured metrics imported at build time |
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
