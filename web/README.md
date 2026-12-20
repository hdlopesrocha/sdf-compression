# SDF Compression — Vue 3 showcase

A self-contained **Vue 3 + Vite** site describing the **LOD-Aware Hierarchical SDF Compression**
framework. It is a static build with no backend, published to GitHub Pages from the `gh-pages`
branch.

- **Live:** https://hdlopesrocha.github.io/sdf-compression/
- **Repository:** https://github.com/hdlopesrocha/sdf-compression
- **Consolidated report:** [`../docs/report/technical_report.pdf`](../docs/report/technical_report.pdf) (all specialist reports merged, plus complete algorithm and all-LOD picture galleries)

## What's on the site

- **Hero** — interactive viewport switching between hybrid, symbol-dictionary, neural-evolutionary, neural-LOD-mimic, neural-LOD-mimic+normal and Photosphere lab renders, live metric strip from the benchmark JSON, and links to source / report.
- **LOD hierarchy** — interactive per-LOD viewer for all 19 algorithms (64 manual-LOD renders: every exported level of the thirteen multi-LOD codecs plus LOD 0 for the six single-LOD codecs), with thumbnails, measured per-LOD surface RMS / max / normal / IoU, GPU ray-march render time, compression time and estimated FLOPs on every image, hybrid residual counts and memory, and cards explaining geometric LOD, evaluation LOD and progressive residuals.
- **Algorithm benchmark** — log–log compression frontier scatter across all 19 codecs, family filters, selected-codec inspector with Render / Difference map / LOD map tabs plus a **Basic material / Glass · 8+8 bounces** switch, codec-specific metadata, honest caveats, an **all-19 compression screenshot gallery** (renders, glass 8+8 renders, difference maps and LOD maps, each labeled with GPU ray-march time, compression time and estimated FLOPs, click to inspect) and a sortable comparison table.
- **Results & complete report** — all-algorithm comparison table with render time, compression time and estimated FLOPs, 19 algorithm renders with Basic/Glass 8+8 switching and per-image cost labels, all 64 exported LOD screenshots, and direct links to the single 162-page consolidated PDF report and GitHub results index.
- **Pipeline & tooling** — eight-stage compression pipeline, tabbed copyable CLI commands, `.sdfc` format notes, verification summary and compression presets table.
- **Photosphere & Material Lab** — render-only PBR material library with **13 individual material screenshots** in a click-to-enlarge lightbox (keyboard arrows / Escape), multi-step refraction, multi-bounce reflection, material mixer and procedural photosphere captures.
- **Runtime & editor** — GPU compute shader roles, screen-space LOD equation, independent per-operation evaluation configs, 48 debug visualisation modes and comparison workflow.
- **Reports & resources** — a single consolidated report link (all specialist PDF reports merged with complete algorithm and all-LOD picture galleries), Markdown engineering docs, methodology and an honest limitations note.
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
figures from `../docs/web/media/` into `web/public/media/` and generates
`src/data/benchmark.generated.json` from `../assets/algorithms/comparison.json`.

Regenerate the WebP derivatives from the committed report figures with:

```bash
cd ..
python3 scripts/optimize_web_images.py   # Pillow required; writes docs/web/media/
```

| Source | Destination | Notes |
|---|---|---|
| `docs/web/media/algorithms/*.webp` | `public/media/algorithms/` | renders, glass 8+8 renders, difference maps and LOD maps for all 19 codecs |
| `docs/web/media/lod/*.webp` | `public/media/lod/` | per-LOD renders for all 19 algorithms (64 images: every exported level) |
| `docs/web/media/lab/*.webp` | `public/media/lab/` | Photosphere & Material Lab captures |
| `docs/web/media/lab/materials/*.webp` | `public/media/lab/materials/` | 13 individual material screenshots sliced from `materials_montage.png` |
| `docs/web/media/figures/*.webp` | `public/media/figures/` | architecture, editor, octree and progression figures |
| `assets/algorithms/comparison.json` | `src/data/benchmark.generated.json` | full measured metrics imported at build time |
| `assets/algorithms/image_metrics.json` | merged into `src/data/benchmark.generated.json` | per-image render time, compression time and estimated FLOPs derived by `scripts/generate_image_metrics.py` |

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
