# AGENTS.md — sdf-compression

LOD-Aware Hierarchical SDF Compression — a GPU-accelerated C++20 / Vulkan framework with a Vue 3 + Vite showcase in `web/`, published to GitHub Pages at <https://hdlopesrocha.github.io/sdf-compression/> from the `gh-pages` branch by `.github/workflows/pages.yml`.

## Mandatory: every new algorithm follows the same comparison rules

These rules are not optional. Whenever a new algorithm, codec, prototype or optimisation layer is added:

1. **Same problem class → the exact same experiment.** Use one scene/input, one validation protocol, one metric definition set, one hardware/render protocol and identical baselines for every algorithm being compared. Add the algorithm to the existing single-scene benchmark (for production codecs that is `sdfc compare` and `assets/algorithms/comparison.json` → `algorithms`) and regenerate all charts/tables from that run. **Never merge heterogeneous experiments or prototype records into `assets/algorithms/comparison.json`.** That file is only the single same-experiment production-codec benchmark unless the new algorithm is genuinely run through that exact experiment.
2. **Different problem class → a new problem-class section.** If an algorithm solves a different problem from the existing benchmark (e.g. certification, compiler/IR, traversal, perceptual allocation, topology, temporal motion, runtime policy), do not force it into the production codec comparison. Create a compact new section for that problem class with its own **single scene/input experiment** that compares the algorithms in that class under identical conditions. Keep its raw results in its own file (e.g. `assets/prototypes/<slug>_results.json`) and clearly label the experiment/class.
3. **Keep the same page structure and template.** The web app is a comparison dashboard, not a place to dump all findings or an infinite reading page. Preserve the existing section order, styling, compact layout and interaction patterns. New problem classes may add compact section(s), but never long method/notes/limitations text, investigation prose or walls of dozens of result figures/cards. Investigation, methods, caveats and full findings always stay in the reports, `docs/*.md` and raw JSON; the web shows only the comparison charts/media/key metrics and links to the reports.
4. **Update everything in the same change.** When an algorithm is added or changed, refresh:
   - **Data**: same-experiment benchmark JSON/prototype result JSON; never hand-edit generated web JSON.
   - **Charts**: regenerate all frontier/scatter/Pareto/timing/error/other comparison charts from the fresh data; no chart may remain stale or show only the old algorithm set when a same-class algorithm was added.
   - **Images and videos**: all comparable renders, difference maps, LOD maps, glass views, LOD animations, motion clips and prototype media; run `python3 scripts/optimize_web_images.py` and keep WebP/MP4 derivatives in sync.
   - **Web**: tables, filters, legends, families/problem classes, copy, counts, metadata, links, README and `web/README.md`; rebuild and verify locally.
   - **Reports**: the unified technical report (`bash scripts/build_consolidated_report.sh`), the new/updated standalone report PDF and every individual report PDF (`bash scripts/build_individual_reports.sh`).
5. **Publish all reports to `~/timeline` and always update RSS.** Copy every new/updated PDF to `~/timeline/reports/` with a dated descriptive filename, add/update both English and European Portuguese timeline entries with page count, byte size, title, subtitle, summary, tags, category, status and source path, update the timeline README project counts, rebuild the timeline, and verify every new/updated report appears in `~/timeline/dist/feed.xml` and the live feed at <https://hdlopesrocha.github.io/timeline/feed.xml>. Never hand-edit or leave a stale RSS feed.
6. **Publish both sites.** Push `main` and ensure `gh-pages` is updated and verified live for both `sdf-compression` and `~/timeline`; verify the live PDFs/media, page bundles and live timeline RSS feed. Sync `~/hdlopesrocha.github.io` when user-facing capabilities/descriptions change.

Do not finish a task involving a new algorithm until data, charts, images/videos, web, reports, timeline and gh-pages are all updated consistently.

### Never fake or skip a benchmark update

- If asked to rerun experiments or update `assets/algorithms/comparison.json`, actually execute the full corresponding benchmark command in that session (e.g. `./build/sdfc compare --input rabbit.obj --preset balanced --validation-samples 12000 --out-assets assets/algorithms --out docs/ALGORITHM_BENCHMARK.md --images docs/report/figures/algorithms`). Do not copy, merge, hand-edit or merely reformat existing result JSON and claim it was regenerated.
- After the run, verify `assets/algorithms/comparison.json` has a fresh modification time/content and regenerate every derived artifact: glass measurements, per-LOD variants, image metrics, results page, web images/data/build, unified report, all individual report PDFs, timeline archive/translations, and both `gh-pages` sites.
- Never stop early with stale `comparison.json`, stale charts or stale report PDFs. If a full run fails or times out, report the failure honestly instead of claiming success.

## Mandatory: always keep the web page in sync with code changes

Whenever you change anything in this repository that affects behavior, codecs, metrics, screenshots, materials, presets, commands, counts, formats, docs or user-facing features, **update and rebuild the showcase in the same change**. The published site must never be behind the code.

Required workflow:

1. **Regenerate measurements** if code or parameters changed: run the relevant benchmark (`./build/sdfc compare --algorithms all ...` / `sdfc benchmark` / `make test`), commit the updated `assets/algorithms/comparison.json`, report figures and docs. Never hand-edit `web/src/data/benchmark.generated.json`; it is generated by `web/scripts/sync-assets.mjs` from `assets/algorithms/comparison.json` during every `npm run dev` / `npm run build`.
2. **Regenerate screenshots** when renders or UI change: write the PNGs under `docs/report/figures/` (`algorithms/`, `lod/`, `material_lab/`, `figures/`) and run `python3 scripts/optimize_web_images.py` to refresh the committed WebP derivatives in `docs/web/media/`. The script also slices `materials_montage.png` into individual `docs/web/media/lab/materials/<slug>.webp` tiles.
3. **Update copy and metadata** in `web/src/data/content.js` and the relevant Vue component whenever features or labels change: algorithm metadata/order/family and LOD-map list, `MATERIALS` names/slugs/notes, debug modes, presets, operations, CLI commands, report links, limitations and counts (e.g. tests, debug modes, codecs, materials).
4. **Add screenshots for any new material or compression codec**:
   - new material → render it, add it to `materials_montage.png` in the 4-column grid order, add its slug to `scripts/optimize_web_images.py` and to `MATERIALS` in `web/src/data/content.js` so the material screenshot gallery/lightbox displays it;
   - new compression codec → add its `*_render.png`, `*_diff.png` (and `*_lodmap.png` if multi-LOD) under `docs/report/figures/algorithms/` and register it in `ALGORITHM_META`, `ALGORITHM_ORDER` and `LOD_MAP_ALGORITHMS` in `web/src/data/content.js` so the compression screenshot gallery, frontier chart, inspector and table include it.
5. **Verify the build and page**: run `cd web && npm run build` (must pass), preview locally if possible, check images load and no console errors, and test any changed interaction. Commit the source changes **and** updated `docs/web/media/` files together.
6. **Publish**: push `main`; `.github/workflows/pages.yml` builds `web/` and publishes `web/dist` to `gh-pages`. GitHub Pages for this repository is configured to serve `gh-pages` `/ (root)`. Confirm the live page at <https://hdlopesrocha.github.io/sdf-compression/> reflects the change.
7. **Portfolio sync**: if the project description, tech tags or user-facing capabilities change substantially, also update the `sdf-compression` card in `~/hdlopesrocha.github.io/src/data/projects.js` (and its visual in `src/components/ProjectVisual.vue` if needed), then build and push that site.

Do not finish a code-changing task without checking whether `web/` needs an update.
