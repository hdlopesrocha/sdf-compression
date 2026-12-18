# SDF Compression Algorithms — Investigation and Implementation

This document summarizes the algorithms investigated and the subset implemented in this
repository, with measured results on the Stanford bunny (`rabbit.obj`). A full scientific
treatment with equations, citations, public-domain figures, and plots is in
[`report/technical_report.pdf`](report/technical_report.pdf) (source:
[`report/technical_report.tex`](report/technical_report.tex), bibliography:
[`report/references.bib`](report/references.bib)). The raw measured benchmark is in
[`ALGORITHM_BENCHMARK.md`](ALGORITHM_BENCHMARK.md) and `assets/algorithms/comparison.json`.

## Implemented representations (selectable with `--algorithm`)

| Name | Idea | LODs | Storage / payload | Primary references |
|---|---|---:|---|---|
| `none` | No compression: dense 128³ FP32 grid, trilinear GPU lookup | 1 | 8,192.1 KB field (8,193.1 KB core) | baseline |
| `uniform16` | Dense 128³ FP16 grid, trilinear GPU lookup | 1 | 4,096.1 KB field (4,097.1 KB core) | IEEE 754-2019 |
| `deflate16` | FP16 grid compressed with zlib/DEFLATE on disk, inflated at load | 1 | 3,181.5 KB stored → 4,096.1 KB runtime | RFC 1950/1951 |
| `narrowband` | Sparse 8³-cell bricks intersecting a ±0.10 surface band; FP16 corners + brick sign bitmap + 32³ FP16 far-field proxy | 1 | 2,336.1 KB field (1,582 / 4,096 bricks + 64 KB proxy) | Narrow-band level sets (DT-Grid, H-RLE, OpenVDB, Nielsen et al. 2007) |
| `wavelet` | Sparse 3D Haar/Walsh–Hadamard wavelet: 26-neighbour detail-cell dilation, presence bitsets, popcount prefix ranks, per-level int8 details, threshold 0.0038 | 5 (cutoffs 3–7) | 1,910.1 KB field (268,691 of 299,593 detail cells) | Haar 1910; Mallat 1989; Laney et al. 2002; Jones 2004 |
| `recursive` | Parent-predicted octree of quantized local models (constant/linear/quadratic/windowed spectral/root CSG); smooth octant blending; certified classification/bounds; memory budget | 5 (cutoffs 0,2,3,5,6) | 3,573.2 KB core: 1,235.6 KB FLDD descriptors+coeffs (156,757 coefficients, 29,161 descriptors) + 2,335.2 KB octree/bounds | Recursive SDF correction; ADF/octree ideas (Frisken 2000; Museth 2013); GPU FFT spectral guidance |
| `analytical` | Shared primitive dictionary + postfix CSG expression graph (10 primitives, 19 ops), no residuals | 1 | 2.5 KB core (1.4 KB expression) | Ricci 1973; constructive solid geometry |
| `hybrid` | Analytical expression as LOD 0 + adaptive octree (60,641 nodes) with progressive shared-vertex trilinear residuals, spectral guidance, symmetry folding | 5 (depth cutoffs 0,3,4,5,6) | 6,753.2 KB core (1,894.7 KB residuals + 4,856.0 KB octree/bounds) | ADFs (Frisken et al. 2000); level sets (Osher & Fedkiw 2003); Museth 2013 |

All algorithms produce the same versioned `.sdfc` asset format (new `FLDD` field chunk for
grid/brick/wavelet payloads) and share one GPU runtime evaluator, validation pipeline and
interactive editor.

## Key measured results (AMD RADV Rembrandt, 128³ reference grid, 12,000 validation samples)

| Algorithm | Core KB | Ratio vs grid | Surface RMS | Surface max | Normal mean | IoU | Finest ray ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 8193.1 | 1.00× | 0.000300 | 0.004590 | 4.47° | 1.0000 | 2.11 |
| `uniform16` | 4097.1 | 2.00× | 0.000300 | 0.004590 | 4.47° | 1.0000 | 2.10 |
| `deflate16` | 3182.5 | 2.57× | 0.000300 | 0.004590 | 4.47° | 1.0000 | 2.06 |
| `narrowband` | 2337.1 | 3.51× | 0.000300 | 0.004590 | 4.47° | 1.0000 | 3.34 |
| `wavelet` | 1911.1 | 4.29× | 0.001057 | 0.006452 | 5.35° | 0.9907 | 24.77 |
| `recursive` | 3573.2 | 2.29× | 0.001164 | 0.006015 | 10.75° | 0.9887 | 52.78 |
| `analytical` | 2.5 | 3294.82× | 0.028705 | 0.123166 | 42.60° | 0.6900 | 11.94 |
| `hybrid` | 6753.2 | 1.21× | 0.001511 | 0.013071 | 9.13° | 0.9898 | 13.63 |

Honest notes:
- `recursive` builds on the CPU over the existing GPU reference SDF grid and reuses GPU spectral analysis, primitive discovery, validation, LOD selection/activation and rendering. Its octree has 29,161 nodes / 25,516 leaves; 25,502 leaves have valid Lipschitz+covering certified error descriptors, 18,928 are conservatively classified (verified with no sign crossings on synthetic test grids), and memory-budget overloads are flagged (`budgetLimited`). The certified upper bounds are valid but very loose (near-surface 0.09127, far-field 0.09984 vs empirical leaf maxima 0.00495 / 0.00410), so the report states `conservative refinement target NOT met` while measured thresholds pass. Smooth blending uses octant weights over a local band δ=0.04 and a bounded shared-memory iterative stack; typical points take a single path, but near-midplane branching plus near-hit finest full-quality fallback make ray time slower than hybrid/wavelet (see compare JSON traversal/evaluation/bandwidth metrics). Timings on the shared test machine vary with external load.
- `narrowband` stores a 32³ FP16 far-field proxy (64 KB extra) evaluated conservatively (0.95 scale)
  when a brick is absent. Volume SDF RMS is now 0.0201 (max 0.1323; previously 0.1906 / 0.6638
  with constant ±0.10), average ray steps dropped from 6.22 to 3.94, and far-field queries track the
  dense field within ~0.02 at 0.4088 (0.3893 returned). Near-surface stored bricks remain clamped
  to ±0.10.
- `wavelet` applies one 26-neighbour detail-cell dilation pass per level, fixing most visible
  cell-boundary artifacts: surface RMS 0.001057, surface max 0.006452, normal mean 5.35° (was
  16.34°), gradient deviation 0.031, IoU 0.9907; payload grew from 1,506.3 to 1,910.1 KB. Multi-level
  sparse traversal remains ~8× slower than dense trilinear lookup.
- `analytical` alone fails the measured geometry/normal thresholds (0.025 / 35°) and is reported
  as UNSATISFIED.
- `hybrid` satisfies measured thresholds but explicitly reports
  `conservative refinement target NOT met` (conservative near-surface bound 0.02327 vs target
  0.00400); conservative bounds are sampled maxima with a margin, not a formal proof. Its payload
  is dominated by octree metadata/bounds (4.86 MB of 6.75 MB) rather than residuals (1.89 MB).
- Ratios are versus the 8,192,000-byte 128³ FP32 grid; the raw OBJ is 2,352 KB, so dense/grid
  compressed assets can be larger than the raw OBJ (ratio vs OBJ < 1×); the table in
  `ALGORITHM_BENCHMARK.md` reports both ratios.

## Investigation findings: recursive parent-predicted compression (new algorithm)

The recursive algorithm (`--algorithm recursive`, aliases `parent_predicted`/`parent-predicted`) was
specified in the Phase-A design report (`docs/report/recursive_design_report.pdf`) before
implementation. Each region stores the simplest compact local correction relative to the inherited
parent field, $S_{child}=S_{parent}+R_{child}$: candidates are constant (1 coefficient), linear (4),
quadratic (10), windowed tensor-cosine spectral (adaptive mode mask, up to the spectral budget,
modulated by global GPU FFT statistics) and, at the root, the existing GPU-discovered CSG expression
graph. Coefficients are quantized with 8/16/32-bit signed fixed point or FP32 and evaluated exactly
from decoded values; a memory budget is enforced during construction. Conservative classification
outside/inside uses the 5³ lattice covering radius and reference-grid Lipschitz bound; a zero-crossing
region can never be classified. Empirical errors drive model selection/LOD bounds, while a separate
Lipschitz+covering certified upper bound is stored per node. Child regions blend with octant
smoothstep weights over a small band around node midplanes, giving continuous fields across
adaptive-depth boundaries and LOD/transition activation. LOD depth cutoffs use the existing
`lod_select`/`lod_activate` pipeline; evaluation `residualTerms` 0/1/2 truncates model degree,
`reducedPrecision` half-quantizes decoded coefficients, and near-hit full-quality/finer fallback is
controlled per operation. The flattened payload is `FLDD` evaluator type 5 (16-word header, 8-word
descriptors, shared quantized coefficient pool) and v1.2 metadata remains backward compatible with
v1.1 assets.

## Investigation findings: better algorithms and recommended optimizations

Implemented in this pass:
- **Narrow-band far-field proxy**: added a 32³ FP16 coarse distance grid to narrow-band payloads,
  sampled trilinearly with a conservative 0.95 scale in absent bricks. Fixes the constant-band
  far-field error (volume SDF RMS 0.1906 -> 0.0201; max 0.6638 -> 0.1323), reduces average ray steps
  from 6.22 to 3.94, and makes far-field collision/physics queries meaningful at +64 KB.
- **Wavelet detail dilation**: 26-neighbour dilation of significant wavelet cells (one pass per
  level) fixes cell-boundary normal/crack artifacts. Surface max 0.01360 -> 0.00645, normal mean
  16.34° -> 5.35°, IoU 0.9839 -> 0.9907 at +~404 KB (still 4.29× smaller than the uncompressed grid).
- **Reflection normal bug fix**: reflected rays previously evaluated the normal at
  `p + rdir * (rr.t - hit.t)`; fixed to the true reflected hit point `rOrigin + rdir * rr.t` and
  covered by a sampling-effort-3 regression test.
- **Benchmark robustness**: comparisons average 5-frame GPU timestamp batches and take the best of
  three batches to suppress shared-machine load spikes; report text/tables regenerated from the
  measured JSON.

Recommended next algorithms/optimizations (not yet implemented; see the technical report for
references and discussion):
1. **Lorenzo / vector-transform prediction + arithmetic coding** for narrow-band brick values and
   topology (Jones 2004; Ibarria et al. 2003; Nielsen et al. 2007). Values dominate narrow-band
   memory; prediction + entropy coding could reduce payloads further, decoded per brick or at load.
2. **B-spline/lifting wavelets and zerotree/EZW coding** (Sweldens 1998; Laney et al. 2002):
   smoother basis removes residual boundary effects; zerotree coding compresses significance maps
   better than per-level bitsets/prefix ranks.
3. **Compact sparse-brick/trilinear hybrid storage**: hybrid is dominated by 52 B/node metadata and
   per-node per-LOD bounds (4.86 MB of 6.75 MB). Sparse regular bricks, a 32-byte runtime node
   layout, delta/quantized bounds, and compact leaf tables could cut size substantially.
4. **Hardware BC4/RGTC block-compressed textures** for dense/far-field fields: 0.5 byte/voxel
   (~4× smaller than FP16) with hardware trilinear filtering, or as a replacement for the 32³ proxy.
5. **Tensor-train / low-rank far-field decomposition** (Oseledets 2011) combined with sparse
   near-surface residuals for extreme compression.
6. **Neural implicit models** (DeepSDF, occupancy networks, hash encodings) for approximate learned
   models; surveyed only, since they require training and lack deterministic error bounds.

## Investigated but not implemented (future work)
- **Lossless vector-transform / Lorenzo predictors** for narrow-band distance values
  (Jones, WSCG 2004; Nielsen et al., ACM TOG 2007): predict distances from previously coded
  voxels and entropy-code residuals; strong lossless/near-lossless ratios but sequential decode,
  not direct random access. Could be stored alongside narrow-band bricks and decoded on load.
- **Zerotree / EZW-style progressive wavelet coding** (Laney et al., 3DPVT 2002): better
  location coding than our per-cell presence bitsets and prefix ranks.
- **B-spline / lifting wavelets** (Sweldens 1998): smoother reconstruction and fewer boundary
  artifacts than piecewise-constant Haar.
- **Hierarchical RLE / DT-Grid / VDB-style topology codecs** (Houston et al. 2006;
  Nielsen & Museth 2006; Museth 2013): more compact narrow-band topology than our brick lookup.
- **Neural implicit representations** (DeepSDF, Occupancy Networks, NeRF, Neural Geometric LOD,
  Instant NGP): compact learned representations but require training and lack deterministic
  conservative bounds; not claimed as implemented here.

## Runtime optimizations (applied and measured)

The GPU evaluators were profiled and optimized without changing compressed payload layouts or validation
metrics (surface RMS/max/normal/IoU unchanged to printed precision):

1. **Tetrahedral 4-tap normals** in the ray marcher (`evalNormal`) instead of 6 central-difference
   taps: 33% fewer normal field evaluations.
2. **Wavelet evaluator**:
   - levels whose wavelet child cell is shared by all eight trilinear corners are added once
     (common at coarse levels); only non-shared levels evaluate all 8 corners;
   - seven packed int8 coefficients are decoded from 3 words instead of 7 byte loads
     (two guard words appended to the wavelet payload for safe vectorized reads).
3. **Expression evaluator**: compiler-generated CSG graphs are left-deep chains, validated at load
   time; `evalExpression` uses a two-register chain evaluator instead of a dynamically indexed
   postfix stack. Ellipsoid inverse radii are precomputed in unused primitive parameter lanes, and
   the common FP32 residual path avoids copying the eight-corner array.

Back-to-back A/B shader benchmarks on the same 640×480 frame (20-frame GPU timestamp averages):

| Algorithm | Before optimizations | After optimizations | Speed-up |
|---|---:|---:|---:|
| `wavelet` | 10.19 ms | 6.23 ms | 1.6× |
| `hybrid` | 4.15 ms | 2.47 ms | 1.7× |
| `analytical` | 3.45 ms | 1.86 ms | 1.9× |
| `narrowband` | 0.57 ms | 0.50 ms | 1.1× |
| `none` | 0.48 ms | 0.51 ms | ~1.0× (noise) |

Clean best-of-three 5-frame benchmark results (also in the table above and the technical report):
`none` 0.52 ms, `uniform16` 0.62 ms, `deflate16` 0.33 ms, `narrowband` 0.51 ms, `wavelet` 6.96 ms,
`analytical` 2.13 ms, `hybrid` 2.52 ms at 640×480 finest LOD (shared-machine timing variance ~10–30%). Timings on the shared test machine
vary with external CPU/GPU load, so the benchmark uses best-of-three 5-frame batches and reports
the methodology explicitly.

Further optimization opportunities: auto-LOD is already cheaper than finest LOD for multi-LOD assets;
compacting runtime octree nodes to 32 bytes, early traversal termination at active residual depth,
expression specialization/primitive culling, aligned 8-byte wavelet coefficients with shared-memory
caching, and moving the alternative packers/transforms onto GPU compute.

## Commands

```bash
# Compress any single algorithm
./build/sdfc compress --input rabbit.obj --output rabbit_wavelet.sdfc --algorithm wavelet
./build/sdfc compress --input rabbit.obj --output rabbit_nb.sdfc --algorithm narrowband --band-width 0.10
./build/sdfc compress --input rabbit.obj --output rabbit_none.sdfc --algorithm none

# Benchmark every algorithm (writes assets, JSON, Markdown report and per-algorithm images)
./build/sdfc compare --input rabbit.obj --preset balanced \
    --out-assets assets/algorithms --out docs/ALGORITHM_BENCHMARK.md \
    --images docs/report/figures/algorithms

# Real-time GUI comparison (single / split / wipe)
./build/sdfc view --compare-dir assets/algorithms --compare-view split \
    --compare-a hybrid --compare-b wavelet --lod manual --manual-lod 4
```
