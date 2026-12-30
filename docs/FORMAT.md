# SDFC Compressed SDF Asset Format (`.sdfc`)

## Certification metadata (optional sidecar; no format change)

Prompt 05 certification does not alter the `.sdfc` binary format or existing
FLDD layouts. Stored descriptor flags/bounds retain their existing semantics;
consolidated certification levels, quantization-aware bounds and topology
conditions are produced by the shared `Certification` module and written to an
optional JSON sidecar (`--certification-sidecar` or
`sdfc certification-audit <asset> --out manifest.json`). Each region record is
a fixed 32-byte cold record (`status`, `method`, `precision`, `signClass`,
flags/domain half, conservative error, quantization error, Lipschitz/gradient
error and sign margin), serialized as hex in the manifest; these records are
not uploaded to GPU hot traversal buffers. The production recursive and
self-optimizing builders use the corrected true covering radius
`sqrt(3)H/(N-1)` via `certTrueCoveringRadius`; the existing serialized
descriptor fields stay backward compatible.

## Header (20 bytes)

| Offset | Type | Field |
|---:|---|---|
| 0 | `char[4]` | Magic `"SDFC"` |
| 4 | `uint32` | Version, `major << 16 | minor` (current: `0x00010007` = 1.7; v1.1–v1.6 assets remain readable) |
| 8 | `uint32` | Flags (reserved, 0) |
| 12 | `uint32` | CRC32 (IEEE) of all bytes from offset 20 to EOF |
| 16 | `uint32` | Section count |

Little-endian. Loading checks magic, major version (newer major rejected with a clear message;
newer minor accepted), CRC32 integrity (mismatch rejected), and truncation.

## Sections

Each section: `uint32 tag`, `uint32 sectionVersion`, `uint64 byteLength`, payload bytes.
Unknown section tags are skipped (forward-compatible extension); unknown versions of core sections
are rejected. Sections are written in order:

| Tag (ASCII/hex) | Name | Content |
|---|---|---|
| `INFO` | Info | Format version; original/normalized bounds; original centre & normalization scale; root cube; max LODs; max octree depth; LOD depth thresholds (`8×int32`); symmetry/repetition metadata incl. fold applied; spectral statistics; feature flags; optional reference grid dims/bounds |
| `EXPR` | Expression graph | Primitive dictionary definitions (`type, p[8]`), primitive instances (`primDef, foldFlags, invRot 3×3, invTrans, distScale, foldParams[4]`), postfix ops (`op, arg, k`) |
| `OCTREE` | Octree + residuals | Node count, residual count, max LODs, LOD depths; compact nodes; residual storage flag (FP32/FP16); residual records (8 corner values each) |
| `BOUNDS` | Error bounds | Per-node per-LOD conservative error bounds (FP32) and measured RMS errors (FP16), flat node-major arrays |
| `META` | Compression metadata | Source path, preset, coordinate system, objective weights, limits, stage timings, counts, memory sizes & ratios, symmetry/repetition/spectral flags, feasibility notes, threshold report, per-LOD validation report text, stage log lines, progressive flags, algorithm metadata (v1.1), recursive model/quantization/classification statistics (v1.2, 64 bytes), self-optimizing candidate/model/Pareto/sharing/optimization/bound/spectral-prediction statistics (v1.3, trailing fields) symbol-dictionary entries/families/training/matching/fallback/residual/optimization/entropy statistics (v1.4, trailing fields) neural-evolutionary node/instruction/dictionary/generation/population/Pareto/training/guidance/source/selection statistics (v1.6, trailing fields) and XDF page/cell/coefficient/classification/bound/build statistics (v1.7, trailing fields) |
| `VALID` | Validation metrics | Finest validation metrics record + vector of per-LOD metrics records (geometry, surface, normals, gradient, topology, runtime, threshold flag & report) |
| `REFSURF` | Optional reference samples | Count + normalized surface samples (`position vec3 + pad`, `normal vec3 + pad`) for independent validation |
| `REFGRID` | Optional reference grid | Dim, min/max bounds, count + FP32 sampled SDF grid (used by validation and debug mode 11) |
| `FLDD` | Optional algorithm field chunk | Algorithm payload: algorithm id, evaluator type, resolution, domain, band/wavelet parameters, kept counts, stored/runtime byte sizes, 16-word field header, and either raw GPU words or a zlib-compressed payload (`deflate16`). Present for `none`, `uniform16`, `deflate16`, `narrowband`, `wavelet` (evaluator types 1–4), `recursive` (evaluator type 5), `self_optimizing` (evaluator type 6, 10-word model descriptors + deduplicated quantized coefficient pool) `symbol` (evaluator type 7, 12-word descriptors + 8-word dictionary entries + shared quantized coefficient pool), predictive/block/BC4/lifting/tensor-train/adaptive (evaluator types 8–13) `neural_evolutionary` and the neural-LOD-mimic family (evaluator type 14, 12-word node descriptors, 4-word postfix instructions, 8-word dictionary entries (kind 0 primitive template, kind 1 composite expression or kind 2 residual polynomial template) and a 16/32-bit parameter pool) and `xdf` (evaluator type 15, paged Morton-ordered cell table, presence bitsets/prefix ranks/page directories, page-shared quantization scales and packed coefficient pool); absent for expression/octree `hybrid` and `analytical` (evaluator type 0). |
| `END!` | End | Empty sentinel section |

## Compact octree node encoding (52 bytes/node)

Fields written sequentially (all 4-byte except stats):

* `packedCoord` uint32: cell lattice min indices `(ix,iy,iz)` packed 10 bits each (`ix | iy<<10 |
  iz<<20`), reconstructed to centre/half using root bounds and `depth`:
  `cellSize = rootSide / 2^depth`, `centre = rootMin + (ix+0.5)*cellSize`, `half = cellSize/2`.
* `depth` int32, `flags` uint32, `parent` int32, `firstChild` int32, `residualIndex` int32,
  `maxAvailableLod` int32, `primitiveCount` int32, `explanation` int32.
* 8 statistics as FP16: gradientMagMean, gradientMagMax, curvatureMean, curvatureMax,
  waveletDetail, surfaceProximity, fitErrorBefore, fitErrorAfter.

Derived fields (`memoryBytes`, `evalCost`, per-node error arrays) are reconstructed on load.

## Residual records

Residual = adaptive trilinear cell (8 corner values, index `ix + 2*iy + 4*iz`). Stored as FP32
(32 bytes) normally, or FP16 (16 bytes) only when the compressor enabled `--half-residuals` and GPU
re-validation confirmed accuracy preservation; otherwise the flag stays FP32.

## Algorithm field payloads (`FLDD`, format v1.1+)

The `FLDD` chunk header stores the algorithm enum (0 hybrid, 1 analytical, 2 none, 3 uniform16,
4 narrowband, 5 wavelet, 6 deflate16, 7 recursive, 8 self_optimizing, 9 symbol, 10 predictive,
11 block_transform, 12 gpu_texture, 13 lifting_wavelet, 14 tensor_train, 15 adaptive, 16 neural_evolutionary, 17 neural_lod_mimic, 18 neural_lod_mimic_normal, 19 neural_lod_mimic_lipschitz, 20 neural_lod_mimic_lipschitz_interp, 21 neural_evolutionary_lod_mimic, 22 neural_evolutionary_mixed_lod_mimic, 23 neural_evolutionary_skeleton_lod_mimic, 24 xdf), evaluator type (0 expression/octree,
1 dense FP32, 2 dense FP16, 3 narrow-band bricks, 4 wavelet, 5 recursive parent-predicted tree,
6 self-optimizing model-discovery tree, 7 symbol dictionary tree, 8 predictive, 9 block transform,
10 BC4 texture, 11 lifting wavelet, 12 tensor train, 13 adaptive multi-codec, 14 neural evolutionary / neural-LOD-mimic / normal-aware, Lipschitz-constrained, interpolation-aware Lipschitz, evolutionary all-NLM, evolutionary mixed-shape all-NLM or evolutionary rabbit-skeleton all-NLM analytical expression/dictionary hierarchy, 15 XDF paged execution-aware predictive cell hierarchy), grid resolution,
grid domain bounds, narrow-band width/block size/bricks-per-axis, wavelet levels/threshold, kept
brick/detail counts, stored/runtime field bytes, a zlib flag, the total GPU word count, and the
16-word GPU header. In raw mode the remaining words
are written directly; for `deflate16` the payload words are stored as a zlib blob and inflated by
the loader into GPU words. The GPU word layout is documented in `src/compression/Algorithms.hpp`:

* **Dense FP32 (evaluator 1):** `dim^3` float32 bit patterns after word 16.
* **Dense FP16 (evaluator 2):** `dim^3/2` words packing two IEEE half values (even sample in low
  half, odd sample in high half). `deflate16` uses the same layout after inflation.
* **Narrow-band (evaluator 3):** word 16 starts with `int32 lookup[bricks^3]` (0 = absent, else
  data word offset + 1), followed by `uint32 signBits[ceil(bricks^3/32)]` (bit=1 means negative/
  inside), 365-word blocks per kept brick (9^3 = 729 FP16 corner values clamped to ±band, padded
  to 730 halfs), and a trailing coarse far-field proxy: `32^3` packed FP16 samples (64 KB).
  Header word 12 stores the coarse proxy resolution (32) and word 15 stores its absolute word
  offset (0 = absent). Absent bricks evaluate the proxy trilinearly with a conservative 0.95 scale
  (magnitude at least ±band, sign from the brick sign bitmap).
* **Wavelet (evaluator 4):** words 16..47 hold four words per level (bitOffset, prefixOffset,
  coeffByteBase, scaleBits), followed by per-level presence bitsets, per-32-bit-word popcount prefix
  arrays, and packed signed int8 detail coefficients (7 per kept parent cell, dequantized as
  `byte * scale / 127`). Header words carry resolution, max level, root mean, and grid bounds.
* **Recursive (evaluator 5):** see the detailed layout below; the tree topology is stored in the
  existing `OCTREE` `GpuNode` array and the 16-word header describes descriptor/coefficient bases,
  node count, blend delta (`word4` float bits), quantization bits (`word5`: 8/16/32), root index
  (`word6`), max depth (`word7`), total coefficient count (`word8`), coefficient word count
  (`word9`), max LODs (`word10`), and `usesExpression` (`word11`).
* **Self-optimizing (evaluator 6):** see the detailed layout below; the tree topology reuses the
  `OCTREE` `GpuNode` array and the `FLDD` payload stores 10-word type-tagged model descriptors plus a
  deduplicated, quantized coefficient pool. Header wording extends evaluator type 6, descriptor
  base/coefficient base, node count, blend delta, quantization, root, depth, logical/unique
  coefficient counts, LODs, expression flag, validity class and optimization flags.

For assets without an `FLDD` chunk the runtime uses an internal 16-word header with evaluator type 0
(expression/octree path). Wavelet payloads carry two trailing zero guard words so the vectorized
7-coefficient decoder can safely read three 32-bit words from any byte offset. Expression graphs
must be left-deep chains (`PRIM, PRIM, OP, PRIM, OP, ...` or a single `PRIM`); the loader rejects
non-chain expression sections because the optimized evaluator uses a two-register chain model.

## New metadata fields (format v1.1 / v1.2)

`META` appends algorithm name/id, field grid resolution, algorithm build time, stored/runtime field
bytes, kept brick and detail-cell counts, band width, wavelet threshold, and wavelet level count.
Narrow-band payloads now include the 64 KB coarse far-field proxy; wavelet payloads include
dilated detail cells and two trailing guard words.
The loader checks for a present `FLDD` chunk when the asset declares a grid-based evaluator and
returns a descriptive error if it is missing.

## Recursive evaluator payload (format v1.2, `FLDD` type 5)

The recursive field uses the existing compact `OCTREE`/`BOUNDS`/`EXPR` sections plus an `FLDD` chunk
with evaluator type 5. To avoid duplicating dense data, each octree node stores only a 32-byte model
descriptor (8 `uint32` words) and a shared pool of quantized coefficients:

Header (16 words at `FLDD` payload start):

| Word | Meaning |
|---:|---|
| 0 | evaluator type `5` |
| 1 | descriptor base word index (`16`) |
| 2 | coefficient base word index (`16 + 8 * nodeCount`) |
| 3 | node count (must equal `OCTREE` node count) |
| 4 | smooth parent/child blend band half-width `delta` (float bits, local coordinates) |
| 5 | quantization bits (`8`, `16`, or `32` FP32) |
| 6 | root node index (`0`) |
| 7 | max octree depth |
| 8 | total coefficient count |
| 9 | total coefficient word count |
| 10 | max LODs |
| 11 | `usesExpression` flag (1 when the root model is the CSG expression; expression section present) |
| 12–15 | reserved (0) |

Node descriptor at `descriptorBase + 8 * nodeIndex`:

| Word | Meaning |
|---:|---|
| 0 | `modelType` (bits 0–7: 0 constant, 1 linear, 2 quadratic, 3 cosine-spectral, 4 analytical expression) and flags in bits 8–11 (bit0 certified outside, bit1 certified inside, bit2 certified classification, bit3 certified Lipschitz+covering error) |
| 1 | absolute GPU word offset of this node's coefficient range |
| 2 | coefficient count (constant 1, linear 4, quadratic 10, spectral `K` matching `modeMask` bits, expression 0) |
| 3 | per-node quantization step (float bits; `1.0` for FP32) |
| 4 | local model Lipschitz bound (float bits, world units) |
| 5 | spectral mode mask; mode index `i + 3*j + 9*k` for `i,j,k in {0,1,2}` (constant mode 0 = bit 0) |
| 6 | certified upper error bound (float bits; equal to word 7 when the certified-error flag is clear, e.g. the empirical-only expression root) |
| 7 | empirical sampled max error (float bits) |

Coefficient pools: for 16-bit quantization two signed int16 values per word (low half = even index,
high half = odd); for 8-bit four signed int8 bytes per word (little-endian byte order); for 32-bit
one IEEE float per word. Coefficients follow constant, `x,y,z`, quadratic `x²,xy,xz,y²,yz,z²`, or
spectral modes in ascending mode-index order. Octree `explanation` values 10–14 identify the recursive
model type; `gradientMagMean`/`gradientMagMax` store local/path Lipschitz magnitudes; `BOUNDS` stores
the empirical effective per-LOD bounds and RMS values. Runtime smooth blending and LOD activation
live entirely in `shaders/common/recursive_field.glsl`; no dense per-region volumes are stored.

`META` v1.2 appends 64 bytes after the v1.1 algorithm fields: three `uint64` (`recursiveCoeffCount`,
`recursiveModelBytes`, `recursiveModelDescriptorCount`), three `int32` (`recursiveCertifiedLeaves`,
`recursiveClassifiedLeaves`, `recursiveBudgetLimitedLeaves`), five `int32` model node counts
(constant, linear, quadratic, spectral, expression), `float` `recursiveBlendDelta`, and `int32`
`recursiveQuantBits`. Loading a v1.1 file without these trailing fields succeeds with zero defaults
(v1.1 backward compatibility).

## Self-optimizing evaluator payload (format v1.3, `FLDD` type 6)

Self-optimizing assets reuse `OCTREE`, `BOUNDS`, optional `EXPR` (when the root analytical
expression is selected), `VALID`, optional reference data and a new `FLDD` evaluator type 6.
The flattened hierarchy stores a 40-byte (10-word) model descriptor per octree node and a shared
pool of quantized coefficients; no dense per-region volumes are stored.

Header (16 words at `FLDD` payload start):

| Word | Meaning |
|---:|---|
| 0 | evaluator type `6` |
| 1 | descriptor base word index (`16`) |
| 2 | coefficient base word index (`16 + 10 * nodeCount`) |
| 3 | node count (must equal `OCTREE` node count) |
| 4 | smooth parent/child blend band half-width `delta` (float bits, local coordinates) |
| 5 | quantization bits (`8`, `16`, or `32` FP32) |
| 6 | root index (`0`) |
| 7 | max octree depth |
| 8 | total logical coefficient count (sum of descriptor counts) |
| 9 | unique pooled coefficient word count |
| 10 | max LODs |
| 11 | `usesExpression` flag (1 when an expression model is selected and `EXPR` is present) |
| 12 | reserved (0) |
| 13 | validity class (`1` = Lipschitz-bounded approximate scalar field with empirical/certified bounds) |
| 14–15 | reserved (0) |

Model descriptor at `descriptorBase + 10 * nodeIndex`:

| Word | Meaning |
|---:|---|
| 0 | `modelType` bits 0–7 (0 constant, 1 linear, 2 quadratic, 3 cosine spectral, 4 analytical expression, 5 local analytical primitive, 6 wavelet/trilinear cell, 7 composed analytical) plus 24-bit flags in bits 8–31 |
| 1 | absolute coefficient pool word offset (shared templates reference the same offset) |
| 2 | coefficient count (constant 1, linear 4, quadratic 10, spectral `K`, expression 0, primitive 13, wavelet `K<=8`, composed 27) |
| 3 | per-node quantization step (float bits; `1.0` for FP32) |
| 4 | local model Lipschitz bound (float bits, world units) |
| 5 | auxiliary mask/parameters: spectral/wavelet mode mask, primitive type id, or composed `op | type1<<4 | type2<<8` |
| 6 | certified upper error bound (float bits; equals word 7 and flag bit3 clear for empirical-only expression models) |
| 7 | empirical sampled max error (float bits) |
| 8 | estimated GPU evaluation cost (float bits) |
| 9 | packed metadata: bits 0–5 candidateCount, bits 6–11 Pareto frontier count, bits 12–14 optimization decision code (0 optimized leaf, 1 subdivided, 2 global leaf kept, 3 global subdivided, 4 depth limited, 5 budget limited, 6 mirror skipped, 7 error limited), bit 15 boundType (0 empirical, 1 Lipschitz+covering certified), bits 16–31 field Lipschitz bound estimate as IEEE FP16 bits used for conservative ray stepping |

Flags: bit0 certified outside classification, bit1 certified inside, bit2 certified classification,
bit3 certified Lipschitz+covering error, bit4 shared coefficient template, bit5 mirror skipped,
bit6 shared/local axis-flip transform used, bit7 empirical-only model; bits 8–10 carry the local
axis-flip transform mask (bit0 x, bit1 y, bit2 z) applied before evaluating polynomial/spectral/
wavelet templates; bits 11–23 reserved.

Coefficient layouts: constant `[a]`; linear `[a,bx,by,bz]`; quadratic
`[a,bx,by,bz,x2,xy,xz,y2,yz,z2]`; spectral `K` coefficients in ascending mode-index order for mask
bits (`mode = i + 3j + 9k`); wavelet/trilinear coefficients in ascending monomial mode bits
(`1,x,y,z,xy,xz,yz,xyz`/Haar-WHT detail modes); local primitive 13 values
`[p0..p7, center.xyz, scale, bias]` where `p0..p7` follow the primitive dictionary (plane uses
normal xyz + offset); composed analytical 27 values `[primitive1 13, primitive2 13, smoothK]`.
Packing is 8/16-bit signed little-endian bytes/half pairs or FP32 words as in evaluator type 5.
Coefficient templates with identical type/mask/step/quantized values are deduplicated in the pool;
transform canonicalization enables reuse across local axis reflections with exact reconstruction
(`shared` flag + transform mask). `OCTREE` `explanation` values 20–27 identify the selected model
families, 28 mirror skipped, 29 budget limited; octree gradient statistics store local model and
path Lipschitz bounds; `BOUNDS` stores empirical effective per-LOD bounds/RMS for LOD selection and
certified bounds remain in descriptor word 6.

`META` v1.3 appends after the v1.2 recursive fields: six `uint64` (`selfOptCoeffCount`,
`selfOptModelBytes`, `selfOptDescriptorCount`, `selfOptCandidateEvaluations`,
`selfOptParetoFrontierTotal`, `selfOptSharedBytesSaved`), 21 `int32` counters (shared/transformed/
symmetry-skipped nodes, eight model-family node counts, leaf/subdivided/globalCompared/
globalSubdivided/depthLimited/budgetLimited/classifiedLeaves/boundCertifiedNodes/
boundEmpiricalNodes/spectralPredCount), four `float` (`selfOptFitTimeSec`, `selfOptOptimizeTimeSec`,
`selfOptSpectralPredMAE`, `selfOptBlendDelta`), `int32` `selfOptQuantBits`, a length-prefixed
`selfOptGlobalStatus` string, and two `uint32` flags (`selfOptGlobalOptimized`,
`selfOptBudgetExhausted`). Older v1.1/v1.2 assets without this tail load with zero/default
self-optimizing metadata.

Loader validation for evaluator type 6 additionally checks: descriptor base 16 and coefficient base
`16+10*N`; header node count equals `OCTREE` count; valid quantization bits; valid representation
id per descriptor; valid transform mask/type combinations; primitive/composed identifiers and masks;
parameter counts per family; coefficient ranges within the GPU word pool; finite positive step,
finite nonnegative bounds and certified>=empirical when flagged; total coefficient count match;
monotone nonzero parent/child relationships within node bounds; and expression presence when an
expression model is present. Malformed payloads return a descriptive error rather than crashing.

## Symbol dictionary evaluator payload (format v1.4, `FLDD` type 7)

Symbol assets reuse `OCTREE`, `BOUNDS`, optional `EXPR` (empty in normal symbol assets), `VALID`,
optional reference data and store one `FLDD` type 7 payload. The tree topology and centres are in the
existing `OCTREE` `GpuNode` array; node descriptors, dictionary entry headers and packed coefficients
all live in the FLDD word pool (`gAlg`). On disk `FLDD` may be raw or zlib-compressed (`zlibStored`
flag in the FSEC header): zlib stores the 16-word header separately followed by inflated payload word
count, blob size and compressed payload bytes; the loader inflates once into GPU words so shaders
perform random-access indexing without entropy decoding.

Header (16 words at start of `FLDD` GPU words):

| Word | Meaning |
|---:|---|
| 0 | evaluator type `7` |
| 1 | descriptor base word index (`16`) |
| 2 | dictionary base word index (`16 + 12 * nodeCount`) |
| 3 | node count (must equal `OCTREE` node count) |
| 4 | smooth octant blend band half-width `delta` (float bits, local coordinates) |
| 5 | quantization bits (`8`, `16`, `32`) |
| 6 | root node index (`0`) |
| 7 | configured max octree depth |
| 8 | coefficient base word index (`dictBase + 8 * dictCount`) |
| 9 | dictionary entry count |
| 10 | max LODs |
| 11 | coefficient pool word count (dictionary payload coefficients plus node residual/fallback coefficients starting at `word 8`; dictionary headers precede the pool) |
| 12 | reserved (0) |
| 13 | validity class (`1` = Lipschitz-bounded approximate scalar field with separate empirical/certified bounds) |
| 14–15 | reserved (0) |

Dictionary entry (8 words, at `dictBase + 8*d`):

| Word | Meaning |
|---:|---|
| 0 | family bits 0–7: `0` reconstructed normalized 4³ block, `1` sparse 3³ tensor-cosine basis; bits 8–31 flags |
| 1 | absolute coefficient pool word offset |
| 2 | coefficient count (`64` for block; `1..27` for cosine equal to popcount(modeMask)) |
| 3 | quantization step (float bits; FP32 step 1.0) |
| 4 | local Lipschitz bound (float bits) |
| 5 | 27-bit cosine mode mask (`mode = i + 3*j + 9*k`, i,j,k=0..2); 0 for block |
| 6 | intrinsic reconstruction error (float bits) |
| 7 | usage/frequency count (low 16 bits; normally <60k) |

Block coefficients are normalized physical SDF values / node half-size in xyz lattice order
`x + 4*(y + 4*z)` for `x,y,z in 0..3`; cosine coefficients are ordered in ascending mode order for
set mask bits and evaluated with `cos(pi/2*k*(u+1))` tensor products.

Node descriptor (12 words, at `16 + 12*i`):

| Word | Meaning |
|---:|---|
| 0 | `kind` bits 0–7 (`0` dict block, `1` dict cosine, `2` local 4³ block fallback, `3` quadratic polynomial fallback, `4` root coarse block fallback) \| `flags` bits 8–15 (bit0 certified outside, bit1 certified inside, bit2 certified classification, bit3 certified error bound, bit4 empirical-only, bit5 transform applied, bit6 fallback, bit7 mirror-skipped/reserved) \| `transformId` bits 16–23 (0..47 signed-axis permutation/reflection) \| `residualLayers` bits 24–27 (0..3) \| `residualKind` bits 28–31 (`0` none, `1` sparse 4³ DCT residual) |
| 1 | `symbolIndex` bits 0–15 (`0xFFFF` when not dictionary) \| `offsetX` signed byte bits 16–23 \| `offsetY` signed byte bits 24–31 (normalized offset = raw/64, range ±~1.98) |
| 2 | `offsetZ` signed byte bits 0–7 \| `amplitudeQ8` signed byte bits 8–15 (value = raw/64, positive) \| reserved bits 16–31 |
| 3 | coefficient pool word offset: `0` if no residual/fallback coefficients; dictionary residual points to 2-word 64-bit DCT mode-mask header followed by coefficient words; local/root/power fallbacks point directly to coefficient words |
| 4 | coefficient count: dictionary residual `1..64` (number of set mask modes); local block `64`; quadratic `1..10`; root block `512` (8³) or `4096` (16³) |
| 5 | quantization step (float bits; `1.0` when no coefficients) |
| 6 | local Lipschitz derivative bound (float bits, world units) |
| 7 | certified Lipschitz+covering upper bound (float bits) |
| 8 | empirical max error (float bits) |
| 9 | estimated GPU evaluation cost (float bits) |
| 10 | packed meta: bits 0–5 candidate count, bits 6–11 shortlist count, bits 12–14 decision (`0` symbol leaf, `1` symbol+residual leaf, `2` local block fallback, `3` quadratic fallback, `4` subdivided, `5` depth limited, `6` budget limited, `7` error limited), bit 15 bound type (`1` certified), bits 16–31 field Lipschitz as IEEE FP16 bits |
| 11 | rotation quaternion packed as four signed bytes `qx,qy,qz,qw` (identity `(0,0,0,127)`, normalized on decode; raw sum of squares must be >64) |

Transform evaluation order: local `u = (p - center)/half`; `a = u + offset`; signed-axis permutation
and sign flip `b = P(transformId) * a`; quaternion rotation `v = q * b * q^-1` (two cross products);
dictionary symbol `f(v)` (block trilinear or sparse cosine) scaled by `amplitude * half`; sparse
residual added in node-local `u`: `half * sum_k c_k * psi_m(u)` for active mask modes where `psi` is
the continuous orthonormal 4-point DCT-II tensor basis (`t=(u+1)*1.5`, basis `alpha_k cos(pi/4*(t+0.5)*k)`,
`alpha={0.5,0.7071,0.7071,0.7071}`), with coefficient words stored ascending mode order after the
64-bit mask header (mask word 0 = modes 0–31, word 1 = modes 32–63). Evaluation `terms` 0/1/2 selects
one-third/two-thirds/all stored coefficients. Root/local block fallbacks evaluate trilinearly directly
in node local coordinates (identity transform/amplitude); quadratic coefficients are normalized
`[c0,x,y,z,x²,xy,xz,y²,yz,z²]` multiplied by `half`, truncated by evaluation `terms` 0/1/2 (constant/
linear/full). No shader recursion is used: traversal is a bounded shared-memory stack with fast
single-path descent away from midplanes, spatial octant blending near midplanes, and temporal
coarse/fine forced-fine mixing at the first fractional activation boundary. Evaluation LOD terms and
reduced-precision half-quantization are independent of geometric LOD. Export `META` v1.4 appends after
self-optimizing fields: five `uint64` (dictionary bytes, node coefficient bytes, descriptor count,
patch count, candidate evaluations), 21 `int32` (block/cosine symbol counts, block/cosine/residual
fallback block/poly node counts, leaf/subdivided/depth-limited/budget-limited/classified/certified/
empirical counts, pruned/merged/reassigned/split counts, residual layer 1/2/3 counts), four `float`
(fit time, optimize time, blend delta, entropy bits/node), `int32` quant bits, length-prefixed
optimization-status string, and two `uint32` flags (global optimized, budget exhausted). Older
v1.1–v1.3 assets without this tail remain readable. Loader validation for type 7 checks header layout
and base arithmetic, node count and parent/child bounds, dictionary family/count/mask popcount and
coefficient ranges, descriptor kind/flags/transform/residual metadata, amplitude signs, quaternion
norm, mask/count consistency, bounds semantics (certified >= empirical), step finiteness/positivity,
root block count, coefficient pool bounds, overflow and CRC32/zlib inflate failures.

## XDF paged evaluator payload (format v1.7, `FLDD` type 15)

XDF (algorithm enum 24, evaluator type 15, `xdf`) is a parent-predicted sparse-quadratic
hierarchy stored in a directly executable, Morton-ordered page layout. Format v1.7 keeps every
earlier section, header and `META`/`CDEC` byte prefix unchanged so v1.1--v1.6 assets remain
readable; the XDF metadata fields are appended after the v1.6 neural fields and are read only
when present. XDF uses no `EXPR` instructions and no `ResidualData` records; the `OCTREE`
section mirrors the same cells for selection/validation and remains the cold metadata path.

### Header (16 words at `FLDD` payload start)

| Word | Meaning |
|---:|---|
| 0 | evaluator type `15` |
| 1 | XDF layout version (`1`) |
| 2 | maximum achieved octree depth (`0..7`) |
| 3 | max LOD count |
| 4 | page-shared quantization bits (`8`, `16` or `32` FP32) |
| 5 | smooth step-sibling blend delta (float bits, `<= 0.30`) |
| 6 | total cell count `N` (must equal `OCTREE` node count) |
| 7 | total Morton page count |
| 8 | level table base word (`16`) |
| 9 | page table base word |
| 10 | cell table base word |
| 11 | coefficient pool base word |
| 12 | maximum certified cell error bound (float bits) |
| 13 | maximum combined cell Lipschitz bound (float bits) |
| 14 | coefficient pool word count |
| 15 | root certified bound (float bits) |

### Level tables, presence bitsets, prefix ranks and page directory

For each depth `d = 0..maxDepth`, an 8-word level table at `levelTableBase + 8*d` stores
`bitOffset`, `prefixOffset`, `pageDirBase`, `pageCount`, `cellBase`, `cellCount`,
`pageIndexSpace = max(1, 8^d/64)` and reserved `0`. The page index space is `4^3 = 64` cells
per page at depth `>= 3`; a level's presence bitset has `ceil(pageIndexSpace/32)` words and is
followed by a same-size prefix-rank array containing the number of present pages before each
word (validated for monotonicity and popcount equality with `pageCount`). The page directory
stores four words per present page (ordered by ascending page index):

| Word | Meaning |
|---:|---|
| 0 | 64-bit presence mask, low 32 cells in the page |
| 1 | 64-bit presence mask, high 32 cells in the page |
| 2 | global cell index of the page's first present cell |
| 3 | page-shared quantization scale (float bits) |

Cells within each page are contiguous in Morton code order (sorted by `(depth, code)`), so the
presence masks and prefix ranks define the deterministic sparse page layout. `pageLookups` in
the runtime counters count touched cells via the direct contiguous page layout; page directories,
bitsets and ranks are validated and retained for paging/streaming and random-access inspection.

### Fixed 24-byte cell records (`6` words at `cellTableBase + 6*i`)

| Word | Meaning |
|---:|---|
| 0 | absolute GPU word offset of the cell's coefficient range in the pool |
| 1 | packed metadata: term mask bits 0--9, coefficient count bits 10--13, flags bits 14--16, page index bits 17--31 (15-bit) |
| 2 | certified full-path error bound over the expanded cell (float bits) |
| 3 | combined Lipschitz bound (float bits) |
| 4 | page-shared dequantization scale (float bits; `1.0` for FP32) |
| 5 | first child global cell index for internal cells (children stored contiguously in octant order 0--7), `-1` for leaves |

Cell flags: bit0 internal, bit1 certified outside (positive sign interval), bit2 certified inside
(negative sign interval), bit3 budget-limited, bit4 near-surface. Internal cells cannot carry a
certified leaf sign flag, and outside/inside flags are mutually exclusive. `OCTREE` nodes mirror
the same indices; `explanation` uses XDF codes 50 (base), 51 (leaf), 52 (subdivided), 53
(budget-limited), 54 (certified outside) and 55 (certified inside). `BOUNDS` stores the empirical
effective per-LOD bounds/RMS for selection while the certified bounds live in the cell records
and `OCTREE` gradient/curvature statistics store the path Lipschitz/empirical maxima.

### Model and coefficient packing

Each cell stores the residual relative to its parent as a masked ten-term monomial polynomial in
local coordinates `u = (p - c)/h`:
`[1, x, y, z, x^2, xy, xz, y^2, yz, z^2]`. Only coefficients whose term-mask bit is set are
stored (ascending term index, no gaps inside a cell's range); `coeffCount == popcount(mask)`.
Quantization is shared per page: `scale = maxAbs(page) / (2^(b-1)-1)` for `b = 8/16`, or `1.0`
with raw FP32 words for `b = 32`. Packed words store signed two's-complement values (16-bit: low
half even coefficient, high half odd; 8-bit: four little-endian bytes). Validation checks every
header base, level/table bound, bitset/prefix consistency, page mask/cell range, cell mask and
count, bounds finiteness/sign, page scale positivity, coefficient range, child-base contiguity,
parent links and `OCTREE` consistency; malformed payloads return a descriptive error.

### Runtime evaluation

`shaders/common/xdf_field.glsl` evaluates the paged layout in a bounded iterative state-carrying
DFS (stack depth 8, no shader recursion). It carries value, analytic gradient, certified error and
Lipschitz bound down the hierarchy; local coordinates outside a cell face use a bounded `C^1`
extension (`|u_ext| <= 1.08`); cells within smoothstep blend delta of a midplane are blended with
explicit `d(weight)/dp` gradient and error/Lip terms. Normals reuse the same analytic gradient
(one traversal instead of four finite-difference taps), and conservative sphere tracing uses the
certified error bound and combined Lipschitz bound. LOD cutoffs activate cells up to the stored
level depth; evaluation term budgets (`terms = 0/1/2`) truncate to constant/linear/quadratic
terms and reduced precision half-quantizes decoded coefficients. `META` v1.7 appends after the
v1.6 neural fields: six `uint64` (`xdfPages`, `xdfCells`, `xdfInternalCells`, `xdfLeafCells`,
`xdfCoeffCount`, `xdfCoeffWords`), six `int32` (`xdfQuantBits`, `xdfMaxDepth`, `xdfMaxLods`,
`xdfClassifiedOutside`, `xdfClassifiedInside`, `xdfBudgetLimited`), four `float` (`xdfBlendDelta`,
`xdfMaxCertBound`, `xdfMaxLip`, `xdfEmpiricalMax`) and `double` `xdfBuildTimeSec`; `CDEC` receives
the same fields. Older assets without the tail load with zero/default metadata.

## Extensibility

* Add new section tags: older readers skip them.
* Add optional fields inside existing sections only by bumping the section version; required
  sections with unsupported versions are rejected.
* Bump major header version for incompatible layout changes.

## Validation inside the loader

Magic, major version, CRC32, required sections (`INFO`, `EXPR`, `OCTREE`), supported LOD count
(≤ 8), truncation, expression-chain shape, and presence of `FLDD` for nonzero evaluator types are
verified; failures return a descriptive error rather than crashing. Missing trailing v1.2/v1.3/v1.4 metadata fields in older assets are tolerated; self-optimizing and symbol FLDD payloads are validated as described above.

## Multi-codec extensions (format v1.5, `FLDD` evaluator types 8–13, `CDEC`)

Format v1.5 keeps the 20-byte header, CRC32, section framing and `META` layout unchanged
(v1.1–v1.4 assets load without modification). FLDD payloads for evaluator types 8–13 are
stored on disk in their compact **disk** form; the loader validates the disk words and
deterministically reconstructs the GPU runtime payload/cache at load time. Runtime caches are
not serialized. Section `CDEC` (tag `0x43444543`, version 1) is optional and appears after
`FLDD`; old loaders skip it as an unknown optional section.

### Optional `CDEC` section (version 1)

Little-endian fields, in order:

| Field | Type | Meaning |
|---|---|---|
| registryVersion | string (`u32 len + bytes`) | codec registry version (`multi-codec-1`) |
| evaluatorType | int32 | FLDD evaluator type (0–15; v1.7 adds XDF type 15) |
| codecName | string | registry algorithm name |
| diskBytes, runtimeBytes, descriptorBytes, payloadBytes, poolWords, blockCount | uint64 ×6 | codec byte/word accounting |
| quantBits, blockSize, maxLods, layerCount, maxRank | int32 ×5 | quantization/block/LOD metadata |
| transform, wavelet, boundaryMode, textureFormat, runtimeMode | strings ×5 | codec configuration summary |
| bc4UnormSupported, bc4SnormSupported, formatFallbackUsed | uint32 flags ×3 | BC4 device capability query and fallback |
| predictorUses[5] | int32 ×5 | first/linear/gradient/second/auto predictor usage |
| rleBlocks, sparseBlocks | int32 ×2 | predictive/transform sparsity statistics |
| adaptiveRegionsAnalyzed … adaptiveBestError, adaptiveStatus | typed fields | adaptive regions/leaves/subdivided/budget/depth/fallback counts, candidate/Pareto totals, 10 codec-family counts, dictionary entries/bytes, descriptor/pool/runtime bytes, assignment count, search/optimize times, best error and status string |

`CDEC` is metadata only; missing `CDEC` in older assets yields defaults derived from `META`
and `FLDD`. Strings are UTF-8 bytes without NUL; all lengths are checked by the loader.

### Shared runtime cache layout (types 8, 9, 11, 12-cache)

The runtime `gpuWords` header is 16 words:

| Word | Meaning |
|---:|---|
| 0 | evaluator type (8 predictive, 9 block transform, 11 lifting wavelet, 12 tensor train cache) |
| 1 | grid dimension `dim` |
| 2 | block size `B` |
| 3 | blocks per axis |
| 4 | number of progressive LOD layers |
| 5 | quant bits / source precision metadata |
| 6–11 | float bits of grid minimum (x,y,z) and maximum (x,y,z) |
| 12–14 | reserved (0) |
| 15 | bit 31 = runtime cache marker (`0x80000000`); type 12 cache also sets bit 1 |

Words 16… hold `numLods` packed FP16 grids, each `dim³` samples in x-fastest order
(two halfs per 32-bit word, low half = even sample index, high half = odd index). Shader
evaluation is trilinear within the selected LOD grid; a loader never trusts header counts
without bounds validation. Predictive/block/lifting/TT runtime preparation decodes the
compact disk streams into these grids; `runtimeFieldBytes` accounts for the cache size.

### FLDD type 8 — predictive (`algorithm` id 10)

Header: `w0=8`, `w1=dim`, `w2=B`, `w3=blocksAxis`, `w4=layers (1..3)`, `w5=quantBits
(8/10/12/16/24)`, `w6..11` domain bounds, `w12=descBase=16`, `w13=poolStart`,
`w14=descWords=12`, `w15` flags: bit 0 sparse blocks, bit 1 zero-run RLE, bit 2 automatic
predictor selection, bit 8 zlib-compressed pool. Descriptors start at word 16
(`12 words × blocksAxis³`):

`w0 = predictor(0 first,1 linear,2 gradient,3 second) | (rleLayerMask << 8)`,
`w1 = layerCount`, `w2..4 = per-layer stream offset+1 in pool (0 = empty)`,
`w5..7 = per-layer float step bits`, `w8 = float bias`, `w9 = float anchor`,
`w10 = packed int8 weights wx,wy,wz` (scaled by 64; linear predictor), `w11 = float max error`.
Pool words are raw residual streams or, when zlib flag is set, `[poolWords u32, blobBytes u32,
zlib bytes padded to 4 B]`; each stream is fixed-width two's-complement residuals or signed
varint `(runLength, value)` RLE pairs. Layers refine the causal reconstruction progressively.

### FLDD type 9 — block transform (`algorithm` id 11)

Header: `w0=9`, `w1=dim`, `w2=B (power of two 2..16)`, `w3=blocksAxis`, `w5=quantBits (6..24)`,
`w12=16`, `w13=poolStart`, `w14=12`, `w15`: bits 0–3 transform type (`0 DCT-II`, `1 Haar`,
`2 lifting`), bits 4–7 layer count (1..3). Disk pool starts with `B³` float32 frequency
quantization-matrix weights in `[1, 1+strength]`; each block descriptor (12 words) stores
`K`, packed cumulative layer counts `(c0|10, c1|10, c2|10)` at `w1` (value `0xFFFFFFFF` derives the deterministic layer split from `K` and layer count for dense 16³ blocks where counts exceed 1023), index stream offset
`idxOff` (`uint16` coefficient indices packed two/word), coefficient bitstream word offset
`coeffOff`, step float bits at `w4`, max error at `w5`, rms at `w6`. Coefficients are
importance-ordered selected frequencies; decoding reconstructs separable 3D inverse transform
blocks and caches FP16 grids per progressive layer.

### FLDD type 11 — lifting wavelet (`algorithm` id 13)

Same 16-word header, 12-word descriptors and sparse pool layout as type 9, with
`w4=maximum lifting levels`, `w5=quantBits`, `w15`: bits 4–7 layers, bit 11 periodic boundary (otherwise symmetric), bits 12–14 wavelet id
(`0 CDF 5/3`, `1 CDF 9/7`, `2 Haar lifting`).
Separable 1D lifting passes are applied along x,y,z; sparse coefficients/indices and per-layer
cumulative counts are decoded into per-layer FP16 runtime caches.

### FLDD type 10 — GPU BC4 texture (`algorithm` id 12)

Direct buffer layout (disk words = runtime words): header `w0=10`, `w1=dim`, `w2=formatMode
(0 = BC4_UNORM, 1 = BC4_SNORM)`, `w3=blocksAxis=ceil(dim/4)`, `w6..11` bounds,
`w12=float affine offset bits`, `w13=float affine scale bits`, `w15` flags: bit 0 snorm,
bit 1 direct layout marker, bit 2 format fallback used. Words 16… hold
`dim × blocksAxis² × 2` words = 8 bytes per 4×4 slice block at `z,by,bx`, ordered
`(z*blocksAxis+by)*blocksAxis+bx`: byte0/byte1 endpoint values (unsigned or signed int8 for
SNORM), bytes2–7 six bytes of 48-bit little-endian 3-bit palette indices (16 texels, row-major
x+4y). Palette/decoding follows BC4 rules exactly; evaluated sample = `offset + scale *
decoded`. Constructor queries Vulkan format support (`VkFormatProperties` for
`VK_FORMAT_BC4_UNORM_BLOCK`/`SNORM_BLOCK`) and records fallback capability in `CDEC`.

### FLDD type 12 — tensor train (`algorithm` id 14)

Header: `w0=12`, `w1=dim`, `w2=B (power of two 2..16)`, `w3=blocksAxis`, `w4=numLods (1..3)`,
`w5=quantBits (8/16/32)`, `w6..11` bounds, `w12=16`, `w13=poolStart`, `w14=12`, `w15` bit0 =
cache runtime requested (0 = direct). Each block descriptor (12 words): `w0 = r1 |
(r2<<8)`, `w1 = coreOffset in pool`, `w2 = core scale float bits`, `w3 = max error`,
`w4 = rms error`; remaining words reserved. Pool holds packed quantized TT cores:
`g1[B×r1]`, `g2[r1×B×r2]`, `g3[r2×B]` in that order (signed fixed-point for 8/16-bit,
float bits for 32-bit), same scale per block. Runtime direct mode stores dequantized cores as
32-bit float bits with header `w5=32`, `w15=2`, `poolStart=16+12*blocks` (no cache marker).
Runtime cache mode reconstructs per-LOD grids using rank caps `ceil(r*(lod+1)/numLods)` and
the shared cache layout. Direct shader contraction evaluates the 8 trilinear corners with
active rank loops bounded to `r ≤ B`.

### FLDD type 13 — adaptive multi-codec (`algorithm` id 15)

Compact disk header (16 words): `w0=13`, `w1=descBase=16`, `w2=dictBase=16+16*N`,
`w3=nodeCount N`, `w4=blendDelta float bits`, `w5=quantBits (8/16/32)`, `w6=root(0)`,
`w7=maxDepth (0..8)`, `w8=dictionaryCount D`, `w9=diskPoolBase=dictBase+32*D`,
`w10=maxLods`, `w11=diskPoolWords`, `w12..15=0` (reserved/status). Layout:
16-word header | `N × 16-word` node descriptors | `D × 32-word` dictionary entries
(64 normalized FP16 lattice values each) | disk payload pool.

Node descriptor (16 words): `w0 = codec(0..9) | decisionCode<<8 | boundType<<12 | flags<<16`
(codec: 0 analytical,1 hybrid,2 recursive,3 predictive,4 block_transform,5 gpu_texture,
6 lifting_wavelet,7 symbol,8 tensor_train,9 direct_fallback; flags: class outside/inside bit0/1,
certified class bit2, certified error bit3, parent-predicted bit4, fallback bit5, budget-limited
bit6, depth-limited bit7); `w1=payloadOffset` (relative disk pool word offset; runtime absolute),
`w2=payloadWordCount`, `w3=parameters/aux` (symbol `dictionaryIndex|transformId<<16`, otherwise
quantized params), `w4,w5=float parameter bits` (recursive/hybrid step; symbol amp/bias; BC4
offset/range; direct/predictive step/bias), `w6=localLip`, `w7=certifiedBound`,
`w8=empiricalMaxError`, `w9=evalCost`, `w10=storageBytes`, `w11=rmsError`,
`w12=aux2` (block K, symbol residual K, or TT `r1 | r2<<8`), `w13 = coeffCount | candidateCount<<16 |
paretoCount<<24`, `w14=aux3` (predictive weights or symbol residual coefficient step bits), `w15=reserved`.
Disk payloads per codec: analytical empty; hybrid/recursive 10 packed quantized polynomial
coefficients; predictive 64 signed int8 causal residuals; block_transform `((K+1)/2)` index
words + `K` quantized coefficients; gpu_texture 8 words (4×4×4 local BC4 blocks);
lifting_wavelet sparse indices + coefficients (reconstructed to 64-half lattice at runtime);
symbol optional shared dictionary reference with optional sparse cosine residual payload (same index + quantized-coefficient packing as block_transform, K in descriptor w12 and step in w14; empty when K=0); tensor_train quantized TT cores for 4³ local tensor;
direct_fallback 16 words of 64 int8 quantized values plus step.

Runtime preparation (`prepareAdaptiveRuntime`) deterministically expands the disk payloads to
absolute-offset runtime payloads in the same header/descriptor/dictionary layout (no disk
payload re-encoding): hybrid/recursive 10 float32 coefficient words; predictive/lifting/direct
32 words of packed FP16 normalized 4³ lattice; block_transform packed indices + K float32
coefficients; BC4 8 direct block words; TT dequantized float32 cores; symbol optional packed indices + float32 cosine residual coefficients; analytical none.

**Adaptive 2.0 payload version 2 (backward compatible with v1):** `w15` low 31 bits store the
payload version (`0`/v1 for legacy assets, `2` for Adaptive 2.0; bit 31 remains the runtime-prepared
marker on the GPU copy). In v2 `w12=layoutMetadataOffset` (0 when absent), `w13=layoutMetadataWords`
(0 when absent), `w14=layoutFlags` (bit0 homogeneous 256-word execution grouping, bit1 Morton /
depth-first ordered hierarchy, bit2 gradient/blending safety, bit3 LOD-aware schedule, bit4 compact
aligned pages). Node descriptor flag bits 9..15 add C1-blended, gradient-safe, topology-safe,
quantization-safe, conservative-fallback, grouped-page and LOD-aware markers. For hybrid/recursive
nodes `w13` low 16 bits hold the active polynomial term count (1 constant, 4 linear, or 10
quadratic; the ten stored coefficient slots remain wire-compatible with v1). Layout metadata is a
12-word header (`ADP2` magic `0x41445032`, version 2, layout flags, page words=256, page count,
family count, homogeneous page count, padding words, hot payload bytes, descriptor bytes,
dictionary bytes, reserved) followed by 6 words per page: codec family, page start relative to the
payload pool, payload words, page span words, node count and unique quantization-scale count.
Pages never mix codec families; payloads are sorted by `(codec, wordCount, node)` and aligned to
256-word (1 KB) boundaries with zero padding counted in the header. The runtime payload is repacked
with the same homogeneous-page policy into a second layout metadata block after the runtime pool.
Disk descriptors carry relative pool offsets; runtime descriptors carry absolute FLDD word offsets.
Validation checks the version, magic, page table bounds, page ranges and descriptor/payload bounds;
legacy v1 headers (`w12=0,w13=1,w14=0,w15=0`) and legacy `adaptive.sdfc` assets remain valid.

The adaptive shader performs bounded iterative traversal over the OCTREE `GpuNode` hierarchy
(shared stack, no recursion), smooth midplane octant blending and transition activation;
per-node evaluation dispatches to the selected codec, including parent-predicted recursive
ancestor chains bounded by maxDepth. Descriptor bounds and payload offsets are range-checked by
both disk validation and load-time reconstruction. Smoothstep blending uses the partition of unity
and weight derivatives in the optional `SDFC_ADAPTIVE_GRADIENT` gradient path; production normals
use tetrahedral field differences of the smoothstep-blended field, while the builder/full report
also implements the exact weighted gradient formula for certification and the production XDF
runtime implements the same blend-gradient rule directly.

## Neural evolutionary / Neural LOD Mimic evaluator payload (format v1.6, `FLDD` type 14)

Neural-evolutionary and per-octree-LOD neural-mimic assets share the same `FLDD` type-14 layout
(algorithm enum 17 distinguishes `neural_lod_mimic` with `transform=imported-neural-lod-mimic` or
`neural-lod-mimic-hierarchy`; enum 18 distinguishes `neural_lod_mimic_normal` with
`transform=imported-neural-lod-mimic-normal` or `neural-lod-mimic-normal-hierarchy`; enum 19
distinguishes `neural_lod_mimic_lipschitz` with `transform=imported-neural-lod-mimic-lipschitz`
or `neural-lod-mimic-lipschitz-hierarchy`; enum 20 distinguishes
`neural_lod_mimic_lipschitz_interp` with `transform=imported-neural-lod-mimic-lipschitz-interp`
or `neural-lod-mimic-lipschitz-interp-hierarchy`; enum 21 distinguishes
`neural_evolutionary_lod_mimic` with `transform=imported-neural-evolutionary-lod-mimic` or
`neural-evolutionary-lod-mimic-hierarchy`; enum 22 distinguishes
`neural_evolutionary_mixed_lod_mimic` with
`transform=imported-neural-evolutionary-mixed-lod-mimic` or
`neural-evolutionary-mixed-lod-mimic-hierarchy`, and `neural_evolutionary_skeleton_lod_mimic` with
`transform=imported-neural-evolutionary-skeleton-lod-mimic` or
`neural-evolutionary-skeleton-lod-mimic-hierarchy`). All reuse the existing
`OCTREE`/`BOUNDS` sections for the spatial hierarchy
and store all executable analytical content in `FLDD` evaluator type 14. Format v1.6 keeps the
20-byte header, section framing, CRC32 and all earlier `META` bytes unchanged; the neural statistics
are appended to `META` and the optional `CDEC` section is populated with codec metadata. The
trainer's compact `.nevs` artifact contains a 96-byte `NEVS` v1 header (magic, version, JSON
metadata byte length, FLDD word count, node count, max LODs, fp32 blend delta, max depth, root
bounds, eight LOD depth cutoffs, flags, reserved32), followed by the JSON metadata, the FLDD words
and one record per octree node (`center vec3`, `half`, `parent`, `firstChild`, `depth`, `flags`,
`maxAvailableLod`, `primitiveCount`, `explanation`, `empiricalError`, `certifiedBound`, `evalCost`
and per-LOD `errorBounds[]`/`rmsErrors[]`). JSON `model.json` stores the same trees for
inspection and independent Python evaluation. The Lipschitz-constrained variant additionally
stores the conservative ellipsoid fold bit, linear-blend header flag, residual safety scale and
blended-field gradient audit (`grad max/p99/mean|grad-1|/violation fraction`) plus the exported
conservative descriptor `lip` in its JSON training metadata; the interpolation-aware extension
(enum 20) keeps the identical FLDD/NEVS layout, uses the interpolation-optimized LOD cutoff
schedule 0/2/3/4/5/6 and smoothstep C1 spatial blending (blend flag clear, temporal adjacent-LOD
field blending remains linear), and adds interpolation objective configuration, before/after
continuous LOD interpolation metrics and an interpolated-field gradient audit to the JSON
metadata, with the conservative descriptor `lip` covering endpoints and interpolated fields.
`NEVS` header v1 and FLDD layout stay unchanged and backward compatible.

### FLDD header (16 words)

| Word | Meaning |
|---:|---|
| 0 | evaluator type `14` |
| 1 | node descriptor base word index (`16`) |
| 2 | instruction base word index (`16 + 12 * nodeCount`) |
| 3 | node count (must equal `OCTREE` node count) |
| 4 | dictionary entry base word index (`instrBase + 4 * instrCount`) |
| 5 | parameter quantization bits (`16` half pairs or `32` float words) |
| 6 | root node index (`0`) |
| 7 | maximum achieved octree depth |
| 8 | dictionary entry count `D` (`0..512`) |
| 9 | instruction count `I` |
| 10 | max LODs |
| 11 | parameter pool base word index (`dictBase + 8 * D`) |
| 12 | parameter pool word count (`poolBase + poolWords == total FLDD words`) |
| 13 | validity class (`1`) |
| 14 | smooth octree blend delta (float bits; default 0.04) |
| 15 | flags: bit0 dictionary present, bit1 32-bit parameter pool, bit2 linear octree blending (Lipschitz mode) |

### Node descriptors (12 words each, at word `16 + 12 * i`)

| Word | Meaning |
|---:|---|
| 0 | bits 0–7 model kind (`0` absolute expression, `1` inherit parent, `2` relative additive correction); bits 8–15 flags (`bit0` leaf, `bit1` subdivided, `bit2` depth-limited, `bit3` budget-limited, `bit4` certified bound, `bit5`/`bit6` conservative class inside/outside, `bit7` C1 compact-support residual window applied to the node correction — used by Lipschitz-mode ablation exports) |
| 1 | instruction start word index (absolute word index in the FLDD word array) |
| 2 | instruction count (0 for kind 1; 1..96 for expression nodes) |
| 3 | local/path Lipschitz estimate (float bits) |
| 4 | empirical max error (float bits) |
| 5 | certified/effective upper bound (float bits, `>=` empirical) |
| 6 | estimated evaluation cost (float bits) |
| 7 | primitive instruction count in this node's tree |
| 8 | dictionary-reference instruction count in this node's tree |
| 9 | packed metadata: bits 0–7 candidate count, bits 8–15 Pareto count, bits 16–23 decision/explanation code, bits 24–31 bound type (`0` empirical, `1` certified) |
| 10 | estimated storage bytes (float bits) |
| 11 | reserved (0) |

### Instructions (4 words each, at absolute word index `instrStart + 4 * j`)

Word 0 opcode: `0` primitive leaf, `1` dictionary reference, `2` union, `3` intersect, `4`
subtract, `5` smooth union, `6` smooth intersect, `7` smooth subtract, `8` additive field
combination, `9` polynomial residual, `10` local polynomial-template reference (EHSC extension,
backward compatible). Word 1 is either the parameter-pool offset (leaves), the float-bit
smoothness radius `k` (operators), or for opcode 10 the float-bit scale. Word 2 is the primitive
type (`0..8`), dictionary index (`1` and `10`), or polynomial coefficient count (`1..10`). Word 3
is fold flags (leaves), reserved (operators), or for opcode 10 the float-bit normalized bias.
For type-14 primitive fold flags, bit 6 is radial folding and bit 7 (`128`) selects the
conservative 1-Lipschitz ellipsoid SDF `(||q/r|| - 1) * min(r)` (same zero surface, gradient
norm `<= 1` everywhere) used by `neural_lod_mimic_lipschitz`, `neural_lod_mimic_lipschitz_interp`, `neural_evolutionary_lod_mimic`, `neural_evolutionary_mixed_lod_mimic` and `neural_evolutionary_skeleton_lod_mimic`; bits 0–5 retain mirror/repeat
semantics. In `neural_evolutionary_mixed_lod_mimic` the LOD-0 root is a smooth union/subtraction of
all nine basic primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone,
torus, plane) with per-primitive non-uniform `scale`, quaternion rotation, center, shape, amplitude
and bias; ellipsoids use fold bit 128 and the other exact primitive SDFs are scaled by `min(scale)`,
so every root primitive is 1-Lipschitz after amplitude capping. In
`neural_evolutionary_skeleton_lod_mimic` the LOD-0 root is a smooth union/subtraction of 25
skeleton-anchored shapes using the same nine basic primitive types (4 ellipsoids, 3 rounded boxes,
9 capsules, 1 sphere, 3 cones, 1 cylinder, 2 boxes, 1 torus, 1 plane) with per-primitive
non-uniform scale and quaternion rotation; the shape centers are constrained within a bounded
offset (`0.12`) of their bone anchors and the skeleton itself is serialized in the trainer model
directory as `skeleton.json` and `skeleton.overlay` (not required by the runtime asset; render/animate
accept `--skeleton-overlay PATH` for the CPU post-process visualization). Type-14 node descriptor flag bit 7, when set, multiplies a residual correction by the
compact-support window that is exactly zero with zero gradient in the `1 - 2*blendDelta` outer
blending band, so octree blending introduces no gradient spikes; non-constrained assets leave
the bit clear and retain smoothstep blending.
Per-node instruction trees are validated to reduce from an empty stack to exactly one value with
stack depth at most 16. Primitive leaves consume 24 parameter slots in the order center3, quat4,
scale3, amplitude, bias, shape8, foldParams4; dictionary references consume 16 slots (center3,
quat4, scale3, amplitude, bias, foldParams4); polynomial residuals consume 10 coefficients
`[c0, cx, cy, cz, cx2, cxy, cxz, cy2, cyz, cz2]` in normalized node coordinates. Opcode 10
consumes no parameter slots and evaluates `nodeHalf * (scale * poly_template(u) + bias)` with
`u = (p - nodeCenter) / nodeHalf`; its dictionary index must reference a kind-2 polynomial
template.

### Dictionary entries (8 words each)

`w0 = kind | flags<<8 | version<<16`, `w1` instruction word start, `w2` instruction count, `w3`
bounding radius, `w4` error estimate, `w5` Lipschitz estimate, `w6 = usage | complexity<<16`,
`w7` reserved. Three dictionary kinds are accepted (backward compatible with v1.6):

- kind `0` (legacy primitive template): exactly one primitive instruction;
- kind `1` (EHSC composite expression): 1--32 stack-balanced instructions using primitives,
  CSG/smooth/add operators or polynomial leaves, with no nested dictionary references;
- kind `2` (EHSC residual polynomial template): exactly one polynomial instruction (`OP_POLY`)
  with 10 normalized coefficients, referenced by opcode 10.

Dictionary entries cannot reference other dictionary entries (including opcode 10). The stored
compact payload is validated on load; for GPU upload the runtime deterministically lowers opcode
10 into an equivalent `OP_POLY` instruction with folded coefficients and instantiates kind-1
composite references into the caller's transformed primitive/operator instructions. This runtime
cache keeps the bounded non-recursive type-14 shader on standard opcodes while the serialized
FLDD bytes stay compact and backward compatible. GPU lowering requires kind-1 composite
references to use zero fold flags and uniform positive scale; arbitrary finite rotation quaternions
are supported through quaternion composition at template lowering (and rotation is exercised by
the integration tests). Folded or non-uniform-scale composite references are rejected
descriptively.
Invalid kinds, counts, references or non-finite scale/bias values are rejected descriptively by
loaders.

### Parameter pool

For 16-bit quantization each 32-bit word stores two IEEE half values (even slot low half, odd slot
high half); for 32-bit quantization each word is one IEEE float bit pattern. Slot indices in
instructions are parameter-slot indices, not byte offsets. The runtime requires all node
instructions, primitive/dictionary parameter ranges, polynomial coefficient counts, dictionary
entries, bounds, parent indices and child ranges to be in range; malformed headers, descriptor
kinds, opcodes, stack imbalances, parameter overflows and truncated/trailing payloads are rejected
descriptively after CRC validation. `META` appends (v1.6) neural primitive/instruction/dictionary
counts, node/leaf/subdivided/depth statistics, generation/population/Pareto counts, training time,
error-map maximum, neural guidance ablation delta, model source (`0` built-in, `1` trainer),
quantization bits and selection/format/coordinate strings. For `neural_lod_mimic`, `neural_lod_mimic_normal`, `neural_lod_mimic_lipschitz`, `neural_lod_mimic_lipschitz_interp`, `neural_evolutionary_lod_mimic`, `neural_evolutionary_mixed_lod_mimic` and `neural_evolutionary_skeleton_lod_mimic` the same
fields carry the per-LOD distillation metadata written by
`train-lod-mimic`/`train-lod-mimic-normal`/`train-lod-mimic-lipschitz`/`train-lod-mimic-lipschitz-interp`/`train-neural-evolutionary-lod-mimic`/`train-neural-evolutionary-mixed-lod-mimic`/`train-neural-evolutionary-skeleton-lod-mimic`; the per-student
network weights and loss histories stay in `models/rabbit_lod_mimic/training_summary.json` and
are never serialized into the runtime asset.
