# SDFC Compressed SDF Asset Format (`.sdfc`)

## Header (20 bytes)

| Offset | Type | Field |
|---:|---|---|
| 0 | `char[4]` | Magic `"SDFC"` |
| 4 | `uint32` | Version, `major << 16 | minor` (current: `0x00010004` = 1.4; v1.1–v1.3 assets remain readable) |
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
| `META` | Compression metadata | Source path, preset, coordinate system, objective weights, limits, stage timings, counts, memory sizes & ratios, symmetry/repetition/spectral flags, feasibility notes, threshold report, per-LOD validation report text, stage log lines, progressive flags, algorithm metadata (v1.1), recursive model/quantization/classification statistics (v1.2, 64 bytes), self-optimizing candidate/model/Pareto/sharing/optimization/bound/spectral-prediction statistics (v1.3, trailing fields) and symbol-dictionary entries/families/training/matching/fallback/residual/optimization/entropy statistics (v1.4, trailing fields) |
| `VALID` | Validation metrics | Finest validation metrics record + vector of per-LOD metrics records (geometry, surface, normals, gradient, topology, runtime, threshold flag & report) |
| `REFSURF` | Optional reference samples | Count + normalized surface samples (`position vec3 + pad`, `normal vec3 + pad`) for independent validation |
| `REFGRID` | Optional reference grid | Dim, min/max bounds, count + FP32 sampled SDF grid (used by validation and debug mode 11) |
| `FLDD` | Optional algorithm field chunk | Algorithm payload: algorithm id, evaluator type, resolution, domain, band/wavelet parameters, kept counts, stored/runtime byte sizes, 16-word field header, and either raw GPU words or a zlib-compressed payload (`deflate16`). Present for `none`, `uniform16`, `deflate16`, `narrowband`, `wavelet` (evaluator types 1–4), `recursive` (evaluator type 5), `self_optimizing` (evaluator type 6, 10-word model descriptors + deduplicated quantized coefficient pool) and `symbol` (evaluator type 7, 12-word descriptors + 8-word dictionary entries + shared quantized coefficient pool); absent for expression/octree `hybrid` and `analytical` (evaluator type 0). |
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
4 narrowband, 5 wavelet, 6 deflate16, 7 recursive, 8 self_optimizing, 9 symbol), evaluator type (0 expression/octree,
1 dense FP32, 2 dense FP16, 3 narrow-band bricks, 4 wavelet, 5 recursive parent-predicted tree,
6 self-optimizing model-discovery tree, 7 symbol dictionary tree), grid resolution,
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

## Extensibility

* Add new section tags: older readers skip them.
* Add optional fields inside existing sections only by bumping the section version; required
  sections with unsupported versions are rejected.
* Bump major header version for incompatible layout changes.

## Validation inside the loader

Magic, major version, CRC32, required sections (`INFO`, `EXPR`, `OCTREE`), supported LOD count
(≤ 8), truncation, expression-chain shape, and presence of `FLDD` for nonzero evaluator types are
verified; failures return a descriptive error rather than crashing. Missing trailing v1.2/v1.3/v1.4 metadata fields in older assets are tolerated; self-optimizing and symbol FLDD payloads are validated as described above.
