# SDFC Compressed SDF Asset Format (`.sdfc`)

## Header (20 bytes)

| Offset | Type | Field |
|---:|---|---|
| 0 | `char[4]` | Magic `"SDFC"` |
| 4 | `uint32` | Version, `major << 16 | minor` (current: `0x00010002` = 1.2; v1.1 assets remain readable) |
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
| `META` | Compression metadata | Source path, preset, coordinate system, objective weights, limits, stage timings, counts, memory sizes & ratios, symmetry/repetition/spectral flags, feasibility notes, threshold report, per-LOD validation report text, stage log lines, progressive flags, algorithm metadata (v1.1), recursive model/quantization/classification statistics (v1.2, 64 trailing bytes) |
| `VALID` | Validation metrics | Finest validation metrics record + vector of per-LOD metrics records (geometry, surface, normals, gradient, topology, runtime, threshold flag & report) |
| `REFSURF` | Optional reference samples | Count + normalized surface samples (`position vec3 + pad`, `normal vec3 + pad`) for independent validation |
| `REFGRID` | Optional reference grid | Dim, min/max bounds, count + FP32 sampled SDF grid (used by validation and debug mode 11) |
| `FLDD` | Optional algorithm field chunk | Algorithm payload: algorithm id, evaluator type, resolution, domain, band/wavelet parameters, kept counts, stored/runtime byte sizes, 16-word field header, and either raw GPU words or a zlib-compressed payload (`deflate16`). Present for `none`, `uniform16`, `deflate16`, `narrowband`, `wavelet` (evaluator types 1–4) and `recursive` (evaluator type 5, model descriptors + quantized coefficient pool); absent for expression/octree `hybrid` and `analytical` (evaluator type 0). |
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
4 narrowband, 5 wavelet, 6 deflate16, 7 recursive), evaluator type (0 expression/octree, 1 dense FP32,
2 dense FP16, 3 narrow-band bricks, 4 wavelet, 5 recursive parent-predicted tree), grid resolution,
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

## Extensibility

* Add new section tags: older readers skip them.
* Add optional fields inside existing sections only by bumping the section version; required
  sections with unsupported versions are rejected.
* Bump major header version for incompatible layout changes.

## Validation inside the loader

Magic, major version, CRC32, required sections (`INFO`, `EXPR`, `OCTREE`), supported LOD count
(≤ 8), truncation, expression-chain shape, and presence of `FLDD` for nonzero evaluator types are
verified; failures return a descriptive error rather than crashing. Missing trailing v1.2 metadata
fields in older v1.1 assets are tolerated.
