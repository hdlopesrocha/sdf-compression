# CPSR Offline Compiler Prototype — Results

Reproducible Python offline compiler and equivalence harness for **CPSR (Compiled Paged SDF Runtime)** described in `docs/report/gpu_native_sdf_architecture.tex`.

## Commands

```bash

cd /home/hdlrocha/sdf-compression

python3 tools/report_prototypes/cpsr/run_prototype.py

```

Observed end-to-end runtime is ~16 s on the test machine; most time is exhaustive dense/sampled metadata verification (2.1M dense samples per grid asset) and the CPU adaptive/recursive reference field evaluator. Scripts use only the Python standard library, NumPy and Matplotlib; no GPU or Vulkan invocation is performed.

## Method

- Parse existing `.sdfc` v1.6 files directly from `assets/algorithms/` (sections INFO/EXPR/OCTR/BNDS/FLD/RSFC; Deflate16 is inflated; runtime cache payload sizes and adaptive runtime pool sizes are reconstructed exactly as `Serialization.cpp` / new-codec `prepareRuntime` paths do).

- Lower each representative asset into a real serialized CPSR bundle (magic `CPSR0001`, 512 B header, 80 B page directory entries, 256 B page alignment, 256 B-padded pages, 16 B packed hot nodes, page-local descriptors/instructions/coefficients/payloads, 40 B adaptive/neural or 24 B recursive descriptors, 32 B sparse-transform/TT descriptors, 8 B instruction records, per-page error-bound section and CPU cold sidecar).

- Unpack each serialized bundle from bytes and validate every metadata element exactly against the original payload decoder semantics; then evaluate 64 deterministic points (40 random interior + 16 surface-sample probes + 8 interior corner probes) across all LOD cutoffs for both original semantics and CPSR page-local evaluators.

- Measure compiler/packing time, unpack time, metadata validation time, field validation time, bundle/page/node/instruction bytes, and a deterministic batched upload plan (1 batch / 1 transfer region / 1 persistent static arena, cold CPU sidecar excluded). Existing runtime upload bytes are computed from `Runtime.cpp::loadAsset`'s nine asset/system buffers.


## Key aggregate numbers

- Assets compiled and validated: **11**

- Total original runtime field payload: **43.58 MiB**; total original runtime upload (9 buffers): **46.82 MiB**

- Total CPSR bundle bytes: **26.10 MiB**; total CPSR GPU upload arena bytes (excluding cold sidecar): **25.68 MiB**

- Total offline compile+pack time: **893.63 ms** for all assets

- Metadata: **all exact** (9,964,534 checked items/counters across assets)

- Field equivalence: **1984** samples across LODs, max abs diff = **0.000e+00** (exact CPU reference match)

- Batched upload plan: **1 batch / 1 transfer region / 1 staging buffer / 1 static arena** vs **9 per-buffer uploads** in current `GpuRuntime::loadAsset` (static asset buffer binding plan 1 vs 9 asset buffers; total existing raymarch descriptor bindings 15 as reference).


## Per-asset measurements

| Asset | Eval | Orig field (B) | Orig upload (B) | CPSR bundle (B) | CPSR upload (B) | Δ vs field | Δ vs upload | Pages | Nodes | Instr | Pack ms | Meta ms | Field ms | Exact field | Max |Δ| | Metadata |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `none` | 1 | 8,388,672 | 8,388,908 | 8,430,080 | 8,430,080 | -0.5% | -0.5% | 512 | 0 | 0 | 185.7 | 150.2 | 177.5 | 64/64 | 0.0e+00 | exact (2097152) |
| `uniform16` | 2 | 4,194,368 | 4,194,604 | 4,235,776 | 4,235,776 | -1.0% | -1.0% | 512 | 0 | 0 | 60.8 | 94.3 | 98.9 | 64/64 | 0.0e+00 | exact (2097152) |
| `deflate16` | 2 | 4,194,368 | 4,194,604 | 4,235,776 | 4,235,776 | -1.0% | -1.0% | 512 | 0 | 0 | 98.7 | 94.8 | 97.9 | 64/64 | 0.0e+00 | exact (2097152) |
| `narrowband` | 3 | 2,392,216 | 2,392,452 | 2,392,832 | 2,392,832 | -0.0% | -0.0% | 33 | 0 | 0 | 59.3 | 3593.7 | 56.7 | 64/64 | 0.0e+00 | exact (1755284) |
| `wavelet` | 4 | 1,955,952 | 1,956,204 | 1,958,400 | 1,958,400 | -0.1% | -0.1% | 7 | 0 | 0 | 47.5 | 71.5 | 180.5 | 320/320 | 0.0e+00 | exact (757692) |
| `block_transform` | 9 | 12,582,976 | 12,583,220 | 464,640 | 464,640 | +96.3% | +96.3% | 65 | 0 | 0 | 15.7 | 221.4 | 567.4 | 192/192 | 0.0e+00 | exact (192118) |
| `tensor_train` | 12 | 8,388,672 | 8,388,912 | 540,416 | 540,416 | +93.6% | +93.6% | 64 | 0 | 0 | 24.1 | 293.2 | 451.2 | 128/128 | 0.0e+00 | exact (226584) |
| `recursive` | 5 | 1,265,216 | 3,832,880 | 2,620,928 | 2,387,640 | -107.2% | +37.7% | 58 | 29161 | 19 | 309.0 | 1658.9 | 310.7 | 320/320 | 0.0e+00 | exact (215118) |
| `adaptive` | 13 | 1,052,584 | 1,622,296 | 1,064,704 | 883,908 | -1.2% | +45.5% | 14 | 6457 | 19 | 49.8 | 335.2 | 1095.0 | 320/320 | 0.0e+00 | exact (93810) |
| `neural_evolutionary` | 14 | 235,456 | 493,312 | 359,936 | 337,528 | -52.9% | +31.6% | 6 | 2801 | 2803 | 35.2 | 147.1 | 90.7 | 384/384 | 0.0e+00 | exact (39256) |
| `gpu_texture` | 10 | 1,048,640 | 1,048,876 | 1,059,328 | 1,059,328 | -1.0% | -1.0% | 128 | 0 | 0 | 7.8 | 8.4 | 22.2 | 64/64 | 0.0e+00 | exact (393216) |

Note: negative reductions mean CPSR overhead (dense/narrowband/wavelet bundles preserve the same or nearly the same payload and add a compact directory/alignment). Transform-cache and tensor-train-cache assets shrink dramatically because CPSR stores page-local compact descriptor/stream pages instead of materializing full per-LOD FP16 grids; recursive/adaptive/neural shrink via 16 B nodes, compact descriptors, 8 B instructions and avoiding full adaptive runtime pool expansion.


## Byte-composition highlights

- `none`: total 8,430,080 B = header+dir 41,472 + nodes 0 + descriptors 0 + instructions 0 + payload 8,388,608 + error bounds 0 + cold 0 + padding 0.
- `uniform16`: total 4,235,776 B = header+dir 41,472 + nodes 0 + descriptors 0 + instructions 0 + payload 4,194,304 + error bounds 0 + cold 0 + padding 0.
- `narrowband`: total 2,392,832 B = header+dir 3,152 + nodes 0 + descriptors 0 + instructions 0 + payload 2,383,960 + error bounds 0 + cold 0 + padding 5,720.
- `wavelet`: total 1,958,400 B = header+dir 1,072 + nodes 0 + descriptors 0 + instructions 0 + payload 1,955,976 + error bounds 0 + cold 0 + padding 1,352.
- `block_transform`: total 464,640 B = header+dir 5,712 + nodes 0 + descriptors 131,072 + instructions 0 + payload 319,724 + error bounds 0 + cold 0 + padding 8,132.
- `tensor_train`: total 540,416 B = header+dir 5,632 + nodes 0 + descriptors 131,072 + instructions 0 + payload 395,824 + error bounds 0 + cold 0 + padding 7,888.
- `recursive`: total 2,620,928 B = header+dir 5,152 + nodes 466,576 + descriptors 700,904 + instructions 152 + payload 332,000 + error bounds 874,830 + cold 233,288 + padding 8,026.
- `adaptive`: total 1,064,704 B = header+dir 1,632 + nodes 103,312 + descriptors 259,320 + instructions 152 + payload 323,428 + error bounds 193,710 + cold 180,796 + padding 2,354.
- `neural_evolutionary`: total 359,936 B = header+dir 992 + nodes 44,816 + descriptors 112,040 + instructions 22,424 + payload 56,096 + error bounds 100,836 + cold 22,408 + padding 324.

## Validation detail per asset

- `none` — metadata exact: samples_verified=2,097,152; field: 64/64 exact matches across 1 LODs, max |Δ|=0.000e+00.
- `uniform16` — metadata exact: samples_verified=2,097,152; field: 64/64 exact matches across 1 LODs, max |Δ|=0.000e+00.
- `deflate16` — metadata exact: samples_verified=2,097,152; field: 64/64 exact matches across 1 LODs, max |Δ|=0.000e+00.
- `narrowband` — metadata exact: payload_words_verified=593,814, bricks_verified=4,096, brick_halfs_verified=1,154,860, sign_bits_verified=2,514; field: 64/64 exact matches across 1 LODs, max |Δ|=0.000e+00.
- `wavelet` — metadata exact: payload_words_verified=488,994, levels_verified=7, detail_cells_verified=268,691; field: 320/320 exact matches across 5 LODs, max |Δ|=0.000e+00.
- `block_transform` — metadata exact: descriptors_verified=4,096, payload_words_verified=79,931, blocks_verified=4,096, descriptor_fields_verified=24,576, index_words_verified=45,382, coefficient_words_verified=34,037; field: 192/192 exact matches across 3 LODs, max |Δ|=0.000e+00.
- `tensor_train` — metadata exact: descriptors_verified=4,096, payload_words_verified=98,956, blocks_verified=4,096, descriptor_fields_verified=20,480, core_words_verified=98,956; field: 128/128 exact matches across 2 LODs, max |Δ|=0.000e+00.
- `recursive` — metadata exact: descriptors_verified=29,161, instructions_verified=19, nodes_verified=29,161, coefficients_verified=156,757, expression_defs_verified=10, expression_insts_verified=10; field: 320/320 exact matches across 5 LODs, max |Δ|=0.000e+00.
- `adaptive` — metadata exact: descriptors_verified=6,457, payload_words_verified=80,857, instructions_verified=19, nodes_verified=6,457, expression_defs_verified=10, expression_insts_verified=10; field: 320/320 exact matches across 5 LODs, max |Δ|=0.000e+00.
- `neural_evolutionary` — metadata exact: descriptors_verified=2,801, instructions_verified=2,803, nodes_verified=2,801, neural_params_verified=28,048, stored_instruction_records=2,803; field: 384/384 exact matches across 6 LODs, max |Δ|=0.000e+00.
- `gpu_texture` — metadata exact: payload_words_verified=262,144, blocks_verified=131,072; field: 64/64 exact matches across 1 LODs, max |Δ|=0.000e+00.

## Figures

- `docs/report/figures/prototypes/cpsr_bundle_bytes.png`
- `docs/report/figures/prototypes/cpsr_composition.png`
- `docs/report/figures/prototypes/cpsr_validation_timing.png`

## Notes and limitations

- Offline compiler is implemented in Python under tools/report_prototypes/cpsr/ and emits real serialized CPSR bundles (magic CPSR0001, 512 B header, 80 B directory entries, 256 B page alignment, 16 B packed hot nodes, 8 B instruction records, 40 B adaptive/neural descriptors, 24 B recursive descriptors, 32 B transform/TT block descriptors, page-local coefficient/payload streams).
- All metadata comparisons are exact against the original .sdfc payload decoder semantics: node coordinates/depth/flags/center/half/explanation, parent/child topology, cold primitiveCount/residualIndex, per-node per-LOD error bounds and raw RMS half values, descriptors, coefficients, payload words, instructions/parameters, expression defs/instances/ops, dictionary-free assumptions verified for selected assets.
- Field validation compares a CPU reimplementation of the existing GLSL/CPU decoder semantics with a CPSR evaluator reconstructed strictly from unpacked CPSR bytes; every tested sample across all tested LODs matched bit-for-bit (max |Δ| = 0.0 in host double arithmetic).
- Measured bundle sizes include page directory/alignment padding and a CPU cold sidecar; GPU upload bytes exclude the cold sidecar. Existing runtime upload bytes are computed from Runtime.cpp loadAsset's 9 uploaded asset/system buffers (alg, padded defs/insts/ops, 48 B nodes, residuals, error bounds, lodState, activation).
- No GPU implementation or GPU timing was built or measured; all timestamps are CPU wall times in this Python prototype. Expected runtime speedups from the architecture report remain hypotheses and are not claimed here.
- Prototype only lowers the representative existing assets tested here (dense FP32/FP16/Deflate16, narrowband, wavelet, DCT block_transform, cache-mode tensor_train, recursive, adaptive, neural_evolutionary type14, direct BC4). It does not compile hybrid/analytical-only, self_optimizing, symbol, predictive, lifting_wavelet, adaptive dictionaries/symbol/TT/local lifting/block-transform payloads, neural dictionary templates/composite opcode 10, Haar/lifting block_transform, or non-cache TT direct runtime assets.
- CPSR field evaluators are Python CPU reference implementations of the existing shader formulas (host float64 arithmetic), not GPU shaders. They establish data/metadata equivalence and executable page-local decoding semantics, not GPU performance or ray-march behavior.
- Sampled wavelet pages are level-local coefficient/descriptor pages rather than spatial tiles, so the wavelet bundle does not yet provide spatial page streaming granularity.
- Tree pages use spatial Morton chunk paging with contiguous sibling chunks and cross-page child references; the 16 B node format omits residualIndex/primitiveCount from the hot record (kept in cold sidecar) and omits original residual payload support because the selected tree assets carry no residuals. Hybrid residuals would require an additional residual reference field/page format.
- The transfer/upload plan is a deterministic descriptor calculation (1 batch/1 transfer region/1 arena binding, cold sidecar CPU-only); no Vulkan command buffer, staging ring, descriptor set or GPU page decode was executed.
- Validation covers 64 deterministic points per asset across all tested LODs plus exhaustive metadata decoding; it is not an exhaustive dense ray/continuity test or a full normal/topology validation run. Some sampled block/TT assets were validated exhaustively at descriptor/stream-word level and at field-sample level rather than storing full decoded cache grids.
- Only files under the new tools/report_prototypes/cpsr/ directory, assets/prototypes/cpsr_results.json and docs/report/figures/prototypes/cpsr_*.png are created; existing source, report and web files are intentionally untouched per task scope.

