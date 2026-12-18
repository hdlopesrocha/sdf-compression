#pragma once
#include "Representation.hpp"
#include <string>
#include <vector>

namespace sdfc {

// ============================================================================
// Alternative SDF compression algorithms.
//
// Each grid-based algorithm produces an AlgorithmData payload whose GPU words
// start with a fixed 16-word header:
//
//   word 0  evaluator type: 1 = dense grid FP32, 2 = dense grid FP16,
//                           3 = narrow-band sparse bricks, 4 = sparse 3D Haar wavelet,
//                           5 = recursive parent-predicted model tree,
//                           6 = self-optimizing model discovery tree,
//                           7 = learned symbol dictionary tree
//   word 1  grid resolution dim (samples per axis; domain [gridMin, gridMax])
//   word 2  narrow-band brick size in cells (default 8)
//   word 3  narrow-band bricks per axis
//   word 4  wavelet maximum decomposition level (log2(dim))
//   word 5  float bits of wavelet root (mean) value
//   word 6..8   float bits of gridMin xyz
//   word 9..11  float bits of gridMax xyz
//   word 12,13  reserved
//   word 14 float bits of narrow-band half width
//   word 15 reserved
//
// Payload layouts:
//  * Dense FP32 (type 1): dim^3 float bit patterns starting at word 16.
//  * Dense FP16 (type 2): dim^3/2 words; each word packs two IEEE half values
//    (low half = even sample index, high half = odd sample index).
//  * Narrow-band (type 3): starting at word 16:
//      int32 lookup[bricks^3]   (0 = brick not stored, else data word offset + 1)
//      uint32 signBits[ceil(bricks^3/32)]  (bit=1 => negative / inside)
//      uint32 blocks[kept * 365]  (each brick stores 9^3 = 729 half corner values
//                                  padded to 730 halfs = 365 words; samples are
//                                  clamped to [-band, +band] for continuity)
//  * Recursive (type 5): words 16.. hold 8-word model descriptors per tree node
//    (modelType|flags, coeffWordOffset, coeffCount, stepBits, localLipBits,
//     spectralModeMask, certifiedBoundBits, empiricalErrorBits), followed by packed
//    quantized coefficient words (8/16/32-bit according to header word 5); the tree's
//    spatial hierarchy is stored in the OCTREE section/GpuNode array.
//  * Self-optimizing (type 6): words 16.. hold 10-word model descriptors per node
//    (type|flags<<8, coeffWordOffset, coeffCount, stepBits, localLipBits, auxMask,
//     certifiedBoundBits, empiricalErrorBits, evalCostBits, metadata(candidateCount,
//     paretoCount, decision, boundType)), followed by deduplicated packed quantized
//     coefficients. Tree hierarchy/centres reuse the OCTREE GpuNode array.
//  * Symbol dictionary (type 7): words 16.. hold 12-word node descriptors per
//    node, 8-word dictionary entry headers, and a packed quantized coefficient
//    pool (block/cosine symbols, residual layers, local fallbacks). Header:
//    descBase=16, dictBase=16+12*N, coeffBase=dictBase+8*D, nodeCount, dictCount,
//    quantBits, blendDelta, maxDepth, maxLods, poolWords, validity class.
//  * Wavelet (type 4): words 16..47 hold an 8-entry level table, 4 words per level:
//      bitOffset, prefixOffset, coeffByteBase, scaleBits.
//    bitOffset: presence bitset over parent cells (raster order), 1 bit/cell.
//    prefixOffset: running popcount before each 32-bit bitset word.
//    coeffByteBase: absolute byte offset in gAlg of the packed coefficients;
//      each kept cell stores 7 signed int8 coefficients (Walsh-Hadamard basis m=1..7),
//      dequantized as byte * scale / 127.
//    scaleBits: float bits of the per-level quantization scale (max |coefficient|).
// ============================================================================

constexpr int kAlgHeaderWords = 16;
constexpr int kAlgWaveletTableBase = 16;
constexpr int kAlgWaveletTableWords = 32;
constexpr int kAlgWaveletPayloadBase = 48;
constexpr int kAlgBrickHalfs = 9 * 9 * 9;   // 729 corner half values
constexpr int kAlgBrickWords = 365;         // 730 halfs -> 365 words

const char* algorithmName(CompressionAlgorithm a);
const char* algorithmDescription(CompressionAlgorithm a);
bool parseAlgorithm(const std::string& name, CompressionAlgorithm& out);
int algorithmEvaluatorType(CompressionAlgorithm a);

// 16-word header for expression-based assets (Hybrid / Analytical): type 0.
std::vector<uint32_t> defaultAlgHeaderWords();
// Returns asset.alg.gpuWords, or a default 16-word type-0 header if empty.
std::vector<uint32_t> packAlgWordsForAsset(const CompressedAsset& asset);

// Dense grid (NoCompression evaluatorType=1 FP32, Uniform16 evaluatorType=2 FP16,
// Deflate16 evaluatorType=2 with zlibStored=true)
bool buildDenseGridAlgorithm(const std::vector<float>& grid, int dim, const Vec3& gridMin, const Vec3& gridMax,
                             CompressionAlgorithm alg, AlgorithmData& out, std::string* errOut = nullptr);

// Sparse narrow-band brick grid
bool buildNarrowBandAlgorithm(const std::vector<float>& grid, int dim, const Vec3& gridMin, const Vec3& gridMax,
                              float bandWidth, int brickSize, AlgorithmData& out, std::string* errOut = nullptr);

// Sparse 3D Haar / Walsh-Hadamard wavelet decomposition
bool buildWaveletAlgorithm(const std::vector<float>& grid, int dim, const Vec3& gridMin, const Vec3& gridMax,
                           float threshold, int maxLods, AlgorithmData& out, std::string* errOut = nullptr);

// Per-LOD wavelet cutoffs (strictly increasing levels in 1..maxLevel, length maxLods)
std::vector<int> waveletLodCutoffs(int maxLevel, int maxLods);

// Extract the full FP32 reference grid from an uncompressed (NoCompression) asset payload
bool extractGridFromAsset(const CompressedAsset& asset, std::vector<float>& gridOut, int& dimOut);

// zlib helpers (RFC 1950/1951 deflate)
bool zlibCompressBytes(const uint8_t* data, size_t n, std::vector<uint8_t>& out);
bool zlibDecompressBytes(const uint8_t* data, size_t n, size_t expectedSize, std::vector<uint8_t>& out);

} // namespace sdfc
