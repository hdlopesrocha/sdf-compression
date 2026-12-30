#pragma once
#include "Codec.hpp"
#include <string>
#include <vector>

namespace sdfc {

// Execution-Aware Predictive Cell Hierarchy (XDF) production representation.
// FLDD evaluator type 15: sparse per-level Morton page directories, fixed 24-byte
// cell records, page-shared quantization scales, and a packed coefficient pool.
// The runtime representation is evaluated directly by shaders/common/xdf_field.glsl.

constexpr int kXdfEvalType = 15;
constexpr int kXdfLayoutVersion = 1;
constexpr int kXdfPageCells = 64;          // Morton cells per spatial page (4^3 at depth>=3)
constexpr int kXdfLevelWords = 8;
constexpr int kXdfPageWords = 4;
constexpr int kXdfCellWords = 6;
constexpr int kXdfMaxDepth = 7; // 15-bit page index in cell meta supports up to depth 7
constexpr float kXdfMaxBlendDelta = 0.30f; // dyadic band disjointness requires delta < 1/3
constexpr float kXdfSmoothExtEps = 0.08f;  // C1 bounded local-coordinate extension beyond cell faces (|u_ext| <= 1+eps)

// Cell descriptor flags (packed into meta bits 16..31).
enum XdfCellFlags : uint32_t {
    XdfFlagInternal = 1u << 0,
    XdfFlagCertifiedOutside = 1u << 1,
    XdfFlagCertifiedInside = 1u << 2,
    XdfFlagBudgetLimited = 1u << 3,
    XdfFlagNearSurface = 1u << 4
};

// Layout word indices for the 16-word FLDD header.
enum XdfHeaderWord : int {
    XdfHdrType = 0,
    XdfHdrLayoutVersion = 1,
    XdfHdrMaxDepth = 2,
    XdfHdrMaxLods = 3,
    XdfHdrQuantBits = 4,
    XdfHdrBlendDelta = 5,
    XdfHdrCellCount = 6,
    XdfHdrPageCount = 7,
    XdfHdrLevelTableBase = 8,
    XdfHdrPageTableBase = 9,
    XdfHdrCellTableBase = 10,
    XdfHdrCoeffPoolBase = 11,
    XdfHdrMaxCertBound = 12,
    XdfHdrMaxLip = 13,
    XdfHdrCoeffPoolWords = 14,
    XdfHdrRootCertBound = 15
};

struct XdfCellInfo {
    bool ok = false;
    int depth = 0;
    uint32_t code = 0;
    int termMask = 0;
    int coeffCount = 0;
    uint32_t flags = 0;
    int coeffWordOffset = 0;
    int childBase = -1;
    float certBound = 0.0f;
    float combinedLip = 0.0f;
    float pageScale = 1.0f;
    int pageIndex = 0;
    std::vector<float> coeffs; // decoded active coefficients in ascending term order
};
bool decodeXdfCell(const CompressedAsset& asset, int cellIndex, XdfCellInfo& out);
bool xdfCostAtLod(const CompressedAsset& asset, int lod, uint64_t& hotBytesOut, uint64_t& coldBytesOut);

bool validateXdfConfig(const CompressionConfig& cfg, std::string* err);
bool buildXdfAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err);
bool validateXdfPayload(const CompressedAsset& asset, std::string* err);
bool prepareXdfRuntime(CompressedAsset& asset, std::string* err);

} // namespace sdfc
