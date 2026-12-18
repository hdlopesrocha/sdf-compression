#pragma once
#include "Representation.hpp"
#include "../mesh/GpuBvh.hpp"
#include "Spectral.hpp"
#include <string>
#include <vector>

namespace sdfc {

struct SymbolBuildResult {
    OctreeData tree;
    AlgorithmData alg;
    uint64_t dictBytes = 0;
    uint64_t coeffBytes = 0;
    uint64_t descriptorCount = 0;
    uint64_t patchCount = 0;
    uint64_t candidateEvals = 0;
    int blockSymbols = 0, cosineSymbols = 0;
    int blockNodes = 0, cosineNodes = 0, residualNodes = 0;
    int fallbackBlockNodes = 0, fallbackPolyNodes = 0;
    int leafNodes = 0, subdividedNodes = 0;
    int depthLimited = 0, budgetLimited = 0;
    int classifiedLeaves = 0, boundCertifiedNodes = 0, boundEmpiricalNodes = 0;
    int prunedSymbols = 0, mergedSymbols = 0, reassignedNodes = 0, splitSymbols = 0;
    int residualLayer1 = 0, residualLayer2 = 0, residualLayer3 = 0;
    float fitTimeSec = 0.0f, optimizeTimeSec = 0.0f;
    float blendDelta = 0.0f, entropyBits = 0.0f;
    int quantBits = 16;
    bool globalOptimized = false;
    bool budgetExhausted = false;
    std::string globalStatus = "not_run";
    std::vector<std::string> log;
};

// JPEG-inspired learned SDF symbol dictionary compressor. Discovers reusable normalized
// local SDF patterns from the reference grid, encodes octree regions with reusable symbol
// references + signed-permutation transforms/offsets/amplitude, optional progressive cosine
// residuals and local block/polynomial fallbacks, and packs FLDD evaluator type 7.
bool buildSymbolAlgorithm(GpuReference& ref, const CompressionConfig& cfg,
                          const SymmetryInfo& sym, const SpectralInfo& spectral,
                          SymbolBuildResult& out, std::string* errOut = nullptr);

} // namespace sdfc
