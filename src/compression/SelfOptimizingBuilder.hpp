#pragma once
#include "Representation.hpp"
#include "RecursiveBuilder.hpp"
#include "../mesh/GpuBvh.hpp"
#include "Spectral.hpp"
#include <string>
#include <vector>

namespace sdfc {

struct SelfOptimizingBuildResult {
    OctreeData tree;
    AlgorithmData alg;
    bool usesExpression = false;
    uint64_t coefficientCount = 0;
    uint64_t coefficientBytes = 0;
    uint64_t modelDescriptorCount = 0;
    uint64_t candidateEvaluations = 0;
    uint64_t paretoFrontierTotal = 0;
    uint64_t sharedBytesSaved = 0;
    int sharedNodes = 0;
    int transformedNodes = 0;
    int symmetrySkippedNodes = 0;
    int modelNodeCounts[8] = {0,0,0,0,0,0,0,0}; // const,linear,quad,spectral,expr,primitive,wavelet,composed
    int leafNodes = 0, subdividedNodes = 0, globalCompared = 0, globalSubdivided = 0;
    int depthLimited = 0, budgetLimited = 0, classifiedLeaves = 0;
    int boundCertifiedNodes = 0, boundEmpiricalNodes = 0;
    int spectralPredCount = 0;
    float spectralPredMAE = 0.0f;
    float blendDelta = 0.0f;
    int quantBits = 16;
    double buildTimeSec = 0.0, fitTimeSec = 0.0, optimizeTimeSec = 0.0;
    bool globalOptimized = false;
    bool budgetExhausted = false;
    std::string globalStatus = "not_run";
    std::vector<std::string> log;
};

// Self-optimizing hierarchical SDF compressor. Fits multiple candidate representation
// families relative to ancestor models, evaluates them with consistent geometry/gradient/
// boundary/storage/evaluation-cost metrics, builds a Pareto frontier, performs bounded
// global hierarchy optimization and packs the result into FLDD evaluator type 6.
bool buildSelfOptimizingAlgorithm(GpuReference& ref, const CompressionConfig& cfg, const Expression& expr,
                                  const SymmetryInfo& sym, const SpectralInfo& spectral,
                                  SelfOptimizingBuildResult& out, std::string* errOut = nullptr);

} // namespace sdfc
