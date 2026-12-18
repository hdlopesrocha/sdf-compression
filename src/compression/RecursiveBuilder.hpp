#pragma once
#include "Representation.hpp"
#include "../mesh/GpuBvh.hpp"
#include "Spectral.hpp"
#include <string>
#include <vector>

namespace sdfc {

struct RecursiveBuildResult {
    OctreeData tree;
    AlgorithmData alg;
    bool usesExpression = false;
    uint64_t coefficientCount = 0;
    uint64_t modelDescriptorCount = 0;
    uint64_t coefficientBytes = 0;
    int certifiedLeaves = 0;
    int classifiedLeaves = 0;
    int budgetLimitedLeaves = 0;
    int modelNodeCounts[5] = {0, 0, 0, 0, 0}; // constant, linear, quadratic, spectral, expression
    double buildTimeSec = 0.0;
    std::vector<std::string> log;
};

// Recursive parent-predicted SDF compressor. Uses the existing GPU reference SDF grid
// (GpuReference::gridHostCache / sampleGridCPU) as the reference evaluator and optional
// GPU-discovered primitive expression graph as an analytical root candidate.
bool buildRecursiveAlgorithm(GpuReference& ref, const CompressionConfig& cfg, const Expression& expr,
                             const SpectralInfo& spectral, RecursiveBuildResult& out,
                             std::string* errOut = nullptr);

// CPU expression evaluator shared with the recursive analytical root candidate.
float evalExpressionCpu(const Expression& expr, const Vec3& p);
// CPU primitive SDF evaluator shared by local candidate fitting in the self-optimizing algorithm.
float evalPrimitiveSdfCpu(const PrimitiveDef& d, const Vec3& q);

} // namespace sdfc
