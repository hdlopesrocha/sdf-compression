#pragma once
#include "../core/Vulkan.hpp"
#include "../mesh/GpuBvh.hpp"
#include "Representation.hpp"
#include <vector>
#include <string>

namespace sdfc {

struct FitSample {
    Vec3 pos;
    float weight = 1.0f;
    float ref = 0.0f;
};

struct PrimitiveDiscoveryResult {
    Expression expr;
    float initialLoss = 0.0f;
    float finalLoss = 0.0f;
    int batchEvaluations = 0;
    int greedyAccepted = 0;
    int pruned = 0;
    double timeSec = 0.0;
    std::vector<std::string> log;
};

class PrimitiveDiscovery {
public:
    void init(VulkanContext& ctx);
    void destroy();
    PrimitiveDiscoveryResult run(GpuReference& ref, const CompressionConfig& cfg,
                                 const SymmetryInfo* symmetry = nullptr);

private:
    VulkanContext* ctx = nullptr;
    ComputePipeline pipeEvalSamples, pipeEvalBatch;
    bool ready = false;

    GpuBuffer samplePosBuf, sampleRefBuf;
    GpuBuffer defsBuf, instsBuf, opsBuf, viewsBuf, lossBuf, sampleOutBuf;
    VkDescriptorSet evalSamplesSet = VK_NULL_HANDLE, evalBatchSet = VK_NULL_HANDLE;

    static constexpr int kMaxCand = 64;
    static constexpr int kFlatDefCap = 4096;
    static constexpr int kFlatInstCap = 4096;
    static constexpr int kFlatOpCap = 8192;

    int sampleCount = 0;
    std::vector<FitSample> samples;

    void uploadSamples();
    int evaluateBatch(const std::vector<Expression>& candidates, float delta, std::vector<float>& losses);
    void evaluateValues(const Expression& expr, std::vector<float>& values);
};

// Exposed for tests / expression utilities
Expression buildExpressionFromSpecs(const std::vector<struct PrimSpec>& specs);

} // namespace sdfc
