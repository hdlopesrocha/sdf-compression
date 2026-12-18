#pragma once
#include "../core/Vulkan.hpp"
#include "../mesh/GpuBvh.hpp"
#include "Representation.hpp"

namespace sdfc {

class SymmetryDetector {
public:
    void init(VulkanContext& ctx);
    void destroy();
    SymmetryInfo detect(GpuReference& ref, const CompressionConfig& cfg);
private:
    VulkanContext* ctx = nullptr;
    bool ready = false;
    ComputePipeline pEval;
    VkDescriptorSet setEval = VK_NULL_HANDLE;
    GpuBuffer partialsBuf;
};

} // namespace sdfc
