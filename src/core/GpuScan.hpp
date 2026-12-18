#pragma once
#include "Vulkan.hpp"
#include <cstdint>

namespace sdfc {

// GPU exclusive prefix sum for uint32 arrays using block-local scans + block scan +
// offset add. No global atomics. Block size is 1024 elements.
class GpuScan {
public:
    VulkanContext* ctx = nullptr;
    uint32_t capacity = 0;
    ComputePipeline pLocal, pBlocks, pAdd;
    GpuBuffer localBuf, blockSums, blockOffs, totalBuf;
    VkDescriptorSet setLocal = VK_NULL_HANDLE, setBlocks = VK_NULL_HANDLE, setAdd = VK_NULL_HANDLE;
    bool ready = false;

    void init(VulkanContext& context, uint32_t maxElements);
    void destroy();
    // Synchronously runs a scan; writes exclusive prefix sums into output[0..n).
    // Returns total sum. output buffer must have capacity >= n uint32.
    uint32_t run(const GpuBuffer& input, GpuBuffer& output, uint32_t n);
};

} // namespace sdfc
