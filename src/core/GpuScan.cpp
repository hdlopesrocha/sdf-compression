#include "GpuScan.hpp"
#include <algorithm>
#include <cstring>

namespace sdfc {

void GpuScan::init(VulkanContext& context, uint32_t maxElements) {
    ctx = &context;
    capacity = std::max<uint32_t>(maxElements, 1024);
    uint32_t maxBlocks = (capacity + 1023) / 1024 + 2;
    std::string sd = ctx->shaderDir + "/";
    pLocal.create(*ctx, sd + "scan_local.spv", {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, 8);
    pBlocks.create(*ctx, sd + "scan_blocks.spv", {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, 8);
    pAdd.create(*ctx, sd + "scan_add.spv", {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, 8);

    localBuf.create(*ctx, (VkDeviceSize)capacity * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    blockSums.create(*ctx, (VkDeviceSize)maxBlocks * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    blockOffs.create(*ctx, (VkDeviceSize)maxBlocks * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    totalBuf.create(*ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    DescriptorWriter w(*ctx);
    setLocal = w.allocate(pLocal.setLayout);
    setBlocks = w.allocate(pBlocks.setLayout);
    setAdd = w.allocate(pAdd.setLayout);
    ready = true;
}

void GpuScan::destroy() {
    if (!ctx) return;
    pLocal.destroy(*ctx); pBlocks.destroy(*ctx); pAdd.destroy(*ctx);
    localBuf.destroy(*ctx); blockSums.destroy(*ctx); blockOffs.destroy(*ctx); totalBuf.destroy(*ctx);
    ctx = nullptr; ready = false;
}

uint32_t GpuScan::run(const GpuBuffer& input, GpuBuffer& output, uint32_t n) {
    if (!ready) throw std::runtime_error("GpuScan not initialized");
    if (n == 0) return 0;
    if (n > capacity) throw std::runtime_error("GpuScan capacity exceeded");
    uint32_t numBlocks = (n + 1023) / 1024;

    DescriptorWriter w(*ctx);
    w.reuse(setLocal).buffer(0, input).buffer(1, localBuf).buffer(2, blockSums);
    w.reuse(setBlocks).buffer(0, blockSums).buffer(1, blockOffs).buffer(2, totalBuf);
    w.reuse(setAdd).buffer(0, localBuf).buffer(1, blockOffs).buffer(2, output);

    // Need host to see total: submit in two commands? totalBuf is host-visible; we can record all in one cmd.
    VkCommandBuffer cmd = ctx->beginSingleTime();
    struct PC2 { uint32_t N; uint32_t numBlocks; };
    PC2 pc2{n, numBlocks};
    pLocal.bind(cmd);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pLocal.layout, 0, 1, &setLocal, 0, nullptr);
    vkCmdPushConstants(cmd, pLocal.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
    pLocal.dispatch(cmd, numBlocks, 1, 1);
    computeBarrier(cmd);

    pBlocks.bind(cmd);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pBlocks.layout, 0, 1, &setBlocks, 0, nullptr);
    vkCmdPushConstants(cmd, pBlocks.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
    pBlocks.dispatch(cmd, 1, 1, 1);
    computeBarrier(cmd);

    struct PCAdd { uint32_t N; uint32_t pad; };
    PCAdd pca{n, 0};
    pAdd.bind(cmd);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pAdd.layout, 0, 1, &setAdd, 0, nullptr);
    vkCmdPushConstants(cmd, pAdd.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pca), &pca);
    pAdd.dispatch(cmd, (n + 63) / 64, 1, 1);
    VkMemoryBarrier rb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    rb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb, 0, nullptr, 0, nullptr);
    ctx->endSingleTime(cmd);

    uint32_t total = 0;
    std::memcpy(&total, totalBuf.mapped, 4);
    return total;
}

} // namespace sdfc
