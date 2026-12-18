#pragma once
#include "../core/Vulkan.hpp"
#include "Mesh.hpp"
#include <vector>

namespace sdfc {

struct GpuReference {
    VulkanContext* ctx = nullptr;

    ComputePipeline pipePrepare, pipeBitonic, pipeLeaf, pipeInternal, pipeGrid;
    bool pipelinesReady = false;

    GpuBuffer triBuf;
    GpuBuffer pairBuf;
    GpuBuffer nodeBuf;
    GpuBuffer leafTriBuf;
    GpuBuffer normalBuf;
    GpuBuffer triIdxBuf;
    GpuBuffer edgeNormalBuf;
    GpuBuffer gridBuf;

    uint32_t triCount = 0;
    uint32_t leafCountM = 0;
    int gridDim = 0;
    Vec3 gridMin{}, gridMax{};
    AABB meshBounds;
    bool built = false;

    void init(VulkanContext& context);
    void build(const MeshData& mesh, int referenceGridRes, const Vec3& gridMin_, const Vec3& gridMax_);
    void destroy();
    const std::vector<float>& gridHost() const { return gridHostCache; }
    void downloadGrid(std::vector<float>& out);

    // CPU trilinear sample from cached grid
    float sampleGridCPU(const Vec3& p);

    std::vector<float> gridHostCache;
    bool gridCacheValid = false;
};

} // namespace sdfc
