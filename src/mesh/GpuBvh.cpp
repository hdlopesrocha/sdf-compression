#include "GpuBvh.hpp"
#include <cstring>
#include <cstdlib>

namespace sdfc {

namespace {
struct PC_Prepare { float bmin[4]; float bmax[4]; uint32_t triCount; uint32_t M; };
struct PC_Bitonic { uint32_t M; uint32_t k; uint32_t j; uint32_t pad; };
struct PC_Leaf { uint32_t triCount; uint32_t M; uint32_t pad0; uint32_t pad1; };
struct PC_Internal { uint32_t start; uint32_t count; };
struct PC_Grid { float gridMin[4]; float gridMax[4]; int32_t dim; int32_t M; int32_t mode; int32_t pad1; };
} // namespace

void GpuReference::init(VulkanContext& context) {
    ctx = &context;
    std::string sd = ctx->shaderDir + "/";
    pipePrepare.create(*ctx, sd + "bvh_prepare.spv", {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, sizeof(PC_Prepare));
    pipeBitonic.create(*ctx, sd + "bitonic_sort.spv", {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, sizeof(PC_Bitonic));
    pipeLeaf.create(*ctx, sd + "bvh_leaf.spv", {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, sizeof(PC_Leaf));
    pipeInternal.create(*ctx, sd + "bvh_internal.spv", {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, sizeof(PC_Internal));
    pipeGrid.create(*ctx, sd + "sdf_grid.spv", {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, sizeof(PC_Grid));
    pipelinesReady = true;
}

void GpuReference::build(const MeshData& mesh, int referenceGridRes, const Vec3& gridMin_, const Vec3& gridMax_) {
    if (!pipelinesReady) throw std::runtime_error("GpuReference not initialized");
    triCount = (uint32_t)mesh.triangleCount;
    gridDim = referenceGridRes;
    gridMin = gridMin_; gridMax = gridMax_;
    meshBounds = mesh.normalizedBounds;

    uint32_t M = 1;
    while (M < triCount) M <<= 1;
    leafCountM = M;

    auto packed = packTriangles(mesh);
    triBuf.create(*ctx, (VkDeviceSize)packed.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, packed.data());
    pairBuf.create(*ctx, (VkDeviceSize)M * sizeof(uint32_t) * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    nodeBuf.create(*ctx, (VkDeviceSize)(2 * M) * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    leafTriBuf.create(*ctx, (VkDeviceSize)M * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    {
        std::vector<float> normals(mesh.vertexNormals.size() * 3);
        for (size_t i = 0; i < mesh.vertexNormals.size(); ++i) {
            normals[i * 3 + 0] = mesh.vertexNormals[i].x;
            normals[i * 3 + 1] = mesh.vertexNormals[i].y;
            normals[i * 3 + 2] = mesh.vertexNormals[i].z;
        }
        normalBuf.create(*ctx, std::max<VkDeviceSize>((VkDeviceSize)normals.size() * 4, 16), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, normals.data());
        std::vector<uint32_t> idx = mesh.indices;
        if (idx.empty()) idx.push_back(0);
        triIdxBuf.create(*ctx, (VkDeviceSize)idx.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, idx.data());
        std::vector<float> edgeN(mesh.triEdgeNormals.size() * 3);
        for (size_t i = 0; i < mesh.triEdgeNormals.size(); ++i) {
            edgeN[i * 3 + 0] = mesh.triEdgeNormals[i].x;
            edgeN[i * 3 + 1] = mesh.triEdgeNormals[i].y;
            edgeN[i * 3 + 2] = mesh.triEdgeNormals[i].z;
        }
        if (edgeN.empty()) edgeN.assign(9, 0.0f);
        edgeNormalBuf.create(*ctx, (VkDeviceSize)edgeN.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, edgeN.data());
    }
    VkDeviceSize gridCount = (VkDeviceSize)referenceGridRes * referenceGridRes * referenceGridRes;
    gridBuf.create(*ctx, gridCount * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    VkCommandBuffer cmd = ctx->beginSingleTime();

    // 1. Prepare Morton codes
    {
        DescriptorWriter w(*ctx);
        VkDescriptorSet set = w.allocate(pipePrepare.setLayout);
        w.buffer(0, triBuf).buffer(1, pairBuf);
        pipePrepare.bind(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipePrepare.layout, 0, 1, &set, 0, nullptr);
        PC_Prepare pc{};
        Vec3 bmin = mesh.normalizedBounds.bmin, bmax = mesh.normalizedBounds.bmax;
        pc.bmin[0] = bmin.x; pc.bmin[1] = bmin.y; pc.bmin[2] = bmin.z; pc.bmin[3] = 0;
        pc.bmax[0] = bmax.x; pc.bmax[1] = bmax.y; pc.bmax[2] = bmax.z; pc.bmax[3] = 0;
        pc.triCount = triCount; pc.M = M;
        vkCmdPushConstants(cmd, pipePrepare.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        pipePrepare.dispatch(cmd, (M + 63) / 64, 1, 1);
        computeBarrier(cmd);
    }

    // 2. GPU bitonic sort in-place
    {
        DescriptorWriter w(*ctx);
        VkDescriptorSet set = w.allocate(pipeBitonic.setLayout);
        w.buffer(0, pairBuf);
        pipeBitonic.bind(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeBitonic.layout, 0, 1, &set, 0, nullptr);
        uint32_t stages = 0;
        for (uint32_t k = 2; k <= M; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0; j >>= 1) {
                PC_Bitonic pc{M, k, j, 0};
                vkCmdPushConstants(cmd, pipeBitonic.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                pipeBitonic.dispatch(cmd, (M / 2 + 63) / 64, 1, 1);
                computeBarrier(cmd);
                stages++;
            }
        }
        LOGD("BVH bitonic sort: %u stages over M=%u", stages, M);
    }

    // 3. Leaf nodes
    {
        DescriptorWriter w(*ctx);
        VkDescriptorSet set = w.allocate(pipeLeaf.setLayout);
        w.buffer(0, pairBuf).buffer(1, triBuf).buffer(2, nodeBuf).buffer(3, leafTriBuf);
        pipeLeaf.bind(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLeaf.layout, 0, 1, &set, 0, nullptr);
        PC_Leaf pc{triCount, M, 0, 0};
        vkCmdPushConstants(cmd, pipeLeaf.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        pipeLeaf.dispatch(cmd, (M + 63) / 64, 1, 1);
        computeBarrier(cmd);
    }

    // 4. Bottom-up internal nodes
    {
        DescriptorWriter w(*ctx);
        VkDescriptorSet set = w.allocate(pipeInternal.setLayout);
        w.buffer(0, nodeBuf);
        pipeInternal.bind(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInternal.layout, 0, 1, &set, 0, nullptr);
        uint32_t start = M, count = M;
        while (start > 1) {
            uint32_t pStart = start / 2, pCount = count / 2;
            PC_Internal pc{pStart, pCount};
            vkCmdPushConstants(cmd, pipeInternal.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            pipeInternal.dispatch(cmd, (pCount + 63) / 64, 1, 1);
            computeBarrier(cmd);
            start = pStart; count = pCount;
        }
    }

    // 5. Reference SDF grid
    {
        DescriptorWriter w(*ctx);
        VkDescriptorSet set = w.allocate(pipeGrid.setLayout);
        w.buffer(0, nodeBuf).buffer(1, leafTriBuf).buffer(2, triBuf).buffer(3, gridBuf);
        pipeGrid.bind(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeGrid.layout, 0, 1, &set, 0, nullptr);
        PC_Grid pc{};
        pc.gridMin[0] = gridMin.x; pc.gridMin[1] = gridMin.y; pc.gridMin[2] = gridMin.z; pc.gridMin[3] = 0;
        pc.gridMax[0] = gridMax.x; pc.gridMax[1] = gridMax.y; pc.gridMax[2] = gridMax.z; pc.gridMax[3] = 0;
        pc.dim = gridDim; pc.M = (int32_t)M; pc.mode = 0;
        vkCmdPushConstants(cmd, pipeGrid.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        uint32_t total = (uint32_t)gridDim * gridDim * gridDim;
        pipeGrid.dispatch(cmd, (total + 63) / 64, 1, 1);
        computeBarrier(cmd);
    }

    ctx->endSingleTime(cmd);
    built = true;
    gridCacheValid = false;
    LOGI("Built GPU BVH: %u triangles, M=%u, nodes=%u; reference grid %d^3", triCount, M, 2 * M, gridDim);
}

void GpuReference::destroy() {
    if (!ctx) return;
    pipePrepare.destroy(*ctx); pipeBitonic.destroy(*ctx); pipeLeaf.destroy(*ctx);
    pipeInternal.destroy(*ctx); pipeGrid.destroy(*ctx);
    triBuf.destroy(*ctx); pairBuf.destroy(*ctx); nodeBuf.destroy(*ctx);
    leafTriBuf.destroy(*ctx); normalBuf.destroy(*ctx); triIdxBuf.destroy(*ctx); edgeNormalBuf.destroy(*ctx); gridBuf.destroy(*ctx);
    pipelinesReady = false; built = false; ctx = nullptr;
}

void GpuReference::downloadGrid(std::vector<float>& out) {
    out.resize((size_t)gridDim * gridDim * gridDim);
    gridBuf.download(*ctx, out.data(), out.size() * 4);
}

float GpuReference::sampleGridCPU(const Vec3& p) {
    if (gridHostCache.empty()) downloadGrid(gridHostCache);
    int dim = gridDim;
    Vec3 rel = (p - gridMin) * Vec3(1.0f / std::max(gridMax.x - gridMin.x, 1e-9f),
                                    1.0f / std::max(gridMax.y - gridMin.y, 1e-9f),
                                    1.0f / std::max(gridMax.z - gridMin.z, 1e-9f));
    rel.x = clampf(rel.x, 0, 1); rel.y = clampf(rel.y, 0, 1); rel.z = clampf(rel.z, 0, 1);
    Vec3 fc = rel * (float)(dim - 1);
    int x0 = (int)std::floor(fc.x), y0 = (int)std::floor(fc.y), z0 = (int)std::floor(fc.z);
    int x1 = std::min(x0 + 1, dim - 1), y1 = std::min(y0 + 1, dim - 1), z1 = std::min(z0 + 1, dim - 1);
    float fx = fc.x - x0, fy = fc.y - y0, fz = fc.z - z0;
    auto at = [&](int x, int y, int z) { return gridHostCache[((size_t)z * dim + y) * dim + x]; };
    float c00 = at(x0, y0, z0) * (1 - fx) + at(x1, y0, z0) * fx;
    float c10 = at(x0, y1, z0) * (1 - fx) + at(x1, y1, z0) * fx;
    float c01 = at(x0, y0, z1) * (1 - fx) + at(x1, y0, z1) * fx;
    float c11 = at(x0, y1, z1) * (1 - fx) + at(x1, y1, z1) * fx;
    float c0 = c00 * (1 - fy) + c10 * fy;
    float c1 = c01 * (1 - fy) + c11 * fy;
    return c0 * (1 - fz) + c1 * fz;
}

} // namespace sdfc
