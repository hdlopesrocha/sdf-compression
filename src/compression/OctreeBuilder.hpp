#pragma once
#include "../core/Vulkan.hpp"
#include "../core/GpuScan.hpp"
#include "../mesh/GpuBvh.hpp"
#include "Representation.hpp"
#include <vector>
#include <string>

namespace sdfc {

struct OctreeBuildResult {
    OctreeData tree;
    std::vector<std::string> log;
    int maxDepthReached = 0;
    int totalNodes = 0;
    int leafCount = 0;
    int residualCount = 0;
    int vertexCountTotal = 0;
    bool budgetLimited = false;
    bool nodeCapLimited = false;
    int maxNodesCapacity = 0;
    int residualCapacity = 0;
    double analyzeTimeSec = 0;
    double fitTimeSec = 0;
    double boundsTimeSec = 0;
    double totalTimeSec = 0;
};

class OctreeBuilder {
public:
    void init(VulkanContext& ctx);
    void destroy();
    OctreeBuildResult run(GpuReference& ref, const Expression& baseExpr,
                          const CompressionConfig& cfg, const SymmetryInfo* symmetry = nullptr,
                          const SpectralInfo* spectral = nullptr);
private:
    VulkanContext* ctx = nullptr;
    bool ready = false;
    ComputePipeline pAnalyze, pFitCell, pOccGen, pBitonic;
    ComputePipeline pVertexFlags, pVertexStart, pVertexAverage, pVertexApply, pSmoothOcc, pGradReduce, pFinalize;
    ComputePipeline pCompact, pMarkSplit, pDilateSplit, pExpand, pLeafBounds, pAggregate;
    VkDescriptorSet setAnalyze = VK_NULL_HANDLE;
    VkDescriptorSet setFitCell = VK_NULL_HANDLE, setOccGen = VK_NULL_HANDLE, setBitonic = VK_NULL_HANDLE;
    VkDescriptorSet setVertexFlags = VK_NULL_HANDLE, setVertexStart = VK_NULL_HANDLE, setVertexAverage = VK_NULL_HANDLE;
    VkDescriptorSet setVertexApply = VK_NULL_HANDLE, setVertexAverageSmooth = VK_NULL_HANDLE, setVertexAverageCell = VK_NULL_HANDLE, setSmoothOcc = VK_NULL_HANDLE, setGradReduce = VK_NULL_HANDLE, setFinalize = VK_NULL_HANDLE;
    VkDescriptorSet setCompact = VK_NULL_HANDLE, setMarkSplit = VK_NULL_HANDLE, setDilateSplit = VK_NULL_HANDLE, setExpand = VK_NULL_HANDLE;
    VkDescriptorSet setLeafBounds = VK_NULL_HANDLE, setAggregate = VK_NULL_HANDLE;
    GpuScan scan;

    GpuBuffer defsBuf, instsBuf, opsBuf;
    GpuBuffer nodesBuf, residualsBuf, statsBuf, errBuf, rmsBuf;
    GpuBuffer fitFlagsBuf, splitFlagsBuf, splitFlags2Buf, scanOutBuf;
    GpuBuffer cellValuesBuf, exposedMaskBuf, smoothBuf;
};

} // namespace sdfc
