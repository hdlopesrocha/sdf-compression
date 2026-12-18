#pragma once
#include "../core/Vulkan.hpp"
#include "../mesh/GpuBvh.hpp"
#include "Representation.hpp"
#include <vector>
#include <string>

namespace sdfc {

struct TransitionValidation {
    bool tested = false;
    bool safe = false;
    float blendSurfaceMean = 0, blendSurfaceRms = 0, blendSurfaceMax = 0;
    float blendGradMagMeanDev = 0, blendGradMagMax = 0;
    float blendNormalMeanDeg = 0;
    float signFlipFrac = 0;
    int prevLod = 0, nextLod = 0;
    std::string report;
};

class Validator {
public:
    void init(VulkanContext& ctx, int topoN = 48);
    void destroy();

    // Validates every LOD (0..asset.maxLods-1) and fills perLod metrics + finest summary.
    // surfaceSamples are normalized-coordinate mesh surface points with face normals.
    std::vector<ValidationMetrics> validateAllLods(const CompressedAsset& asset, GpuReference& ref,
                                                    const std::vector<SurfaceSample>& surfaceSamples,
                                                    const CompressionConfig& cfg, bool includeTopology,
                                                    double* timeSecOut = nullptr);
    double lastTimeSec = 0.0;
    TransitionValidation lastTransition;

private:
    VulkanContext* ctx = nullptr;
    int topoN = 48;
    static constexpr int kTopoIterations = 144;
    bool ready = false;

    ComputePipeline pGeom, pReduce3, pSurface, pTransition, pTopoMask, pTopoAnalyze, pTopoInit, pTopoStep, pTopoCount;
    VkDescriptorSet setGeom = VK_NULL_HANDLE, setReduce3 = VK_NULL_HANDLE, setSurface = VK_NULL_HANDLE, setTransition = VK_NULL_HANDLE;
    VkDescriptorSet setTopoMask = VK_NULL_HANDLE, setTopoAnalyze = VK_NULL_HANDLE, setTopoInit = VK_NULL_HANDLE;
    VkDescriptorSet setStepRA = VK_NULL_HANDLE, setStepRB = VK_NULL_HANDLE, setStepCA = VK_NULL_HANDLE, setStepCB = VK_NULL_HANDLE;
    VkDescriptorSet setCountRef = VK_NULL_HANDLE, setCountComp = VK_NULL_HANDLE;

    GpuBuffer geomPartials, geomOut, surfacePartials, transitionPartials, topoPartials, countPartialsRef, countPartialsComp;
    GpuBuffer refMaskBuf, compMaskBuf, refLabelA, refLabelB, compLabelA, compLabelB;
    GpuBuffer samplesBuf;
    int sampleCountUploaded = 0;
};

} // namespace sdfc
