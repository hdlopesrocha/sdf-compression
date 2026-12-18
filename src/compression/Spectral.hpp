#pragma once
#include "../core/Vulkan.hpp"
#include "../mesh/GpuBvh.hpp"
#include "Representation.hpp"

namespace sdfc {

class SpectralAnalyzer {
public:
    void init(VulkanContext& ctx);
    void destroy();
    // GPU 3D FFT + 3D Haar wavelet analysis of the reference SDF.
    SpectralInfo analyze(GpuReference& ref, const CompressionConfig& cfg);
private:
    VulkanContext* ctx = nullptr;
    bool ready = false;
    ComputePipeline pSample, pFft, pPower, pWavelet;
    VkDescriptorSet setSample = VK_NULL_HANDLE, setFftInA = VK_NULL_HANDLE, setFftInB = VK_NULL_HANDLE;
    VkDescriptorSet setPower = VK_NULL_HANDLE, setWaveletInA = VK_NULL_HANDLE, setWaveletInB = VK_NULL_HANDLE;
    GpuBuffer gridBuf, complexA, complexB, partialsBuf, waveletA, waveletB, waveletPartials;
};

} // namespace sdfc
