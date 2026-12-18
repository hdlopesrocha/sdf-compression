#include "Spectral.hpp"
#include "../core/Util.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>

namespace sdfc {

namespace {
struct PC_Sample { float refMin[4]; float refMax[4]; int32_t refDim, N, pad0, pad1; };
struct PC_Fft { int32_t N, axis, pad0, pad1; };
struct PC_Power { int32_t N, pad; };
struct PC_Wavelet { int32_t inDim, outDim, pad0, pad1; };
inline uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
}

void SpectralAnalyzer::init(VulkanContext& context) {
    ctx = &context;
    std::string sd = ctx->shaderDir + "/";
    auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pSample.create(*ctx, sd + "spectral_sample.spv", {{0,SB},{1,SB},{2,SB}}, sizeof(PC_Sample));
    pFft.create(*ctx, sd + "fft_line.spv", {{0,SB},{1,SB}}, sizeof(PC_Fft));
    pPower.create(*ctx, sd + "spectral_power.spv", {{0,SB},{1,SB}}, sizeof(PC_Power));
    pWavelet.create(*ctx, sd + "wavelet_energy.spv", {{0,SB},{1,SB},{2,SB}}, sizeof(PC_Wavelet));
    DescriptorWriter w(*ctx);
    setSample = w.allocate(pSample.setLayout);
    setFftInA = w.allocate(pFft.setLayout);
    setFftInB = w.allocate(pFft.setLayout);
    setPower = w.allocate(pPower.setLayout);
    setWaveletInA = w.allocate(pWavelet.setLayout);
    setWaveletInB = w.allocate(pWavelet.setLayout);
    ready = true;
}

void SpectralAnalyzer::destroy() {
    if (!ctx) return;
    pSample.destroy(*ctx); pFft.destroy(*ctx); pPower.destroy(*ctx); pWavelet.destroy(*ctx);
    gridBuf.destroy(*ctx); complexA.destroy(*ctx); complexB.destroy(*ctx); partialsBuf.destroy(*ctx);
    waveletA.destroy(*ctx); waveletB.destroy(*ctx); waveletPartials.destroy(*ctx);
    ctx = nullptr; ready = false;
}

SpectralInfo SpectralAnalyzer::analyze(GpuReference& ref, const CompressionConfig& cfg) {
    SpectralInfo info;
    info.enabled = cfg.spectralAnalysis;
    if (!ready || !cfg.spectralAnalysis) return info;
    int N = 64;
    if (cfg.spectralQuality <= 0) N = 32;
    else if (cfg.spectralQuality == 1) N = 32;
    else if (cfg.spectralGridSize <= 32) N = 32;
    else if (cfg.spectralGridSize <= 64) N = 64;
    else N = 128;
    N = std::clamp(N, 16, 128);
    uint32_t n3 = (uint32_t)N * N * N;
    int logN = 0; { int t = N; while (t > 1) { t >>= 1; logN++; } }
    info.gridSize = N;

    gridBuf.destroy(*ctx); complexA.destroy(*ctx); complexB.destroy(*ctx); partialsBuf.destroy(*ctx);
    waveletA.destroy(*ctx); waveletB.destroy(*ctx); waveletPartials.destroy(*ctx);
    gridBuf.create(*ctx, (VkDeviceSize)n3 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    complexA.create(*ctx, (VkDeviceSize)n3 * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    complexB.create(*ctx, (VkDeviceSize)n3 * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    uint32_t groups = cdiv(n3, 64);
    partialsBuf.create(*ctx, (VkDeviceSize)groups * 10 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    uint32_t waveGroups = cdiv(n3 / 8, 64);
    waveletPartials.create(*ctx, (VkDeviceSize)std::max<uint32_t>(waveGroups, 1) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    waveletA.create(*ctx, (VkDeviceSize)n3 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    waveletB.create(*ctx, (VkDeviceSize)std::max<uint32_t>(n3 / 8, 1) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    DescriptorWriter w(*ctx);
    w.reuse(setSample).buffer(0, ref.gridBuf).buffer(1, gridBuf).buffer(2, complexA);
    w.reuse(setPower).buffer(0, complexA).buffer(1, partialsBuf);
    {
        VkCommandBuffer cmd = ctx->beginSingleTime();
        pSample.bind(cmd); vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pSample.layout, 0, 1, &setSample, 0, nullptr);
        PC_Sample pc{};
        pc.refMin[0]=ref.gridMin.x; pc.refMin[1]=ref.gridMin.y; pc.refMin[2]=ref.gridMin.z; pc.refMin[3]=0;
        pc.refMax[0]=ref.gridMax.x; pc.refMax[1]=ref.gridMax.y; pc.refMax[2]=ref.gridMax.z; pc.refMax[3]=0;
        pc.refDim = ref.gridDim; pc.N = N; pc.pad0 = pc.pad1 = 0;
        vkCmdPushConstants(cmd, pSample.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        pSample.dispatch(cmd, cdiv(n3, 64), 1, 1);
        ctx->endSingleTime(cmd);
    }
    // Copy gridBuf to waveletA (device-local) via compute? Use blit? Simplest upload already have complexA real; run wavelet on gridBuf directly by binding it as inA.
    double tFft = nowSeconds();
    // 3D FFT: X: A->B, Y: B->A, Z: A->B
    int axisDst[3] = {0, 1, 0};
    GpuBuffer* srcs[3] = {&complexA, &complexB, &complexA};
    GpuBuffer* dsts[3] = {&complexB, &complexA, &complexB};
    for (int axis = 0; axis < 3; ++axis) {
        VkDescriptorSet set = (axis == 0) ? setFftInA : setFftInB;
        w.reuse(set).buffer(0, *srcs[axis]).buffer(1, *dsts[axis]);
        VkCommandBuffer cmd = ctx->beginSingleTime();
        pFft.bind(cmd); vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pFft.layout, 0, 1, &set, 0, nullptr);
        PC_Fft pf{N, axis, 0, 0};
        vkCmdPushConstants(cmd, pFft.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pf), &pf);
        pFft.dispatch(cmd, (uint32_t)N * N, 1, 1);
        ctx->endSingleTime(cmd);
    }
    info.fftTimeMs = (float)((nowSeconds() - tFft) * 1000.0);
    // Power spectrum analysis on final complexB
    w.reuse(setPower).buffer(0, complexB).buffer(1, partialsBuf);
    {
        VkCommandBuffer cmd = ctx->beginSingleTime();
        pPower.bind(cmd); vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pPower.layout, 0, 1, &setPower, 0, nullptr);
        PC_Power pp{N, 0};
        vkCmdPushConstants(cmd, pPower.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
        pPower.dispatch(cmd, groups, 1, 1);
        ctx->endSingleTime(cmd);
    }
    std::vector<float> parts((size_t)groups * 10);
    partialsBuf.download(*ctx, parts.data(), parts.size() * 4);
    double totE = 0, lowE = 0, highE = 0, centN = 0, ax = 0, ay = 0, az = 0;
    float maxPow = -1; int maxIdx = 0;
    for (uint32_t g = 0; g < groups; ++g) {
        const float* p = &parts[g * 10];
        totE += p[0]; lowE += p[1]; highE += p[2]; centN += p[3];
        ax += p[4]; ay += p[5]; az += p[6];
        if (p[7] > maxPow) { maxPow = p[7]; maxIdx = (int)p[8]; }
    }
    info.fftComputed = true;
    info.lowFreqRatio = totE > 1e-20 ? (float)(lowE / totE) : 0.0f;
    info.highFreqRatio = totE > 1e-20 ? (float)(highE / totE) : 0.0f;
    info.spectralCentroid = totE > 1e-20 ? (float)(centN / totE / 0.866) : 0.0f;
    float avgAx = (float)((ax + ay + az) / 3.0 * (totE > 1e-20 ? 1.0 / totE : 0.0));
    float maxAx = (float)(std::max(ax, std::max(ay, az)) / (totE > 1e-20 ? totE : 1.0));
    info.anisotropy = avgAx > 1e-9f ? maxAx / avgAx : 1.0f;
    int mx = maxIdx % N, my = (maxIdx / N) % N, mz = maxIdx / (N * N);
    auto normF = [&](int v) { int s = (v <= N / 2) ? v : v - N; return (float)s / (float)N; };
    info.dominantFreqX = normF(mx); info.dominantFreqY = normF(my); info.dominantFreqZ = normF(mz);

    // 3D Haar wavelet detail energy across scales (up to 4 levels)
    double tWave = nowSeconds();
    float levelEnergy[5] = {0,0,0,0,0};
    int curDim = N;
    GpuBuffer* win = &gridBuf;
    GpuBuffer* wout = &waveletB;
    for (int level = 0; level < 4 && curDim >= 16; ++level) {
        int outDim = curDim / 2;
        uint32_t out3 = (uint32_t)outDim * outDim * outDim;
        uint32_t ogroups = cdiv(out3, 64);
        if ((uint64_t)ogroups * 4 > waveletPartials.size) waveletPartials.create(*ctx, (VkDeviceSize)ogroups * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDescriptorSet wset = (level % 2 == 0) ? setWaveletInA : setWaveletInB;
        w.reuse(wset).buffer(0, *win).buffer(1, *wout).buffer(2, waveletPartials);
        VkCommandBuffer cmd = ctx->beginSingleTime();
        pWavelet.bind(cmd); vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWavelet.layout, 0, 1, &wset, 0, nullptr);
        PC_Wavelet pw{curDim, outDim, 0, 0};
        vkCmdPushConstants(cmd, pWavelet.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pw), &pw);
        pWavelet.dispatch(cmd, ogroups, 1, 1);
        ctx->endSingleTime(cmd);
        std::vector<float> wp(ogroups);
        waveletPartials.download(*ctx, wp.data(), wp.size() * 4);
        double e = 0;
        for (float v : wp) e += v;
        levelEnergy[level] = (float)e;
        // swap buffers: next input is approximate output
        if (win == &gridBuf) win = &waveletB; else if (win == &waveletB) win = &waveletA; else win = &waveletB;
        wout = (win == &waveletA) ? &waveletB : &waveletA;
        curDim = outDim;
    }
    info.waveletTimeMs = (float)((nowSeconds() - tWave) * 1000.0);
    info.waveletComputed = true;
    double sumE = 0;
    for (int i = 0; i < 5; ++i) { info.waveletEnergy[i] = levelEnergy[i]; sumE += levelEnergy[i]; }
    info.meanDetailScore = (float)(sumE / std::max(1.0, (double)n3) * 4.0);
    info.compressionGuidanceWeight = std::clamp(1.5f * info.highFreqRatio + 0.5f * (float)std::min(info.anisotropy - 1.0, 1.0), 0.0f, 1.0f);
    LOGI("Spectral analysis N=%d: centroid=%.3f low=%.3f high=%.3f anisotropy=%.2f domFreq=(%.3f,%.3f,%.3f) waveletE=(%.3g,%.3g,%.3g,%.3g) FFT %.2f ms wave %.2f ms",
         N, info.spectralCentroid, info.lowFreqRatio, info.highFreqRatio, info.anisotropy,
         info.dominantFreqX, info.dominantFreqY, info.dominantFreqZ, levelEnergy[0], levelEnergy[1], levelEnergy[2], levelEnergy[3],
         info.fftTimeMs, info.waveletTimeMs);
    return info;
}

} // namespace sdfc
