#include "Symmetry.hpp"
#include "../core/Util.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>

namespace sdfc {

namespace {
struct PC_Sym {
    float gridMin[4]; float gridMax[4];
    int32_t dim, mode, param;
    float p0;
    int32_t pad0, pad1, pad2, pad3;
};
inline uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
}

void SymmetryDetector::init(VulkanContext& context) {
    ctx = &context;
    pEval.create(*ctx, ctx->shaderDir + "/symmetry_eval.spv", {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, sizeof(PC_Sym));
    DescriptorWriter w(*ctx);
    setEval = w.allocate(pEval.setLayout);
    partialsBuf.create(*ctx, 8192 * 3 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ready = true;
}

void SymmetryDetector::destroy() {
    if (!ctx) return;
    pEval.destroy(*ctx); partialsBuf.destroy(*ctx);
    ctx = nullptr; ready = false;
}

SymmetryInfo SymmetryDetector::detect(GpuReference& ref, const CompressionConfig& cfg) {
    SymmetryInfo s;
    s.threshold = cfg.symmetryThreshold;
    if (!cfg.symmetryDetection) { s.enabled = false; return s; }
    if (!ready) return s;
    int dim = 32;
    uint32_t groups = cdiv((uint32_t)dim * dim * dim, 64);
    if ((VkDeviceSize)groups * 12 > partialsBuf.size) partialsBuf.create(*ctx, (VkDeviceSize)groups * 12, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    DescriptorWriter w(*ctx);
    w.reuse(setEval).buffer(0, ref.gridBuf).buffer(1, partialsBuf);
    auto eval = [&](int mode, int param, float p0) {
        VkCommandBuffer cmd = ctx->beginSingleTime();
        pEval.bind(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pEval.layout, 0, 1, &setEval, 0, nullptr);
        PC_Sym pc{};
        pc.gridMin[0]=ref.gridMin.x; pc.gridMin[1]=ref.gridMin.y; pc.gridMin[2]=ref.gridMin.z; pc.gridMin[3]=0;
        pc.gridMax[0]=ref.gridMax.x; pc.gridMax[1]=ref.gridMax.y; pc.gridMax[2]=ref.gridMax.z; pc.gridMax[3]=0;
        pc.dim = dim; pc.mode = mode; pc.param = param; pc.p0 = p0; pc.pad0 = ref.gridDim; pc.pad1 = pc.pad2 = pc.pad3 = 0;
        vkCmdPushConstants(cmd, pEval.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        pEval.dispatch(cmd, groups, 1, 1);
        ctx->endSingleTime(cmd);
        std::vector<float> parts(groups * 3);
        partialsBuf.download(*ctx, parts.data(), parts.size() * 4);
        double diff = 0, ab = 0, cnt = 0;
        for (uint32_t g = 0; g < groups; ++g) { diff += parts[g*3]; ab += parts[g*3+1]; cnt += parts[g*3+2]; }
        if (cnt < 16 || ab < 1e-9) return 1e9f;
        return (float)(diff / ab);
    };

    // Bilateral reflection candidates along each principal axis
    float bestReflErr = 1e9f; int bestAxis = 0; float bestOff = 0.0f;
    float offsets[5] = {-0.04f, -0.02f, 0.0f, 0.02f, 0.04f};
    for (int axis = 0; axis < 3; ++axis) {
        for (float off : offsets) {
            float e = eval(0, axis, off);
            if (e < bestReflErr) { bestReflErr = e; bestAxis = axis; bestOff = off; }
        }
    }
    // Rotational symmetry candidates around Y axis
    float bestRotErr = 1e9f; int bestRotN = 1;
    for (int n : {2, 3, 4, 6, 8}) {
        float e = eval(1, n, 0.0f);
        if (e < bestRotErr) { bestRotErr = e; bestRotN = n; }
    }
    // Translation repetition candidates along each axis (multiples of quarter domain)
    float bestTransErr = 1e9f; int bestTransAxis = -1; float bestPeriod = 0.0f;
    float rootSide = ref.gridMax.x - ref.gridMin.x;
    for (int axis = 0; axis < 3; ++axis) {
        for (float frac : {0.25f, 0.5f, 0.75f}) {
            float period = rootSide * frac;
            float e = eval(2, axis, period);
            if (e < bestTransErr) { bestTransErr = e; bestTransAxis = axis; bestPeriod = period; }
        }
    }

    s.symmetryError = bestReflErr;
    if (cfg.symmetryDetection && bestReflErr <= cfg.symmetryThreshold) {
        s.reflection = true;
        s.enabled = true;
        s.mirrorNormal = {0,0,0};
        s.mirrorNormal[bestAxis] = 1.0f;
        s.mirrorOffset = bestOff;
    }
    if (cfg.repetitionDetection && bestRotErr <= cfg.symmetryThreshold) {
        s.rotational = true;
        s.repetitionDetected = true;
        s.repetitionRadial = true;
        s.rotationCount = (uint32_t)bestRotN;
        s.rotationAxis = {0,1,0};
    }
    if (cfg.repetitionDetection && bestTransErr <= cfg.symmetryThreshold && bestTransAxis >= 0) {
        s.translationPeriodic = true;
        s.repetitionDetected = true;
        s.repetitionTranslation = true;
        s.period = {0,0,0};
        s.period[bestTransAxis] = bestPeriod;
    }
    if (s.reflection && bestReflErr <= cfg.symmetryThreshold) s.symmetryError = bestReflErr;
    s.repetitionError = std::min(bestRotErr, bestTransErr);
    LOGI("Symmetry detection: reflection err=%.4f axis=%d off=%.3f -> %s | rotation err=%.4f N=%d | translation err=%.4f period=%.3f -> %s",
         bestReflErr, bestAxis, bestOff, s.reflection ? "ENABLED" : "off",
         bestRotErr, bestRotN, bestTransErr, bestPeriod, s.translationPeriodic ? "ENABLED" : "off");
    return s;
}

} // namespace sdfc
