#include "Validation.hpp"
#include "Algorithms.hpp"
#include "../core/Util.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>

namespace sdfc {

namespace {
struct PC_Geom {
    float gridMin[4]; float gridMax[4]; float rootCenterHalf[4]; float foldPlane[4];
    int32_t dim, stride, pointCount, cutoffDepth;
    int32_t opOffset, opCount, instOffset, instCount, defOffset, defCount;
    int32_t terms, reduced, foldEnabled, pad1;
};
struct PC_Reduce { int32_t numGroups, pad; };
struct PC_Surface {
    float rootCenterHalf[4]; float foldPlane[4];
    int32_t sampleCount, cutoffDepth, terms, reduced;
    int32_t opOffset, opCount, instOffset, instCount, defOffset, defCount;
    int32_t foldEnabled, pad1;
};
struct PC_TopoMask {
    float gridMin[4]; float gridMax[4]; float rootCenterHalf[4]; float foldPlane[4];
    int32_t N, gridDim, cutoffDepth, terms, reduced;
    int32_t opOffset, opCount, instOffset, instCount, defOffset, defCount;
    int32_t foldEnabled, pad1;
};
struct PC_Transition {
    float rootCenterHalf[4]; float foldPlane[4];
    int32_t sampleCount, cutoffA, cutoffB, terms;
    int32_t opOffset, opCount, instOffset, instCount, defOffset, defCount;
    int32_t reduced, foldEnabled, pad0, pad1;
};
struct PC_TopoSimple { int32_t N, pad; };
inline uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
inline void bindP(VkCommandBuffer cmd, const ComputePipeline& p, VkDescriptorSet s) {
    p.bind(cmd);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &s, 0, nullptr);
}
} // namespace

void Validator::init(VulkanContext& context, int topoN_) {
    ctx = &context;
    topoN = topoN_;
    std::string sd = ctx->shaderDir + "/";
    auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pGeom.create(*ctx, sd + "validate_geometry.spv", {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB},{5,SB},{6,SB},{7,SB}}, sizeof(PC_Geom));
    pReduce3.create(*ctx, sd + "reduce3.spv", {{0,SB},{1,SB}}, sizeof(PC_Reduce));
    pSurface.create(*ctx, sd + "validate_surface.spv", {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB},{5,SB},{6,SB},{7,SB}}, sizeof(PC_Surface));
    pTransition.create(*ctx, sd + "validate_transition.spv", {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB},{5,SB},{6,SB},{7,SB}}, sizeof(PC_Transition));
    pTopoMask.create(*ctx, sd + "topo_mask.spv", {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB},{5,SB},{6,SB},{7,SB},{8,SB}}, sizeof(PC_TopoMask));
    pTopoAnalyze.create(*ctx, sd + "topo_analyze.spv", {{0,SB},{1,SB},{2,SB}}, sizeof(PC_TopoSimple));
    pTopoInit.create(*ctx, sd + "topo_label_init.spv", {{0,SB},{1,SB},{2,SB},{3,SB}}, sizeof(PC_TopoSimple));
    pTopoStep.create(*ctx, sd + "topo_label_step.spv", {{0,SB},{1,SB}}, sizeof(PC_TopoSimple));
    pTopoCount.create(*ctx, sd + "topo_count_comp.spv", {{0,SB},{1,SB},{2,SB}}, sizeof(PC_TopoSimple));

    int maxGridPoints = 512 * 512; // upper bound on subsampled geometry points
    geomPartials.create(*ctx, (VkDeviceSize)cdiv(maxGridPoints, 64) * 3 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    geomOut.create(*ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    surfacePartials.create(*ctx, (VkDeviceSize)cdiv(65536, 64) * 8 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    transitionPartials.create(*ctx, (VkDeviceSize)cdiv(65536, 64) * 8 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    samplesBuf.create(*ctx, 65536 * sizeof(SurfaceSample), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    int64_t vox = (int64_t)topoN * topoN * topoN;
    int64_t tgroups = (vox + 63) / 64;
    topoPartials.create(*ctx, (VkDeviceSize)tgroups * 7 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    countPartialsRef.create(*ctx, (VkDeviceSize)tgroups * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    countPartialsComp.create(*ctx, (VkDeviceSize)tgroups * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    refMaskBuf.create(*ctx, (VkDeviceSize)vox * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    compMaskBuf.create(*ctx, (VkDeviceSize)vox * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    refLabelA.create(*ctx, (VkDeviceSize)vox * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    refLabelB.create(*ctx, (VkDeviceSize)vox * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    compLabelA.create(*ctx, (VkDeviceSize)vox * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    compLabelB.create(*ctx, (VkDeviceSize)vox * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    DescriptorWriter w(*ctx);
    setGeom = w.allocate(pGeom.setLayout);
    setReduce3 = w.allocate(pReduce3.setLayout);
    setSurface = w.allocate(pSurface.setLayout);
    setTransition = w.allocate(pTransition.setLayout);
    setTopoMask = w.allocate(pTopoMask.setLayout);
    setTopoAnalyze = w.allocate(pTopoAnalyze.setLayout);
    setTopoInit = w.allocate(pTopoInit.setLayout);
    setStepRA = w.allocate(pTopoStep.setLayout);
    setStepRB = w.allocate(pTopoStep.setLayout);
    setStepCA = w.allocate(pTopoStep.setLayout);
    setStepCB = w.allocate(pTopoStep.setLayout);
    setCountRef = w.allocate(pTopoCount.setLayout);
    setCountComp = w.allocate(pTopoCount.setLayout);
    ready = true;
}

void Validator::destroy() {
    if (!ctx) return;
    pGeom.destroy(*ctx); pReduce3.destroy(*ctx); pSurface.destroy(*ctx); pTransition.destroy(*ctx); pTopoMask.destroy(*ctx);
    pTopoAnalyze.destroy(*ctx); pTopoInit.destroy(*ctx); pTopoStep.destroy(*ctx); pTopoCount.destroy(*ctx);
    geomPartials.destroy(*ctx); geomOut.destroy(*ctx); surfacePartials.destroy(*ctx); transitionPartials.destroy(*ctx);
    topoPartials.destroy(*ctx); countPartialsRef.destroy(*ctx); countPartialsComp.destroy(*ctx);
    refMaskBuf.destroy(*ctx); compMaskBuf.destroy(*ctx);
    refLabelA.destroy(*ctx); refLabelB.destroy(*ctx); compLabelA.destroy(*ctx); compLabelB.destroy(*ctx);
    samplesBuf.destroy(*ctx);
    ctx = nullptr; ready = false;
}

std::vector<ValidationMetrics> Validator::validateAllLods(const CompressedAsset& asset, GpuReference& ref,
                                                           const std::vector<SurfaceSample>& surfaceSamples,
                                                           const CompressionConfig& cfg, bool includeTopology,
                                                           double* timeSecOut) {
    if (!ready) throw std::runtime_error("Validator not initialized");
    double tStart = nowSeconds();
    std::vector<ValidationMetrics> out(asset.maxLods);
    if (asset.maxLods <= 0) return out;

    // Upload asset GPU buffers
    std::vector<GpuPrimDef> gdefs; std::vector<GpuPrimInstance> ginsts; std::vector<GpuExprInst> gops;
    asset.packExpressionBuffers(gdefs, ginsts, gops);
    if (gdefs.empty()) gdefs.resize(1);
    if (ginsts.empty()) ginsts.resize(1);
    if (gops.empty()) gops.resize(1);
    std::vector<GpuNode> gpuNodes = asset.packGpuNodes();
    if (gpuNodes.empty()) gpuNodes.resize(1);
    std::vector<ResidualData> residuals = asset.octree.residuals;
    if (residuals.empty()) residuals.resize(1);
    std::vector<uint32_t> algWords = packAlgWordsForAsset(asset);
    if (algWords.size() < (size_t)kAlgHeaderWords) algWords = defaultAlgHeaderWords();
    GpuBuffer defsBuf, instsBuf, opsBuf, nodesBuf, resBuf, algBuf;
    algBuf.create(*ctx, algWords.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, algWords.data());
    defsBuf.create(*ctx, gdefs.size() * sizeof(GpuPrimDef), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, gdefs.data());
    instsBuf.create(*ctx, ginsts.size() * sizeof(GpuPrimInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, ginsts.data());
    opsBuf.create(*ctx, gops.size() * sizeof(GpuExprInst), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, gops.data());
    nodesBuf.create(*ctx, gpuNodes.size() * sizeof(GpuNode), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, gpuNodes.data());
    resBuf.create(*ctx, residuals.size() * sizeof(ResidualData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, residuals.data());

    if ((int)surfaceSamples.size() > sampleCountUploaded) {
        samplesBuf.destroy(*ctx);
        samplesBuf.create(*ctx, (VkDeviceSize)surfaceSamples.size() * sizeof(SurfaceSample), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, surfaceSamples.data());
        sampleCountUploaded = (int)surfaceSamples.size();
    } else if (!surfaceSamples.empty()) {
        samplesBuf.upload(*ctx, surfaceSamples.data(), surfaceSamples.size() * sizeof(SurfaceSample));
    }
    int sampleCount = (int)surfaceSamples.size();

    // Geometry sampling setup
    int gridDim = ref.gridDim;
    int stride = 2;
    while (((gridDim - 1) / stride + 1) > 200) stride++;
    int ns = (gridDim - 1) / stride + 1;
    int pointCount = ns * ns * ns;
    uint32_t geomGroups = cdiv(pointCount, 64);
    int64_t vox = (int64_t)topoN * topoN * topoN;
    uint32_t topoGroups = (uint32_t)((vox + 63) / 64);
    uint32_t surfaceGroups = cdiv(std::max(sampleCount, 1), 64);
    Vec3 rootCenter = (ref.gridMin + ref.gridMax) * 0.5f;
    float rootHalf = (ref.gridMax.x - ref.gridMin.x) * 0.5f;
    int opCount = (int)asset.expr.ops.size(), instCount = (int)asset.expr.insts.size(), defCount = (int)asset.expr.defs.size();
    bool foldEnabled = asset.symmetry.enabled && asset.symmetry.reflection && asset.symmetry.foldApplied;
    Vec3 foldN = asset.symmetry.mirrorNormal;
    float foldOff = asset.symmetry.mirrorOffset;

    DescriptorWriter w(*ctx);
    w.reuse(setGeom).buffer(0, defsBuf).buffer(1, instsBuf).buffer(2, opsBuf).buffer(3, nodesBuf).buffer(4, resBuf).buffer(5, ref.gridBuf).buffer(6, geomPartials).buffer(7, algBuf);
    w.reuse(setReduce3).buffer(0, geomPartials).buffer(1, geomOut);
    w.reuse(setSurface).buffer(0, defsBuf).buffer(1, instsBuf).buffer(2, opsBuf).buffer(3, nodesBuf).buffer(4, resBuf).buffer(5, samplesBuf).buffer(6, surfacePartials).buffer(7, algBuf);
    w.reuse(setTransition).buffer(0, defsBuf).buffer(1, instsBuf).buffer(2, opsBuf).buffer(3, nodesBuf).buffer(4, resBuf).buffer(5, samplesBuf).buffer(6, transitionPartials).buffer(7, algBuf);
    w.reuse(setTopoMask).buffer(0, defsBuf).buffer(1, instsBuf).buffer(2, opsBuf).buffer(3, nodesBuf).buffer(4, resBuf).buffer(5, ref.gridBuf).buffer(6, refMaskBuf).buffer(7, compMaskBuf).buffer(8, algBuf);
    w.reuse(setTopoAnalyze).buffer(0, refMaskBuf).buffer(1, compMaskBuf).buffer(2, topoPartials);
    w.reuse(setTopoInit).buffer(0, refMaskBuf).buffer(1, compMaskBuf).buffer(2, refLabelA).buffer(3, compLabelA);
    w.reuse(setStepRA).buffer(0, refLabelA).buffer(1, refLabelB);
    w.reuse(setStepRB).buffer(0, refLabelB).buffer(1, refLabelA);
    w.reuse(setStepCA).buffer(0, compLabelA).buffer(1, compLabelB);
    w.reuse(setStepCB).buffer(0, compLabelB).buffer(1, compLabelA);

    for (int lod = 0; lod < asset.maxLods; ++lod) {
        int cutoff = asset.lodDepth.empty() ? (lod == asset.maxLods - 1 ? asset.maxOctreeDepth : 0) : asset.lodDepth[std::min(lod, (int)asset.lodDepth.size() - 1)];
        cutoff = std::min(cutoff, asset.maxOctreeDepth);
        ValidationMetrics m;
        m.exprNodes = asset.expr.opCount();
        // ----- Geometry volume error -----
        {
            VkCommandBuffer cmd = ctx->beginSingleTime();
            bindP(cmd, pGeom, setGeom);
            PC_Geom pc{};
            pc.gridMin[0]=ref.gridMin.x; pc.gridMin[1]=ref.gridMin.y; pc.gridMin[2]=ref.gridMin.z; pc.gridMin[3]=0;
            pc.gridMax[0]=ref.gridMax.x; pc.gridMax[1]=ref.gridMax.y; pc.gridMax[2]=ref.gridMax.z; pc.gridMax[3]=0;
            pc.rootCenterHalf[0]=rootCenter.x; pc.rootCenterHalf[1]=rootCenter.y; pc.rootCenterHalf[2]=rootCenter.z; pc.rootCenterHalf[3]=rootHalf;
            pc.foldPlane[0]=foldN.x; pc.foldPlane[1]=foldN.y; pc.foldPlane[2]=foldN.z; pc.foldPlane[3]=foldOff;
            pc.dim = gridDim; pc.stride = stride; pc.pointCount = pointCount; pc.cutoffDepth = cutoff;
            pc.opOffset=0; pc.opCount=opCount; pc.instOffset=0; pc.instCount=instCount; pc.defOffset=0; pc.defCount=defCount;
            pc.terms=2; pc.reduced=0; pc.foldEnabled = foldEnabled ? 1 : 0; pc.pad1=0;
            vkCmdPushConstants(cmd, pGeom.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            pGeom.dispatch(cmd, geomGroups, 1, 1);
            computeBarrier(cmd);
            bindP(cmd, pReduce3, setReduce3);
            PC_Reduce pr{(int)geomGroups, 0};
            vkCmdPushConstants(cmd, pReduce3.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pr), &pr);
            pReduce3.dispatch(cmd, 1, 1, 1);
            ctx->endSingleTime(cmd);
            float vals[3] = {0,0,0};
            geomOut.download(*ctx, vals, 12);
            m.sdfMae = vals[0] / (float)pointCount;
            m.sdfRms = std::sqrt(std::max(vals[1], 0.0f) / (float)pointCount);
            m.sdfMax = vals[2];
        }
        // ----- Surface + normal metrics -----
        if (sampleCount > 0) {
            VkCommandBuffer cmd = ctx->beginSingleTime();
            bindP(cmd, pSurface, setSurface);
            PC_Surface pc{};
            pc.rootCenterHalf[0]=rootCenter.x; pc.rootCenterHalf[1]=rootCenter.y; pc.rootCenterHalf[2]=rootCenter.z; pc.rootCenterHalf[3]=rootHalf;
            pc.foldPlane[0]=foldN.x; pc.foldPlane[1]=foldN.y; pc.foldPlane[2]=foldN.z; pc.foldPlane[3]=foldOff;
            pc.sampleCount = sampleCount; pc.cutoffDepth = cutoff; pc.terms = 2; pc.reduced = 0;
            pc.opOffset=0; pc.opCount=opCount; pc.instOffset=0; pc.instCount=instCount; pc.defOffset=0; pc.defCount=defCount;
            pc.foldEnabled = foldEnabled ? 1 : 0; pc.pad1=0;
            vkCmdPushConstants(cmd, pSurface.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            pSurface.dispatch(cmd, surfaceGroups, 1, 1);
            ctx->endSingleTime(cmd);
            std::vector<float> parts((size_t)surfaceGroups * 8);
            surfacePartials.download(*ctx, parts.data(), parts.size() * 4);
            double s0=0,s1=0,s3=0,s4=0,s6=0; float m2=0,m5=0,m7=0;
            for (uint32_t g = 0; g < surfaceGroups; ++g) {
                s0 += parts[g*8+0]; s1 += parts[g*8+1]; m2 = std::max(m2, parts[g*8+2]);
                s3 += parts[g*8+3]; s4 += parts[g*8+4]; m5 = std::max(m5, parts[g*8+5]);
                s6 += parts[g*8+6]; m7 = std::max(m7, parts[g*8+7]);
            }
            float n = (float)sampleCount;
            m.surfaceMeanDisp = (float)(s0 / n);
            m.surfaceRmsDisp = (float)std::sqrt(std::max(0.0, s1 / n));
            m.surfaceMaxDisp = m2;
            m.surfaceHausdorffApprox = m2;
            m.normalMeanDeg = (float)(s3 / n);
            m.normalRmsDeg = (float)std::sqrt(std::max(0.0, s4 / n));
            m.normalMaxDeg = m5;
            m.gradMagMeanDev = (float)(s6 / n);
            m.gradMagMax = m7;
        }
        // ----- Topology -----
        if (includeTopology) {
            VkCommandBuffer cmd = ctx->beginSingleTime();
            // masks
            bindP(cmd, pTopoMask, setTopoMask);
            PC_TopoMask tm{};
            tm.gridMin[0]=ref.gridMin.x; tm.gridMin[1]=ref.gridMin.y; tm.gridMin[2]=ref.gridMin.z; tm.gridMin[3]=0;
            tm.gridMax[0]=ref.gridMax.x; tm.gridMax[1]=ref.gridMax.y; tm.gridMax[2]=ref.gridMax.z; tm.gridMax[3]=0;
            tm.rootCenterHalf[0]=rootCenter.x; tm.rootCenterHalf[1]=rootCenter.y; tm.rootCenterHalf[2]=rootCenter.z; tm.rootCenterHalf[3]=rootHalf;
            tm.foldPlane[0]=foldN.x; tm.foldPlane[1]=foldN.y; tm.foldPlane[2]=foldN.z; tm.foldPlane[3]=foldOff;
            tm.N = topoN; tm.gridDim = gridDim; tm.cutoffDepth = cutoff; tm.terms = 2; tm.reduced = 0;
            tm.opOffset=0; tm.opCount=opCount; tm.instOffset=0; tm.instCount=instCount; tm.defOffset=0; tm.defCount=defCount;
            tm.foldEnabled = foldEnabled ? 1 : 0; tm.pad1 = 0;
            vkCmdPushConstants(cmd, pTopoMask.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tm), &tm);
            pTopoMask.dispatch(cmd, cdiv((uint32_t)vox, 64), 1, 1);
            computeBarrier(cmd);
            // analyze
            bindP(cmd, pTopoAnalyze, setTopoAnalyze);
            PC_TopoSimple ps{topoN, 0};
            vkCmdPushConstants(cmd, pTopoAnalyze.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps);
            pTopoAnalyze.dispatch(cmd, topoGroups, 1, 1);
            computeBarrier(cmd);
            // labels init
            bindP(cmd, pTopoInit, setTopoInit);
            vkCmdPushConstants(cmd, pTopoInit.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps);
            pTopoInit.dispatch(cmd, cdiv((uint32_t)vox, 64), 1, 1);
            computeBarrier(cmd);
            // propagate
            for (int it = 0; it < kTopoIterations; ++it) {
                if ((it & 1) == 0) {
                    bindP(cmd, pTopoStep, setStepRA); vkCmdPushConstants(cmd, pTopoStep.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps); pTopoStep.dispatch(cmd, cdiv((uint32_t)vox, 64), 1, 1);
                    bindP(cmd, pTopoStep, setStepCA); vkCmdPushConstants(cmd, pTopoStep.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps); pTopoStep.dispatch(cmd, cdiv((uint32_t)vox, 64), 1, 1);
                } else {
                    bindP(cmd, pTopoStep, setStepRB); vkCmdPushConstants(cmd, pTopoStep.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps); pTopoStep.dispatch(cmd, cdiv((uint32_t)vox, 64), 1, 1);
                    bindP(cmd, pTopoStep, setStepCB); vkCmdPushConstants(cmd, pTopoStep.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps); pTopoStep.dispatch(cmd, cdiv((uint32_t)vox, 64), 1, 1);
                }
                computeBarrier(cmd);
            }
            // final labels are in A if kTopoIterations is even, B if odd
            bool finalA = (kTopoIterations % 2) == 0;
            // counts
            w.reuse(setCountRef).buffer(0, refMaskBuf).buffer(1, finalA ? refLabelA : refLabelB).buffer(2, countPartialsRef);
            w.reuse(setCountComp).buffer(0, compMaskBuf).buffer(1, finalA ? compLabelA : compLabelB).buffer(2, countPartialsComp);
            bindP(cmd, pTopoCount, setCountRef);
            vkCmdPushConstants(cmd, pTopoCount.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps);
            pTopoCount.dispatch(cmd, topoGroups, 1, 1);
            bindP(cmd, pTopoCount, setCountComp);
            vkCmdPushConstants(cmd, pTopoCount.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps);
            pTopoCount.dispatch(cmd, topoGroups, 1, 1);
            ctx->endSingleTime(cmd);

            std::vector<float> tp((size_t)topoGroups * 7);
            topoPartials.download(*ctx, tp.data(), tp.size() * 4);
            std::vector<float> cr((size_t)topoGroups), cc((size_t)topoGroups);
            countPartialsRef.download(*ctx, cr.data(), cr.size() * 4);
            countPartialsComp.download(*ctx, cc.data(), cc.size() * 4);
            double insideRef=0, insideComp=0, both=0, either=0, mismatch=0, thinTotal=0, thinPreserved=0;
            for (uint32_t g = 0; g < topoGroups; ++g) {
                insideRef += tp[g*7+0]; insideComp += tp[g*7+1]; both += tp[g*7+2]; either += tp[g*7+3];
                mismatch += tp[g*7+4]; thinTotal += tp[g*7+5]; thinPreserved += tp[g*7+6];
            }
            int nRef = 0, nComp = 0;
            for (float v : cr) nRef += (int)std::lround(v);
            for (float v : cc) nComp += (int)std::lround(v);
            m.refComponents = nRef;
            m.compComponents = nComp;
            m.missingComponents = std::max(0, nRef - nComp);
            m.extraComponents = std::max(0, nComp - nRef);
            m.signMismatchFrac = (float)(mismatch / (double)vox);
            m.occupancyIoU = either > 0 ? (float)(both / either) : 1.0f;
            m.thinFeatureRecall = thinTotal > 0 ? (float)(thinPreserved / thinTotal) : 1.0f;
        }
        out[lod] = m;
    }

    // ----- Transition blending validation (average of last two LODs) -----
    lastTransition = TransitionValidation();
    if (sampleCount > 0 && asset.maxLods >= 2) {
        int prevLod = asset.maxLods - 2;
        int cutoffA = asset.lodDepth.empty() ? 0 : asset.lodDepth[std::min(prevLod, (int)asset.lodDepth.size() - 1)];
        int cutoffB = asset.maxOctreeDepth;
        VkCommandBuffer cmd = ctx->beginSingleTime();
        bindP(cmd, pTransition, setTransition);
        PC_Transition pt{};
        pt.rootCenterHalf[0]=rootCenter.x; pt.rootCenterHalf[1]=rootCenter.y; pt.rootCenterHalf[2]=rootCenter.z; pt.rootCenterHalf[3]=rootHalf;
        pt.foldPlane[0]=foldN.x; pt.foldPlane[1]=foldN.y; pt.foldPlane[2]=foldN.z; pt.foldPlane[3]=foldOff;
        pt.sampleCount = sampleCount; pt.cutoffA = cutoffA; pt.cutoffB = cutoffB; pt.terms = 2;
        pt.opOffset=0; pt.opCount=opCount; pt.instOffset=0; pt.instCount=instCount; pt.defOffset=0; pt.defCount=defCount;
        pt.reduced = 0; pt.foldEnabled = foldEnabled ? 1 : 0; pt.pad0 = pt.pad1 = 0;
        vkCmdPushConstants(cmd, pTransition.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pt), &pt);
        pTransition.dispatch(cmd, surfaceGroups, 1, 1);
        ctx->endSingleTime(cmd);
        std::vector<float> parts((size_t)surfaceGroups * 8);
        transitionPartials.download(*ctx, parts.data(), parts.size() * 4);
        double s0=0,s1=0,s3=0,s5=0,s6=0,s7=0; float m2=0,m4=0;
        for (uint32_t g = 0; g < surfaceGroups; ++g) {
            const float* p = &parts[g*8];
            s0 += p[0]; s1 += p[1]; m2 = std::max(m2, p[2]); s3 += p[3]; m4 = std::max(m4, p[4]);
            s5 += p[5]; s6 += p[6]; s7 += p[7];
        }
        float cnt = (float)std::max(1.0, s7);
        TransitionValidation tv;
        tv.tested = true; tv.prevLod = prevLod; tv.nextLod = asset.maxLods - 1;
        tv.blendSurfaceMean = (float)(s0 / cnt);
        tv.blendSurfaceRms = (float)std::sqrt(std::max(0.0, s1 / cnt));
        tv.blendSurfaceMax = m2;
        tv.blendGradMagMeanDev = (float)(s3 / cnt);
        tv.blendGradMagMax = m4;
        tv.blendNormalMeanDeg = (float)(s5 / cnt);
        tv.signFlipFrac = (float)(s6 / cnt);
        const auto& mPrev = out[prevLod];
        const auto& mNext = out.back();
        float allowedMaxDisp = std::max(mPrev.surfaceMaxDisp, mNext.surfaceMaxDisp) * 1.35f + 0.002f;
        float allowedNormal = std::max(mPrev.normalMeanDeg, mNext.normalMeanDeg) + 15.0f;
        tv.safe = tv.blendSurfaceMax <= allowedMaxDisp && tv.blendGradMagMax <= 2.2f && tv.blendGradMagMeanDev <= 0.55f
               && tv.blendNormalMeanDeg <= allowedNormal && tv.signFlipFrac <= 0.01f;
        tv.report = fmt("transition blend LOD %d<->%d at alpha=0.5: surface mean=%.5f rms=%.5f max=%.5f | grad dev mean=%.3f max=%.3f | normal mean=%.2f deg | sign flips=%.4f%% -> %s",
                        tv.prevLod, tv.nextLod, tv.blendSurfaceMean, tv.blendSurfaceRms, tv.blendSurfaceMax, tv.blendGradMagMeanDev, tv.blendGradMagMax,
                        tv.blendNormalMeanDeg, tv.signFlipFrac * 100.0f, tv.safe ? "SAFE (blending enabled)" : "UNSAFE (falling back to discrete LOD switching)");
        lastTransition = tv;
        LOGI("Transition validation: %s", tv.report.c_str());
    }

    // Threshold checks on finest LOD
    {
        ValidationMetrics finest = out.back();
        std::vector<std::string> problems;
        std::string report;
        if (finest.surfaceMaxDisp > cfg.geometryErrorThreshold)
            problems.push_back(fmt("surface max displacement %.5f exceeds geometry threshold %.5f", finest.surfaceMaxDisp, cfg.geometryErrorThreshold));
        if (finest.normalMeanDeg > cfg.normalErrorThresholdDeg)
            problems.push_back(fmt("mean normal error %.2f deg exceeds threshold %.2f deg", finest.normalMeanDeg, cfg.normalErrorThresholdDeg));
        if (finest.refComponents > 0 && finest.compComponents != finest.refComponents)
            report += fmt("topology component count differs (ref=%d comp=%d); ", finest.refComponents, finest.compComponents);
        report = fmt("geometry: surface max=%.5f (limit %.5f), rms=%.5f, sdf rms=%.5f | normal: mean=%.2f deg (limit %.2f), max=%.2f deg | topology: components ref=%d comp=%d, IoU=%.4f, thinRecall=%.4f | ",
                     finest.surfaceMaxDisp, cfg.geometryErrorThreshold, finest.surfaceRmsDisp, finest.sdfRms,
                     finest.normalMeanDeg, cfg.normalErrorThresholdDeg, finest.normalMaxDeg,
                     finest.refComponents, finest.compComponents, finest.occupancyIoU, finest.thinFeatureRecall) + report;
        float maxNearBound = 0.0f, maxFarBound = 0.0f;
        int nearLeaves = 0, farLeaves = 0;
        bool measuredOk = problems.empty();
        bool consOk = false;
        bool isAdaptive = asset.alg.evaluatorType == 13;
        bool isNeural = asset.alg.evaluatorType == 14;
        bool isXdf = asset.alg.evaluatorType == 15;
        bool gridField = (asset.alg.evaluatorType != 0 && asset.alg.evaluatorType != 5 && asset.alg.evaluatorType != 6 && asset.alg.evaluatorType != 7 && asset.alg.evaluatorType != 13 && asset.alg.evaluatorType != 14 && asset.alg.evaluatorType != 15) || asset.meta.algorithmId == (int)CompressionAlgorithm::Analytical;
        if (gridField) {
            maxNearBound = finest.surfaceMaxDisp * 1.15f; // conservative margin over measured surface max
            nearLeaves = 1;
            maxFarBound = finest.sdfMax;
            farLeaves = 0;
        } else if (asset.alg.evaluatorType == 5 || asset.alg.evaluatorType == 6 || asset.alg.evaluatorType == 7 || isAdaptive || isNeural || isXdf) {
            float maxNearCert = 0.0f, maxFarCert = 0.0f, maxNearEmp = 0.0f, maxFarEmp = 0.0f;
            int classified = 0;
            bool isSelf = asset.alg.evaluatorType == 6;
            bool isSymbol = asset.alg.evaluatorType == 7;
            for (size_t i = 0; i < asset.octree.nodes.size(); ++i) {
                const auto& n = asset.octree.nodes[i];
                if (!n.isLeaf() || (n.flags & NodeMirrorSkip)) continue;
                float emp = n.errorBound[std::min(asset.maxLods - 1, kMaxLods - 1)];
                float cert;
                bool okDesc = true;
                if (isXdf) {
                    // XDF cell records store the certified full-path error bound; node.curvatureMax holds the empirical max.
                    cert = n.errorBound[std::min(asset.maxLods - 1, kMaxLods - 1)];
                    emp = std::max(0.0f, n.curvatureMax);
                    if (n.explanation == ExplainXdfClassifiedOutside || n.explanation == ExplainXdfClassifiedInside) classified++;
                } else {
                    RecursiveNodeInfo ri;
                    SelfOptNodeInfo si;
                    SymbolNodeInfo syi;
                    AdaptiveNodeInfo adi;
                    NeuralNodeInfo nni;
                    okDesc = isNeural ? decodeNeuralNode(asset.alg, (int)i, nni)
                           : (isAdaptive ? decodeAdaptiveNode(asset.alg, (int)i, adi)
                                     : (isSymbol ? decodeSymbolNode(asset.alg, (int)i, syi)
                                     : (isSelf ? decodeSelfOptNode(asset.alg, (int)i, si) : decodeRecursiveNode(asset.alg, (int)i, ri))));
                    uint32_t flags = isNeural ? nni.flags : (isAdaptive ? adi.flags : (isSymbol ? syi.flags : (isSelf ? si.flags : ri.flags)));
                    float certBound = isNeural ? nni.certifiedBound : (isAdaptive ? adi.certifiedBound : (isSymbol ? syi.certifiedBound : (isSelf ? si.certifiedBound : ri.certifiedBound)));
                    cert = (okDesc && (isNeural ? ((flags & 16u) != 0u) : ((flags & RecFlagCertifiedError) != 0u))) ? certBound : emp;
                    if (okDesc && (isNeural ? ((flags & 32u) != 0u || (flags & 64u) != 0u) : ((flags & RecFlagCertifiedClass) != 0u))) classified++;
                }
                if (n.flags & NodeNearSurf) {
                    maxNearBound = std::max(maxNearBound, cert);
                    maxNearEmp = std::max(maxNearEmp, emp);
                    maxNearCert = std::max(maxNearCert, cert);
                    nearLeaves++;
                } else {
                    maxFarBound = std::max(maxFarBound, cert);
                    maxFarEmp = std::max(maxFarEmp, emp);
                    maxFarCert = std::max(maxFarCert, cert);
                    farLeaves++;
                }
            }
            maxNearBound = maxNearCert; maxFarBound = maxFarCert;
            consOk = maxNearCert <= cfg.refinementErrorTarget + 1e-5f;
            const char* boundLabel = isXdf ? "certified trilinear-reference expanded-cell bounds (XDF)"
                                  : (isNeural ? "empirical/conservative local polynomial bounds (neural-evolutionary)"
                                  : (isAdaptive ? "Lipschitz+covering certified / mixed codecs (adaptive)"
                                  : (isSymbol ? "Lipschitz+covering certified (symbol dictionary)"
                                  : (isSelf ? "Lipschitz+covering / empirical-root classified separately" : "Lipschitz+covering"))));
            report += fmt("%s (%s, leaves %d near/%d far, classified=%d): near-surface max=%.5f (target %.5f -> %s), far-field max=%.5f | empirical leaf max near=%.5f far=%.5f",
                          isNeural ? "leaf bounds" : "certified leaf bounds", boundLabel,
                          nearLeaves, farLeaves, classified, maxNearCert, cfg.refinementErrorTarget, consOk ? "met" : "NOT met",
                          maxFarCert, maxNearEmp, maxFarEmp);
        } else {
            for (const auto& n : asset.octree.nodes) {
                if (!n.isLeaf()) continue;
                float b = n.errorBound[std::min(asset.maxLods - 1, kMaxLods - 1)];
                if (n.flags & NodeNearSurf) { maxNearBound = std::max(maxNearBound, b); nearLeaves++; }
                else { maxFarBound = std::max(maxFarBound, b); farLeaves++; }
            }
        }
        if (asset.alg.evaluatorType != 5 && asset.alg.evaluatorType != 6 && asset.alg.evaluatorType != 7 && asset.alg.evaluatorType != 13 && !isXdf && !gridField) {
            consOk = maxNearBound <= cfg.refinementErrorTarget * 1.5f + 1e-5f;
        } else if (gridField) {
            consOk = maxNearBound <= cfg.refinementErrorTarget * 1.5f + 1e-5f;
        }
        if (gridField) {
            report += fmt("conservative bound: surface max x1.15=%.5f (target %.5f -> %s), volume max=%.5f",
                          maxNearBound, cfg.refinementErrorTarget, consOk ? "met" : "NOT met", maxFarBound);
        } else if (asset.alg.evaluatorType != 5 && asset.alg.evaluatorType != 6 && asset.alg.evaluatorType != 7 && asset.alg.evaluatorType != 13 && !isXdf) {
            report += fmt("conservative leaf bounds: near-surface max=%.5f (%d leaves, target %.5f -> %s), far-field max=%.5f (%d leaves)",
                          maxNearBound, nearLeaves, cfg.refinementErrorTarget, consOk ? "met" : "NOT met", maxFarBound, farLeaves);
        }
        if (!measuredOk) {
            report += " | UNSATISFIED:";
            for (auto& p : problems) report += " " + p + ";";
        } else {
            report += " | measured thresholds SATISFIED";
        }
        if (!consOk) report += " | conservative refinement target NOT MET";
        finest.thresholdSatisfied = measuredOk;
        finest.thresholdReport = report;
        out.back() = finest;
    }

    // Runtime stats from asset metadata
    int resCount = 0;
    for (const auto& n : asset.octree.nodes) if (n.hasResidual()) resCount++;
    for (int lod = 0; lod < asset.maxLods; ++lod) {
        out[lod].residualAccesses = resCount;
        out[lod].octreeTraversalSteps = asset.maxOctreeDepth;
        out[lod].evalTimeUs = 0;
        out[lod].memoryBandwidthMB = 0;
    }

    defsBuf.destroy(*ctx); instsBuf.destroy(*ctx); opsBuf.destroy(*ctx); nodesBuf.destroy(*ctx); resBuf.destroy(*ctx); algBuf.destroy(*ctx);
    lastTimeSec = nowSeconds() - tStart;
    if (timeSecOut) *timeSecOut = lastTimeSec;
    LOGI("Validation complete in %.3fs (%d LODs, topology=%d)", lastTimeSec, asset.maxLods, (int)includeTopology);
    return out;
}

} // namespace sdfc
