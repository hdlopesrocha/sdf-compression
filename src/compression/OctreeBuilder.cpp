#include "OctreeBuilder.hpp"
#include "../core/Util.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>

namespace sdfc {

namespace {
struct PC_Analyze {
    float gridMin[4]; float gridMax[4]; float foldPlane[4];
    int32_t nodeStart, nodeCount, gridDim;
    int32_t opOffset, opCount, instOffset, instCount, defOffset, defCount;
    float waveletGain;
    int32_t foldEnabled, pad1, pad2;
};
struct PC_FitCell {
    float gridMin[4]; float gridMax[4]; float foldPlane[4];
    int32_t nodeStart, nodeCount, gridDim, depth;
    int32_t opOffset, opCount, instOffset, instCount, defOffset, defCount;
    float ridge;
    int32_t foldEnabled, pad2, pad3;
};
struct PC_Bitonic { uint32_t M, k, j, pad; };
struct PC_OccGen { float gridMin[4]; float gridMax[4]; int32_t nodeStart, cellCount, M, pad; };
struct PC_VertexFlags { int32_t occCount, pad; };
struct PC_VertexStart { int32_t occCount, pad; };
struct PC_VertexAverage { int32_t occCount, vertexCount; };
struct PC_VertexApply { int32_t occCount, pad; };
struct PC_Finalize {
    float gridMin[4]; float gridMax[4];
    int32_t nodeStart, nodeCount, gridDim, pad;
    int32_t opOffset, opCount, instOffset, instCount, defOffset, defCount;
    float minGain, padf;
    int32_t pad2, pad3;
};
struct PC_SmoothOcc { int32_t occCount; float alpha; int32_t pad0, pad1; };
struct PC_GradReduce { int32_t nodeStart, nodeCount; int32_t opOffset, opCount, instOffset, instCount, defOffset, defCount; };
struct PC_Scale { int32_t nodeStart, count; float scale; float pad; };
struct PC_Compact { int32_t nodeStart, count, residualBase, maxNewResiduals; };
struct PC_MarkSplit {
    int32_t nodeStart, count, maxDepth;
    float errorTarget;
    float waveletGain;
    float memoryWeight;
    float evalWeight;
    float geometryWeight;
};
struct PC_Expand { int32_t nodeStart, count, newBase, pad; };
struct PC_Dilate { float gridMin[4]; float gridMax[4]; float foldPlane[4]; int32_t nodeStart, count, depth, maxDepth, foldEnabled, pad0, pad1, pad2; };
struct PC_LeafBounds {
    float gridMin[4]; float gridMax[4];
    int32_t totalNodes, lodCount, gridDim, pad;
    int32_t opOffset, opCount, instOffset, instCount, defOffset, defCount;
    int32_t lodDepth[8];
    float margin, padf;
    int32_t pad2, pad3;
};
struct PC_Aggregate { int32_t nodeStart, count, lodCount, pad; };
static_assert(sizeof(PC_LeafBounds) == 120);

inline void pushPC(VkCommandBuffer cmd, const ComputePipeline& p, const void* data, uint32_t size) {
    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, data);
}
inline void bindPipe(VkCommandBuffer cmd, const ComputePipeline& p, VkDescriptorSet set) {
    p.bind(cmd);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
}
inline uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
} // namespace

void OctreeBuilder::init(VulkanContext& context) {
    ctx = &context;
    std::string sd = ctx->shaderDir + "/";
    auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pAnalyze.create(*ctx, sd + "octree_analyze.spv", {{0,SB},{1,SB},{2,SB},{3,SB},{5,SB},{7,SB}}, sizeof(PC_Analyze));
    pFitCell.create(*ctx, sd + "residual_fit_cell.spv", {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB},{5,SB},{6,SB},{7,SB}}, sizeof(PC_FitCell));
    pOccGen.create(*ctx, sd + "occ_generate.spv", {{0,SB},{1,SB}}, sizeof(PC_OccGen));
    pBitonic.create(*ctx, sd + "bitonic_sort.spv", {{0,SB}}, sizeof(PC_Bitonic));
    pVertexFlags.create(*ctx, sd + "vertex_flags.spv", {{0,SB},{1,SB}}, sizeof(PC_VertexFlags));
    pVertexStart.create(*ctx, sd + "vertex_start.spv", {{0,SB},{1,SB},{2,SB}}, sizeof(PC_VertexStart));
    pVertexAverage.create(*ctx, sd + "vertex_average.spv", {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB}}, sizeof(PC_VertexAverage));
    pVertexApply.create(*ctx, sd + "vertex_apply.spv", {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB}}, sizeof(PC_VertexApply));
    pSmoothOcc.create(*ctx, sd + "residual_smooth_occ.spv", {{0,SB},{1,SB},{2,SB}}, sizeof(PC_SmoothOcc));
    pGradReduce.create(*ctx, sd + "residual_limit_cells.spv", {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB},{5,SB},{6,SB}}, sizeof(PC_GradReduce));
    pFinalize.create(*ctx, sd + "residual_finalize.spv", {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB},{5,SB},{6,SB},{8,SB},{9,SB}}, sizeof(PC_Finalize));
    pCompact.create(*ctx, sd + "residual_compact.spv", {{3,SB},{4,SB},{8,SB},{9,SB},{10,SB}}, sizeof(PC_Compact));
    pMarkSplit.create(*ctx, sd + "octree_mark_split.spv", {{3,SB},{6,SB},{7,SB}}, sizeof(PC_MarkSplit));
    pDilateSplit.create(*ctx, sd + "octree_dilate_split.spv", {{0,SB},{1,SB},{2,SB}}, sizeof(PC_Dilate));
    pExpand.create(*ctx, sd + "octree_expand.spv", {{3,SB},{6,SB},{7,SB}}, sizeof(PC_Expand));
    pLeafBounds.create(*ctx, sd + "leaf_error_bounds.spv", {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB},{5,SB},{6,SB},{7,SB}}, sizeof(PC_LeafBounds));
    pAggregate.create(*ctx, sd + "node_error_aggregate.spv", {{3,SB},{6,SB},{7,SB}}, sizeof(PC_Aggregate));

    DescriptorWriter w(*ctx);
    setAnalyze = w.allocate(pAnalyze.setLayout);
    setFitCell = w.allocate(pFitCell.setLayout);
    setOccGen = w.allocate(pOccGen.setLayout);
    setBitonic = w.allocate(pBitonic.setLayout);
    setVertexFlags = w.allocate(pVertexFlags.setLayout);
    setVertexStart = w.allocate(pVertexStart.setLayout);
    setVertexAverage = w.allocate(pVertexAverage.setLayout);
    setVertexApply = w.allocate(pVertexApply.setLayout);
    setVertexAverageSmooth = w.allocate(pVertexAverage.setLayout);
    setVertexAverageCell = w.allocate(pVertexAverage.setLayout);
    setSmoothOcc = w.allocate(pSmoothOcc.setLayout);
    setGradReduce = w.allocate(pGradReduce.setLayout);
    setFinalize = w.allocate(pFinalize.setLayout);
    setCompact = w.allocate(pCompact.setLayout);
    setMarkSplit = w.allocate(pMarkSplit.setLayout);
    setDilateSplit = w.allocate(pDilateSplit.setLayout);
    setExpand = w.allocate(pExpand.setLayout);
    setLeafBounds = w.allocate(pLeafBounds.setLayout);
    setAggregate = w.allocate(pAggregate.setLayout);
    ready = true;
}

void OctreeBuilder::destroy() {
    if (!ctx) return;
    pAnalyze.destroy(*ctx); pFitCell.destroy(*ctx); pOccGen.destroy(*ctx); pBitonic.destroy(*ctx);
    pVertexFlags.destroy(*ctx); pVertexStart.destroy(*ctx); pVertexAverage.destroy(*ctx); pVertexApply.destroy(*ctx);
    pSmoothOcc.destroy(*ctx);
    pGradReduce.destroy(*ctx);
    pFinalize.destroy(*ctx); pCompact.destroy(*ctx); pMarkSplit.destroy(*ctx); pDilateSplit.destroy(*ctx); pExpand.destroy(*ctx);
    pLeafBounds.destroy(*ctx); pAggregate.destroy(*ctx);
    scan.destroy();
    defsBuf.destroy(*ctx); instsBuf.destroy(*ctx); opsBuf.destroy(*ctx);
    nodesBuf.destroy(*ctx); residualsBuf.destroy(*ctx); statsBuf.destroy(*ctx); errBuf.destroy(*ctx); rmsBuf.destroy(*ctx);
    fitFlagsBuf.destroy(*ctx); splitFlagsBuf.destroy(*ctx); splitFlags2Buf.destroy(*ctx); scanOutBuf.destroy(*ctx);
    cellValuesBuf.destroy(*ctx); exposedMaskBuf.destroy(*ctx); smoothBuf.destroy(*ctx);
    ctx = nullptr; ready = false;
}

OctreeBuildResult OctreeBuilder::run(GpuReference& ref, const Expression& baseExpr,
                                     const CompressionConfig& cfg, const SymmetryInfo* symmetry,
                                     const SpectralInfo* spectral) {
    if (!ready) throw std::runtime_error("OctreeBuilder not initialized");
    OctreeBuildResult res;
    double t0 = nowSeconds();

    int maxLods = std::clamp(cfg.maxLods, 1, kMaxLods);
    int maxDepth = std::clamp(cfg.maxOctreeDepth, 0, 9);
    if (maxLods > maxDepth + 1) {
        res.log.push_back(fmt("Requested %d LODs exceeds maxDepth+1 (%d); clamping LOD count to %d", maxLods, maxDepth + 1, maxDepth + 1));
        maxLods = maxDepth + 1;
    }
    int L = maxLods;
    std::vector<int> lodDepth(L, 0);
    if (L > 1) {
        // sqrt spacing pushes early LODs deeper where residuals start to pay off measurably,
        // while the final LOD always reaches maxDepth.
        for (int l = 1; l < L; ++l) {
            int d;
            if (l == L - 1) d = maxDepth;
            else {
                double t = (double)l / (double)(L - 1);
                d = (int)std::lround(std::sqrt(t) * (double)maxDepth);
                d = std::max(d, lodDepth[l - 1] + 1);
                d = std::min(d, maxDepth - (L - 1 - l));
                d = std::max(d, std::min(lodDepth[l - 1] + 1, maxDepth));
            }
            lodDepth[l] = std::max(0, std::min(d, maxDepth));
        }
    }

    int64_t estimate = 4096;
    if (maxDepth >= 2) estimate = 4096LL * (1LL << (std::min(maxDepth, 6) - 2));
    if (maxDepth == 7) estimate = 262144;
    if (maxDepth >= 8) estimate = 393216;
    int maxNodes = (int)std::min<int64_t>(393216, std::max<int64_t>(512, estimate));
    int64_t maxResBytes = std::max<int64_t>(cfg.maxResidualMemoryBytes, 1024);
    int residualCap = (int)std::min<int64_t>(maxNodes, std::max<int64_t>(1, maxResBytes / (int64_t)sizeof(ResidualData)));
    uint32_t occCap = (uint32_t)maxNodes * 8u;
    res.maxNodesCapacity = maxNodes;
    res.residualCapacity = residualCap;

    {
        std::vector<GpuPrimDef> defs(std::max<size_t>(baseExpr.defs.size(), 1));
        for (size_t i = 0; i < baseExpr.defs.size(); ++i) defs[i] = toGpuPrimDef(baseExpr.defs[i]);
        std::vector<GpuPrimInstance> insts(std::max<size_t>(baseExpr.insts.size(), 1));
        for (size_t i = 0; i < baseExpr.insts.size(); ++i) insts[i] = toGpuPrimInstance(baseExpr.insts[i]);
        std::vector<GpuExprInst> ops(std::max<size_t>(baseExpr.ops.size(), 1));
        for (size_t i = 0; i < baseExpr.ops.size(); ++i) ops[i] = toGpuExprInst(baseExpr.ops[i]);
        defsBuf.create(*ctx, defs.size() * sizeof(GpuPrimDef), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, defs.data());
        instsBuf.create(*ctx, insts.size() * sizeof(GpuPrimInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, insts.data());
        opsBuf.create(*ctx, ops.size() * sizeof(GpuExprInst), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, ops.data());
    }
    int opCount = (int)baseExpr.ops.size(), instCount = (int)baseExpr.insts.size(), defCount = (int)baseExpr.defs.size();
    float baseEvalCost = baseExpr.estimatedEvalCost();

    Vec3 gridMin = ref.gridMin, gridMax = ref.gridMax;
    int gridDim = ref.gridDim;
    Vec3 rootCenter = (gridMin + gridMax) * 0.5f;
    float rootHalf = (gridMax.x - gridMin.x) * 0.5f;
    bool foldEnabled = symmetry && symmetry->enabled && symmetry->reflection && symmetry->foldApplied;
    Vec3 foldN = foldEnabled ? symmetry->mirrorNormal : Vec3{1,0,0};
    float foldOff = foldEnabled ? symmetry->mirrorOffset : 0.0f;
    float waveletGain = (spectral && spectral->enabled) ? std::clamp(0.35f + 0.9f * spectral->compressionGuidanceWeight, 0.0f, 1.5f) : 0.0f;
    float wMemory = cfg.weights.memory, wEval = cfg.weights.evaluation;
    // Normal/topology weights tighten/loosen the refinement target together with geometry weight
    float wGeom = cfg.weights.geometry * (1.0f + 0.2f * cfg.weights.normal + 0.2f * cfg.weights.topology);

    GpuNode root{};
    root.centerHalf = Vec4(rootCenter, rootHalf);
    root.firstChild = -1; root.parent = -1; root.residualIndex = -1; root.flags = 0;
    root.maxAvailableLod = 0; root.depth = 0; root.primitiveCount = 0; root.explanation = 0;
    nodesBuf.create(*ctx, (VkDeviceSize)maxNodes * sizeof(GpuNode), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    nodesBuf.upload(*ctx, &root, sizeof(GpuNode));
    residualsBuf.create(*ctx, (VkDeviceSize)std::max(residualCap, 1) * sizeof(ResidualData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    statsBuf.create(*ctx, (VkDeviceSize)maxNodes * sizeof(NodeStatsData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    errBuf.create(*ctx, (VkDeviceSize)maxNodes * L * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    rmsBuf.create(*ctx, (VkDeviceSize)maxNodes * L * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    fitFlagsBuf.create(*ctx, (VkDeviceSize)maxNodes * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    splitFlagsBuf.create(*ctx, (VkDeviceSize)maxNodes * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    splitFlags2Buf.create(*ctx, (VkDeviceSize)maxNodes * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    scanOutBuf.create(*ctx, (VkDeviceSize)occCap * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    cellValuesBuf.create(*ctx, (VkDeviceSize)maxNodes * 8 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    exposedMaskBuf.create(*ctx, (VkDeviceSize)maxNodes * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    smoothBuf.create(*ctx, (VkDeviceSize)maxNodes * 8 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    scan.init(*ctx, occCap);

    int nodeCount = 1;
    int residualCount = 0;
    int depthReached = 0;
    int vertexTotal = 0;
    std::vector<std::pair<int,int>> levelRanges;
    levelRanges.push_back({0, 1});

    auto updateSet = [&](VkDescriptorSet set, std::initializer_list<std::pair<uint32_t, GpuBuffer*>> bufs) {
        DescriptorWriter w(*ctx);
        w.reuse(set);
        for (auto& b : bufs) w.buffer(b.first, *b.second);
    };

    int depth = 0;
    while (true) {
        int start = levelRanges[depth].first;
        int count = levelRanges[depth].second;
        depthReached = depth;
        double ta = nowSeconds();

        // ---- Analyze (+ mark split for depth 0) ----
        updateSet(setAnalyze, {{0,&defsBuf},{1,&instsBuf},{2,&opsBuf},{3,&nodesBuf},{5,&ref.gridBuf},{7,&statsBuf}});
        updateSet(setMarkSplit, {{3,&nodesBuf},{6,&statsBuf},{7,&splitFlagsBuf}});
        {
            VkCommandBuffer cmd = ctx->beginSingleTime();
            PC_Analyze pc{};
            pc.gridMin[0]=gridMin.x; pc.gridMin[1]=gridMin.y; pc.gridMin[2]=gridMin.z; pc.gridMin[3]=0;
            pc.gridMax[0]=gridMax.x; pc.gridMax[1]=gridMax.y; pc.gridMax[2]=gridMax.z; pc.gridMax[3]=0;
            pc.foldPlane[0]=foldN.x; pc.foldPlane[1]=foldN.y; pc.foldPlane[2]=foldN.z; pc.foldPlane[3]=foldOff;
            pc.nodeStart = start; pc.nodeCount = count; pc.gridDim = gridDim;
            pc.opOffset = 0; pc.opCount = opCount; pc.instOffset = 0; pc.instCount = instCount; pc.defOffset = 0; pc.defCount = defCount;
            pc.waveletGain = waveletGain; pc.foldEnabled = foldEnabled ? 1 : 0; pc.pad1 = pc.pad2 = 0;
            bindPipe(cmd, pAnalyze, setAnalyze);
            pushPC(cmd, pAnalyze, &pc, sizeof(pc));
            pAnalyze.dispatch(cmd, ceilDiv(count, 32), 1, 1);
            if (depth == 0) {
                computeBarrier(cmd);
                bindPipe(cmd, pMarkSplit, setMarkSplit);
                PC_MarkSplit pm{start, count, maxDepth, cfg.refinementErrorTarget, waveletGain, wMemory, wEval, wGeom};
                pushPC(cmd, pMarkSplit, &pm, sizeof(pm));
                pMarkSplit.dispatch(cmd, ceilDiv(count, 64), 1, 1);
            }
            ctx->endSingleTime(cmd);
        }
        res.analyzeTimeSec += nowSeconds() - ta;

        if (depth >= 1) {
            double tf = nowSeconds();
            int occCount = count * 8;
            int M = 1; while (M < occCount) M <<= 1;
            bool occClipped = false;
            if (M > (int)occCap) { occClipped = true; M = (int)occCap; occCount = (int)occCap; res.budgetLimited = true; }

            GpuBuffer pairsBuf, occFlagBuf, vStartBuf, vValuesBuf;
            pairsBuf.create(*ctx, (VkDeviceSize)M * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            occFlagBuf.create(*ctx, (VkDeviceSize)occCount * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vStartBuf.create(*ctx, (VkDeviceSize)occCount * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vValuesBuf.create(*ctx, (VkDeviceSize)occCount * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

            updateSet(setFitCell, {{0,&defsBuf},{1,&instsBuf},{2,&opsBuf},{3,&nodesBuf},{4,&residualsBuf},{5,&ref.gridBuf},{6,&cellValuesBuf},{7,&exposedMaskBuf}});
            updateSet(setOccGen, {{0,&nodesBuf},{1,&pairsBuf}});
            updateSet(setBitonic, {{0,&pairsBuf}});
            updateSet(setVertexFlags, {{0,&pairsBuf},{1,&occFlagBuf}});
            updateSet(setVertexStart, {{0,&occFlagBuf},{1,&scanOutBuf},{2,&vStartBuf}});
            updateSet(setVertexAverage, {{0,&pairsBuf},{1,&exposedMaskBuf},{2,&cellValuesBuf},{3,&vStartBuf},{4,&vValuesBuf}});
            updateSet(setVertexApply, {{0,&pairsBuf},{1,&scanOutBuf},{2,&vValuesBuf},{3,&cellValuesBuf},{4,&occFlagBuf}});
            updateSet(setVertexAverageSmooth, {{0,&pairsBuf},{1,&exposedMaskBuf},{2,&smoothBuf},{3,&vStartBuf},{4,&vValuesBuf}});
            updateSet(setVertexAverageCell, {{0,&pairsBuf},{1,&exposedMaskBuf},{2,&cellValuesBuf},{3,&vStartBuf},{4,&vValuesBuf}});
            updateSet(setSmoothOcc, {{0,&pairsBuf},{1,&cellValuesBuf},{2,&smoothBuf}});
            updateSet(setGradReduce, {{0,&defsBuf},{1,&instsBuf},{2,&opsBuf},{3,&nodesBuf},{4,&residualsBuf},{5,&ref.gridBuf},{6,&cellValuesBuf}});
            updateSet(setFinalize, {{0,&defsBuf},{1,&instsBuf},{2,&opsBuf},{3,&nodesBuf},{4,&residualsBuf},{5,&ref.gridBuf},{6,&cellValuesBuf},{8,&fitFlagsBuf},{9,&statsBuf}});
            updateSet(setCompact, {{3,&nodesBuf},{4,&residualsBuf},{8,&cellValuesBuf},{9,&fitFlagsBuf},{10,&scanOutBuf}});
            updateSet(setMarkSplit, {{3,&nodesBuf},{6,&statsBuf},{7,&splitFlagsBuf}});

            // Cmd 1: cell LS fit, occurrence generation, GPU sort, vertex flags
            {
                VkCommandBuffer cmd = ctx->beginSingleTime();
                PC_FitCell pf{};
                pf.gridMin[0]=gridMin.x; pf.gridMin[1]=gridMin.y; pf.gridMin[2]=gridMin.z; pf.gridMin[3]=0;
                pf.gridMax[0]=gridMax.x; pf.gridMax[1]=gridMax.y; pf.gridMax[2]=gridMax.z; pf.gridMax[3]=0;
                pf.foldPlane[0]=foldN.x; pf.foldPlane[1]=foldN.y; pf.foldPlane[2]=foldN.z; pf.foldPlane[3]=foldOff;
                pf.nodeStart = start; pf.nodeCount = count; pf.gridDim = gridDim; pf.depth = depth;
                pf.opOffset = 0; pf.opCount = opCount; pf.instOffset = 0; pf.instCount = instCount; pf.defOffset = 0; pf.defCount = defCount;
                pf.ridge = 1e-3f; pf.foldEnabled = foldEnabled ? 1 : 0; pf.pad2 = pf.pad3 = 0;
                bindPipe(cmd, pFitCell, setFitCell);
                pushPC(cmd, pFitCell, &pf, sizeof(pf));
                pFitCell.dispatch(cmd, ceilDiv(count, 32), 1, 1);
                computeBarrier(cmd);

                PC_OccGen po{};
                po.gridMin[0]=gridMin.x; po.gridMin[1]=gridMin.y; po.gridMin[2]=gridMin.z; po.gridMin[3]=0;
                po.gridMax[0]=gridMax.x; po.gridMax[1]=gridMax.y; po.gridMax[2]=gridMax.z; po.gridMax[3]=0;
                po.nodeStart = start; po.cellCount = occClipped ? (occCount / 8) : count; po.M = M; po.pad = 0;
                bindPipe(cmd, pOccGen, setOccGen);
                pushPC(cmd, pOccGen, &po, sizeof(po));
                pOccGen.dispatch(cmd, ceilDiv(M, 64), 1, 1);
                computeBarrier(cmd);

                bindPipe(cmd, pBitonic, setBitonic);
                for (uint32_t k = 2; (int)k <= M; k <<= 1) {
                    for (uint32_t j = k >> 1; j > 0; j >>= 1) {
                        PC_Bitonic pb{(uint32_t)M, k, j, 0};
                        pushPC(cmd, pBitonic, &pb, sizeof(pb));
                        pBitonic.dispatch(cmd, ceilDiv((uint32_t)M / 2, 64), 1, 1);
                        computeBarrier(cmd);
                    }
                }

                bindPipe(cmd, pVertexFlags, setVertexFlags);
                PC_VertexFlags pvf{occCount, 0};
                pushPC(cmd, pVertexFlags, &pvf, sizeof(pvf));
                pVertexFlags.dispatch(cmd, ceilDiv(occCount, 64), 1, 1);
                ctx->endSingleTime(cmd);
            }
            uint32_t vertexCount = scan.run(occFlagBuf, scanOutBuf, (uint32_t)occCount);
            vertexTotal += (int)vertexCount;

            // Cmd 2: shared-vertex averaging, write back, finalize
            {
                VkCommandBuffer cmd = ctx->beginSingleTime();
                bindPipe(cmd, pVertexStart, setVertexStart);
                PC_VertexStart pvs{occCount, 0};
                pushPC(cmd, pVertexStart, &pvs, sizeof(pvs));
                pVertexStart.dispatch(cmd, ceilDiv(occCount, 64), 1, 1);
                computeBarrier(cmd);

                bindPipe(cmd, pVertexAverage, setVertexAverage);
                PC_VertexAverage pva{occCount, (int)vertexCount};
                pushPC(cmd, pVertexAverage, &pva, sizeof(pva));
                pVertexAverage.dispatch(cmd, ceilDiv(std::max(1u, vertexCount), 64), 1, 1);
                computeBarrier(cmd);

                bindPipe(cmd, pVertexApply, setVertexApply);
                PC_VertexApply pvap{occCount, 0};
                pushPC(cmd, pVertexApply, &pvap, sizeof(pvap));
                pVertexApply.dispatch(cmd, ceilDiv(occCount, 64), 1, 1);
                ctx->endSingleTime(cmd);
            }

            // Limit local field gradients (per-cell scaling), then restore shared-vertex C0
            // continuity by re-averaging vertex values, with one light smoothing pass.
            for (int round = 0; round < 2; ++round) {
                VkCommandBuffer cmd = ctx->beginSingleTime();
                bindPipe(cmd, pGradReduce, setGradReduce);
                PC_GradReduce pg{start, count, 0, opCount, 0, instCount, 0, defCount};
                pushPC(cmd, pGradReduce, &pg, sizeof(pg));
                pGradReduce.dispatch(cmd, ceilDiv(count, 32), 1, 1);
                computeBarrier(cmd);
                bindPipe(cmd, pVertexAverage, setVertexAverageCell);
                PC_VertexAverage pva{occCount, (int)vertexCount};
                pushPC(cmd, pVertexAverage, &pva, sizeof(pva));
                pVertexAverage.dispatch(cmd, ceilDiv(std::max(1u, vertexCount), 64), 1, 1);
                computeBarrier(cmd);
                bindPipe(cmd, pVertexApply, setVertexApply);
                PC_VertexApply pvap{occCount, 0};
                pushPC(cmd, pVertexApply, &pvap, sizeof(pvap));
                pVertexApply.dispatch(cmd, ceilDiv(occCount, 64), 1, 1);
                ctx->endSingleTime(cmd);
            }
            {
                VkCommandBuffer cmd = ctx->beginSingleTime();
                bindPipe(cmd, pSmoothOcc, setSmoothOcc);
                PC_SmoothOcc pso{occCount, 0.72f, 0, 0};
                pushPC(cmd, pSmoothOcc, &pso, sizeof(pso));
                pSmoothOcc.dispatch(cmd, ceilDiv(occCount, 64), 1, 1);
                computeBarrier(cmd);
                bindPipe(cmd, pVertexAverage, setVertexAverageSmooth);
                PC_VertexAverage pva{occCount, (int)vertexCount};
                pushPC(cmd, pVertexAverage, &pva, sizeof(pva));
                pVertexAverage.dispatch(cmd, ceilDiv(std::max(1u, vertexCount), 64), 1, 1);
                computeBarrier(cmd);
                bindPipe(cmd, pVertexApply, setVertexApply);
                PC_VertexApply pvap{occCount, 0};
                pushPC(cmd, pVertexApply, &pvap, sizeof(pvap));
                pVertexApply.dispatch(cmd, ceilDiv(occCount, 64), 1, 1);
                ctx->endSingleTime(cmd);
            }

            // Finalize per-cell errors and accepted-residual flags
            {
                VkCommandBuffer cmd = ctx->beginSingleTime();
                PC_Finalize pfin{};
                pfin.gridMin[0]=gridMin.x; pfin.gridMin[1]=gridMin.y; pfin.gridMin[2]=gridMin.z; pfin.gridMin[3]=0;
                pfin.gridMax[0]=gridMax.x; pfin.gridMax[1]=gridMax.y; pfin.gridMax[2]=gridMax.z; pfin.gridMax[3]=0;
                pfin.nodeStart = start; pfin.nodeCount = count; pfin.gridDim = gridDim; pfin.pad = 0;
                pfin.opOffset = 0; pfin.opCount = opCount; pfin.instOffset = 0; pfin.instCount = instCount; pfin.defOffset = 0; pfin.defCount = defCount;
                pfin.minGain = 0.0f; pfin.padf = 0; pfin.pad2 = pfin.pad3 = 0;
                bindPipe(cmd, pFinalize, setFinalize);
                pushPC(cmd, pFinalize, &pfin, sizeof(pfin));
                pFinalize.dispatch(cmd, ceilDiv(count, 32), 1, 1);
                ctx->endSingleTime(cmd);
            }

            uint32_t fitTotal = scan.run(fitFlagsBuf, scanOutBuf, (uint32_t)count);
            int allowed = std::min<int>((int)fitTotal, residualCap - residualCount);
            if (allowed < 0) allowed = 0;
            if (allowed < (int)fitTotal) res.budgetLimited = true;

            // Cmd 3: compact + split decision
            {
                VkCommandBuffer cmd = ctx->beginSingleTime();
                bindPipe(cmd, pCompact, setCompact);
                PC_Compact pcomp{start, count, residualCount, allowed};
                pushPC(cmd, pCompact, &pcomp, sizeof(pcomp));
                pCompact.dispatch(cmd, ceilDiv(count, 64), 1, 1);
                computeBarrier(cmd);
                bindPipe(cmd, pMarkSplit, setMarkSplit);
                PC_MarkSplit pm{start, count, maxDepth, cfg.refinementErrorTarget, waveletGain, wMemory, wEval, wGeom};
                pushPC(cmd, pMarkSplit, &pm, sizeof(pm));
                pMarkSplit.dispatch(cmd, ceilDiv(count, 64), 1, 1);
                ctx->endSingleTime(cmd);
            }
            residualCount += allowed;
            res.log.push_back(fmt("depth %d: nodes=%d vertices=%u residuals=%u accepted=%d totalResiduals=%d%s",
                                  depth, count, vertexCount, fitTotal, allowed, residualCount, occClipped ? " (occ clipped)" : ""));
            pairsBuf.destroy(*ctx); occFlagBuf.destroy(*ctx); vStartBuf.destroy(*ctx); vValuesBuf.destroy(*ctx);
            res.fitTimeSec += nowSeconds() - tf;
        }

        // Dilate split flags by one face-neighbor so fine cells next to high-error cells can
        // share vertex values (no zero-constrained interface right at the surface).
        {
            updateSet(setDilateSplit, {{0,&nodesBuf},{1,&splitFlagsBuf},{2,&splitFlags2Buf}});
            VkCommandBuffer cmd = ctx->beginSingleTime();
            bindPipe(cmd, pDilateSplit, setDilateSplit);
            PC_Dilate pd{};
            pd.gridMin[0]=gridMin.x; pd.gridMin[1]=gridMin.y; pd.gridMin[2]=gridMin.z; pd.gridMin[3]=0;
            pd.gridMax[0]=gridMax.x; pd.gridMax[1]=gridMax.y; pd.gridMax[2]=gridMax.z; pd.gridMax[3]=0;
            pd.foldPlane[0]=foldN.x; pd.foldPlane[1]=foldN.y; pd.foldPlane[2]=foldN.z; pd.foldPlane[3]=foldOff;
            pd.nodeStart = start; pd.count = count; pd.depth = depth; pd.maxDepth = maxDepth;
            pd.foldEnabled = foldEnabled ? 1 : 0; pd.pad0 = pd.pad1 = pd.pad2 = 0;
            pushPC(cmd, pDilateSplit, &pd, sizeof(pd));
            pDilateSplit.dispatch(cmd, ceilDiv(count, 64), 1, 1);
            ctx->endSingleTime(cmd);
        }

        uint32_t splitTotal = scan.run(splitFlags2Buf, scanOutBuf, (uint32_t)count);
        if (splitTotal == 0) {
            res.log.push_back(fmt("depth %d: no splits (error target met or far-field)", depth));
            break;
        }
        if (depth >= maxDepth) break;
        int64_t newNodes = (int64_t)splitTotal * 8;
        if ((int64_t)nodeCount + newNodes > maxNodes) {
            res.nodeCapLimited = true;
            res.log.push_back(fmt("node capacity reached at depth %d: need %lld more nodes (cap %d)", depth, (long long)newNodes, maxNodes));
            break;
        }
        if (res.budgetLimited || residualCount >= residualCap) {
            res.budgetLimited = true;
            res.log.push_back(fmt("residual memory budget reached at depth %d (%d/%d records)", depth, residualCount, residualCap));
            break;
        }

        updateSet(setExpand, {{3,&nodesBuf},{6,&splitFlags2Buf},{7,&scanOutBuf}});
        {
            VkCommandBuffer cmd = ctx->beginSingleTime();
            bindPipe(cmd, pExpand, setExpand);
            PC_Expand pe{start, count, nodeCount, 0};
            pushPC(cmd, pExpand, &pe, sizeof(pe));
            pExpand.dispatch(cmd, ceilDiv(count, 64), 1, 1);
            ctx->endSingleTime(cmd);
        }
        int nextStart = nodeCount;
        int nextCount = (int)newNodes;
        nodeCount += nextCount;
        levelRanges.push_back({nextStart, nextCount});
        res.log.push_back(fmt("depth %d: split %u nodes -> depth %d has %d nodes", depth, splitTotal, depth + 1, nextCount));
        depth++;
        if (depth > maxDepth) break;
    }

    // ---- Leaf error bounds + bottom-up aggregation ----
    double tb = nowSeconds();
    {
        updateSet(setLeafBounds, {{0,&defsBuf},{1,&instsBuf},{2,&opsBuf},{3,&nodesBuf},{4,&residualsBuf},{5,&ref.gridBuf},{6,&errBuf},{7,&rmsBuf}});
        VkCommandBuffer cmd = ctx->beginSingleTime();
        PC_LeafBounds pl{};
        pl.gridMin[0]=gridMin.x; pl.gridMin[1]=gridMin.y; pl.gridMin[2]=gridMin.z; pl.gridMin[3]=0;
        pl.gridMax[0]=gridMax.x; pl.gridMax[1]=gridMax.y; pl.gridMax[2]=gridMax.z; pl.gridMax[3]=0;
        pl.totalNodes = nodeCount; pl.lodCount = L; pl.gridDim = gridDim; pl.pad = 0;
        pl.opOffset = 0; pl.opCount = opCount; pl.instOffset = 0; pl.instCount = instCount; pl.defOffset = 0; pl.defCount = defCount;
        for (int l = 0; l < 8; ++l) pl.lodDepth[l] = (l < L) ? lodDepth[l] : maxDepth;
        pl.margin = 1.40f; pl.padf = 0; pl.pad2 = pl.pad3 = 0;
        bindPipe(cmd, pLeafBounds, setLeafBounds);
        pushPC(cmd, pLeafBounds, &pl, sizeof(pl));
        pLeafBounds.dispatch(cmd, ceilDiv(nodeCount, 32), 1, 1);
        ctx->endSingleTime(cmd);
    }
    {
        updateSet(setAggregate, {{3,&nodesBuf},{6,&errBuf},{7,&rmsBuf}});
        VkCommandBuffer cmd = ctx->beginSingleTime();
        bindPipe(cmd, pAggregate, setAggregate);
        for (int d = depthReached - 1; d >= 0; --d) {
            if (d >= (int)levelRanges.size()) continue;
            int s = levelRanges[d].first, c = levelRanges[d].second;
            PC_Aggregate pa{s, c, L, 0};
            pushPC(cmd, pAggregate, &pa, sizeof(pa));
            pAggregate.dispatch(cmd, ceilDiv(c, 64), 1, 1);
            computeBarrier(cmd);
        }
        ctx->endSingleTime(cmd);
    }
    res.boundsTimeSec = nowSeconds() - tb;

    // ---- Readback ----
    std::vector<GpuNode> gpuNodes(nodeCount);
    std::vector<NodeStatsData> stats(nodeCount);
    std::vector<ResidualData> residuals(std::max(residualCount, 1));
    std::vector<float> errBounds((size_t)nodeCount * L), rmsErrs((size_t)nodeCount * L);
    nodesBuf.download(*ctx, gpuNodes.data(), (VkDeviceSize)nodeCount * sizeof(GpuNode));
    statsBuf.download(*ctx, stats.data(), (VkDeviceSize)nodeCount * sizeof(NodeStatsData));
    if (residualCount > 0) residualsBuf.download(*ctx, residuals.data(), (VkDeviceSize)residualCount * sizeof(ResidualData));
    residuals.resize(residualCount);
    errBuf.download(*ctx, errBounds.data(), (VkDeviceSize)errBounds.size() * 4);
    rmsBuf.download(*ctx, rmsErrs.data(), (VkDeviceSize)rmsErrs.size() * 4);

    OctreeData& tree = res.tree;
    tree.maxLods = L;
    tree.lodDepth = lodDepth;
    tree.residuals = std::move(residuals);
    tree.errorBounds = std::move(errBounds);
    tree.rmsErrors = std::move(rmsErrs);
    tree.nodes.resize(nodeCount);
    int leafCount = 0;
    for (int i = 0; i < nodeCount; ++i) {
        const GpuNode& g = gpuNodes[i];
        const NodeStatsData& st = stats[i];
        OctreeNode& n = tree.nodes[i];
        n.center = {g.centerHalf.x, g.centerHalf.y, g.centerHalf.z};
        n.half = g.centerHalf.w;
        n.parent = g.parent;
        n.firstChild = g.firstChild;
        n.depth = g.depth;
        n.flags = g.flags;
        n.residualIndex = g.residualIndex;
        n.maxAvailableLod = g.maxAvailableLod;
        n.primitiveCount = g.primitiveCount;
        n.gradientMagMean = st.gradientMean;
        n.gradientMagMax = st.gradientMax;
        n.curvatureMean = st.curvatureMean;
        n.curvatureMax = st.curvatureMax;
        n.waveletDetail = st.waveletDetail;
        n.surfaceProximity = st.surfaceProximity;
        n.fitErrorBefore = st.fitErrorBefore;
        n.fitErrorAfter = st.fitErrorAfter;
        for (int l = 0; l < L; ++l) {
            n.errorBound[l] = tree.errorBounds[(size_t)i * L + l];
            n.rmsError[l] = tree.rmsErrors[(size_t)i * L + l];
        }
        bool leaf = g.firstChild < 0;
        bool nearSurf = (g.flags & NodeNearSurf) != 0u;
        bool hasRes = (g.flags & NodeHasResidual) != 0u;
        if (g.flags & NodeMirrorSkip) n.explanation = ExplainMirrorSkipped;
        else if (!leaf) n.explanation = ExplainSubdivided;
        else if (!nearSurf) n.explanation = ExplainFarField;
        else if (hasRes) n.explanation = ExplainResidualPolynomial;
        else if (st.fitErrorAfter <= cfg.refinementErrorTarget) n.explanation = ExplainAnalyticalSufficient;
        else n.explanation = ExplainBudgetLimited;
        int pathResiduals = hasRes ? 1 : 0;
        for (int cur = n.parent; cur >= 0; cur = tree.nodes[cur].parent)
            if (tree.nodes[cur].residualIndex >= 0) pathResiduals++;
        n.evalCost = baseEvalCost + 1.5f * (float)pathResiduals + 0.4f;
        n.memoryBytes = 56.0f + (hasRes ? (float)sizeof(ResidualData) : 0.0f);
        if (leaf) leafCount++;
    }
    tree.leafCount = leafCount;
    res.maxDepthReached = depthReached;
    res.totalNodes = nodeCount;
    res.leafCount = leafCount;
    res.residualCount = residualCount;
    res.vertexCountTotal = vertexTotal;
    res.totalTimeSec = nowSeconds() - t0;
    res.log.push_back(fmt("Octree built: %d nodes, %d leaves, %d residuals, depth %d, %.2fs (analyze %.2fs fit %.2fs bounds %.2fs)",
                          nodeCount, leafCount, residualCount, depthReached, res.totalTimeSec,
                          res.analyzeTimeSec, res.fitTimeSec, res.boundsTimeSec));
    for (auto& l : res.log) LOGI("  [octree] %s", l.c_str());

    defsBuf.destroy(*ctx); instsBuf.destroy(*ctx); opsBuf.destroy(*ctx);
    nodesBuf.destroy(*ctx); residualsBuf.destroy(*ctx); statsBuf.destroy(*ctx); errBuf.destroy(*ctx); rmsBuf.destroy(*ctx);
    fitFlagsBuf.destroy(*ctx); splitFlagsBuf.destroy(*ctx); splitFlags2Buf.destroy(*ctx); scanOutBuf.destroy(*ctx);
    cellValuesBuf.destroy(*ctx); exposedMaskBuf.destroy(*ctx); smoothBuf.destroy(*ctx);
    scan.destroy();
    return res;
}

} // namespace sdfc
