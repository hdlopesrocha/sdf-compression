#include "Compressor.hpp"
#include "Serialization.hpp"
#include "Algorithms.hpp"
#include "RecursiveBuilder.hpp"
#include "SelfOptimizingBuilder.hpp"
#include "SymbolBuilder.hpp"
#include "Codec.hpp"
#include "../core/Util.hpp"
#include <cmath>
#include <algorithm>
#include <fstream>

namespace sdfc {

namespace {

void setupRootOctree(OctreeData& tree, const Vec3& center, float half, int maxLods, int primitiveCount,
                     int explanation, const std::vector<int>& lodDepth) {
    tree = OctreeData();
    tree.maxLods = maxLods;
    tree.lodDepth = lodDepth;
    if ((int)tree.lodDepth.size() < maxLods) tree.lodDepth.resize(maxLods, 0);
    OctreeNode root;
    root.center = center;
    root.half = half;
    root.parent = -1;
    root.firstChild = -1;
    root.depth = 0;
    root.flags = NodeLeaf | NodeNearSurf;
    root.residualIndex = -1;
    root.maxAvailableLod = maxLods - 1;
    root.primitiveCount = primitiveCount;
    root.explanation = explanation;
    tree.nodes.push_back(root);
    tree.leafCount = 1;
    tree.allocateBounds();
}

void analyzeRepeatedComponents(CompressedAsset& asset, std::vector<std::string>& stageLog) {
    if (asset.expr.empty()) return;
    std::vector<int> useCount(asset.expr.defs.size(), 0);
    for (auto& op : asset.expr.ops) {
        if (op.op == ExprOp::Prim && op.arg < asset.expr.insts.size()) {
            uint32_t d = asset.expr.insts[op.arg].primDef;
            if (d < useCount.size()) useCount[d]++;
        }
    }
    int exactRepeated = 0;
    for (int c : useCount) if (c > 1) exactRepeated += (c - 1);
    std::vector<uint32_t> usedDefs;
    for (size_t d = 0; d < asset.expr.defs.size(); ++d) if (useCount[d] > 0) usedDefs.push_back((uint32_t)d);
    int similarRepeated = 0;
    std::vector<bool> matched(usedDefs.size(), false);
    for (size_t i = 0; i < usedDefs.size(); ++i) {
        if (matched[i]) continue;
        const auto& a = asset.expr.defs[usedDefs[i]];
        for (size_t j = i + 1; j < usedDefs.size(); ++j) {
            if (matched[j]) continue;
            const auto& b = asset.expr.defs[usedDefs[j]];
            if (a.type != b.type) continue;
            bool similar = true;
            for (int k = 0; k < 4; ++k) {
                float scale = std::max(std::fabs(a.p[k]), std::fabs(b.p[k]));
                if (scale > 1e-4f && std::fabs(a.p[k] - b.p[k]) / scale > 0.18f) { similar = false; break; }
            }
            if (similar) { matched[i] = true; matched[j] = true; similarRepeated++; break; }
        }
    }
    int repeated = exactRepeated + similarRepeated;
    asset.symmetry.repeatedComponentCount = (uint32_t)repeated;
    asset.symmetry.repetitionComponents = repeated > 0;
    if (repeated > 0) asset.symmetry.repetitionDetected = true;
    if (similarRepeated > 0)
        stageLog.push_back(fmt("Repeated component analysis: %d exact shared instances, %d similar primitive pairs detected", exactRepeated, similarRepeated));
}

} // namespace

void Compressor::init(VulkanContext& context) {
    ctx = &context;
    discovery.init(*ctx);
    octreeBuilder.init(*ctx);
    spectral.init(*ctx);
    symmetry.init(*ctx);
    validator.init(*ctx, 48);
    ready = true;
}

void Compressor::destroy() {
    if (!ctx) return;
    discovery.destroy();
    octreeBuilder.destroy();
    spectral.destroy();
    symmetry.destroy();
    validator.destroy();
    ctx = nullptr; ready = false;
}

bool Compressor::compress(const CompressionConfig& cfgIn, CompressionOutput& out, bool saveToFile) {
    if (!ready) { out.error = "Compressor not initialized"; return false; }
    out = CompressionOutput();
    CompressionConfig cfg = cfgIn;
    double tTotal = nowSeconds();
    try {
        // 1. Mesh preprocessing
        MeshData mesh = loadObjMesh(cfg.inputPath, true, 1.0f);
        out.mesh = mesh;
        Vec3 gridMin{-cfg.rootHalfExtent, -cfg.rootHalfExtent, -cfg.rootHalfExtent};
        Vec3 gridMax{cfg.rootHalfExtent, cfg.rootHalfExtent, cfg.rootHalfExtent};
        Vec3 rootCenter{0, 0, 0};

        // 2. GPU BVH + reference SDF grid
        GpuReference ref;
        ref.init(*ctx);
        double t0 = nowSeconds();
        ref.build(mesh, cfg.referenceGridRes, gridMin, gridMax);
        double refTime = nowSeconds() - t0;
        out.stageLog.push_back(fmt("Reference GPU BVH (%d tris) + %d^3 SDF grid built in %.3fs", mesh.triangleCount, ref.gridDim, refTime));

        bool isHybrid = cfg.algorithm == CompressionAlgorithm::Hybrid;
        bool isAnalytical = cfg.algorithm == CompressionAlgorithm::Analytical;
        bool isRecursive = cfg.algorithm == CompressionAlgorithm::Recursive;
        bool isSelfOpt = cfg.algorithm == CompressionAlgorithm::SelfOptimizing;
        bool isSymbol = cfg.algorithm == CompressionAlgorithm::Symbol;
        bool isNew = isNewCodecAlgorithm(cfg.algorithm);
        bool isAdaptive = cfg.algorithm == CompressionAlgorithm::Adaptive;
        bool isNeural = cfg.algorithm == CompressionAlgorithm::NeuralEvolutionary || cfg.algorithm == CompressionAlgorithm::NeuralLodMimic || cfg.algorithm == CompressionAlgorithm::NeuralLodMimicNormal || cfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitz || cfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitzInterp || cfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryLodMimic || cfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic || cfg.algorithm == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic;
        bool isGridAlg = !isHybrid && !isAnalytical && !isRecursive && !isSelfOpt && !isSymbol && !isNew;

        SpectralInfo spectralInfo;
        SymmetryInfo symInfo;
        Expression expr;
        OctreeData octTree;
        AlgorithmData algData;
        RecursiveBuildResult recursiveResult;
        SelfOptimizingBuildResult selfOptResult;
        SymbolBuildResult symbolResult;
        CodecMetadata codecMeta;
        int maxDepthReached = 0;
        double specTime = 0.0, symTime = 0.0, primTime = 0.0;
        double octAnalyzeTime = 0.0, octFitTime = 0.0, octBoundsTime = 0.0;
        double algBuildTime = 0.0;

        if (!isGridAlg) {
            if (isNew) {
                // ---- New registry-backed codecs (predictive, block transform, BC4 texture, lifting, tensor train, adaptive) ----
                if (ref.gridHostCache.empty()) ref.downloadGrid(ref.gridHostCache);
                if (isAdaptive || (isNeural && cfg.neuralModelPath.empty() && cfg.automaticPrimitiveDiscovery)) {
                    double tp0 = nowSeconds();
                    if (cfg.automaticPrimitiveDiscovery) {
                        PrimitiveDiscoveryResult pr = discovery.run(ref, cfg, nullptr);
                        expr = pr.expr;
                        for (auto& l : pr.log) out.stageLog.push_back(l);
                        out.stageLog.push_back(fmt("Adaptive analytical base: %d primitives, %d defs, %d ops, fit loss %.6f -> %.6f in %.3fs",
                            expr.primitiveCount(), (int)expr.defs.size(), expr.opCount(), pr.initialLoss, pr.finalLoss, nowSeconds() - tp0));
                    } else if (isAdaptive) {
                        out.stageLog.push_back("Primitive discovery disabled for adaptive: using single bounding ellipsoid base");
                        Vec3 bmin = mesh.normalizedBounds.bmin, bmax = mesh.normalizedBounds.bmax;
                        Vec3 c = (bmin + bmax) * 0.5f, e = (bmax - bmin) * 0.5f * 0.9f;
                        PrimitiveDef def = makeEllipsoid(std::max(e.x, 0.02f), std::max(e.y, 0.02f), std::max(e.z, 0.02f));
                        PrimitiveInstance inst = makeInstance(def, c, Mat3::identity(), Vec3{1,1,1});
                        expr.appendPrimitive(def, inst, ExprOp::Union, 0.0f);
                    }
                    if (isAdaptive && expr.empty()) {
                        Vec3 bmin = mesh.normalizedBounds.bmin, bmax = mesh.normalizedBounds.bmax;
                        Vec3 c = (bmin + bmax) * 0.5f, e = (bmax - bmin) * 0.5f * 0.9f;
                        PrimitiveDef def = makeEllipsoid(std::max(e.x, 0.02f), std::max(e.y, 0.02f), std::max(e.z, 0.02f));
                        PrimitiveInstance inst = makeInstance(def, c, Mat3::identity(), Vec3{1,1,1});
                        expr.appendPrimitive(def, inst, ExprOp::Union, 0.0f);
                    }
                    if (!expr.empty()) {
                        out.stageLog.push_back(fmt("%s analytical base: %d primitives, %d defs, %d ops, fit %.3fs",
                            isNeural ? "Neural root" : "Adaptive", expr.primitiveCount(), (int)expr.defs.size(), expr.opCount(), nowSeconds() - tp0));
                    }
                    primTime = nowSeconds() - tp0;
                } else {
                    expr.clear();
                }
                symInfo = SymmetryInfo();
                spectralInfo = SpectralInfo();
                CodecContext cctx;
                cctx.vk = ctx;
                cctx.grid = &ref.gridHostCache;
                cctx.dim = ref.gridDim;
                cctx.gridMin = gridMin; cctx.gridMax = gridMax;
                cctx.cfg = &cfg; cctx.symmetry = &symInfo; cctx.spectral = &spectralInfo; cctx.expression = &expr;
                cctx.bc4UnormSupported = ctx->bc4UnormBlock || ctx->bc4UnormSampled;
                cctx.bc4SnormSupported = ctx->bc4SnormBlock || ctx->bc4SnormSampled;
                cctx.bc4UnormSampled = ctx->bc4UnormSampled;
                cctx.bc4SnormSampled = ctx->bc4SnormSampled;
                cctx.deviceName = ctx->deviceName;
                CodecBuildOutput cbout;
                std::string cerr;
                double tb0 = nowSeconds();
                if (!buildWithCodecRegistry(cctx, cfg.algorithm, cbout, &cerr)) {
                    out.error = std::string("Codec '") + algorithmName(cfg.algorithm) + "' compression failed: " + cerr;
                    ref.destroy();
                    return false;
                }
                algBuildTime = nowSeconds() - tb0;
                for (auto& l : cbout.log) out.stageLog.push_back(l);
                octTree = std::move(cbout.tree);
                algData = std::move(cbout.alg);
                codecMeta = std::move(cbout.codec);
                maxDepthReached = cbout.maxDepthReached;
                if (isAdaptive) {
                    octAnalyzeTime = codecMeta.adaptiveSearchTimeSec;
                    octFitTime = codecMeta.adaptiveSearchTimeSec + codecMeta.adaptiveOptimizeTimeSec;
                }
                out.stageLog.push_back(fmt("Codec '%s' built in %.3fs: %d LODs, %zu tree nodes, disk %.1f KB, runtime %.1f KB",
                    algorithmName(cfg.algorithm), algBuildTime, octTree.maxLods, octTree.nodes.size(),
                    algData.storedFieldBytes / 1024.0, algData.runtimeFieldBytes / 1024.0));
            } else {
            if (isHybrid || isRecursive || isSelfOpt || isSymbol) {
                // 3. Spectral analysis (optional; reused by recursive/self-optimizing model selection)
                double tSpec0 = nowSeconds();
                spectralInfo = spectral.analyze(ref, cfg);
                specTime = nowSeconds() - tSpec0;
                if (cfg.spectralAnalysis)
                    out.stageLog.push_back(fmt("Spectral analysis (N=%d): centroid %.3f, high-freq ratio %.3f, anisotropy %.2f, wavelet detail %.4g (%.3fs)",
                        spectralInfo.gridSize, spectralInfo.spectralCentroid, spectralInfo.highFreqRatio, spectralInfo.anisotropy, spectralInfo.meanDetailScore, specTime));
            }
            if (isHybrid || isSelfOpt || isSymbol) {
                // 4. Symmetry / repetition detection
                double tSym0 = nowSeconds();
                CompressionConfig symCfg = cfg;
                if (isSelfOpt) symCfg.symmetryThreshold = cfg.selfOptSymmetryTolerance;
                if (isSymbol) symCfg.symmetryThreshold = cfg.symbolSymmetryTolerance;
                symInfo = symmetry.detect(ref, symCfg);
                symTime = nowSeconds() - tSym0;
                if (isHybrid && symInfo.enabled && symInfo.reflection) {
                    int axis = -1;
                    for (int a = 0; a < 3; ++a) if (std::fabs(symInfo.mirrorNormal[a]) > 0.999f) axis = a;
                    bool centered = std::fabs(symInfo.mirrorOffset) < 1e-3f;
                    if (axis >= 0 && centered && cfg.symmetryDetection) {
                        symInfo.foldApplied = true;
                        symInfo.mirrorNormal = Vec3{0,0,0};
                        symInfo.mirrorNormal[axis] = 1.0f;
                        symInfo.mirrorOffset = 0.0f;
                    }
                }
                out.stageLog.push_back(fmt("Symmetry/repetition detection in %.3fs: reflection=%d axis=(%.0f,%.0f,%.0f) err=%.4f foldApplied=%d rotational=%d(N=%u) translation=%d",
                    symTime, (int)symInfo.reflection, symInfo.mirrorNormal.x, symInfo.mirrorNormal.y, symInfo.mirrorNormal.z,
                    symInfo.symmetryError, (int)symInfo.foldApplied, (int)symInfo.rotational, symInfo.rotationCount, (int)symInfo.translationPeriodic));
            }

            // 5. Analytical primitive discovery / fitting (LOD 0)
            double tPrim0 = nowSeconds();
            PrimitiveDiscoveryResult primRes;
            if (isRecursive || isSelfOpt) {
                bool enableExpr = isRecursive ? cfg.recursiveEnableAnalytical : cfg.selfOptEnableExpression;
                if (enableExpr && cfg.automaticPrimitiveDiscovery) {
                    primRes = discovery.run(ref, cfg, nullptr);
                    expr = primRes.expr;
                    primTime = nowSeconds() - tPrim0;
                    for (auto& l : primRes.log) out.stageLog.push_back(l);
                    out.stageLog.push_back(fmt("%s analytical root candidate: %d primitives, %d shared defs, %d graph ops, fit loss %.6f -> %.6f in %.3fs",
                        isSelfOpt ? "Self-optimizing" : "Recursive",
                        expr.primitiveCount(), (int)expr.defs.size(), expr.opCount(), primRes.initialLoss, primRes.finalLoss, primTime));
                } else {
                    primTime = 0.0;
                }
            } else if (isSymbol) {
                // Symbol dictionary compression discovers its own codebook from the reference
                // grid and does not need the analytical primitive expression graph.
                expr.clear();
                primTime = 0.0;
            } else {
                if (cfg.automaticPrimitiveDiscovery) {
                    primRes = discovery.run(ref, cfg, nullptr);
                } else {
                    if (ref.gridHostCache.empty()) ref.downloadGrid(ref.gridHostCache);
                    out.stageLog.push_back("Primitive discovery disabled: using single bounding ellipsoid");
                    Vec3 bmin = mesh.normalizedBounds.bmin, bmax = mesh.normalizedBounds.bmax;
                    Vec3 c = (bmin + bmax) * 0.5f, e = (bmax - bmin) * 0.5f * 0.9f;
                    PrimitiveDef def = makeEllipsoid(std::max(e.x, 0.02f), std::max(e.y, 0.02f), std::max(e.z, 0.02f));
                    PrimitiveInstance inst = makeInstance(def, c, Mat3::identity(), Vec3{1,1,1});
                    primRes.expr.appendPrimitive(def, inst, ExprOp::Union, 0.0f);
                    primRes.log.push_back("fallback ellipsoid");
                }
                primTime = nowSeconds() - tPrim0;
                for (auto& l : primRes.log) out.stageLog.push_back(l);
                out.stageLog.push_back(fmt("Analytical base: %d primitives, %d shared defs, %d graph ops, LOD0 fit loss %.6f -> %.6f in %.3fs",
                    primRes.expr.primitiveCount(), (int)primRes.expr.defs.size(), primRes.expr.opCount(), primRes.initialLoss, primRes.finalLoss, primTime));
                expr = primRes.expr;
            }

            if (isSymbol) {
                if (ref.gridHostCache.empty()) ref.downloadGrid(ref.gridHostCache);
                std::string serr;
                double tsym0 = nowSeconds();
                if (!buildSymbolAlgorithm(ref, cfg, symInfo, spectralInfo, symbolResult, &serr)) {
                    out.error = "Symbol dictionary compression failed: " + serr;
                    ref.destroy();
                    return false;
                }
                algBuildTime = nowSeconds() - tsym0;
                octAnalyzeTime = symbolResult.fitTimeSec;
                octFitTime = symbolResult.fitTimeSec;
                for (auto& l : symbolResult.log) out.stageLog.push_back(l);
                octTree = std::move(symbolResult.tree);
                algData = std::move(symbolResult.alg);
                expr.clear();
                maxDepthReached = 0;
                for (const auto& n : octTree.nodes) maxDepthReached = std::max(maxDepthReached, n.depth);
                out.stageLog.push_back(fmt("Symbol dictionary built in %.3fs total (fit %.3fs, optimize %.3fs, status %s)",
                    nowSeconds() - tsym0, symbolResult.fitTimeSec, symbolResult.optimizeTimeSec, symbolResult.globalStatus.c_str()));
            } else if (isSelfOpt) {
                if (ref.gridHostCache.empty()) ref.downloadGrid(ref.gridHostCache);
                SelfOptimizingBuildResult soRes;
                std::string serr;
                double ts0 = nowSeconds();
                if (!buildSelfOptimizingAlgorithm(ref, cfg, expr, symInfo, spectralInfo, soRes, &serr)) {
                    out.error = "Self-optimizing compression failed: " + serr;
                    ref.destroy();
                    return false;
                }
                algBuildTime = soRes.buildTimeSec;
                octAnalyzeTime = soRes.fitTimeSec;
                octFitTime = soRes.fitTimeSec;
                for (auto& l : soRes.log) out.stageLog.push_back(l);
                octTree = std::move(soRes.tree);
                algData = std::move(soRes.alg);
                maxDepthReached = 0;
                for (const auto& n : octTree.nodes) maxDepthReached = std::max(maxDepthReached, n.depth);
                if (!soRes.usesExpression) expr.clear();
                selfOptResult = soRes;
                out.stageLog.push_back(fmt("Self-optimizing hierarchy optimized in %.3fs total (fit %.3fs, optimize %.3fs, status %s)",
                    nowSeconds() - ts0, soRes.fitTimeSec, soRes.optimizeTimeSec, soRes.globalStatus.c_str()));
            } else if (isRecursive) {
                if (ref.gridHostCache.empty()) ref.downloadGrid(ref.gridHostCache);
                RecursiveBuildResult recRes;
                std::string rerr;
                double tr0 = nowSeconds();
                if (!buildRecursiveAlgorithm(ref, cfg, expr, spectralInfo, recRes, &rerr)) {
                    out.error = "Recursive compression failed: " + rerr;
                    ref.destroy();
                    return false;
                }
                algBuildTime = recRes.buildTimeSec;
                octFitTime = recRes.buildTimeSec;
                for (auto& l : recRes.log) out.stageLog.push_back(l);
                octTree = std::move(recRes.tree);
                algData = std::move(recRes.alg);
                maxDepthReached = 0;
                for (const auto& n : octTree.nodes) maxDepthReached = std::max(maxDepthReached, n.depth);
                if (!recRes.usesExpression) expr.clear();
                // Save recursive stats for metadata below.
                recursiveResult = recRes;
            } else if (isHybrid) {
                // 6. Adaptive octree + hierarchical trilinear residuals (time-budget aware)
                double tOct0 = nowSeconds();
                CompressionConfig octCfg = cfg;
                if (cfg.maxCompressionTimeSec > 0.05f) {
                    double elapsed = nowSeconds() - tTotal;
                    if (elapsed > cfg.maxCompressionTimeSec * 0.35) {
                        int newDepth = std::max(3, octCfg.maxOctreeDepth - 1);
                        if (newDepth != octCfg.maxOctreeDepth) {
                            out.stageLog.push_back(fmt("Compression time budget (%.2fs): max octree depth reduced %d -> %d at %.2fs elapsed",
                                                       cfg.maxCompressionTimeSec, octCfg.maxOctreeDepth, newDepth, elapsed));
                            octCfg.maxOctreeDepth = newDepth;
                        }
                    }
                    if (elapsed > cfg.maxCompressionTimeSec * 0.7) {
                        int newDepth = std::max(2, octCfg.maxOctreeDepth - 2);
                        out.stageLog.push_back(fmt("Compression time budget exceeded: max octree depth reduced to %d", newDepth));
                        octCfg.maxOctreeDepth = newDepth;
                    }
                }
                OctreeBuildResult octRes = octreeBuilder.run(ref, expr, octCfg, symInfo.foldApplied ? &symInfo : nullptr, &spectralInfo);
                octAnalyzeTime = octRes.analyzeTimeSec;
                octFitTime = octRes.fitTimeSec;
                octBoundsTime = octRes.boundsTimeSec;
                maxDepthReached = octRes.maxDepthReached;
                octTree = std::move(octRes.tree);
                for (auto& l : octRes.log) out.stageLog.push_back(l);
            } else {
                // Analytical-only algorithm: procedural SDF expression graph, no residuals
                std::vector<int> ld = {0};
                setupRootOctree(octTree, rootCenter, cfg.rootHalfExtent, 1, expr.primitiveCount(), ExplainAnalyticalSufficient, ld);
                maxDepthReached = 0;
                out.stageLog.push_back("Analytical algorithm: residual hierarchy skipped (procedural expression graph only)");
            }
            }
        } else {
            // ---- Grid-based compression algorithms ----
            if (ref.gridHostCache.empty()) ref.downloadGrid(ref.gridHostCache);
            const std::vector<float>& grid = ref.gridHostCache;
            int dim = ref.gridDim;
            double ta0 = nowSeconds();
            std::string berr;
            bool built = true;
            int waveletMaxLevel = 0;
            int waveletLods = 1;
            switch (cfg.algorithm) {
                case CompressionAlgorithm::NoCompression:
                    built = buildDenseGridAlgorithm(grid, dim, gridMin, gridMax, cfg.algorithm, algData, &berr);
                    break;
                case CompressionAlgorithm::Uniform16:
                    built = buildDenseGridAlgorithm(grid, dim, gridMin, gridMax, cfg.algorithm, algData, &berr);
                    break;
                case CompressionAlgorithm::Deflate16:
                    built = buildDenseGridAlgorithm(grid, dim, gridMin, gridMax, cfg.algorithm, algData, &berr);
                    break;
                case CompressionAlgorithm::NarrowBand:
                    built = buildNarrowBandAlgorithm(grid, dim, gridMin, gridMax, cfg.narrowBandWidth, cfg.narrowBandBlock, algData, &berr);
                    break;
                case CompressionAlgorithm::Wavelet: {
                    while ((1 << waveletMaxLevel) < dim) waveletMaxLevel++;
                    waveletLods = std::clamp(cfg.maxLods, 1, std::max(1, waveletMaxLevel));
                    built = buildWaveletAlgorithm(grid, dim, gridMin, gridMax, cfg.waveletThreshold, waveletLods, algData, &berr);
                    break;
                }
                default:
                    built = false; berr = "unhandled algorithm";
                    break;
            }
            algBuildTime = nowSeconds() - ta0;
            if (!built) { out.error = "Algorithm compress failed: " + berr; ref.destroy(); return false; }
            if (algData.storedFieldBytes == 0) algData.storedFieldBytes = algData.gpuWords.size() * 4;

            std::vector<int> ld;
            int maxLods = 1;
            int algMaxDepth = 0;
            if (cfg.algorithm == CompressionAlgorithm::Wavelet) {
                ld = waveletLodCutoffs(waveletMaxLevel, waveletLods);
                maxLods = (int)ld.size();
                algMaxDepth = waveletMaxLevel;
            } else {
                ld = {0};
                maxLods = 1;
                algMaxDepth = 0;
            }
            setupRootOctree(octTree, rootCenter, cfg.rootHalfExtent, maxLods, 0, ExplainResidualPolynomial, ld);
            maxDepthReached = algMaxDepth;
            switch (cfg.algorithm) {
                case CompressionAlgorithm::NoCompression:
                    out.stageLog.push_back(fmt("Algorithm 'none' (uncompressed dense FP32 %d^3 grid, trilinear): %.1f KB payload built in %.3fs",
                        dim, algData.storedFieldBytes / 1024.0, algBuildTime));
                    break;
                case CompressionAlgorithm::Uniform16:
                    out.stageLog.push_back(fmt("Algorithm 'uniform16' (dense FP16 %d^3 grid, trilinear): %.1f KB payload built in %.3fs",
                        dim, algData.storedFieldBytes / 1024.0, algBuildTime));
                    break;
                case CompressionAlgorithm::Deflate16:
                    out.stageLog.push_back(fmt("Algorithm 'deflate16' (FP16 %d^3 grid + zlib deflate): compressed %zu B (%.1f KB), runtime inflated %.1f KB, built in %.3fs",
                        dim, algData.compressedBlob.size(), algData.storedFieldBytes / 1024.0, algData.runtimeFieldBytes / 1024.0, algBuildTime));
                    break;
                case CompressionAlgorithm::NarrowBand:
                    out.stageLog.push_back(fmt("Algorithm 'narrowband' (band +/-%.3f, %d^3-cell FP16 bricks, %llu/%llu bricks kept, %d^3 grid): %.1f KB payload built in %.3fs",
                        algData.bandWidth, algData.bandBlock, (unsigned long long)algData.keptBricks,
                        (unsigned long long)(algData.bandBricksAxis * algData.bandBricksAxis * algData.bandBricksAxis),
                        dim, algData.storedFieldBytes / 1024.0, algBuildTime));
                    break;
                case CompressionAlgorithm::Wavelet:
                    out.stageLog.push_back(fmt("Algorithm 'wavelet' (sparse 3D Haar/WHT, %d levels, threshold %.6f, %llu kept detail cells, int8 coefficients): %.1f KB payload built in %.3fs",
                        algData.waveletLevels, algData.waveletThreshold, (unsigned long long)algData.keptDetailCells,
                        algData.storedFieldBytes / 1024.0, algBuildTime));
                    break;
                default: break;
            }
        }

        // 7. Assemble asset
        CompressedAsset asset;
        asset.originalBounds = mesh.originalBounds;
        asset.normalizedBounds = mesh.normalizedBounds;
        asset.originalCenter = mesh.originalCenter;
        asset.normalizationScale = mesh.normalizationScale;
        asset.rootMin = gridMin; asset.rootMax = gridMax; asset.rootHalf = cfg.rootHalfExtent;
        asset.maxLods = octTree.maxLods;
        asset.maxOctreeDepth = maxDepthReached;
        asset.lodDepth = octTree.lodDepth;
        asset.expr = expr;
        asset.octree = octTree;
        asset.symmetry = symInfo;
        asset.spectral = spectralInfo;
        asset.alg = algData;
        asset.codec = codecMeta;
        if (isGridAlg || (isNew && !isAdaptive)) {
            asset.symmetry = SymmetryInfo();
            asset.spectral = SpectralInfo();
            asset.expr.clear();
        }
        asset.meta.algorithmId = (int)cfg.algorithm;
        asset.meta.algorithmName = algorithmName(cfg.algorithm);
        analyzeRepeatedComponents(asset, out.stageLog);

        // 8. Validation of all LODs
        double tVal0 = nowSeconds();
        std::vector<SurfaceSample> samples = generateSurfaceSamples(mesh, std::clamp(cfg.validationSamples, 1000, 60000));
        auto metrics = validator.validateAllLods(asset, ref, samples, cfg, true);
        double valTime = nowSeconds() - tVal0;
        asset.perLodMetrics = metrics;
        if (!metrics.empty()) {
            asset.validation = metrics.back();
        }
        asset.meta.targetSatisfiedFinest = asset.validation.thresholdSatisfied;
        asset.meta.thresholdReport = asset.validation.thresholdReport;
        asset.meta.validationReportText.clear();
        for (size_t l = 0; l < metrics.size(); ++l) {
            const auto& m = metrics[l];
            asset.meta.validationReportText += fmt("LOD %zu: sdf_rms=%.6f surface_rms=%.6f surface_max=%.6f normal_mean_deg=%.2f grad_dev=%.3f topology(IoU=%.4f comps=%d/%d thin=%.3f)%s\n",
                l, m.sdfRms, m.surfaceRmsDisp, m.surfaceMaxDisp, m.normalMeanDeg, m.gradMagMeanDev, m.occupancyIoU, m.refComponents, m.compComponents, m.thinFeatureRecall,
                l + 1 == metrics.size() ? (m.thresholdSatisfied ? " [satisfied]" : " [UNSATISFIED]") : "");
        }
        out.stageLog.push_back(fmt("Validation finished in %.3fs", valTime));

        // Populate root error bounds for grid / analytical single-root representations so that
        // runtime LOD selection and inspection UI have conservative per-LOD bounds.
        if (isGridAlg || isAnalytical || (isNew && !isAdaptive && !isNeural)) {
            for (int l = 0; l < asset.maxLods; ++l) {
                float smax = l < (int)metrics.size() ? metrics[l].surfaceMaxDisp : 1.0f;
                float srms = l < (int)metrics.size() ? metrics[l].surfaceRmsDisp : 1.0f;
                float bound = std::max(smax * 1.25f, 1e-4f);
                asset.octree.nodes[0].errorBound[l] = bound;
                asset.octree.nodes[0].rmsError[l] = srms;
                asset.octree.errorBounds[l] = bound;
                asset.octree.rmsErrors[l] = srms;
            }
        }

        // 9. Half-precision residual storage option (hybrid octree residuals only)
        asset.meta.halfResidualsEnabled = false;
        asset.meta.halfResidualsValidated = false;
        if (isHybrid && cfg.halfResiduals) {
            CompressedAsset halfAsset = asset;
            for (auto& r : halfAsset.octree.residuals) {
                for (int k = 0; k < 8; ++k) r.c[k] = decodeHalfBits(encodeHalfBits(r.c[k]));
            }
            CompressionConfig vcfg = cfg;
            vcfg.includeValidationSamples = false;
            auto hm = validator.validateAllLods(halfAsset, ref, samples, vcfg, true);
            float baseRms = asset.validation.surfaceRmsDisp;
            float halfRms = hm.empty() ? baseRms : hm.back().surfaceRmsDisp;
            float baseMax = asset.validation.surfaceMaxDisp;
            float halfMax = hm.empty() ? baseMax : hm.back().surfaceMaxDisp;
            float relRms = baseRms > 1e-6f ? (halfRms - baseRms) / baseRms : 0.0f;
            bool ok = relRms <= 0.05f && halfMax <= std::max(baseMax * 1.05f, baseMax + 5e-5f);
            if (ok) {
                asset.octree.residuals = halfAsset.octree.residuals;
                asset.meta.halfResidualsEnabled = true;
                asset.meta.halfResidualsValidated = true;
                asset.perLodMetrics = hm;
                if (!hm.empty()) { asset.validation = hm.back(); asset.meta.targetSatisfiedFinest = asset.validation.thresholdSatisfied; asset.meta.thresholdReport = asset.validation.thresholdReport; }
                out.stageLog.push_back(fmt("Half-precision residual storage validated: surface rms %.6f -> %.6f (%.2f%%), max %.6f -> %.6f -> ENABLED",
                    baseRms, halfRms, relRms * 100.0f, baseMax, halfMax));
            } else {
                asset.meta.halfResidualsEnabled = false;
                asset.meta.halfResidualsValidated = true;
                out.stageLog.push_back(fmt("Half-precision residual storage FAILED validation: surface rms %.6f -> %.6f (%.2f%%), max %.6f -> %.6f -> keeping FP32",
                    baseRms, halfRms, relRms * 100.0f, baseMax, halfMax));
            }
        }

        // 10. Transition safety check: validated GPU blend between the last two LODs
        {
            const auto& tv = validator.lastTransition;
            asset.transitionSafe = tv.tested && tv.safe;
            asset.meta.transitionSafe = asset.transitionSafe;
            asset.meta.validationReportText += fmt("Transition blend validation: %s\n", tv.tested ? tv.report.c_str() : "not tested (single LOD or no surface samples)");
            if (tv.tested) out.stageLog.push_back("Transition blend validation: " + tv.report);
        }

        // 11. Optional reference data (accounted separately from the compressed core)
        asset.refSurfaceSamples = samples;
        asset.hasReferenceSamples = cfg.includeValidationSamples && !samples.empty();
        if (cfg.embedReference) {
            ref.downloadGrid(ref.gridHostCache);
            asset.refGrid = ref.gridHostCache;
            asset.refGridDim = ref.gridDim;
            asset.refGridMin = ref.gridMin;
            asset.refGridMax = ref.gridMax;
            asset.hasReferenceGrid = true;
        }

        // 12. Metadata & size accounting
        CompressedAsset& a = asset;
        auto& m = a.meta;
        m.sourcePath = cfg.inputPath;
        m.preset = cfg.preset;
        m.algorithmName = algorithmName(cfg.algorithm);
        m.algorithmId = (int)cfg.algorithm;
        m.fieldGridDim = isGridAlg ? algData.gridDim : 0;
        m.algorithmBuildTimeSec = algBuildTime;
        m.storedFieldBytes = algData.storedFieldBytes;
        m.runtimeFieldBytes = algData.runtimeFieldBytes;
        m.keptBricks = algData.keptBricks;
        m.keptDetailCells = algData.keptDetailCells;
        m.bandWidth = algData.bandWidth;
        m.waveletThreshold = algData.waveletThreshold;
        m.waveletLevels = algData.waveletLevels;
        m.coordinateSystem = "normalized-y-up";
        m.weights = cfg.weights;
        m.maxPrimitivesRequested = cfg.maxPrimitives;
        m.maxLods = a.maxLods;
        m.maxOctreeDepth = a.maxOctreeDepth;
        m.referenceBuildTimeSec = refTime;
        m.spectralTimeSec = specTime;
        m.symmetryTimeSec = symTime;
        m.primitiveDiscoveryTimeSec = primTime;
        m.octreeBuildTimeSec = octAnalyzeTime + octFitTime;
        m.residualFitTimeSec = octFitTime;
        m.errorBoundsTimeSec = octBoundsTime;
        m.validationTimeSec = valTime;
        m.totalCompressionTimeSec = nowSeconds() - tTotal;
        m.primitiveCount = a.expr.primitiveCount();
        m.primitiveDefCount = (int)a.expr.defs.size();
        m.exprNodeCount = a.expr.opCount();
        m.octreeNodeCount = (int)a.octree.nodes.size();
        m.octreeLeafCount = a.octree.leafCount;
        m.residualRecordCount = a.octree.residuals.size();
        m.residualBytes = a.octree.residuals.size() * (a.meta.halfResidualsEnabled ? 16 : 32);
        m.expressionBytes = a.expr.defs.size() * 40 + a.expr.insts.size() * 76 + a.expr.ops.size() * 16;
        m.octreeBytes = a.octree.nodes.size() * 52 + (uint64_t)a.octree.nodes.size() * (uint64_t)a.maxLods * 6;
        if (isSymbol) {
            m.residualBytes = 0;
            m.residualRecordCount = 0;
            m.fieldGridDim = 0;
            m.storedFieldBytes = algData.storedFieldBytes;
            m.runtimeFieldBytes = algData.runtimeFieldBytes;
            m.symbolDictBytes = symbolResult.dictBytes;
            m.symbolCoeffBytes = symbolResult.coeffBytes;
            m.symbolDescriptorCount = symbolResult.descriptorCount;
            m.symbolPatchCount = symbolResult.patchCount;
            m.symbolCandidateEvals = symbolResult.candidateEvals;
            m.symbolBlockSymbols = symbolResult.blockSymbols;
            m.symbolCosineSymbols = symbolResult.cosineSymbols;
            m.symbolBlockNodes = symbolResult.blockNodes;
            m.symbolCosineNodes = symbolResult.cosineNodes;
            m.symbolResidualNodes = symbolResult.residualNodes;
            m.symbolFallbackBlockNodes = symbolResult.fallbackBlockNodes;
            m.symbolFallbackPolyNodes = symbolResult.fallbackPolyNodes;
            m.symbolLeafNodes = symbolResult.leafNodes;
            m.symbolSubdividedNodes = symbolResult.subdividedNodes;
            m.symbolDepthLimited = symbolResult.depthLimited;
            m.symbolBudgetLimited = symbolResult.budgetLimited;
            m.symbolClassifiedLeaves = symbolResult.classifiedLeaves;
            m.symbolBoundCertifiedNodes = symbolResult.boundCertifiedNodes;
            m.symbolBoundEmpiricalNodes = symbolResult.boundEmpiricalNodes;
            m.symbolPrunedSymbols = symbolResult.prunedSymbols;
            m.symbolMergedSymbols = symbolResult.mergedSymbols;
            m.symbolReassignedNodes = symbolResult.reassignedNodes;
            m.symbolSplitSymbols = symbolResult.splitSymbols;
            m.symbolResidualLayer1 = symbolResult.residualLayer1;
            m.symbolResidualLayer2 = symbolResult.residualLayer2;
            m.symbolResidualLayer3 = symbolResult.residualLayer3;
            m.symbolFitTimeSec = symbolResult.fitTimeSec;
            m.symbolOptimizeTimeSec = symbolResult.optimizeTimeSec;
            m.symbolBlendDelta = symbolResult.blendDelta;
            m.symbolEntropyBits = symbolResult.entropyBits;
            m.symbolQuantBits = symbolResult.quantBits;
            m.symbolOptimizationStatus = symbolResult.globalStatus;
            m.symbolGlobalOptimized = symbolResult.globalOptimized;
            m.symbolBudgetExhausted = symbolResult.budgetExhausted;
            m.expressionBytes = 0;
            m.totalCompressedBytes = 1024 + (uint64_t)m.octreeBytes + algData.storedFieldBytes;
        } else if (isSelfOpt) {
            m.residualBytes = 0;
            m.residualRecordCount = 0;
            m.fieldGridDim = 0;
            m.storedFieldBytes = algData.storedFieldBytes;
            m.runtimeFieldBytes = algData.runtimeFieldBytes;
            m.selfOptCoeffCount = selfOptResult.coefficientCount;
            m.selfOptModelBytes = selfOptResult.coefficientBytes;
            m.selfOptDescriptorCount = selfOptResult.modelDescriptorCount;
            m.selfOptCandidateEvaluations = selfOptResult.candidateEvaluations;
            m.selfOptParetoFrontierTotal = selfOptResult.paretoFrontierTotal;
            m.selfOptSharedBytesSaved = selfOptResult.sharedBytesSaved;
            m.selfOptSharedNodes = selfOptResult.sharedNodes;
            m.selfOptTransformedNodes = selfOptResult.transformedNodes;
            m.selfOptSymmetrySkippedNodes = selfOptResult.symmetrySkippedNodes;
            m.selfOptConstNodes = selfOptResult.modelNodeCounts[0];
            m.selfOptLinearNodes = selfOptResult.modelNodeCounts[1];
            m.selfOptQuadraticNodes = selfOptResult.modelNodeCounts[2];
            m.selfOptSpectralNodes = selfOptResult.modelNodeCounts[3];
            m.selfOptExpressionNodes = selfOptResult.modelNodeCounts[4];
            m.selfOptPrimitiveNodes = selfOptResult.modelNodeCounts[5];
            m.selfOptWaveletNodes = selfOptResult.modelNodeCounts[6];
            m.selfOptComposedNodes = selfOptResult.modelNodeCounts[7];
            m.selfOptLeafNodes = selfOptResult.leafNodes;
            m.selfOptSubdividedNodes = selfOptResult.subdividedNodes;
            m.selfOptGlobalCompared = selfOptResult.globalCompared;
            m.selfOptGlobalSubdivided = selfOptResult.globalSubdivided;
            m.selfOptDepthLimited = selfOptResult.depthLimited;
            m.selfOptBudgetLimited = selfOptResult.budgetLimited;
            m.selfOptClassifiedLeaves = selfOptResult.classifiedLeaves;
            m.selfOptBoundCertifiedNodes = selfOptResult.boundCertifiedNodes;
            m.selfOptBoundEmpiricalNodes = selfOptResult.boundEmpiricalNodes;
            m.selfOptSpectralPredCount = selfOptResult.spectralPredCount;
            m.selfOptSpectralPredMAE = selfOptResult.spectralPredMAE;
            m.selfOptFitTimeSec = (float)selfOptResult.fitTimeSec;
            m.selfOptOptimizeTimeSec = (float)selfOptResult.optimizeTimeSec;
            m.selfOptBlendDelta = selfOptResult.blendDelta;
            m.selfOptQuantBits = selfOptResult.quantBits;
            m.selfOptGlobalStatus = selfOptResult.globalStatus;
            m.selfOptGlobalOptimized = selfOptResult.globalOptimized;
            m.selfOptBudgetExhausted = selfOptResult.budgetExhausted;
            m.totalCompressedBytes = 1024 + m.expressionBytes + (uint64_t)m.octreeBytes + algData.storedFieldBytes;
        } else if (isRecursive) {
            m.residualBytes = 0;
            m.residualRecordCount = 0;
            m.fieldGridDim = 0;
            m.storedFieldBytes = algData.storedFieldBytes;
            m.runtimeFieldBytes = algData.runtimeFieldBytes;
            m.recursiveCoeffCount = recursiveResult.coefficientCount;
            m.recursiveModelBytes = recursiveResult.coefficientBytes;
            m.recursiveModelDescriptorCount = recursiveResult.modelDescriptorCount;
            m.recursiveCertifiedLeaves = recursiveResult.certifiedLeaves;
            m.recursiveClassifiedLeaves = recursiveResult.classifiedLeaves;
            m.recursiveBudgetLimitedLeaves = recursiveResult.budgetLimitedLeaves;
            m.recursiveConstantNodes = recursiveResult.modelNodeCounts[0];
            m.recursiveLinearNodes = recursiveResult.modelNodeCounts[1];
            m.recursiveQuadraticNodes = recursiveResult.modelNodeCounts[2];
            m.recursiveSpectralNodes = recursiveResult.modelNodeCounts[3];
            m.recursiveExpressionNodes = recursiveResult.modelNodeCounts[4];
            m.recursiveBlendDelta = cfg.recursiveBlendDelta;
            m.recursiveQuantBits = cfg.recursiveQuantBits;
            m.totalCompressedBytes = 1024 + m.expressionBytes + (uint64_t)m.octreeBytes + algData.storedFieldBytes;
        } else if (isNew) {
            m.residualBytes = 0;
            m.residualRecordCount = 0;
            m.fieldGridDim = algData.gridDim;
            m.storedFieldBytes = algData.storedFieldBytes;
            m.runtimeFieldBytes = algData.runtimeFieldBytes;
            m.totalCompressedBytes = 1024 + m.expressionBytes + (uint64_t)m.octreeBytes + algData.storedFieldBytes;
        } else if (isGridAlg) {
            m.expressionBytes = 0;
            m.residualBytes = 0;
            m.octreeBytes = 0;
            m.primitiveCount = 0; m.primitiveDefCount = 0; m.exprNodeCount = 0;
            m.octreeNodeCount = 1; m.octreeLeafCount = 1; m.residualRecordCount = 0;
            m.totalCompressedBytes = 1024 + algData.storedFieldBytes;
        } else {
            m.totalCompressedBytes = 1024 + m.expressionBytes + m.residualBytes + (uint64_t)m.octreeBytes;
        }
        if (isNeural) {
            m.residualBytes = 0; m.residualRecordCount = 0; m.fieldGridDim = 0;
            m.storedFieldBytes = algData.storedFieldBytes;
            m.runtimeFieldBytes = algData.runtimeFieldBytes;
            m.primitiveCount = codecMeta.neuralPrimitives;
            m.primitiveDefCount = codecMeta.neuralDictionaryEntries;
            m.exprNodeCount = codecMeta.neuralInstructions;
            m.neuralPrimitiveCount = (uint64_t)codecMeta.neuralPrimitives;
            m.neuralInstructionCount = (uint64_t)codecMeta.neuralInstructions;
            m.neuralDictionaryEntries = (uint64_t)codecMeta.neuralDictionaryEntries;
            m.neuralDictionaryRefs = (uint64_t)codecMeta.neuralDictionaryRefs;
            m.neuralNodeCount = codecMeta.neuralNodes;
            m.neuralLeafNodes = codecMeta.neuralLeaves;
            m.neuralSubdividedNodes = codecMeta.neuralSubdivided;
            m.neuralMaxDepth = codecMeta.neuralMaxDepth;
            m.neuralGenerationCount = codecMeta.neuralGenerationCount;
            m.neuralPopulationSize = codecMeta.neuralPopulationSize;
            m.neuralParetoCount = codecMeta.neuralParetoCount;
            m.neuralTrainingTimeSec = codecMeta.neuralTrainingTimeSec;
            m.neuralErrorMapMax = codecMeta.neuralErrorMapMax;
            m.neuralGuidanceDelta = codecMeta.neuralGuidanceDelta;
            m.neuralModelSource = codecMeta.neuralModelSource;
            m.neuralQuantBits = codecMeta.quantBits;
            m.neuralSelection = codecMeta.neuralSelection;
            m.neuralModelFormat = codecMeta.neuralModelFormat;
            m.neuralCoordinateSystem = codecMeta.neuralCoordinateSystem;
            m.totalCompressedBytes = 1024 + (uint64_t)m.octreeBytes + algData.storedFieldBytes;
        }
        if (cfg.algorithm == CompressionAlgorithm::Xdf) {
            const auto& xc = asset.codec;
            m.xdfPages = xc.xdfPages; m.xdfCells = xc.xdfCells;
            m.xdfInternalCells = xc.xdfInternalCells; m.xdfLeafCells = xc.xdfLeafCells;
            m.xdfCoeffCount = xc.xdfCoeffCount; m.xdfCoeffWords = xc.xdfCoeffWords;
            m.xdfQuantBits = xc.xdfQuantBits; m.xdfMaxDepth = xc.xdfMaxDepth; m.xdfMaxLods = xc.xdfMaxLods;
            m.xdfClassifiedOutside = xc.xdfClassifiedOutside; m.xdfClassifiedInside = xc.xdfClassifiedInside;
            m.xdfBudgetLimited = xc.xdfBudgetLimited;
            m.xdfBlendDelta = xc.xdfBlendDelta; m.xdfMaxCertBound = xc.xdfMaxCertBound;
            m.xdfMaxLip = xc.xdfMaxLip; m.xdfEmpiricalMax = xc.xdfEmpiricalMax;
            m.xdfBuildTimeSec = xc.xdfBuildTimeSec;
            m.totalCompressedBytes = 1024 + (uint64_t)m.expressionBytes + (uint64_t)m.octreeBytes + algData.storedFieldBytes;
        }
        m.referenceGridBytes = a.hasReferenceGrid ? a.refGrid.size() * 4 : 0;
        m.referenceSampleBytes = a.hasReferenceSamples ? a.refSurfaceSamples.size() * sizeof(SurfaceSample) : 0;
        {
            std::ifstream f(cfg.inputPath, std::ios::binary | std::ios::ate);
            m.originalMeshBytes = f ? (uint64_t)f.tellg() : 0;
        }
        m.sourceTriangles = mesh.triangleCount;
        m.sourceVertices = mesh.vertexCount;
        m.uncompressedGridBytes = (uint64_t)ref.gridDim * ref.gridDim * ref.gridDim * 4;
        m.compressionRatioVsGrid = m.totalCompressedBytes > 0 ? (float)m.uncompressedGridBytes / (float)m.totalCompressedBytes : 0.0f;
        m.compressionRatioVsMesh = m.totalCompressedBytes > 0 ? (float)m.originalMeshBytes / (float)m.totalCompressedBytes : 0.0f;
        m.symmetryDetected = a.symmetry.enabled;
        m.repetitionDetected = a.symmetry.repetitionDetected;
        m.feasibilityNotes = a.validation.thresholdReport;
        m.stageReport = out.stageLog;
        m.availableLods = a.maxLods;
        m.progressive = cfg.progressive;
        if (cfg.stopAfterLod >= 0) {
            int avail = std::clamp(cfg.stopAfterLod + 1, 1, a.maxLods);
            m.availableLods = avail;
            out.stageLog.push_back(fmt("Progressive mode: asset published with %d/%d LODs available", avail, a.maxLods));
            m.stageReport = out.stageLog;
        }

        {
            auto& cm = asset.codec;
            if (!cm.present) cm = CodecMetadata();
            cm.present = true;
            cm.evaluatorType = asset.alg.evaluatorType;
            cm.codecName = algorithmName(cfg.algorithm);
            if (cm.registryVersion.empty()) cm.registryVersion = codecRegistryVersion();
            cm.diskBytes = asset.alg.storedFieldBytes;
            cm.runtimeBytes = asset.alg.runtimeFieldBytes;
            if (cm.blockCount == 0) cm.blockCount = asset.octree.nodes.size();
            asset.meta.storedFieldBytes = asset.alg.storedFieldBytes;
            asset.meta.runtimeFieldBytes = asset.alg.runtimeFieldBytes;
            if (isNew && !isAdaptive) m.totalCompressedBytes = 1024 + m.expressionBytes + (uint64_t)m.octreeBytes + asset.alg.storedFieldBytes;
        }
        out.asset = std::move(asset);
        {
            const auto& om = out.asset.meta;
            out.stageLog.push_back(fmt("Compression complete in %.2fs [%s]: %d primitives, %d octree nodes, %zu residual records, %.2fx vs sampled grid, %.2fx vs mesh (core %.1f KB); finest validation: %s",
                om.totalCompressionTimeSec, om.algorithmName.c_str(), om.primitiveCount, om.octreeNodeCount, out.asset.octree.residuals.size(),
                om.compressionRatioVsGrid, om.compressionRatioVsMesh, om.totalCompressedBytes / 1024.0,
                out.asset.validation.thresholdReport.c_str()));
        }

        if (saveToFile && !cfg.outputPath.empty()) {
            std::string err;
            if (!saveAsset(cfg.outputPath, out.asset, &err)) {
                out.error = "Failed to save asset: " + err;
                ref.destroy();
                return false;
            }
            std::ifstream f(cfg.outputPath, std::ios::binary | std::ios::ate);
            if (f) {
                uint64_t exact = (uint64_t)f.tellg();
                out.asset.meta.feasibilityNotes += fmt(" | on-disk file size %.1f KB (including optional reference data %.1f KB)",
                    exact / 1024.0, (out.asset.meta.referenceGridBytes + out.asset.meta.referenceSampleBytes) / 1024.0);
            }
        }
        ref.destroy();
        out.ok = true;
        for (auto& l : out.stageLog) LOGI("[compress] %s", l.c_str());
        return true;
    } catch (const std::exception& e) {
        out.error = e.what();
        LOGE("Compression failed: %s", e.what());
        return false;
    }
}

} // namespace sdfc
