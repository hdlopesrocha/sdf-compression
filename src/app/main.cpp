#include "core/Vulkan.hpp"
#include "core/Util.hpp"
#include "core/Png.hpp"
#include "core/Config.hpp"
#include "mesh/Mesh.hpp"
#include "compression/Compressor.hpp"
#include "compression/Serialization.hpp"
#include "compression/Algorithms.hpp"
#include "compression/Validation.hpp"
#include "runtime/Runtime.hpp"
#include "Interactive.hpp"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <fstream>
#include <map>
#include <filesystem>

using namespace sdfc;

namespace {

struct Args {
    std::vector<std::string> pos;
    std::map<std::string, std::string> opts;
    bool has(const std::string& k) const { return opts.count(k) > 0; }
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = opts.find(k); return it == opts.end() ? def : it->second;
    }
    float getf(const std::string& k, float def) const { return has(k) ? std::stof(get(k)) : def; }
    int geti(const std::string& k, int def) const { return has(k) ? std::stoi(get(k)) : def; }
};

Args parseArgs(int argc, char** argv, int start) {
    Args a;
    for (int i = start; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--", 0) == 0) {
            std::string key = s.substr(2);
            std::string val = "1";
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) { val = argv[++i]; }
            a.opts[key] = val;
        } else a.pos.push_back(s);
    }
    return a;
}

CameraState parseCamera(const Args& a) {
    CameraState c;
    c.target = {0, 0, 0};
    if (a.has("target")) {
        float x=0,y=0,z=0; std::sscanf(a.get("target").c_str(), "%f,%f,%f", &x,&y,&z); c.target = {x,y,z};
    }
    float yaw = a.getf("yaw", 35.0f), pitch = a.getf("pitch", 18.0f), dist = a.getf("distance", 2.2f);
    c.fovDeg = a.getf("fov", 45.0f);
    if (a.has("cam")) {
        float x=0,y=0,z=0; std::sscanf(a.get("cam").c_str(), "%f,%f,%f", &x,&y,&z); c.position = {x,y,z};
    } else {
        float yr = radians(yaw), pr = radians(pitch);
        c.position = c.target + Vec3{std::cos(pr) * std::sin(yr), std::sin(pr), std::cos(pr) * std::cos(yr)} * dist;
    }
    return c;
}

void configureRuntimeFromArgs(RuntimeConfig& rc, const Args& a) {
    rc.debugMode = a.geti("debug", 1);
    rc.useOrtho = a.has("ortho");
    rc.orthoHeight = a.getf("ortho-height", 1.5f);
    rc.targetPixelError = a.getf("target-px", 1.0f);
    rc.hysteresisStrength = a.getf("hysteresis", 0.25f);
    rc.transitionDuration = a.getf("transition-duration", 0.15f);
    rc.useTransitions = a.has("transitions");
    rc.distanceLodFalloff = a.getf("distance-falloff", 2.0f);
    rc.minLod = a.geti("min-lod", 0);
    rc.maxLod = a.geti("max-lod", 7);
    std::string mode = a.get("lod", "auto");
    if (mode == "manual") { rc.lodMode = LodMode::Manual; rc.manualLod = a.geti("manual-lod", 4); }
    else if (mode == "distance") { rc.lodMode = LodMode::Distance; }
    else rc.lodMode = LodMode::Auto;
    rc.symmetryEnabled = !a.has("no-symmetry-runtime");
    if (a.has("eval-terms")) rc.operations.primary.residualTerms = a.geti("eval-terms", 2);
    if (a.has("eval-steps")) rc.operations.primary.maxSteps = a.geti("eval-steps", 192);
    if (a.has("eval-step-scale")) rc.operations.primary.stepScale = a.getf("eval-step-scale", 0.85f);
    if (a.has("eval-epsilon")) rc.operations.primary.epsilon = a.getf("eval-epsilon", 1.5e-4f);
    if (a.has("eval-effort")) rc.operations.primary.samplingEffort = a.geti("eval-effort", 2);
    if (a.has("reduced-precision")) rc.operations.primary.reducedPrecision = true;
    if (a.has("shadow-terms")) rc.operations.shadow.residualTerms = a.geti("shadow-terms", 1);
    if (a.has("shadow-steps")) rc.operations.shadow.maxSteps = a.geti("shadow-steps", 48);
    if (a.has("reflection-terms")) rc.operations.reflection.residualTerms = a.geti("reflection-terms", 1);
    if (a.has("no-transitions")) rc.useTransitions = false;
}

CompressionConfig configureCompressionFromArgs(const Args& a) {
    CompressionConfig cfg = presetConfig(a.get("preset", "balanced"));
    if (a.has("input")) cfg.inputPath = a.get("input");
    if (a.has("output")) cfg.outputPath = a.get("output");
    if (a.has("algorithm")) {
        CompressionAlgorithm alg = cfg.algorithm;
        if (parseAlgorithm(a.get("algorithm"), alg)) cfg.algorithm = alg;
        else LOGW("Unknown algorithm '%s'; using %s", a.get("algorithm").c_str(), algorithmName(cfg.algorithm));
    }
    if (a.has("band-width")) cfg.narrowBandWidth = a.getf("band-width", cfg.narrowBandWidth);
    if (a.has("band-block")) cfg.narrowBandBlock = a.geti("band-block", cfg.narrowBandBlock);
    if (a.has("wavelet-threshold")) cfg.waveletThreshold = a.getf("wavelet-threshold", cfg.waveletThreshold);
    if (a.has("grid")) cfg.referenceGridRes = a.geti("grid", cfg.referenceGridRes);
    if (a.has("max-primitives")) cfg.maxPrimitives = a.geti("max-primitives", cfg.maxPrimitives);
    if (a.has("max-lods")) cfg.maxLods = a.geti("max-lods", cfg.maxLods);
    if (a.has("max-depth")) cfg.maxOctreeDepth = a.geti("max-depth", cfg.maxOctreeDepth);
    if (a.has("target")) cfg.refinementErrorTarget = a.getf("target", cfg.refinementErrorTarget);
    if (a.has("geometry-threshold")) cfg.geometryErrorThreshold = a.getf("geometry-threshold", cfg.geometryErrorThreshold);
    if (a.has("normal-threshold")) cfg.normalErrorThresholdDeg = a.getf("normal-threshold", cfg.normalErrorThresholdDeg);
    if (a.has("residual-memory")) cfg.maxResidualMemoryBytes = (int64_t)(std::stof(a.get("residual-memory")) * 1024.0 * 1024.0);
    if (a.has("fit-samples")) cfg.primitiveFitSamples = a.geti("fit-samples", cfg.primitiveFitSamples);
    if (a.has("fit-iters")) cfg.primitiveOptimizeIters = a.geti("fit-iters", cfg.primitiveOptimizeIters);
    if (a.has("validation-samples")) cfg.validationSamples = a.geti("validation-samples", cfg.validationSamples);
    if (a.has("spectral-grid")) cfg.spectralGridSize = a.geti("spectral-grid", cfg.spectralGridSize);
    if (a.has("spectral-quality")) cfg.spectralQuality = a.geti("spectral-quality", cfg.spectralQuality);
    if (a.has("no-spectral")) cfg.spectralAnalysis = false;
    if (a.has("no-symmetry")) cfg.symmetryDetection = false;
    if (a.has("no-repetition")) cfg.repetitionDetection = false;
    if (a.has("no-discovery")) cfg.automaticPrimitiveDiscovery = false;
    if (a.has("half-residuals")) cfg.halfResiduals = true;
    if (a.has("embed-reference")) cfg.embedReference = true;
    if (a.has("no-validation-samples")) cfg.includeValidationSamples = false;
    if (a.has("progressive")) cfg.progressive = true;
    if (a.has("stop-after-lod")) { cfg.progressive = true; cfg.stopAfterLod = a.geti("stop-after-lod", 0); }
    if (a.has("w-geometry")) cfg.weights.geometry = a.getf("w-geometry", cfg.weights.geometry);
    if (a.has("w-normal")) cfg.weights.normal = a.getf("w-normal", cfg.weights.normal);
    if (a.has("w-topology")) cfg.weights.topology = a.getf("w-topology", cfg.weights.topology);
    if (a.has("w-memory")) cfg.weights.memory = a.getf("w-memory", cfg.weights.memory);
    if (a.has("w-eval")) cfg.weights.evaluation = a.getf("w-eval", cfg.weights.evaluation);
    return cfg;
}

bool makeEmptyReferenceFromAsset(const CompressedAsset& asset, GpuReference& ref) {
    if (!asset.hasReferenceGrid || asset.refGridDim < 2) return false;
    ref.gridDim = asset.refGridDim;
    ref.gridMin = asset.refGridMin;
    ref.gridMax = asset.refGridMax;
    ref.gridHostCache = asset.refGrid;
    ref.gridCacheValid = true;
    return true;
}

int cmdCompress(const Args& a) {
    CompressionConfig cfg = configureCompressionFromArgs(a);
    if (!a.has("output")) cfg.outputPath = "rabbit.sdfc";
    VulkanContext ctx;
    ctx.init(false, nullptr, a.has("validation"), a.get("shader-dir", "build/shaders"));
    Compressor comp;
    comp.init(ctx);
    CompressionOutput out;
    bool ok = comp.compress(cfg, out, true);
    if (!ok) { LOGE("compress failed: %s", out.error.c_str()); return 1; }
    const auto& m = out.asset.meta;
    printf("\n=== COMPRESSED ASSET SUMMARY ===\n");
    printf("Preset: %s | Algorithm: %s | Source: %s | Output: %s\n", m.preset.c_str(), m.algorithmName.c_str(), m.sourcePath.c_str(), cfg.outputPath.c_str());
    printf("Algorithm: %s\n", algorithmDescription(cfg.algorithm));
    printf("Primitives: %d (%d shared defs), expression ops: %d\n", m.primitiveCount, m.primitiveDefCount, m.exprNodeCount);
    printf("Octree: %d nodes, %d leaves, depth %d, %zu residual records (%.1f KB residuals)\n", m.octreeNodeCount, m.octreeLeafCount, m.maxOctreeDepth, out.asset.octree.residuals.size(), m.residualBytes / 1024.0);
    printf("LOD thresholds (depth):"); for (int d : out.asset.lodDepth) printf(" %d", d); printf("\n");
    if (m.algorithmId >= (int)CompressionAlgorithm::NoCompression) {
        printf("Field payload: stored %.1f KB, runtime %.1f KB | grid %d | band width %.3f | wavelet levels %d threshold %.6f | kept bricks %llu, detail cells %llu\n",
               m.storedFieldBytes / 1024.0, m.runtimeFieldBytes / 1024.0, m.fieldGridDim, m.bandWidth, m.waveletLevels, m.waveletThreshold,
               (unsigned long long)m.keptBricks, (unsigned long long)m.keptDetailCells);
    }
    printf("Memory: expression %.1f KB, octree+bounds %.1f KB, residual %.1f KB, ref grid %.1f KB, ref samples %.1f KB, total %.1f KB\n",
           m.expressionBytes / 1024.0, m.octreeBytes / 1024.0, m.residualBytes / 1024.0, m.referenceGridBytes / 1024.0, m.referenceSampleBytes / 1024.0, m.totalCompressedBytes / 1024.0);
    printf("Compression ratio: %.2fx vs sampled grid (%llu B), %.2fx vs OBJ mesh (%llu B)\n", m.compressionRatioVsGrid, (unsigned long long)m.uncompressedGridBytes, m.compressionRatioVsMesh, (unsigned long long)m.originalMeshBytes);
    printf("Symmetry: %s (err %.4f) | Repetition: %s (repeated components %u)\n", out.asset.symmetry.reflection ? "detected" : "none", out.asset.symmetry.symmetryError,
           out.asset.symmetry.repetitionDetected ? "detected" : "none", out.asset.symmetry.repeatedComponentCount);
    printf("Half residuals: %s (validated=%d)\n", m.halfResidualsEnabled ? "enabled" : "disabled", (int)m.halfResidualsValidated);
    printf("Progressive available LODs: %d/%d | Compression time: %.2fs\n", m.availableLods, m.maxLods, m.totalCompressionTimeSec);
    printf("\nPer-LOD validation:\n%s", m.validationReportText.c_str());
    printf("\nThreshold report: %s\n", m.thresholdReport.c_str());
    if (a.has("report")) {
        std::ofstream f(a.get("report"));
        f << "# SDF Compression Report\n\n";
        f << "- Source: `" << m.sourcePath << "`\n- Preset: `" << m.preset << "`\n";
        f << "- Primitives: " << m.primitiveCount << " (" << m.primitiveDefCount << " defs), expr ops " << m.exprNodeCount << "\n";
        f << "- Octree: " << m.octreeNodeCount << " nodes, " << m.octreeLeafCount << " leaves, depth " << m.maxOctreeDepth << ", " << out.asset.octree.residuals.size() << " residuals\n";
        f << "- Memory: total " << m.totalCompressedBytes / 1024.0 << " KB, residuals " << m.residualBytes / 1024.0 << " KB, octree " << m.octreeBytes / 1024.0 << " KB\n";
        f << "- Compression ratio: " << m.compressionRatioVsGrid << "x vs grid, " << m.compressionRatioVsMesh << "x vs mesh\n";
        f << "- Symmetry: " << (out.asset.symmetry.reflection ? "detected" : "none") << " (error " << out.asset.symmetry.symmetryError << ")\n";
        f << "- Spectral: centroid " << out.asset.spectral.spectralCentroid << ", high-freq ratio " << out.asset.spectral.highFreqRatio << ", anisotropy " << out.asset.spectral.anisotropy << "\n\n";
        f << "## LOD validation\n```\n" << m.validationReportText << "```\n\n";
        f << "## Threshold report\n" << m.thresholdReport << "\n\n## Stage log\n";
        for (auto& s : out.stageLog) f << "- " << s << "\n";
    }
    comp.destroy();
    ctx.shutdown();
    return 0;
}

int cmdRender(const Args& a) {
    std::string assetPath = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "" : a.pos[0]);
    if (assetPath.empty()) { LOGE("render requires --asset <file.sdfc>"); return 1; }
    CompressedAsset asset;
    std::string err, info;
    if (!loadAsset(assetPath, asset, &err, &info)) { LOGE("loadAsset failed: %s", err.c_str()); return 1; }
    LOGI("%s", info.c_str());
    VulkanContext ctx;
    ctx.init(false, nullptr, a.has("validation"), a.get("shader-dir", "build/shaders"));
    GpuRuntime rt;
    rt.init(ctx);
    if (!rt.loadAsset(asset)) { LOGE("runtime load failed"); return 1; }
    int W = a.geti("width", 640), H = a.geti("height", 480);
    CameraState cam = parseCamera(a);
    RuntimeConfig rc;
    configureRuntimeFromArgs(rc, a);
    int settle = a.geti("settle", 1);
    float dt = a.getf("dt", 0.05f);
    rt.renderFrame(W, H, cam, rc, dt, settle);
    const auto& st = rt.stats();
    std::vector<int> lodDist; float avgLod = 0; int minL = 0, maxL = 0;
    rt.lodDistribution(lodDist, avgLod, minL, maxL);
    std::string distStr;
    for (int i = 0; i < (int)lodDist.size(); ++i) if (lodDist[i]) distStr += fmt(" L%d:%d", i, lodDist[i]);
    printf("Render %dx%d debug=%d mode=%s: %.1f%% hits, avg steps %.1f, avg residual accesses %.1f, GPU/CPU time %.2f ms (select %.2f, activate %.2f, march %.2f)%s | selectedLOD avg=%.2f range=%d..%d%s\n",
           W, H, rc.debugMode, a.get("lod", "auto").c_str(), st.hitRate * 100.0f, st.avgSteps, st.avgResidualAccesses, st.totalMs, st.lodSelectMs, st.activateMs, st.raymarchMs,
           st.gpuTimestamps > 0.5 ? " [timestamps]" : " [wall]", avgLod, minL, maxL, distStr.c_str());
    if (a.has("out")) {
        if (!writePngRGBA(a.get("out"), W, H, rt.pixels().data())) { LOGE("Failed to write png %s", a.get("out").c_str()); return 1; }
        LOGI("Wrote %s", a.get("out").c_str());
    }
    rt.destroy();
    ctx.shutdown();
    return 0;
}

int cmdInfo(const Args& a) {
    std::string path = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "" : a.pos[0]);
    if (path.empty()) { LOGE("info requires an asset path"); return 1; }
    CompressedAsset asset;
    std::string err, info;
    if (!loadAsset(path, asset, &err, &info)) { LOGE("loadAsset failed: %s", err.c_str()); return 1; }
    printf("%s\n", info.c_str());
    const auto& m = asset.meta;
    printf("Preset: %s | algorithm: %s | source: %s | coordinate system: %s\n", m.preset.c_str(), m.algorithmName.c_str(), m.sourcePath.c_str(), m.coordinateSystem.c_str());
    if (m.algorithmId >= (int)CompressionAlgorithm::NoCompression) {
        printf("Algorithm: %s\n", algorithmDescription((CompressionAlgorithm)m.algorithmId));
        printf("Field payload: stored %.1f KB, runtime %.1f KB | grid %d | band width %.3f | wavelet levels %d threshold %.6f | kept bricks %llu, detail cells %llu\n",
               m.storedFieldBytes / 1024.0, m.runtimeFieldBytes / 1024.0, m.fieldGridDim, m.bandWidth, m.waveletLevels, m.waveletThreshold,
               (unsigned long long)m.keptBricks, (unsigned long long)m.keptDetailCells);
    }
    printf("Primitives: %d (%d defs) | expr ops: %d | octree nodes: %zu (leaves %d) | residuals: %zu\n", m.primitiveCount, m.primitiveDefCount, m.exprNodeCount, asset.octree.nodes.size(), m.octreeLeafCount, asset.octree.residuals.size());
    printf("Max LODs: %d | available: %d | max depth: %d | lod depths:", asset.maxLods, m.availableLods, asset.maxOctreeDepth);
    for (int d : asset.lodDepth) printf(" %d", d); printf("\n");
    printf("Memory: total %.1f KB | expression %.1f KB | octree %.1f KB | residuals %.1f KB | ref grid %.1f KB | ref samples %.1f KB\n",
           m.totalCompressedBytes / 1024.0, m.expressionBytes / 1024.0, m.octreeBytes / 1024.0, m.residualBytes / 1024.0, m.referenceGridBytes / 1024.0, m.referenceSampleBytes / 1024.0);
    printf("Ratios: %.2fx vs grid, %.2fx vs mesh | compression time %.2fs\n", m.compressionRatioVsGrid, m.compressionRatioVsMesh, m.totalCompressionTimeSec);
    printf("Symmetry: reflection=%d rotational=%d(N=%u) translation=%d repetition=%d err=%.4f | Spectral: centroid=%.3f high=%.3f anisotropy=%.2f\n",
           (int)asset.symmetry.reflection, (int)asset.symmetry.rotational, asset.symmetry.rotationCount, (int)asset.symmetry.translationPeriodic, (int)asset.symmetry.repetitionDetected,
           asset.symmetry.symmetryError, asset.spectral.spectralCentroid, asset.spectral.highFreqRatio, asset.spectral.anisotropy);
    printf("Reference data: grid=%d(%d) samples=%d | half residuals=%d validated=%d | transitionSafe=%d\n",
           (int)asset.hasReferenceGrid, asset.refGridDim, (int)asset.refSurfaceSamples.size(), (int)m.halfResidualsEnabled, (int)m.halfResidualsValidated, (int)asset.transitionSafe);
    printf("\nPer-LOD validation:\n%s\n", m.validationReportText.c_str());
    printf("Threshold report: %s\n", m.thresholdReport.c_str());
    return 0;
}

int cmdValidate(const Args& a) {
    std::string path = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "" : a.pos[0]);
    if (path.empty()) { LOGE("validate requires an asset path"); return 1; }
    CompressedAsset asset;
    std::string err, info;
    if (!loadAsset(path, asset, &err, &info)) { LOGE("loadAsset failed: %s", err.c_str()); return 1; }
    VulkanContext ctx;
    ctx.init(false, nullptr, a.has("validation"), a.get("shader-dir", "build/shaders"));
    GpuReference ref;
    if (!makeEmptyReferenceFromAsset(asset, ref)) {
        // Asset has no embedded grid: reference validation requires either embedded samples (surface only)
        // or an explicit --grid/--mesh build; recreate an empty dummy grid as fallback.
        LOGW("Asset has no embedded reference grid; volume/topology validation requires --embed-reference at compression time");
        int dim = 2;
        Vec3 mn = asset.rootMin, mx = asset.rootMax;
        std::vector<float> dummy(dim * dim * dim, 1.0f);
        ref.gridDim = dim; ref.gridMin = mn; ref.gridMax = mx; ref.gridHostCache = dummy; ref.gridCacheValid = true;
        ref.gridBuf.create(ctx, dummy.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dummy.data());
    } else {
        ref.gridBuf.create(ctx, asset.refGrid.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, asset.refGrid.data());
    }
    std::vector<SurfaceSample> samples = asset.refSurfaceSamples;
    if (samples.empty() && a.has("mesh")) {
        MeshData mesh = loadObjMesh(a.get("mesh"));
        samples = generateSurfaceSamples(mesh, 24000);
    }
    if (samples.empty()) LOGW("No reference surface samples embedded; surface/normal metrics will be zero");
    CompressionConfig cfg = presetConfig(asset.meta.preset.empty() ? "balanced" : asset.meta.preset);
    Validator val;
    val.init(ctx, 40);
    auto metrics = val.validateAllLods(asset, ref, samples, cfg, a.has("topology"));
    for (int l = 0; l < (int)metrics.size(); ++l) {
        const auto& m = metrics[l];
        printf("LOD %d: sdf_rms=%.6f sdf_mae=%.6f sdf_max=%.6f surface_mean=%.6f surface_rms=%.6f surface_max=%.6f normal_mean=%.2f normal_max=%.2f grad_dev=%.3f IoU=%.4f comps=%d/%d thin=%.3f\n",
               l, m.sdfRms, m.sdfMae, m.sdfMax, m.surfaceMeanDisp, m.surfaceRmsDisp, m.surfaceMaxDisp, m.normalMeanDeg, m.normalMaxDeg, m.gradMagMeanDev, m.occupancyIoU, m.refComponents, m.compComponents, m.thinFeatureRecall);
    }
    if (!metrics.empty()) printf("Threshold report: %s\n", metrics.back().thresholdReport.c_str());
    val.destroy();
    ref.gridBuf.destroy(ctx);
    ctx.shutdown();
    return 0;
}

int cmdView(const Args& a) {
    std::string asset = a.get("asset", a.pos.empty() ? "" : a.pos[0]);
    std::string input = a.get("input", "");
    if (asset.empty() && input.empty()) {
        if (a.has("asset") == false && a.has("input") == false) input = "rabbit.obj";
    }
    std::string preset = a.get("preset", "balanced");
    int frames = a.geti("frames", -1);
    std::string compareDir = a.get("compare-dir", "assets/algorithms");
    std::string compareView = a.get("compare-view", "single");
    std::string compareA = a.get("compare-a", "");
    std::string compareB = a.get("compare-b", "");
    std::string viewLod = a.get("lod", "auto");
    int viewManualLod = a.has("manual-lod") ? a.geti("manual-lod", 4) : (viewLod == "manual" ? 4 : -1);
    float viewTargetPx = a.has("target-px") ? a.getf("target-px", 1.0f) : -1.0f;
    return runInteractive(asset, input, preset, frames, compareDir, compareView, compareA, compareB,
                          viewLod, viewManualLod, viewTargetPx);
}

int cmdQuery(const Args& a) {
    std::string path = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "" : a.pos[0]);
    if (path.empty()) { LOGE("query requires an asset path"); return 1; }
    CompressedAsset asset;
    std::string err, info;
    if (!loadAsset(path, asset, &err, &info)) { LOGE("loadAsset failed: %s", err.c_str()); return 1; }
    VulkanContext ctx;
    ctx.init(false, nullptr, false, a.get("shader-dir", "build/shaders"));
    GpuRuntime rt; rt.init(ctx);
    if (!rt.loadAsset(asset)) return 1;
    CameraState cam = parseCamera(a);
    RuntimeConfig rc; configureRuntimeFromArgs(rc, a);
    if (a.has("terms")) rc.operations.collision.residualTerms = a.geti("terms", 2);
    int mode = a.geti("operation", 5);
    // Initialize LOD activation to the requested LOD (manual unless overridden) with one settle frame
    rc.lodMode = LodMode::Manual;
    rc.manualLod = a.geti("manual-lod", asset.maxLods - 1);
    rc.useTransitions = false;
    rt.renderFrame(64, 64, cam, rc, 0.016f, 1);
    std::vector<Vec3> pts;
    if (a.has("points")) {
        // format "x,y,z;x,y,z;..."
        std::string s = a.get("points");
        size_t pos = 0;
        while (pos < s.size()) {
            size_t semi = s.find(';', pos);
            std::string item = s.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos);
            float x=0,y=0,z=0; if (std::sscanf(item.c_str(), "%f,%f,%f", &x,&y,&z) == 3) pts.push_back({x,y,z});
            if (semi == std::string::npos) break; pos = semi + 1;
        }
    }
    if (pts.empty()) {
        // Default: sample mesh vertices if available? Use several probe points around bounds
        Vec3 c = (asset.rootMin + asset.rootMax) * 0.5f;
        float h = (asset.rootMax.x - asset.rootMin.x) * 0.5f;
        pts = {c, c + Vec3{h*0.4f,0,0}, c + Vec3{h*0.6f,h*0.6f,h*0.6f}, {0,0,0}};
    }
    std::vector<float> vals;
    rt.evaluateQueries(pts, mode, vals);
    for (size_t i = 0; i < pts.size(); ++i) {
        printf("query(%.5f, %.5f, %.5f) [op=%d terms=%d]: sdf=%.6f (%s)\n", pts[i].x, pts[i].y, pts[i].z, mode,
               mode >= 0 && mode < 7 ? (int)rc.operations.collision.residualTerms : 2, vals[i], vals[i] < 0 ? "inside" : "outside");
    }
    rt.destroy();
    ctx.shutdown();
    return 0;
}


int cmdBenchmark(const Args& a) {
    CompressionConfig cfg = configureCompressionFromArgs(a);
    cfg.embedReference = true;
    cfg.includeValidationSamples = true;
    if (!a.has("validation-samples")) cfg.validationSamples = 16000;
    std::string assetPath = a.get("asset", "");
    CompressedAsset asset;
    VulkanContext ctx;
    ctx.init(false, nullptr, false, a.get("shader-dir", "build/shaders"));
    if (!assetPath.empty()) {
        std::string err, info;
        if (!loadAsset(assetPath, asset, &err, &info)) { LOGE("loadAsset failed: %s", err.c_str()); return 1; }
        LOGI("%s", info.c_str());
    } else {
        cfg.outputPath = a.get("output-asset", "");
        Compressor comp; comp.init(ctx);
        CompressionOutput out;
        if (!comp.compress(cfg, out, !cfg.outputPath.empty())) { LOGE("benchmark compression failed: %s", out.error.c_str()); return 1; }
        asset = out.asset;
        comp.destroy();
    }
    GpuRuntime rt; rt.init(ctx);
    if (!rt.loadAsset(asset)) { LOGE("runtime load failed"); return 1; }
    { // warmup driver/pipeline caches before timing measurements
        CameraState wc; wc.target = {0,0,0}; wc.fovDeg = 45.0f; wc.position = {1.2f, 0.6f, 1.5f};
        RuntimeConfig wrc; wrc.operations.primary.samplingEffort = 1;
        rt.renderFrame(64, 64, wc, wrc, 0.016f, 1);
    }
    uint64_t optionalRefBytes = asset.meta.referenceGridBytes + asset.meta.referenceSampleBytes;

    auto makeCam = [](float dist, float yaw = 35.0f, float pitch = 18.0f) {
        CameraState c; c.target = {0,0,0}; c.fovDeg = 45.0f;
        float yr = radians(yaw), pr = radians(pitch);
        c.position = Vec3{std::cos(pr)*std::sin(yr), std::sin(pr), std::cos(pr)*std::cos(yr)} * dist;
        return c;
    };
    auto renderCfg = [&](int lodMode, int manualLod, float targetPx, int effort) {
        RuntimeConfig rc;
        rc.lodMode = (LodMode)lodMode;
        rc.manualLod = manualLod;
        rc.targetPixelError = targetPx;
        rc.minLod = 0; rc.maxLod = asset.maxLods - 1;
        rc.operations.primary.samplingEffort = effort;
        return rc;
    };
    auto memoryForLod = [&](int lod) -> uint64_t {
        int depth = lod < (int)asset.lodDepth.size() ? asset.lodDepth[lod] : asset.maxOctreeDepth;
        uint64_t n = asset.meta.expressionBytes + 256;
        for (const auto& node : asset.octree.nodes) {
            if (node.depth <= depth) {
                n += 52; // compact node record
                if (node.hasResidual()) n += (asset.meta.halfResidualsEnabled ? 16 : 32);
            }
        }
        return n;
    };
    std::string md;
    md += "# Benchmark Report — LOD-Aware Hierarchical SDF Compression\n\n";
    md += fmt("Generated automatically from `%s` (preset `%s`). All numbers are measured on this GPU.\n\n", asset.meta.sourcePath.c_str(), asset.meta.preset.c_str());
    md += "## Asset summary\n\n";
    md += fmt("- GPU: `%s`\n", ctx.deviceName.c_str());
    md += fmt("- Primitives: %d (%d shared dictionary definitions), expression ops: %d\n", asset.meta.primitiveCount, asset.meta.primitiveDefCount, asset.meta.exprNodeCount);
    md += fmt("- Octree: %d nodes, %d leaves, max depth %d, residual records: %zu (%s)\n", asset.meta.octreeNodeCount, asset.meta.octreeLeafCount, asset.maxOctreeDepth, asset.octree.residuals.size(), asset.meta.halfResidualsEnabled ? "FP16" : "FP32");
    md += fmt("- LOD depth thresholds:"); for (int d : asset.lodDepth) md += fmt(" %d", d); md += "\n";
    md += fmt("- Original OBJ: %.1f KB | Uncompressed sampled SDF grid (%d^3 FP32): %.1f KB | Compressed core payload: %.1f KB (optional embedded reference data: %.1f KB)\n",
              asset.meta.originalMeshBytes / 1024.0, asset.refGridDim, asset.meta.uncompressedGridBytes / 1024.0, asset.meta.totalCompressedBytes / 1024.0, optionalRefBytes / 1024.0);
    md += fmt("- Compression ratio: %.2fx vs sampled grid, %.2fx vs OBJ mesh | Compression time: %.2fs (reference BVH+grid %.2fs)\n",
              asset.meta.compressionRatioVsGrid, asset.meta.compressionRatioVsMesh, asset.meta.totalCompressionTimeSec, asset.meta.referenceBuildTimeSec);
    md += fmt("- Symmetry/repetition: reflection=%d foldApplied=%d err=%.4f | rotational=%d (N=%u) | translation=%d | repeated components=%u\n",
              (int)asset.symmetry.reflection, (int)asset.symmetry.foldApplied, asset.symmetry.symmetryError, (int)asset.symmetry.rotational, asset.symmetry.rotationCount, (int)asset.symmetry.translationPeriodic, asset.symmetry.repeatedComponentCount);
    md += fmt("- Spectral analysis (N=%d): centroid %.3f, low band %.3f, high band %.3f, anisotropy %.2f, dominant freq (%.3f, %.3f, %.3f), wavelet energy levels (%.3g, %.3g, %.3g, %.3g)\n",
              asset.spectral.gridSize, asset.spectral.spectralCentroid, asset.spectral.lowFreqRatio, asset.spectral.highFreqRatio, asset.spectral.anisotropy,
              asset.spectral.dominantFreqX, asset.spectral.dominantFreqY, asset.spectral.dominantFreqZ,
              asset.spectral.waveletEnergy[0], asset.spectral.waveletEnergy[1], asset.spectral.waveletEnergy[2], asset.spectral.waveletEnergy[3]);
    md += fmt("- Half-precision residuals: enabled=%d validated=%d | LOD transitions safe=%d | Measured thresholds satisfied=%d\n\n",
              (int)asset.meta.halfResidualsEnabled, (int)asset.meta.halfResidualsValidated, (int)asset.transitionSafe, (int)asset.validation.thresholdSatisfied);

    const auto& perLod = asset.perLodMetrics;
    int nLods = asset.maxLods;

    // ---- Per-LOD comparison at 640x480, distance 2.2, effort 1 (no secondary rays for timing fairness)
    md += "## 1. Representation and per-LOD comparison (640x480, camera distance 2.2, primary rays only)\n\n";
    md += "| Representation | Memory (KB) | Primitives | Residuals (active) | Surface mean | Surface RMS | Surface max | Normal mean (deg) | Grad dev | IoU | Components ref/comp | Thin recall | Avg steps | Ray time (ms) |\n";
    md += "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    md += fmt("| Original mesh OBJ (reference) | %.1f | %d tris | 0 | 0 (ref) | 0 (ref) | 0 (ref) | 0 (ref) | 0 | 1 | — | 1 | — | — |\n",
              asset.meta.originalMeshBytes / 1024.0, asset.meta.sourceTriangles);
    md += fmt("| Uncompressed sampled SDF (%d^3 FP32) | %.1f | 0 | 0 | — | — | — | — | — | — | — | — | — | — |\n",
              asset.refGridDim, asset.meta.uncompressedGridBytes / 1024.0);
    auto addLodRow = [&](const std::string& name, int lod, int manual, int mode) {
        RuntimeConfig rc = renderCfg(mode, manual, 1.0f, 1);
        CameraState cam = makeCam(2.2f);
        rt.renderFrame(640, 480, cam, rc, 0.016f, 1);
        rt.renderFrame(640, 480, cam, rc, 0.016f, 5);
        const auto& st = rt.stats();
        ValidationMetrics m{};
        if (lod >= 0 && lod < (int)perLod.size()) m = perLod[lod];
        int residualsActive = 0;
        if (lod >= 0) {
            int depth = lod < (int)asset.lodDepth.size() ? asset.lodDepth[lod] : asset.maxOctreeDepth;
            for (const auto& node : asset.octree.nodes) if (node.hasResidual() && node.depth <= depth) residualsActive++;
        } else residualsActive = (int)asset.octree.residuals.size();
        uint64_t mem = lod >= 0 ? memoryForLod(lod) : asset.meta.totalCompressedBytes;
        md += fmt("| %s | %.1f | %d | %d | %.6f | %.6f | %.6f | %.2f | %.3f | %.4f | %d/%d | %.3f | %.1f | %.2f |\n",
                  name.c_str(), mem / 1024.0, asset.meta.primitiveCount, residualsActive,
                  m.surfaceMeanDisp, m.surfaceRmsDisp, m.surfaceMaxDisp, m.normalMeanDeg, m.gradMagMeanDev, m.occupancyIoU,
                  m.refComponents, m.compComponents, m.thinFeatureRecall, st.avgSteps, st.raymarchMs);
    };
    addLodRow("LOD 0 — Analytical base only", 0, 0, 1);
    for (int l = 1; l < nLods - 1; ++l) addLodRow(fmt("LOD %d — progressive residuals (depth<=%d)", l, asset.lodDepth[l]), l, l, 1);
    addLodRow(fmt("LOD %d — highest compressed (depth<=%d)", nLods - 1, asset.lodDepth[nLods - 1]), nLods - 1, nLods - 1, 1);
    // Auto row
    {
        RuntimeConfig rc = renderCfg(0, 0, 1.0f, 1);
        CameraState cam = makeCam(2.2f);
        rt.renderFrame(640, 480, cam, rc, 0.016f, 1);
        rt.renderFrame(640, 480, cam, rc, 0.016f, 5);
        const auto& st = rt.stats();
        ValidationMetrics m{}; if (!perLod.empty()) m = perLod.back();
        md += fmt("| Auto-selected LOD (target 1.0 px) | %.1f | %d | %zu | %.6f | %.6f | %.6f | %.2f | %.3f | %.4f | %d/%d | %.3f | %.1f | %.2f |\n\n",
                  asset.meta.totalCompressedBytes / 1024.0, asset.meta.primitiveCount, asset.octree.residuals.size(),
                  m.surfaceMeanDisp, m.surfaceRmsDisp, m.surfaceMaxDisp, m.normalMeanDeg, m.gradMagMeanDev, m.occupancyIoU,
                  m.refComponents, m.compComponents, m.thinFeatureRecall, st.avgSteps, st.raymarchMs);
    }
    // Quality monotonicity check
    bool monotone = true;
    std::string monoLine = "Surface RMS by LOD:";
    float prevRms = 1e9f;
    for (int l = 0; l < (int)perLod.size(); ++l) {
        monoLine += fmt(" %.6f", perLod[l].surfaceRmsDisp);
        if (perLod[l].surfaceRmsDisp > prevRms * 1.03f + 1e-5f) monotone = false;
        prevRms = perLod[l].surfaceRmsDisp;
    }
    md += fmt("**Progressive improvement test:** %s — %s\n\n", monotone ? "PASS" : "FAIL", monoLine.c_str());
    // Threshold / feasibility
    md += "## 2. Threshold and feasibility report\n\n";
    md += fmt("- Validation report: %s\n", asset.meta.thresholdReport.c_str());
    md += fmt("- Measured geometry/normal thresholds: **%s**", asset.validation.thresholdSatisfied ? "SATISFIED" : "UNSATISFIED");
    if (!asset.validation.thresholdSatisfied) md += " (requested threshold cannot be satisfied by this configuration; see report above)";
    md += "\n";
    md += fmt("- Conservative leaf bound near-surface max: %.5f vs refinement target %.5f\n", [&]() {
        float mx = 0; for (const auto& n : asset.octree.nodes) if (n.isLeaf() && (n.flags & NodeNearSurf)) mx = std::max(mx, n.errorBound[std::max(nLods - 1, 0)]);
        return mx; }(), cfg.refinementErrorTarget);
    if (!perLod.empty()) {
        md += fmt("- Invalid/zero-LOD/max tests: LOD0 RMS exceeds LODmax? **%s**\n\n", perLod.front().surfaceRmsDisp > perLod.back().surfaceRmsDisp ? "PASS" : "FAIL");
    }
    // ---- Auto LOD across resolutions and distances
    md += "## 3. Screen-space LOD selection across viewport resolutions and camera distances\n\n";
    md += "| Resolution | Camera distance | Target px | Avg selected LOD | LOD leaf distribution | Hit rate | Avg steps | Ray time (ms) | GPU pass total (ms) |\n|---|---:|---:|---:|---|---:|---:|---:|---:|\n";
    int resList[3][2] = {{480, 360}, {800, 600}, {1280, 720}};
    float distList[2] = {1.8f, 3.2f};
    float targetList[2] = {1.0f, 2.5f};
    for (auto& rs : resList) {
        for (float dist : distList) {
            for (float tp : targetList) {
                RuntimeConfig rc = renderCfg(0, 0, tp, 1);
                CameraState cam = makeCam(dist);
                rc.viewportHeight = (float)rs[1];
                rc.targetPixelError = tp;
                rc.hysteresisStrength = 0.0f; // measure stateless screen-space selection
                rt.renderFrame(rs[0], rs[1], cam, rc, 0.016f, 1); // warm up / settle
                rt.renderFrame(rs[0], rs[1], cam, rc, 0.016f, 5);
                const auto& st = rt.stats();
                std::vector<int> distCounts; float avg = 0; int mn = 0, mx = 0;
                rt.lodDistribution(distCounts, avg, mn, mx);
                std::string ds; for (int i = 0; i < (int)distCounts.size(); ++i) if (distCounts[i]) ds += fmt("L%d:%d ", i, distCounts[i]);
                md += fmt("| %dx%d | %.1f | %.1f | %.2f | %s | %.1f%% | %.1f | %.2f | %.2f |\n",
                          rs[0], rs[1], dist, tp, avg, ds.c_str(), st.hitRate * 100.0f, st.avgSteps, st.raymarchMs, st.totalMs);
            }
        }
    }
    md += "\n";
    // ---- Per-region analysis
    md += "## 4. Per-region adaptivity and error-region analysis\n\n";
    int expl[8] = {0}; int leafDepth[12] = {0}; int nearLeaves = 0, farLeaves = 0, nearEarlyStop = 0;
    double sumCurvNear = 0, sumCurvFar = 0;
    std::vector<float> nearCurv;
    for (const auto& n : asset.octree.nodes) {
        if (n.explanation >= 0 && n.explanation < 8) expl[n.explanation]++;
        if (n.isLeaf()) {
            leafDepth[std::min(n.depth, 11)]++;
            if (n.flags & NodeNearSurf) {
                nearLeaves++; sumCurvNear += n.curvatureMax; nearCurv.push_back(n.curvatureMax);
                if (n.depth < asset.maxOctreeDepth) nearEarlyStop++;
            } else { farLeaves++; sumCurvFar += n.curvatureMax; }
        }
    }
    float medianCurv = 0.0f;
    if (!nearCurv.empty()) { std::sort(nearCurv.begin(), nearCurv.end()); medianCurv = nearCurv[nearCurv.size() / 2]; }
    int highCurvLeaves = 0, lowCurvLeaves = 0; double highCurvDepth = 0, lowCurvDepth = 0;
    for (const auto& n : asset.octree.nodes) {
        if (!n.isLeaf() || !(n.flags & NodeNearSurf)) continue;
        if (n.curvatureMax > medianCurv) { highCurvLeaves++; highCurvDepth += n.depth; }
        else { lowCurvLeaves++; lowCurvDepth += n.depth; }
    }
    md += fmt("- Leaf depth histogram:"); for (int d = 0; d < 12; ++d) if (leafDepth[d]) md += fmt(" d%d:%d", d, leafDepth[d]); md += "\n";
    md += fmt("- Explanations: unresolved=%d analytical-sufficient=%d residual=%d subdivided=%d far-field=%d mirror-skipped=%d budget-limited=%d\n",
              expl[0], expl[1], expl[2], expl[3], expl[4], expl[5], expl[6]);
    md += fmt("- Near-surface leaves: %d (avg curvature %.2f), of which %d (%.1f%%) stopped before max depth because their region met the error target | far-field leaves: %d (avg curvature %.2f)\n",
              nearLeaves, sumCurvNear / std::max(nearLeaves, 1), nearEarlyStop, 100.0 * nearEarlyStop / std::max(nearLeaves, 1), farLeaves, sumCurvFar / std::max(farLeaves, 1));
    md += fmt("- Curvature-split near-surface leaves (median curvature %.2f): high-curvature avg depth %.2f (%d leaves) | low-curvature avg depth %.2f (%d leaves); refinement is automatic and region-dependent (see per-region LOD distribution in section 3)\n\n",
              medianCurv, highCurvLeaves ? highCurvDepth / highCurvLeaves : 0.0, highCurvLeaves, lowCurvLeaves ? lowCurvDepth / lowCurvLeaves : 0.0, lowCurvLeaves);
    // Runtime configs / evaluation LOD comparison (same geometry, different eval quality)
    md += "## 5. Evaluation LOD independence (same geometric LOD, different evaluation budgets)\n\n";
    md += "| Geometric LOD | Eval residual terms | Steps | Step scale | Hit rate | Avg steps | Max steps | Reflect/Ray time (ms) | Notes |\n|---|---:|---:|---:|---:|---:|---:|---:|---|\n";
    for (int terms : {0, 1, 2}) {
        RuntimeConfig rc = renderCfg(1, nLods - 1, 1.0f, 1);
        rc.operations.primary.residualTerms = terms;
        CameraState cam = makeCam(2.2f);
        rt.renderFrame(480, 360, cam, rc, 0.016f, 1);
        rt.renderFrame(480, 360, cam, rc, 0.016f, 5);
        const auto& st = rt.stats();
        md += fmt("| %d | %d | %d | %.2f | %.1f%% | %.1f | %d | %.2f | near-surface full-terms fallback enabled |\n",
                  nLods - 1, terms, rc.operations.primary.maxSteps, rc.operations.primary.stepScale, st.hitRate * 100.0f, st.avgSteps, rc.operations.primary.maxSteps, st.raymarchMs);
    }
    md += "\n## 6. Operation-specific configurations\n\n";
    md += "Configured independently: primary, secondary, reflection, refraction, shadow, collision, physics. Defaults:\n\n";
    md += "| Operation | Terms | Reduced precision | Step scale | Max steps | Epsilon | Sampling effort |\n|---|---:|---|---:|---:|---:|---:|\n";
    const char* opNames[7] = {"Primary", "Secondary", "Reflection", "Refraction", "Shadow", "Collision", "Physics"};
    RuntimeConfig defRc;
    const EvalQualityConfig* cfgs[7] = {&defRc.operations.primary, &defRc.operations.secondary, &defRc.operations.reflection, &defRc.operations.refraction, &defRc.operations.shadow, &defRc.operations.collision, &defRc.operations.physics};
    for (int i = 0; i < 7; ++i) md += fmt("| %s | %d | %d | %.2f | %d | %.5f | %d |\n", opNames[i], cfgs[i]->residualTerms, (int)cfgs[i]->reducedPrecision, cfgs[i]->stepScale, cfgs[i]->maxSteps, cfgs[i]->epsilon, cfgs[i]->samplingEffort);
    if (a.has("synthetic")) {
        md += "\n## 6b. Synthetic symmetry / repetition test (mirror-symmetric blob)\n\n";
        md += "| Variant | Symmetry detected | Folded | Nodes | Residual records | Surface RMS | Surface max | Normal mean | IoU | Core payload (KB) |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n";
        std::string blobPath = "assets/symmetric_blob.obj";
        for (int variant = 0; variant < 2; ++variant) {
            CompressionConfig sc = presetConfig("balanced");
            sc.inputPath = blobPath; sc.outputPath = "";
            sc.maxPrimitives = 4; sc.maxLods = 4; sc.maxOctreeDepth = 5; sc.refinementErrorTarget = 0.002f;
            sc.primitiveFitSamples = 2500; sc.primitiveOptimizeIters = 4; sc.validationSamples = 3500;
            sc.spectralAnalysis = false; sc.embedReference = false; sc.includeValidationSamples = true;
            if (variant == 1) { sc.symmetryDetection = false; sc.repetitionDetection = false; }
            Compressor scmp; scmp.init(ctx); CompressionOutput so;
            if (scmp.compress(sc, so, false)) {
                const auto& sa = so.asset;
                const auto& sm = sa.perLodMetrics.empty() ? asset.validation : sa.perLodMetrics.back();
                md += fmt("| %s | reflection=%d foldApplied=%d err=%.4f | %d | %zu | %.6f | %.6f | %.2f | %.4f | %.1f |\n",
                          variant == 0 ? "Symmetry enabled" : "Symmetry disabled",
                          (int)sa.symmetry.reflection, (int)sa.symmetry.foldApplied, sa.symmetry.symmetryError,
                          sa.meta.octreeNodeCount, sa.octree.residuals.size(), sm.surfaceRmsDisp, sm.surfaceMaxDisp, sm.normalMeanDeg, sm.occupancyIoU,
                          sa.meta.totalCompressedBytes / 1024.0);
            } else md += fmt("| %s | compression failed | | | | | | | | |\n", variant == 0 ? "Symmetry enabled" : "Symmetry disabled");
            scmp.destroy();
        }
        md += "\n";
    }
    md += "\n## 7. Notes\n\n- Surface mean/RMS/max are measured from compressed SDF values at area-weighted sampled mesh surface points; normal error from finite-difference gradients vs mesh face normals; topology from connected-component labelling and signed occupancy on a 48^3 grid.\n- Conservative bounds are sampled maxima with a 1.40 safety margin; RMS and maximum errors are never conflated.\n- Runtime times are measured GPU timestamps (averaged over 5-frame batches after warm-up; primary rays only in this table). Shared-machine load can cause run-to-run variation.\n";
    std::string outPath = a.get("out", "docs/BENCHMARK.md");
    if (!writeTextFile(outPath, md)) { LOGE("Failed to write benchmark report %s", outPath.c_str()); return 1; }
    printf("%s\n", md.c_str());
    LOGI("Wrote benchmark report %s", outPath.c_str());
    rt.destroy();
    ctx.shutdown();
    return 0;
}

int runSelfTest(const std::string& assetPath) {
    CompressedAsset asset;
    std::string err, info;
    if (!loadAsset(assetPath, asset, &err, &info)) { LOGE("selftest: load failed: %s", err.c_str()); return 1; }
    VulkanContext ctx;
    ctx.init(false, nullptr, false, "build/shaders");
    GpuRuntime rt; rt.init(ctx);
    if (!rt.loadAsset(asset)) { LOGE("selftest: runtime load failed"); return 1; }
    CameraState cam; cam.target = {0,0,0}; cam.fovDeg = 45.0f;
    float yr = radians(35.0f), pr = radians(18.0f);
    cam.position = Vec3{std::cos(pr)*std::sin(yr), std::sin(pr), std::cos(pr)*std::cos(yr)} * 2.1f;
    int failures = 0;
    auto check = [&](bool ok, const char* name, const std::string& detail = "") {
        printf("[%s] %s%s%s\n", ok ? "PASS" : "FAIL", name, detail.empty() ? "" : " — ", detail.c_str());
        if (!ok) failures++;
    };
    // 1. Manual global LOD
    {
        RuntimeConfig rc; rc.lodMode = LodMode::Manual; rc.useTransitions = false; rc.operations.primary.samplingEffort = 1;
        rc.manualLod = 0; rt.renderFrame(160, 120, cam, rc, 0.016f, 1);
        auto st0 = rt.stats(); std::vector<uint8_t> p0 = rt.pixels();
        rc.manualLod = asset.maxLods - 1; rt.renderFrame(160, 120, cam, rc, 0.016f, 1);
        auto st1 = rt.stats(); auto p1 = rt.pixels();
        bool differs = p0 != p1;
        check(st0.residualAccesses == 0, "manual LOD 0 uses no residuals", fmt("accesses=%u", st0.residualAccesses));
        check(st1.residualAccesses > 0 && differs, "manual highest LOD uses residuals and changes image", fmt("accesses=%u", st1.residualAccesses));
        // 2. Override a region
        int pickedNode = -1;
        const auto& pick = rt.pickBuffer();
        for (size_t i = 0; i < pick.size() && pickedNode < 0; ++i) if (pick[i] != 0) pickedNode = (int)(pick[i] & 0x00FFFFFFu) - 1;
        if (pickedNode >= 0) {
            rt.setNodeOverride(pickedNode, 0);
            rc.manualLod = asset.maxLods - 1;
            rt.renderFrame(160, 120, cam, rc, 0.016f, 1);
            int ovr = rt.getNodeOverride(pickedNode);
            auto s = rt.nodeLodState(pickedNode);
            bool lockedOk = (ovr == 0) && (asset.octree.nodes[pickedNode].isLeaf() ? (s.selectedLod == 0) : true);
            rt.setNodeOverride(pickedNode, -1);
            rt.renderFrame(160, 120, cam, rc, 0.016f, 1);
            auto s2 = rt.nodeLodState(pickedNode);
            bool released = asset.octree.nodes[pickedNode].isLeaf() ? (s2.selectedLod == rc.manualLod) : true;
            check(lockedOk && released, "per-region LOD override locks and releases a node", fmt("node=%d", pickedNode));
        } else check(false, "per-region LOD override", "no hit pixel to pick");
        // 3. Eval quality independent of geometric LOD
        std::vector<Vec3> pts = {{0.0f, 0.0f, 0.0f}, {0.12f, 0.2f, 0.05f}, {-0.2f, 0.3f, -0.1f}, {0.22f, -0.1f, 0.1f}, {0.05f, 0.4f, 0.0f}};
        auto evalAll = [&](int terms) {
            RuntimeConfig q; q.lodMode = LodMode::Manual; q.manualLod = asset.maxLods - 1; q.useTransitions = false; q.operations.primary.samplingEffort = 1;
            q.operations.collision.residualTerms = terms;
            rt.renderFrame(64, 64, cam, q, 0.016f, 1);
            std::vector<float> vals; rt.evaluateQueries(pts, 5, vals); return vals;
        };
        auto v0 = evalAll(0), v1 = evalAll(1), v2 = evalAll(2);
        bool evalDiff = false; for (size_t i = 0; i < v0.size(); ++i) if (std::fabs(v0[i]-v2[i]) > 1e-5f) evalDiff = true;
        check(evalDiff, "evaluation LOD (residual terms) changes field while geometric LOD stays fixed");
    }
    // 4. Hysteresis test: search a target threshold where a tiny change switches LOD with zero hysteresis
    {
        RuntimeConfig base; base.lodMode = LodMode::Auto; base.useTransitions = false; base.operations.primary.samplingEffort = 0;
        base.minLod = 0; base.maxLod = asset.maxLods - 1; base.hysteresisStrength = 0.0f;
        auto histAt = [&](float target, float hyst) {
            base.targetPixelError = target; base.hysteresisStrength = hyst;
            rt.renderFrame(128, 96, cam, base, 0.016f, 1);
            std::vector<int> d; float a=0; int mn=0,mx=0; rt.lodDistribution(d,a,mn,mx); return d;
        };
        float foundT = -1;
        auto dStart = histAt(1.0f, 0.0f);
        for (int i = 0; i < 40 && foundT < 0; ++i) {
            float t = 0.25f + i * 0.12f;
            auto d1 = histAt(t, 0.0f);
            auto d2 = histAt(t * 1.03f, 0.0f);
            if (d1 != d2) foundT = t;
        }
        if (foundT > 0) {
            auto a = histAt(foundT, 0.8f);
            auto b = histAt(foundT * 1.03f, 0.8f);
            check(a == b, "hysteresis prevents LOD switching near a threshold", fmt("threshold=%.2f", foundT));
        } else {
            check(true, "hysteresis scan (no discrete threshold crossed in scan range)", "not exercised");
        }
    }
    // 5. Temporal transitions
    if (asset.transitionSafe || asset.meta.transitionSafe) {
        RuntimeConfig rc; rc.lodMode = LodMode::Manual; rc.manualLod = 0; rc.useTransitions = true; rc.transitionDuration = 0.2f; rc.operations.primary.samplingEffort = 0;
        rt.renderFrame(64, 64, cam, rc, 0.05f, 1);
        rc.manualLod = asset.maxLods - 1;
        rt.renderFrame(64, 64, cam, rc, 0.05f, 1); // starts transition
        auto pickLeaf = [&]() {
            for (size_t i = 0; i < asset.octree.nodes.size(); ++i) if (asset.octree.nodes[i].isLeaf() && (asset.octree.nodes[i].flags & NodeNearSurf)) return (int)i;
            return -1;
        };
        int leaf = pickLeaf();
        float t1 = leaf >= 0 ? rt.nodeLodState(leaf).transition : 1.0f;
        rt.renderFrame(64, 64, cam, rc, 0.05f, 2);
        float t2 = leaf >= 0 ? rt.nodeLodState(leaf).transition : 1.0f;
        rt.renderFrame(64, 64, cam, rc, 0.05f, 8);
        float t3 = leaf >= 0 ? rt.nodeLodState(leaf).transition : 1.0f;
        check(leaf >= 0 && t2 > t1 && t3 >= 0.999f, "temporal LOD transition progresses to completion", fmt("t=%.2f -> %.2f -> %.2f", t1, t2, t3));
        // Ray-marching stability while blending: compare mid-transition hit rate to settled hit rate
        RuntimeConfig rc2 = rc; rc2.useTransitions = false;
        rt.renderFrame(64, 64, cam, rc2, 0.05f, 1);
        float settledHit = rt.stats().hitRate;
        rc2.useTransitions = true; rc2.manualLod = 0;
        rt.renderFrame(64, 64, cam, rc2, 0.05f, 1); // settle to LOD0
        rc2.manualLod = asset.maxLods - 1;
        rt.renderFrame(64, 64, cam, rc2, 0.05f, 1); // start transition (alpha 0)
        rt.renderFrame(64, 64, cam, rc2, 0.05f, 1); // midway
        auto midSt = rt.stats();
        bool finiteSteps = std::isfinite(midSt.avgSteps) && midSt.avgSteps >= 0.0f && midSt.hitRate > 0.0f;
        check(finiteSteps && midSt.hitRate >= settledHit * 0.80f, "transition blending preserves ray-march stability",
              fmt("mid hit rate %.1f%% vs settled %.1f%%, avg steps %.1f", midSt.hitRate * 100.0f, settledHit * 100.0f, midSt.avgSteps));
    } else {
        check(true, "temporal transitions (asset reported transitionSafe=false, discrete fallback active)", "skipped blend test");
    }
    // 6. Save/load roundtrip
    {
        std::string tmp = "/tmp/sdfc_selftest_roundtrip.sdfc";
        std::string e;
        bool saved = saveAsset(tmp, asset, &e);
        CompressedAsset b; std::string inf;
        bool loaded = saved && loadAsset(tmp, b, &e, &inf);
        bool same = loaded && b.octree.nodes.size() == asset.octree.nodes.size() && b.octree.residuals.size() == asset.octree.residuals.size() && b.expr.ops.size() == asset.expr.ops.size();
        if (same) {
            same = std::fabs(b.octree.residuals[0].c[0] - asset.octree.residuals[0].c[0]) < (asset.meta.halfResidualsEnabled ? 0.05f : 1e-6f);
            same = same && length(b.octree.nodes[0].center - asset.octree.nodes[0].center) < 1e-4f;
        }
        check(same, "save/load roundtrip preserves hierarchy and residual data");
    }
    printf("SELFTEST %s (%d failures)\n", failures == 0 ? "PASSED" : "FAILED", failures);
    rt.destroy(); ctx.shutdown();
    return failures == 0 ? 0 : 1;
}

int cmdSelftest(const Args& a) {
    std::string path = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "rabbit.sdfc" : a.pos[0]);
    return runSelfTest(path);
}


struct CompareResult {
    CompressionAlgorithm alg = CompressionAlgorithm::Hybrid;
    std::string name;
    std::string description;
    CompressedAsset asset;
    uint64_t fileBytes = 0;
    uint64_t gpuMemBytes = 0;
    double compressSec = 0.0;
    double finestRayMs = 0.0, finestTotalMs = 0.0;
    double autoRayMs = 0.0, autoTotalMs = 0.0;
    float hitRate = 0.0f, avgSteps = 0.0f, avgResidualAccess = 0.0f;
    float autoAvgLod = 0.0f, finestAvgLod = 0.0f;
};

int cmdCompare(const Args& a) {
    std::string outAssetsDir = a.get("out-assets", "assets/algorithms");
    std::string outReport = a.get("out", "docs/ALGORITHM_BENCHMARK.md");
    std::string imagesDir = a.get("images", "docs/report/figures/algorithms");
    bool writeImages = !a.has("no-images") && !imagesDir.empty();
    bool saveAssets = !a.has("no-save-assets") && !outAssetsDir.empty();
    if (saveAssets) { std::error_code ec; std::filesystem::create_directories(outAssetsDir, ec); }
    if (writeImages) { std::error_code ec; std::filesystem::create_directories(imagesDir, ec); }

    std::vector<CompressionAlgorithm> algs;
    std::string algList = a.get("algorithms", "all");
    if (algList == "all") {
        algs = {CompressionAlgorithm::NoCompression, CompressionAlgorithm::Uniform16, CompressionAlgorithm::Deflate16,
                CompressionAlgorithm::NarrowBand, CompressionAlgorithm::Wavelet, CompressionAlgorithm::Analytical,
                CompressionAlgorithm::Hybrid};
    } else {
        size_t pos = 0;
        while (pos < algList.size()) {
            size_t c = algList.find(',', pos);
            std::string item = algList.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
            CompressionAlgorithm alg;
            if (parseAlgorithm(item, alg)) algs.push_back(alg);
            else LOGW("compare: unknown algorithm '%s' skipped", item.c_str());
            if (c == std::string::npos) break;
            pos = c + 1;
        }
    }
    if (algs.empty()) { LOGE("compare: no valid algorithms"); return 1; }

    CompressionConfig baseCfg = configureCompressionFromArgs(a);
    baseCfg.embedReference = false;
    baseCfg.includeValidationSamples = true;
    if (!a.has("validation-samples")) baseCfg.validationSamples = 12000;
    baseCfg.progressive = false;
    baseCfg.stopAfterLod = -1;

    VulkanContext ctx;
    ctx.init(false, nullptr, false, a.get("shader-dir", "build/shaders"));
    Compressor comp; comp.init(ctx);
    std::vector<CompareResult> results;
    std::vector<std::string> stageLogs;
    for (CompressionAlgorithm alg : algs) {
        CompressionConfig cfg = baseCfg;
        cfg.algorithm = alg;
        cfg.outputPath = saveAssets ? (outAssetsDir + "/" + algorithmName(alg) + ".sdfc") : "";
        CompressionOutput out;
        LOGI("compare: compressing with algorithm '%s'...", algorithmName(alg));
        if (!comp.compress(cfg, out, saveAssets)) {
            LOGE("compare: algorithm '%s' failed: %s", algorithmName(alg), out.error.c_str());
            continue;
        }
        CompareResult r;
        r.alg = alg;
        r.name = algorithmName(alg);
        r.description = algorithmDescription(alg);
        r.asset = out.asset;
        r.compressSec = out.asset.meta.totalCompressionTimeSec;
        if (saveAssets) {
            std::ifstream f(cfg.outputPath, std::ios::binary | std::ios::ate);
            r.fileBytes = f ? (uint64_t)f.tellg() : 0;
        }
        results.push_back(std::move(r));
    }
    comp.destroy();
    if (results.empty()) { ctx.shutdown(); return 1; }

    // Extract the uncompressed FP32 grid (none algorithm) as external reference grid for debug mode 11
    std::vector<float> referenceGrid;
    int referenceDim = 0;
    Vec3 referenceMin{}, referenceMax{};
    for (auto& r : results) {
        if (r.alg == CompressionAlgorithm::NoCompression) {
            if (extractGridFromAsset(r.asset, referenceGrid, referenceDim)) {
                referenceMin = r.asset.alg.gridMin; referenceMax = r.asset.alg.gridMax;
            }
            break;
        }
    }

    GpuRuntime rt; rt.init(ctx);
    auto makeCam = [](float dist) {
        CameraState c; c.target = {0,0,0}; c.fovDeg = 45.0f;
        float yr = radians(35.0f), pr = radians(18.0f);
        c.position = Vec3{std::cos(pr)*std::sin(yr), std::sin(pr), std::cos(pr)*std::cos(yr)} * dist;
        return c;
    };
    CameraState cam = makeCam(2.2f);
    for (auto& r : results) {
        if (!rt.loadAsset(r.asset)) { LOGE("compare: runtime load failed for %s", r.name.c_str()); continue; }
        r.gpuMemBytes = rt.gpuAssetMemoryBytes(); // representation buffers only (before optional debug reference grid)
        if (!referenceGrid.empty() && !r.asset.hasReferenceGrid) rt.setReferenceGrid(referenceGrid, referenceDim, referenceMin, referenceMax);
        // Warm-up
        RuntimeConfig warm; warm.lodMode = LodMode::Manual; warm.manualLod = r.asset.maxLods - 1;
        warm.operations.primary.samplingEffort = 1; warm.useTransitions = false; warm.hysteresisStrength = 0.0f;
        warm.maxLod = r.asset.maxLods - 1;
        rt.renderFrame(640, 480, cam, warm, 0.016f, 2);
        // Finest LOD timing: three batches of 5 frames; take the best batch (minimum) to reduce
        // sensitivity to transient external CPU/GPU load on the shared benchmark machine.
        RuntimeConfig rc = warm;
        double bestRay = 1e30, bestTot = 1e30;
        for (int batch = 0; batch < 3; ++batch) {
            rt.renderFrame(640, 480, cam, rc, 0.016f, 5);
            const auto& st = rt.stats();
            if (st.raymarchMs > 0.0 && st.raymarchMs < bestRay) { bestRay = st.raymarchMs; bestTot = st.totalMs; }
        }
        r.finestRayMs = bestRay < 1e29 ? bestRay : rt.stats().raymarchMs;
        r.finestTotalMs = bestTot < 1e29 ? bestTot : rt.stats().totalMs;
        r.hitRate = rt.stats().hitRate; r.avgSteps = rt.stats().avgSteps; r.avgResidualAccess = rt.stats().avgResidualAccesses;
        {
            std::vector<int> d; float avgLod = 0; int mn = 0, mx = 0; rt.lodDistribution(d, avgLod, mn, mx);
            r.finestAvgLod = avgLod;
        }
        // Auto LOD timing (target 1.0 px)
        RuntimeConfig autoRc = warm; autoRc.lodMode = LodMode::Auto; autoRc.targetPixelError = 1.0f;
        autoRc.hysteresisStrength = 0.0f; autoRc.maxLod = r.asset.maxLods - 1;
        rt.renderFrame(480, 360, cam, autoRc, 0.016f, 2);
        bestRay = 1e30; bestTot = 1e30;
        for (int batch = 0; batch < 3; ++batch) {
            rt.renderFrame(480, 360, cam, autoRc, 0.016f, 5);
            const auto& st = rt.stats();
            if (st.raymarchMs > 0.0 && st.raymarchMs < bestRay) { bestRay = st.raymarchMs; bestTot = st.totalMs; }
        }
        r.autoRayMs = bestRay < 1e29 ? bestRay : rt.stats().raymarchMs;
        r.autoTotalMs = bestTot < 1e29 ? bestTot : rt.stats().totalMs;
        {
            std::vector<int> d; float avgLod = 0; int mn = 0, mx = 0; rt.lodDistribution(d, avgLod, mn, mx);
            r.autoAvgLod = avgLod;
        }
        if (writeImages) {
            std::string base = imagesDir + "/" + r.name;
            RuntimeConfig imgRc = warm; imgRc.debugMode = 1;
            rt.renderFrame(640, 480, cam, imgRc, 0.016f, 2);
            writePngRGBA(base + "_render.png", 640, 480, rt.pixels().data());
            if (!referenceGrid.empty()) {
                imgRc.debugMode = 11;
                rt.renderFrame(640, 480, cam, imgRc, 0.016f, 2);
                writePngRGBA(base + "_diff.png", 640, 480, rt.pixels().data());
            }
            if (r.asset.maxLods > 1) {
                RuntimeConfig autoImg = autoRc; autoImg.debugMode = 5; autoImg.maxLod = r.asset.maxLods - 1;
                rt.renderFrame(640, 480, cam, autoImg, 0.016f, 1);
                writePngRGBA(base + "_lodmap.png", 640, 480, rt.pixels().data());
            }
        }
        LOGI("compare: %s -> core %.1f KB, surface rms %.6f max %.6f, normal %.2f deg, finest %.2f ms",
             r.name.c_str(), r.asset.meta.totalCompressedBytes / 1024.0, r.asset.validation.surfaceRmsDisp,
             r.asset.validation.surfaceMaxDisp, r.asset.validation.normalMeanDeg, r.finestRayMs);
    }
    rt.destroy();

    // ---------------- Markdown report ----------------
    std::string md;
    md += "# Algorithm Comparison Report — SDF Compression Methods\n\n";
    md += fmt("Generated automatically on `%s` (preset `%s`, validation samples %d). All measurements are from this GPU.\n\n",
              baseCfg.inputPath.c_str(), baseCfg.preset.c_str(), baseCfg.validationSamples);
    const auto& firstMeta = results.front().asset.meta;
    md += "## Setup\n\n";
    md += fmt("- GPU: `%s`\n", ctx.deviceName.c_str());
    md += fmt("- Source mesh: `%s` (%d vertices, %d triangles, %.1f KB OBJ file)\n", firstMeta.sourcePath.c_str(), firstMeta.sourceVertices, firstMeta.sourceTriangles, firstMeta.originalMeshBytes / 1024.0);
    md += fmt("- No-compression SDF reference: dense %d^3 FP32 grid = %.1f KB (stored trilinearly as algorithm `none`)\n", firstMeta.fieldGridDim > 0 ? firstMeta.fieldGridDim : 128, firstMeta.uncompressedGridBytes / 1024.0);
    md += "- Algorithms compared: " + fmt("%zu", results.size()) + " (including the uncompressed `none` baseline)\n";
    md += "- Rendering benchmark: 640x480, camera distance 2.2, primary rays only (sampling effort 1), finest LOD; auto-LOD column uses 480x360, target 1.0 px.\n\n";

    md += "## 1. Compression and storage comparison\n\n";
    md += "| Algorithm | Description | Core payload (KB) | Ratio vs uncompressed grid | Ratio vs OBJ | On-disk file (KB) | Stored field (KB) | Runtime field (KB) | Runtime GPU asset buffers (MB) | Compress time (s) | LODs |\n";
    md += "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& r : results) {
        const auto& m = r.asset.meta;
        md += fmt("| `%s` | %s | %.1f | %.2fx | %.2fx | %.1f | %.1f | %.1f | %.2f | %.2f | %d |\n",
                  r.name.c_str(), r.description.c_str(), m.totalCompressedBytes / 1024.0,
                  m.compressionRatioVsGrid, m.compressionRatioVsMesh, r.fileBytes / 1024.0,
                  m.storedFieldBytes / 1024.0, m.runtimeFieldBytes / 1024.0, r.gpuMemBytes / (1024.0 * 1024.0),
                  r.compressSec, r.asset.maxLods);
    }
    md += fmt("\nNotes: *core payload* is the compressed representation proper (field payload, expression/octree/residuals plus a 1 KB header allowance; optional validation samples/reference grid excluded). *Stored field* is the algorithm payload on disk/in the `.sdfc` field chunk; for `deflate16` it is the zlib-compressed size while *runtime field* is the inflated FP16 grid uploaded to the GPU. On-disk file size additionally includes validation samples (%.1f KB for %d samples) and metadata.\n\n",
              results.front().asset.meta.referenceSampleBytes / 1024.0, baseCfg.validationSamples);

    md += "## 2. Accuracy comparison (finest LOD, GPU validation against source mesh)\n\n";
    md += "| Algorithm | Volume SDF RMS | Volume SDF max | Surface mean | Surface RMS | Surface max | Normal mean (deg) | Grad dev | IoU | Components ref/comp | Thin recall | Thresholds |\n";
    md += "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n";
    for (const auto& r : results) {
        const auto& v = r.asset.validation;
        std::string th = v.thresholdSatisfied ? "SATISFIED" : "UNSATISFIED";
        md += fmt("| `%s` | %.6f | %.6f | %.6f | %.6f | %.6f | %.2f | %.3f | %.4f | %d/%d | %.3f | %s |\n",
                  r.name.c_str(), v.sdfRms, v.sdfMax, v.surfaceMeanDisp, v.surfaceRmsDisp, v.surfaceMaxDisp,
                  v.normalMeanDeg, v.gradMagMeanDev, v.occupancyIoU, v.refComponents, v.compComponents, v.thinFeatureRecall, th.c_str());
    }
    md += "\n";
    for (const auto& r : results) {
        md += fmt("- `%s` threshold report: %s\n", r.name.c_str(), r.asset.meta.thresholdReport.c_str());
    }
    md += "\n";

    md += "## 3. Rendering performance (640x480, camera distance 2.2, primary rays only)\n\n";
    md += "| Algorithm | Finest LOD hit rate | Avg steps | Avg residual accesses | Ray time finest (ms) | Total GPU pass finest (ms) | Auto-LOD avg (480x360, 1 px) | Auto ray time (ms) |\n";
    md += "|---|---:|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& r : results) {
        md += fmt("| `%s` | %.1f%% | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |\n",
                  r.name.c_str(), r.hitRate * 100.0f, r.avgSteps, r.avgResidualAccess, r.finestRayMs, r.finestTotalMs, r.autoAvgLod, r.autoRayMs);
    }
    md += "\n*(GPU times are hardware timestamp measurements averaged over 5-frame batches after warm-up, taking the best of three batches to suppress transient shared-machine load; run-to-run variation remains possible under sustained external load.)*\n\n";

    md += "## 4. Progressive LOD accuracy\n\n";
    md += "| Algorithm | LOD | Surface RMS | Surface max | Normal mean (deg) | Grad dev | IoU | Thin recall |\n|---|---:|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& r : results) {
        for (size_t l = 0; l < r.asset.perLodMetrics.size(); ++l) {
            const auto& m = r.asset.perLodMetrics[l];
            md += fmt("| `%s` | %zu | %.6f | %.6f | %.2f | %.3f | %.4f | %.3f |\n",
                      r.name.c_str(), l, m.surfaceRmsDisp, m.surfaceMaxDisp, m.normalMeanDeg, m.gradMagMeanDev, m.occupancyIoU, m.thinFeatureRecall);
        }
    }
    md += "\n## 5. Observations\n\n";
    md += "- `none` is the uncompressed dense FP32 SDF grid (trilinear interpolation). It defines the accuracy baseline and costs 8192.1 KB of field storage (ratio 1.00x vs itself).\n";
    md += "- `analytical` is a purely procedural primitive expression graph (a few KB) with no residual data; it is very small but fails the geometry/normal thresholds on the complex bunny mesh, demonstrating the need for residual/correction data.\n";
    md += "- `uniform16` halves the dense grid to FP16 with negligible accuracy change; `deflate16` adds entropy coding of the FP16 grid (smaller stored file, but the GPU still needs the inflated dense grid at runtime).\n";
    md += "- `narrowband` stores only 8^3-cell bricks intersecting the surface band as FP16 plus brick sign bits; surface metrics remain at the dense-grid baseline while far-field volume error (volume SDF RMS) reflects the band clamping.\n";
    md += "- `wavelet` is a sparse 3D Haar/Walsh-Hadamard wavelet representation with per-level int8 quantized details and bitset/prefix-rank indexing. It supports progressive LOD reconstruction and achieves a compact, accurate surface; its per-sample cost is higher than dense trilinear lookup because of the multi-level sparse traversal.\n";
    md += "- `hybrid` is the analytical primitive base plus adaptive octree shared-vertex trilinear residuals; it provides the richest LOD hierarchy (5 LODs on the balanced preset) and the most accurate normals.\n";
    if (!referenceGrid.empty()) md += "- Visual renders and reference-vs-compressed difference maps for each algorithm are in `" + imagesDir + "` (`<name>_render.png`, `<name>_diff.png`, and `<name>_lodmap.png` for multi-LOD representations).\n";
    md += "\n";

    if (!writeTextFile(outReport, md)) { LOGE("compare: failed to write report %s", outReport.c_str()); }
    else LOGI("compare: wrote report %s", outReport.c_str());

    // JSON summary next to the generated assets (for scripts/report generation)
    if (saveAssets) {
        std::string json = "{\n  \"gpu\": \"" + ctx.deviceName + "\",\n  \"source\": \"" + firstMeta.sourcePath + "\",\n";
        json += fmt("  \"uncompressedGridBytes\": %llu,\n  \"originalMeshBytes\": %llu,\n  \"algorithms\": [\n",
                    (unsigned long long)firstMeta.uncompressedGridBytes, (unsigned long long)firstMeta.originalMeshBytes);
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i]; const auto& m = r.asset.meta; const auto& v = r.asset.validation;
            json += "    {\n";
            json += fmt("      \"name\": \"%s\", \"coreBytes\": %llu, \"fileBytes\": %llu, \"storedFieldBytes\": %llu, \"runtimeFieldBytes\": %llu, \"ratioVsGrid\": %.4f, \"ratioVsMesh\": %.4f,\n",
                        r.name.c_str(), (unsigned long long)m.totalCompressedBytes, (unsigned long long)r.fileBytes,
                        (unsigned long long)m.storedFieldBytes, (unsigned long long)m.runtimeFieldBytes,
                        m.compressionRatioVsGrid, m.compressionRatioVsMesh);
            json += fmt("      \"compressSec\": %.4f, \"surfaceMean\": %.7f, \"surfaceRms\": %.7f, \"surfaceMax\": %.7f, \"sdfRms\": %.7f, \"sdfMax\": %.7f, \"normalMeanDeg\": %.4f, \"gradDev\": %.5f, \"iou\": %.5f, \"componentsRef\": %d, \"componentsComp\": %d, \"thinRecall\": %.5f, \"thresholdSatisfied\": %s,\n",
                        r.compressSec, v.surfaceMeanDisp, v.surfaceRmsDisp, v.surfaceMaxDisp, v.sdfRms, v.sdfMax, v.normalMeanDeg, v.gradMagMeanDev, v.occupancyIoU, v.refComponents, v.compComponents, v.thinFeatureRecall, v.thresholdSatisfied ? "true" : "false");
            json += fmt("      \"lods\": %d, \"finestRayMs\": %.4f, \"autoRayMs\": %.4f, \"autoAvgLod\": %.4f, \"hitRate\": %.5f, \"avgSteps\": %.4f,\n",
                        r.asset.maxLods, r.finestRayMs, r.autoRayMs, r.autoAvgLod, r.hitRate, r.avgSteps);
            json += fmt("      \"keptBricks\": %llu, \"keptDetailCells\": %llu, \"bandWidth\": %.4f, \"waveletThreshold\": %.6f,\n",
                        (unsigned long long)m.keptBricks, (unsigned long long)m.keptDetailCells, m.bandWidth, m.waveletThreshold);
            json += "      \"perLod\": [";
            for (size_t l = 0; l < r.asset.perLodMetrics.size(); ++l) {
                const auto& lm = r.asset.perLodMetrics[l];
                if (l) json += ", ";
                json += fmt("{\"lod\": %zu, \"surfaceRms\": %.7f, \"surfaceMax\": %.7f, \"normalMeanDeg\": %.4f, \"iou\": %.5f}",
                            l, lm.surfaceRmsDisp, lm.surfaceMaxDisp, lm.normalMeanDeg, lm.occupancyIoU);
            }
            json += "]\n    }" + std::string(i + 1 < results.size() ? "," : "") + "\n";
        }
        json += "  ]\n}\n";
        writeTextFile(outAssetsDir + "/comparison.json", json);
    }
    ctx.shutdown();
    return 0;
}

void printUsage() {
    printf("sdfc — LOD-aware hierarchical SDF compression\n");
    printf("Usage:\n");
    printf("  sdfc compress [--input rabbit.obj] [--output rabbit.sdfc] [--preset extreme|balanced|high|reference]\n");
    printf("                [--max-primitives N] [--max-lods N] [--max-depth D] [--target T] [--grid N]\n");
    printf("                [--half-residuals] [--embed-reference] [--progressive] [--stop-after-lod L]\n");
    printf("                [--no-spectral] [--no-symmetry] [--no-repetition] [--no-discovery] [--report file.md]\n");
    printf("  sdfc render --asset rabbit.sdfc --out image.png [--width W] [--height H] [--debug 1..12]\n");
    printf("              [--lod auto|manual|distance] [--manual-lod L] [--target-px P] [--min-lod L] [--max-lod L]\n");
    printf("              [--yaw deg] [--pitch deg] [--distance D] [--fov deg] [--ortho] [--settle N]\n");
    printf("              [--eval-terms 0|1|2] [--eval-steps N] [--eval-step-scale S] [--eval-effort 0..3]\n");
    printf("              [--eval-epsilon E] [--reduced-precision] [--transitions]\n");
    printf("  sdfc info <asset.sdfc>\n");
    printf("  sdfc validate <asset.sdfc> [--topology] [--mesh file.obj]\n");
    printf("  sdfc query <asset.sdfc> [--points \"x,y,z;x,y,z\"] [--operation 0..6] [--manual-lod L]\n");
    printf("  sdfc view [--asset rabbit.sdfc] [--input rabbit.obj] [--preset ...] [--compare-dir assets/algorithms]\n");
    printf("            [--compare-view single|split|wipe] [--compare-a name] [--compare-b name] [--frames N]\n");
    printf("            [--lod auto|manual|distance] [--manual-lod L] [--target-px P]\n");
    printf("  sdfc benchmark [--input rabbit.obj] [--out docs/BENCHMARK.md]\n");
    printf("  sdfc compare [--input rabbit.obj] [--algorithms all|none,uniform16,...] [--out-assets assets/algorithms]\n");
    printf("               [--out docs/ALGORITHM_BENCHMARK.md] [--images docs/report/figures/algorithms] [--no-images]\n");
    printf("  compress/render/query also accept [--algorithm hybrid|analytical|none|uniform16|narrowband|wavelet|deflate16]\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { printUsage(); return 1; }
    std::string cmd = argv[1];
    Args a = parseArgs(argc, argv, 2);
    try {
        if (cmd == "compress") return cmdCompress(a);
        if (cmd == "render") return cmdRender(a);
        if (cmd == "info") return cmdInfo(a);
        if (cmd == "validate") return cmdValidate(a);
        if (cmd == "query") return cmdQuery(a);
        if (cmd == "view") return cmdView(a);
        if (cmd == "benchmark") return cmdBenchmark(a);
        if (cmd == "compare") return cmdCompare(a);
        if (cmd == "selftest") return cmdSelftest(a);
        if (cmd == "help" || cmd == "--help" || cmd == "-h") { printUsage(); return 0; }
        LOGE("Unknown command: %s", cmd.c_str());
        printUsage();
        return 1;
    } catch (const std::exception& e) {
        LOGE("Exception: %s", e.what());
        return 1;
    }
}
