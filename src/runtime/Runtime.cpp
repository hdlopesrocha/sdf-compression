#include "Runtime.hpp"
#include "../core/Util.hpp"
#include "../compression/Algorithms.hpp"
#include <cstring>
#include <cmath>
#include <algorithm>

namespace sdfc {

void GpuRuntime::init(VulkanContext& context) {
    ctx = &context;
    auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pLodSelect.create(*ctx, ctx->shaderDir + "/lod_select.spv", {{0,SB},{1,SB},{2,SB},{3,SB}}, 0);
    pLodActivate.create(*ctx, ctx->shaderDir + "/lod_activate.spv", {{0,SB},{1,SB},{2,SB},{3,SB}}, 0);
    DescriptorWriter w(*ctx);
    setLodSelect = w.allocate(pLodSelect.setLayout);
    setLodActivate = w.allocate(pLodActivate.setLayout);
    evalPipelineKind = -1;
    paramsBuf.create(*ctx, sizeof(RuntimeParams), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    renderSettingsBuf.create(*ctx, sizeof(RenderSettingsGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    {
        RenderLabConfig defaults;
        RenderSettingsGpu init = packRenderSettings(defaults);
        std::memcpy(renderSettingsBuf.mapped, &init, sizeof(init));
        lastRenderSettings = init;
        renderSettingsUploaded = true;
    }
    ready = true;
}

void GpuRuntime::ensureEvalPipelines(bool xdfMode) {
    int kind = xdfMode ? 1 : 0;
    if (evalPipelineKind == kind) return;
    if (evalPipelineKind >= 0) {
        pRaymarch.destroy(*ctx);
        pFieldQuery.destroy(*ctx);
    }
    auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    std::string raySpv = ctx->shaderDir + (xdfMode ? "/raymarch_xdf.spv" : "/raymarch.spv");
    std::string querySpv = ctx->shaderDir + (xdfMode ? "/field_query_xdf.spv" : "/field_query.spv");
    pRaymarch.create(*ctx, raySpv,
        {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB},{5,SB},{6,SB},{7,SB},{8,SB},{9,SB},{10,SB},{11,SB},{12,SB},{13,SB},{14,SB}}, 0);
    pFieldQuery.create(*ctx, querySpv,
        {{0,SB},{1,SB},{2,SB},{3,SB},{4,SB},{5,SB},{6,SB},{7,SB},{8,SB},{9,SB},{10,SB}}, 16);
    DescriptorWriter w(*ctx);
    setRaymarch = w.allocate(pRaymarch.setLayout);
    setFieldQuery = w.allocate(pFieldQuery.setLayout);
    evalPipelineKind = kind;
}

void GpuRuntime::destroy() {
    if (!ctx) return;
    pLodSelect.destroy(*ctx); pLodActivate.destroy(*ctx); pRaymarch.destroy(*ctx); pFieldQuery.destroy(*ctx);
    evalPipelineKind = -1;
    defsBuf.destroy(*ctx); instsBuf.destroy(*ctx); opsBuf.destroy(*ctx); nodesBuf.destroy(*ctx);
    resBuf.destroy(*ctx); errBuf.destroy(*ctx); lodStateBuf.destroy(*ctx); activationBuf.destroy(*ctx);
    paramsBuf.destroy(*ctx); renderSettingsBuf.destroy(*ctx); pixelsBuf.destroy(*ctx); pickBuf.destroy(*ctx); statsBuf.destroy(*ctx);
    refGridBuf.destroy(*ctx); algBuf.destroy(*ctx); queryPointsBuf.destroy(*ctx); queryOutBuf.destroy(*ctx);
    ctx = nullptr; ready = false; loaded = false;
}

bool GpuRuntime::loadAsset(const CompressedAsset& asset) {
    if (!ready) return false;
    assetRef = asset;
    nodeCount = (int)asset.octree.nodes.size();
    lodCount = std::max(asset.maxLods, 1);
    if (nodeCount == 0) { LOGE("Cannot load asset with zero octree nodes"); return false; }
    ensureEvalPipelines(asset.alg.evaluatorType == 15);
    double tLoadStart = nowSeconds();

    std::vector<GpuPrimDef> gdefs; std::vector<GpuPrimInstance> ginsts; std::vector<GpuExprInst> gops;
    asset.packExpressionBuffers(gdefs, ginsts, gops);
    if (gdefs.empty()) gdefs.resize(1);
    if (ginsts.empty()) ginsts.resize(1);
    if (gops.empty()) gops.resize(1);
    std::vector<GpuNode> gpuNodes = asset.packGpuNodes();
    if (gpuNodes.empty()) gpuNodes.resize(1);
    std::vector<ResidualData> residuals = asset.octree.residuals;
    if (residuals.empty()) residuals.resize(1);
    std::vector<float> errBounds((size_t)nodeCount * lodCount, 0.0f);
    for (size_t i = 0; i < errBounds.size() && i < asset.octree.errorBounds.size(); ++i) errBounds[i] = asset.octree.errorBounds[i];

    defsBuf.destroy(*ctx); instsBuf.destroy(*ctx); opsBuf.destroy(*ctx); nodesBuf.destroy(*ctx);
    resBuf.destroy(*ctx); errBuf.destroy(*ctx); lodStateBuf.destroy(*ctx); activationBuf.destroy(*ctx);
    algBuf.destroy(*ctx);
    {
        std::vector<uint32_t> algWords = packAlgWordsForAsset(asset);
        if (algWords.size() < (size_t)kAlgHeaderWords) algWords = defaultAlgHeaderWords();
        algBuf.create(*ctx, algWords.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, algWords.data());
    }
    defsBuf.create(*ctx, gdefs.size() * sizeof(GpuPrimDef), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, gdefs.data());
    instsBuf.create(*ctx, ginsts.size() * sizeof(GpuPrimInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, ginsts.data());
    opsBuf.create(*ctx, gops.size() * sizeof(GpuExprInst), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, gops.data());
    nodesBuf.create(*ctx, gpuNodes.size() * sizeof(GpuNode), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, gpuNodes.data());
    resBuf.create(*ctx, residuals.size() * sizeof(ResidualData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, residuals.data());
    errBuf.create(*ctx, errBounds.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, errBounds.data());
    std::vector<GpuLodState> initStates(nodeCount);
    for (auto& s : initStates) { s.selectedLod = 0; s.prevLod = 0; s.overrideLod = -1; s.transition = 1.0f; }
    lodStateBuf.create(*ctx, (VkDeviceSize)nodeCount * sizeof(GpuLodState), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, initStates.data());
    std::vector<uint32_t> zeroAct(nodeCount, 0);
    activationBuf.create(*ctx, (VkDeviceSize)nodeCount * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, zeroAct.data());

    // Reference grid binding (optional)
    refGridBuf.destroy(*ctx);
    if (asset.hasReferenceGrid && asset.refGridDim > 1 && !asset.refGrid.empty()) {
        refGridBuf.create(*ctx, (VkDeviceSize)asset.refGrid.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, asset.refGrid.data());
        haveRefGrid = true; refDim = asset.refGridDim; refMin = asset.refGridMin; refMax = asset.refGridMax;
    } else {
        std::vector<float> dummy(8, 0.0f);
        refGridBuf.create(*ctx, dummy.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dummy.data());
        haveRefGrid = false; refDim = 0;
    }
    loaded = true;

    DescriptorWriter w(*ctx);
    w.reuse(setLodSelect).buffer(0, nodesBuf).buffer(1, errBuf).buffer(2, lodStateBuf).buffer(3, paramsBuf);
    w.reuse(setLodActivate).buffer(0, nodesBuf).buffer(1, lodStateBuf).buffer(2, activationBuf).buffer(3, paramsBuf);
    w.reuse(setRaymarch).buffer(0, defsBuf).buffer(1, instsBuf).buffer(2, opsBuf).buffer(3, nodesBuf).buffer(4, resBuf)
     .buffer(5, errBuf).buffer(6, lodStateBuf).buffer(7, activationBuf).buffer(8, paramsBuf);
    // 9,10,11 (pixels/pick/stats) are bound in updateLodDescriptors/ensureRenderTargets
    w.reuse(setRaymarch).buffer(12, refGridBuf).buffer(13, algBuf).buffer(14, renderSettingsBuf);
    w.reuse(setFieldQuery).buffer(9, algBuf).buffer(10, lodStateBuf);
    loadMs = (nowSeconds() - tLoadStart) * 1000.0;
    uploadMs = loadMs;
    LOGI("Runtime loaded asset: %d nodes, %d LODs, %d primitives, availableLODs=%d, referenceGrid=%s, host load/upload %.2f ms",
         nodeCount, lodCount, asset.expr.primitiveCount(), asset.meta.availableLods, haveRefGrid ? "yes" : "no", loadMs);
    return true;
}

void GpuRuntime::setReferenceGrid(const std::vector<float>& grid, int dim, const Vec3& mn, const Vec3& mx) {
    if (!ctx) return;
    refGridBuf.destroy(*ctx);
    if (grid.empty() || dim < 2) { clearReferenceGrid(); return; }
    refGridBuf.create(*ctx, (VkDeviceSize)grid.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, grid.data());
    haveRefGrid = true; refDim = dim; refMin = mn; refMax = mx;
    if (loaded) {
        DescriptorWriter w(*ctx);
        w.reuse(setRaymarch).buffer(12, refGridBuf);
    }
}

void GpuRuntime::clearReferenceGrid() {
    if (!ctx) return;
    refGridBuf.destroy(*ctx);
    std::vector<float> dummy(8, 0.0f);
    refGridBuf.create(*ctx, dummy.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dummy.data());
    haveRefGrid = false; refDim = 0;
    if (loaded) {
        DescriptorWriter w(*ctx);
        w.reuse(setRaymarch).buffer(12, refGridBuf);
    }
}

bool GpuRuntime::ensureRenderTargets(int w, int h) {
    int need = w * h;
    if (need <= 0) return false;
    if (allocatedPixels >= need) { width = w; height = h; return true; }
    allocatedPixels = need;
    width = w; height = h;
    pixelsBuf.destroy(*ctx); pickBuf.destroy(*ctx); statsBuf.destroy(*ctx);
    pixelsBuf.create(*ctx, (VkDeviceSize)need * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    pickBuf.create(*ctx, (VkDeviceSize)need * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    statsBuf.create(*ctx, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    std::memset(statsBuf.mapped, 0, 128);
    DescriptorWriter dw(*ctx);
    dw.reuse(setRaymarch).buffer(0, defsBuf).buffer(1, instsBuf).buffer(2, opsBuf).buffer(3, nodesBuf).buffer(4, resBuf)
      .buffer(5, errBuf).buffer(6, lodStateBuf).buffer(7, activationBuf).buffer(8, paramsBuf)
      .buffer(9, pixelsBuf).buffer(10, pickBuf).buffer(11, statsBuf).buffer(12, refGridBuf).buffer(13, algBuf)
      .buffer(14, renderSettingsBuf);
    return true;
}

void GpuRuntime::updateLodDescriptors() {
    DescriptorWriter w(*ctx);
    w.reuse(setLodSelect).buffer(0, nodesBuf).buffer(1, errBuf).buffer(2, lodStateBuf).buffer(3, paramsBuf);
    w.reuse(setLodActivate).buffer(0, nodesBuf).buffer(1, lodStateBuf).buffer(2, activationBuf).buffer(3, paramsBuf);
    w.reuse(setRaymarch).buffer(0, defsBuf).buffer(1, instsBuf).buffer(2, opsBuf).buffer(3, nodesBuf).buffer(4, resBuf)
     .buffer(5, errBuf).buffer(6, lodStateBuf).buffer(7, activationBuf).buffer(8, paramsBuf)
     .buffer(9, pixelsBuf).buffer(10, pickBuf).buffer(11, statsBuf).buffer(12, refGridBuf).buffer(13, algBuf)
     .buffer(14, renderSettingsBuf);
}

RuntimeParams GpuRuntime::buildParams(int w, int h, const CameraState& cam, const RuntimeConfig& rcfg, float dt, float aspect) {
    RuntimeParams p{};
    Vec3 pos = cam.position, target = cam.target, up = cam.up;
    if (length(target - pos) < 1e-5f) target = pos + Vec3{0, 0, -1};
    Vec3 fwd = normalize(target - pos);
    Vec3 right = normalize(cross(fwd, up));
    if (length(right) < 1e-5f) right = normalize(cross(fwd, Vec3{0, 0, 1}));
    Vec3 camUp = normalize(cross(right, fwd));
    float fov = std::max(cam.fovDeg, 1.0f);
    float tanHalf = std::tan(radians(fov) * 0.5f);
    int fullH = (rcfg.renderTiled && rcfg.tileFullHeight > 0) ? rcfg.tileFullHeight : h;
    float bandTan = tanHalf;
    Vec3 bandFwd = fwd;
    if (rcfg.renderTiled && !rcfg.useOrtho && fullH > 0) {
        // Render a horizontal band [tileY0, tileY0 + h) of a fullH-tall perspective frame.
        // The shader maps the band NDC to rays using camForward/camUp/right; shifting
        // the constant forward term and scaling tanHalf reproduces the exact full-frame
        // ray directions with no shader change (off-axis frustum sub-window).
        float offsetNdc = 1.0f - (2.0f * (float)rcfg.tileY0 + (float)h) / (float)fullH;
        bandFwd = fwd + camUp * (offsetNdc * tanHalf);
        bandTan = tanHalf * (float)h / (float)fullH;
    }
    p.camPos = Vec4(pos, 0);
    p.camForward = Vec4(bandFwd, bandTan);
    p.camRight = Vec4(right, (float)fullH);
    p.camUp = Vec4(camUp, rcfg.orthoHeight);
    p.camTarget = Vec4(target, length(target - pos));
    float transitionDuration = rcfg.useLodInterpolation ? std::max(rcfg.transitionDuration, 0.15f) : rcfg.transitionDuration;
    p.targetParams = Vec4(rcfg.targetPixelError, rcfg.hysteresisStrength, transitionDuration, rcfg.distanceLodFalloff);
    Vec3 rc = (assetRef.rootMin + assetRef.rootMax) * 0.5f;
    p.rootCenterHalf = Vec4(rc, (assetRef.rootMax.x - assetRef.rootMin.x) * 0.5f);
    p.imgInfo = Vec4((float)w, (float)h, dt, aspect);
    int avail = assetRef.meta.availableLods > 0 ? assetRef.meta.availableLods : lodCount;
    avail = std::clamp(avail, 1, std::max(lodCount, 1));
    int packedLodInterp = 0; // lodInfo.w: bits 0..7 lodA, 8..15 lodB, 16 active
    float lodInterpAlpha = 0.0f; // refInfo.y (otherwise unused)
    if (rcfg.useLodInterpolation) {
        // Continuous linear LOD interpolation timeline: one second per adjacent LOD
        // transition, t in [0, N-1] traverses LOD0..LOD(N-1). Clamp at the ends.
        int nLods = std::max(avail, 1);
        float maxTime = (float)std::max(nLods - 1, 0);
        float t = std::clamp(rcfg.lodTime, 0.0f, maxTime);
        int lodA = std::min((int)std::floor(t), nLods - 1);
        int lodB = lodA;
        float alpha = 0.0f;
        if (lodA < nLods - 1) {
            lodB = lodA + 1;
            alpha = t - (float)lodA;
            if (alpha <= 1e-6f) { lodB = lodA; alpha = 0.0f; }
        }
        packedLodInterp = (lodA & 0xFF) | ((lodB & 0xFF) << 8) | 0x10000;
        lodInterpAlpha = alpha;
        p.lodParams = IVec4(3, lodA, 0, nLods - 1); // mode 3 = direct continuous interpolation timeline
    } else {
        p.lodParams = IVec4((int)rcfg.lodMode, rcfg.manualLod, rcfg.minLod, rcfg.maxLod);
    }
    p.lodInfo = IVec4(lodCount, avail, nodeCount, packedLodInterp);
    int transitionEnabled = (rcfg.useTransitions || rcfg.useLodInterpolation) ? 1 : 0;
    int transitionAllowed = rcfg.useLodInterpolation ? 1 : ((assetRef.transitionSafe || assetRef.meta.transitionSafe) ? 1 : 0);
    p.misc = IVec4(rcfg.useOrtho ? 1 : 0, transitionEnabled, transitionAllowed, rcfg.debugMode);
    // Symmetry folding in the runtime evaluator is enabled only when the compressed domain was
    // actually folded during compression (stored as mirror axis in symFlags.y of asset metadata).
    int symAxis = -1, rotN = 1, repeatOn = 0;
    if (rcfg.symmetryEnabled && assetRef.symmetry.enabled) {
        symAxis = -1;
        for (int a = 0; a < 3; ++a) if (std::fabs(assetRef.symmetry.mirrorNormal[a]) > 0.9f) symAxis = a;
        if (assetRef.symmetry.rotational) rotN = (int)assetRef.symmetry.rotationCount;
        if (assetRef.symmetry.translationPeriodic) repeatOn = 1;
    }
    bool foldedDomain = rcfg.symmetryEnabled && assetRef.symmetry.enabled && assetRef.symmetry.reflection && assetRef.symmetry.foldApplied;
    p.symFlags = IVec4(foldedDomain ? 1 : 0, symAxis, 1, 0);
    p.symPlane = Vec4(assetRef.symmetry.mirrorNormal, assetRef.symmetry.mirrorOffset);
    p.symPeriod = Vec4(0, 0, 0, (float)assetRef.symmetry.rotationCount);
    for (int i = 0; i < 8; ++i) {
        int d = (i < (int)assetRef.lodDepth.size()) ? assetRef.lodDepth[i] : assetRef.maxOctreeDepth;
        if (i < 4) { if (i == 0) p.lodDepths0.x = d; else if (i == 1) p.lodDepths0.y = d; else if (i == 2) p.lodDepths0.z = d; else p.lodDepths0.w = d; }
        else { if (i == 4) p.lodDepths1.x = d; else if (i == 5) p.lodDepths1.y = d; else if (i == 6) p.lodDepths1.z = d; else p.lodDepths1.w = d; }
    }
    auto fillCfg = [&](int idx, const EvalQualityConfig& qIn) {
        EvalQualityConfig q = qIn;
        if (assetRef.alg.evaluatorType == 14u) q.maxSteps = std::max(q.maxSteps, 1024);
        p.evalA[idx] = Vec4((float)q.residualTerms, (float)q.maxPrimitiveEval, q.reducedPrecision ? 1.0f : 0.0f, (float)q.maxSteps);
        p.evalB[idx] = Vec4(q.stepScale, q.epsilon, (float)q.shadowSteps, (float)q.samplingEffort);
        p.evalFlags[idx] = IVec4(q.conservativeFallback ? 1 : 0, assetRef.alg.evaluatorType == 15 ? 1 : 0, 0, 0);
    };
    fillCfg(0, rcfg.operations.primary);
    fillCfg(1, rcfg.operations.secondary);
    fillCfg(2, rcfg.operations.reflection);
    fillCfg(3, rcfg.operations.refraction);
    fillCfg(4, rcfg.operations.shadow);
    fillCfg(5, rcfg.operations.collision);
    fillCfg(6, rcfg.operations.physics);
    p.refInfo = Vec4((float)(haveRefGrid ? refDim : 0), lodInterpAlpha, 0, 0);
    p.refMin = Vec4(refMin, 0);
    p.refMax = Vec4(refMax, 0);
    p.extra = Vec4((float)assetRef.expr.ops.size(), (float)assetRef.expr.insts.size(), (float)assetRef.expr.defs.size(),
                   (assetRef.alg.evaluatorType == 5 || assetRef.alg.evaluatorType == 6 || assetRef.alg.evaluatorType == 7 || assetRef.alg.evaluatorType == 13 || assetRef.alg.evaluatorType == 14 || assetRef.alg.evaluatorType == 15) ? 1.0f : 0.0f);
    // Closed-form rigid/similarity oscillator evaluated at the requested timestamp
    // (random access, no sequential frame state). The shader applies the inverse
    // similarity affine y = A*x + t before static field evaluation.
    float osc = std::sin(6.2831853071795864769f * rcfg.motionFrequency * rcfg.motionTime + rcfg.motionPhase);
    Vec3 trans = rcfg.motionTranslate * osc;
    float angle = rcfg.motionRotateDeg * (3.14159265358979323846f / 180.0f) * osc;
    float scale = std::max(1.0f + rcfg.motionScaleAmp * osc, 0.05f);
    Vec3 axis = rcfg.motionRotateAxis;
    float axisLen = length(axis);
    if (axisLen < 1e-6f) axis = Vec3{0, 1, 0};
    else axis = axis * (1.0f / axisLen);
    bool identity = !rcfg.motionEnabled || std::fabs(osc) <= 1e-7f ||
                    (length(trans) <= 1e-8f && std::fabs(angle) <= 1e-8f && std::fabs(scale - 1.0f) <= 1e-8f);
    if (identity) {
        p.motionTime = Vec4(rcfg.motionTime, 1.0f, 0.0f, 0.0f);
        p.motionInvRow0 = Vec4(1, 0, 0, 0);
        p.motionInvRow1 = Vec4(0, 1, 0, 0);
        p.motionInvRow2 = Vec4(0, 0, 1, 0);
    } else {
        // Inverse rotation R(-angle) via Rodrigues, scaled by 1/scale.
        float c = std::cos(-angle), sn = std::sin(-angle), ic = 1.0f - c;
        // Columns of R(-angle); build rows for A = R(-angle)/scale.
        Vec3 col0{c + axis.x * axis.x * ic, axis.y * axis.x * ic + axis.z * sn, axis.z * axis.x * ic - axis.y * sn};
        Vec3 col1{axis.x * axis.y * ic - axis.z * sn, c + axis.y * axis.y * ic, axis.z * axis.y * ic + axis.x * sn};
        Vec3 col2{axis.x * axis.z * ic + axis.y * sn, axis.y * axis.z * ic - axis.x * sn, c + axis.z * axis.z * ic};
        Vec3 row0{col0.x, col1.x, col2.x};
        Vec3 row1{col0.y, col1.y, col2.y};
        Vec3 row2{col0.z, col1.z, col2.z};
        float invS = 1.0f / scale;
        Vec3 ar0 = row0 * invS, ar1 = row1 * invS, ar2 = row2 * invS;
        Vec3 pivot = rc + trans;
        Vec3 tvec = rc - Vec3{dot(ar0, pivot), dot(ar1, pivot), dot(ar2, pivot)};
        p.motionTime = Vec4(rcfg.motionTime, scale, 1.0f, 0.0f);
        p.motionInvRow0 = Vec4(ar0, tvec.x);
        p.motionInvRow1 = Vec4(ar1, tvec.y);
        p.motionInvRow2 = Vec4(ar2, tvec.z);
    }
    return p;
}

void GpuRuntime::uploadRenderSettings(const RenderLabConfig& cfg) {
    RenderSettingsGpu packed = packRenderSettings(cfg);
    if (!renderSettingsBuf.mapped) return;
    if (!renderSettingsUploaded || std::memcmp(&packed, &lastRenderSettings, sizeof(packed)) != 0) {
        std::memcpy(renderSettingsBuf.mapped, &packed, sizeof(packed));
        lastRenderSettings = packed;
        renderSettingsUploaded = true;
    }
}

void GpuRuntime::renderFrame(int w, int h, const CameraState& cam, const RuntimeConfig& rcfg, float dt, int settleFrames) {
    if (!ready || !loaded) { LOGE("GpuRuntime::renderFrame: no asset loaded"); return; }
    if (!ensureRenderTargets(w, h)) return;
    updateLodDescriptors();
    RenderLabConfig effectiveRender = rcfg.render;
    if (assetRef.alg.evaluatorType == 14u) {
        // Neural FLDD type-14 hierarchies store conservative analytical Lipschitz/error
        // bounds; give primary and secondary rays enough iterations to converge near the
        // surface instead of terminating mid-volume (which showed as gaps in renders).
        effectiveRender.maxSecondarySteps = std::max(effectiveRender.maxSecondarySteps, 256);
    }
    uploadRenderSettings(effectiveRender);
    settleFrames = std::max(settleFrames, 1);
    FrameStats st;
    double wallStart = nowSeconds();
    double accumSelect = 0, accumActivate = 0, accumMarch = 0;
    for (int frame = 0; frame < settleFrames; ++frame) {
        float aspect = (float)w / (float)h;
        RuntimeParams rp = buildParams(w, h, cam, rcfg, dt, aspect);
        std::memcpy(paramsBuf.mapped, &rp, sizeof(rp));
        std::memset(statsBuf.mapped, 0, 128);
        std::memset(pickBuf.mapped, 0, (size_t)w * h * 4);

        VkCommandBuffer cmd = ctx->beginSingleTime();
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
        vkCmdFillBuffer(cmd, activationBuf.buffer, 0, (VkDeviceSize)nodeCount * 4, 0);
        bool ts = ctx->hasTimestamps && ctx->queryPool != VK_NULL_HANDLE;
        if (ts) ctx->resetTimestamps(cmd, 8);
        // Ensure fill visible before activation pass
        VkMemoryBarrier fb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        fb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        fb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &fb, 0, nullptr, 0, nullptr);
        if (ts) ctx->writeTimestamp(cmd, 0);
        pLodSelect.bind(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pLodSelect.layout, 0, 1, &setLodSelect, 0, nullptr);
        pLodSelect.dispatch(cmd, (uint32_t)((nodeCount + 63) / 64), 1, 1);
        computeBarrier(cmd);
        if (ts) ctx->writeTimestamp(cmd, 1);
        pLodActivate.bind(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pLodActivate.layout, 0, 1, &setLodActivate, 0, nullptr);
        pLodActivate.dispatch(cmd, (uint32_t)((nodeCount + 63) / 64), 1, 1);
        computeBarrier(cmd);
        if (ts) ctx->writeTimestamp(cmd, 2);
        pRaymarch.bind(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pRaymarch.layout, 0, 1, &setRaymarch, 0, nullptr);
        pRaymarch.dispatch(cmd, (uint32_t)((w + 7) / 8), (uint32_t)((h + 7) / 8), 1);
        if (ts) ctx->writeTimestamp(cmd, 3);
        VkMemoryBarrier rb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        rb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb, 0, nullptr, 0, nullptr);
        ctx->endSingleTime(cmd);
        if (ts) {
            std::vector<double> times;
            ctx->readTimestamps(0, 4, times);
            if (times.size() == 4) {
                double d0 = times[1] - times[0];
                double d1 = times[2] - times[1];
                double d2 = times[3] - times[2];
                if (d0 >= 0 && d1 >= 0 && d2 >= 0 && d0 + d1 + d2 > 0) { accumSelect += d0; accumActivate += d1; accumMarch += d2; st.gpuTimestamps = 1; }
                else { st.gpuTimestamps = 0; }
            }
        }
    }
    double wallMs = (nowSeconds() - wallStart) * 1000.0;
    uint32_t* sc = (uint32_t*)statsBuf.mapped;
    st.hits = sc[0]; st.totalSteps = sc[1]; st.converged = (int)sc[2]; st.residualAccesses = sc[3]; st.octreeSteps = sc[4]; st.fallbackHits = sc[5];
    st.reflectionRays = sc[6]; st.reflectionSteps = sc[7]; st.transmissionRays = sc[8]; st.transmissionSteps = sc[9];
    st.transmissionFallbacks = sc[10]; st.materialShaded = sc[11]; st.shadowRays = sc[12]; st.shadowSteps = sc[13];
    st.blendedPixels = sc[14];
    st.transmissionBounces = sc[15];
    st.fieldEvals = sc[16];
    st.xdfResidualEvals = sc[17];
    st.xdfNodeVisits = sc[18];
    st.xdfPageTouches = sc[19];
    st.xdfCoeffLoads = sc[20];
    st.xdfActiveTerms = sc[21];
    st.xdfGradientEvals = sc[22];
    st.xdfUncertainSteps = sc[23];
    st.xdfMaxDepth = (int)sc[24];
    st.xdfFallbackCount = sc[25];
    int pixDen = std::max(w * h, 1);
    st.pixels = w * h;
    st.hitRate = (float)st.hits / (float)pixDen;
    st.avgSteps = (float)st.totalSteps / (float)pixDen;
    st.avgResidualAccesses = (float)st.residualAccesses / (float)pixDen;
    st.avgReflectionSteps = (float)st.reflectionSteps / (float)pixDen;
    st.avgTransmissionSteps = (float)st.transmissionSteps / (float)pixDen;
    if (st.gpuTimestamps > 0.5) {
        st.lodSelectMs = accumSelect / settleFrames;
        st.activateMs = accumActivate / settleFrames;
        st.raymarchMs = accumMarch / settleFrames;
        st.totalMs = (accumSelect + accumActivate + accumMarch) / settleFrames;
    } else {
        st.lodSelectMs = 0; st.activateMs = 0; st.raymarchMs = 0; st.totalMs = wallMs / settleFrames;
    }
    lastStats = st;
    pixelHost.resize((size_t)w * h * 4);
    std::memcpy(pixelHost.data(), pixelsBuf.mapped, pixelHost.size());
    pickHost.resize((size_t)w * h);
    std::memcpy(pickHost.data(), pickBuf.mapped, pickHost.size() * 4);
}

bool GpuRuntime::inspectPixel(int x, int y, int& nodeOut, int& lodOut) const {
    if (x < 0 || y < 0 || x >= width || y >= height || pickHost.empty()) return false;
    uint32_t v = pickHost[(size_t)y * width + x];
    if (v == 0) return false;
    int node = (int)(v & 0x00FFFFFFu) - 1;
    int lod = (int)(v >> 24);
    if (node < 0 || node >= nodeCount) return false;
    nodeOut = node; lodOut = lod;
    return true;
}

bool GpuRuntime::setNodeOverride(int nodeIdx, int overrideLod) {
    if (!loaded || nodeIdx < 0 || nodeIdx >= nodeCount) return false;
    GpuLodState* states = (GpuLodState*)lodStateBuf.mapped;
    states[nodeIdx].overrideLod = overrideLod;
    return true;
}

int GpuRuntime::getNodeOverride(int nodeIdx) const {
    if (!loaded || nodeIdx < 0 || nodeIdx >= nodeCount) return -1;
    const GpuLodState* states = (const GpuLodState*)lodStateBuf.mapped;
    return states[nodeIdx].overrideLod;
}

GpuLodState GpuRuntime::nodeLodState(int nodeIdx) const {
    if (!loaded || nodeIdx < 0 || nodeIdx >= nodeCount) return GpuLodState{};
    const GpuLodState* states = (const GpuLodState*)lodStateBuf.mapped;
    return states[nodeIdx];
}

int GpuRuntime::availableLodCount() const {
    if (!loaded) return 1;
    int avail = assetRef.meta.availableLods > 0 ? assetRef.meta.availableLods : lodCount;
    return std::clamp(avail, 1, std::max(lodCount, 1));
}

void GpuRuntime::lodDistribution(std::vector<int>& counts, float& avgLod, int& minLod, int& maxLod) const {
    counts.assign(std::max(lodCount, 1), 0);
    avgLod = 0; minLod = 0; maxLod = 0;
    if (!loaded) return;
    const GpuLodState* states = (const GpuLodState*)lodStateBuf.mapped;
    int nLeaves = 0; minLod = 999; maxLod = -1; double sum = 0;
    for (int i = 0; i < nodeCount; ++i) {
        const auto& n = assetRef.octree.nodes[i];
        if (!n.isLeaf()) continue;
        int l = std::clamp(states[i].selectedLod, 0, (int)counts.size() - 1);
        counts[l]++;
        sum += l; minLod = std::min(minLod, l); maxLod = std::max(maxLod, l); nLeaves++;
    }
    if (nLeaves > 0) avgLod = (float)(sum / nLeaves); else { minLod = maxLod = 0; }
}

uint64_t GpuRuntime::gpuMemoryBytes() const {
    uint64_t b = 0;
    auto add = [&](const GpuBuffer& buf) { if (buf.size) b += (uint64_t)buf.allocatedSize; };
    add(defsBuf); add(instsBuf); add(opsBuf); add(nodesBuf); add(resBuf); add(errBuf);
    add(lodStateBuf); add(activationBuf); add(paramsBuf); add(renderSettingsBuf); add(pixelsBuf); add(pickBuf); add(statsBuf); add(refGridBuf); add(algBuf);
    return b;
}

uint64_t GpuRuntime::gpuAssetMemoryBytes() const {
    uint64_t b = 0;
    auto add = [&](const GpuBuffer& buf) { if (buf.size) b += (uint64_t)buf.allocatedSize; };
    add(defsBuf); add(instsBuf); add(opsBuf); add(nodesBuf); add(resBuf); add(errBuf);
    add(lodStateBuf); add(activationBuf); add(paramsBuf); add(renderSettingsBuf); add(refGridBuf); add(algBuf);
    return b;
}

void GpuRuntime::evaluateQueries(const std::vector<Vec3>& points, int operationIdx, std::vector<float>& out,
                                 std::vector<Vec3>* gradOut) {
    out.clear();
    if (gradOut) gradOut->clear();
    if (!loaded || points.empty()) return;
    int n = (int)points.size();
    bool wantGrad = gradOut && assetRef.alg.evaluatorType == 15;
    std::vector<Vec4> pts(n);
    for (int i = 0; i < n; ++i) pts[i] = Vec4(points[i], 0);
    queryPointsBuf.destroy(*ctx); queryOutBuf.destroy(*ctx);
    queryPointsBuf.create(*ctx, (VkDeviceSize)n * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, pts.data());
    queryOutBuf.create(*ctx, (VkDeviceSize)n * (wantGrad ? 16 : 4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    DescriptorWriter w(*ctx);
    w.reuse(setFieldQuery).buffer(0, defsBuf).buffer(1, instsBuf).buffer(2, opsBuf).buffer(3, nodesBuf).buffer(4, resBuf)
     .buffer(5, activationBuf).buffer(6, paramsBuf).buffer(7, queryPointsBuf).buffer(8, queryOutBuf).buffer(9, algBuf).buffer(10, lodStateBuf);
    VkCommandBuffer cmd = ctx->beginSingleTime();
    pFieldQuery.bind(cmd);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pFieldQuery.layout, 0, 1, &setFieldQuery, 0, nullptr);
    struct PC { int32_t count, op, p0, p1; } pc{n, std::clamp(operationIdx, 0, 6), wantGrad ? 1 : 0, 0};
    vkCmdPushConstants(cmd, pFieldQuery.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    pFieldQuery.dispatch(cmd, (uint32_t)((n + 63) / 64), 1, 1);
    VkMemoryBarrier rb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    rb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb, 0, nullptr, 0, nullptr);
    ctx->endSingleTime(cmd);
    out.resize(n);
    if (wantGrad) {
        const float* raw = (const float*)queryOutBuf.mapped;
        gradOut->resize(n);
        for (int i = 0; i < n; ++i) {
            out[i] = raw[i * 4 + 0];
            (*gradOut)[i] = Vec3{raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]};
        }
    } else {
        std::memcpy(out.data(), queryOutBuf.mapped, (size_t)n * 4);
        if (gradOut) gradOut->assign(n, Vec3{0, 0, 0});
    }
}

} // namespace sdfc
