#pragma once
#include "../core/Vulkan.hpp"
#include "../core/Config.hpp"
#include "../compression/Representation.hpp"
#include <vector>
#include <string>

namespace sdfc {

struct RuntimeParams {
    Vec4 camPos;
    Vec4 camForward;
    Vec4 camRight;
    Vec4 camUp;
    Vec4 camTarget;
    Vec4 targetParams;
    Vec4 rootCenterHalf;
    Vec4 imgInfo;
    IVec4 lodParams;
    IVec4 lodInfo;
    IVec4 misc;
    IVec4 symFlags;
    Vec4 symPlane;
    Vec4 symPeriod;
    IVec4 lodDepths0;
    IVec4 lodDepths1;
    Vec4 evalA[7];
    Vec4 evalB[7];
    Vec4 refInfo;
    Vec4 refMin;
    Vec4 refMax;
    Vec4 extra;
    IVec4 evalFlags[7]; // x = conservativeFallback enabled
    // Continuous-time rigid/similarity motion (optional prototype; appended to ABI).
    // motionTime.x = timestamp t (s), y = world scale s(t), z = active flag, w = reserved.
    // The three rows encode the inverse similarity affine y = A*x + t in std430 vec4s.
    Vec4 motionTime;
    Vec4 motionInvRow0;
    Vec4 motionInvRow1;
    Vec4 motionInvRow2;
};
static_assert(sizeof(RuntimeParams) == 720);

struct FrameStats {
    double lodSelectMs = 0.0;
    double activateMs = 0.0;
    double raymarchMs = 0.0;
    double totalMs = 0.0;
    double gpuTimestamps = 0.0; // 0 if timestamps unavailable
    uint32_t hits = 0;
    uint32_t totalSteps = 0;
    uint32_t converged = 0;
    uint32_t residualAccesses = 0;
    uint32_t octreeSteps = 0;
    uint32_t fallbackHits = 0;
    uint32_t reflectionRays = 0;
    uint32_t reflectionSteps = 0;
    uint32_t transmissionRays = 0;
    uint32_t transmissionSteps = 0;
    uint32_t transmissionFallbacks = 0;
    uint32_t transmissionBounces = 0;
    uint32_t materialShaded = 0;
    uint32_t shadowRays = 0;
    uint32_t shadowSteps = 0;
    uint32_t blendedPixels = 0;
    // XDF-specific instrumentation (primary + normals + secondary XDF evaluations in the frame)
    uint32_t fieldEvals = 0;
    uint32_t xdfResidualEvals = 0;
    uint32_t xdfNodeVisits = 0;
    uint32_t xdfPageTouches = 0;
    uint32_t xdfCoeffLoads = 0;
    uint32_t xdfActiveTerms = 0;
    uint32_t xdfGradientEvals = 0;
    uint32_t xdfUncertainSteps = 0;
    uint32_t xdfFallbackCount = 0;
    int xdfMaxDepth = 0;
    int pixels = 0;
    float hitRate = 0.0f;
    float avgSteps = 0.0f;
    float avgResidualAccesses = 0.0f;
    float avgReflectionSteps = 0.0f;
    float avgTransmissionSteps = 0.0f;
};

class GpuRuntime {
public:
    void init(VulkanContext& ctx);
    void destroy();

    bool loadAsset(const CompressedAsset& asset);
    void setReferenceGrid(const std::vector<float>& grid, int dim, const Vec3& mn, const Vec3& mx);
    void clearReferenceGrid();

    void renderFrame(int width, int height, const CameraState& cam, const RuntimeConfig& rcfg, float deltaTime, int settleFrames = 1);

    const std::vector<uint8_t>& pixels() const { return pixelHost; }
    const std::vector<uint32_t>& pickBuffer() const { return pickHost; }
    const FrameStats& stats() const { return lastStats; }
    void overrideStats(const FrameStats& s) { lastStats = s; }
    const CompressedAsset& asset() const { return assetRef; }
    bool hasAsset() const { return loaded; }
    bool inspectPixel(int x, int y, int& nodeOut, int& lodOut) const;
    bool setNodeOverride(int nodeIdx, int overrideLod);
    int getNodeOverride(int nodeIdx) const;
    GpuLodState nodeLodState(int nodeIdx) const;
    void lodDistribution(std::vector<int>& counts, float& avgLod, int& minLod, int& maxLod) const;
    uint64_t gpuMemoryBytes() const;
    uint64_t gpuAssetMemoryBytes() const;
    double lastLoadMs() const { return loadMs; }
    double lastUploadMs() const { return uploadMs; }
    int renderWidth() const { return width; }
    int renderHeight() const { return height; }
    int availableLodCount() const;

    // Evaluate the current compressed field (current LOD activation state) at arbitrary points
    // using one of the 7 operation evaluation configs (0 primary, 1 secondary, 2 reflection,
    // 3 refraction, 4 shadow, 5 collision, 6 physics).
    void evaluateQueries(const std::vector<Vec3>& points, int operationIdx, std::vector<float>& out,
                         std::vector<Vec3>* gradOut = nullptr);

    VulkanContext* ctx = nullptr;

private:
    bool ready = false;
    bool loaded = false;
    int width = 0, height = 0;
    int allocatedPixels = 0;
    int nodeCount = 0;
    int lodCount = 0;

    ComputePipeline pLodSelect, pLodActivate, pRaymarch, pFieldQuery;
    VkDescriptorSet setLodSelect = VK_NULL_HANDLE, setLodActivate = VK_NULL_HANDLE;
    VkDescriptorSet setRaymarch = VK_NULL_HANDLE, setFieldQuery = VK_NULL_HANDLE;

    GpuBuffer defsBuf, instsBuf, opsBuf, nodesBuf, resBuf, errBuf;
    GpuBuffer lodStateBuf;   // host-visible GpuLodState[] (also holds user overrides)
    GpuBuffer activationBuf; // device-local uint bits of float activation
    GpuBuffer paramsBuf;     // host-visible RuntimeParams
    GpuBuffer renderSettingsBuf; // host-visible render-only RenderSettingsGpu (binding 14)
    GpuBuffer pixelsBuf, pickBuf, statsBuf; // host-visible
    GpuBuffer refGridBuf;
    GpuBuffer algBuf;
    GpuBuffer queryPointsBuf, queryOutBuf;

    std::vector<uint8_t> pixelHost;
    std::vector<uint32_t> pickHost;
    FrameStats lastStats;
    CompressedAsset assetRef; // shallow copy of metadata + buffers uploaded; residuals/nodes needed for inspection
    bool haveRefGrid = false;
    int refDim = 0;
    Vec3 refMin{}, refMax{};
    RenderSettingsGpu lastRenderSettings{};
    bool renderSettingsUploaded = false;
    double loadMs = 0.0;
    double uploadMs = 0.0;

    bool ensureRenderTargets(int w, int h);
    void ensureEvalPipelines(bool xdfMode);
    int evalPipelineKind = -1; // -1 none, 0 generic monolith, 1 specialized XDF evaluator
    void updateLodDescriptors();
    RuntimeParams buildParams(int w, int h, const CameraState& cam, const RuntimeConfig& rcfg, float dt, float aspect);
    void uploadRenderSettings(const RenderLabConfig& cfg);
};

} // namespace sdfc
