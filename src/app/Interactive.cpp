#include "Interactive.hpp"
#include "../core/Vulkan.hpp"
#include "../core/Util.hpp"
#include "../core/Config.hpp"
#include "../compression/Compressor.hpp"
#include "../compression/Serialization.hpp"
#include "../runtime/Runtime.hpp"
#include "../compression/Algorithms.hpp"
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"
#include <GLFW/glfw3.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <memory>
#include <filesystem>

namespace sdfc {

namespace {

struct SwapchainState {
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D extent{0, 0};
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    std::vector<VkFramebuffer> framebuffers;
    VkRenderPass renderPass = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore semImgAvailable = VK_NULL_HANDLE;
    VkSemaphore semRenderFinished = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
};

struct ViewportTexture {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    int width = 0, height = 0;
};

const char* kDebugNames[48] = {
    "1 Normal shaded SDF", "2 Analytical primitives (LOD0)", "3 Octree wireframe", "4 Octree depth",
    "5 LOD index", "6 Per-region empirical error", "7 Residual/correction magnitude", "8 Primitive/coefficient count per region",
    "9 Screen-space error", "10 Symmetry / repetition", "11 Reference vs compressed difference", "12 LOD transition",
    "13 Selected representation family", "14 Parent vs child contribution", "15 Local spectral/wavelet distribution",
    "16 Certified vs empirical bounds", "17 Uncertain-hit fallback / ray safety",
    "18 Candidate / Pareto count per region", "19 Shared representation / transform reuse",
    "20 Hierarchy optimization decision", "21 Estimated GPU evaluation cost", "22 Per-region memory usage",
    "23 Symbol index per region", "24 Symbol frequency distribution", "25 Dictionary entry visualization",
    "26 Symbol reconstruction error", "27 Original vs reconstructed patch", "28 Residual magnitude",
    "29 Quantization error", "30 Symbol boundaries", "31 Dictionary reuse", "32 Per-region encoded storage",
    "33 Per-region evaluation cost", "34 Certified vs empirical error", "35 Active refinement level",
    "36 Adaptive codec per region", "37 Adaptive candidate/Pareto count", "38 Adaptive per-region storage",
    "39 Adaptive evaluation cost", "40 Adaptive certified vs empirical error", "41 Adaptive decision/fallback/blend",
    "42 Neural primitive/operator family", "43 Neural active expression complexity", "44 Neural dictionary reuse",
    "45 Neural refinement/error heatmap", "46 Neural candidate/Pareto count", "47 Neural per-region storage",
    "48 Neural evaluation cost / bound status"
};

const char* kOperationNames[7] = {"Primary", "Secondary", "Reflection", "Refraction", "Shadow", "Collision", "Physics"};

const char* kMaterialCombo = "neutral\0glass\0water\0stone\0earth / soil\0sand\0mud\0metal\0wood\0ceramic\0ice\0snow\0grass / vegetation\0";

bool colorEdit3Vec(const char* label, Vec3& v, ImGuiColorEditFlags flags = 0) {
    float c[3] = {v.x, v.y, v.z};
    bool ch = ImGui::ColorEdit3(label, c, flags);
    if (ch) { v.x = c[0]; v.y = c[1]; v.z = c[2]; }
    return ch;
}


const char* kAlgorithmList[24] = {"hybrid", "analytical", "none", "uniform16", "narrowband", "wavelet", "deflate16", "recursive", "self_optimizing", "symbol", "predictive", "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train", "adaptive", "neural_evolutionary", "neural_lod_mimic", "neural_lod_mimic_normal", "neural_lod_mimic_lipschitz", "neural_lod_mimic_lipschitz_interp", "neural_evolutionary_lod_mimic", "neural_evolutionary_mixed_lod_mimic", "neural_evolutionary_skeleton_lod_mimic"};

struct CompareEntry {
    int algId = -1;
    std::string name;
    std::string path;
    bool hasAsset = false;
    CompressedAsset asset;
    double liveRayMs = 0.0;
    double liveTotalMs = 0.0;
    float liveHitRate = 0.0f;
    float liveAvgSteps = 0.0f;
    float liveAvgLod = 0.0f;
    float liveResidualAccess = 0.0f;
};

class InteractiveEditor {
public:
    int autoCloseFrames = -1;
    GLFWwindow* window = nullptr;
    VulkanContext ctx;
    GpuRuntime rt;
    Compressor comp;
    bool compInit = false;
    SwapchainState sc;
    ViewportTexture vtex;
    ViewportTexture vtexB;
    GpuRuntime rtB;
    bool rtBReady = false;
    bool rtBLoaded = false;
    int loadedBIdx = -1;
    int loadedAIdx = -1;
    std::vector<CompareEntry> compareEntries;
    int activeA = -1, activeB = -1;
    int compareViewMode = 0; // 0 single A, 1 split A|B, 2 wipe
    float compareWipe = 0.5f;
    char compareDirBuf[512] = "assets/algorithms";
    bool hasCompareRef = false;
    std::vector<float> compareRefGrid;
    int compareRefDim = 0;
    Vec3 compareRefMin{}, compareRefMax{};

    CompressionConfig ccfg;
    RuntimeConfig rcfg;
    CameraState cam;
    float orbitYaw = 35.0f, orbitPitch = 18.0f, orbitDist = 2.2f;
    Vec3 orbitTarget{0, 0, 0};

    std::string inputPath = "rabbit.obj";
    std::string assetPath;
    char inputBuf[512] = {0};
    char adaptiveCodecsBuf[512] = {0};
    char neuralModelBuf[512] = "models/rabbit_evolved/model.nevs";
    char assetBuf[512] = {0};
    char outputBuf[512] = {0};
    std::string status = "Ready";
    bool assetLoaded = false;
    bool dirty = true;
    bool continuous = false;
    float renderScale = 0.65f;
    int selectedNode = -1;
    int selectedOp = 0;
    int materialEditLayer = 0; // 0 primary, 1 secondary
    int lockLodSlider = 0;
    bool lockEnabled = false;
    int lockLodNode = -1;
    int lodSliderDomainMax = -1;
    int previewLod = 0;
    bool manualPreview = false;
    bool lodAnimPlaying = false;
    int lodAnimMaxLod = 0;
    double lastCompressMs = 0.0;
    int frameCount = 0;
    double lastTime = 0.0;
    int windowW = 1440, windowH = 860;

    bool init(const std::string& assetPathIn, const std::string& inputPathIn, const std::string& preset,
              const std::string& compareDirIn, const std::string& compareViewIn, const std::string& compareAIn,
              const std::string& compareBIn, const std::string& lodModeIn, int manualLodIn, float targetPxIn,
              const RenderLabConfig& renderInit);
    void run();
    void shutdown();
    void buildUI(int ctrlW);
    void renderViewportAndUpload();
    void updateCameraFromOrbit();
    void doCompress();
    void doLoadAsset();
    void doSaveAsset();
    void ensureCompareEntries();
    void refreshCompareReference();
    void applyReferenceGrid(GpuRuntime& r, const CompressedAsset& a);
    void loadCompareEntryAssetsFromDir();
    bool loadCompareEntryIntoA(int idx);
    bool loadCompareEntryIntoB(int idx);
    void compressAllAlgorithms();
    void updateLiveForEntry(int idx, GpuRuntime& r);
    bool createSwapchain();
    bool recreateSwapchain();
    void destroySwapchain();
    bool createRenderPass();
    void createViewportTexture(ViewportTexture& t, int w, int h);
    void destroyViewportTexture(ViewportTexture& t);
    void uploadViewportTexture(ViewportTexture& t, const GpuRuntime& r);
    void drawFrame();
};

bool InteractiveEditor::init(const std::string& assetPathIn, const std::string& inputPathIn, const std::string& preset,
                             const std::string& compareDirIn, const std::string& compareViewIn, const std::string& compareAIn,
                             const std::string& compareBIn, const std::string& lodModeIn, int manualLodIn, float targetPxIn,
                             const RenderLabConfig& renderInit) {
    assetPath = assetPathIn;
    if (!compareDirIn.empty()) std::snprintf(compareDirBuf, sizeof(compareDirBuf), "%s", compareDirIn.c_str());
    if (!inputPathIn.empty()) inputPath = inputPathIn;
    ccfg = presetConfig(preset.empty() ? "balanced" : preset);
    ccfg.inputPath = inputPath;
    ccfg.outputPath = "rabbit.sdfc";
    ccfg.validationSamples = 12000;
    ccfg.embedReference = true;
    {
        std::error_code ec;
        if (std::filesystem::exists("models/rabbit_evolved/model.nevs", ec))
            ccfg.neuralModelPath = "models/rabbit_evolved/model.nevs";
    }
    if (lodModeIn == "manual") rcfg.lodMode = LodMode::Manual;
    else if (lodModeIn == "distance") rcfg.lodMode = LodMode::Distance;
    else if (lodModeIn == "auto") rcfg.lodMode = LodMode::Auto;
    if (manualLodIn >= 0) rcfg.manualLod = manualLodIn;
    if (targetPxIn > 0.0f) rcfg.targetPixelError = targetPxIn;
    rcfg.render = renderInit;
    std::snprintf(inputBuf, sizeof(inputBuf), "%s", inputPath.c_str());
    std::snprintf(adaptiveCodecsBuf, sizeof(adaptiveCodecsBuf), "%s", ccfg.adaptiveCodecs.c_str());
    std::snprintf(neuralModelBuf, sizeof(neuralModelBuf), "%s", ccfg.neuralModelPath.c_str());
    std::snprintf(assetBuf, sizeof(assetBuf), "%s", assetPath.c_str());
    std::snprintf(outputBuf, sizeof(outputBuf), "%s", ccfg.outputPath.c_str());

    if (!glfwInit()) { LOGE("GLFW init failed"); return false; }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    window = glfwCreateWindow(windowW, windowH, "SDF Compression — LOD Editor", nullptr, nullptr);
    if (!window) { LOGE("Failed to create GLFW window"); return false; }
    try {
        ctx.init(true, window, false, "build/shaders");
    } catch (const std::exception& e) {
        LOGE("Vulkan init failed: %s", e.what());
        return false;
    }
    rt.init(ctx);
    rtB.init(ctx);
    rtBReady = true;
    comp.init(ctx);
    compInit = true;
    if (!createRenderPass()) return false;
    if (!createSwapchain()) return false;

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();
    ImGui::GetStyle().WindowRounding = 4.0f;
    ImGui::GetStyle().FrameRounding = 3.0f;
    ImGui_ImplGlfw_InitForVulkan(window, true);
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = ctx.apiVersion;
    info.Instance = ctx.instance;
    info.PhysicalDevice = ctx.physicalDevice;
    info.Device = ctx.device;
    info.QueueFamily = ctx.queueFamily;
    info.Queue = ctx.queue;
    info.DescriptorPool = VK_NULL_HANDLE;
    info.DescriptorPoolSize = 8;
    info.MinImageCount = 2;
    info.ImageCount = (uint32_t)sc.images.size();
    info.PipelineInfoMain.RenderPass = sc.renderPass;
    info.PipelineInfoMain.Subpass = 0;
    info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.UseDynamicRendering = false;
    if (!ImGui_ImplVulkan_Init(&info)) { LOGE("ImGui Vulkan init failed"); return false; }
    vtex.sampler = VK_NULL_HANDLE;
    {
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = VK_FILTER_LINEAR; si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(ctx.device, &si, nullptr, &vtex.sampler));
    }
    updateCameraFromOrbit();
    lastTime = glfwGetTime();

    ensureCompareEntries();
    loadCompareEntryAssetsFromDir();
    if (!assetPath.empty()) {
        CompressedAsset asset;
        std::string err, inf;
        if (loadAsset(assetPath, asset, &err, &inf)) {
            if (rt.loadAsset(asset)) {
                assetLoaded = true;
                loadedAIdx = -1;
                activeA = asset.meta.algorithmId;
                if (activeA >= (int)compareEntries.size() || !compareEntries[activeA].hasAsset) activeA = -1;
                if (!asset.hasReferenceGrid) applyReferenceGrid(rt, asset);
                status = "Loaded " + assetPath + " | " + inf;
                if (asset.hasReferenceGrid) dirty = true;
            } else status = "Runtime rejected loaded asset";
        } else status = "Failed to load asset: " + err;
    } else {
        // No explicit asset: if comparison assets exist, load the preferred one directly
        int prefer = activeA;
        if ((prefer < 0 || prefer >= (int)compareEntries.size() || !compareEntries[prefer].hasAsset)) {
            for (int i = 0; i < (int)compareEntries.size(); ++i)
                if (compareEntries[i].hasAsset && compareEntries[i].name == "hybrid") { prefer = i; break; }
        }
        if (prefer < 0 || prefer >= (int)compareEntries.size() || !compareEntries[prefer].hasAsset) {
            for (int i = 0; i < (int)compareEntries.size(); ++i)
                if (compareEntries[i].hasAsset) { prefer = i; break; }
        }
        if (prefer >= 0 && prefer < (int)compareEntries.size() && compareEntries[prefer].hasAsset) {
            loadCompareEntryIntoA(prefer);
        } else if (!inputPath.empty()) {
            status = "No asset loaded. Press 'Compress & Load' to build from " + inputPath + " or 'Compress all algorithms' to compare.";
        }
    }
    if (compareViewIn == "split") compareViewMode = 1;
    else if (compareViewIn == "wipe") compareViewMode = 2;
    if (!compareAIn.empty()) {
        for (int i = 0; i < (int)compareEntries.size(); ++i)
            if (compareEntries[i].hasAsset && compareEntries[i].name == compareAIn) { loadCompareEntryIntoA(i); break; }
    }
    if (!compareBIn.empty()) {
        for (int i = 0; i < (int)compareEntries.size(); ++i)
            if (compareEntries[i].hasAsset && compareEntries[i].name == compareBIn && i != activeA) { loadCompareEntryIntoB(i); break; }
    }
    if (compareViewMode != 0 && rtBLoaded) dirty = true;
    dirty = true;
    return true;
}

bool InteractiveEditor::createRenderPass() {
    VkAttachmentDescription color{};
    color.format = sc.format;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL; dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.srcAccessMask = 0;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    ci.attachmentCount = 1; ci.pAttachments = &color;
    ci.subpassCount = 1; ci.pSubpasses = &sub;
    ci.dependencyCount = 1; ci.pDependencies = &dep;
    return vkCreateRenderPass(ctx.device, &ci, nullptr, &sc.renderPass) == VK_SUCCESS;
}

bool InteractiveEditor::createSwapchain() {
    VkSurfaceCapabilitiesKHR caps;
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.physicalDevice, ctx.surface, &caps));
    uint32_t fmtCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physicalDevice, ctx.surface, &fmtCount, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physicalDevice, ctx.surface, &fmtCount, fmts.data());
    VkSurfaceFormatKHR chosen = fmts[0];
    if (sc.renderPass == VK_NULL_HANDLE) {
        for (auto& f : fmts) if (f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) { chosen = f; break; }
        sc.format = chosen.format;
    } else {
        bool found = false;
        for (auto& f : fmts) if (f.format == sc.format) { chosen = f; found = true; break; }
        if (!found) chosen = fmts[0];
        sc.format = chosen.format;
    }
    VkExtent2D ext;
    if (caps.currentExtent.width != UINT32_MAX) ext = caps.currentExtent;
    else { int w = 0, h = 0; glfwGetFramebufferSize(window, &w, &h); ext = {(uint32_t)std::max(w, 1), (uint32_t)std::max(h, 1)}; }
    ext.width = std::clamp(ext.width, caps.minImageExtent.width, caps.maxImageExtent.width);
    ext.height = std::clamp(ext.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    sc.extent = ext;
    uint32_t imgCount = std::max(3u, caps.minImageCount);
    if (caps.maxImageCount > 0) imgCount = std::min(imgCount, caps.maxImageCount);
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = ctx.surface;
    ci.minImageCount = imgCount;
    ci.imageFormat = sc.format;
    ci.imageColorSpace = chosen.colorSpace;
    ci.imageExtent = ext;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    ci.clipped = VK_TRUE;
    ci.oldSwapchain = sc.swapchain;
    VK_CHECK(vkCreateSwapchainKHR(ctx.device, &ci, nullptr, &sc.swapchain));
    uint32_t count = 0;
    vkGetSwapchainImagesKHR(ctx.device, sc.swapchain, &count, nullptr);
    sc.images.resize(count);
    vkGetSwapchainImagesKHR(ctx.device, sc.swapchain, &count, sc.images.data());
    sc.views.resize(count);
    sc.framebuffers.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = sc.images[i]; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = sc.format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &sc.views[i]));
        VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fi.renderPass = sc.renderPass; fi.attachmentCount = 1; fi.pAttachments = &sc.views[i];
        fi.width = ext.width; fi.height = ext.height; fi.layers = 1;
        VK_CHECK(vkCreateFramebuffer(ctx.device, &fi, nullptr, &sc.framebuffers[i]));
    }
    if (sc.cmd == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = ctx.commandPool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, &sc.cmd));
    }
    if (sc.semImgAvailable == VK_NULL_HANDLE) {
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(ctx.device, &si, nullptr, &sc.semImgAvailable));
        VK_CHECK(vkCreateSemaphore(ctx.device, &si, nullptr, &sc.semRenderFinished));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VK_CHECK(vkCreateFence(ctx.device, &fi, nullptr, &sc.fence));
    }
    return true;
}

void InteractiveEditor::destroySwapchain() {
    if (!ctx.device) return;
    vkDeviceWaitIdle(ctx.device);
    for (auto fb : sc.framebuffers) if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    for (auto v : sc.views) if (v) vkDestroyImageView(ctx.device, v, nullptr);
    sc.framebuffers.clear(); sc.views.clear(); sc.images.clear();
    if (sc.swapchain) { vkDestroySwapchainKHR(ctx.device, sc.swapchain, nullptr); sc.swapchain = VK_NULL_HANDLE; }
}

bool InteractiveEditor::recreateSwapchain() {
    int w = 0, h = 0;
    glfwGetFramebufferSize(window, &w, &h);
    if (w == 0 || h == 0) return false;
    vkDeviceWaitIdle(ctx.device);
    destroySwapchain();
    VkSwapchainKHR old = VK_NULL_HANDLE;
    (void)old;
    return createSwapchain();
}

void InteractiveEditor::updateCameraFromOrbit() {
    float yr = radians(orbitYaw), pr = radians(orbitPitch);
    cam.target = orbitTarget;
    cam.position = orbitTarget + Vec3{std::cos(pr) * std::sin(yr), std::sin(pr), std::cos(pr) * std::cos(yr)} * orbitDist;
    cam.up = {0, 1, 0};
    cam.fovDeg = 45.0f;
}

void InteractiveEditor::createViewportTexture(ViewportTexture& t, int w, int h) {
    destroyViewportTexture(t);
    t.width = w; t.height = h;
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D; ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {(uint32_t)w, (uint32_t)h, 1}; ii.mipLevels = 1; ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT; ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &t.image));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(ctx.device, t.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = ctx.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &t.memory));
    VK_CHECK(vkBindImageMemory(ctx.device, t.image, t.memory, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = t.image; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &t.view));
    t.ds = ImGui_ImplVulkan_AddTexture(t.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void InteractiveEditor::destroyViewportTexture(ViewportTexture& t) {
    if (!ctx.device) return;
    if (t.ds) { ImGui_ImplVulkan_RemoveTexture(t.ds); t.ds = VK_NULL_HANDLE; }
    if (t.view) { vkDestroyImageView(ctx.device, t.view, nullptr); t.view = VK_NULL_HANDLE; }
    if (t.image) { vkDestroyImage(ctx.device, t.image, nullptr); t.image = VK_NULL_HANDLE; }
    if (t.memory) { vkFreeMemory(ctx.device, t.memory, nullptr); t.memory = VK_NULL_HANDLE; }
    t.width = t.height = 0;
}

void InteractiveEditor::uploadViewportTexture(ViewportTexture& t, const GpuRuntime& r) {
    int w = r.renderWidth(), h = r.renderHeight();
    if (w <= 0 || h <= 0) return;
    if (t.width != w || t.height != h) createViewportTexture(t, w, h);
    const auto& px = r.pixels();
    if ((int)px.size() != w * h * 4) return;
    GpuBuffer staging;
    staging.create(ctx, px.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    std::memcpy(staging.mapped, px.data(), px.size());
    VkCommandBuffer cmd = ctx.beginSingleTime();
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT; hb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b1.image = t.image; b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b1.srcAccessMask = 0; b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {(uint32_t)w, (uint32_t)h, 1};
    vkCmdCopyBufferToImage(cmd, staging.buffer, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b2.image = t.image; b2.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
    ctx.endSingleTime(cmd);
    staging.destroy(ctx);
}

void InteractiveEditor::doCompress() {
    if (!compInit) { comp.init(ctx); compInit = true; }
    ccfg.inputPath = inputBuf;
    ccfg.outputPath = outputBuf;
    ccfg.preset = ccfg.preset.empty() ? "balanced" : ccfg.preset;
    if (ccfg.algorithm == CompressionAlgorithm::NeuralEvolutionary || ccfg.algorithm == CompressionAlgorithm::NeuralLodMimic || ccfg.algorithm == CompressionAlgorithm::NeuralLodMimicNormal || ccfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitz || ccfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitzInterp || ccfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryLodMimic || ccfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic || ccfg.algorithm == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic) ccfg.neuralModelPath = neuralModelBuf;
    std::snprintf(inputBuf, sizeof(inputBuf), "%s", ccfg.inputPath.c_str());
    status = "Compressing...";
    double t0 = nowSeconds();
    CompressionOutput out;
    bool ok = comp.compress(ccfg, out, !ccfg.outputPath.empty());
    lastCompressMs = (nowSeconds() - t0) * 1000.0;
    if (!ok) { status = "Compression failed: " + out.error; return; }
    if (rt.loadAsset(out.asset)) {
        assetLoaded = true;
        selectedNode = -1;
        lockEnabled = false;
        lockLodNode = -1;
        loadedAIdx = -1;
        activeA = -1;
        if (!out.asset.hasReferenceGrid) applyReferenceGrid(rt, out.asset);
        dirty = true;
        status = fmt("Compressed [%s] in %.2fs: core %.1f KB, surface rms %.5f max %.5f, available LODs %d/%d",
                     out.asset.meta.algorithmName.c_str(), lastCompressMs / 1000.0, out.asset.meta.totalCompressedBytes / 1024.0,
                     out.asset.validation.surfaceRmsDisp, out.asset.validation.surfaceMaxDisp,
                     out.asset.meta.availableLods, out.asset.maxLods);
    } else status = "Runtime failed to load compressed asset";
}

void InteractiveEditor::doLoadAsset() {
    CompressedAsset asset;
    std::string err, inf;
    if (!loadAsset(assetBuf, asset, &err, &inf)) { status = "Load failed: " + err; return; }
    if (!rt.loadAsset(asset)) { status = "Runtime load failed"; return; }
    assetLoaded = true; selectedNode = -1; lockEnabled = false; lockLodNode = -1; loadedAIdx = -1; activeA = -1;
    if (!asset.hasReferenceGrid) applyReferenceGrid(rt, asset);
    dirty = true;
    status = "Loaded " + std::string(assetBuf) + " | " + inf;
}

void InteractiveEditor::doSaveAsset() {
    if (!assetLoaded) return;
    std::string err;
    if (saveAsset(outputBuf, rt.asset(), &err)) status = fmt("Saved %s", outputBuf);
    else status = "Save failed: " + err;
}


void InteractiveEditor::ensureCompareEntries() {
    if (!compareEntries.empty()) return;
    for (int i = 0; i < 17; ++i) {
        CompareEntry e;
        e.algId = i;
        e.name = kAlgorithmList[i];
        compareEntries.push_back(e);
    }
}

void InteractiveEditor::refreshCompareReference() {
    hasCompareRef = false;
    compareRefGrid.clear();
    compareRefDim = 0;
    for (auto& e : compareEntries) {
        if (e.hasAsset && e.algId == (int)CompressionAlgorithm::NoCompression) {
            if (extractGridFromAsset(e.asset, compareRefGrid, compareRefDim)) {
                compareRefMin = e.asset.alg.gridMin;
                compareRefMax = e.asset.alg.gridMax;
                hasCompareRef = compareRefDim > 1 && !compareRefGrid.empty();
            }
            break;
        }
    }
}

void InteractiveEditor::applyReferenceGrid(GpuRuntime& r, const CompressedAsset& a) {
    if (a.hasReferenceGrid) return; // embedded reference grid already uploaded by loadAsset
    if (hasCompareRef && compareRefDim > 1) r.setReferenceGrid(compareRefGrid, compareRefDim, compareRefMin, compareRefMax);
    else r.clearReferenceGrid();
}

void InteractiveEditor::loadCompareEntryAssetsFromDir() {
    ensureCompareEntries();
    std::string dir = compareDirBuf;
    int count = 0;
    for (auto& e : compareEntries) {
        e.path = dir + "/" + e.name + ".sdfc";
        e.hasAsset = false;
        e.asset = CompressedAsset();
        std::string err, inf;
        if (loadAsset(e.path, e.asset, &err, &inf)) { e.hasAsset = true; count++; }
    }
    refreshCompareReference();
    auto pick = [&](const std::string& pref, int exclude) -> int {
        for (int i = 0; i < (int)compareEntries.size(); ++i)
            if (i != exclude && compareEntries[i].hasAsset && compareEntries[i].name == pref) return i;
        for (int i = 0; i < (int)compareEntries.size(); ++i)
            if (i != exclude && compareEntries[i].hasAsset) return i;
        return -1;
    };
    if (activeA < 0 || activeA >= (int)compareEntries.size() || !compareEntries[activeA].hasAsset) activeA = pick("hybrid", -1);
    if (activeB < 0 || activeB >= (int)compareEntries.size() || !compareEntries[activeB].hasAsset || activeB == activeA)
        activeB = pick("wavelet", activeA);
    if (count > 0 && !assetLoaded) {
        // Do not switch the runtime here; init handles auto-load when no explicit --asset was supplied.
    }
    if (count > 0) status = fmt("Loaded %d comparison assets from %s", count, dir.c_str());
}

bool InteractiveEditor::loadCompareEntryIntoA(int idx) {
    if (idx < 0 || idx >= (int)compareEntries.size() || !compareEntries[idx].hasAsset) return false;
    auto& e = compareEntries[idx];
    if (!rt.loadAsset(e.asset)) return false;
    applyReferenceGrid(rt, e.asset);
    loadedAIdx = idx;
    activeA = idx;
    assetLoaded = true;
    selectedNode = -1;
    lockEnabled = false;
    lockLodNode = -1;
    dirty = true;
    status = fmt("A = %s | core %.1f KB (%.2fx grid) | surface rms %.5f max %.5f | normal %.2f deg | LODs %d",
                 e.name.c_str(), e.asset.meta.totalCompressedBytes / 1024.0, e.asset.meta.compressionRatioVsGrid,
                 e.asset.validation.surfaceRmsDisp, e.asset.validation.surfaceMaxDisp,
                 e.asset.validation.normalMeanDeg, e.asset.maxLods);
    return true;
}

bool InteractiveEditor::loadCompareEntryIntoB(int idx) {
    if (idx < 0 || idx >= (int)compareEntries.size() || !compareEntries[idx].hasAsset || !rtBReady) return false;
    auto& e = compareEntries[idx];
    if (!rtB.loadAsset(e.asset)) return false;
    applyReferenceGrid(rtB, e.asset);
    loadedBIdx = idx;
    activeB = idx;
    rtBLoaded = true;
    dirty = true;
    return true;
}

void InteractiveEditor::compressAllAlgorithms() {
    if (!compInit) { comp.init(ctx); compInit = true; }
    ensureCompareEntries();
    std::string dir = compareDirBuf;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    ccfg.inputPath = inputBuf;
    ccfg.preset = ccfg.preset.empty() ? "balanced" : ccfg.preset;
    int okCount = 0;
    double tAll = nowSeconds();
    for (int i = 0; i < (int)compareEntries.size(); ++i) {
        auto& e = compareEntries[i];
        CompressionConfig cfg = ccfg;
        cfg.algorithm = (CompressionAlgorithm)e.algId;
        cfg.outputPath = dir + "/" + e.name + ".sdfc";
        cfg.progressive = false;
        cfg.stopAfterLod = -1;
        cfg.embedReference = false;
        cfg.includeValidationSamples = true;
        if (cfg.validationSamples > 9000) cfg.validationSamples = 9000;
        CompressionOutput out;
        status = fmt("Compressing [%s] (%d/%zu)...", e.name.c_str(), i + 1, compareEntries.size());
        if (comp.compress(cfg, out, true)) {
            e.asset = out.asset;
            e.hasAsset = true;
            e.path = cfg.outputPath;
            e.liveRayMs = 0; e.liveTotalMs = 0; e.liveAvgLod = 0; e.liveHitRate = 0; e.liveAvgSteps = 0;
            okCount++;
        }
    }
    refreshCompareReference();
    int hybridIdx = -1, waveletIdx = -1;
    for (int i = 0; i < (int)compareEntries.size(); ++i) {
        if (compareEntries[i].name == "hybrid" && compareEntries[i].hasAsset) hybridIdx = i;
        if (compareEntries[i].name == "wavelet" && compareEntries[i].hasAsset) waveletIdx = i;
    }
    if (hybridIdx >= 0) loadCompareEntryIntoA(hybridIdx);
    if (waveletIdx >= 0 && waveletIdx != hybridIdx) loadCompareEntryIntoB(waveletIdx);
    rtBLoaded = loadedBIdx >= 0;
    dirty = true;
    status = fmt("Compressed %d/%zu algorithms in %.1fs into %s", okCount, compareEntries.size(), nowSeconds() - tAll, dir.c_str());
}

void InteractiveEditor::updateLiveForEntry(int idx, GpuRuntime& r) {
    if (idx < 0 || idx >= (int)compareEntries.size()) return;
    auto& e = compareEntries[idx];
    if (!e.hasAsset) return;
    const auto& st = r.stats();
    e.liveRayMs = st.raymarchMs;
    e.liveTotalMs = st.totalMs;
    e.liveHitRate = st.hitRate;
    e.liveAvgSteps = st.avgSteps;
    e.liveResidualAccess = st.avgResidualAccesses;
    std::vector<int> d; float avg = 0; int mn = 0, mx = 0;
    r.lodDistribution(d, avg, mn, mx);
    e.liveAvgLod = avg;
}

void InteractiveEditor::renderViewportAndUpload() {
    int w = 0, h = 0;
    glfwGetFramebufferSize(window, &w, &h);
    int ctrlW = std::min(460, std::max(360, w / 3));
    int renderW = std::max(64, (int)((w - ctrlW) * renderScale));
    int renderH = std::max(64, (int)(h * renderScale));
    renderW = std::min(renderW, 2048); renderH = std::min(renderH, 1280);
    rcfg.viewportHeight = (float)renderH;
    rt.renderFrame(renderW, renderH, cam, rcfg, 1.0f / 60.0f, 1);
    uploadViewportTexture(vtex, rt);
    if (activeA >= 0 && activeA < (int)compareEntries.size() && compareEntries[activeA].hasAsset)
        updateLiveForEntry(activeA, rt);
    bool wantB = compareViewMode != 0 && activeB >= 0 && activeB < (int)compareEntries.size() &&
                 activeB != activeA && compareEntries[activeB].hasAsset;
    if (wantB) {
        if (!rtBLoaded || loadedBIdx != activeB) loadCompareEntryIntoB(activeB);
        if (rtBLoaded && loadedBIdx == activeB) {
            rtB.renderFrame(renderW, renderH, cam, rcfg, 1.0f / 60.0f, 1);
            uploadViewportTexture(vtexB, rtB);
            updateLiveForEntry(activeB, rtB);
        }
    }
}

void InteractiveEditor::buildUI(int ctrlW) {
    ImGui::SetNextWindowPos(ImVec2(0, 0), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2((float)ctrlW, (float)windowH), ImGuiCond_Always);
    ImGui::Begin("SDF Compression — LOD Editor", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);
    ImGui::TextWrapped("Status: %s", status.c_str());
    ImGui::Separator();

    // ---------------- Real-time algorithm comparison ----------------
    if (ImGui::CollapsingHeader("Algorithm Comparison (real-time)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::InputText("Compare asset dir", compareDirBuf, sizeof(compareDirBuf));
        if (ImGui::Button("Compress all algorithms")) { compressAllAlgorithms(); }
        ImGui::SameLine();
        if (ImGui::Button("Run all & compare side-by-side")) { compressAllAlgorithms(); compareViewMode = 1; dirty = true; }
        if (ImGui::Button("Load assets from dir")) {
            loadCompareEntryAssetsFromDir();
            if (activeA >= 0) loadCompareEntryIntoA(activeA);
            if (activeB >= 0 && compareViewMode != 0) loadCompareEntryIntoB(activeB);
            dirty = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Render now")) dirty = true;
        ImGui::Combo("Compare view", &compareViewMode, "Single (A)\0Split A | B\0Wipe A <-> B\0");
        if (compareViewMode == 2) { if (ImGui::SliderFloat("Wipe position", &compareWipe, 0.0f, 1.0f, "%.2f")) dirty = true; }
        if (ImGui::Button("Swap A <-> B")) {
            int oldA = activeA, oldB = activeB;
            if (oldB >= 0 && oldB < (int)compareEntries.size() && compareEntries[oldB].hasAsset) loadCompareEntryIntoA(oldB);
            if (oldA >= 0 && oldA < (int)compareEntries.size() && compareEntries[oldA].hasAsset && compareViewMode != 0) loadCompareEntryIntoB(oldA);
            dirty = true;
        }
        if (compareViewMode != 0 && activeB >= 0 && activeB != activeA && activeB < (int)compareEntries.size() && compareEntries[activeB].hasAsset) {
            if (!rtBLoaded || loadedBIdx != activeB) loadCompareEntryIntoB(activeB);
        }
        bool anyLoaded = false;
        for (auto& e : compareEntries) anyLoaded = anyLoaded || e.hasAsset;
        if (!anyLoaded) {
            ImGui::TextDisabled("No comparison assets loaded. Run `sdfc compare` or click 'Compress all algorithms'.");
        } else if (ImGui::BeginTable("CompareTable", 11, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollX | ImGuiTableFlags_SizingFixedFit)) {
            ImGui::TableSetupColumn("Algorithm"); ImGui::TableSetupColumn("A"); ImGui::TableSetupColumn("B");
            ImGui::TableSetupColumn("Core KB"); ImGui::TableSetupColumn("x grid"); ImGui::TableSetupColumn("RMS");
            ImGui::TableSetupColumn("Max"); ImGui::TableSetupColumn("Norm deg"); ImGui::TableSetupColumn("IoU");
            ImGui::TableSetupColumn("Live ms"); ImGui::TableSetupColumn("Live LOD");
            ImGui::TableHeadersRow();
            for (int i = 0; i < (int)compareEntries.size(); ++i) {
                auto& e = compareEntries[i];
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                if (i == activeA) ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.4f, 1.0f), "%s", e.name.c_str());
                else if (i == activeB && compareViewMode != 0) ImGui::TextColored(ImVec4(0.4f, 0.7f, 1.0f, 1.0f), "%s", e.name.c_str());
                else ImGui::Text("%s", e.name.c_str());
                ImGui::TableSetColumnIndex(1);
                if (!e.hasAsset) ImGui::BeginDisabled();
                if (ImGui::SmallButton(fmt("A##cmpA%d", i).c_str())) { loadCompareEntryIntoA(i); }
                if (!e.hasAsset) ImGui::EndDisabled();
                ImGui::TableSetColumnIndex(2);
                if (!e.hasAsset) ImGui::BeginDisabled();
                if (ImGui::SmallButton(fmt("B##cmpB%d", i).c_str())) {
                    if (loadCompareEntryIntoB(i)) { if (compareViewMode == 0) compareViewMode = 1; dirty = true; }
                }
                if (!e.hasAsset) ImGui::EndDisabled();
                if (e.hasAsset) {
                    const auto& m = e.asset.meta;
                    const auto& v = e.asset.validation;
                    ImGui::TableSetColumnIndex(3); ImGui::Text("%.1f", m.totalCompressedBytes / 1024.0);
                    ImGui::TableSetColumnIndex(4); ImGui::Text("%.2fx", m.compressionRatioVsGrid);
                    ImGui::TableSetColumnIndex(5); ImGui::Text("%.5f", v.surfaceRmsDisp);
                    ImGui::TableSetColumnIndex(6); ImGui::Text("%.5f", v.surfaceMaxDisp);
                    ImGui::TableSetColumnIndex(7); ImGui::Text("%.2f", v.normalMeanDeg);
                    ImGui::TableSetColumnIndex(8); ImGui::Text("%.4f", v.occupancyIoU);
                    ImGui::TableSetColumnIndex(9); if (e.liveRayMs > 0.0) ImGui::Text("%.2f", e.liveRayMs); else ImGui::TextDisabled("-");
                    ImGui::TableSetColumnIndex(10); if (e.liveRayMs > 0.0) ImGui::Text("%.2f", e.liveAvgLod); else ImGui::TextDisabled("-");
                }
            }
            ImGui::EndTable();
        }
        if (activeA >= 0 && activeB >= 0 && activeA != activeB && compareViewMode != 0 &&
            activeA < (int)compareEntries.size() && activeB < (int)compareEntries.size()) {
            const auto& ea = compareEntries[activeA];
            const auto& eb = compareEntries[activeB];
            ImGui::Text("Live A (%s): %.2f ms | %.1f%% hits | %.1f steps | LOD %.2f", ea.name.c_str(), ea.liveRayMs, ea.liveHitRate * 100.0f, ea.liveAvgSteps, ea.liveAvgLod);
            ImGui::Text("Live B (%s): %.2f ms | %.1f%% hits | %.1f steps | LOD %.2f", eb.name.c_str(), eb.liveRayMs, eb.liveHitRate * 100.0f, eb.liveAvgSteps, eb.liveAvgLod);
            ImGui::Text("A: %.1f KB (%.2fx) rms %.5f | B: %.1f KB (%.2fx) rms %.5f", ea.asset.meta.totalCompressedBytes / 1024.0, ea.asset.meta.compressionRatioVsGrid, ea.asset.validation.surfaceRmsDisp,
                        eb.asset.meta.totalCompressedBytes / 1024.0, eb.asset.meta.compressionRatioVsGrid, eb.asset.validation.surfaceRmsDisp);
        }
        ImGui::TextDisabled("Pick A/B rows; split/wipe renders both runtimes every frame. Enable 'Continuous render' for real-time motion.");
    }


    // ---------------- Global LOD & Runtime controls ----------------
    if (ImGui::CollapsingHeader("Global LOD & Runtime", ImGuiTreeNodeFlags_DefaultOpen)) {
        int mode = (int)rcfg.lodMode;
        if (ImGui::Combo("LOD mode", &mode, "Auto screen-space\0Manual global\0Distance fallback\0")) { rcfg.lodMode = (LodMode)mode; dirty = true; }
        const auto& asset = rt.asset();
        auto availableLodMax = [](const CompressedAsset& a) {
            int count = std::max(a.maxLods, 1);
            int avail = a.meta.availableLods > 0 ? std::clamp(a.meta.availableLods, 1, count) : count;
            return std::max(avail - 1, 0);
        };
        int maxL = assetLoaded ? availableLodMax(asset) : 4;
        // In split/wipe comparison both runtimes share the LOD controls; let the slider range cover
        // whichever loaded algorithm exposes more LODs so neither viewport gets locked to the other's count.
        if (assetLoaded && compareViewMode != 0 && activeB >= 0 && activeB != activeA &&
            activeB < (int)compareEntries.size() && compareEntries[activeB].hasAsset) {
            maxL = std::max(maxL, availableLodMax(compareEntries[activeB].asset));
        }
        maxL = std::max(maxL, 0);
        // Keep slider values inside the current domain without jumping the other constraint slider.
        // When the domain grows (e.g. switching from a 1-LOD asset to a 5-LOD asset), restore the
        // full range if the user was already at the previous full range.
        if (lodSliderDomainMax != maxL) {
            if (lodSliderDomainMax < 0 || rcfg.maxLod >= lodSliderDomainMax) rcfg.maxLod = maxL;
            rcfg.minLod = std::clamp(rcfg.minLod, 0, maxL);
            rcfg.maxLod = std::clamp(rcfg.maxLod, rcfg.minLod, maxL);
            rcfg.manualLod = std::clamp(rcfg.manualLod, 0, maxL);
            lodSliderDomainMax = maxL;
        } else {
            rcfg.minLod = std::clamp(rcfg.minLod, 0, maxL);
            rcfg.maxLod = std::clamp(rcfg.maxLod, rcfg.minLod, maxL);
            rcfg.manualLod = std::clamp(rcfg.manualLod, 0, maxL);
        }
        bool noLodChoice = maxL <= 0;
        if (noLodChoice) ImGui::BeginDisabled();
        if (ImGui::SliderInt("Manual global LOD", &rcfg.manualLod, 0, maxL)) {
            rcfg.manualLod = std::clamp(rcfg.manualLod, 0, maxL);
            if (rcfg.lodMode != LodMode::Manual) rcfg.lodMode = LodMode::Manual;
            dirty = true;
        }
        if (ImGui::SliderInt("Min LOD", &rcfg.minLod, 0, maxL)) {
            rcfg.minLod = std::clamp(rcfg.minLod, 0, maxL);
            if (rcfg.minLod > rcfg.maxLod) rcfg.maxLod = rcfg.minLod; // push max instead of snapping back
            dirty = true;
        }
        if (ImGui::SliderInt("Max LOD", &rcfg.maxLod, 0, maxL)) {
            rcfg.maxLod = std::clamp(rcfg.maxLod, 0, maxL);
            if (rcfg.maxLod < rcfg.minLod) rcfg.minLod = rcfg.maxLod; // push min instead of snapping back
            dirty = true;
        }
        if (noLodChoice) ImGui::EndDisabled();
        if (noLodChoice && assetLoaded) ImGui::TextDisabled("Only LOD 0 is available for the loaded/compared assets.");
        lodAnimMaxLod = maxL;
        ImGui::SeparatorText("Continuous LOD interpolation (time)");
        if (ImGui::Checkbox("Linear LOD field interpolation##lodanim", &rcfg.useLodInterpolation)) {
            if (rcfg.useLodInterpolation) rcfg.lodTime = std::clamp(rcfg.lodTime, 0.0f, (float)std::max(maxL, 0));
            else lodAnimPlaying = false;
            dirty = true;
        }
        if (rcfg.useLodInterpolation) {
            float maxTime = (float)std::max(maxL, 0);
            rcfg.lodTime = std::clamp(rcfg.lodTime, 0.0f, maxTime);
            if (ImGui::Button(lodAnimPlaying ? "Pause LOD sweep##lodanim" : "Play L0 -> Ln##lodanim")) {
                lodAnimPlaying = !lodAnimPlaying;
                if (lodAnimPlaying && maxL > 0 && rcfg.lodTime >= maxTime) rcfg.lodTime = 0.0f;
                dirty = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Reset L0##lodanim")) { lodAnimPlaying = false; rcfg.lodTime = 0.0f; dirty = true; }
            ImGui::SameLine();
            if (ImGui::Button("Finest Ln##lodanim")) { lodAnimPlaying = false; rcfg.lodTime = maxTime; dirty = true; }
            if (maxL > 0) {
                if (ImGui::SliderFloat("LOD time (s)##lodanim", &rcfg.lodTime, 0.0f, maxTime, "%.2f s")) dirty = true;
                int lodA = std::clamp((int)std::floor(rcfg.lodTime), 0, maxL);
                int lodB = std::min(lodA + 1, maxL);
                float alpha = (lodA < maxL) ? std::clamp(rcfg.lodTime - (float)lodA, 0.0f, 1.0f) : 0.0f;
                if (lodA >= maxL) ImGui::Text("t = %.2f s -> LOD %d (finest)", rcfg.lodTime, lodA);
                else ImGui::Text("t = %.2f s -> LOD %d -> LOD %d (alpha %.2f)", rcfg.lodTime, lodA, lodB, alpha);
                ImGui::TextDisabled("1 s per transition: L0->L1 in [0,1), L1->L2 in [1,2), ..., Ln-1->Ln. Field values blend linearly.");
            } else {
                ImGui::TextDisabled("Single LOD: 0 s interpolation duration (static LOD 0 field).");
            }
            ImGui::TextDisabled("Overrides auto/manual selection while enabled; both A/B runtimes share the timeline.");
        } else if (lodAnimPlaying) {
            lodAnimPlaying = false;
        }
        if (ImGui::SliderFloat("Target screen-space error (px)", &rcfg.targetPixelError, 0.1f, 8.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Hysteresis strength", &rcfg.hysteresisStrength, 0.0f, 0.8f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Distance falloff", &rcfg.distanceLodFalloff, 0.1f, 8.0f, "%.2f")) dirty = true;
        if (ImGui::Checkbox("Orthographic camera", &rcfg.useOrtho)) dirty = true;
        if (rcfg.useOrtho && ImGui::SliderFloat("Ortho height", &rcfg.orthoHeight, 0.3f, 4.0f)) dirty = true;
        if (ImGui::SliderFloat("Transition duration (s)", &rcfg.transitionDuration, 0.0f, 1.0f, "%.2f")) dirty = true;
        bool transSafe = assetLoaded && (asset.transitionSafe || asset.meta.transitionSafe);
        if (!transSafe) ImGui::BeginDisabled();
        if (ImGui::Checkbox("Use LOD transitions (validated)", &rcfg.useTransitions)) dirty = true;
        if (!transSafe) ImGui::EndDisabled();
        if (assetLoaded && !transSafe) ImGui::TextDisabled("Transitions disabled: validation marked blending unsafe");
        if (ImGui::Checkbox("Symmetry folding in runtime", &rcfg.symmetryEnabled)) dirty = true;
        ImGui::Separator();
        ImGui::Text("Evaluation LOD (per operation)");
        ImGui::Combo("Operation", &selectedOp, kOperationNames, 7);
        EvalQualityConfig* eq = nullptr;
        switch (selectedOp) {
            case 0: eq = &rcfg.operations.primary; break;
            case 1: eq = &rcfg.operations.secondary; break;
            case 2: eq = &rcfg.operations.reflection; break;
            case 3: eq = &rcfg.operations.refraction; break;
            case 4: eq = &rcfg.operations.shadow; break;
            case 5: eq = &rcfg.operations.collision; break;
            default: eq = &rcfg.operations.physics; break;
        }
        if (eq) {
            if (ImGui::SliderInt("Residual terms", &eq->residualTerms, 0, 2, eq->residualTerms == 0 ? "const" : (eq->residualTerms == 1 ? "linear" : "quadratic"))) dirty = true;
            if (ImGui::Checkbox("Reduced precision (half residual decode)", &eq->reducedPrecision)) dirty = true;
            if (ImGui::SliderInt("Max steps", &eq->maxSteps, 8, 384)) dirty = true;
            if (ImGui::SliderFloat("Step scale", &eq->stepScale, 0.15f, 1.0f, "%.2f")) dirty = true;
            if (ImGui::SliderFloat("Hit epsilon", &eq->epsilon, 0.00002f, 0.002f, "%.5f", ImGuiSliderFlags_Logarithmic)) dirty = true;
            if (ImGui::SliderInt("Sampling effort (0..3)", &eq->samplingEffort, 0, 3)) dirty = true;
            if (ImGui::Checkbox("Conservative fallback near uncertain hits", &eq->conservativeFallback)) dirty = true;
            ImGui::TextDisabled("effort>=2: shadows, >=3: reflection bounce");
            if (ImGui::SliderInt("Max primitive eval (cull budget)", &eq->maxPrimitiveEval, 1, 64)) dirty = true;
        }
        ImGui::Separator();
        ImGui::Text("Camera");
        if (ImGui::SliderFloat("Yaw", &orbitYaw, -180, 180, "%.1f deg")) { updateCameraFromOrbit(); dirty = true; }
        if (ImGui::SliderFloat("Pitch", &orbitPitch, -85, 85, "%.1f deg")) { updateCameraFromOrbit(); dirty = true; }
        if (ImGui::SliderFloat("Distance", &orbitDist, 0.6f, 5.0f, "%.2f")) { updateCameraFromOrbit(); dirty = true; }
        if (ImGui::SliderFloat("FOV", &cam.fovDeg, 20, 100, "%.0f deg")) dirty = true;
        if (ImGui::SliderFloat("Orbit target X", &orbitTarget.x, -0.7f, 0.7f, "%.2f")) { updateCameraFromOrbit(); dirty = true; }
        if (ImGui::SliderFloat("Orbit target Y", &orbitTarget.y, -0.7f, 0.7f, "%.2f")) { updateCameraFromOrbit(); dirty = true; }
        if (ImGui::SliderFloat("Orbit target Z", &orbitTarget.z, -0.7f, 0.7f, "%.2f")) { updateCameraFromOrbit(); dirty = true; }
    }

    // ---------------- Photosphere & Material Lab: Environment ----------------
    if (ImGui::CollapsingHeader("Environment / Photosphere", ImGuiTreeNodeFlags_DefaultOpen)) {
        RenderLabConfig& r = rcfg.render;
        if (ImGui::Checkbox("Environment enabled##env", &r.environmentEnabled)) dirty = true;
        if (ImGui::Combo("Background mode##env", &r.backgroundMode, "Photosphere\0Deep Space\0Simple Gradient\0Solid Background\0")) dirty = true;
        if (ImGui::Checkbox("Photosphere enabled##env", &r.photosphereEnabled)) dirty = true;
        ImGui::SeparatorText("Interstellar background");
        if (colorEdit3Vec("Deep base colour##env", r.skyBaseColor)) dirty = true;
        if (ImGui::SliderFloat("Nebula intensity##env", &r.nebulaIntensity, 0.0f, 2.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Nebula scale##env", &r.nebulaScale, 0.3f, 8.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Nebula contrast##env", &r.nebulaContrast, 0.2f, 3.0f, "%.2f")) dirty = true;
        if (colorEdit3Vec("Nebula colour A##env", r.nebulaColorA)) dirty = true;
        if (colorEdit3Vec("Nebula colour B##env", r.nebulaColorB)) dirty = true;
        if (colorEdit3Vec("Deep gradient colour##env", r.skyDeepColor)) dirty = true;
        if (ImGui::SliderFloat("Dust density##env", &r.dustDensity, 0.0f, 1.5f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Star density##env", &r.starDensity, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Star brightness##env", &r.starBrightness, 0.0f, 4.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Star size variation##env", &r.starSizeVariation, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (colorEdit3Vec("Solid background colour##env", r.solidColor)) dirty = true;
        ImGui::SeparatorText("Photosphere");
        float starDeg = degrees(r.starAngularRadius);
        if (ImGui::SliderFloat("Star angular radius (deg)##env", &starDeg, 2.0f, 65.0f, "%.1f")) { r.starAngularRadius = radians(starDeg); dirty = true; }
        if (ImGui::SliderFloat("Star direction X##env", &r.starDirection.x, -1.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Star direction Y##env", &r.starDirection.y, -1.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Star direction Z##env", &r.starDirection.z, -1.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Photosphere intensity##env", &r.photosphereIntensity, 0.1f, 6.0f, "%.2f")) dirty = true;
        if (colorEdit3Vec("Photosphere tint / temperature##env", r.photosphereTint)) dirty = true;
        if (ImGui::SliderFloat("Limb darkening strength##env", &r.limbDarkening, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Granulation scale##env", &r.granulationScale, 2.0f, 40.0f, "%.1f")) dirty = true;
        if (ImGui::SliderFloat("Granulation intensity##env", &r.granulationIntensity, 0.0f, 2.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Surface detail contrast##env", &r.surfaceDetailContrast, 0.0f, 3.0f, "%.2f")) dirty = true;
        ImGui::SeparatorText("Corona and prominences");
        if (ImGui::SliderFloat("Corona intensity##env", &r.coronaIntensity, 0.0f, 3.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Corona size##env", &r.coronaSize, 0.25f, 3.0f, "%.2f")) dirty = true;
        if (colorEdit3Vec("Corona colour##env", r.coronaColor)) dirty = true;
        if (ImGui::SliderFloat("Prominence intensity##env", &r.prominenceIntensity, 0.0f, 2.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Prominence detail scale##env", &r.prominenceDetailScale, 1.0f, 15.0f, "%.2f")) dirty = true;
        ImGui::SeparatorText("Post-processing");
        if (ImGui::SliderFloat("Exposure##env", &r.exposure, 0.2f, 4.0f, "%.2f", ImGuiSliderFlags_Logarithmic)) dirty = true;
        if (ImGui::Combo("Tone mapping##env", &r.toneMapMode, "ACES\0Reinhard\0Filmic\0")) dirty = true;
        if (ImGui::SliderFloat("Background exposure##env", &r.backgroundExposure, 0.1f, 4.0f, "%.2f", ImGuiSliderFlags_Logarithmic)) dirty = true;
        if (ImGui::SliderFloat("Background intensity##env", &r.backgroundIntensity, 0.0f, 3.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Overall environment brightness##env", &r.environmentBrightness, 0.0f, 3.0f, "%.2f")) dirty = true;
        if (ImGui::Button("Reset environment to defaults##env")) { resetEnvironmentDefaults(r); dirty = true; }
    }

    // ---------------- Photosphere & Material Lab: Material Library ----------------
    if (ImGui::CollapsingHeader("Material Library", ImGuiTreeNodeFlags_DefaultOpen)) {
        RenderLabConfig& r = rcfg.render;
        ImGui::Combo("Edit material layer##mat", &materialEditLayer, "Primary material\0Secondary material\0");
        MaterialParams& m = (materialEditLayer == 0) ? r.primaryMaterial : r.secondaryMaterial;
        int matId = std::clamp(m.presetId, 0, kMaterialPresetCount - 1);
        if (ImGui::Combo("Material preset##mat", &matId, kMaterialCombo, kMaterialPresetCount)) {
            m = materialPreset(matId);
            dirty = true;
        }
        ImGui::TextWrapped("%s (%s layer)", materialPresetDescription(matId), materialEditLayer == 0 ? "primary" : "secondary");
        ImGui::SeparatorText("Editable physical parameters");
        if (colorEdit3Vec("Base colour / albedo##mat", m.albedo)) dirty = true;
        if (ImGui::SliderFloat("Roughness##mat", &m.roughness, 0.02f, 1.0f, "%.3f")) dirty = true;
        if (ImGui::SliderFloat("Metallic##mat", &m.metallic, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Specular reflectance##mat", &m.specular, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Index of refraction (IOR)##mat", &m.ior, 1.0f, 2.5f, "%.3f")) dirty = true;
        if (ImGui::SliderFloat("Transmission##mat", &m.transmission, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (colorEdit3Vec("Absorption colour / tint##mat", m.absorptionColor)) dirty = true;
        if (ImGui::SliderFloat("Absorption strength##mat", &m.absorptionStrength, 0.0f, 4.0f, "%.2f")) dirty = true;
        ImGui::SeparatorText("Procedural detail");
        if (ImGui::SliderFloat("Normal detail strength##mat", &m.normalDetailStrength, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Detail scale##mat", &m.detailScale, 0.5f, 30.0f, "%.2f", ImGuiSliderFlags_Logarithmic)) dirty = true;
        if (ImGui::SliderFloat("Detail intensity##mat", &m.detailIntensity, 0.0f, 2.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Emission##mat", &m.emission, 0.0f, 5.0f, "%.2f")) dirty = true;
        if (colorEdit3Vec("Emission colour##mat", m.emissionColor)) dirty = true;
        if (ImGui::SliderFloat("Clearcoat##mat", &m.clearcoat, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Clearcoat roughness##mat", &m.clearcoatRoughness, 0.02f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Anisotropy##mat", &m.anisotropy, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Subsurface scattering##mat", &m.subsurface, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::Button("Reset material to preset##mat")) { m = materialPreset(m.presetId); dirty = true; }
        if (m.transmission > 0.01)
            ImGui::TextDisabled("Transmissive materials use Rendering Quality -> Refraction steps (0-8) and Reflection steps (0-32) for multi-bounce paths.");
        ImGui::TextDisabled("Changing materials never recompresses or reloads the asset.");
    }

    // ---------------- Photosphere & Material Lab: Material Mixer ----------------
    if (ImGui::CollapsingHeader("Material Mixer", ImGuiTreeNodeFlags_DefaultOpen)) {
        RenderLabConfig& r = rcfg.render;
        if (ImGui::Checkbox("Enable two-layer mixer##mix", &r.mixEnabled)) dirty = true;
        int primId = std::clamp(r.primaryMaterial.presetId, 0, kMaterialPresetCount - 1);
        if (ImGui::Combo("Primary material##mix", &primId, kMaterialCombo, kMaterialPresetCount)) {
            r.primaryMaterial = materialPreset(primId);
            dirty = true;
        }
        int secId = std::clamp(r.secondaryMaterial.presetId, 0, kMaterialPresetCount - 1);
        if (ImGui::Combo("Secondary material##mix", &secId, kMaterialCombo, kMaterialPresetCount)) {
            r.secondaryMaterial = materialPreset(secId);
            dirty = true;
        }
        ImGui::TextDisabled("Secondary: %s", materialPresetDescription(r.secondaryMaterial.presetId));
        if (ImGui::SliderFloat("Blend weight (secondary fraction)##mix", &r.blendWeight, 0.0f, 1.0f, "%.2f")) {
            if (r.blendWeight > 0.0f) r.mixEnabled = true;
            dirty = true;
        }
        if (ImGui::Combo("Blend mode##mix", &r.blendMode, "Uniform\0Height-based\0Slope-based\0Curvature-based\0Procedural noise\0")) dirty = true;
        if (ImGui::SliderFloat("Blend transition width##mix", &r.blendTransitionWidth, 0.005f, 0.6f, "%.3f")) dirty = true;
        if (ImGui::SliderFloat("Mask scale##mix", &r.maskScale, 0.2f, 12.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Mask contrast##mix", &r.maskContrast, 0.2f, 4.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Mask threshold##mix", &r.maskThreshold, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("World-height threshold##mix", &r.heightThreshold, -1.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Slope threshold##mix", &r.slopeThreshold, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Noise seed##mix", &r.noiseSeed, 0.0f, 100.0f, "%.1f")) dirty = true;
        if (ImGui::Button("Reset mixer##mix")) { resetMixerDefaults(r); dirty = true; }
    }

    // ---------------- Photosphere & Material Lab: Lighting ----------------
    if (ImGui::CollapsingHeader("Lighting", ImGuiTreeNodeFlags_DefaultOpen)) {
        RenderLabConfig& r = rcfg.render;
        if (ImGui::SliderFloat("Key light direction X##light", &r.lightDirection.x, -1.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Key light direction Y##light", &r.lightDirection.y, -1.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Key light direction Z##light", &r.lightDirection.z, -1.0f, 1.0f, "%.2f")) dirty = true;
        if (colorEdit3Vec("Key light colour##light", r.lightColor)) dirty = true;
        if (ImGui::SliderFloat("Key light intensity##light", &r.lightIntensity, 0.0f, 8.0f, "%.2f")) dirty = true;
        if (ImGui::SliderFloat("Shadow contribution##light", &r.shadowStrength, 0.0f, 1.0f, "%.2f")) dirty = true;
        if (ImGui::Checkbox("Enable shadow rays##light", &r.shadowEnabled)) dirty = true;
        if (colorEdit3Vec("Ambient colour##light", r.ambientColor)) dirty = true;
        if (ImGui::SliderFloat("Ambient environment contribution##light", &r.ambientContribution, 0.0f, 2.0f, "%.2f")) dirty = true;
        if (ImGui::Button("Reset lighting##light")) { resetLightingDefaults(r); dirty = true; }
    }

    // ---------------- Photosphere & Material Lab: Rendering Quality ----------------
    if (ImGui::CollapsingHeader("Rendering Quality", ImGuiTreeNodeFlags_DefaultOpen)) {
        RenderLabConfig& r = rcfg.render;
        if (ImGui::Checkbox("Material shading enabled##qual", &r.materialsEnabled)) dirty = true;
        if (ImGui::SliderInt("Material-detail quality##qual", &r.detailQuality, 0, 2, "level %d")) dirty = true;
        if (ImGui::SliderInt("Reflection quality##qual", &r.reflectionQuality, 0, 2, "level %d")) dirty = true;
        if (ImGui::SliderInt("Refraction / transmission quality##qual", &r.transmissionQuality, 0, 2, "level %d")) dirty = true;
        if (ImGui::SliderInt("Refraction steps (0 off, 1 single, 2-8 multi)##qual", &r.refractionSteps, 0, kMaxRefractionSteps, "%d")) dirty = true;
        if (ImGui::SliderInt("Reflection steps (0 env only, 1-32 bounces)##qual", &r.reflectionSteps, 0, kMaxReflectionSteps, "%d")) dirty = true;
        if (ImGui::SliderInt("Maximum secondary-ray steps##qual", &r.maxSecondarySteps, 4, 128)) dirty = true;
        if (ImGui::Checkbox("Procedural detail enabled##qual", &r.proceduralDetail)) dirty = true;
        if (ImGui::Checkbox("Reflection enabled##qual", &r.reflectionEnabled)) dirty = true;
        if (ImGui::Checkbox("Transmission enabled##qual", &r.transmissionEnabled)) dirty = true;
        ImGui::TextDisabled("Quality 0 = off. Transmission Q1 = single-step preview; Q2 uses refraction steps. Reflection Q1 = sky approximation; Q2 traces reflection steps so surfaces can reflect themselves.");
        const auto& st = rt.stats();
        ImGui::Text("Reflection rays %u (%u steps) | transmission rays %u (%u steps, %u fallbacks, %u TIR bounces)",
                    st.reflectionRays, st.reflectionSteps, st.transmissionRays, st.transmissionSteps, st.transmissionFallbacks, st.transmissionBounces);
        ImGui::Text("Shadow rays %u (%u steps) | blended pixels %u | material shaded %u",
                    st.shadowRays, st.shadowSteps, st.blendedPixels, st.materialShaded);
    }

    // ---------------- Compression controls ----------------
    if (ImGui::CollapsingHeader("Compression", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::InputText("Input OBJ", inputBuf, sizeof(inputBuf));
        ImGui::InputText("Asset file", assetBuf, sizeof(assetBuf));
        ImGui::InputText("Output asset", outputBuf, sizeof(outputBuf));
        int algIdx = std::clamp((int)ccfg.algorithm, 0, (int)CompressionAlgorithm::Count - 1);
        if (ImGui::Combo("Algorithm", &algIdx, "hybrid\0analytical\0none (uncompressed)\0uniform16\0narrowband\0wavelet\0deflate16\0recursive (parent-predicted)\0self_optimizing (function discovery)\0symbol (JPEG-inspired dictionary)\0predictive\0block_transform\0gpu_texture (BC4)\0lifting_wavelet\0tensor_train\0adaptive (multi-codec)\0neural_evolutionary (neural-guided evolutionary)\0neural_lod_mimic (per-LOD neural mimic distillation)\0neural_lod_mimic_normal (per-LOD neural mimic + normal)\0neural_lod_mimic_lipschitz (per-LOD neural mimic + normal + Lipschitz)\0neural_lod_mimic_lipschitz_interp (interpolation-aware Lipschitz NLM)\0neural_evolutionary_lod_mimic (neural evolutionary hierarchy + all NLM techniques)\0neural_evolutionary_mixed_lod_mimic (neural evolutionary hierarchy + mixed-shape NLM root + all NLM techniques)\0neural_evolutionary_skeleton_lod_mimic (neural evolutionary hierarchy + rabbit-skeleton shapes + all NLM techniques)\0")) {
            ccfg.algorithm = (CompressionAlgorithm)algIdx;
            if (algIdx >= 16) ccfg.neuralModelPath = neuralModelBuf;
            dirty = true;
        }
        ImGui::TextWrapped("%s", algorithmDescription(ccfg.algorithm));
        if (ccfg.algorithm == CompressionAlgorithm::NarrowBand) {
            ImGui::SliderFloat("Narrow-band width", &ccfg.narrowBandWidth, 0.02f, 0.30f, "%.3f");
            ImGui::SliderInt("Narrow-band brick size", &ccfg.narrowBandBlock, 4, 16);
        }
        if (ccfg.algorithm == CompressionAlgorithm::Wavelet) {
            ImGui::SliderFloat("Wavelet detail threshold", &ccfg.waveletThreshold, 0.0005f, 0.02f, "%.5f", ImGuiSliderFlags_Logarithmic);
        }
        int presetIdx = 1;
        if (ccfg.preset == "extreme") presetIdx = 0;
        else if (ccfg.preset == "balanced") presetIdx = 1;
        else if (ccfg.preset == "high") presetIdx = 2;
        else if (ccfg.preset == "reference") presetIdx = 3;
        if (ImGui::Combo("Preset", &presetIdx, "Extreme\0Balanced\0High quality\0Reference\0")) {
            CompressionAlgorithm keepAlg = ccfg.algorithm;
            ccfg = presetConfig(presetIdx == 0 ? "extreme" : presetIdx == 1 ? "balanced" : presetIdx == 2 ? "high" : "reference");
            ccfg.algorithm = keepAlg;
            std::snprintf(outputBuf, sizeof(outputBuf), "%s", ccfg.outputPath.c_str());
            dirty = true;
        }
        ImGui::SliderInt("Max primitives", &ccfg.maxPrimitives, 1, 32);
        ImGui::SliderInt("Max LODs", &ccfg.maxLods, 1, 8);
        if (ImGui::SliderInt("Max octree depth", &ccfg.maxOctreeDepth, 1, 8)) {
            ccfg.selfOptMaxDepth = ccfg.maxOctreeDepth;
            ccfg.symbolMaxDepth = ccfg.maxOctreeDepth;
            ccfg.adaptiveMaxDepth = std::min(ccfg.maxOctreeDepth, 8);
        }
        if (ImGui::SliderFloat("Geometric error target", &ccfg.refinementErrorTarget, 0.0002f, 0.02f, "%.4f", ImGuiSliderFlags_Logarithmic)) {
            ccfg.recursiveErrorTarget = ccfg.refinementErrorTarget;
            ccfg.selfOptErrorTarget = ccfg.refinementErrorTarget;
            ccfg.symbolErrorTarget = ccfg.refinementErrorTarget;
            ccfg.adaptiveErrorTarget = ccfg.refinementErrorTarget;
        }
        if (ccfg.algorithm == CompressionAlgorithm::Recursive) {
            ImGui::SeparatorText("Recursive parent-predicted controls");
            ImGui::SliderInt("Residual coefficient budget", &ccfg.recursiveMaxCoeffs, 1, 27);
            ImGui::SliderInt("Spectral coefficient budget", &ccfg.recursiveSpectralBudget, 0, 27);
            ImGui::SliderFloat("Parent prediction strength", &ccfg.recursivePredictionStrength, 0.0f, 1.0f, "%.2f");
            ImGui::SliderFloat("Subdivision threshold (x target)", &ccfg.recursiveSubdivisionThreshold, 0.25f, 2.5f, "%.2f");
            ImGui::SliderFloat("Blend band delta (local)", &ccfg.recursiveBlendDelta, 0.005f, 0.25f, "%.3f");
            int qIdx = ccfg.recursiveQuantBits == 8 ? 0 : (ccfg.recursiveQuantBits == 32 ? 2 : 1);
            if (ImGui::Combo("Quantization precision", &qIdx, "8-bit signed fixed-point\0" "16-bit signed fixed-point\0" "32-bit float\0")) {
                ccfg.recursiveQuantBits = qIdx == 0 ? 8 : (qIdx == 2 ? 32 : 16);
            }
            float recMemMB = (float)ccfg.recursiveMemoryBudgetBytes / (1024.0f * 1024.0f);
            if (ImGui::SliderFloat("Recursive memory budget (MB)", &recMemMB, 0.1f, 64.0f, "%.2f", ImGuiSliderFlags_Logarithmic))
                ccfg.recursiveMemoryBudgetBytes = (int64_t)(recMemMB * 1024.0 * 1024.0);
            ImGui::Checkbox("Enable linear basis", &ccfg.recursiveEnableLinear);
            ImGui::Checkbox("Enable quadratic basis", &ccfg.recursiveEnableQuadratic);
            ImGui::Checkbox("Enable local spectral basis", &ccfg.recursiveEnableSpectral);
            ImGui::Checkbox("Enable analytical root candidate", &ccfg.recursiveEnableAnalytical);
            ImGui::Checkbox("Enable conservative classification", &ccfg.recursiveEnableClassification);
        }
        if (ccfg.algorithm == CompressionAlgorithm::SelfOptimizing) {
            ImGui::SeparatorText("Self-optimizing function discovery & optimization");
            ImGui::SliderInt("Max hierarchy depth", &ccfg.selfOptMaxDepth, 1, 8);
            ImGui::SliderInt("Max node count", &ccfg.selfOptMaxNodes, 64, 120000);
            ImGui::SliderInt("Max candidates per region", &ccfg.selfOptMaxCandidatesPerRegion, 4, 32);
            ImGui::SliderInt("Max local primitives", &ccfg.selfOptMaxPrimitives, 0, 9);
            ImGui::SliderInt("Polynomial order", &ccfg.selfOptPolynomialOrder, 1, 2);
            ImGui::SliderInt("Spectral coefficient budget", &ccfg.selfOptSpectralBudget, 0, 16);
            ImGui::SliderInt("Wavelet coefficient budget", &ccfg.selfOptWaveletBudget, 0, 8);
            ImGui::SliderInt("Fitting iterations", &ccfg.selfOptFittingIterations, 1, 8);
            ImGui::SliderInt("Candidate evaluation budget", &ccfg.selfOptCandidateEvalBudget, 1000, 500000);
            ImGui::SliderInt("Primitive fitting max depth", &ccfg.selfOptPrimitiveMaxDepth, 0, 6);
            float soMemMB = (float)ccfg.selfOptMemoryBudgetBytes / (1024.0f * 1024.0f);
            if (ImGui::SliderFloat("Self-opt memory budget (MB)", &soMemMB, 0.05f, 32.0f, "%.2f", ImGuiSliderFlags_Logarithmic))
                ccfg.selfOptMemoryBudgetBytes = (int64_t)(soMemMB * 1024.0f * 1024.0f);
            ImGui::SliderFloat("Max GPU path eval cost", &ccfg.selfOptEvalCostBudget, 4.0f, 1024.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Optimization time budget (s)", &ccfg.selfOptTimeBudgetSec, 1.0f, 120.0f, "%.1f");
            ImGui::SliderFloat("Candidate fit time budget (s)", &ccfg.selfOptFitTimeBudgetSec, 0.5f, 90.0f, "%.1f");
            ImGui::SliderFloat("Symmetry/repetition tolerance", &ccfg.selfOptSymmetryTolerance, 0.001f, 0.1f, "%.4f", ImGuiSliderFlags_Logarithmic);
            int soQ = ccfg.selfOptQuantBits == 8 ? 0 : (ccfg.selfOptQuantBits == 32 ? 2 : 1);
            if (ImGui::Combo("Self-opt quantization", &soQ, "8-bit\0" "16-bit\0" "32-bit float\0"))
                ccfg.selfOptQuantBits = soQ == 0 ? 8 : (soQ == 2 ? 32 : 16);
            ImGui::SliderFloat("Self-opt blend band delta", &ccfg.selfOptBlendDelta, 0.005f, 0.25f, "%.3f");
            ImGui::Checkbox("Parent-predicted residuals", &ccfg.selfOptParentPrediction);
            ImGui::Checkbox("Boundary continuity constraints", &ccfg.selfOptBoundaryConstraints);
            ImGui::Checkbox("Shared representation detection", &ccfg.selfOptSharedRepresentation);
            ImGui::Checkbox("Global hierarchy optimization", &ccfg.selfOptGlobalOptimization);
            ImGui::Checkbox("Conservative classification", &ccfg.selfOptEnableClassification);
            ImGui::Checkbox("Enable primitives", &ccfg.selfOptEnablePrimitives);
            ImGui::SameLine(); ImGui::Checkbox("Linear", &ccfg.selfOptEnableLinear);
            ImGui::SameLine(); ImGui::Checkbox("Quadratic", &ccfg.selfOptEnableQuadratic);
            ImGui::Checkbox("Local spectral", &ccfg.selfOptEnableSpectral);
            ImGui::SameLine(); ImGui::Checkbox("Wavelet/trilinear", &ccfg.selfOptEnableWavelet);
            ImGui::Checkbox("Composed analytical", &ccfg.selfOptEnableComposed);
            ImGui::SameLine(); ImGui::Checkbox("Root expression", &ccfg.selfOptEnableExpression);
            int paretoIdx = 0;
            if (ccfg.selfOptParetoSelection == "accuracy") paretoIdx = 1;
            else if (ccfg.selfOptParetoSelection == "size") paretoIdx = 2;
            else if (ccfg.selfOptParetoSelection == "speed") paretoIdx = 3;
            else if (ccfg.selfOptParetoSelection == "memory") paretoIdx = 4;
            if (ImGui::Combo("Pareto selection", &paretoIdx, "balanced\0accuracy\0size\0speed\0memory\0"))
                ccfg.selfOptParetoSelection = paretoIdx == 1 ? "accuracy" : paretoIdx == 2 ? "size" : paretoIdx == 3 ? "speed" : paretoIdx == 4 ? "memory" : "balanced";
            ImGui::Text("Objective weights (J = e*E + s*S + c*C + m*M + b*B)");
            ImGui::SliderFloat("Error weight", &ccfg.selfOptWeightError, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Storage weight", &ccfg.selfOptWeightStorage, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Evaluation weight", &ccfg.selfOptWeightEval, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Memory weight", &ccfg.selfOptWeightMemory, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Boundary weight", &ccfg.selfOptWeightBoundary, 0.0f, 5.0f, "%.2f");
        }
        if (ccfg.algorithm == CompressionAlgorithm::Symbol) {
            ImGui::SeparatorText("Symbol dictionary (JPEG-inspired) controls");
            ImGui::SliderInt("Max dictionary symbols", &ccfg.symbolMaxSymbols, 0, 128);
            ImGui::SliderInt("Max training patches", &ccfg.symbolMaxPatches, 32, 1600);
            ImGui::SliderInt("Patch min depth", &ccfg.symbolPatchMinDepth, 1, 5);
            ImGui::SliderInt("Patch max depth", &ccfg.symbolPatchMaxDepth, 1, 6);
            ImGui::SliderInt("Discovery iterations", &ccfg.symbolDiscoveryIters, 1, 16);
            ImGui::SliderInt("Dictionary shortlist", &ccfg.symbolShortlist, 1, 16);
            ImGui::SliderInt("Max coefficients/symbol", &ccfg.symbolMaxCoeffs, 1, 27);
            ImGui::SliderInt("Max residual terms", &ccfg.symbolMaxResidualTerms, 0, 64);
            ImGui::SliderInt("Max residual layers", &ccfg.symbolMaxResidualLayers, 0, 3);
            ImGui::SliderInt("Max hierarchy depth", &ccfg.symbolMaxDepth, 1, 8);
            ImGui::SliderInt("Max nodes", &ccfg.symbolMaxNodes, 64, 120000);
            int syQ = ccfg.symbolQuantBits == 8 ? 0 : (ccfg.symbolQuantBits == 32 ? 2 : 1);
            if (ImGui::Combo("Symbol quantization", &syQ, "8-bit\0" "16-bit\0" "32-bit float\0"))
                ccfg.symbolQuantBits = syQ == 0 ? 8 : (syQ == 2 ? 32 : 16);
            float syMemMB = (float)ccfg.symbolMemoryBudgetBytes / (1024.0f * 1024.0f);
            if (ImGui::SliderFloat("Symbol memory budget (MB)", &syMemMB, 0.02f, 32.0f, "%.2f", ImGuiSliderFlags_Logarithmic))
                ccfg.symbolMemoryBudgetBytes = (int64_t)(syMemMB * 1024.0f * 1024.0f);
            ImGui::SliderFloat("Normal error target (deg)", &ccfg.symbolNormalErrorTarget, 5.0f, 60.0f, "%.1f");
            ImGui::SliderFloat("Max GPU path eval cost", &ccfg.symbolEvalCostBudget, 4.0f, 1024.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Dictionary optimize time (s)", &ccfg.symbolOptimizationTimeSec, 1.0f, 90.0f, "%.1f");
            ImGui::SliderFloat("Symbol fit time (s)", &ccfg.symbolFitTimeSec, 1.0f, 90.0f, "%.1f");
            ImGui::SliderFloat("Symbol blend band delta", &ccfg.symbolBlendDelta, 0.005f, 0.25f, "%.3f");
            ImGui::SliderFloat("Symbol merge tolerance (normalized)", &ccfg.symbolMergeTolerance, 0.005f, 0.5f, "%.3f");
            int entIdx = (ccfg.symbolEntropyMode == "raw") ? 0 : 1;
            if (ImGui::Combo("Disk entropy coding", &entIdx, "raw\0zlib\0"))
                ccfg.symbolEntropyMode = entIdx == 0 ? "raw" : "zlib";
            ImGui::Checkbox("Global dictionary optimization", &ccfg.symbolGlobalOptimization);
            ImGui::SameLine(); ImGui::Checkbox("Conservative classification", &ccfg.symbolEnableClassification);
            ImGui::Checkbox("Block symbol family", &ccfg.symbolEnableBlockFamily);
            ImGui::SameLine(); ImGui::Checkbox("Cosine symbol family", &ccfg.symbolEnableCosineFamily);
            ImGui::Checkbox("Progressive residual layers", &ccfg.symbolEnableResiduals);
            ImGui::SameLine(); ImGui::Checkbox("Local block fallback", &ccfg.symbolEnableFallbackBlock);
            ImGui::SameLine(); ImGui::Checkbox("Polynomial fallback", &ccfg.symbolEnableFallbackPoly);
            int syPar = 0;
            if (ccfg.symbolParetoSelection == "accuracy") syPar = 1;
            else if (ccfg.symbolParetoSelection == "size") syPar = 2;
            else if (ccfg.symbolParetoSelection == "speed") syPar = 3;
            else if (ccfg.symbolParetoSelection == "memory") syPar = 4;
            if (ImGui::Combo("Objective preset", &syPar, "balanced\0accuracy\0size\0speed\0memory\0"))
                ccfg.symbolParetoSelection = syPar == 1 ? "accuracy" : syPar == 2 ? "size" : syPar == 3 ? "speed" : syPar == 4 ? "memory" : "balanced";
            ImGui::Text("Objective weights J = e*E + s*S + c*C + b*B");
            ImGui::SliderFloat("Error weight##sym", &ccfg.symbolWeightError, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Storage weight##sym", &ccfg.symbolWeightStorage, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Evaluation weight##sym", &ccfg.symbolWeightEval, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Memory weight##sym", &ccfg.symbolWeightMemory, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Boundary weight##sym", &ccfg.symbolWeightBoundary, 0.0f, 5.0f, "%.2f");
        }
        if (ccfg.algorithm == CompressionAlgorithm::Predictive) {
            ImGui::SeparatorText("Predictive block predictor controls");
            int pb = ccfg.predictiveBlockSize;
            int choices[3] = {4, 8, 16}; int idx = pb == 4 ? 0 : (pb == 16 ? 2 : 1);
            if (ImGui::Combo("Block size##pred", &idx, "4\0" "8\0" "16\0")) ccfg.predictiveBlockSize = choices[idx];
            int pidx = 0;
            if (ccfg.predictivePredictor == "first") pidx = 1;
            else if (ccfg.predictivePredictor == "linear") pidx = 2;
            else if (ccfg.predictivePredictor == "gradient") pidx = 3;
            else if (ccfg.predictivePredictor == "second") pidx = 4;
            if (ImGui::Combo("Predictor##pred", &pidx, "auto\0" "first-order\0" "fitted linear\0" "gradient\0" "second-order\0"))
                ccfg.predictivePredictor = pidx == 1 ? "first" : pidx == 2 ? "linear" : pidx == 3 ? "gradient" : pidx == 4 ? "second" : "auto";
            int pq = 0; int qchoices[5] = {8, 10, 12, 16, 24};
            for (int i = 0; i < 5; ++i) if (qchoices[i] == ccfg.predictiveQuantBits) pq = i;
            if (ImGui::Combo("Quant bits##pred", &pq, "8\0" "10\0" "12\0" "16\0" "24\0")) ccfg.predictiveQuantBits = qchoices[pq];
            ImGui::SliderInt("Progressive layers##pred", &ccfg.predictiveLods, 1, 3);
            ImGui::Checkbox("Sparse blocks", &ccfg.predictiveSparse);
            ImGui::SameLine(); ImGui::Checkbox("Zero-run RLE", &ccfg.predictiveRle);
            int ent = ccfg.predictiveEntropy == "zlib" ? 1 : 0;
            if (ImGui::Combo("Entropy coding##pred", &ent, "raw\0" "zlib\0")) ccfg.predictiveEntropy = ent == 0 ? "raw" : "zlib";
        }
        if (ccfg.algorithm == CompressionAlgorithm::BlockTransform) {
            ImGui::SeparatorText("Block transform controls");
            int tidx = ccfg.blockTransformType == "dct" ? 0 : (ccfg.blockTransformType == "haar" ? 1 : 2);
            if (ImGui::Combo("Transform##bt", &tidx, "DCT-II\0" "Haar\0" "Lifting\0"))
                ccfg.blockTransformType = tidx == 0 ? "dct" : (tidx == 1 ? "haar" : "lifting");
            int bs[4] = {2, 4, 8, 16}; int bi = ccfg.blockTransformBlockSize == 2 ? 0 : (ccfg.blockTransformBlockSize == 4 ? 1 : (ccfg.blockTransformBlockSize == 16 ? 3 : 2));
            if (ImGui::Combo("Block size##bt", &bi, "2\0" "4\0" "8\0" "16\0")) ccfg.blockTransformBlockSize = bs[bi];
            ImGui::SliderInt("Quant bits##bt", &ccfg.blockTransformQuantBits, 6, 24);
            ImGui::SliderInt("Progressive layers##bt", &ccfg.blockTransformLayers, 1, 3);
            ImGui::SliderFloat("Threshold##bt", &ccfg.blockTransformThreshold, 0.0f, 0.05f, "%.5f");
            ImGui::SliderFloat("Quantization matrix##bt", &ccfg.blockTransformQuantMatrix, 0.0f, 2.0f, "%.2f");
        }
        if (ccfg.algorithm == CompressionAlgorithm::GpuTexture) {
            ImGui::SeparatorText("BC4 hardware texture controls");
            int fidx = ccfg.gpuTextureFormat == "bc4_snorm" ? 1 : (ccfg.gpuTextureFormat == "bc4_unorm" ? 2 : 0);
            if (ImGui::Combo("Texture format", &fidx, "auto\0" "BC4_SNORM\0" "BC4_UNORM\0"))
                ccfg.gpuTextureFormat = fidx == 1 ? "bc4_snorm" : (fidx == 2 ? "bc4_unorm" : "auto");
            ImGui::Checkbox("Allow format capability fallback", &ccfg.gpuTextureFallback);
        }
        if (ccfg.algorithm == CompressionAlgorithm::LiftingWavelet) {
            ImGui::SeparatorText("Lifting wavelet controls");
            int widx = ccfg.liftingWavelet == "cdf53" ? 0 : (ccfg.liftingWavelet == "cdf97" ? 1 : 2);
            if (ImGui::Combo("Wavelet", &widx, "CDF 5/3\0" "CDF 9/7\0" "Haar lifting\0"))
                ccfg.liftingWavelet = widx == 0 ? "cdf53" : (widx == 1 ? "cdf97" : "haar_lifting");
            int bs[4] = {2, 4, 8, 16}; int bi = ccfg.liftingBlockSize == 2 ? 0 : (ccfg.liftingBlockSize == 4 ? 1 : (ccfg.liftingBlockSize == 16 ? 3 : 2));
            if (ImGui::Combo("Block size##lift", &bi, "2\0" "4\0" "8\0" "16\0")) ccfg.liftingBlockSize = bs[bi];
            int bmidx = ccfg.liftingBoundaryMode == "periodic" ? 1 : 0;
            if (ImGui::Combo("Boundary", &bmidx, "symmetric\0" "periodic\0")) ccfg.liftingBoundaryMode = bmidx == 0 ? "symmetric" : "periodic";
            ImGui::SliderInt("Max levels (0=auto)##lift", &ccfg.liftingMaxLevels, 0, 4);
            ImGui::SliderInt("Quant bits##lift", &ccfg.liftingQuantBits, 6, 24);
            ImGui::SliderInt("Progressive layers##lift", &ccfg.liftingLayers, 1, 3);
            ImGui::SliderFloat("Threshold##lift", &ccfg.liftingThreshold, 0.0f, 0.05f, "%.5f");
        }
        if (ccfg.algorithm == CompressionAlgorithm::TensorTrain) {
            ImGui::SeparatorText("Tensor-train low-rank controls");
            ImGui::SliderInt("Tensor rank", &ccfg.tensorRank, 1, 16);
            int bs[4] = {2, 4, 8, 16}; int bi = ccfg.tensorBlockSize == 2 ? 0 : (ccfg.tensorBlockSize == 4 ? 1 : (ccfg.tensorBlockSize == 16 ? 3 : 2));
            if (ImGui::Combo("Block size##tt", &bi, "2\0" "4\0" "8\0" "16\0")) ccfg.tensorBlockSize = bs[bi];
            ImGui::SliderFloat("Rank truncation tolerance", &ccfg.tensorRankTolerance, 0.0f, 0.25f, "%.4f");
            ImGui::SliderInt("Progressive LODs##tt", &ccfg.tensorLods, 1, 3);
            int tqi = ccfg.tensorQuantBits == 8 ? 0 : (ccfg.tensorQuantBits == 32 ? 2 : 1);
            if (ImGui::Combo("Core quantization", &tqi, "8-bit\0" "16-bit\0" "32-bit float\0")) ccfg.tensorQuantBits = tqi == 0 ? 8 : (tqi == 2 ? 32 : 16);
            int rmidx = ccfg.tensorRuntimeMode == "direct" ? 1 : 0;
            if (ImGui::Combo("Runtime mode", &rmidx, "cache grid\0" "direct contraction\0")) ccfg.tensorRuntimeMode = rmidx == 0 ? "cache" : "direct";
        }
        if (ccfg.algorithm == CompressionAlgorithm::Adaptive) {
            ImGui::SeparatorText("Adaptive multi-codec controls");
            if (ImGui::InputText("Candidate codecs", adaptiveCodecsBuf, sizeof(adaptiveCodecsBuf))) ccfg.adaptiveCodecs = adaptiveCodecsBuf;
            ImGui::SliderFloat("Error target##adapt", &ccfg.adaptiveErrorTarget, 0.0005f, 0.05f, "%.4f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Normal error target (deg)##adapt", &ccfg.adaptiveNormalErrorTarget, 5.0f, 60.0f, "%.1f");
            ImGui::SliderInt("Max hierarchy depth##adapt", &ccfg.adaptiveMaxDepth, 0, 8);
            ImGui::SliderInt("Max nodes##adapt", &ccfg.adaptiveMaxNodes, 64, 200000);
            ImGui::SliderInt("Max candidates##adapt", &ccfg.adaptiveMaxCandidates, 1, 10);
            ImGui::SliderInt("Candidate budget##adapt", &ccfg.adaptiveCandidateBudget, 1000, 500000);
            ImGui::SliderInt("LODs##adapt", &ccfg.adaptiveLods, 1, 8);
            ImGui::SliderInt("Shared dictionary size##adapt", &ccfg.adaptiveDictionarySize, 0, 64);
            ImGui::SliderInt("Local tensor rank##adapt", &ccfg.adaptiveTensorRank, 1, 4);
            int aqi = ccfg.adaptiveQuantBits == 8 ? 0 : (ccfg.adaptiveQuantBits == 32 ? 2 : 1);
            if (ImGui::Combo("Quantization##adapt", &aqi, "8-bit\0" "16-bit\0" "32-bit float\0")) ccfg.adaptiveQuantBits = aqi == 0 ? 8 : (aqi == 2 ? 32 : 16);
            ImGui::SliderFloat("Blend band delta##adapt", &ccfg.adaptiveBlendDelta, 0.005f, 0.25f, "%.3f");
            ImGui::SliderFloat("Optimization time (s)##adapt", &ccfg.adaptiveTimeSec, 1.0f, 120.0f, "%.1f");
            ImGui::Checkbox("Global hierarchy optimization##adapt", &ccfg.adaptiveGlobalOptimization);
            ImGui::SliderFloat("Error weight##adapt", &ccfg.adaptiveWeightError, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Storage weight##adapt", &ccfg.adaptiveWeightStorage, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Evaluation weight##adapt", &ccfg.adaptiveWeightEval, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Memory weight##adapt", &ccfg.adaptiveWeightMemory, 0.0f, 5.0f, "%.2f");
            ImGui::SliderFloat("Boundary weight##adapt", &ccfg.adaptiveWeightBoundary, 0.0f, 5.0f, "%.2f");
        }
        if (ccfg.algorithm == CompressionAlgorithm::NeuralEvolutionary || ccfg.algorithm == CompressionAlgorithm::NeuralLodMimic || ccfg.algorithm == CompressionAlgorithm::NeuralLodMimicNormal || ccfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitz || ccfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitzInterp || ccfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryLodMimic || ccfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic || ccfg.algorithm == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic) {
            const char* nlmPanelTitle = "Neural evolutionary hierarchical analytical controls";
            if (ccfg.algorithm == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic) nlmPanelTitle = "Neural evolutionary + rabbit-skeleton NLM (69-joint/68-bone skeleton + 25 skeleton-anchored shapes + all NLM techniques) controls";
            else if (ccfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic) nlmPanelTitle = "Neural evolutionary + mixed-shape NLM (all basic SDF shapes + all NLM techniques) controls";
            else if (ccfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryLodMimic) nlmPanelTitle = "Neural evolutionary + NLM (all NLM techniques) controls";
            else if (ccfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitzInterp) nlmPanelTitle = "Interpolation-aware Neural LOD mimic + normal + Lipschitz controls";
            else if (ccfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitz) nlmPanelTitle = "Neural LOD mimic + normal + Lipschitz controls";
            else if (ccfg.algorithm == CompressionAlgorithm::NeuralLodMimicNormal) nlmPanelTitle = "Neural LOD mimic + normal controls";
            else if (ccfg.algorithm == CompressionAlgorithm::NeuralLodMimic) nlmPanelTitle = "Neural LOD mimic controls";
            ImGui::SeparatorText(nlmPanelTitle);
            if (ImGui::InputText("NEVS model path", neuralModelBuf, sizeof(neuralModelBuf))) {
                ccfg.neuralModelPath = neuralModelBuf;
            }
            ImGui::TextDisabled("Trainer: sdfc train-neural / python3 -m neural_sdf_trainer | runtime = FLDD type 14 only (no neural inference)");
            const char* parNames[6] = {"balanced", "maximum_accuracy", "maximum_compression", "minimum_gpu_cost", "minimum_memory", "custom_budget"};
            int parIdx = 0;
            for (int k = 0; k < 6; ++k) if (ccfg.neuralParetoSelection == parNames[k]) parIdx = k;
            if (ImGui::Combo("Pareto selection##neural", &parIdx, "balanced\0maximum_accuracy\0maximum_compression\0minimum_gpu_cost\0minimum_memory\0custom_budget\0"))
                ccfg.neuralParetoSelection = parNames[parIdx];
            ImGui::SliderFloat("Neural error target##neural", &ccfg.neuralErrorTarget, 0.0005f, 0.05f, "%.4f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderInt("Neural max depth##neural", &ccfg.neuralMaxDepth, 0, 8);
            ImGui::SliderInt("Neural max nodes##neural", &ccfg.neuralMaxNodes, 16, 6000);
            ImGui::SliderInt("Neural max LODs##neural", &ccfg.neuralMaxLods, 1, 8);
            ImGui::SliderInt("Neural dictionary size##neural", &ccfg.neuralMaxDictionary, 0, 128);
            ImGui::SliderFloat("Neural blend band delta##neural", &ccfg.neuralBlendDelta, 0.005f, 0.25f, "%.3f");
            int nq = ccfg.neuralQuantBits == 32 ? 1 : 0;
            if (ImGui::Combo("Parameter quantization##neural", &nq, "16-bit half\0" "32-bit float\0")) ccfg.neuralQuantBits = nq == 1 ? 32 : 16;
            float ntb = (float)ccfg.neuralTimeBudgetSec;
            if (ImGui::SliderFloat("Neural search time budget (s)##neural", &ntb, 1.0f, 120.0f, "%.1f"))
                ccfg.neuralTimeBudgetSec = (double)ntb;
            ImGui::Checkbox("Trainer neural guidance (metadata toggle)", &ccfg.neuralUseNeural);
            ImGui::SameLine(); ImGui::Checkbox("Shape dictionary enabled", &ccfg.neuralEnableDictionary);
            ImGui::TextDisabled("Model directory resolves model.nevs / pareto/<selection>.nevs; missing file uses the built-in C++ hierarchical builder.");
        }
        float memMB = (float)ccfg.maxResidualMemoryBytes / (1024.0f * 1024.0f);
        if (ImGui::SliderFloat("Max residual memory (MB)", &memMB, 0.1f, 32.0f, "%.2f", ImGuiSliderFlags_Logarithmic))
            ccfg.maxResidualMemoryBytes = (int64_t)(memMB * 1024.0 * 1024.0);
        ImGui::SliderFloat("Max compression time (s)", &ccfg.maxCompressionTimeSec, 0.1f, 120.0f, "%.1f");
        ImGui::SliderFloat("Geometry error threshold", &ccfg.geometryErrorThreshold, 0.001f, 0.08f, "%.4f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Normal error threshold (deg)", &ccfg.normalErrorThresholdDeg, 5.0f, 90.0f, "%.0f");
        ImGui::SliderInt("Reference grid res", &ccfg.referenceGridRes, 64, 256);
        ImGui::SliderInt("Spectral quality", &ccfg.spectralQuality, 0, 2);
        ImGui::SliderInt("Spectral grid", &ccfg.spectralGridSize, 16, 128);
        ImGui::Checkbox("Spectral analysis", &ccfg.spectralAnalysis);
        ImGui::Checkbox("Symmetry detection", &ccfg.symmetryDetection);
        ImGui::Checkbox("Repetition detection", &ccfg.repetitionDetection);
        ImGui::Checkbox("Automatic primitive discovery", &ccfg.automaticPrimitiveDiscovery);
        ImGui::SliderInt("Fit samples", &ccfg.primitiveFitSamples, 512, 16384);
        ImGui::SliderInt("Fit iterations", &ccfg.primitiveOptimizeIters, 1, 64);
        ImGui::SliderInt("Validation samples", &ccfg.validationSamples, 1000, 40000);
        ImGui::Checkbox("Half residual storage (validated)", &ccfg.halfResiduals);
        ImGui::Checkbox("Embed reference grid", &ccfg.embedReference);
        ImGui::Checkbox("Embed validation samples", &ccfg.includeValidationSamples);
        if (ImGui::Checkbox("Progressive", &ccfg.progressive) && !ccfg.progressive) ccfg.stopAfterLod = -1;
        if (ccfg.progressive) {
            int maxStopLod = std::max(ccfg.maxLods - 1, 0);
            if (ccfg.stopAfterLod < 0 || ccfg.stopAfterLod > maxStopLod) ccfg.stopAfterLod = maxStopLod;
            if (maxStopLod <= 0) ImGui::BeginDisabled();
            if (ImGui::SliderInt("Stop after LOD", &ccfg.stopAfterLod, 0, maxStopLod))
                ccfg.stopAfterLod = std::clamp(ccfg.stopAfterLod, 0, maxStopLod);
            if (maxStopLod <= 0) ImGui::EndDisabled();
            if (maxStopLod <= 0) ImGui::TextDisabled("Only LOD 0 is configured; increase Max LODs to select a stop level.");
        }
        ImGui::Text("Objective weights");
        ImGui::SliderFloat("Geometry weight", &ccfg.weights.geometry, 0.0f, 3.0f);
        ImGui::SliderFloat("Normal weight", &ccfg.weights.normal, 0.0f, 2.0f);
        ImGui::SliderFloat("Topology weight", &ccfg.weights.topology, 0.0f, 2.0f);
        ImGui::SliderFloat("Memory weight", &ccfg.weights.memory, 0.0f, 2.0f);
        ImGui::SliderFloat("Evaluation weight", &ccfg.weights.evaluation, 0.0f, 2.0f);
        ImGui::SliderFloat("Root half extent", &ccfg.rootHalfExtent, 0.55f, 0.85f);
        if (ImGui::Button("Compress & Load")) { doCompress(); }
        ImGui::SameLine();
        if (ImGui::Button("Load Asset")) { doLoadAsset(); }
        ImGui::SameLine();
        if (ImGui::Button("Save Asset")) { doSaveAsset(); }
    }

    // ---------------- Per-region controls ----------------
    if (ImGui::CollapsingHeader("Per-Region Inspection & Override", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (!assetLoaded) ImGui::TextDisabled("No asset loaded");
        else {
            const auto& asset = rt.asset();
            int nNodes = (int)asset.octree.nodes.size();
            if (selectedNode >= 0 && selectedNode < nNodes) {
                const auto& n = asset.octree.nodes[selectedNode];
                ImGui::Text("Selected node #%d (depth %d, %s)", selectedNode, n.depth, n.isLeaf() ? "leaf" : "internal");
                ImGui::Text("center (%.4f, %.4f, %.4f) half %.4f", n.center.x, n.center.y, n.center.z, n.half);
                ImGui::Text("available LODs: 0..%d | maxAvailableLod=%d", std::min(n.maxAvailableLod, asset.maxLods - 1), n.maxAvailableLod);
                int curSel = selectedNode >= 0 ? rt.nodeLodState(selectedNode).selectedLod : 0;
                ImGui::Text("runtime state: selectedLod=%d prevLod=%d transition=%.2f override=%d", curSel, rt.nodeLodState(selectedNode).prevLod, rt.nodeLodState(selectedNode).transition, rt.getNodeOverride(selectedNode));
                ImGui::Text("primitive/coefficient count: %d | explanation: %d", n.primitiveCount, n.explanation);
                ImGui::Text("memory: %.0f B | residual: %s (%d) | eval cost: %.2f", n.memoryBytes, n.hasResidual() ? "stored" : "none", n.residualIndex, n.evalCost);
                SelfOptNodeInfo soInfo;
                if (decodeSelfOptNode(asset.alg, selectedNode, soInfo)) {
                    ImGui::SeparatorText("Self-optimizing model inspection");
                    const char* decName = "leaf";
                    switch (soInfo.decisionCode) {
                        case 1: decName = "subdivided"; break;
                        case 2: decName = "global leaf kept"; break;
                        case 3: decName = "global subdivided"; break;
                        case 4: decName = "depth limited"; break;
                        case 5: decName = "budget limited"; break;
                        case 6: decName = "mirror skipped"; break;
                        case 7: decName = "error limited"; break;
                        default: break;
                    }
                    ImGui::Text("representation: %s | parent: %d | aux: 0x%x | flags: 0x%x | transform: %d",
                                selfOptModelTypeName(soInfo.modelType), n.parent, soInfo.aux, soInfo.flags, soInfo.transformMask);
                    ImGui::Text("candidates evaluated: %d | Pareto frontier: %d | decision: %s",
                                soInfo.candidateCount, soInfo.paretoCount, decName);
                    ImGui::Text("coefficients: %d | %d-bit quant | step %.4g | local Lip %.3f | path Lip %.3f",
                                soInfo.coeffCount, soInfo.quantBits, soInfo.step, soInfo.localLip, n.gradientMagMax);
                    ImGui::Text("empirical error: %.6f | bound: %.6f | type: %s",
                                soInfo.empiricalError, soInfo.certifiedBound,
                                soInfo.boundType == 1 ? "certified Lipschitz+covering" : "empirical-only");
                    ImGui::Text("shared: %s (offset %d) | eval cost est %.2f | memory %.0f B",
                                (soInfo.flags & SelfFlagShared) ? "yes" : "no", soInfo.coeffWordOffset, soInfo.evalCost, n.memoryBytes);
                    std::vector<float> soCoeffs;
                    if (decodeSelfOptCoefficients(asset.alg, selectedNode, soCoeffs) && !soCoeffs.empty()) {
                        std::string cs;
                        for (size_t k = 0; k < soCoeffs.size() && k < 13; ++k) cs += fmt("%s%.5f", k ? " " : "", soCoeffs[k]);
                        if (soCoeffs.size() > 13) cs += " ...";
                        ImGui::Text("coefficients: %s", cs.c_str());
                    }
                }
                SymbolNodeInfo syInfo;
                if (decodeSymbolNode(asset.alg, selectedNode, syInfo)) {
                    ImGui::SeparatorText("Symbol dictionary inspection");
                    ImGui::Text("model: %s | parent: %d | flags: 0x%x | transform %d | offsets (%d,%d,%d) | amplitude %.3f",
                                symbolModelKindName(syInfo.kind), n.parent, syInfo.flags, syInfo.transformId,
                                syInfo.offsetX, syInfo.offsetY, syInfo.offsetZ, syInfo.amplitude);
                    ImGui::Text("normalized offset (%.3f, %.3f, %.3f) | quaternion bytes (%d,%d,%d,%d)",
                                syInfo.offsetX / 64.0f, syInfo.offsetY / 64.0f, syInfo.offsetZ / 64.0f,
                                syInfo.quatX, syInfo.quatY, syInfo.quatZ, syInfo.quatW);
                    if (syInfo.kind == SymbolModelDictBlock || syInfo.kind == SymbolModelDictCosine) {
                        SymbolDictEntryInfo de;
                        if (decodeSymbolDictEntry(asset.alg, syInfo.symbolIndex, de)) {
                            ImGui::Text("symbol index %d (%s family %d) | usage %d | entry step %.4g | entry error %.5f | entry Lip %.3f",
                                        syInfo.symbolIndex, symbolFamilyName(de.family), de.family, de.usageCount, de.step, de.error, de.localLip);
                            ImGui::Text("entry coefficients: %d (%d-bit) | dict coeff offset %d | mask 0x%x",
                                        de.coeffCount, de.quantBits, de.coeffWordOffset, de.modeMask);
                        } else {
                            ImGui::Text("symbol index %d", syInfo.symbolIndex);
                        }
                    }
                    ImGui::Text("residual: kind %d layers %d terms %d | coefficient offset %d | step %.4g | local Lip %.3f | path/field Lip %.3f",
                                syInfo.residualKind, syInfo.residualLayers, syInfo.coeffCount, syInfo.coeffWordOffset,
                                syInfo.step, syInfo.localLip, syInfo.fieldLip);
                    ImGui::Text("empirical error %.6f | certified bound %.6f (%s) | boundary error %.6f | eval cost %.2f",
                                syInfo.empiricalError, syInfo.certifiedBound,
                                syInfo.boundType == 1 ? "certified Lipschitz+covering" : "empirical-only",
                                n.fitErrorBefore, syInfo.evalCost);
                    ImGui::Text("decision: %s | candidate matches %d | dictionary shortlist %d",
                                symbolDecisionName(syInfo.decisionCode), syInfo.candidateCount, syInfo.shortlistCount);
                    std::vector<float> syCoeffs;
                    if (decodeSymbolNodeCoefficients(asset.alg, selectedNode, syCoeffs) && !syCoeffs.empty()) {
                        std::string cs;
                        for (size_t k = 0; k < syCoeffs.size() && k < 12; ++k) cs += fmt("%s%.5f", k ? " " : "", syCoeffs[k]);
                        if (syCoeffs.size() > 12) cs += " ...";
                        ImGui::Text("node coefficients: %s", cs.c_str());
                    }
                }
                RecursiveNodeInfo recInfo;
                if (decodeRecursiveNode(asset.alg, selectedNode, recInfo)) {
                    ImGui::SeparatorText("Recursive model inspection");
                    std::string flagsStr;
                    if (recInfo.flags & RecFlagCertifiedClass) flagsStr += (recInfo.flags & RecFlagClassInside) ? " certified-inside" : " certified-outside";
                    if (recInfo.flags & RecFlagCertifiedError) flagsStr += " certified-bound";
                    if (!flagsStr.empty()) flagsStr += " ";
                    ImGui::Text("model type: %s | parent: %d | flags: 0x%x%s", recursiveModelTypeName(recInfo.modelType), n.parent, recInfo.flags, flagsStr.c_str());
                    ImGui::Text("corrections: %d coefficients | %d-bit quant | step %.4g | local Lip %.3f | path Lip %.3f",
                                recInfo.coeffCount, recInfo.quantBits, recInfo.step, recInfo.localLip, n.gradientMagMax);
                    ImGui::Text("empirical error: %.6f | certified upper bound: %.6f (%s)",
                                recInfo.empiricalError, recInfo.certifiedBound,
                                (recInfo.flags & RecFlagCertifiedError) ? "Lipschitz+covering certified" : "empirical only");
                    ImGui::Text("parent fit error -> this node error: %.6f -> %.6f | blended model weight from parent path", n.fitErrorBefore, n.fitErrorAfter);
                    if (recInfo.modelType == RecModelSpectral) {
                        ImGui::Text("spectral mode mask: 0x%x (%d modes)", recInfo.modeMask, __builtin_popcount(recInfo.modeMask));
                    }
                    std::vector<float> coeffs;
                    if (decodeRecursiveCoefficients(asset.alg, selectedNode, coeffs) && !coeffs.empty()) {
                        std::string cs;
                        for (size_t k = 0; k < coeffs.size() && k < 10; ++k) cs += fmt("%s%.5f", k ? " " : "", coeffs[k]);
                        if (coeffs.size() > 10) cs += " ...";
                        ImGui::Text("coefficients: %s", cs.c_str());
                    }
                }
                AdaptiveNodeInfo adInfo;
                if (decodeAdaptiveNode(asset.alg, selectedNode, adInfo)) {
                    ImGui::SeparatorText("Adaptive multi-codec region inspection");
                    uint32_t adFlags = adInfo.flags;
                    ImGui::Text("codec: %s (%d) | decision: %s | flags: 0x%x (%s%s%s%s)",
                                adaptiveCodecName(adInfo.codecId), adInfo.codecId, adaptiveDecisionName(adInfo.decisionCode), adFlags,
                                (adFlags & AdaptiveFlagParentPredicted) ? "parent-predicted " : "",
                                (adFlags & AdaptiveFlagFallback) ? "fallback " : "",
                                (adFlags & AdaptiveFlagCertifiedError) ? "certified " : "", (adFlags & AdaptiveFlagCertifiedClass) ? "classified" : "");
                    ImGui::Text("local Lip %.3f | empirical error %.6f | certified bound %.6f (%s) | rms %.6f",
                                adInfo.localLip, adInfo.empiricalError, adInfo.certifiedBound,
                                adInfo.boundType == 1 ? "Lipschitz+covering" : "empirical-only", adInfo.rmsError);
                    ImGui::Text("candidates %d | Pareto %d | eval cost %.2f | storage %.0f B | payload offset %d words %d",
                                adInfo.candidateCount, adInfo.paretoCount, adInfo.evalCost, adInfo.storageBytes,
                                adInfo.payloadOffset, adInfo.payloadCount);
                    if (adInfo.codecId == AdaptiveSymbol)
                        ImGui::Text("shared symbol index %d | signed-axis transform %d | amplitude %.3f | bias %.5f",
                                    adInfo.symbolIndex, adInfo.transformId, adInfo.paramA, adInfo.paramB);
                    if (adInfo.codecId == AdaptiveTensorTrain)
                        ImGui::Text("local tensor-train ranks r1=%d r2=%d", adInfo.rank1, adInfo.rank2);
                }
                NeuralNodeInfo nnInfo;
                if (decodeNeuralNode(asset.alg, selectedNode, nnInfo)) {
                    ImGui::SeparatorText("Neural evolutionary node inspection");
                    uint32_t nf = nnInfo.flags;
                    ImGui::Text("model kind: %s | flags: 0x%x (%s%s%s%s%s) | parent: %d",
                                neuralNodeKindName(nnInfo.kind), nf,
                                (nf & 1u) ? "leaf " : "subdivided ", (nf & 4u) ? "depth-limited " : "",
                                (nf & 8u) ? "budget-limited " : "", (nf & 16u) ? "certified-bound " : "",
                                ((nf & 32u) || (nf & 64u)) ? "classified" : "", n.parent);
                    ImGui::Text("instructions: %d starting at word %d | primitives %d | dictionary refs %d",
                                nnInfo.instrCount, nnInfo.instrStart, nnInfo.primitiveCount, nnInfo.dictRefCount);
                    ImGui::Text("local Lip %.3f | empirical error %.6f | certified bound %.6f (%s) | eval cost %.2f | storage %.0f B",
                                nnInfo.localLip, nnInfo.empiricalError, nnInfo.certifiedBound,
                                nnInfo.boundType == 1 ? "Lipschitz+covering" : "empirical-only", nnInfo.evalCost, nnInfo.storageBytes);
                    ImGui::Text("candidates %d | Pareto %d | decision code %d",
                                nnInfo.candidateCount, nnInfo.paretoCount, nnInfo.decisionCode);
                    if (nnInfo.kind != 1 && nnInfo.instrCount > 0 && nnInfo.instrStart >= 0) {
                        std::string ops;
                        int lim = std::min(nnInfo.instrCount, 16);
                        for (int ii = 0; ii < lim; ++ii) {
                            int ib = nnInfo.instrStart + ii * 4;
                            if (ib < 0 || ib + 3 >= (int)asset.alg.gpuWords.size()) break;
                            uint32_t op = asset.alg.gpuWords[ib] & 0xFFu;
                            if (!ops.empty()) ops += " ";
                            ops += neuralOpcodeName((int)op);
                            if (op == 0u || op == 1u) ops += fmt("(%d)", (int)asset.alg.gpuWords[ib + 2]);
                        }
                        if (nnInfo.instrCount > lim) ops += " ...";
                        ImGui::TextWrapped("expression opcodes: %s", ops.c_str());
                    }
                    int D = asset.alg.gpuWords.size() > 8 ? (int)asset.alg.gpuWords[8] : 0;
                    int shown = 0;
                    for (int di = 0; di < D && shown < 6; ++di) {
                        NeuralDictEntryInfo de;
                        if (decodeNeuralDictEntry(asset.alg, di, de)) {
                            ImGui::BulletText("dict[%d] kind=%d usage=%d complexity=%d radius=%.4f error=%.5f lip=%.3f version=%d",
                                              di, de.kind, de.usageCount, de.complexity, de.boundingRadius, de.errorEstimate, de.lipEstimate, de.version);
                            shown++;
                        }
                    }
                    if (D > shown) ImGui::TextDisabled("... %d more dictionary entries", D - shown);
                }
                ImGui::Text("gradient/Lip path mean/max: %.3f / %.3f | empirical curvature mean/max: %.3f / %.3f", n.gradientMagMean, n.gradientMagMax, n.curvatureMean, n.curvatureMax);
                ImGui::Text("classification flag: %.0f | surface proximity: %.3f | fit err %.5f -> %.5f", n.waveletDetail, n.surfaceProximity, n.fitErrorBefore, n.fitErrorAfter);
                if (ImGui::BeginTable("LodBounds", 3, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg)) {
                    ImGui::TableSetupColumn("LOD"); ImGui::TableSetupColumn("effective empirical bound"); ImGui::TableSetupColumn("rms (measured)");
                    ImGui::TableHeadersRow();
                    for (int l = 0; l < asset.maxLods; ++l) {
                        ImGui::TableNextRow();
                        ImGui::TableSetColumnIndex(0); ImGui::Text("%d", l);
                        ImGui::TableSetColumnIndex(1); ImGui::Text("%.5f", n.errorBound[l]);
                        ImGui::TableSetColumnIndex(2); ImGui::Text("%.5f", n.rmsError[l]);
                    }
                    ImGui::EndTable();
                }
                if (n.hasResidual() && n.residualIndex >= 0 && n.residualIndex < (int)asset.octree.residuals.size()) {
                    const auto& rec = asset.octree.residuals[n.residualIndex];
                    ImGui::Text("residual corners: %.4f %.4f %.4f %.4f", rec.c[0], rec.c[1], rec.c[2], rec.c[3]);
                    ImGui::Text("                 %.4f %.4f %.4f %.4f", rec.c[4], rec.c[5], rec.c[6], rec.c[7]);
                }
                // parent path selection
                int cur = n.parent;
                ImGui::Text("ancestors:");
                int depthGuard = 0;
                while (cur >= 0 && depthGuard++ < 10) {
                    if (ImGui::SmallButton(fmt("node %d##anc%d", cur, cur).c_str())) { selectedNode = cur; lockLodNode = -1; }
                    ImGui::SameLine();
                    cur = asset.octree.nodes[cur].parent;
                }
                ImGui::NewLine();
                int assetAvailCount = std::max(asset.maxLods, 1);
                if (asset.meta.availableLods > 0) assetAvailCount = std::clamp(asset.meta.availableLods, 1, assetAvailCount);
                int assetAvailMax = std::max(assetAvailCount - 1, 0);
                int nodeAvailMax = std::clamp(std::min(n.maxAvailableLod, assetAvailMax), 0, assetAvailMax);
                if (lockLodNode != selectedNode) {
                    lockLodNode = selectedNode;
                    int existingOverride = rt.getNodeOverride(selectedNode);
                    lockEnabled = existingOverride >= 0;
                    int initialLod = existingOverride >= 0 ? existingOverride : rt.nodeLodState(selectedNode).selectedLod;
                    lockLodSlider = std::clamp(initialLod, 0, nodeAvailMax);
                }
                if (lockLodSlider > nodeAvailMax) {
                    lockLodSlider = nodeAvailMax;
                    if (lockEnabled) rt.setNodeOverride(selectedNode, lockLodSlider);
                    dirty = true;
                }
                if (ImGui::Checkbox("Lock region LOD", &lockEnabled)) {
                    if (lockEnabled) rt.setNodeOverride(selectedNode, lockLodSlider);
                    else rt.setNodeOverride(selectedNode, -1);
                    dirty = true;
                }
                ImGui::SameLine();
                bool nodeHasLodChoice = nodeAvailMax > 0;
                if (!nodeHasLodChoice) ImGui::BeginDisabled();
                if (ImGui::SliderInt("Region LOD##lock", &lockLodSlider, 0, nodeAvailMax)) {
                    lockLodSlider = std::clamp(lockLodSlider, 0, nodeAvailMax);
                    if (!lockEnabled) lockEnabled = true;
                    rt.setNodeOverride(selectedNode, lockLodSlider);
                    dirty = true;
                }
                if (!nodeHasLodChoice) ImGui::EndDisabled();
                if (ImGui::Button("Unlock region")) { rt.setNodeOverride(selectedNode, -1); lockEnabled = false; dirty = true; }
                ImGui::SameLine();
                if (ImGui::Button("Compare LODs (step global)")) {
                    rcfg.lodMode = LodMode::Manual;
                    rcfg.manualLod = (rcfg.manualLod + 1) % (assetAvailMax + 1);
                    dirty = true;
                }
            } else {
                ImGui::TextDisabled("Click the rendered surface to select an octree node.");
            }
            int nodeInput = selectedNode;
            if (ImGui::InputInt("Select node by ID", &nodeInput)) { selectedNode = std::clamp(nodeInput, -1, nNodes - 1); }
            // Expression graph inspection
            if (ImGui::TreeNode("Primitive expression graph")) {
                const auto& e = asset.expr;
                ImGui::Text("%zu defs, %zu instances, %zu ops", e.defs.size(), e.insts.size(), e.ops.size());
                for (size_t i = 0; i < e.ops.size(); ++i) {
                    const auto& op = e.ops[i];
                    if (op.op == ExprOp::Prim) {
                        const auto& ins = e.insts[op.arg];
                        const auto& def = e.defs[ins.primDef];
                        if (i < 48) ImGui::BulletText("PRIM %s (def %u) fold=0x%x", Expression::primitiveTypeName(def.type), ins.primDef, ins.foldFlags);
                    } else if (i < 48) {
                        ImGui::BulletText("%s (k=%.4f)", Expression::opName(op.op), op.k);
                    }
                }
                ImGui::TreePop();
            }
        }
    }

    // ---------------- Debug visualization ----------------
    if (ImGui::CollapsingHeader("Debug Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
        int dm = std::clamp(rcfg.debugMode - 1, 0, 47);
        if (ImGui::Combo("Mode", &dm, kDebugNames, 48)) { rcfg.debugMode = dm + 1; dirty = true; }
        ImGui::SliderFloat("Render scale", &renderScale, 0.25f, 1.0f, "%.2f");
        ImGui::Checkbox("Continuous render", &continuous);
        if (ImGui::Button("Render now")) dirty = true;
        ImGui::TextDisabled("Camera: drag viewport to orbit, wheel to zoom, click to pick node.");
    }

    // ---------------- Statistics ----------------
    if (ImGui::CollapsingHeader("Runtime & Compression Statistics", ImGuiTreeNodeFlags_DefaultOpen)) {
        const auto& st = rt.stats();
        const auto& asset = rt.asset();
        if (assetLoaded) {
            std::vector<int> dist; float avgLod = 0; int minL = 0, maxL = 0;
            rt.lodDistribution(dist, avgLod, minL, maxL);
            std::string dstr;
            for (int i = 0; i < (int)dist.size(); ++i) if (dist[i] > 0) dstr += fmt(" L%d:%d", i, dist[i]);
            ImGui::Text("Global LOD (selected leaves): avg %.2f, range %d..%d |%s", avgLod, minL, maxL, dstr.c_str());
            if (rcfg.useLodInterpolation) {
                float maxTime = (float)std::max(maxL, 0);
                float t = std::clamp(rcfg.lodTime, 0.0f, maxTime);
                if (maxL > 0) {
                    int la = std::clamp((int)std::floor(t), 0, maxL);
                    int lb = std::min(la + 1, maxL);
                    float alpha = (la < maxL) ? std::clamp(t - (float)la, 0.0f, 1.0f) : 0.0f;
                    ImGui::TextColored(ImVec4(0.27f, 0.94f, 0.82f, 1.0f), "Interpolated LOD field: t=%.2f s | L%d -> L%d | alpha=%.2f%s",
                                       t, la, lb, alpha, lodAnimPlaying ? " | playing" : "");
                } else ImGui::TextColored(ImVec4(0.27f, 0.94f, 0.82f, 1.0f), "Interpolated LOD field: single LOD 0");
            }
            const auto& m = asset.meta;
            ImGui::Text("Algorithm: %s | field stored %.1f KB / runtime %.1f KB | LODs %d", m.algorithmName.c_str(),
                        m.storedFieldBytes / 1024.0, m.runtimeFieldBytes / 1024.0, asset.maxLods);
            ImGui::Text("Primitives: %d (%d shared defs) | expr nodes: %d", m.primitiveCount, m.primitiveDefCount, m.exprNodeCount);
            ImGui::Text("Octree nodes: %d | leaves: %d | residuals: %zu", m.octreeNodeCount, m.octreeLeafCount, asset.octree.residuals.size());
            if (m.algorithmId == (int)CompressionAlgorithm::Recursive) {
                ImGui::Text("Recursive: %llu coeffs (%llu KB coeff words) | const=%d lin=%d quad=%d spec=%d expr=%d",
                            (unsigned long long)m.recursiveCoeffCount, (unsigned long long)m.recursiveModelBytes / 1024,
                            m.recursiveConstantNodes, m.recursiveLinearNodes, m.recursiveQuadraticNodes, m.recursiveSpectralNodes, m.recursiveExpressionNodes);
                ImGui::Text("Recursive leaves: classified=%d certified-bound=%d budget-limited=%d | %d-bit quant | blend delta %.3f",
                            m.recursiveClassifiedLeaves, m.recursiveCertifiedLeaves, m.recursiveBudgetLimitedLeaves, m.recursiveQuantBits, m.recursiveBlendDelta);
            }
            if (m.algorithmId == (int)CompressionAlgorithm::SelfOptimizing) {
                ImGui::Text("Self-optimizing: %llu logical coeffs (%llu KB unique) | candidates=%llu pareto=%llu | shared=%d saved=%llu B skipped=%d",
                            (unsigned long long)m.selfOptCoeffCount, (unsigned long long)m.selfOptModelBytes / 1024,
                            (unsigned long long)m.selfOptCandidateEvaluations, (unsigned long long)m.selfOptParetoFrontierTotal,
                            m.selfOptSharedNodes, (unsigned long long)m.selfOptSharedBytesSaved, m.selfOptSymmetrySkippedNodes);
                ImGui::Text("Self-opt models: const=%d lin=%d quad=%d spec=%d wavelet=%d prim=%d comp=%d expr=%d | decisions leaf=%d subdiv=%d globCmp=%d globSub=%d | certified=%d empirical=%d",
                            m.selfOptConstNodes, m.selfOptLinearNodes, m.selfOptQuadraticNodes, m.selfOptSpectralNodes,
                            m.selfOptWaveletNodes, m.selfOptPrimitiveNodes, m.selfOptComposedNodes, m.selfOptExpressionNodes,
                            m.selfOptLeafNodes, m.selfOptSubdividedNodes, m.selfOptGlobalCompared, m.selfOptGlobalSubdivided,
                            m.selfOptBoundCertifiedNodes, m.selfOptBoundEmpiricalNodes);
                ImGui::Text("Self-opt status: %s | fit %.3fs optimize %.3fs | spectralPredMAE %.5f | %d-bit quant | blend %.3f",
                            m.selfOptGlobalStatus.c_str(), m.selfOptFitTimeSec, m.selfOptOptimizeTimeSec, m.selfOptSpectralPredMAE,
                            m.selfOptQuantBits, m.selfOptBlendDelta);
            }
            if (m.algorithmId == (int)CompressionAlgorithm::Symbol) {
                ImGui::Text("Symbol dictionary: %d entries (block=%d cosine=%d, %.1f KB) | patches=%llu candidates=%llu",
                            m.symbolBlockSymbols + m.symbolCosineSymbols, m.symbolBlockSymbols, m.symbolCosineSymbols,
                            m.symbolDictBytes / 1024.0, (unsigned long long)m.symbolPatchCount, (unsigned long long)m.symbolCandidateEvals);
                ImGui::Text("Symbol nodes: block=%d cosine=%d residual=%d fallbackBlock=%d fallbackPoly=%d | subdiv=%d depthLim=%d budgetLim=%d",
                            m.symbolBlockNodes, m.symbolCosineNodes, m.symbolResidualNodes, m.symbolFallbackBlockNodes, m.symbolFallbackPolyNodes,
                            m.symbolSubdividedNodes, m.symbolDepthLimited, m.symbolBudgetLimited);
                ImGui::Text("Symbol global opt: pruned=%d merged=%d split=%d reassigned=%d | entropy %.2f bits/node | status=%s",
                            m.symbolPrunedSymbols, m.symbolMergedSymbols, m.symbolSplitSymbols, m.symbolReassignedNodes,
                            m.symbolEntropyBits, m.symbolOptimizationStatus.c_str());
                ImGui::Text("Symbol residual layers L1/L2/L3=%d/%d/%d | certified=%d empirical=%d classified=%d | fit %.3fs opt %.3fs | %d-bit quant blend %.3f",
                            m.symbolResidualLayer1, m.symbolResidualLayer2, m.symbolResidualLayer3,
                            m.symbolBoundCertifiedNodes, m.symbolBoundEmpiricalNodes, m.symbolClassifiedLeaves,
                            m.symbolFitTimeSec, m.symbolOptimizeTimeSec, m.symbolQuantBits, m.symbolBlendDelta);
            }
            if (m.algorithmId == (int)CompressionAlgorithm::NeuralEvolutionary || asset.alg.evaluatorType == 14) {
                ImGui::Text("Neural evolutionary: %d nodes (%d leaves, %d subdivided), depth %d | %llu instructions, %llu primitives, %llu dict entries / %llu refs | %d expression trees, %d residual nodes",
                            m.neuralNodeCount, m.neuralLeafNodes, m.neuralSubdividedNodes, m.neuralMaxDepth,
                            (unsigned long long)m.neuralInstructionCount, (unsigned long long)m.neuralPrimitiveCount,
                            (unsigned long long)m.neuralDictionaryEntries, (unsigned long long)m.neuralDictionaryRefs,
                            asset.codec.neuralExpressionTrees, asset.codec.neuralResidualNodes);
                ImGui::Text("Neural model: source=%s format=%s selection=%s | gen=%d pop=%d candidates=%d Pareto=%d | guidanceDelta=%.5f errorMapMax=%.5f training=%.2fs | %d-bit params",
                            m.neuralModelSource == 1 ? "trainer" : "builtin", m.neuralModelFormat.c_str(), m.neuralSelection.c_str(),
                            m.neuralGenerationCount, m.neuralPopulationSize, asset.codec.neuralCandidateCount, m.neuralParetoCount,
                            m.neuralGuidanceDelta, m.neuralErrorMapMax, m.neuralTrainingTimeSec,
                            asset.alg.gpuWords.size() > 5 ? (int)asset.alg.gpuWords[5] : m.neuralQuantBits);
                int D = asset.alg.gpuWords.size() > 8 ? (int)asset.alg.gpuWords[8] : 0;
                if (D > 0) {
                    ImGui::TextDisabled("Dictionary entries (decode from FLDD type 14):");
                    int shown = 0;
                    for (int di = 0; di < D && shown < 8; ++di) {
                        NeuralDictEntryInfo de;
                        if (!decodeNeuralDictEntry(asset.alg, di, de)) continue;
                        ImGui::Text("  dict[%d] kind=%d usage=%d complexity=%d radius=%.3f error=%.5f lip=%.2f",
                                    di, de.kind, de.usageCount, de.complexity, de.boundingRadius, de.errorEstimate, de.lipEstimate);
                        shown++;
                    }
                    if (D > shown) ImGui::TextDisabled("  ... %d more entries", D - shown);
                } else {
                    ImGui::TextDisabled("Dictionary: empty (all nodes carry analytical expressions or local polynomial residuals).");
                }
                ImGui::TextDisabled("Pareto variants are exported by the trainer as pareto/<selection>.nevs and loadable with --neural-pareto; per-node expression and bounds are shown when a node is selected.");
            }
            {
                const auto& c = asset.codec;
                ImGui::Text("Codec metadata: %s (eval %d) | disk %.1f KB runtime %.1f KB | blocks=%llu blockSize=%d quant=%d transform=%s wavelet=%s texture=%s runtimeMode=%s",
                            c.codecName.c_str(), c.evaluatorType, c.diskBytes / 1024.0, c.runtimeBytes / 1024.0,
                            (unsigned long long)c.blockCount, c.blockSize, c.quantBits, c.transform.c_str(), c.wavelet.c_str(), c.textureFormat.c_str(), c.runtimeMode.c_str());
                if (asset.alg.evaluatorType == 13) {
                    ImGui::Text("Adaptive: %d regions (%d leaves, %d subdiv) | candidates=%d evals=%llu pareto=%llu | dict=%llu entries (%.1f KB) | fallback=%d",
                                c.adaptiveRegionsAnalyzed, c.adaptiveLeaves, c.adaptiveSubdivided, c.adaptiveCandidateCount,
                                (unsigned long long)c.adaptiveCandidateEvals, (unsigned long long)c.adaptiveParetoTotal,
                                (unsigned long long)c.adaptiveDictionaryEntries, c.adaptiveDictionaryBytes / 1024.0, c.adaptiveFallbackRegions);
                    ImGui::Text("Adaptive codecs: analytical=%d hybrid=%d rec=%d pred=%d block=%d bc4=%d lift=%d sym=%d tt=%d fallback=%d | status=%s search=%.3fs opt=%.3fs",
                                c.adaptiveCodecCounts[0], c.adaptiveCodecCounts[1], c.adaptiveCodecCounts[2], c.adaptiveCodecCounts[3], c.adaptiveCodecCounts[4],
                                c.adaptiveCodecCounts[5], c.adaptiveCodecCounts[6], c.adaptiveCodecCounts[7], c.adaptiveCodecCounts[8], c.adaptiveCodecCounts[9],
                                c.adaptiveStatus.c_str(), c.adaptiveSearchTimeSec, c.adaptiveOptimizeTimeSec);
                }
            }
            ImGui::Text("Residual memory: %.1f KB | compressed core: %.1f KB | original grid: %.1f KB | original OBJ: %.1f KB",
                        m.residualBytes / 1024.0, m.totalCompressedBytes / 1024.0, m.uncompressedGridBytes / 1024.0, m.originalMeshBytes / 1024.0);
            ImGui::Text("Compression ratio: %.2fx vs grid | %.2fx vs mesh | GPU buffers: %.1f MB", m.compressionRatioVsGrid, m.compressionRatioVsMesh, rt.gpuMemoryBytes() / (1024.0 * 1024.0));
            double totalEvals = std::max(1.0, (double)st.pixels * (st.avgSteps + 6.0));
            ImGui::Text("Average SDF evaluation time: %.2f us (ray march %.2f ms, %.1f evals/pixel)", st.raymarchMs * 1000.0 / totalEvals, st.raymarchMs, st.avgSteps + 6.0);
            ImGui::Text("Ray-march: %.1f%% hits | avg iterations %.1f | converged %d/%d", st.hitRate * 100.0f, st.avgSteps, st.converged, st.pixels);
            ImGui::Text("Residual accesses/ray: %.2f | octree steps/ray: %.1f", st.avgResidualAccesses, (float)st.octreeSteps / std::max(st.pixels, 1));
            ImGui::Text("Material lab: refl rays %u (%u steps) | trans rays %u (%u steps, %u fallbacks, %u TIR bounces) | shadows %u (%u steps) | blended %u",
                        st.reflectionRays, st.reflectionSteps, st.transmissionRays, st.transmissionSteps, st.transmissionFallbacks, st.transmissionBounces,
                        st.shadowRays, st.shadowSteps, st.blendedPixels);
            ImGui::Text("GPU pass times: select %.2f ms, activate %.2f ms, march %.2f ms (total %.2f ms)", st.lodSelectMs, st.activateMs, st.raymarchMs, st.totalMs);
            const auto& v = asset.validation;
            ImGui::Text("Surface error: rms %.5f, max %.5f | normal err: %.2f deg | grad dev %.3f", v.surfaceRmsDisp, v.surfaceMaxDisp, v.normalMeanDeg, v.gradMagMeanDev);
            ImGui::Text("Screen-space error target: %.2f px | debug mode: %s", rcfg.targetPixelError, kDebugNames[std::clamp(rcfg.debugMode - 1, 0, 47)]);
            ImGui::Text("Topology: IoU %.4f | comps %d/%d | thin recall %.3f", v.occupancyIoU, v.refComponents, v.compComponents, v.thinFeatureRecall);
            if (asset.meta.targetSatisfiedFinest) ImGui::TextColored(ImVec4(0.4f, 1, 0.4f, 1), "Measured thresholds: SATISFIED");
            else ImGui::TextColored(ImVec4(1, 0.45f, 0.35f, 1), "Measured thresholds: UNSATISFIED");
        } else {
            ImGui::TextDisabled("No asset loaded. Use Compression panel to build or load an asset.");
        }
        ImGui::Text("Frame: %d | compression %.0f ms", frameCount, lastCompressMs);
    }
    ImGui::End();
}

void InteractiveEditor::drawFrame() {
    int fbW = 0, fbH = 0;
    glfwGetFramebufferSize(window, &fbW, &fbH);
    if (fbW == 0 || fbH == 0) return;
    windowW = fbW; windowH = fbH;
    int ctrlW = std::min(460, std::max(360, fbW / 3));

    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    buildUI(ctrlW);

    if (assetLoaded && (dirty || continuous || lodAnimPlaying)) {
        renderViewportAndUpload();
        if (!continuous) dirty = false;
    }

    // Viewport window covering the area to the right of the controls
    ImGui::SetNextWindowPos(ImVec2((float)ctrlW, 0), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2((float)(fbW - ctrlW), (float)fbH), ImGuiCond_Always);
    ImGui::Begin("Viewport", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoTitleBar);
    ImVec2 avail = ImGui::GetContentRegionAvail();
    if (assetLoaded && vtex.ds != VK_NULL_HANDLE) {
        float aspect = vtex.height > 0 ? (float)vtex.width / (float)vtex.height : 1.0f;
        ImVec2 imgSize = avail;
        if (avail.x / avail.y > aspect) imgSize.x = avail.y * aspect; else imgSize.y = avail.x / aspect;
        ImVec2 imgPos = ImVec2(ImGui::GetCursorScreenPos().x + (avail.x - imgSize.x) * 0.5f, ImGui::GetCursorScreenPos().y + (avail.y - imgSize.y) * 0.5f);
        bool compareBValid = compareViewMode != 0 && rtBLoaded && loadedBIdx == activeB && activeB >= 0 &&
                             activeB < (int)compareEntries.size() && activeB != activeA && vtexB.ds != VK_NULL_HANDLE;
        bool splitB = compareBValid && compareViewMode == 1;
        bool wipeB = compareBValid && compareViewMode == 2;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        std::string labelA = "A: " + std::string(activeA >= 0 && activeA < (int)compareEntries.size() ? compareEntries[activeA].name.c_str() : rt.asset().meta.algorithmName.c_str());
        if (splitB) {
            float halfW = imgSize.x * 0.5f;
            ImGui::SetCursorScreenPos(imgPos);
            ImGui::Image(ImTextureRef((ImTextureID)vtex.ds), ImVec2(halfW, imgSize.y), ImVec2(0, 0), ImVec2(0.5f, 1));
            ImGui::SetCursorScreenPos(ImVec2(imgPos.x + halfW, imgPos.y));
            ImGui::Image(ImTextureRef((ImTextureID)vtexB.ds), ImVec2(imgSize.x - halfW, imgSize.y), ImVec2(0.5f, 0), ImVec2(1, 1));
            dl->AddLine(ImVec2(imgPos.x + halfW, imgPos.y), ImVec2(imgPos.x + halfW, imgPos.y + imgSize.y), IM_COL32(255,255,255,220), 2.0f);
            dl->AddText(ImVec2(imgPos.x + 8, imgPos.y + 8), IM_COL32(240,240,240,255), labelA.c_str());
            std::string labelB = "B: " + compareEntries[activeB].name;
            dl->AddText(ImVec2(imgPos.x + halfW + 8, imgPos.y + 8), IM_COL32(240,240,240,255), labelB.c_str());
        } else if (wipeB) {
            ImGui::SetCursorScreenPos(imgPos);
            ImGui::Image(ImTextureRef((ImTextureID)vtex.ds), imgSize);
            float wx = std::clamp(compareWipe, 0.0f, 1.0f);
            float splitX = imgPos.x + imgSize.x * wx;
            if (wx < 0.999f) {
                ImGui::SetCursorScreenPos(ImVec2(splitX, imgPos.y));
                ImGui::Image(ImTextureRef((ImTextureID)vtexB.ds), ImVec2(imgSize.x * (1.0f - wx), imgSize.y), ImVec2(wx, 0), ImVec2(1, 1));
            }
            dl->AddLine(ImVec2(splitX, imgPos.y), ImVec2(splitX, imgPos.y + imgSize.y), IM_COL32(255,235,120,230), 2.0f);
            dl->AddText(ImVec2(imgPos.x + 8, imgPos.y + 8), IM_COL32(240,240,240,255), labelA.c_str());
            if (wx < 0.7f) {
                std::string labelB = "B: " + compareEntries[activeB].name;
                dl->AddText(ImVec2(splitX + 8, imgPos.y + 8), IM_COL32(240,240,240,255), labelB.c_str());
            }
        } else {
            ImGui::SetCursorScreenPos(imgPos);
            ImGui::Image(ImTextureRef((ImTextureID)vtex.ds), imgSize);
        }
        if (assetLoaded && rcfg.useLodInterpolation) {
            int maxL = std::max(lodAnimMaxLod, 0);
            float maxTime = (float)maxL;
            float t = std::clamp(rcfg.lodTime, 0.0f, maxTime);
            std::string overlay;
            if (maxL <= 0) overlay = "LOD animation: single LOD 0";
            else {
                int lodA = std::clamp((int)std::floor(t), 0, maxL);
                int lodB = std::min(lodA + 1, maxL);
                float alpha = (lodA < maxL) ? std::clamp(t - (float)lodA, 0.0f, 1.0f) : 0.0f;
                overlay = lodA >= maxL
                    ? fmt("LOD t = %.2f s | L%d finest", t, lodA)
                    : fmt("LOD t = %.2f s | L%d -> L%d | alpha %.2f", t, lodA, lodB, alpha);
            }
            float ty = imgPos.y + imgSize.y - 26.0f;
            dl->AddRectFilled(ImVec2(imgPos.x + 8, ty - 4), ImVec2(imgPos.x + 8 + ImGui::CalcTextSize(overlay.c_str()).x + 12, ty + 20), IM_COL32(5, 9, 18, 190), 4.0f);
            dl->AddText(ImVec2(imgPos.x + 14, ty), IM_COL32(69, 240, 208, 255), overlay.c_str());
        }
        // Mouse camera interaction + click picking (picking in single view)
        ImGuiIO& io = ImGui::GetIO();
        bool hovered = io.MousePos.x >= imgPos.x && io.MousePos.x < imgPos.x + imgSize.x && io.MousePos.y >= imgPos.y && io.MousePos.y < imgPos.y + imgSize.y;
        if (hovered && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 2.0f)) {
            orbitYaw += io.MouseDelta.x * 0.35f;
            orbitPitch = std::clamp(orbitPitch + io.MouseDelta.y * 0.25f, -85.0f, 85.0f);
            updateCameraFromOrbit(); dirty = true;
        }
        if (hovered && io.MouseWheel != 0.0f) {
            orbitDist = std::clamp(orbitDist * (1.0f - io.MouseWheel * 0.08f), 0.5f, 6.0f);
            updateCameraFromOrbit(); dirty = true;
        }
        if (hovered && !splitB && !wipeB && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !ImGui::IsMouseDragging(ImGuiMouseButton_Left, 2.0f)) {
            float u = (io.MousePos.x - imgPos.x) / imgSize.x;
            float v = (io.MousePos.y - imgPos.y) / imgSize.y;
            int px = std::clamp((int)(u * vtex.width), 0, vtex.width - 1);
            int py = std::clamp((int)(v * vtex.height), 0, vtex.height - 1);
            int node = -1, lod = 0;
            if (rt.inspectPixel(px, py, node, lod)) {
                selectedNode = node;
                status = fmt("Picked node %d (selected LOD %d) at pixel (%d,%d)", node, lod, px, py);
            }
        }
    } else {
        ImGui::TextWrapped("No compressed asset loaded. Use the Compression panel on the left to compress an OBJ or load an .sdfc asset.");
    }
    ImGui::End();

    ImGui::Render();

    // Acquire and render swapchain image
    vkDeviceWaitIdle(ctx.device);
    uint32_t imgIdx = 0;
    VkResult ar = vkAcquireNextImageKHR(ctx.device, sc.swapchain, UINT64_MAX, sc.semImgAvailable, VK_NULL_HANDLE, &imgIdx);
    if (ar == VK_ERROR_OUT_OF_DATE_KHR || ar == VK_SUBOPTIMAL_KHR) {
        if (!recreateSwapchain()) return;
        ImGui_ImplVulkan_SetMinImageCount(2);
        return;
    }
    vkResetCommandBuffer(sc.cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(sc.cmd, &bi));
    VkClearValue clear{};
    clear.color.float32[0] = 0.04f; clear.color.float32[1] = 0.05f; clear.color.float32[2] = 0.08f; clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rp.renderPass = sc.renderPass; rp.framebuffer = sc.framebuffers[imgIdx];
    rp.renderArea = {{0, 0}, sc.extent};
    rp.clearValueCount = 1; rp.pClearValues = &clear;
    vkCmdBeginRenderPass(sc.cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), sc.cmd);
    vkCmdEndRenderPass(sc.cmd);
    VK_CHECK(vkEndCommandBuffer(sc.cmd));

    vkResetFences(ctx.device, 1, &sc.fence);
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1; si.pWaitSemaphores = &sc.semImgAvailable; si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1; si.pCommandBuffers = &sc.cmd;
    si.signalSemaphoreCount = 1; si.pSignalSemaphores = &sc.semRenderFinished;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, sc.fence));
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &sc.semRenderFinished;
    pi.swapchainCount = 1; pi.pSwapchains = &sc.swapchain; pi.pImageIndices = &imgIdx;
    VkResult pr = vkQueuePresentKHR(ctx.queue, &pi);
    if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) { recreateSwapchain(); }
    vkWaitForFences(ctx.device, 1, &sc.fence, VK_TRUE, UINT64_MAX);
    frameCount++;
}

void InteractiveEditor::run() {
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        double now = glfwGetTime();
        float dt = (float)std::clamp(now - lastTime, 0.0, 0.1);
        lastTime = now;
        if (lodAnimPlaying && rcfg.useLodInterpolation && lodAnimMaxLod > 0) {
            float maxTime = (float)lodAnimMaxLod;
            rcfg.lodTime += dt;
            if (rcfg.lodTime >= maxTime) rcfg.lodTime = 0.0f;
            dirty = true;
        }
        drawFrame();
        if (autoCloseFrames >= 0 && frameCount >= autoCloseFrames) break;
    }
}

void InteractiveEditor::shutdown() {
    vkDeviceWaitIdle(ctx.device);
    destroyViewportTexture(vtex);
    destroyViewportTexture(vtexB);
    if (vtex.sampler) vkDestroySampler(ctx.device, vtex.sampler, nullptr);
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    destroySwapchain();
    if (sc.renderPass) vkDestroyRenderPass(ctx.device, sc.renderPass, nullptr);
    if (sc.semImgAvailable) vkDestroySemaphore(ctx.device, sc.semImgAvailable, nullptr);
    if (sc.semRenderFinished) vkDestroySemaphore(ctx.device, sc.semRenderFinished, nullptr);
    if (sc.fence) vkDestroyFence(ctx.device, sc.fence, nullptr);
    rt.destroy();
    if (rtBReady) rtB.destroy();
    if (compInit) comp.destroy();
    ctx.shutdown();
    if (window) glfwDestroyWindow(window);
    glfwTerminate();
}

} // namespace

int runInteractive(const std::string& assetPath, const std::string& inputPath,
                   const std::string& preset, int autoCloseFrames, const std::string& compareDir,
                   const std::string& compareView, const std::string& compareA, const std::string& compareB,
                   const std::string& lodMode, int manualLod, float targetPx, const RenderLabConfig& renderInit) {
    InteractiveEditor ed;
    ed.autoCloseFrames = autoCloseFrames;
    if (!ed.init(assetPath, inputPath, preset, compareDir, compareView, compareA, compareB, lodMode, manualLod, targetPx, renderInit)) { ed.shutdown(); return 1; }
    ed.run();
    ed.shutdown();
    return 0;
}

} // namespace sdfc
