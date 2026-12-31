// Isolated matched-cost GPU rendering benchmark (research-only; does not modify production).
// Compares hardware triangle rasterization against compute SDF raymarching under the same
// camera, resolution, legacy shading, fog, gamma and output format used by sdfc compare.
#include "core/Vulkan.hpp"
#include "core/Png.hpp"
#include "mesh/Mesh.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace sdfc;

struct CameraDesc { float yaw, pitch, dist, fov; };
struct CamBasis {
    Vec3 pos, target, up, fwd, right, camUp;
    float tanHalf;
};
struct PushCam {
    float camPosTan[4];
    float camFwd[4];
    float camRight[4];
    float camUp[4];
    float imgInfo[4];
};
static_assert(sizeof(PushCam) == 80);
struct PushSDF {
    float camPosTan[4];
    float camFwd[4];
    float camRight[4];
    float camUp[4];
    float gridMin[4];
    float gridMax[4];
    float params[4];
    float extra[4];
};
static_assert(sizeof(PushSDF) == 128);

static double nowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static CamBasis makeCamera(const CameraDesc& d) {
    CamBasis c;
    float yr = radians(d.yaw), pr = radians(d.pitch);
    c.target = Vec3{0, 0, 0};
    c.up = Vec3{0, 1, 0};
    c.pos = c.target + Vec3{std::cos(pr) * std::sin(yr), std::sin(pr), std::cos(pr) * std::cos(yr)} * d.dist;
    c.fwd = normalize(c.target - c.pos);
    c.right = normalize(cross(c.fwd, c.up));
    c.camUp = normalize(cross(c.right, c.fwd));
    c.tanHalf = std::tan(radians(std::max(d.fov, 1.0f)) * 0.5f);
    return c;
}

static PushCam makePushCam(const CamBasis& c, int w, int h) {
    PushCam p{};
    float pos[4] = {c.pos.x, c.pos.y, c.pos.z, c.tanHalf};
    float fwd[4] = {c.fwd.x, c.fwd.y, c.fwd.z, 0};
    float right[4] = {c.right.x, c.right.y, c.right.z, 0};
    float up[4] = {c.camUp.x, c.camUp.y, c.camUp.z, 0};
    float info[4] = {(float)w, (float)h, (float)w / (float)h, 0};
    std::memcpy(p.camPosTan, pos, 16); std::memcpy(p.camFwd, fwd, 16);
    std::memcpy(p.camRight, right, 16); std::memcpy(p.camUp, up, 16);
    std::memcpy(p.imgInfo, info, 16);
    return p;
}

static PushSDF makePushSDF(const CamBasis& c, int w, int h, int dim, const Vec3& mn, const Vec3& mx,
                           float stepScale, float eps, int maxSteps, float extra0 = 0, float extra1 = 0) {
    PushSDF p{};
    float pos[4] = {c.pos.x, c.pos.y, c.pos.z, c.tanHalf};
    float fwd[4] = {c.fwd.x, c.fwd.y, c.fwd.z, 0};
    float right[4] = {c.right.x, c.right.y, c.right.z, 0};
    float up[4] = {c.camUp.x, c.camUp.y, c.camUp.z, 0};
    float gmin[4] = {mn.x, mn.y, mn.z, (float)dim};
    float gmax[4] = {mx.x, mx.y, mx.z, (float)maxSteps};
    float par[4] = {stepScale, eps, (float)w, (float)h};
    float ex[4] = {extra0, extra1, 0, 0};
    std::memcpy(p.camPosTan, pos, 16); std::memcpy(p.camFwd, fwd, 16);
    std::memcpy(p.camRight, right, 16); std::memcpy(p.camUp, up, 16);
    std::memcpy(p.gridMin, gmin, 16); std::memcpy(p.gridMax, gmax, 16);
    std::memcpy(p.params, par, 16); std::memcpy(p.extra, ex, 16);
    return p;
}

// ---------- File helpers / FLDD dense grid parser ----------
static std::vector<uint8_t> readFileBytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    size_t n = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint8_t> b(n); f.read((char*)b.data(), (std::streamsize)n); return b;
}

struct DenseGridData { int dim = 0; Vec3 mn{}, mx{}; std::vector<float> grid; };

static DenseGridData parseDenseGridFromSdfc(const std::string& path) {
    auto b = readFileBytes(path);
    if (b.size() < 20 || std::memcmp(b.data(), "SDFC", 4) != 0) throw std::runtime_error("not an SDFC file: " + path);
    size_t pos = 20;
    auto u32 = [&](const std::vector<uint8_t>& p, size_t off) { uint32_t v; std::memcpy(&v, p.data() + off, 4); return v; };
    auto u64 = [&](const std::vector<uint8_t>& p, size_t off) { uint64_t v; std::memcpy(&v, p.data() + off, 8); return v; };
    auto f32 = [&](const std::vector<uint8_t>& p, size_t off) { float v; std::memcpy(&v, p.data() + off, 4); return v; };
    while (pos + 16 <= b.size()) {
        char tag[5] = {0}; std::memcpy(tag, b.data() + pos, 4);
        uint64_t len = u64(b, pos + 8);
        size_t pay = pos + 16;
        if (pay + len > b.size()) break;
        if (std::strcmp(tag, "DDLF") == 0) { // FLDD bytes are stored reversed
            std::vector<uint8_t> p(b.begin() + (ptrdiff_t)pay, b.begin() + (ptrdiff_t)(pay + len));
            uint32_t alg = u32(p, 0), etype = u32(p, 4);
            int dim = (int)u32(p, 8);
            Vec3 mn{f32(p, 12), f32(p, 16), f32(p, 20)};
            Vec3 mx{f32(p, 24), f32(p, 28), f32(p, 32)};
            size_t off = 88; // zlibMode/gpuWordCount/headerCount start after u64 fields
            uint32_t zlibMode = u32(p, off), gpuWords = u32(p, off + 4), headerWords = u32(p, off + 8);
            size_t hdr = off + 12;
            if (zlibMode != 0) throw std::runtime_error("zlib FLDD not supported in this standalone parser");
            if (headerWords < 16) throw std::runtime_error("invalid FLDD header");
            size_t dataOff = hdr + headerWords * 4;
            if (etype != 1) throw std::runtime_error("only dense FP32 FLDD (evaluator 1) supported; got " + std::to_string(etype));
            size_t n = (size_t)dim * dim * dim;
            if (dataOff + n * 4 > p.size()) throw std::runtime_error("truncated dense grid");
            DenseGridData out; out.dim = dim; out.mn = mn; out.mx = mx; out.grid.resize(n);
            std::memcpy(out.grid.data(), p.data() + dataOff, n * 4);
            return out;
        }
        pos = pay + (size_t)len;
    }
    throw std::runtime_error("FLDD section not found in " + path);
}

// ---------- RAW Vulkan helpers ----------
static void createImage2D(VulkanContext& ctx, int w, int h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                          VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D; ii.format = fmt; ii.extent = {(uint32_t)w, (uint32_t)h, 1};
    ii.mipLevels = 1; ii.arrayLayers = 1; ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL; ii.usage = usage; ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &img));
    VkMemoryRequirements req; vkGetImageMemoryRequirements(ctx.device, img, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size; ai.memoryTypeIndex = ctx.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &mem));
    VK_CHECK(vkBindImageMemory(ctx.device, img, mem, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = fmt;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &view));
}

static VkShaderModule createShaderModule(VulkanContext& ctx, const std::string& path) {
    auto code = readSpirv(path);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = code.size() * 4; ci.pCode = code.data();
    VkShaderModule m; VK_CHECK(vkCreateShaderModule(ctx.device, &ci, nullptr, &m)); return m;
}

// ---------- Mesh GPU buffers ----------
struct MeshGPU {
    GpuBuffer vb, ib;
    uint32_t indexCount = 0;
    uint64_t vertexBytes = 0, indexBytes = 0;
    int vertexCount = 0, triangleCount = 0;
    void create(VulkanContext& ctx, const MeshData& mesh) {
        vertexCount = (int)mesh.vertices.size();
        triangleCount = (int)(mesh.indices.size() / 3);
        std::vector<float> data; data.reserve((size_t)vertexCount * 6);
        for (int i = 0; i < vertexCount; ++i) {
            const Vec3& p = mesh.vertices[i];
            const Vec3& n = i < (int)mesh.vertexNormals.size() ? mesh.vertexNormals[i] : Vec3{0, 1, 0};
            data.push_back(p.x); data.push_back(p.y); data.push_back(p.z);
            data.push_back(n.x); data.push_back(n.y); data.push_back(n.z);
        }
        // after hole closing MeshData vertices/indices are authoritative; rebuild normals if missing
        std::vector<uint32_t> idx = mesh.indices;
        indexCount = (uint32_t)idx.size();
        vertexBytes = data.size() * sizeof(float);
        indexBytes = idx.size() * sizeof(uint32_t);
        vb.create(ctx, vertexBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, data.data());
        ib.create(ctx, indexBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, idx.data());
    }
    void destroy(VulkanContext& ctx) { vb.destroy(ctx); ib.destroy(ctx); }
};

// ---------- Offscreen hardware rasterizer ----------
class RasterRenderer {
public:
    VulkanContext* ctx = nullptr;
    int W = 0, H = 0;
    VkRenderPass renderPass = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    VkImage colorImage = VK_NULL_HANDLE, depthImage = VK_NULL_HANDLE;
    VkDeviceMemory colorMem = VK_NULL_HANDLE, depthMem = VK_NULL_HANDLE;
    VkImageView colorView = VK_NULL_HANDLE, depthView = VK_NULL_HANDLE;
    VkPipeline bgPipeline = VK_NULL_HANDLE, meshPipeline = VK_NULL_HANDLE;
    VkPipelineLayout bgLayout = VK_NULL_HANDLE, meshLayout = VK_NULL_HANDLE;
    GpuBuffer readback;

    VkPipelineLayout makeLayout() {
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, (uint32_t)sizeof(PushCam)};
        VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        ci.pushConstantRangeCount = 1; ci.pPushConstantRanges = &pcr;
        VkPipelineLayout l; VK_CHECK(vkCreatePipelineLayout(ctx->device, &ci, nullptr, &l)); return l;
    }

    void init(VulkanContext& c, int w, int h, const std::string& shaderDir) {
        ctx = &c; W = w; H = h;
        createImage2D(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                      colorImage, colorMem, colorView);
        createImage2D(c, W, H, VK_FORMAT_D32_SFLOAT,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
                      depthImage, depthMem, depthView);
        readback.create(c, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        // Render pass
        VkAttachmentDescription att[2]{};
        att[0].format = VK_FORMAT_R8G8B8A8_UNORM; att[0].samples = VK_SAMPLE_COUNT_1_BIT;
        att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL; att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att[1].format = VK_FORMAT_D32_SFLOAT; att[1].samples = VK_SAMPLE_COUNT_1_BIT;
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; att[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL; att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{}; sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1; sub.pColorAttachments = &cref; sub.pDepthStencilAttachment = &dref;
        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL; dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.srcAccessMask = 0; dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        VkSubpassDependency deps[2]{};
        deps[0] = dep;
        deps[1].srcSubpass = 0; deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        deps[1].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        VkRenderPassCreateInfo rci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rci.attachmentCount = 2; rci.pAttachments = att; rci.subpassCount = 1; rci.pSubpasses = &sub;
        rci.dependencyCount = 2; rci.pDependencies = deps;
        VK_CHECK(vkCreateRenderPass(c.device, &rci, nullptr, &renderPass));
        VkImageView views[2] = {colorView, depthView};
        VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fci.renderPass = renderPass; fci.attachmentCount = 2; fci.pAttachments = views; fci.width = W; fci.height = H; fci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(c.device, &fci, nullptr, &framebuffer));
        // Pipelines
        VkShaderModule bgv = createShaderModule(c, shaderDir + "/bg.vert.spv");
        VkShaderModule bgf = createShaderModule(c, shaderDir + "/bg.frag.spv");
        VkShaderModule mv = createShaderModule(c, shaderDir + "/mesh.vert.spv");
        VkShaderModule mf = createShaderModule(c, shaderDir + "/mesh.frag.spv");
        auto makePipe = [&](VkShaderModule vs, VkShaderModule fs, bool isMesh, bool depthTest, VkCullModeFlags cull,
                            VkFrontFace front, VkPipelineLayout layout) -> VkPipeline {
            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vs; stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fs; stages[1].pName = "main";
            VkVertexInputBindingDescription vbind{0, 24, VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription vattr[2]{};
            vattr[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
            vattr[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            if (isMesh) { vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &vbind;
                          vi.vertexAttributeDescriptionCount = 2; vi.pVertexAttributeDescriptions = vattr; }
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
            ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            VkViewport vp{0, 0, (float)W, (float)H, 0, 1};
            VkRect2D sc{{0, 0}, {(uint32_t)W, (uint32_t)H}};
            VkPipelineViewportStateCreateInfo vpst{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            vpst.viewportCount = 1; vpst.pViewports = &vp; vpst.scissorCount = 1; vpst.pScissors = &sc;
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = cull; rs.frontFace = front; rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = depthTest ? VK_TRUE : VK_FALSE;
            ds.depthWriteEnable = depthTest ? VK_TRUE : VK_FALSE;
            ds.depthCompareOp = VK_COMPARE_OP_LESS;
            VkPipelineColorBlendAttachmentState cba{};
            cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb.attachmentCount = 1; cb.pAttachments = &cba;
            VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            pci.stageCount = 2; pci.pStages = stages; pci.pVertexInputState = &vi; pci.pInputAssemblyState = &ia;
            pci.pViewportState = &vpst; pci.pRasterizationState = &rs; pci.pMultisampleState = &ms;
            pci.pDepthStencilState = &ds; pci.pColorBlendState = &cb; pci.layout = layout; pci.renderPass = renderPass;
            VkPipeline p; VK_CHECK(vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
            return p;
        };
        bgLayout = makeLayout(); meshLayout = makeLayout();
        bgPipeline = makePipe(bgv, bgf, false, false, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, bgLayout);
        meshPipeline = makePipe(mv, mf, true, true, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, meshLayout);
        vkDestroyShaderModule(c.device, bgv, nullptr); vkDestroyShaderModule(c.device, bgf, nullptr);
        vkDestroyShaderModule(c.device, mv, nullptr); vkDestroyShaderModule(c.device, mf, nullptr);
    }

    void destroy() {
        if (!ctx) return;
        vkDeviceWaitIdle(ctx->device);
        if (bgPipeline) vkDestroyPipeline(ctx->device, bgPipeline, nullptr);
        if (meshPipeline) vkDestroyPipeline(ctx->device, meshPipeline, nullptr);
        if (bgLayout) vkDestroyPipelineLayout(ctx->device, bgLayout, nullptr);
        if (meshLayout) vkDestroyPipelineLayout(ctx->device, meshLayout, nullptr);
        if (framebuffer) vkDestroyFramebuffer(ctx->device, framebuffer, nullptr);
        if (renderPass) vkDestroyRenderPass(ctx->device, renderPass, nullptr);
        if (colorView) vkDestroyImageView(ctx->device, colorView, nullptr);
        if (depthView) vkDestroyImageView(ctx->device, depthView, nullptr);
        if (colorImage) vkDestroyImage(ctx->device, colorImage, nullptr);
        if (depthImage) vkDestroyImage(ctx->device, depthImage, nullptr);
        if (colorMem) vkFreeMemory(ctx->device, colorMem, nullptr);
        if (depthMem) vkFreeMemory(ctx->device, depthMem, nullptr);
        readback.destroy(*ctx);
        ctx = nullptr;
    }

    void renderFrames(const MeshGPU& mesh, const CamBasis& cam, int repeats, std::vector<uint8_t>* pixels, double* gpuMs) {
        if (repeats < 1) repeats = 1;
        VkCommandBuffer cmd = ctx->beginSingleTime();
        {
            VkImageMemoryBarrier tb[2]{};
            tb[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            tb[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            tb[0].srcAccessMask = 0; tb[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
            tb[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; tb[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            tb[0].srcQueueFamilyIndex = tb[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            tb[0].image = colorImage; tb[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            tb[1].srcAccessMask = 0; tb[1].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
            tb[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; tb[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            tb[1].srcQueueFamilyIndex = tb[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            tb[1].image = depthImage; tb[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                                 0, 0, nullptr, 0, nullptr, 2, tb);
        }
        ctx->resetTimestamps(cmd, 2);
        ctx->writeTimestamp(cmd, 0);
        PushCam pc = makePushCam(cam, W, H);
        for (int r = 0; r < repeats; ++r) {
            VkClearValue clears[2]{};
            clears[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
            clears[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rpbi.renderPass = renderPass; rpbi.framebuffer = framebuffer;
            rpbi.renderArea = {{0, 0}, {(uint32_t)W, (uint32_t)H}};
            rpbi.clearValueCount = 2; rpbi.pClearValues = clears;
            vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bgPipeline);
            vkCmdPushConstants(cmd, bgLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, meshPipeline);
            vkCmdPushConstants(cmd, meshLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &mesh.vb.buffer, &off);
            vkCmdBindIndexBuffer(cmd, mesh.ib.buffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
            vkCmdEndRenderPass(cmd);
        }
        ctx->writeTimestamp(cmd, 1);
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT; ib.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL; ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = colorImage; ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {(uint32_t)W, (uint32_t)H, 1};
        vkCmdCopyImageToBuffer(cmd, colorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer, 1, &region);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        ctx->endSingleTime(cmd);
        if (gpuMs) {
            std::vector<double> t;
            ctx->readTimestamps(0, 2, t);
            *gpuMs = (t.size() == 2) ? std::max(0.0, t[1] - t[0]) / (double)repeats : 0.0;
        }
        if (pixels) {
            pixels->resize((size_t)W * H * 4);
            std::memcpy(pixels->data(), readback.mapped, pixels->size());
        }
    }
};

// ---------- Compute SDF runner ----------
class SdfRunner {
public:
    VulkanContext* ctx = nullptr;
    int W = 0, H = 0;
    ComputePipeline pipe;
    VkDescriptorSet set = VK_NULL_HANDLE;
    GpuBuffer pixelsBuf;
    GpuBuffer statsBuf;
    bool isTexture = false;

    void initBuffer(VulkanContext& c, int w, int h, const std::string& spv, const std::vector<float>& grid) {
        ctx = &c; W = w; H = h; isTexture = false;
        pixelsBuf.create(c, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        GpuBuffer gridBuf;
        gridBuf.create(c, grid.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, grid.data());
        pipe.create(c, spv, {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, sizeof(PushSDF));
        DescriptorWriter dw(c); set = dw.allocate(pipe.setLayout);
        dw.buffer(0, pixelsBuf).buffer(1, gridBuf);
        gridBuf.destroy(c); // descriptor retains buffer handle; must keep alive! moved below
        throw std::runtime_error("internal: grid buffer must remain alive");
    }

    GpuBuffer gridBuf;
    void initBufferKeep(VulkanContext& c, int w, int h, const std::string& spv, const std::vector<float>& grid) {
        ctx = &c; W = w; H = h; isTexture = false;
        pixelsBuf.create(c, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        statsBuf.create(c, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        gridBuf.create(c, grid.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, grid.data());
        pipe.create(c, spv, {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, sizeof(PushSDF));
        DescriptorWriter dw(c); set = dw.allocate(pipe.setLayout);
        dw.buffer(0, pixelsBuf).buffer(1, gridBuf).buffer(2, statsBuf);
    }

    void initOnlyPixels(VulkanContext& c, int w, int h, const std::string& spv, bool textureBinding) {
        ctx = &c; W = w; H = h; isTexture = textureBinding;
        pixelsBuf.create(c, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        statsBuf.create(c, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        std::vector<DescriptorBinding> bindings{{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}};
        if (textureBinding) bindings.push_back({1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});
        else bindings.push_back({1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});
        bindings.push_back({2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});
        pipe.create(c, spv, bindings, sizeof(PushSDF));
        DescriptorWriter dw(c); set = dw.allocate(pipe.setLayout);
        dw.buffer(0, pixelsBuf).buffer(2, statsBuf);
        if (!textureBinding) {
            // For analytic/buffer-only shaders binding 1 is unused in GLSL; no descriptor write needed.
        }
    }

    void bindTexture(VkImageView view, VkSampler sampler) {
        DescriptorWriter dw(*ctx); dw.reuse(set).image(1, view, sampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    }

    void collectStats(double& hitFraction, double& avgStepsAll, double& avgStepsHit, double& avgEvalsHit) {
        hitFraction = avgStepsAll = avgStepsHit = avgEvalsHit = 0.0;
        const uint32_t* st = (const uint32_t*)statsBuf.mapped;
        if (!st) return;
        double sumAll = 0, sumHit = 0; int hits = 0;
        int total = W * H;
        for (int i = 0; i < total; ++i) {
            uint32_t v = st[i];
            int steps = (int)(v & 0xFFFFu);
            bool hit = (v & 0x10000u) != 0;
            sumAll += steps;
            if (hit) { hits++; sumHit += steps; }
        }
        hitFraction = (double)hits / (double)std::max(total, 1);
        avgStepsAll = sumAll / (double)std::max(total, 1);
        avgStepsHit = hits > 0 ? sumHit / (double)hits : 0.0;
        avgEvalsHit = hits > 0 ? (sumHit + 4.0 * hits) / (double)hits : 0.0;
    }

    void destroy() {
        if (!ctx) return;
        vkDeviceWaitIdle(ctx->device);
        pipe.destroy(*ctx); pixelsBuf.destroy(*ctx); statsBuf.destroy(*ctx);
        if (gridBuf.buffer) gridBuf.destroy(*ctx);
        ctx = nullptr;
    }

    void dispatchFrames(const PushSDF& pc, int repeats, std::vector<uint8_t>* pixels, double* gpuMs, bool collectStats = false) {
        if (repeats < 1) repeats = 1;
        VkCommandBuffer cmd = ctx->beginSingleTime();
        ctx->resetTimestamps(cmd, 2);
        ctx->writeTimestamp(cmd, 0);
        pipe.bind(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &set, 0, nullptr);
        PushSDF pc2 = pc;
        if (collectStats) pc2.extra[2] = 1.0f;
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
        for (int r = 0; r < repeats; ++r) {
            pipe.dispatch(cmd, (uint32_t)((W + 7) / 8), (uint32_t)((H + 7) / 8), 1);
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
        }
        ctx->writeTimestamp(cmd, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        ctx->endSingleTime(cmd);
        if (gpuMs) {
            std::vector<double> t;
            ctx->readTimestamps(0, 2, t);
            *gpuMs = (t.size() == 2) ? std::max(0.0, t[1] - t[0]) / (double)repeats : 0.0;
        }
        if (pixels) {
            pixels->resize((size_t)W * H * 4);
            std::memcpy(pixels->data(), pixelsBuf.mapped, pixels->size());
        }
    }
};

// ---------- 3D texture SDF execution representation ----------
struct Texture3D {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    uint64_t bytes = 0;
    double uploadMs = 0.0;
};

static uint16_t floatToHalf(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13);
    return (uint16_t)h;
}

static void transitionImage(VkCommandBuffer cmd, VkImage img, VkImageLayout oldL, VkImageLayout newL,
                            VkImageAspectFlags aspect, VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
                            VkAccessFlags srcAccess, VkAccessFlags dstAccess, uint32_t layers = 1) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = oldL; b.newLayout = newL; b.srcAccessMask = srcAccess; b.dstAccessMask = dstAccess;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img; b.subresourceRange = {aspect, 0, 1, 0, layers};
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

static Texture3D createGridTexture3D(VulkanContext& ctx, const std::vector<float>& grid, int dim, bool half) {
    double t0 = nowMs();
    Texture3D t;
    VkFormat fmt = half ? VK_FORMAT_R16_SFLOAT : VK_FORMAT_R32_SFLOAT;
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_3D; ii.format = fmt; ii.extent = {(uint32_t)dim, (uint32_t)dim, (uint32_t)dim};
    ii.mipLevels = 1; ii.arrayLayers = 1; ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL; ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &t.image));
    VkMemoryRequirements req; vkGetImageMemoryRequirements(ctx.device, t.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size; ai.memoryTypeIndex = ctx.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &t.mem));
    VK_CHECK(vkBindImageMemory(ctx.device, t.image, t.mem, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = t.image; vi.viewType = VK_IMAGE_VIEW_TYPE_3D; vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &t.view));
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = VK_FILTER_LINEAR; si.minFilter = VK_FILTER_LINEAR; si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VK_CHECK(vkCreateSampler(ctx.device, &si, nullptr, &t.sampler));
    size_t n = grid.size();
    std::vector<uint8_t> upload;
    if (half) {
        upload.resize(n * 2);
        auto* h = reinterpret_cast<uint16_t*>(upload.data());
        for (size_t i = 0; i < n; ++i) h[i] = floatToHalf(grid[i]);
        t.bytes = n * 2;
    } else {
        upload.resize(n * 4);
        std::memcpy(upload.data(), grid.data(), n * 4);
        t.bytes = n * 4;
    }
    GpuBuffer staging;
    staging.create(ctx, upload.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, upload.data());
    VkCommandBuffer cmd = ctx.beginSingleTime();
    transitionImage(cmd, t.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {(uint32_t)dim, (uint32_t)dim, (uint32_t)dim};
    vkCmdCopyBufferToImage(cmd, staging.buffer, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    transitionImage(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    ctx.endSingleTime(cmd);
    staging.destroy(ctx);
    t.uploadMs = nowMs() - t0;
    return t;
}

static void destroyTexture3D(VulkanContext& ctx, Texture3D& t) {
    vkDeviceWaitIdle(ctx.device);
    if (t.sampler) vkDestroySampler(ctx.device, t.sampler, nullptr);
    if (t.view) vkDestroyImageView(ctx.device, t.view, nullptr);
    if (t.image) vkDestroyImage(ctx.device, t.image, nullptr);
    if (t.mem) vkFreeMemory(ctx.device, t.mem, nullptr);
    t = Texture3D{};
}

// ---------- Torus mesh generator (matching analytic torus SDF R=0.35, r=0.15 around Y) ----------
static MeshData makeTorusMesh(int rings, int segs, float R = 0.35f, float r = 0.15f) {
    MeshData m;
    int nv = (rings + 1) * (segs + 1);
    m.vertices.resize(nv);
    m.vertexNormals.resize(nv);
    for (int i = 0; i <= rings; ++i) {
        float u = 2.0f * 3.14159265358979323846f * (float)i / (float)rings;
        for (int j = 0; j <= segs; ++j) {
            float v = 2.0f * 3.14159265358979323846f * (float)j / (float)segs;
            int idx = i * (segs + 1) + j;
            float cu = std::cos(u), su = std::sin(u), cv = std::cos(v), sv = std::sin(v);
            float rr = R + r * cv;
            m.vertices[idx] = Vec3{rr * cu, r * sv, rr * su};
            m.vertexNormals[idx] = normalize(Vec3{cv * cu, sv, cv * su});
        }
    }
    for (int i = 0; i < rings; ++i) {
        for (int j = 0; j < segs; ++j) {
            uint32_t a = (uint32_t)(i * (segs + 1) + j);
            uint32_t b = (uint32_t)((i + 1) * (segs + 1) + j);
            uint32_t c = (uint32_t)(i * (segs + 1) + j + 1);
            uint32_t d = (uint32_t)((i + 1) * (segs + 1) + j + 1);
            m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
            m.indices.push_back(c); m.indices.push_back(b); m.indices.push_back(d);
        }
    }
    m.vertexCount = (int)m.vertices.size();
    m.triangleCount = (int)(m.indices.size() / 3);
    return m;
}

struct TimingStats { double mean = 0, median = 0, min = 1e9, max = 0; };
static TimingStats summarize(std::vector<double> v) {
    TimingStats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.min = v.front(); s.max = v.back(); s.median = v[v.size() / 2];
    double sum = 0; for (double x : v) sum += x; s.mean = sum / v.size();
    return s;
}

struct BenchResult {
    std::string name;
    std::string representation;
    std::string image;
    int width = 0, height = 0;
    double gpuMeanMs = 0, gpuMedianMs = 0, gpuMinMs = 0;
    int frames = 0;
    uint64_t storageBytes = 0;
    uint64_t uploadBytes = 0;
    double uploadPrepareMs = 0;
    uint64_t triangles = 0;
    double hit_fraction = 0.0;
    double avg_ray_steps = 0.0;
    double avg_ray_steps_hit = 0.0;
    double avg_sdf_evals_hit = 0.0;
    double upload_prepare_ms_recorded = 0.0;
};

static double runTimedMesh(RasterRenderer& rr, const MeshGPU& mg, const CamBasis& cam, int frames, std::vector<uint8_t>* out) {
    rr.renderFrames(mg, cam, 4, nullptr, nullptr); // warmup
    std::vector<double> times;
    for (int b = 0; b < 5; ++b) {
        double t = 0;
        std::vector<uint8_t> px;
        rr.renderFrames(mg, cam, frames, (b == 4 && out) ? out : nullptr, &t);
        times.push_back(t);
    }
    return summarize(times).min;
}

static double runTimedSDF(SdfRunner& sr, const PushSDF& pc, int frames, std::vector<uint8_t>* out,
                          double* hitFrac = nullptr, double* avgStepsAll = nullptr,
                          double* avgStepsHit = nullptr, double* avgEvalsHit = nullptr) {
    bool dbg = std::getenv("MB_DEBUG") != nullptr;
    if (dbg) std::cerr << "  sdf warmup tex=" << sr.isTexture << "\n" << std::flush;
    sr.dispatchFrames(pc, 4, nullptr, nullptr); // warmup
    std::vector<double> times;
    for (int b = 0; b < 5; ++b) {
        if (dbg) std::cerr << "  sdf batch " << b << " tex=" << sr.isTexture << "\n" << std::flush;
        double t = 0;
        std::vector<uint8_t> px;
        sr.dispatchFrames(pc, frames, (b == 4 && out) ? out : nullptr, &t);
        times.push_back(t);
    }
    if (dbg) std::cerr << "  sdf stats pass tex=" << sr.isTexture << "\n" << std::flush;
    // separate non-timed statistics pass (steps + 4 normal taps per hit)
    sr.dispatchFrames(pc, 1, nullptr, nullptr, true);
    if (dbg) std::cerr << "  sdf done tex=" << sr.isTexture << "\n" << std::flush;
    if (hitFrac) sr.collectStats(*hitFrac, *avgStepsAll, *avgStepsHit, *avgEvalsHit);
    return summarize(times).min;
}

static std::string jsonEscape(const std::string& s) {
    std::string o;
    for (char c : s) { if (c == '\\' || c == '"') o.push_back('\\'); o.push_back(c); }
    return o;
}

int main(int argc, char** argv) {
    try {
        std::string meshPath = "rabbit.obj", sdfcPath = "assets/algorithms/none.sdfc";
        std::string shaderDir = "tools/report_prototypes/matched_rendering/shaders";
        std::string outDir = "/tmp/opencode/matched_rendering";
        int W = 640, H = 480;
        int frames = 7;
        bool useValidation = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() { if (i + 1 >= argc) throw std::runtime_error("missing arg for " + a); return std::string(argv[++i]); };
            if (a == "--mesh") meshPath = next();
            else if (a == "--sdfc") sdfcPath = next();
            else if (a == "--shaders") shaderDir = next();
            else if (a == "--out-dir") outDir = next();
            else if (a == "--width") W = std::stoi(next());
            else if (a == "--height") H = std::stoi(next());
            else if (a == "--frames") frames = std::stoi(next());
            else if (a == "--validation") { useValidation = true; }
            else throw std::runtime_error("unknown arg " + a);
        }
        std::filesystem::create_directories(outDir);
        std::filesystem::create_directories(outDir + "/images");
        std::filesystem::create_directories(outDir + "/json");
        VulkanContext ctx;
        ctx.init(false, nullptr, useValidation, shaderDir);
        std::cout << "Device: " << ctx.deviceName << " timestamps=" << (int)ctx.hasTimestamps
                  << " periodNs=" << ctx.timestampPeriodNs << "\n";

        DenseGridData grid = parseDenseGridFromSdfc(sdfcPath);
        std::cout << "Loaded FLDD dense grid dim=" << grid.dim << " bounds=(" << grid.mn.x << "," << grid.mn.y << "," << grid.mn.z
                  << ")-(" << grid.mx.x << "," << grid.mx.y << "," << grid.mx.z << ") floats=" << grid.grid.size() << "\n";
        MeshData mesh = loadObjMesh(meshPath, true, 1.0f);
        std::cout << "Loaded mesh " << meshPath << " vertices=" << mesh.vertices.size() << " triangles=" << mesh.triangleCount << "\n";

        RasterRenderer rr;
        double tInit0 = nowMs();
        rr.init(ctx, W, H, shaderDir);
        double rasterInitMs = nowMs() - tInit0;
        // Warm the Vulkan queue/driver once so preparation timings are not polluted by first-submit setup.
        { VkCommandBuffer warmCmd = ctx.beginSingleTime(); ctx.endSingleTime(warmCmd); }
        MeshGPU rabbitGpu;
        double tMesh0 = nowMs();
        rabbitGpu.create(ctx, mesh);
        double meshUploadMs = nowMs() - tMesh0;

        // Dense buffer SDF runner
        SdfRunner sdfBuf;
        double tBuf0 = nowMs();
        sdfBuf.initBufferKeep(ctx, W, H, shaderDir + "/sdf_buffer.comp.spv", grid.grid);
        double sdfBufferInitMs = nowMs() - tBuf0;

        // Texture SDF runner (R16_SFLOAT execution representation)
        Texture3D tex16 = createGridTexture3D(ctx, grid.grid, grid.dim, true);
        SdfRunner sdfTex16;
        double tTexInit0 = nowMs();
        sdfTex16.initOnlyPixels(ctx, W, H, shaderDir + "/sdf_texture.comp.spv", true);
        sdfTex16.bindTexture(tex16.view, tex16.sampler);
        double sdfTextureInitMs = nowMs() - tTexInit0;

        // Sustained GPU clock warm-up before timing (shared integrated GPU has dynamic clocks).
        {
            CamBasis wcam = makeCamera({35.0f, 18.0f, 2.2f, 45.0f});
            PushSDF wp = makePushSDF(wcam, W, H, grid.dim, grid.mn, grid.mx, 0.85f, 0.00015f, 192);
            rr.renderFrames(rabbitGpu, wcam, 1200, nullptr, nullptr);
            sdfBuf.dispatchFrames(wp, 600, nullptr, nullptr);
            sdfTex16.dispatchFrames(wp, 600, nullptr, nullptr);
        }
        // Camera variations
        std::vector<std::pair<std::string, CameraDesc>> cams = {
            {"medium", {35.0f, 18.0f, 2.2f, 45.0f}},
            {"close", {35.0f, 18.0f, 1.45f, 45.0f}},
            {"distant", {35.0f, 18.0f, 3.4f, 45.0f}},
            {"grazing", {70.0f, 5.0f, 2.2f, 45.0f}},
            {"back", {215.0f, 18.0f, 2.2f, 45.0f}},
        };

        std::vector<BenchResult> rabbitRows;
        for (auto& [cname, cd] : cams) {
            CamBasis cam = makeCamera(cd);
            PushSDF p = makePushSDF(cam, W, H, grid.dim, grid.mn, grid.mx, 0.85f, 0.00015f, 192);
            // mesh
            std::vector<uint8_t> meshPx;
            double meshMs = runTimedMesh(rr, rabbitGpu, cam, frames, &meshPx);
            if (cname == "medium") writePngRGBA(outDir + "/images/rabbit_mesh_medium.png", W, H, meshPx.data());
            BenchResult rb; rb.name = "rabbit_" + cname; rb.representation = "mesh_raster"; rb.width = W; rb.height = H;
            rb.gpuMeanMs = rb.gpuMedianMs = meshMs; rb.frames = frames;
            rb.storageBytes = (uint64_t)std::filesystem::file_size(meshPath);
            rb.uploadBytes = rabbitGpu.vertexBytes + rabbitGpu.indexBytes;
            rb.triangles = rabbitGpu.triangleCount;
            { double hit=0; for (size_t pi=3; pi<meshPx.size(); pi+=4) if (meshPx[pi] > 127) ++hit; rb.hit_fraction = hit / (double)std::max((size_t)W*H, (size_t)1); }
            rabbitRows.push_back(rb);
            // sdf buffer
            std::vector<uint8_t> sdfPx;
            double hitF=0, avgA=0, avgH=0, evalsH=0;
            double sdfMs = runTimedSDF(sdfBuf, p, frames, &sdfPx, &hitF, &avgA, &avgH, &evalsH);
            if (cname == "medium") writePngRGBA(outDir + "/images/rabbit_sdf_buffer_f32_medium.png", W, H, sdfPx.data());
            BenchResult rs; rs.name = "rabbit_" + cname; rs.representation = "sdf_buffer_f32"; rs.width = W; rs.height = H;
            rs.gpuMeanMs = rs.gpuMedianMs = sdfMs; rs.frames = frames;
            rs.storageBytes = grid.grid.size() * 4 + 64; rs.uploadBytes = grid.grid.size() * 4; rs.uploadPrepareMs = 0;
            rs.hit_fraction = hitF; rs.avg_ray_steps = avgA; rs.avg_ray_steps_hit = avgH; rs.avg_sdf_evals_hit = evalsH;
            rabbitRows.push_back(rs);
            // sdf texture f16
            std::vector<uint8_t> texPx;
            double thitF=0, tavgA=0, tavgH=0, tevalsH=0;
            double texMs = runTimedSDF(sdfTex16, p, frames, &texPx, &thitF, &tavgA, &tavgH, &tevalsH);
            if (cname == "medium") writePngRGBA(outDir + "/images/rabbit_sdf_texture_f16_medium.png", W, H, texPx.data());
            BenchResult rt; rt.name = "rabbit_" + cname; rt.representation = "sdf_texture_f16"; rt.width = W; rt.height = H;
            rt.gpuMeanMs = rt.gpuMedianMs = texMs; rt.frames = frames;
            rt.storageBytes = tex16.bytes; rt.uploadBytes = tex16.bytes;
            rt.uploadPrepareMs = (cname == "medium") ? tex16.uploadMs : 0.0;
            rt.hit_fraction = thitF; rt.avg_ray_steps = tavgA; rt.avg_ray_steps_hit = tavgH; rt.avg_sdf_evals_hit = tevalsH;
            rabbitRows.push_back(rt);
            std::cout << "RABBIT " << cname << " mesh=" << meshMs << "ms sdf_buf=" << sdfMs << "ms sdf_tex16=" << texMs << "ms\n";
        }

        // Torus analytic mesh-vs-SDF scaling study
        SdfRunner sdfTorusFD, sdfTorusAN;
        double tTor0 = nowMs();
        sdfTorusFD.initOnlyPixels(ctx, W, H, shaderDir + "/sdf_analytic.comp.spv", false);
        sdfTorusAN.initOnlyPixels(ctx, W, H, shaderDir + "/sdf_analytic_fast.comp.spv", false);
        double sdfAnalyticInitMs = nowMs() - tTor0;
        std::vector<BenchResult> torusRows;
        std::vector<std::pair<int, int>> tess = {{64, 32}, {128, 64}, {256, 128}, {512, 256}, {1024, 512}};
        CamBasis tcam = makeCamera({35.0f, 18.0f, 2.2f, 45.0f});
        Vec3 tmin{-0.56f, -0.56f, -0.56f}, tmax{0.56f, 0.56f, 0.56f};
        PushSDF tpush = makePushSDF(tcam, W, H, 0, tmin, tmax, 0.85f, 0.00015f, 192, 0.35f, 0.15f);
        for (auto [rings, segs] : tess) {
            MeshData tm = makeTorusMesh(rings, segs);
            MeshGPU tg; long long tb0 = (long long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            tg.create(ctx, tm);
            double prepMs = (double)((long long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() - tb0) / 1000.0;
            std::vector<uint8_t> px;
            double ms = runTimedMesh(rr, tg, tcam, frames, &px);
            std::string nm = "torus_" + std::to_string(tm.triangleCount);
            writePngRGBA(outDir + "/images/" + nm + "_mesh.png", W, H, px.data());
            BenchResult rb; rb.name = nm; rb.representation = "mesh_raster"; rb.image = nm + "_mesh.png";
            rb.width = W; rb.height = H; rb.gpuMeanMs = rb.gpuMedianMs = ms; rb.frames = frames;
            rb.storageBytes = tm.vertices.size() * 12 + tm.indices.size() * 4;
            rb.uploadBytes = tg.vertexBytes + tg.indexBytes; rb.uploadPrepareMs = prepMs;
            rb.triangles = tm.triangleCount;
            torusRows.push_back(rb);
            tg.destroy(ctx);
            std::cout << "TORUS tris=" << tm.triangleCount << " mesh=" << ms << "ms prep=" << prepMs << "ms\n";
        }
        // torus SDF runs
        for (auto& [label, sr] : std::vector<std::pair<std::string, SdfRunner*>>{{"sdf_analytic_fd", &sdfTorusFD}, {"sdf_analytic_grad", &sdfTorusAN}}) {
            std::vector<uint8_t> px;
            double hitF=0, avgA=0, avgH=0, evalsH=0;
            double ms = runTimedSDF(*sr, tpush, frames, &px, &hitF, &avgA, &avgH, &evalsH);
            writePngRGBA(outDir + "/images/torus_" + label + ".png", W, H, px.data());
            BenchResult rs; rs.name = "torus_analytic"; rs.representation = label; rs.image = "torus_" + label + ".png";
            rs.width = W; rs.height = H; rs.gpuMeanMs = rs.gpuMedianMs = ms; rs.frames = frames;
            rs.storageBytes = 32; rs.uploadBytes = 0; rs.uploadPrepareMs = 0; rs.triangles = 0;
            rs.hit_fraction = hitF; rs.avg_ray_steps = avgA; rs.avg_ray_steps_hit = avgH; rs.avg_sdf_evals_hit = evalsH;
            torusRows.push_back(rs);
            std::cout << "TORUS " << label << " ms=" << ms << " hit=" << hitF << " stepsAll=" << avgA << " stepsHit=" << avgH << "\n";
        }

        // Write JSON
        std::ostringstream js;
        js << "{\n  \"schema\": \"matched-rendering-benchmark-v1\",\n";
        js << "  \"gpu\": \"" << jsonEscape(ctx.deviceName) << "\",\n";
        js << "  \"timestamp_period_ns\": " << ctx.timestampPeriodNs << ",\n";
        js << "  \"resolution\": [" << W << ", " << H << "],\n";
        js << "  \"mesh\": \"" << jsonEscape(meshPath) << "\",\n";
        js << "  \"mesh_vertices\": " << mesh.vertices.size() << ", \"mesh_triangles\": " << mesh.triangleCount << ",\n";
        js << "  \"mesh_obj_bytes\": " << std::filesystem::file_size(meshPath) << ",\n";
        js << "  \"mesh_gpu_bytes\": " << (rabbitGpu.vertexBytes + rabbitGpu.indexBytes) << ",\n";
        js << "  \"grid_dim\": " << grid.dim << ", \"grid_bytes_f32\": " << grid.grid.size() * 4 << ",\n";
        js << "  \"texture_f16_bytes\": " << tex16.bytes << ", \"texture_f16_upload_ms\": " << tex16.uploadMs << ",\n";
        js << "  \"prep_ms\": {\"raster_init\":" << rasterInitMs << ",\"mesh_upload\":" << meshUploadMs
           << ",\"sdf_buffer_init\":" << sdfBufferInitMs << ",\"texture_upload\":" << tex16.uploadMs
           << ",\"sdf_texture_init\":" << sdfTextureInitMs << ",\"sdf_analytic_init\":" << sdfAnalyticInitMs << "},\n";
        js << "  \"rabbit\": [\n";
        for (size_t i = 0; i < rabbitRows.size(); ++i) {
            const auto& r = rabbitRows[i];
            js << "    {\"name\":\"" << r.name << "\",\"representation\":\"" << r.representation << "\","
               << "\"gpu_ms\":" << r.gpuMedianMs << ",\"storage_bytes\":" << r.storageBytes
               << ",\"upload_bytes\":" << r.uploadBytes << ",\"upload_prepare_ms\":" << r.uploadPrepareMs
               << ",\"triangles\":" << r.triangles
               << ",\"hit_fraction\":" << r.hit_fraction << ",\"avg_ray_steps\":" << r.avg_ray_steps
               << ",\"avg_ray_steps_hit\":" << r.avg_ray_steps_hit << ",\"avg_sdf_evals_hit\":" << r.avg_sdf_evals_hit
               << "}" << (i + 1 < rabbitRows.size() ? "," : "") << "\n";
        }
        js << "  ],\n  \"torus\": [\n";
        for (size_t i = 0; i < torusRows.size(); ++i) {
            const auto& r = torusRows[i];
            js << "    {\"name\":\"" << r.name << "\",\"representation\":\"" << r.representation << "\","
               << "\"image\":\"" << r.image << "\",\"gpu_ms\":" << r.gpuMedianMs
               << ",\"storage_bytes\":" << r.storageBytes << ",\"upload_bytes\":" << r.uploadBytes
               << ",\"upload_prepare_ms\":" << r.uploadPrepareMs << ",\"triangles\":" << r.triangles
               << ",\"hit_fraction\":" << r.hit_fraction << ",\"avg_ray_steps\":" << r.avg_ray_steps
               << ",\"avg_ray_steps_hit\":" << r.avg_ray_steps_hit << ",\"avg_sdf_evals_hit\":" << r.avg_sdf_evals_hit
               << "}" << (i + 1 < torusRows.size() ? "," : "") << "\n";
        }
        js << "  ]\n}\n";
        std::ofstream out(outDir + "/json/matched_bench.json"); out << js.str(); out.close();
        std::cout << "WROTE " << outDir << "/json/matched_bench.json\n";

        rabbitGpu.destroy(ctx);
        destroyTexture3D(ctx, tex16);
        sdfBuf.destroy(); sdfTex16.destroy(); sdfTorusFD.destroy(); sdfTorusAN.destroy();
        rr.destroy();
        ctx.shutdown();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
