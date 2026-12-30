// Standalone Vulkan compute runner for the Prompt 10 SDF runtime scheduler
// research prototype. It executes the same scene binaries produced by
// scene_library.py with strategy-specific compute pipelines, measures every
// pass with Vulkan timestamp queries, supports multi-frame temporal tests and
// emits raw output buffers + JSON statistics. Research tool only: production
// C++ runtime, shaders and .sdfc compatibility are untouched.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

static std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '\"' || c == '\\') o += '\\';
        if (c == '\n') { o += "\\n"; continue; }
        o += c;
    }
    return o;
}
#define VK_OK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { std::fprintf(stderr, "Vulkan error %d at %s:%d\n", int(_r), __FILE__, __LINE__); return 2; } } while (0)

struct Args {
    std::string scene, shaders, strategy = "baseline", prefix = "/tmp/opencode/sched_out";
    uint32_t repeats = 5, warmup = 2, persistentGroups = 64, queueCapacity = 0, framesLimit = 64;
    int maxLod = -1;
    float hysteresis = 0.0f, targetPx = 2.0f;
    uint32_t localSize = 64;
    int skipShadow = 0, skipReflection = 0;
    float eps = 0.0015f, stepScale = 0.9f, tmax = 12.0f;
    int maxSteps = 128;
};

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

struct Pipeline {
    VkShaderModule mod = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};

struct PassTiming {
    std::string name;
    double gpu_ms = 0.0;
    double wall_ms = 0.0;
};

static auto now_s = []() { return std::chrono::steady_clock::now(); };
static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(now_s() - t0).count();
}

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value %s\n", k.c_str()); std::exit(2); } return argv[++i]; };
        if (k == "--scene") a.scene = next();
        else if (k == "--shaders") a.shaders = next();
        else if (k == "--strategy") a.strategy = next();
        else if (k == "--out-prefix") a.prefix = next();
        else if (k == "--repeats") a.repeats = (uint32_t)std::stoul(next());
        else if (k == "--warmup") a.warmup = (uint32_t)std::stoul(next());
        else if (k == "--persistent-groups") a.persistentGroups = (uint32_t)std::stoul(next());
        else if (k == "--local-size") a.localSize = (uint32_t)std::stoul(next());
        else if (k == "--queue-capacity") a.queueCapacity = (uint32_t)std::stoul(next());
        else if (k == "--frames-limit") a.framesLimit = (uint32_t)std::stoul(next());
        else if (k == "--max-lod") a.maxLod = std::stoi(next());
        else if (k == "--hysteresis") a.hysteresis = std::stof(next());
        else if (k == "--target-px") a.targetPx = std::stof(next());
        else if (k == "--skip-shadow") a.skipShadow = std::stoi(next());
        else if (k == "--skip-reflection") a.skipReflection = std::stoi(next());
        else if (k == "--eps") a.eps = std::stof(next());
        else if (k == "--step-scale") a.stepScale = std::stof(next());
        else if (k == "--tmax") a.tmax = std::stof(next());
        else if (k == "--max-steps") a.maxSteps = std::stoi(next());
        else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); return 2; }
    }
    if (a.scene.empty() || a.shaders.empty()) { std::fprintf(stderr, "--scene and --shaders required\n"); return 2; }
    auto raw = read_file(a.scene);
    if (raw.size() < 36 || std::memcmp(raw.data(), "SCHD1\0\0\0", 8) != 0) { std::fprintf(stderr, "bad scene file\n"); return 2; }
    uint32_t numPrims = 0, numNodes = 0, numLeafPrimes = 0, numFrames = 0, width = 0, height = 0, sceneFlags = 0;
    std::memcpy(&numPrims, raw.data() + 8, 4); std::memcpy(&numNodes, raw.data() + 12, 4);
    std::memcpy(&numLeafPrimes, raw.data() + 16, 4); std::memcpy(&numFrames, raw.data() + 20, 4);
    std::memcpy(&width, raw.data() + 24, 4); std::memcpy(&height, raw.data() + 28, 4);
    std::memcpy(&sceneFlags, raw.data() + 32, 4);
    if (a.framesLimit < numFrames) numFrames = a.framesLimit;
    size_t primBytes = (size_t)numPrims * 64, nodeBytes = (size_t)numNodes * 112, leafBytes = (size_t)numLeafPrimes * 4;
    size_t camBytes = (size_t)numFrames * 64;
    size_t offPrim = 36, offNode = offPrim + primBytes, offLeaf = offNode + nodeBytes, offCam = offLeaf + leafBytes;
    if (offCam + camBytes > raw.size() || nodeBytes % 112 || primBytes % 64) { std::fprintf(stderr, "truncated scene\n"); return 2; }
    const uint32_t npix = width * height;
    if (a.queueCapacity == 0) a.queueCapacity = npix;
    uint32_t qcap = a.queueCapacity;
    std::vector<uint8_t> cameras(camBytes);
    std::memcpy(cameras.data(), raw.data() + offCam, camBytes);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "SDFRuntimeSchedulerPrototype";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    VK_OK(vkCreateInstance(&ici, nullptr, &instance));
    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(instance, &ndev, nullptr);
    if (!ndev) { std::fprintf(stderr, "no Vulkan device\n"); return 2; }
    std::vector<VkPhysicalDevice> devs(ndev);
    vkEnumeratePhysicalDevices(instance, &ndev, devs.data());
    VkPhysicalDevice phys = devs[0];
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    VkPhysicalDeviceDriverProperties driverProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &driverProps;
    if (vkGetPhysicalDeviceProperties2) vkGetPhysicalDeviceProperties2(phys, &props2);
    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs.data());
    uint32_t qf = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; ++i) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    if (qf == UINT32_MAX) return 2;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice device = VK_NULL_HANDLE;
    VK_OK(vkCreateDevice(phys, &dci, nullptr, &device));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, qf, 0, &queue);
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
    auto make_buffer = [&](VkDeviceSize sz, Buffer& b) -> int {
        sz = std::max<VkDeviceSize>(sz, 16);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_OK(vkCreateBuffer(device, &bci, nullptr, &b.buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, b.buf, &req);
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { mt = i; break; }
        }
        if (mt == UINT32_MAX) return 2;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size; mai.memoryTypeIndex = mt;
        VK_OK(vkAllocateMemory(device, &mai, nullptr, &b.mem));
        VK_OK(vkBindBufferMemory(device, b.buf, b.mem, 0));
        VK_OK(vkMapMemory(device, b.mem, 0, VK_WHOLE_SIZE, 0, &b.mapped));
        b.size = sz;
        std::memset(b.mapped, 0, (size_t)sz);
        return 0;
    };
    Buffer primBuf, nodeBuf, leafBuf, paramBuf, pixelBuf, depthBuf, stateBuf, queueBuf, counterBuf, lodBuf, rayStatBuf;
    if (make_buffer(primBytes, primBuf) || make_buffer(nodeBytes, nodeBuf) || make_buffer(leafBytes, leafBuf) ||
        make_buffer(128, paramBuf) || make_buffer((VkDeviceSize)npix * 4, pixelBuf) ||
        make_buffer((VkDeviceSize)npix * 4, depthBuf) || make_buffer((VkDeviceSize)npix * 96, stateBuf) ||
        make_buffer((VkDeviceSize)qcap * 3 * 4, queueBuf) || make_buffer(64 * 4, counterBuf) ||
        make_buffer((VkDeviceSize)numNodes * 4, lodBuf) || make_buffer((VkDeviceSize)npix * 16, rayStatBuf)) return 2;
    std::memcpy(primBuf.mapped, raw.data() + offPrim, primBytes);
    std::memcpy(nodeBuf.mapped, raw.data() + offNode, nodeBytes);
    if (leafBytes) std::memcpy(leafBuf.mapped, raw.data() + offLeaf, leafBytes);

    // Descriptor set layout: 11 storage buffers.
    VkDescriptorSetLayoutBinding bindings[11]{};
    for (int i = 0; i < 11; ++i) {
        bindings[i].binding = i; bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1; bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 11; dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_OK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_OK(vkCreatePipelineLayout(device, &plci, nullptr, &layout));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 11};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_OK(vkCreateDescriptorPool(device, &dpci, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_OK(vkAllocateDescriptorSets(device, &dsai, &dset));
    Buffer* bufs[11] = {&primBuf, &nodeBuf, &leafBuf, &paramBuf, &pixelBuf, &depthBuf,
                        &stateBuf, &queueBuf, &counterBuf, &lodBuf, &rayStatBuf};
    VkDescriptorBufferInfo dbis[11];
    VkWriteDescriptorSet writes[11]{};
    for (int i = 0; i < 11; ++i) {
        dbis[i].buffer = bufs[i]->buf; dbis[i].offset = 0; dbis[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = dset; writes[i].dstBinding = i; writes[i].dstArrayElement = 0;
        writes[i].descriptorCount = 1; writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(device, 11, writes, 0, nullptr);

    std::vector<std::string> pipelineOrder;
    std::map<std::string, Pipeline> pipelines;
    auto getPipeline = [&](const std::string& name) -> Pipeline* {
        auto it = pipelines.find(name);
        if (it != pipelines.end()) return &it->second;
        std::string p = a.shaders + "/" + name + ".spv";
        auto code = read_file(p);
        if (code.empty() || code.size() % 4) { std::fprintf(stderr, "cannot read shader %s\n", p.c_str()); std::exit(2); }
        Pipeline pl;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size(); smci.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkResult r = vkCreateShaderModule(device, &smci, nullptr, &pl.mod);
        if (r != VK_SUCCESS) { std::fprintf(stderr, "vkCreateShaderModule failed %d for %s\n", int(r), name.c_str()); std::exit(2); }
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = pl.mod;
        cpci.stage.pName = "main"; cpci.layout = layout;
        r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pl.pipe);
        if (r != VK_SUCCESS) { std::fprintf(stderr, "vkCreateComputePipelines failed %d for %s\n", int(r), name.c_str()); std::exit(2); }
        pipelines[name] = pl;
        pipelineOrder.push_back(name);
        return &pipelines[name];
    };

    // Create every pipeline needed by the selected strategy up front (creation
    // time is excluded from measured pass/frame timings).
    bool useLodSelect = (a.strategy == "adaptive_lod" || a.strategy == "frame_budget" || a.strategy == "temporal" || a.strategy == "combined");
    if (a.strategy == "baseline") getPipeline("trace_baseline");
    else if (a.strategy == "front_to_back") getPipeline("trace_front");
    else if (a.strategy == "hierarchical_pruning") getPipeline("trace_prune");
    else if (a.strategy == "adaptive_lod" || a.strategy == "frame_budget" || a.strategy == "temporal") { getPipeline("lod_select"); getPipeline("trace_adaptive"); }
    else if (a.strategy == "active_compaction") { getPipeline("compact"); getPipeline("trace_compacted"); }
    else if (a.strategy == "persistent_queue") { getPipeline("persistent"); }
    else if (a.strategy == "wavefront") { getPipeline("wavefront_primary"); getPipeline("secondary_shadow"); getPipeline("secondary_reflection"); getPipeline("secondary_transmission"); getPipeline("wavefront_resolve"); }
    else if (a.strategy == "combined") { getPipeline("lod_select"); getPipeline("compact"); getPipeline("trace_combined"); }
    else { std::fprintf(stderr, "unknown strategy %s\n", a.strategy.c_str()); return 2; }

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 2;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VK_OK(vkCreateQueryPool(device, &qpci, nullptr, &qpool));
    VkCommandPoolCreateInfo cmdci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cmdci.queueFamilyIndex = qf; cmdci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VK_OK(vkCreateCommandPool(device, &cmdci, nullptr, &cmdPool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_OK(vkAllocateCommandBuffers(device, &cbai, &cmd));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_OK(vkCreateFence(device, &fci, nullptr, &fence));

    float* paramF = reinterpret_cast<float*>(paramBuf.mapped);
    uint32_t* counters = reinterpret_cast<uint32_t*>(counterBuf.mapped);
    uint32_t* lod = reinterpret_cast<uint32_t*>(lodBuf.mapped);
    uint8_t* camerasPtr = cameras.data();

    auto run_pass = [&](const std::string& pname, uint32_t groups, PassTiming& out) -> int {
        Pipeline* pl = getPipeline(pname);
        auto w0 = now_s();
        VK_OK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_OK(vkBeginCommandBuffer(cmd, &bi));
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
        vkCmdResetQueryPool(cmd, qpool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl->pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0, nullptr);
        vkCmdDispatch(cmd, groups, 1, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        VkMemoryBarrier rb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        rb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &rb, 0, nullptr, 0, nullptr);
        VK_OK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_OK(vkQueueSubmit(queue, 1, &si, fence));
        VkResult wr = vkWaitForFences(device, 1, &fence, VK_TRUE, 30ULL * 1000 * 1000 * 1000);
        if (wr != VK_SUCCESS) return 3;
        VK_OK(vkResetFences(device, 1, &fence));
        uint64_t ts[2] = {0, 0};
        VK_OK(vkGetQueryPoolResults(device, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double ticks = double(ts[1] > ts[0] ? ts[1] - ts[0] : 0);
        out.name = pname;
        out.gpu_ms = ticks * double(props.limits.timestampPeriod) / 1.0e6;
        out.wall_ms = ms_since(w0);
        return 0;
    };

    auto fill_params = [&](uint32_t frame) {
        const uint8_t* cam = camerasPtr + (size_t)frame * 64;
        float camf[16];
        std::memcpy(camf, cam, 64);
        // camPos(0-3), camFwd(4-7), camRight(8-11), camUp(12-15)
        for (int i = 0; i < 16; ++i) paramF[i] = camf[i];
        paramF[8 + 3] = float(width);
        paramF[12 + 3] = float(height);
        paramF[16] = float(a.maxLod);
        paramF[17] = a.hysteresis;
        paramF[18] = a.targetPx;
        paramF[19] = float(frame);
        paramF[20] = a.skipShadow ? 0.0f : 1.0f;
        paramF[21] = a.skipReflection ? 0.0f : 1.0f;
        paramF[22] = 1.0f;
        paramF[23] = float(a.persistentGroups);
        paramF[24] = float(numPrims);
        paramF[25] = float(numNodes);
        paramF[26] = float(numLeafPrimes);
        paramF[27] = float(qcap);
        paramF[28] = a.tmax;
        paramF[29] = a.eps;
        paramF[30] = a.stepScale;
        paramF[31] = float(a.maxSteps);
    };

    struct FrameResult {
        double gpu_ms = 0.0, wall_ms = 0.0;
        bool temporal_hit = false, temporal_invalidation = false;
        std::vector<PassTiming> passes;
        uint32_t counters[64];
        uint32_t queue_shadow = 0, queue_refl = 0, queue_trans = 0, active = 0;
    };
    struct RepeatResult {
        double gpu_total = 0.0, wall_total = 0.0;
        std::vector<FrameResult> frames;
    };
    std::vector<RepeatResult> repeats;
    std::vector<uint32_t> savedPixels((size_t)numFrames * npix);
    std::vector<float> savedDepth((size_t)numFrames * npix);
    std::vector<uint32_t> savedRayStats0(npix * 4), savedRayStatsLast(npix * 4);

    if (a.localSize < 1 || a.localSize > 1024) { std::fprintf(stderr, "bad --local-size\n"); return 2; }
    auto groups_for = [&](uint32_t items) -> uint32_t { return (items + a.localSize - 1) / a.localSize; };
    auto exec_frame = [&](uint32_t frame, uint32_t repeat, bool keepOutputs, RepeatResult& rr) -> int {
        fill_params(frame);
        std::memset(counterBuf.mapped, 0, 64 * 4);
        auto fw0 = now_s();
        FrameResult fr;
        std::memset(fr.counters, 0, sizeof(fr.counters));
        bool temporalSkip = false;
        if (a.strategy == "temporal" && frame > 0) {
            // previous camera stored in camerasPtr frame-1; exact camera equality check
            bool same = std::memcmp(camerasPtr + (size_t)frame * 64, camerasPtr + (size_t)(frame - 1) * 64, 64) == 0;
            if (same) {
                temporalSkip = true;
                fr.temporal_hit = true;
                fr.counters[21] = 1;
            } else {
                fr.temporal_invalidation = true;
                fr.counters[22] = 1;
            }
        }
        if (!temporalSkip) {
            auto addPass = [&](const std::string& pname, uint32_t groups) -> int {
                PassTiming pt;
                if (int rc = run_pass(pname, groups, pt)) return rc;
                fr.gpu_ms += pt.gpu_ms;
                fr.passes.push_back(pt);
                return 0;
            };
            if (a.strategy == "baseline") { if (addPass("trace_baseline", groups_for(npix))) return 2; }
            else if (a.strategy == "front_to_back") { if (addPass("trace_front", groups_for(npix))) return 2; }
            else if (a.strategy == "hierarchical_pruning") { if (addPass("trace_prune", groups_for(npix))) return 2; }
            else if (a.strategy == "adaptive_lod" || a.strategy == "frame_budget" || a.strategy == "temporal") {
                if (addPass("lod_select", groups_for(numNodes))) return 2;
                if (addPass("trace_adaptive", groups_for(npix))) return 2;
            } else if (a.strategy == "persistent_queue") {
                if (addPass("persistent", a.persistentGroups)) return 2;
            } else if (a.strategy == "active_compaction") {
                if (addPass("compact", groups_for(npix))) return 2;
                uint32_t activeAttempts = counters[17];
                uint32_t active = std::min(activeAttempts, qcap);
                fr.active = active;
                if (active > 0) { if (addPass("trace_compacted", groups_for(active))) return 2; }
            } else if (a.strategy == "combined") {
                if (addPass("lod_select", groups_for(numNodes))) return 2;
                if (addPass("compact", groups_for(npix))) return 2;
                uint32_t activeAttempts = counters[17];
                uint32_t active = std::min(activeAttempts, qcap);
                fr.active = active;
                if (active > 0) { if (addPass("trace_combined", groups_for(active))) return 2; }
            } else if (a.strategy == "wavefront") {
                if (addPass("wavefront_primary", groups_for(npix))) return 2;
                uint32_t cs = std::min(counters[14], qcap);
                uint32_t cr = std::min(counters[15], qcap);
                uint32_t ct = std::min(counters[16], qcap);
                fr.queue_shadow = cs; fr.queue_refl = cr; fr.queue_trans = ct;
                if (cs > 0) { if (addPass("secondary_shadow", groups_for(cs))) return 2; }
                if (cr > 0) { if (addPass("secondary_reflection", groups_for(cr))) return 2; }
                if (ct > 0) { if (addPass("secondary_transmission", groups_for(ct))) return 2; }
                if (addPass("wavefront_resolve", groups_for(npix))) return 2;
            }
            std::memcpy(fr.counters, counterBuf.mapped, 64 * 4);
            if (frame > 0 && a.strategy == "temporal") fr.counters[22] = 1;
        }
        fr.wall_ms = ms_since(fw0);
        rr.gpu_total += fr.gpu_ms;
        rr.wall_total += fr.wall_ms;
        if (keepOutputs) {
            std::memcpy(savedPixels.data() + (size_t)frame * npix, pixelBuf.mapped, (size_t)npix * 4);
            std::memcpy(savedDepth.data() + (size_t)frame * npix, depthBuf.mapped, (size_t)npix * 4);
            if (frame == 0) std::memcpy(savedRayStats0.data(), rayStatBuf.mapped, (size_t)npix * 16);
            if (frame + 1 == numFrames) std::memcpy(savedRayStatsLast.data(), rayStatBuf.mapped, (size_t)npix * 16);
        }
        rr.frames.push_back(fr);
        return 0;
    };

    for (uint32_t r = 0; r < a.warmup + a.repeats; ++r) {
        // reset temporal LOD history at the start of each sequence
        std::memset(lodBuf.mapped, 0xFF, (size_t)numNodes * 4);
        RepeatResult rr;
        for (uint32_t f = 0; f < numFrames; ++f) {
            if (int rc = exec_frame(f, r, false, rr)) return rc;
        }
        if (r >= a.warmup) repeats.push_back(rr);
    }
    // Execute one separate output-capture sequence (excluded from timing) so
    // host copies never perturb GPU power/clock state inside measured repeats.
    {
        std::memset(lodBuf.mapped, 0xFF, (size_t)numNodes * 4);
        RepeatResult capture;
        for (uint32_t f = 0; f < numFrames; ++f) {
            if (int rc = exec_frame(f, a.warmup + a.repeats, true, capture)) return rc;
        }
    }
    // Write output binaries from the output-capture sequence
    auto write_bin = [](const std::string& path, const void* data, size_t bytes) {
        std::ofstream f(path, std::ios::binary); f.write(reinterpret_cast<const char*>(data), (std::streamsize)bytes);
    };
    std::string pxPath = a.prefix + "_pixels_frames.bin";
    std::string depthPath = a.prefix + "_depth_frames.bin";
    std::string rs0Path = a.prefix + "_raystats_frame0.bin";
    std::string rslPath = a.prefix + "_raystats_last.bin";
    write_bin(pxPath, savedPixels.data(), savedPixels.size() * 4);
    write_bin(depthPath, savedDepth.data(), savedDepth.size() * 4);
    write_bin(rs0Path, savedRayStats0.data(), savedRayStats0.size() * 4);
    write_bin(rslPath, savedRayStatsLast.data(), savedRayStatsLast.size() * 4);

    // JSON output
    std::printf("{\n");
    std::printf("  \"device\": \"%s\", \"driver\": \"%s\", \"api\": \"%u.%u.%u\", \"timestamp_period_ns\": %.12g,\n",
                json_escape(props.deviceName).c_str(), json_escape(driverProps.driverName).c_str(),
                VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion),
                VK_API_VERSION_PATCH(props.apiVersion), double(props.limits.timestampPeriod));
    std::printf("  \"strategy\": \"%s\", \"scene\": \"%s\", \"width\": %u, \"height\": %u, \"frames\": %u,\n",
                a.strategy.c_str(), json_escape(a.scene).c_str(), width, height, numFrames);
    std::printf("  \"num_prims\": %u, \"num_nodes\": %u, \"num_leaf_primes\": %u,\n", numPrims, numNodes, numLeafPrimes);
    std::printf("  \"repeats\": %u, \"warmup\": %u, \"local_size\": %u, \"queue_capacity\": %u, \"persistent_groups\": %u,\n",
                a.repeats, a.warmup, a.localSize, qcap, a.persistentGroups);
    std::printf("  \"max_lod\": %d, \"hysteresis\": %.6g, \"target_px\": %.6g, \"skip_shadow\": %d, \"skip_reflection\": %d,\n",
                a.maxLod, a.hysteresis, a.targetPx, a.skipShadow, a.skipReflection);
    std::printf("  \"pipeline_order\": [");
    for (size_t i = 0; i < pipelineOrder.size(); ++i) std::printf("%s\"%s\"", i ? ", " : "", pipelineOrder[i].c_str());
    std::printf("],\n");
    std::printf("  \"repeat_gpu_ms\": [");
    for (size_t i = 0; i < repeats.size(); ++i) std::printf("%s%.9g", i ? ", " : "", repeats[i].gpu_total);
    std::printf("],\n  \"repeat_wall_ms\": [");
    for (size_t i = 0; i < repeats.size(); ++i) std::printf("%s%.9g", i ? ", " : "", repeats[i].wall_total);
    std::printf("],\n  \"repeat_frame_gpu_ms\": [");
    for (size_t i = 0; i < repeats.size(); ++i) {
        std::printf("%s[", i ? ", " : "");
        for (size_t f = 0; f < repeats[i].frames.size(); ++f)
            std::printf("%s%.9g", f ? ", " : "", repeats[i].frames[f].gpu_ms);
        std::printf("]");
    }
    std::printf("],\n  \"repeat_frame_wall_ms\": [");
    for (size_t i = 0; i < repeats.size(); ++i) {
        std::printf("%s[", i ? ", " : "");
        for (size_t f = 0; f < repeats[i].frames.size(); ++f)
            std::printf("%s%.9g", f ? ", " : "", repeats[i].frames[f].wall_ms);
        std::printf("]");
    }
    std::printf("],\n  \"last_repeat_frames\": [\n");
    if (!repeats.empty()) {
        const RepeatResult& last = repeats.back();
        for (size_t f = 0; f < last.frames.size(); ++f) {
            const FrameResult& fr = last.frames[f];
            std::printf("    {\"frame\": %zu, \"gpu_ms\": %.9g, \"wall_ms\": %.9g, \"temporal_hit\": %s, \"temporal_invalidation\": %s, \"queue_shadow\": %u, \"queue_refl\": %u, \"queue_trans\": %u, \"active\": %u, \"passes\": [",
                        f, fr.gpu_ms, fr.wall_ms, fr.temporal_hit ? "true" : "false",
                        fr.temporal_invalidation ? "true" : "false", fr.queue_shadow, fr.queue_refl, fr.queue_trans, fr.active);
            for (size_t p = 0; p < fr.passes.size(); ++p)
                std::printf("%s{\"name\": \"%s\", \"gpu_ms\": %.9g, \"wall_ms\": %.9g}",
                            p ? ", " : "", fr.passes[p].name.c_str(), fr.passes[p].gpu_ms, fr.passes[p].wall_ms);
            std::printf("], \"counters\": [");
            for (int c = 0; c < 64; ++c) std::printf("%s%u", c ? ", " : "", fr.counters[c]);
            std::printf("]}%s\n", f + 1 < last.frames.size() ? "," : "");
        }
    }
    std::printf("  ],\n");
    std::printf("  \"output_files\": {\"pixels_frames\": \"%s\", \"depth_frames\": \"%s\", \"raystats_frame0\": \"%s\", \"raystats_last\": \"%s\"}\n",
                json_escape(pxPath).c_str(), json_escape(depthPath).c_str(),
                json_escape(rs0Path).c_str(), json_escape(rslPath).c_str());
    std::printf("}\n");
    vkQueueWaitIdle(queue);
    vkDeviceWaitIdle(device);
    return 0;
}
