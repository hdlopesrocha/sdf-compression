// Minimal standalone Vulkan compute runner for the Universal SDF Representation Compiler prototype.
// Executes generated GLSL->SPIR-V kernels for SDF sample evaluation or fixed-camera ray marching
// and reports actual Vulkan timestamp measurements.  This is a research tool only; it does not
// modify the production runtime, shaders, .sdfc format or any existing codec.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static bool write_floats(const std::string& p, const std::vector<float>& v) {
    std::ofstream f(p, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    return bool(f);
}
#define VK_OK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { std::fprintf(stderr, "Vulkan error %d at %s:%d\n", int(_r), __FILE__, __LINE__); return 2; } } while (0)

struct Args {
    std::string spv, mode = "eval", in, out, outJson, data;
    uint32_t count = 1, width = 1, height = 1, iters = 7, warmup = 3;
};

static int run(const Args& a) {
    auto code = read_file(a.spv);
    if (code.empty() || code.size() % 4) { std::fprintf(stderr, "bad SPIR-V: %s\n", a.spv.c_str()); return 2; }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "UniversalSDFCompilerGPUPrototype";
    app.pEngineName = "UniversalSDFCompilerPrototype";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    VK_OK(vkCreateInstance(&ici, nullptr, &instance));

    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(instance, &ndev, nullptr);
    if (!ndev) { std::fprintf(stderr, "no Vulkan physical device\n"); return 2; }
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
    for (uint32_t i = 0; i < nqf; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    }
    if (qf == UINT32_MAX) { std::fprintf(stderr, "no compute queue\n"); return 2; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice device = VK_NULL_HANDLE;
    VK_OK(vkCreateDevice(phys, &dci, nullptr, &device));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, qf, 0, &queue);

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = code.size();
    smci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule shader = VK_NULL_HANDLE;
    VK_OK(vkCreateShaderModule(device, &smci, nullptr, &shader));

    VkDescriptorSetLayoutBinding bindings[3]{};
    for (int i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 3; dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_OK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0; pcr.size = 16;
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_OK(vkCreatePipelineLayout(device, &plci, nullptr, &layout));

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = shader;
    cpci.stage.pName = "main";
    cpci.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_OK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
    auto make_buffer = [&](VkDeviceSize sz, VkBuffer& buf, VkDeviceMemory& mem) -> int {
        sz = std::max<VkDeviceSize>(sz, 16);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_OK(vkCreateBuffer(device, &bci, nullptr, &buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, buf, &req);
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { mt = i; break; }
        }
        if (mt == UINT32_MAX) return 2;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size; mai.memoryTypeIndex = mt;
        VK_OK(vkAllocateMemory(device, &mai, nullptr, &mem));
        VK_OK(vkBindBufferMemory(device, buf, mem, 0));
        return 0;
    };

    bool eval = (a.mode == "eval");
    uint32_t nItems = eval ? a.count : a.width * a.height;
    VkDeviceSize inBytes = eval ? VkDeviceSize(a.count) * 4 * sizeof(float) : 4 * sizeof(float);
    VkDeviceSize outBytes = VkDeviceSize(nItems) * sizeof(float);
    VkBuffer inBuf = VK_NULL_HANDLE, outBuf = VK_NULL_HANDLE, dataBuf = VK_NULL_HANDLE;
    VkDeviceMemory inMem = VK_NULL_HANDLE, outMem = VK_NULL_HANDLE, dataMem = VK_NULL_HANDLE;
    std::vector<float> dataVec(4, 0.0f);
    if (!a.data.empty()) {
        auto rawd = read_file(a.data);
        if (rawd.empty() || rawd.size() % 4) { std::fprintf(stderr, "bad data file %s\n", a.data.c_str()); return 2; }
        dataVec.assign(rawd.size() / 4, 0.0f);
        std::memcpy(dataVec.data(), rawd.data(), rawd.size());
    }
    VkDeviceSize dataBytes = VkDeviceSize(dataVec.size()) * sizeof(float);
    if (make_buffer(inBytes, inBuf, inMem) || make_buffer(outBytes, outBuf, outMem) ||
        make_buffer(dataBytes, dataBuf, dataMem)) return 2;

    std::vector<float> input(eval ? a.count * 4 : 1, 0.0f);
    if (eval && !a.in.empty()) {
        auto raw = read_file(a.in);
        if (raw.size() != input.size() * sizeof(float)) {
            std::fprintf(stderr, "input point file size mismatch: got %zu expected %zu\n", raw.size(), input.size() * sizeof(float));
            return 2;
        }
        std::memcpy(input.data(), raw.data(), raw.size());
    }
    void* p = nullptr;
    VK_OK(vkMapMemory(device, inMem, 0, input.size() * sizeof(float), 0, &p));
    std::memcpy(p, input.data(), input.size() * sizeof(float));
    vkUnmapMemory(device, inMem);
    VK_OK(vkMapMemory(device, dataMem, 0, dataVec.size() * sizeof(float), 0, &p));
    std::memcpy(p, dataVec.data(), dataVec.size() * sizeof(float));
    vkUnmapMemory(device, dataMem);

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_OK(vkCreateDescriptorPool(device, &dpci, nullptr, &dpool));
    VkDescriptorSetLayout layouts[1] = {dsl};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = layouts;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_OK(vkAllocateDescriptorSets(device, &dsai, &dset));
    VkDescriptorBufferInfo dbiIn{inBuf, 0, VK_WHOLE_SIZE}, dbiOut{outBuf, 0, VK_WHOLE_SIZE}, dbiData{dataBuf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = dset; writes[i].dstBinding = i; writes[i].dstArrayElement = 0;
        writes[i].descriptorCount = 1; writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = (i == 0 ? &dbiIn : (i == 1 ? &dbiOut : &dbiData));
    }
    vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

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

    uint32_t pc[4] = {a.count, a.width, a.height, eval ? 0u : 1u};
    uint32_t groups = (nItems + 127) / 128;
    auto record_and_submit = [&]() -> int {
        VK_OK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_OK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qpool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vkCmdDispatch(cmd, groups, 1, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        VK_OK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VkResult r = vkQueueSubmit(queue, 1, &si, fence);
        if (r != VK_SUCCESS) return 2;
        r = vkWaitForFences(device, 1, &fence, VK_TRUE, 10ULL * 1000 * 1000 * 1000);
        if (r != VK_SUCCESS) return 3;
        VK_OK(vkResetFences(device, 1, &fence));
        return 0;
    };

    for (uint32_t i = 0; i < a.warmup; ++i) {
        if (int rc = record_and_submit()) return rc;
    }
    std::vector<double> gpuMs;
    for (uint32_t i = 0; i < a.iters; ++i) {
        if (int rc = record_and_submit()) return rc;
        uint64_t ts[2] = {0, 0};
        VK_OK(vkGetQueryPoolResults(device, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double ticks = double(ts[1] > ts[0] ? (ts[1] - ts[0]) : 0);
        gpuMs.push_back(ticks * double(props.limits.timestampPeriod) / 1.0e6);
    }
    std::vector<float> output(nItems, 0.0f);
    void* po = nullptr;
    VK_OK(vkMapMemory(device, outMem, 0, output.size() * sizeof(float), 0, &po));
    std::memcpy(output.data(), po, output.size() * sizeof(float));
    vkUnmapMemory(device, outMem);
    if (!a.out.empty() && !write_floats(a.out, output)) {
        std::fprintf(stderr, "cannot write output %s\n", a.out.c_str());
        return 2;
    }
    std::vector<double> sorted = gpuMs;
    std::sort(sorted.begin(), sorted.end());
    double med = sorted.empty() ? 0.0 : sorted[sorted.size() / 2];
    double mn = sorted.empty() ? 0.0 : sorted.front();
    std::string driver = (driverProps.driverName[0] ? driverProps.driverName : "");
    std::printf("{\"device\":\"%s\",\"driver\":\"%s\",\"api\":\"%u.%u.%u\",\"timestamp_period_ns\":%.12g,"
                "\"mode\":\"%s\",\"items\":%u,\"width\":%u,\"height\":%u,\"iterations\":%u,"
                "\"gpu_ms_min\":%.6f,\"gpu_ms_median\":%.6f,\"gpu_ns_per_item\":%.6f,"
                "\"gpu_ms_samples\":[",
                props.deviceName, driver.c_str(), VK_API_VERSION_MAJOR(props.apiVersion),
                VK_API_VERSION_MINOR(props.apiVersion), VK_API_VERSION_PATCH(props.apiVersion),
                double(props.limits.timestampPeriod), a.mode.c_str(), nItems, a.width, a.height, a.iters,
                mn, med, a.count > 0 ? (med * 1.0e6 / double(a.count)) : 0.0);
    for (size_t i = 0; i < gpuMs.size(); ++i) std::printf("%s%.6f", i ? "," : "", gpuMs[i]);
    std::printf("]}\n");
    vkQueueWaitIdle(queue);
    vkDeviceWaitIdle(device);
    return 0;
}

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(2); } return argv[++i]; };
        if (k == "--spv") a.spv = next();
        else if (k == "--mode") a.mode = next();
        else if (k == "--in") a.in = next();
        else if (k == "--out") a.out = next();
        else if (k == "--data") a.data = next();
        else if (k == "--count") a.count = std::stoul(next());
        else if (k == "--width") a.width = std::stoul(next());
        else if (k == "--height") a.height = std::stoul(next());
        else if (k == "--iters") a.iters = std::stoul(next());
        else if (k == "--warmup") a.warmup = std::stoul(next());
        else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); return 2; }
    }
    if (a.spv.empty()) { std::fprintf(stderr, "usage: %s --spv file.spv --mode eval|march ...\n", argv[0]); return 2; }
    return run(a);
}
