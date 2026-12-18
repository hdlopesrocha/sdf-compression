#include "Vulkan.hpp"
#include <GLFW/glfw3.h>
#include <fstream>
#include <cstring>
#include <cstdio>
#include <algorithm>

namespace sdfc {

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void* userData) {
    (void)type; (void)userData;
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
        std::fprintf(stderr, "[VK] %s\n", data->pMessage);
    return VK_FALSE;
}

static const std::vector<const char*> kValidationLayers = {"VK_LAYER_KHRONOS_validation"};

void VulkanContext::init(bool wantPresentation, GLFWwindow* window, bool enableValidation, const std::string& shaderDir_) {
    shaderDir = shaderDir_;
    validation = enableValidation;
    apiVersion = VK_API_VERSION_1_2;

    // Instance
    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "SDF Compression";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "SDFC";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = apiVersion;

    std::vector<const char*> layers;
    if (enableValidation) {
        uint32_t lc = 0;
        vkEnumerateInstanceLayerProperties(&lc, nullptr);
        std::vector<VkLayerProperties> lp(lc);
        vkEnumerateInstanceLayerProperties(&lc, lp.data());
        for (auto& l : kValidationLayers) {
            for (auto& p : lp) if (std::strcmp(l, p.layerName) == 0) { layers.push_back(l); break; }
        }
    }

    std::vector<const char*> ext;
    if (wantPresentation) {
        uint32_t count = 0;
        const char** glfwExt = glfwGetRequiredInstanceExtensions(&count);
        for (uint32_t i = 0; i < count; ++i) ext.push_back(glfwExt[i]);
    }
    if (enableValidation) {
        ext.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &appInfo;
    ici.enabledLayerCount = (uint32_t)layers.size();
    ici.ppEnabledLayerNames = layers.data();
    ici.enabledExtensionCount = (uint32_t)ext.size();
    ici.ppEnabledExtensionNames = ext.data();
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    if (enableValidation) {
        auto createMessenger = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
        if (createMessenger) {
            VkDebugUtilsMessengerCreateInfoEXT mci{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            mci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            mci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            mci.pfnUserCallback = debugCallback;
            createMessenger(instance, &mci, nullptr, &debugMessenger);
        }
    }

    if (wantPresentation && window) {
        VkResult r = glfwCreateWindowSurface(instance, window, nullptr, &surface);
        if (r != VK_SUCCESS) throw std::runtime_error("Failed to create GLFW Vulkan surface");
        hasSurface = true;
    }

    // Pick physical device
    uint32_t deviceCount = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr));
    if (deviceCount == 0) throw std::runtime_error("No Vulkan physical devices");
    std::vector<VkPhysicalDevice> devices(deviceCount);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data()));

    int bestScore = -1;
    for (VkPhysicalDevice pd : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd, &props);
        uint32_t qfCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, qfs.data());
        bool ok = false;
        for (uint32_t i = 0; i < qfCount; ++i) {
            if ((qfs[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) == (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT) && qfs[i].queueCount > 0) {
                if (hasSurface) {
                    VkBool32 present = VK_FALSE;
                    vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surface, &present);
                    if (!present) continue;
                }
                ok = true;
                break;
            }
        }
        if (!ok) continue;
        if (hasSurface) {
            uint32_t extCount = 0;
            vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCount, nullptr);
            std::vector<VkExtensionProperties> exts(extCount);
            vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCount, exts.data());
            bool swap = false;
            for (auto& e : exts) if (std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) swap = true;
            if (!swap) continue;
        }
        int score = 0;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 400;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 300;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 200;
        else score = 100; // CPU
        if (props.apiVersion < VK_API_VERSION_1_1) score -= 1000;
        score += (int)std::min<uint32_t>(props.limits.maxComputeWorkGroupInvocations / 128, 8);
        if (score > bestScore) { bestScore = score; physicalDevice = pd; }
    }
    if (physicalDevice == VK_NULL_HANDLE) throw std::runtime_error("No suitable Vulkan device found");

    vkGetPhysicalDeviceProperties(physicalDevice, &deviceProps);
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);
    vkGetPhysicalDeviceFeatures(physicalDevice, &features);
    deviceName = deviceProps.deviceName;
    {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(physicalDevice, VK_FORMAT_BC4_UNORM_BLOCK, &fp);
        bc4UnormBlock = fp.bufferFeatures != 0 || fp.optimalTilingFeatures != 0;
        bc4UnormSampled = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
        bc4UnormFiltered = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
    }
    {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(physicalDevice, VK_FORMAT_BC4_SNORM_BLOCK, &fp);
        bc4SnormBlock = fp.bufferFeatures != 0 || fp.optimalTilingFeatures != 0;
        bc4SnormSampled = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
        bc4SnormFiltered = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
    }

    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qfCount, qfs.data());
    queueFamily = UINT32_MAX;
    for (uint32_t i = 0; i < qfCount; ++i) {
        if ((qfs[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) != (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) continue;
        if (qfs[i].queueCount == 0) continue;
        if (hasSurface) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice, i, surface, &present);
            if (!present) continue;
        }
        queueFamily = i;
        hasTimestamps = qfs[i].timestampValidBits > 0;
        break;
    }
    if (queueFamily == UINT32_MAX) throw std::runtime_error("No compute+graphics queue family");
    timestampPeriodNs = deviceProps.limits.timestampPeriod;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    std::vector<const char*> devExt;
    if (hasSurface) devExt.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);

    VkPhysicalDeviceFeatures enabledFeatures{};
    enabledFeatures.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    enabledFeatures.fillModeNonSolid = VK_TRUE;
    enabledFeatures.wideLines = VK_TRUE;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)devExt.size();
    dci.ppEnabledExtensionNames = devExt.data();
    dci.pEnabledFeatures = &enabledFeatures;
    VK_CHECK(vkCreateDevice(physicalDevice, &dci, nullptr, &device));
    vkGetDeviceQueue(device, queueFamily, 0, &queue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = queueFamily;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &commandPool));

    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1024},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 256},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 256},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 2048;
    dpci.poolSizeCount = (uint32_t)(sizeof(sizes) / sizeof(sizes[0]));
    dpci.pPoolSizes = sizes;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descriptorPool));

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = kMaxTimestamps;
    if (hasTimestamps) VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &queryPool));

    LOGI("Vulkan device: %s (type=%d, api=%u.%u.%u, timestamps=%d)",
         deviceName.c_str(), (int)deviceProps.deviceType,
         VK_VERSION_MAJOR(deviceProps.apiVersion), VK_VERSION_MINOR(deviceProps.apiVersion),
         VK_VERSION_PATCH(deviceProps.apiVersion), (int)hasTimestamps);
}

void VulkanContext::shutdown() {
    if (device) {
        vkDeviceWaitIdle(device);
        if (queryPool) vkDestroyQueryPool(device, queryPool, nullptr);
        if (descriptorPool) vkDestroyDescriptorPool(device, descriptorPool, nullptr);
        if (commandPool) vkDestroyCommandPool(device, commandPool, nullptr);
        vkDestroyDevice(device, nullptr);
    }
    if (surface && instance) vkDestroySurfaceKHR(instance, surface, nullptr);
    if (debugMessenger && instance) {
        auto destroyMessenger = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
        if (destroyMessenger) destroyMessenger(instance, debugMessenger, nullptr);
    }
    if (instance) vkDestroyInstance(instance, nullptr);
    device = VK_NULL_HANDLE; instance = VK_NULL_HANDLE;
}

uint32_t VulkanContext::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags props) const {
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & props) == props)) return i;
    }
    throw std::runtime_error("No suitable Vulkan memory type");
}

VkCommandBuffer VulkanContext::beginSingleTime() {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = commandPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cmd));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    return cmd;
}

void VulkanContext::endSingleTime(VkCommandBuffer cmd) {
    VK_CHECK(vkEndCommandBuffer(cmd));
    submitAndWait(cmd);
    vkFreeCommandBuffers(device, commandPool, 1, &cmd);
}

void VulkanContext::submitAndWait(VkCommandBuffer cmd) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));
}

void VulkanContext::resetTimestamps(VkCommandBuffer cmd, uint32_t count) {
    if (!hasTimestamps || !queryPool) return;
    vkCmdResetQueryPool(cmd, queryPool, 0, std::min(count, kMaxTimestamps));
}

void VulkanContext::writeTimestamp(VkCommandBuffer cmd, uint32_t slot) {
    if (!hasTimestamps || !queryPool || slot >= kMaxTimestamps) return;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, slot);
}

void VulkanContext::readTimestamps(uint32_t first, uint32_t count, std::vector<double>& msOut) {
    msOut.assign(count, 0.0);
    if (!hasTimestamps || !queryPool) return;
    std::vector<uint64_t> data(count, 0);
    VkResult r = vkGetQueryPoolResults(device, queryPool, first, count, count * sizeof(uint64_t),
                                       data.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r != VK_SUCCESS) return;
    // Store raw ticks converted to ms individually; deltas are computed by caller using adjacent entries.
    for (uint32_t i = 0; i < count; ++i) msOut[i] = (double)data[i] * (double)timestampPeriodNs * 1e-6;
}

// ---------------- GpuBuffer ----------------
void GpuBuffer::create(VulkanContext& ctx, VkDeviceSize bytes, VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags memProps, const void* initialData) {
    destroy(ctx);
    size = bytes;
    allocatedSize = std::max<VkDeviceSize>(bytes, 16);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = allocatedSize;
    bci.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bci, nullptr, &buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx.device, buffer, &req);
    bool host = (memProps & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    if (initialData && host) memProps |= VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = ctx.findMemoryType(req.memoryTypeBits, memProps);
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &memory));
    VK_CHECK(vkBindBufferMemory(ctx.device, buffer, memory, 0));
    hostVisible = host;
    if (host) {
        VK_CHECK(vkMapMemory(ctx.device, memory, 0, VK_WHOLE_SIZE, 0, &mapped));
    }
    if (initialData) {
        if (host) std::memcpy(mapped, initialData, (size_t)bytes);
        else upload(ctx, initialData, bytes);
    }
}

void GpuBuffer::destroy(VulkanContext& ctx) {
    if (!ctx.device) return;
    if (mapped && memory) { vkUnmapMemory(ctx.device, memory); mapped = nullptr; }
    if (buffer) vkDestroyBuffer(ctx.device, buffer, nullptr);
    if (memory) vkFreeMemory(ctx.device, memory, nullptr);
    buffer = VK_NULL_HANDLE; memory = VK_NULL_HANDLE; size = 0; allocatedSize = 0; hostVisible = false;
}

void GpuBuffer::upload(VulkanContext& ctx, const void* data, VkDeviceSize bytes, VkDeviceSize offset) {
    if (bytes == 0) return;
    if (offset + bytes > size) throw std::runtime_error("GpuBuffer::upload out of bounds");
    if (hostVisible && mapped) {
        std::memcpy((char*)mapped + offset, data, (size_t)bytes);
        return;
    }
    GpuBuffer staging;
    staging.create(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    std::memcpy(staging.mapped, data, (size_t)bytes);
    VkCommandBuffer cmd = ctx.beginSingleTime();
    VkBufferCopy region{0, offset, bytes};
    vkCmdCopyBuffer(cmd, staging.buffer, buffer, 1, &region);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    ctx.endSingleTime(cmd);
    staging.destroy(ctx);
}

void GpuBuffer::download(VulkanContext& ctx, void* dst, VkDeviceSize bytes, VkDeviceSize offset) {
    if (bytes == 0) return;
    if (offset + bytes > size) throw std::runtime_error("GpuBuffer::download out of bounds");
    if (hostVisible && mapped) {
        std::memcpy(dst, (char*)mapped + offset, (size_t)bytes);
        return;
    }
    GpuBuffer staging;
    staging.create(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkCommandBuffer cmd = ctx.beginSingleTime();
    VkMemoryBarrier mb0{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb0.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb0.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb0, 0, nullptr, 0, nullptr);
    VkBufferCopy region{offset, 0, bytes};
    vkCmdCopyBuffer(cmd, buffer, staging.buffer, 1, &region);
    VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb1.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb1, 0, nullptr, 0, nullptr);
    ctx.endSingleTime(cmd);
    std::memcpy(dst, staging.mapped, (size_t)bytes);
    staging.destroy(ctx);
}

void* GpuBuffer::map(VulkanContext& ctx) {
    if (mapped) return mapped;
    if (!hostVisible) throw std::runtime_error("GpuBuffer::map on device-local buffer");
    VK_CHECK(vkMapMemory(ctx.device, memory, 0, VK_WHOLE_SIZE, 0, &mapped));
    return mapped;
}
void GpuBuffer::unmap(VulkanContext& ctx) {
    if (mapped && memory) { vkUnmapMemory(ctx.device, memory); mapped = nullptr; }
}

// ---------------- DescriptorLayout ----------------
void DescriptorLayout::create(VulkanContext& ctx, const std::vector<DescriptorBinding>& b) {
    bindings = b;
    std::vector<VkDescriptorSetLayoutBinding> vk;
    for (auto& x : b) {
        VkDescriptorSetLayoutBinding lb{};
        lb.binding = x.binding;
        lb.descriptorType = x.type;
        lb.descriptorCount = 1;
        lb.stageFlags = x.stages;
        vk.push_back(lb);
    }
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = (uint32_t)vk.size();
    ci.pBindings = vk.data();
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, &layout));
}
void DescriptorLayout::destroy(VulkanContext& ctx) {
    if (layout && ctx.device) vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    layout = VK_NULL_HANDLE;
}

std::vector<uint32_t> readSpirv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open SPIR-V: " + path);
    size_t n = (size_t)f.tellg();
    if (n == 0 || (n % 4) != 0) throw std::runtime_error("Invalid SPIR-V size: " + path);
    std::vector<uint32_t> data(n / 4);
    f.seekg(0);
    f.read((char*)data.data(), (std::streamsize)n);
    return data;
}

void ComputePipeline::create(VulkanContext& ctx, const std::string& spvFile,
                             const std::vector<DescriptorBinding>& descriptorBindings,
                             uint32_t pushBytes, const std::string& entry) {
    destroy(ctx);
    bindings = descriptorBindings;
    pushConstantSize = pushBytes;
    auto code = readSpirv(spvFile);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = code.size() * 4;
    smci.pCode = code.data();
    VK_CHECK(vkCreateShaderModule(ctx.device, &smci, nullptr, &module));

    DescriptorLayout dl;
    dl.create(ctx, descriptorBindings);
    setLayout = dl.layout;

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = pushBytes;

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &setLayout;
    if (pushBytes > 0) { plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr; }
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = entry.c_str();
    ci.layout = layout;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline));
}

void ComputePipeline::destroy(VulkanContext& ctx) {
    if (!ctx.device) return;
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (setLayout) vkDestroyDescriptorSetLayout(ctx.device, setLayout, nullptr);
    if (module) vkDestroyShaderModule(ctx.device, module, nullptr);
    pipeline = VK_NULL_HANDLE; layout = VK_NULL_HANDLE; setLayout = VK_NULL_HANDLE; module = VK_NULL_HANDLE;
}

// ---------------- DescriptorWriter ----------------
VkDescriptorSet DescriptorWriter::allocate(VkDescriptorSetLayout layout) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = ctx->descriptorPool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet s;
    VkResult r = vkAllocateDescriptorSets(ctx->device, &ai, &s);
    if (r != VK_SUCCESS) throw std::runtime_error("vkAllocateDescriptorSets failed (descriptor pool exhausted)");
    set = s;
    return set;
}

DescriptorWriter& DescriptorWriter::bufferInfo(uint32_t binding, const VkDescriptorBufferInfo& info) {
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &info;
    // Need the info to persist until update call; so we perform update immediately.
    vkUpdateDescriptorSets(ctx->device, 1, &w, 0, nullptr);
    return *this;
}
DescriptorWriter& DescriptorWriter::buffer(uint32_t binding, const GpuBuffer& buf, VkDeviceSize offset, VkDeviceSize range) {
    VkDescriptorBufferInfo info = buf.desc(offset, range);
    return bufferInfo(binding, info);
}
DescriptorWriter& DescriptorWriter::image(uint32_t binding, VkImageView view, VkSampler sampler, VkImageLayout layout, VkDescriptorType type) {
    VkDescriptorImageInfo info{};
    info.imageView = view; info.sampler = sampler; info.imageLayout = layout;
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = type;
    w.pImageInfo = &info;
    vkUpdateDescriptorSets(ctx->device, 1, &w, 0, nullptr);
    return *this;
}
DescriptorWriter& DescriptorWriter::storageImage(uint32_t binding, VkImageView view, VkImageLayout layout) {
    VkDescriptorImageInfo info{};
    info.imageView = view; info.sampler = VK_NULL_HANDLE; info.imageLayout = layout;
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w.pImageInfo = &info;
    vkUpdateDescriptorSets(ctx->device, 1, &w, 0, nullptr);
    return *this;
}

// ---------------- GpuProfiler ----------------
void GpuProfiler::reset(VkCommandBuffer cmd) {
    entries.clear(); lastMs.clear(); nextSlot = 0;
    if (ctx) ctx->resetTimestamps(cmd, ctx->kMaxTimestamps);
}
void GpuProfiler::stamp(VkCommandBuffer cmd, const std::string& name) {
    if (!ctx || !ctx->hasTimestamps || nextSlot >= VulkanContext::kMaxTimestamps) return;
    ctx->writeTimestamp(cmd, nextSlot);
    entries.push_back({name, nextSlot});
    nextSlot++;
}
void GpuProfiler::collect(std::vector<std::pair<std::string, double>>& out) {
    out.clear();
    if (!ctx || !ctx->hasTimestamps || entries.empty()) return;
    std::vector<double> times;
    ctx->readTimestamps(0, nextSlot, times);
    for (size_t i = 0; i + 1 < entries.size(); i += 2) {
        double dt = times[entries[i + 1].slot] - times[entries[i].slot];
        out.push_back({entries[i].name, dt});
    }
}

} // namespace sdfc
