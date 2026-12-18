#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <stdexcept>
#include <functional>
#include "Log.hpp"

struct GLFWwindow;

namespace sdfc {

inline void vkCheck(VkResult r, const char* what, const char* file = __FILE__, int line = __LINE__) {
    if (r != VK_SUCCESS) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "Vulkan error %d in %s (%s:%d)", (int)r, what, file, line);
        throw std::runtime_error(buf);
    }
}
#define VK_CHECK(x) ::sdfc::vkCheck((x), #x, __FILE__, __LINE__)

struct VulkanContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties deviceProps{};
    VkPhysicalDeviceMemoryProperties memProps{};
    VkPhysicalDeviceFeatures features{};
    uint32_t apiVersion = VK_API_VERSION_1_2;
    bool hasSurface = false;
    bool hasTimestamps = false;
    float timestampPeriodNs = 0.0f;
    // Device format capability query for GPU texture codecs (BC4).
    bool bc4UnormBlock = false, bc4SnormBlock = false;
    bool bc4UnormSampled = false, bc4SnormSampled = false;
    bool bc4UnormFiltered = false, bc4SnormFiltered = false;
    std::string deviceName;
    std::string shaderDir = "build/shaders";
    bool validation = false;

    // Timestamp query pool (per-frame slots)
    static constexpr uint32_t kMaxTimestamps = 512;
    VkQueryPool queryPool = VK_NULL_HANDLE;

    void init(bool wantPresentation, GLFWwindow* window = nullptr,
              bool enableValidation = false, const std::string& shaderDir_ = "build/shaders");
    void shutdown();

    uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags props) const;
    VkCommandBuffer beginSingleTime();
    void endSingleTime(VkCommandBuffer cmd);
    void submitAndWait(VkCommandBuffer cmd);

    // Timestamp helpers
    void resetTimestamps(VkCommandBuffer cmd, uint32_t count);
    void writeTimestamp(VkCommandBuffer cmd, uint32_t slot);
    void readTimestamps(uint32_t first, uint32_t count, std::vector<double>& msOut);
};

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize allocatedSize = 0;
    void* mapped = nullptr;
    bool hostVisible = false;

    void create(VulkanContext& ctx, VkDeviceSize bytes, VkBufferUsageFlags usage,
                VkMemoryPropertyFlags memProps = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                const void* initialData = nullptr);
    void destroy(VulkanContext& ctx);
    void upload(VulkanContext& ctx, const void* data, VkDeviceSize bytes, VkDeviceSize offset = 0);
    void download(VulkanContext& ctx, void* dst, VkDeviceSize bytes, VkDeviceSize offset = 0);
    void* map(VulkanContext& ctx);
    void unmap(VulkanContext& ctx);
    VkDescriptorBufferInfo desc(VkDeviceSize off = 0, VkDeviceSize range = VK_WHOLE_SIZE) const {
        return {buffer, off, range};
    }
};

struct DescriptorBinding {
    uint32_t binding;
    VkDescriptorType type;
    VkShaderStageFlags stages = VK_SHADER_STAGE_COMPUTE_BIT;
};

class DescriptorLayout {
public:
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    std::vector<DescriptorBinding> bindings;
    void create(VulkanContext& ctx, const std::vector<DescriptorBinding>& b);
    void destroy(VulkanContext& ctx);
};

class ComputePipeline {
public:
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    uint32_t pushConstantSize = 0;
    std::vector<DescriptorBinding> bindings;

    void create(VulkanContext& ctx, const std::string& spvFile,
                const std::vector<DescriptorBinding>& descriptorBindings,
                uint32_t pushBytes = 0, const std::string& entry = "main");
    void destroy(VulkanContext& ctx);
    void bind(VkCommandBuffer cmd) const { vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline); }
    void dispatch(VkCommandBuffer cmd, uint32_t gx, uint32_t gy, uint32_t gz) const {
        vkCmdDispatch(cmd, gx, gy, gz);
    }
};

class DescriptorWriter {
public:
    VulkanContext* ctx = nullptr;
    VkDescriptorSet set = VK_NULL_HANDLE;
    explicit DescriptorWriter(VulkanContext& c) : ctx(&c) {}
    VkDescriptorSet allocate(VkDescriptorSetLayout layout);
    DescriptorWriter& reuse(VkDescriptorSet existing) { set = existing; return *this; }
    DescriptorWriter& buffer(uint32_t binding, const GpuBuffer& buf, VkDeviceSize offset = 0, VkDeviceSize range = VK_WHOLE_SIZE);
    DescriptorWriter& bufferInfo(uint32_t binding, const VkDescriptorBufferInfo& info);
    DescriptorWriter& image(uint32_t binding, VkImageView view, VkSampler sampler, VkImageLayout layout,
                            VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    DescriptorWriter& storageImage(uint32_t binding, VkImageView view, VkImageLayout layout);
};

std::vector<uint32_t> readSpirv(const std::string& path);

inline void computeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

struct GpuProfiler {
    VulkanContext* ctx = nullptr;
    uint32_t nextSlot = 0;
    struct Entry { std::string name; uint32_t slot; };
    std::vector<Entry> entries;
    std::vector<double> lastMs;
    explicit GpuProfiler(VulkanContext& c) : ctx(&c) {}
    void reset(VkCommandBuffer cmd);
    void stamp(VkCommandBuffer cmd, const std::string& name);
    void collect(std::vector<std::pair<std::string, double>>& out);
    void clear() { entries.clear(); lastMs.clear(); nextSlot = 0; }
};

} // namespace sdfc
