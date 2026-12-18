#pragma once
#include "../core/Vulkan.hpp"
#include "../mesh/GpuBvh.hpp"
#include "Representation.hpp"
#include "PrimitiveDiscovery.hpp"
#include "OctreeBuilder.hpp"
#include "Spectral.hpp"
#include "Symmetry.hpp"
#include "Validation.hpp"
#include <vector>
#include <string>

namespace sdfc {

struct CompressionOutput {
    CompressedAsset asset;
    bool ok = false;
    std::string error;
    std::vector<std::string> stageLog;
    MeshData mesh; // kept for callers that want reference mesh metadata
};

class Compressor {
public:
    void init(VulkanContext& ctx);
    void destroy();
    bool compress(const CompressionConfig& cfg, CompressionOutput& out, bool saveToFile = true);
private:
    VulkanContext* ctx = nullptr;
    bool ready = false;
    PrimitiveDiscovery discovery;
    OctreeBuilder octreeBuilder;
    SpectralAnalyzer spectral;
    SymmetryDetector symmetry;
    Validator validator;
};

} // namespace sdfc
