#pragma once
#include "Representation.hpp"
#include "../mesh/GpuBvh.hpp"
#include "Spectral.hpp"
#include <string>
#include <vector>
#include <functional>
#include <memory>

namespace sdfc {

// Shared context passed to all new codec builders. Reference generation and validation are
// owned by Compressor/Validator; codecs only consume the reference grid and shared analysis.
struct CodecContext {
    VulkanContext* vk = nullptr;
    const std::vector<float>* grid = nullptr; // dim^3 reference SDF (x fastest)
    int dim = 0;
    Vec3 gridMin{}, gridMax{};
    const CompressionConfig* cfg = nullptr;
    const SymmetryInfo* symmetry = nullptr;
    const SpectralInfo* spectral = nullptr;
    const Expression* expression = nullptr;
    bool bc4UnormSupported = false;
    bool bc4SnormSupported = false;
    bool bc4UnormSampled = false;
    bool bc4SnormSampled = false;
    std::string deviceName;

    float sampleGrid(const Vec3& p) const;
    float sampleGridAt(int x, int y, int z) const;
};

struct CodecCapabilities {
    bool progressiveLods = false;
    bool usesRuntimeCache = false;
    bool directGpuDecode = true;
    bool requiresExpression = false;
    bool supportsEntropyCoding = false;
    bool supportsAdaptiveMix = false;
    int evaluatorType = 0;
    const char* boundClass = "empirical"; // empirical | lipschitz | certified
};

// Unified output for codec builders. Existing tree conventions (OctreeData + GpuNode) are
// reused; block codecs use a root octree node and encode LOD layers in FLDD metadata.
struct CodecBuildOutput {
    OctreeData tree;
    AlgorithmData alg;
    CodecMetadata codec;
    std::vector<std::string> log;
    int maxDepthReached = 0;
};

// Common codec interface. Legacy algorithms are registered as adapters with metadata and
// their existing builders; new codecs implement the full interface via function hooks.
class ICodec {
public:
    virtual ~ICodec() = default;
    virtual CompressionAlgorithm id() const = 0;
    virtual const char* name() const = 0;
    virtual const char* description() const = 0;
    virtual CodecCapabilities capabilities() const = 0;
    virtual bool validateConfig(const CompressionConfig&, std::string*) const { return true; }
    virtual bool compress(CodecContext& ctx, CodecBuildOutput& out, std::string* err) = 0;
    virtual bool validateDiskPayload(const CompressedAsset&, std::string*) const { return true; }
    virtual bool prepareRuntime(CompressedAsset&, std::string*) const { return true; }
};

struct CodecInfo {
    CompressionAlgorithm algorithm = CompressionAlgorithm::Hybrid;
    int id = 0;
    std::string name;
    std::string description;
    int evaluatorType = 0;
    bool legacy = false;
    bool newCodec = false;
    bool adaptive = false;
    bool progressiveLods = false;
    bool usesRuntimeCache = false;
    std::string boundClass = "empirical";
    std::function<ICodec*()> factory;
};

// Central registry for all compression algorithms (existing and new). Names, descriptions,
// parsing, evaluator ids, capabilities, builders, disk validation and runtime preparation
// are resolved here instead of scattering algorithm conditionals across the application.
const std::vector<CodecInfo>& codecRegistry();
const CodecInfo* findCodecInfo(CompressionAlgorithm a);
const CodecInfo* findCodecInfoByName(const std::string& name);
bool parseCodecName(const std::string& name, CompressionAlgorithm& out);
const char* codecName(CompressionAlgorithm a);
const char* codecDescription(CompressionAlgorithm a);
int codecEvaluatorType(CompressionAlgorithm a);
std::vector<CompressionAlgorithm> allCodecAlgorithms();
bool isNewCodecAlgorithm(CompressionAlgorithm a);
bool isAdaptiveAlgorithm(CompressionAlgorithm a);
bool buildWithCodecRegistry(CodecContext& ctx, CompressionAlgorithm a, CodecBuildOutput& out, std::string* err);
bool validateNewCodecDiskPayload(const CompressedAsset& asset, std::string* err);
bool prepareNewCodecRuntime(CompressedAsset& asset, std::string* err);
bool isNewEvaluatorType(int evaluatorType);       // 8..13
bool isCachedRuntimeEvaluator(int evaluatorType); // 8,9,11 plus adaptive cache nodes
bool isProgressiveGridEvaluator(int evaluatorType); // 8,9,10,11,12,13 (cutoff = LOD index or region depth)

const char* codecRegistryVersion();

} // namespace sdfc
