#pragma once
#include "Codec.hpp"
#include <string>
#include <vector>

namespace sdfc {

// Compact trainer export (.nevs) parser shared by the codec importer and CLI inspection.
struct NeuralModelNodeRecord {
    Vec3 center{};
    float half = 0.0f;
    int32_t parent = -1;
    int32_t firstChild = -1;
    int32_t depth = 0;
    uint32_t flags = 0;
    int32_t maxAvailableLod = 0;
    int32_t primitiveCount = 0;
    int32_t explanation = 0;
    float empiricalError = 0.0f;
    float certifiedBound = 0.0f;
    float evalCost = 0.0f;
    std::vector<float> errorBounds;
    std::vector<float> rmsErrors;
};
struct NeuralModelPackage {
    uint32_t version = 0;
    std::string metadataJson;
    std::vector<uint32_t> flddWords;
    std::vector<NeuralModelNodeRecord> nodes;
    int maxLods = 0;
    int maxDepth = 0;
    float blendDelta = 0.0f;
    Vec3 rootMin{-0.62f, -0.62f, -0.62f};
    Vec3 rootMax{0.62f, 0.62f, 0.62f};
    std::vector<int> lodDepth;
    uint32_t flags = 0;
};
bool loadNeuralModelPackage(const std::string& path, NeuralModelPackage& out, std::string* errOut = nullptr);
std::string resolveNeuralModelPath(const std::string& path, const std::string& paretoSelection);
bool printNeuralModelInspection(const std::string& path, std::string* errOut = nullptr);

bool validateNeuralEvolutionaryConfig(const CompressionConfig& cfg, std::string* err);
bool buildNeuralEvolutionaryAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err);
bool validateNeuralEvolutionaryPayload(const CompressedAsset& asset, std::string* err);
bool prepareNeuralEvolutionaryRuntime(CompressedAsset& asset, std::string* err);
// Lower EHSC composite dictionary references (kind 1) and compact polynomial template
// references (opcode 10) into standard FLDD type-14 instructions for GPU upload. The stored
// on-disk payload is untouched; runtime lowering accepts the validated format while keeping the
// bounded evaluator instruction stream free of nested template dispatch.
std::vector<uint32_t> lowerNeuralEvolutionaryRuntimeWords(const std::vector<uint32_t>& src);

} // namespace sdfc
