#pragma once
#include "Codec.hpp"
#include <string>
#include <vector>

namespace sdfc {

bool validateAdaptiveConfig(const CompressionConfig& cfg, std::string* err);
bool buildAdaptiveAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err);
bool validateAdaptivePayload(const CompressedAsset& asset, std::string* err);
bool prepareAdaptiveRuntime(CompressedAsset& asset, std::string* err);

// Parse the adaptive candidate list (returns bitmask over AdaptiveCodecId 0..9).
uint32_t parseAdaptiveCodecMask(const std::string& list, std::string* err);
bool adaptiveCodecEnabled(const CompressionConfig& cfg, AdaptiveCodecId id);
const char* adaptiveCodecDisplayName(int codecId);

} // namespace sdfc
