#pragma once
#include "Representation.hpp"
#include <string>

namespace sdfc {

// Versioned extensible binary format. Major version is stored in the header; newer major
// versions are rejected with a clear error, newer minor versions are accepted when only
// optional chunks were added (unknown chunks are skipped).
static constexpr uint32_t kAssetFormatVersion = (1u << 16) | 7u; // major 1, minor 7 (XDF paged runtime FLDD type 15 + XDF CDEC/META stats; v1.1+ readable)

bool saveAsset(const std::string& path, const CompressedAsset& asset, std::string* errorOut = nullptr);
bool loadAsset(const std::string& path, CompressedAsset& asset, std::string* errorOut = nullptr, std::string* infoOut = nullptr);

uint16_t encodeHalfBits(float f);
float decodeHalfBits(uint16_t h);

} // namespace sdfc
