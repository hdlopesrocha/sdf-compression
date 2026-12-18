#pragma once
#include <string>
#include <cstdint>

namespace sdfc {

// Writes an 8-bit RGBA image to PNG using stb_image_write (header-only system library).
bool writePngRGBA(const std::string& path, int width, int height, const uint8_t* rgba);
bool writePngRGB(const std::string& path, int width, int height, const uint8_t* rgb);

} // namespace sdfc
