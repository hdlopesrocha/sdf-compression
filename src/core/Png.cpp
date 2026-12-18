#include "Png.hpp"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb/stb_image_write.h>

namespace sdfc {
bool writePngRGBA(const std::string& path, int width, int height, const uint8_t* rgba) {
    return stbi_write_png(path.c_str(), width, height, 4, rgba, width * 4) != 0;
}
bool writePngRGB(const std::string& path, int width, int height, const uint8_t* rgb) {
    return stbi_write_png(path.c_str(), width, height, 3, rgb, width * 3) != 0;
}
} // namespace sdfc
