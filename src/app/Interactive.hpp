#pragma once
#include <string>

namespace sdfc {
int runInteractive(const std::string& assetPath, const std::string& inputPath,
                   const std::string& preset, int autoCloseFrames,
                   const std::string& compareDir = "assets/algorithms",
                   const std::string& compareView = "single",
                   const std::string& compareA = "", const std::string& compareB = "",
                   const std::string& lodMode = "auto", int manualLod = -1, float targetPx = -1.0f);
}
