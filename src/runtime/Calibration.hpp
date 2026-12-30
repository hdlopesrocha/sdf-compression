#pragma once
#include "../core/Vulkan.hpp"
#include <string>

namespace sdfc {

struct CalibrationOptions {
    std::string outPath = "assets/calibration/current.json";
    std::string portableFallbackPath; // optional second JSON with portable coefficients
    int repeats = 7;
    int warmup = 2;
    int iterations = 32;
    uint32_t seed = 42u;
    bool verbose = false;
};

// Runs the Vulkan timestamp microbenchmark suite, fits the calibrated cost
// model with a held-out validation split and writes separate calibration
// metadata JSON. Returns 0 on success.
int runGpuCalibration(VulkanContext& ctx, const CalibrationOptions& opt);

} // namespace sdfc
