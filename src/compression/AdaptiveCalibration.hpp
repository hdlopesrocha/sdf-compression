#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace sdfc {

// Feature order shared by the Vulkan calibration microbenchmark and the
// Adaptive 2.0 cost model (`src/compression/AdaptiveCalibration.cpp`).
enum AdaptiveCalibFeature : int {
    CalibConstBase = 0,
    CalibArith = 1,
    CalibCoeffLoad = 2,
    CalibMetadataLoad = 3,
    CalibLocality = 4,
    CalibDivergence = 5,
    CalibGradient = 6,
    CalibResidual = 7,
    CalibTraversal = 8,
    CalibPageAccess = 9,
    CalibBlending = 10,
    CalibWorkingSetKB = 11,
    CalibFeatureCount = 12
};

struct AdaptiveCalibration {
    bool valid = false;
    bool usedFallback = false;
    std::string schema = "adaptive2-calibration-v1";
    std::string source = "builtin-portable-fallback";
    std::string path;
    std::string deviceName = "portable-fallback";
    std::string driverName = "unknown";
    std::string driverInfo = "unknown";
    uint32_t vendorId = 0, deviceId = 0, driverVersion = 0, apiVersion = 0;
    float timestampPeriodNs = 0.0f;
    int resolutionValidBits = 0;
    double r2Train = 0.0, maeTrainNs = 0.0;
    double r2Validation = 0.0, maeValidationNs = 0.0, mapeValidation = 0.0;
    int validationRows = 0;
    std::array<double, CalibFeatureCount> coefficientsNs{};
    std::string error; // why fallback was selected, if any

    double predictNs(const std::array<double, CalibFeatureCount>& f) const {
        double ns = 0.0;
        for (int i = 0; i < CalibFeatureCount; ++i) ns += coefficientsNs[(size_t)i] * f[(size_t)i];
        return ns;
    }
};

const char* adaptiveCalibFeatureName(int index);
AdaptiveCalibration builtinPortableCalibration();
bool loadAdaptiveCalibration(const std::string& path, AdaptiveCalibration& out, std::string* err);
bool parseAdaptiveCalibrationJson(const std::string& text, AdaptiveCalibration& out, std::string* err);
std::string adaptiveCalibrationToJson(const AdaptiveCalibration& cal);

} // namespace sdfc
