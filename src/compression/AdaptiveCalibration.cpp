#include "AdaptiveCalibration.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace sdfc {

const char* adaptiveCalibFeatureName(int index) {
    static const char* names[CalibFeatureCount] = {
        "const_base", "arith", "coeff_load", "metadata_load", "locality",
        "divergence", "gradient", "residual", "traversal", "page_access",
        "blending", "working_set_kb"
    };
    if (index < 0 || index >= CalibFeatureCount) return "unknown";
    return names[index];
}

AdaptiveCalibration builtinPortableCalibration() {
    AdaptiveCalibration c;
    c.valid = true;
    c.usedFallback = true;
    c.source = "builtin-portable-fallback";
    c.deviceName = "portable-fallback";
    c.driverName = "portable";
    c.driverInfo = "built-in conservative fallback coefficients";
    // Conservative portable fallback (non-negative), derived from rounded
    // measured GPU calibration ranges; replaced by device-specific Vulkan
    // timestamp calibration when a valid calibration JSON is supplied.
    c.coefficientsNs = {0.050, 0.008, 0.017, 0.004, 0.0002, 0.140, 0.004, 0.095, 0.005, 0.002, 0.004, 0.00025};
    return c;
}

static bool extractString(const std::string& text, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = text.find(pat);
    if (p == std::string::npos) return false;
    p = text.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    p = text.find('"', p + 1);
    if (p == std::string::npos) return false;
    size_t e = p + 1;
    std::string s;
    while (e < text.size() && text[e] != '"') {
        if (text[e] == '\\' && e + 1 < text.size()) { ++e; s.push_back(text[e]); }
        else s.push_back(text[e]);
        ++e;
    }
    if (e >= text.size()) return false;
    out = s;
    return true;
}

static bool extractNumber(const std::string& text, const std::string& key, double& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = text.find(pat);
    if (p == std::string::npos) return false;
    p = text.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    const char* start = text.c_str() + p + 1;
    while (*start && (*start == ' ' || *start == '\t' || *start == '\n' || *start == '\r')) start++;
    char* end = nullptr;
    double v = std::strtod(start, &end);
    if (!end || end == start) return false;
    out = v;
    return std::isfinite(v);
}

bool parseAdaptiveCalibrationJson(const std::string& text, AdaptiveCalibration& out, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    AdaptiveCalibration c;
    std::string schema;
    if (!extractString(text, "schema", schema)) return fail("calibration JSON missing schema");
    if (schema != "adaptive2-calibration-v1") return fail("unsupported calibration schema '" + schema + "'");
    c.schema = schema;
    extractString(text, "source", c.source);
    extractString(text, "deviceName", c.deviceName);
    extractString(text, "driverName", c.driverName);
    extractString(text, "driverInfo", c.driverInfo);
    double num = 0;
    if (extractNumber(text, "vendorId", num)) c.vendorId = (uint32_t)std::max(0.0, num);
    if (extractNumber(text, "deviceId", num)) c.deviceId = (uint32_t)std::max(0.0, num);
    if (extractNumber(text, "driverVersion", num)) c.driverVersion = (uint32_t)std::max(0.0, num);
    if (extractNumber(text, "apiVersion", num)) c.apiVersion = (uint32_t)std::max(0.0, num);
    if (extractNumber(text, "timestampPeriodNs", num)) c.timestampPeriodNs = (float)num;
    if (extractNumber(text, "resolutionValidBits", num)) c.resolutionValidBits = (int)num;
    extractNumber(text, "r2Train", c.r2Train);
    extractNumber(text, "maeTrainNs", c.maeTrainNs);
    extractNumber(text, "r2Validation", c.r2Validation);
    extractNumber(text, "maeValidationNs", c.maeValidationNs);
    extractNumber(text, "mapeValidation", c.mapeValidation);
    if (extractNumber(text, "validationRows", num)) c.validationRows = (int)num;
    size_t p = text.find("\"coefficientsNs\"");
    if (p == std::string::npos) return fail("calibration JSON missing coefficientsNs");
    p = text.find('[', p);
    if (p == std::string::npos) return fail("calibration JSON malformed coefficientsNs");
    p++;
    int count = 0;
    while (p < text.size() && text[p] != ']' && count < CalibFeatureCount) {
        while (p < text.size() && (text[p] == ' ' || text[p] == '\n' || text[p] == '\r' || text[p] == '\t' || text[p] == ',')) p++;
        if (p >= text.size() || text[p] == ']') break;
        char* end = nullptr;
        double v = std::strtod(text.c_str() + p, &end);
        if (!end || end == text.c_str() + p) return fail("calibration JSON invalid coefficient");
        if (!std::isfinite(v)) return fail("calibration JSON non-finite coefficient");
        if (v < -1e-9) return fail("calibration JSON negative coefficient");
        c.coefficientsNs[(size_t)count++] = std::max(0.0, v);
        p = (size_t)(end - text.c_str());
    }
    if (count != CalibFeatureCount) return fail("calibration JSON expected 12 coefficients");
    double sum = 0;
    for (double v : c.coefficientsNs) sum += v;
    if (!(sum > 0.0) || !std::isfinite(sum)) return fail("calibration JSON coefficients sum is invalid");
    if (!(c.r2Validation >= -1.0 && c.r2Validation <= 1.0001)) return fail("calibration JSON invalid validation R2");
    c.valid = true;
    c.usedFallback = (c.source.find("fallback") != std::string::npos);
    out = c;
    return true;
}

bool loadAdaptiveCalibration(const std::string& path, AdaptiveCalibration& out, std::string* err) {
    std::ifstream f(path);
    if (!f) {
        if (err) *err = "cannot open calibration file '" + path + "'";
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    AdaptiveCalibration c;
    std::string perr;
    if (!parseAdaptiveCalibrationJson(ss.str(), c, &perr)) {
        if (err) *err = perr + " (" + path + ")";
        return false;
    }
    c.path = path;
    out = c;
    return true;
}

static std::string jsonEscape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else o.push_back(c);
    }
    return o;
}

std::string adaptiveCalibrationToJson(const AdaptiveCalibration& c) {
    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(9);
    o << "{\n";
    o << "  \"schema\": \"" << jsonEscape(c.schema) << "\",\n";
    o << "  \"source\": \"" << jsonEscape(c.source) << "\",\n";
    o << "  \"deviceName\": \"" << jsonEscape(c.deviceName) << "\",\n";
    o << "  \"driverName\": \"" << jsonEscape(c.driverName) << "\",\n";
    o << "  \"driverInfo\": \"" << jsonEscape(c.driverInfo) << "\",\n";
    o << "  \"vendorId\": " << c.vendorId << ",\n";
    o << "  \"deviceId\": " << c.deviceId << ",\n";
    o << "  \"driverVersion\": " << c.driverVersion << ",\n";
    o << "  \"apiVersion\": " << c.apiVersion << ",\n";
    o << "  \"timestampPeriodNs\": " << c.timestampPeriodNs << ",\n";
    o << "  \"resolutionValidBits\": " << c.resolutionValidBits << ",\n";
    o << "  \"r2Train\": " << c.r2Train << ", \"maeTrainNs\": " << c.maeTrainNs << ",\n";
    o << "  \"r2Validation\": " << c.r2Validation << ", \"maeValidationNs\": " << c.maeValidationNs
      << ", \"mapeValidation\": " << c.mapeValidation << ", \"validationRows\": " << c.validationRows << ",\n";
    o << "  \"featureNames\": [";
    for (int i = 0; i < CalibFeatureCount; ++i) o << (i ? ", " : "") << "\"" << adaptiveCalibFeatureName(i) << "\"";
    o << "],\n";
    o << "  \"coefficientsNs\": [";
    for (int i = 0; i < CalibFeatureCount; ++i) {
        if (i) o << ", ";
        o << c.coefficientsNs[(size_t)i];
    }
    o << "]\n}\n";
    return o.str();
}

} // namespace sdfc
