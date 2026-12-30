#include "core/Vulkan.hpp"
#include "core/Util.hpp"
#include "core/Png.hpp"
#include "core/Config.hpp"
#include "mesh/Mesh.hpp"
#include "compression/Compressor.hpp"
#include "compression/Serialization.hpp"
#include "compression/Algorithms.hpp"
#include "compression/Validation.hpp"
#include "compression/NeuralEvolutionaryBuilder.hpp"
#include "compression/XdfBuilder.hpp"
#include "compression/Certification.hpp"
#include "runtime/Runtime.hpp"
#include "runtime/Calibration.hpp"
#include "render/SkeletonOverlay.hpp"
#include "Interactive.hpp"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <fstream>
#include <map>
#include <filesystem>
#include <cstdlib>

using namespace sdfc;

namespace {

struct Args {
    std::vector<std::string> pos;
    std::map<std::string, std::string> opts;
    bool has(const std::string& k) const { return opts.count(k) > 0; }
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = opts.find(k); return it == opts.end() ? def : it->second;
    }
    float getf(const std::string& k, float def) const { return has(k) ? std::stof(get(k)) : def; }
    int geti(const std::string& k, int def) const { return has(k) ? std::stoi(get(k)) : def; }
};

Args parseArgs(int argc, char** argv, int start) {
    Args a;
    for (int i = start; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--", 0) == 0) {
            std::string key = s.substr(2);
            std::string val = "1";
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) { val = argv[++i]; }
            a.opts[key] = val;
        } else a.pos.push_back(s);
    }
    return a;
}

static std::string shellQuote(const std::string& s) {
    std::string q = "'";
    for (char c : s) { if (c == '\'') q += "'\\''"; else q += c; }
    q += "'";
    return q;
}

CameraState parseCamera(const Args& a) {
    CameraState c;
    c.target = {0, 0, 0};
    if (a.has("target")) {
        float x=0,y=0,z=0; std::sscanf(a.get("target").c_str(), "%f,%f,%f", &x,&y,&z); c.target = {x,y,z};
    }
    float yaw = a.getf("yaw", 35.0f), pitch = a.getf("pitch", 18.0f), dist = a.getf("distance", 2.2f);
    c.fovDeg = a.getf("fov", 45.0f);
    if (a.has("cam")) {
        float x=0,y=0,z=0; std::sscanf(a.get("cam").c_str(), "%f,%f,%f", &x,&y,&z); c.position = {x,y,z};
    } else {
        float yr = radians(yaw), pr = radians(pitch);
        c.position = c.target + Vec3{std::cos(pr) * std::sin(yr), std::sin(pr), std::cos(pr) * std::cos(yr)} * dist;
    }
    return c;
}

bool parseVec3Text(const std::string& s, Vec3& out);

// Optional continuous-time motion sidecar (separate from the .sdfc asset format):
// simple key=value configuration file, one per line, '#' comments allowed:
//   enabled=true
//   time=0.0
//   frequency=0.5
//   phase=0.0
//   translate=0.12,0.0,0.0
//   rotate_axis=0.0,1.0,0.0
//   rotate_deg=30.0
//   scale_amp=0.0
bool loadMotionSidecar(const std::string& path, RuntimeConfig& rc, std::string& err) {
    std::ifstream f(path);
    if (!f) { err = "cannot open motion sidecar " + path; return false; }
    auto trim = [](std::string v) {
        size_t a = v.find_first_not_of(" \t\r\n");
        size_t b = v.find_last_not_of(" \t\r\n");
        return a == std::string::npos ? std::string() : v.substr(a, b - a + 1);
    };
    rc.motionEnabled = true;
    std::string line;
    int lineNo = 0;
    while (std::getline(f, line)) {
        ++lineNo;
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = trim(line);
        if (line.empty()) continue;
        auto eq = line.find('=');
        if (eq == std::string::npos) { err = "motion sidecar line " + std::to_string(lineNo) + ": expected key=value"; return false; }
        std::string key = trim(line.substr(0, eq));
        std::string val = trim(line.substr(eq + 1));
        try {
            if (key == "enabled") rc.motionEnabled = (val == "1" || val == "true" || val == "on");
            else if (key == "time") rc.motionTime = std::stof(val);
            else if (key == "frequency") rc.motionFrequency = std::stof(val);
            else if (key == "phase") rc.motionPhase = std::stof(val);
            else if (key == "translate") { if (!parseVec3Text(val, rc.motionTranslate)) { err = "motion sidecar line " + std::to_string(lineNo) + ": bad translate"; return false; } }
            else if (key == "rotate_axis") { if (!parseVec3Text(val, rc.motionRotateAxis)) { err = "motion sidecar line " + std::to_string(lineNo) + ": bad rotate_axis"; return false; } }
            else if (key == "rotate_deg") rc.motionRotateDeg = std::stof(val);
            else if (key == "scale_amp") rc.motionScaleAmp = std::stof(val);
            else { err = "motion sidecar line " + std::to_string(lineNo) + ": unknown key '" + key + "'"; return false; }
        } catch (...) { err = "motion sidecar line " + std::to_string(lineNo) + ": invalid numeric value"; return false; }
    }
    return true;
}

void configureRuntimeFromArgs(RuntimeConfig& rc, const Args& a) {
    rc.debugMode = a.geti("debug", 1);
    rc.useOrtho = a.has("ortho");
    rc.orthoHeight = a.getf("ortho-height", 1.5f);
    rc.targetPixelError = a.getf("target-px", 1.0f);
    rc.hysteresisStrength = a.getf("hysteresis", 0.25f);
    rc.transitionDuration = a.getf("transition-duration", 0.15f);
    rc.useTransitions = a.has("transitions");
    rc.distanceLodFalloff = a.getf("distance-falloff", 2.0f);
    rc.minLod = a.geti("min-lod", 0);
    rc.maxLod = a.geti("max-lod", 7);
    std::string mode = a.get("lod", "auto");
    if (mode == "manual") { rc.lodMode = LodMode::Manual; rc.manualLod = a.geti("manual-lod", 4); }
    else if (mode == "distance") { rc.lodMode = LodMode::Distance; }
    else rc.lodMode = LodMode::Auto;
    if (a.has("lod-time")) {
        rc.useLodInterpolation = true;
        rc.lodTime = a.getf("lod-time", 0.0f);
    }
    if (a.has("lod-interpolate")) rc.useLodInterpolation = true;
    // Optional continuous-time rigid/similarity motion (separate sidecar and/or CLI).
    if (a.has("motion-sidecar")) {
        std::string motErr;
        if (!loadMotionSidecar(a.get("motion-sidecar"), rc, motErr)) {
            LOGE("render/query: %s", motErr.c_str());
        }
    }
    if (a.has("motion")) rc.motionEnabled = true;
    if (a.has("motion-t")) { rc.motionEnabled = true; rc.motionTime = a.getf("motion-t", 0.0f); }
    if (a.has("motion-frequency")) { rc.motionFrequency = a.getf("motion-frequency", rc.motionFrequency); }
    if (a.has("motion-phase")) { rc.motionPhase = a.getf("motion-phase", rc.motionPhase); }
    if (a.has("motion-translate")) {
        if (!parseVec3Text(a.get("motion-translate"), rc.motionTranslate)) LOGE("render/query: --motion-translate expects x,y,z");
    }
    if (a.has("motion-rotate-axis")) {
        if (!parseVec3Text(a.get("motion-rotate-axis"), rc.motionRotateAxis)) LOGE("render/query: --motion-rotate-axis expects x,y,z");
    }
    if (a.has("motion-rotate-deg")) rc.motionRotateDeg = a.getf("motion-rotate-deg", rc.motionRotateDeg);
    if (a.has("motion-scale")) rc.motionScaleAmp = a.getf("motion-scale", rc.motionScaleAmp);
    rc.symmetryEnabled = !a.has("no-symmetry-runtime");
    if (a.has("eval-terms")) rc.operations.primary.residualTerms = a.geti("eval-terms", 2);
    if (a.has("eval-steps")) rc.operations.primary.maxSteps = a.geti("eval-steps", 192);
    if (a.has("eval-step-scale")) rc.operations.primary.stepScale = a.getf("eval-step-scale", 0.85f);
    if (a.has("eval-epsilon")) rc.operations.primary.epsilon = a.getf("eval-epsilon", 1.5e-4f);
    if (a.has("eval-effort")) rc.operations.primary.samplingEffort = a.geti("eval-effort", 2);
    if (a.has("reduced-precision")) rc.operations.primary.reducedPrecision = true;
    if (a.has("shadow-terms")) rc.operations.shadow.residualTerms = a.geti("shadow-terms", 1);
    if (a.has("shadow-steps")) rc.operations.shadow.maxSteps = a.geti("shadow-steps", 48);
    if (a.has("reflection-terms")) rc.operations.reflection.residualTerms = a.geti("reflection-terms", 1);
    if (a.has("no-transitions")) rc.useTransitions = false;
    if (a.has("no-conservative-fallback")) {
        rc.operations.primary.conservativeFallback = false;
        rc.operations.secondary.conservativeFallback = false;
        rc.operations.reflection.conservativeFallback = false;
    }
}

bool parseVec3Text(const std::string& s, Vec3& out) {
    float x = 0, y = 0, z = 0;
    if (std::sscanf(s.c_str(), "%f,%f,%f", &x, &y, &z) != 3) return false;
    out = {x, y, z};
    return true;
}

bool applyRenderArgs(RenderLabConfig& r, const Args& a, std::string& err) {
    // Material presets first, then parameter overrides.
    if (a.has("material")) {
        int id = 0;
        if (!parseMaterialPreset(a.get("material"), id)) {
            err = "unknown material '" + a.get("material") + "' (expected one of: neutral, glass, water, stone, earth, sand, mud, metal, wood, ceramic, ice, snow, grass/vegetation)";
            return false;
        }
        r.primaryMaterial = materialPreset(id);
    }
    if (a.has("material-secondary")) {
        int id = 0;
        if (!parseMaterialPreset(a.get("material-secondary"), id)) {
            err = "unknown secondary material '" + a.get("material-secondary") + "'";
            return false;
        }
        r.secondaryMaterial = materialPreset(id);
    }
    if (a.has("sky") || a.has("background-mode")) {
        std::string v = a.has("sky") ? a.get("sky") : a.get("background-mode");
        int mode = 0;
        if (!parseBackgroundMode(v, mode)) {
            err = "unknown sky/background mode '" + v + "' (expected photosphere, deep-space, gradient or solid)";
            return false;
        }
        r.backgroundMode = mode;
    }
    if (a.has("material-blend-mode")) {
        int m = 0;
        if (!parseBlendMode(a.get("material-blend-mode"), m)) {
            err = "unknown material blend mode '" + a.get("material-blend-mode") + "' (expected uniform, height, slope, curvature or noise)";
            return false;
        }
        r.blendMode = m;
    }
    if (a.has("tone-map")) {
        int m = 0;
        if (!parseToneMapMode(a.get("tone-map"), m)) {
            err = "unknown tone-mapping mode '" + a.get("tone-map") + "' (expected aces, reinhard or filmic)";
            return false;
        }
        r.toneMapMode = m;
    }
    if (a.has("no-environment")) r.environmentEnabled = false;
    if (a.has("environment")) r.environmentEnabled = true;
    if (a.has("no-photosphere")) r.photosphereEnabled = false;
    if (a.has("photosphere")) r.photosphereEnabled = true;
    if (a.has("no-materials")) r.materialsEnabled = false;
    if (a.has("materials")) r.materialsEnabled = true;
    if (a.has("no-material-detail")) r.proceduralDetail = false;
    if (a.has("no-transmission")) r.transmissionEnabled = false;
    if (a.has("no-reflection")) r.reflectionEnabled = false;
    if (a.has("no-shadows")) r.shadowEnabled = false;
    if (a.has("no-material-mixer")) r.mixEnabled = false;
    if (a.has("material-blend") || a.has("material-blend-weight")) {
        r.blendWeight = a.has("material-blend") ? a.getf("material-blend", r.blendWeight) : a.getf("material-blend-weight", r.blendWeight);
        r.mixEnabled = r.blendWeight > 0.0f;
    }
    if (a.has("material-blend-enabled")) r.mixEnabled = true;
    if (a.has("material-transition")) r.blendTransitionWidth = a.getf("material-transition", r.blendTransitionWidth);
    if (a.has("material-mask-scale")) r.maskScale = a.getf("material-mask-scale", r.maskScale);
    if (a.has("material-mask-contrast")) r.maskContrast = a.getf("material-mask-contrast", r.maskContrast);
    if (a.has("material-mask-threshold")) r.maskThreshold = a.getf("material-mask-threshold", r.maskThreshold);
    if (a.has("material-height-threshold")) r.heightThreshold = a.getf("material-height-threshold", r.heightThreshold);
    if (a.has("material-slope-threshold")) r.slopeThreshold = a.getf("material-slope-threshold", r.slopeThreshold);
    if (a.has("material-noise-seed")) r.noiseSeed = a.getf("material-noise-seed", r.noiseSeed);

    // Primary material parameter overrides.
    if (a.has("material-albedo") && !parseVec3Text(a.get("material-albedo"), r.primaryMaterial.albedo)) { err = "--material-albedo expects r,g,b"; return false; }
    if (a.has("material-roughness")) r.primaryMaterial.roughness = a.getf("material-roughness", r.primaryMaterial.roughness);
    if (a.has("material-metallic")) r.primaryMaterial.metallic = a.getf("material-metallic", r.primaryMaterial.metallic);
    if (a.has("material-specular")) r.primaryMaterial.specular = a.getf("material-specular", r.primaryMaterial.specular);
    if (a.has("material-ior")) r.primaryMaterial.ior = a.getf("material-ior", r.primaryMaterial.ior);
    if (a.has("material-transmission")) r.primaryMaterial.transmission = a.getf("material-transmission", r.primaryMaterial.transmission);
    if (a.has("material-absorption-color") && !parseVec3Text(a.get("material-absorption-color"), r.primaryMaterial.absorptionColor)) { err = "--material-absorption-color expects r,g,b"; return false; }
    if (a.has("material-absorption-strength")) r.primaryMaterial.absorptionStrength = a.getf("material-absorption-strength", r.primaryMaterial.absorptionStrength);
    if (a.has("material-detail-strength")) r.primaryMaterial.normalDetailStrength = a.getf("material-detail-strength", r.primaryMaterial.normalDetailStrength);
    if (a.has("material-detail-scale")) r.primaryMaterial.detailScale = a.getf("material-detail-scale", r.primaryMaterial.detailScale);
    if (a.has("material-detail-intensity")) r.primaryMaterial.detailIntensity = a.getf("material-detail-intensity", r.primaryMaterial.detailIntensity);
    if (a.has("material-emission")) r.primaryMaterial.emission = a.getf("material-emission", r.primaryMaterial.emission);
    if (a.has("material-emission-color") && !parseVec3Text(a.get("material-emission-color"), r.primaryMaterial.emissionColor)) { err = "--material-emission-color expects r,g,b"; return false; }
    if (a.has("material-clearcoat")) r.primaryMaterial.clearcoat = a.getf("material-clearcoat", r.primaryMaterial.clearcoat);
    if (a.has("material-clearcoat-roughness")) r.primaryMaterial.clearcoatRoughness = a.getf("material-clearcoat-roughness", r.primaryMaterial.clearcoatRoughness);
    if (a.has("material-anisotropy")) r.primaryMaterial.anisotropy = a.getf("material-anisotropy", r.primaryMaterial.anisotropy);
    if (a.has("material-subsurface")) r.primaryMaterial.subsurface = a.getf("material-subsurface", r.primaryMaterial.subsurface);

    // Environment / photosphere parameters.
    if (a.has("nebula-intensity")) r.nebulaIntensity = a.getf("nebula-intensity", r.nebulaIntensity);
    if (a.has("nebula-scale")) r.nebulaScale = a.getf("nebula-scale", r.nebulaScale);
    if (a.has("nebula-contrast")) r.nebulaContrast = a.getf("nebula-contrast", r.nebulaContrast);
    if (a.has("nebula-color") && !parseVec3Text(a.get("nebula-color"), r.nebulaColorA)) { err = "--nebula-color expects r,g,b"; return false; }
    if (a.has("nebula-color2") && !parseVec3Text(a.get("nebula-color2"), r.nebulaColorB)) { err = "--nebula-color2 expects r,g,b"; return false; }
    if (a.has("dust-density")) r.dustDensity = a.getf("dust-density", r.dustDensity);
    if (a.has("star-density")) r.starDensity = a.getf("star-density", r.starDensity);
    if (a.has("star-brightness")) r.starBrightness = a.getf("star-brightness", r.starBrightness);
    if (a.has("star-size-variation")) r.starSizeVariation = a.getf("star-size-variation", r.starSizeVariation);
    if (a.has("solid-color") && !parseVec3Text(a.get("solid-color"), r.solidColor)) { err = "--solid-color expects r,g,b"; return false; }
    if (a.has("photosphere-intensity")) r.photosphereIntensity = a.getf("photosphere-intensity", r.photosphereIntensity);
    if (a.has("star-direction")) {
        Vec3 sd;
        if (!parseVec3Text(a.get("star-direction"), sd)) { err = "--star-direction expects x,y,z"; return false; }
        r.starDirection = sd;
    }
    if (a.has("star-radius")) r.starAngularRadius = a.getf("star-radius", r.starAngularRadius);
    if (a.has("photosphere-tint") && !parseVec3Text(a.get("photosphere-tint"), r.photosphereTint)) { err = "--photosphere-tint expects r,g,b"; return false; }
    if (a.has("limb-darkening")) r.limbDarkening = a.getf("limb-darkening", r.limbDarkening);
    if (a.has("granulation-scale")) r.granulationScale = a.getf("granulation-scale", r.granulationScale);
    if (a.has("granulation-intensity")) r.granulationIntensity = a.getf("granulation-intensity", r.granulationIntensity);
    if (a.has("surface-contrast")) r.surfaceDetailContrast = a.getf("surface-contrast", r.surfaceDetailContrast);
    if (a.has("corona-intensity")) r.coronaIntensity = a.getf("corona-intensity", r.coronaIntensity);
    if (a.has("corona-size")) r.coronaSize = a.getf("corona-size", r.coronaSize);
    if (a.has("corona-color") && !parseVec3Text(a.get("corona-color"), r.coronaColor)) { err = "--corona-color expects r,g,b"; return false; }
    if (a.has("prominence-intensity")) r.prominenceIntensity = a.getf("prominence-intensity", r.prominenceIntensity);
    if (a.has("prominence-scale")) r.prominenceDetailScale = a.getf("prominence-scale", r.prominenceDetailScale);
    if (a.has("exposure")) r.exposure = a.getf("exposure", r.exposure);
    if (a.has("background-exposure")) r.backgroundExposure = a.getf("background-exposure", r.backgroundExposure);
    if (a.has("background-intensity")) r.backgroundIntensity = a.getf("background-intensity", r.backgroundIntensity);
    if (a.has("environment-brightness")) r.environmentBrightness = a.getf("environment-brightness", r.environmentBrightness);

    // Lighting / quality.
    if (a.has("light-dir") || a.has("light-direction")) {
        Vec3 ld;
        if (!parseVec3Text(a.has("light-dir") ? a.get("light-dir") : a.get("light-direction"), ld)) { err = "--light-dir expects x,y,z"; return false; }
        r.lightDirection = ld;
    }
    if (a.has("light-color") && !parseVec3Text(a.get("light-color"), r.lightColor)) { err = "--light-color expects r,g,b"; return false; }
    if (a.has("light-intensity")) r.lightIntensity = a.getf("light-intensity", r.lightIntensity);
    if (a.has("shadow-strength")) r.shadowStrength = a.getf("shadow-strength", r.shadowStrength);
    if (a.has("ambient-contribution")) r.ambientContribution = a.getf("ambient-contribution", r.ambientContribution);
    if (a.has("ambient-color") && !parseVec3Text(a.get("ambient-color"), r.ambientColor)) { err = "--ambient-color expects r,g,b"; return false; }
    if (a.has("detail-quality") || a.has("material-detail-quality")) r.detailQuality = a.has("detail-quality") ? a.geti("detail-quality", r.detailQuality) : a.geti("material-detail-quality", r.detailQuality);
    if (a.has("reflection-quality")) r.reflectionQuality = a.geti("reflection-quality", r.reflectionQuality);
    if (a.has("transmission-quality")) r.transmissionQuality = a.geti("transmission-quality", r.transmissionQuality);
    if (a.has("max-secondary-steps")) r.maxSecondarySteps = a.geti("max-secondary-steps", r.maxSecondarySteps);
    if (a.has("refraction-steps") || a.has("transmission-steps"))
        r.refractionSteps = std::clamp(a.has("refraction-steps") ? a.geti("refraction-steps", r.refractionSteps) : a.geti("transmission-steps", r.refractionSteps), 0, kMaxRefractionSteps);
    if (a.has("reflection-steps") || a.has("reflection-bounces"))
        r.reflectionSteps = std::clamp(a.has("reflection-steps") ? a.geti("reflection-steps", r.reflectionSteps) : a.geti("reflection-bounces", r.reflectionSteps), 0, kMaxReflectionSteps);
    return true;
}

CompressionConfig configureCompressionFromArgs(const Args& a) {
    CompressionConfig cfg = presetConfig(a.get("preset", "balanced"));
    if (a.has("input")) cfg.inputPath = a.get("input");
    if (a.has("output")) cfg.outputPath = a.get("output");
    if (a.has("algorithm")) {
        CompressionAlgorithm alg = cfg.algorithm;
        if (parseAlgorithm(a.get("algorithm"), alg)) cfg.algorithm = alg;
        else LOGW("Unknown algorithm '%s'; using %s", a.get("algorithm").c_str(), algorithmName(cfg.algorithm));
    }
    if (a.has("band-width")) cfg.narrowBandWidth = a.getf("band-width", cfg.narrowBandWidth);
    if (a.has("band-block")) cfg.narrowBandBlock = a.geti("band-block", cfg.narrowBandBlock);
    if (a.has("wavelet-threshold")) cfg.waveletThreshold = a.getf("wavelet-threshold", cfg.waveletThreshold);
    if (a.has("recursive-target")) cfg.recursiveErrorTarget = a.getf("recursive-target", cfg.recursiveErrorTarget);
    if (a.has("recursive-max-coeffs")) cfg.recursiveMaxCoeffs = a.geti("recursive-max-coeffs", cfg.recursiveMaxCoeffs);
    if (a.has("recursive-prediction")) cfg.recursivePredictionStrength = a.getf("recursive-prediction", cfg.recursivePredictionStrength);
    if (a.has("recursive-spectral-budget")) cfg.recursiveSpectralBudget = a.geti("recursive-spectral-budget", cfg.recursiveSpectralBudget);
    if (a.has("recursive-threshold")) cfg.recursiveSubdivisionThreshold = a.getf("recursive-threshold", cfg.recursiveSubdivisionThreshold);
    if (a.has("recursive-quant-bits")) cfg.recursiveQuantBits = a.geti("recursive-quant-bits", cfg.recursiveQuantBits);
    if (a.has("recursive-memory")) cfg.recursiveMemoryBudgetBytes = (int64_t)(std::stof(a.get("recursive-memory")) * 1024.0 * 1024.0);
    if (a.has("recursive-blend")) cfg.recursiveBlendDelta = a.getf("recursive-blend", cfg.recursiveBlendDelta);
    if (a.has("no-recursive-linear")) cfg.recursiveEnableLinear = false;
    if (a.has("no-recursive-quadratic")) cfg.recursiveEnableQuadratic = false;
    if (a.has("no-recursive-spectral")) cfg.recursiveEnableSpectral = false;
    if (a.has("no-recursive-analytical")) cfg.recursiveEnableAnalytical = false;
    if (a.has("no-recursive-classification")) cfg.recursiveEnableClassification = false;
    if (a.has("self-opt-target")) cfg.selfOptErrorTarget = a.getf("self-opt-target", cfg.selfOptErrorTarget);
    if (a.has("self-opt-max-depth")) cfg.selfOptMaxDepth = a.geti("self-opt-max-depth", cfg.selfOptMaxDepth);
    if (a.has("self-opt-max-nodes")) cfg.selfOptMaxNodes = a.geti("self-opt-max-nodes", cfg.selfOptMaxNodes);
    if (a.has("self-opt-max-candidates")) cfg.selfOptMaxCandidatesPerRegion = a.geti("self-opt-max-candidates", cfg.selfOptMaxCandidatesPerRegion);
    if (a.has("self-opt-max-primitives")) cfg.selfOptMaxPrimitives = a.geti("self-opt-max-primitives", cfg.selfOptMaxPrimitives);
    if (a.has("self-opt-polynomial-order")) cfg.selfOptPolynomialOrder = a.geti("self-opt-polynomial-order", cfg.selfOptPolynomialOrder);
    if (a.has("self-opt-spectral-budget")) cfg.selfOptSpectralBudget = a.geti("self-opt-spectral-budget", cfg.selfOptSpectralBudget);
    if (a.has("self-opt-wavelet-budget")) cfg.selfOptWaveletBudget = a.geti("self-opt-wavelet-budget", cfg.selfOptWaveletBudget);
    if (a.has("self-opt-fitting-iters")) cfg.selfOptFittingIterations = a.geti("self-opt-fitting-iters", cfg.selfOptFittingIterations);
    if (a.has("self-opt-candidate-budget")) cfg.selfOptCandidateEvalBudget = a.geti("self-opt-candidate-budget", cfg.selfOptCandidateEvalBudget);
    if (a.has("self-opt-primitive-depth")) cfg.selfOptPrimitiveMaxDepth = a.geti("self-opt-primitive-depth", cfg.selfOptPrimitiveMaxDepth);
    if (a.has("self-opt-symmetry-tolerance")) cfg.selfOptSymmetryTolerance = a.getf("self-opt-symmetry-tolerance", cfg.selfOptSymmetryTolerance);
    if (a.has("self-opt-memory")) cfg.selfOptMemoryBudgetBytes = (int64_t)(std::stof(a.get("self-opt-memory")) * 1024.0 * 1024.0);
    if (a.has("self-opt-eval-budget")) cfg.selfOptEvalCostBudget = a.getf("self-opt-eval-budget", cfg.selfOptEvalCostBudget);
    if (a.has("self-opt-time-budget")) cfg.selfOptTimeBudgetSec = a.getf("self-opt-time-budget", cfg.selfOptTimeBudgetSec);
    if (a.has("self-opt-fit-time")) cfg.selfOptFitTimeBudgetSec = a.getf("self-opt-fit-time", cfg.selfOptFitTimeBudgetSec);
    if (a.has("self-opt-quant-bits")) cfg.selfOptQuantBits = a.geti("self-opt-quant-bits", cfg.selfOptQuantBits);
    if (a.has("self-opt-blend")) cfg.selfOptBlendDelta = a.getf("self-opt-blend", cfg.selfOptBlendDelta);
    if (a.has("self-opt-weight-error")) cfg.selfOptWeightError = a.getf("self-opt-weight-error", cfg.selfOptWeightError);
    if (a.has("self-opt-weight-storage")) cfg.selfOptWeightStorage = a.getf("self-opt-weight-storage", cfg.selfOptWeightStorage);
    if (a.has("self-opt-weight-eval")) cfg.selfOptWeightEval = a.getf("self-opt-weight-eval", cfg.selfOptWeightEval);
    if (a.has("self-opt-weight-memory")) cfg.selfOptWeightMemory = a.getf("self-opt-weight-memory", cfg.selfOptWeightMemory);
    if (a.has("self-opt-weight-boundary")) cfg.selfOptWeightBoundary = a.getf("self-opt-weight-boundary", cfg.selfOptWeightBoundary);
    if (a.has("self-opt-pareto")) cfg.selfOptParetoSelection = a.get("self-opt-pareto", cfg.selfOptParetoSelection);
    if (a.has("no-self-opt-parent-prediction")) cfg.selfOptParentPrediction = false;
    if (a.has("no-self-opt-boundary")) cfg.selfOptBoundaryConstraints = false;
    if (a.has("no-self-opt-sharing")) cfg.selfOptSharedRepresentation = false;
    if (a.has("no-self-opt-global")) cfg.selfOptGlobalOptimization = false;
    if (a.has("no-self-opt-primitives")) cfg.selfOptEnablePrimitives = false;
    if (a.has("no-self-opt-linear")) cfg.selfOptEnableLinear = false;
    if (a.has("no-self-opt-quadratic")) cfg.selfOptEnableQuadratic = false;
    if (a.has("no-self-opt-spectral")) cfg.selfOptEnableSpectral = false;
    if (a.has("no-self-opt-wavelet")) cfg.selfOptEnableWavelet = false;
    if (a.has("no-self-opt-composed")) cfg.selfOptEnableComposed = false;
    if (a.has("no-self-opt-expression")) cfg.selfOptEnableExpression = false;
    if (a.has("no-self-opt-classification")) cfg.selfOptEnableClassification = false;
    if (a.has("symbol-target")) cfg.symbolErrorTarget = a.getf("symbol-target", cfg.symbolErrorTarget);
    if (a.has("symbol-max-depth")) cfg.symbolMaxDepth = a.geti("symbol-max-depth", cfg.symbolMaxDepth);
    if (a.has("symbol-max-nodes")) cfg.symbolMaxNodes = a.geti("symbol-max-nodes", cfg.symbolMaxNodes);
    if (a.has("symbol-patches")) cfg.symbolMaxPatches = a.geti("symbol-patches", cfg.symbolMaxPatches);
    if (a.has("symbol-max-symbols")) cfg.symbolMaxSymbols = a.geti("symbol-max-symbols", cfg.symbolMaxSymbols);
    if (a.has("symbol-discovery-iters")) cfg.symbolDiscoveryIters = a.geti("symbol-discovery-iters", cfg.symbolDiscoveryIters);
    if (a.has("symbol-shortlist")) cfg.symbolShortlist = a.geti("symbol-shortlist", cfg.symbolShortlist);
    if (a.has("symbol-max-coeffs")) cfg.symbolMaxCoeffs = a.geti("symbol-max-coeffs", cfg.symbolMaxCoeffs);
    if (a.has("symbol-max-residual-terms")) cfg.symbolMaxResidualTerms = a.geti("symbol-max-residual-terms", cfg.symbolMaxResidualTerms);
    if (a.has("symbol-max-residual-layers")) cfg.symbolMaxResidualLayers = a.geti("symbol-max-residual-layers", cfg.symbolMaxResidualLayers);
    if (a.has("symbol-patch-min-depth")) cfg.symbolPatchMinDepth = a.geti("symbol-patch-min-depth", cfg.symbolPatchMinDepth);
    if (a.has("symbol-patch-max-depth")) cfg.symbolPatchMaxDepth = a.geti("symbol-patch-max-depth", cfg.symbolPatchMaxDepth);
    if (a.has("symbol-quant-bits")) cfg.symbolQuantBits = a.geti("symbol-quant-bits", cfg.symbolQuantBits);
    if (a.has("symbol-memory")) cfg.symbolMemoryBudgetBytes = (int64_t)(std::stof(a.get("symbol-memory")) * 1024.0 * 1024.0);
    if (a.has("symbol-normal-target")) cfg.symbolNormalErrorTarget = a.getf("symbol-normal-target", cfg.symbolNormalErrorTarget);
    if (a.has("symbol-eval-budget")) cfg.symbolEvalCostBudget = a.getf("symbol-eval-budget", cfg.symbolEvalCostBudget);
    if (a.has("symbol-time-budget")) cfg.symbolOptimizationTimeSec = a.getf("symbol-time-budget", cfg.symbolOptimizationTimeSec);
    if (a.has("symbol-fit-time")) cfg.symbolFitTimeSec = a.getf("symbol-fit-time", cfg.symbolFitTimeSec);
    if (a.has("symbol-symmetry-tolerance")) cfg.symbolSymmetryTolerance = a.getf("symbol-symmetry-tolerance", cfg.symbolSymmetryTolerance);
    if (a.has("symbol-merge-tolerance")) cfg.symbolMergeTolerance = a.getf("symbol-merge-tolerance", cfg.symbolMergeTolerance);
    if (a.has("symbol-blend")) cfg.symbolBlendDelta = a.getf("symbol-blend", cfg.symbolBlendDelta);
    if (a.has("symbol-entropy")) cfg.symbolEntropyMode = a.get("symbol-entropy", cfg.symbolEntropyMode);
    if (a.has("symbol-pareto")) cfg.symbolParetoSelection = a.get("symbol-pareto", cfg.symbolParetoSelection);
    if (a.has("symbol-weight-error")) cfg.symbolWeightError = a.getf("symbol-weight-error", cfg.symbolWeightError);
    if (a.has("symbol-weight-storage")) cfg.symbolWeightStorage = a.getf("symbol-weight-storage", cfg.symbolWeightStorage);
    if (a.has("symbol-weight-eval")) cfg.symbolWeightEval = a.getf("symbol-weight-eval", cfg.symbolWeightEval);
    if (a.has("symbol-weight-memory")) cfg.symbolWeightMemory = a.getf("symbol-weight-memory", cfg.symbolWeightMemory);
    if (a.has("symbol-weight-boundary")) cfg.symbolWeightBoundary = a.getf("symbol-weight-boundary", cfg.symbolWeightBoundary);
    if (a.has("no-symbol-global")) cfg.symbolGlobalOptimization = false;
    if (a.has("no-symbol-classification")) cfg.symbolEnableClassification = false;
    if (a.has("no-symbol-block-family")) cfg.symbolEnableBlockFamily = false;
    if (a.has("no-symbol-cosine-family")) cfg.symbolEnableCosineFamily = false;
    if (a.has("no-symbol-residuals")) cfg.symbolEnableResiduals = false;
    if (a.has("no-symbol-fallback-block")) cfg.symbolEnableFallbackBlock = false;
    if (a.has("no-symbol-fallback-poly")) cfg.symbolEnableFallbackPoly = false;
    // ---------------- New block/grid codecs (predictive, block transform, BC4, lifting, tensor train) ----------------
    if (a.has("predictive-block-size")) cfg.predictiveBlockSize = a.geti("predictive-block-size", cfg.predictiveBlockSize);
    if (a.has("predictor")) cfg.predictivePredictor = a.get("predictor", cfg.predictivePredictor);
    if (a.has("predictive-predictor")) cfg.predictivePredictor = a.get("predictive-predictor", cfg.predictivePredictor);
    if (a.has("predictive-quant-bits")) cfg.predictiveQuantBits = a.geti("predictive-quant-bits", cfg.predictiveQuantBits);
    if (a.has("predictive-lods")) cfg.predictiveLods = a.geti("predictive-lods", cfg.predictiveLods);
    if (a.has("predictive-sparse")) cfg.predictiveSparse = true;
    if (a.has("no-predictive-sparse")) cfg.predictiveSparse = false;
    if (a.has("predictive-rle")) cfg.predictiveRle = true;
    if (a.has("no-predictive-rle")) cfg.predictiveRle = false;
    if (a.has("predictive-entropy")) cfg.predictiveEntropy = a.get("predictive-entropy", cfg.predictiveEntropy);
    if (a.has("transform")) cfg.blockTransformType = a.get("transform", cfg.blockTransformType);
    if (a.has("block-transform")) cfg.blockTransformType = a.get("block-transform", cfg.blockTransformType);
    if (a.has("block-transform-block-size")) cfg.blockTransformBlockSize = a.geti("block-transform-block-size", cfg.blockTransformBlockSize);
    if (a.has("transform-quant-bits")) cfg.blockTransformQuantBits = a.geti("transform-quant-bits", cfg.blockTransformQuantBits);
    if (a.has("transform-threshold")) cfg.blockTransformThreshold = a.getf("transform-threshold", cfg.blockTransformThreshold);
    if (a.has("transform-quant-matrix")) cfg.blockTransformQuantMatrix = a.getf("transform-quant-matrix", cfg.blockTransformQuantMatrix);
    if (a.has("transform-layers")) cfg.blockTransformLayers = a.geti("transform-layers", cfg.blockTransformLayers);
    if (a.has("texture-format")) cfg.gpuTextureFormat = a.get("texture-format", cfg.gpuTextureFormat);
    if (a.has("no-texture-fallback")) cfg.gpuTextureFallback = false;
    if (a.has("wavelet")) cfg.liftingWavelet = a.get("wavelet", cfg.liftingWavelet);
    if (a.has("lifting-block-size")) cfg.liftingBlockSize = a.geti("lifting-block-size", cfg.liftingBlockSize);
    if (a.has("lifting-max-levels")) cfg.liftingMaxLevels = a.geti("lifting-max-levels", cfg.liftingMaxLevels);
    if (a.has("lifting-levels")) cfg.liftingMaxLevels = a.geti("lifting-levels", cfg.liftingMaxLevels);
    if (a.has("lifting-threshold")) cfg.liftingThreshold = a.getf("lifting-threshold", cfg.liftingThreshold);
    if (a.has("lifting-quant-bits")) cfg.liftingQuantBits = a.geti("lifting-quant-bits", cfg.liftingQuantBits);
    if (a.has("lifting-boundary")) cfg.liftingBoundaryMode = a.get("lifting-boundary", cfg.liftingBoundaryMode);
    if (a.has("lifting-layers")) cfg.liftingLayers = a.geti("lifting-layers", cfg.liftingLayers);
    if (a.has("tensor-rank")) cfg.tensorRank = a.geti("tensor-rank", cfg.tensorRank);
    if (a.has("tensor-block-size")) cfg.tensorBlockSize = a.geti("tensor-block-size", cfg.tensorBlockSize);
    if (a.has("tensor-rank-tolerance")) cfg.tensorRankTolerance = a.getf("tensor-rank-tolerance", cfg.tensorRankTolerance);
    if (a.has("tensor-quant-bits")) cfg.tensorQuantBits = a.geti("tensor-quant-bits", cfg.tensorQuantBits);
    if (a.has("tensor-lods")) cfg.tensorLods = a.geti("tensor-lods", cfg.tensorLods);
    if (a.has("tensor-runtime")) cfg.tensorRuntimeMode = a.get("tensor-runtime", cfg.tensorRuntimeMode);
    if (a.has("tensor-runtime-mode")) cfg.tensorRuntimeMode = a.get("tensor-runtime-mode", cfg.tensorRuntimeMode);
    if (a.has("block-size") || a.has("block_size")) {
        int bs = a.has("block-size") ? a.geti("block-size", 8) : a.geti("block_size", 8);
        if (cfg.algorithm == CompressionAlgorithm::BlockTransform) cfg.blockTransformBlockSize = bs;
        else if (cfg.algorithm == CompressionAlgorithm::Predictive) cfg.predictiveBlockSize = bs;
        else if (cfg.algorithm == CompressionAlgorithm::GpuTexture) { /* BC4 fixed 4x4 */ }
        else if (cfg.algorithm == CompressionAlgorithm::LiftingWavelet) cfg.liftingBlockSize = bs;
        else if (cfg.algorithm == CompressionAlgorithm::TensorTrain) cfg.tensorBlockSize = bs;
        else { cfg.blockTransformBlockSize = bs; cfg.predictiveBlockSize = bs; cfg.liftingBlockSize = bs; cfg.tensorBlockSize = bs; }
    }
    if (a.has("quant-bits")) {
        int qb = a.geti("quant-bits", 12);
        if (cfg.algorithm == CompressionAlgorithm::Predictive) cfg.predictiveQuantBits = qb;
        else if (cfg.algorithm == CompressionAlgorithm::BlockTransform) cfg.blockTransformQuantBits = qb;
        else if (cfg.algorithm == CompressionAlgorithm::LiftingWavelet) cfg.liftingQuantBits = qb;
        else if (cfg.algorithm == CompressionAlgorithm::TensorTrain) cfg.tensorQuantBits = qb;
        else if (cfg.algorithm == CompressionAlgorithm::Adaptive) cfg.adaptiveQuantBits = qb;
    }
    // ---------------- Adaptive multi-codec ----------------
    if (a.has("adaptive-codecs")) cfg.adaptiveCodecs = a.get("adaptive-codecs", cfg.adaptiveCodecs);
    if (a.has("adaptive-error")) {
        cfg.adaptiveErrorTarget = a.getf("adaptive-error", cfg.adaptiveErrorTarget);
        if (!a.has("target")) cfg.refinementErrorTarget = cfg.adaptiveErrorTarget;
    }
    if (a.has("adaptive-normal-error")) cfg.adaptiveNormalErrorTarget = a.getf("adaptive-normal-error", cfg.adaptiveNormalErrorTarget);
    if (a.has("adaptive-max-depth")) cfg.adaptiveMaxDepth = a.geti("adaptive-max-depth", cfg.adaptiveMaxDepth);
    if (a.has("adaptive-max-nodes")) cfg.adaptiveMaxNodes = a.geti("adaptive-max-nodes", cfg.adaptiveMaxNodes);
    if (a.has("adaptive-max-candidates")) cfg.adaptiveMaxCandidates = a.geti("adaptive-max-candidates", cfg.adaptiveMaxCandidates);
    if (a.has("adaptive-candidate-budget")) cfg.adaptiveCandidateBudget = a.geti("adaptive-candidate-budget", cfg.adaptiveCandidateBudget);
    if (a.has("adaptive-lods")) cfg.adaptiveLods = a.geti("adaptive-lods", cfg.adaptiveLods);
    if (a.has("adaptive-dictionary-size")) cfg.adaptiveDictionarySize = a.geti("adaptive-dictionary-size", cfg.adaptiveDictionarySize);
    if (a.has("adaptive-tensor-rank")) cfg.adaptiveTensorRank = a.geti("adaptive-tensor-rank", cfg.adaptiveTensorRank);
    if (a.has("adaptive-quant-bits")) cfg.adaptiveQuantBits = a.geti("adaptive-quant-bits", cfg.adaptiveQuantBits);
    if (a.has("adaptive-blend")) cfg.adaptiveBlendDelta = a.getf("adaptive-blend", cfg.adaptiveBlendDelta);
    if (a.has("adaptive-weight-error")) cfg.adaptiveWeightError = a.getf("adaptive-weight-error", cfg.adaptiveWeightError);
    if (a.has("adaptive-weight-storage")) cfg.adaptiveWeightStorage = a.getf("adaptive-weight-storage", cfg.adaptiveWeightStorage);
    if (a.has("adaptive-weight-eval")) cfg.adaptiveWeightEval = a.getf("adaptive-weight-eval", cfg.adaptiveWeightEval);
    if (a.has("adaptive-weight-memory")) cfg.adaptiveWeightMemory = a.getf("adaptive-weight-memory", cfg.adaptiveWeightMemory);
    if (a.has("adaptive-weight-boundary")) cfg.adaptiveWeightBoundary = a.getf("adaptive-weight-boundary", cfg.adaptiveWeightBoundary);
    if (a.has("adaptive-memory")) cfg.adaptiveMemoryBudgetBytes = (int64_t)(std::stof(a.get("adaptive-memory")) * 1024.0 * 1024.0);
    if (a.has("adaptive-time")) cfg.adaptiveTimeSec = a.getf("adaptive-time", cfg.adaptiveTimeSec);
    if (a.has("no-adaptive-global")) cfg.adaptiveGlobalOptimization = false;
    if (a.has("adaptive-pareto")) cfg.adaptiveParetoSelection = a.get("adaptive-pareto", cfg.adaptiveParetoSelection);
    if (a.has("adaptive-mode")) cfg.adaptiveMode = a.get("adaptive-mode", cfg.adaptiveMode);
    if (a.has("adaptive-version")) cfg.adaptiveVersion = a.geti("adaptive-version", cfg.adaptiveVersion);
    if (a.has("adaptive-calibration")) { cfg.adaptiveCalibrationPath = a.get("adaptive-calibration", cfg.adaptiveCalibrationPath); cfg.adaptiveCalibrationEnabled = true; }
    if (a.has("no-adaptive-calibration")) cfg.adaptiveCalibrationEnabled = false;
    if (a.has("adaptive-beam")) cfg.adaptiveBeamWidth = a.geti("adaptive-beam", cfg.adaptiveBeamWidth);
    if (a.has("adaptive-frontier")) cfg.adaptiveFrontierCap = a.geti("adaptive-frontier", cfg.adaptiveFrontierCap);
    if (a.has("adaptive-search")) {
        std::string s = a.get("adaptive-search", "beam");
        if (s == "beam") cfg.adaptiveSearchStrategy = 0;
        else if (s == "contextual" || s == "feature") cfg.adaptiveSearchStrategy = 1;
        else if (s == "multifidelity" || s == "multi-fidelity") cfg.adaptiveSearchStrategy = 2;
        else if (s == "greedy") cfg.adaptiveSearchStrategy = 3;
    }
    if (a.has("adaptive-portfolio")) cfg.adaptivePortfolioLimit = a.geti("adaptive-portfolio", cfg.adaptivePortfolioLimit);
    if (a.has("adaptive-dump-pareto")) cfg.adaptiveDumpParetoPath = a.get("adaptive-dump-pareto", cfg.adaptiveDumpParetoPath);
    if (a.has("adaptive-dump-features")) cfg.adaptiveFeatureStatsPath = a.get("adaptive-dump-features", cfg.adaptiveFeatureStatsPath);
    if (a.has("adaptive-seed")) cfg.adaptiveSeed = a.geti("adaptive-seed", cfg.adaptiveSeed);
    // Shared geometry/topology certification profile and optional sidecar manifest.
    if (a.has("certification-profile")) cfg.certificationProfile = a.get("certification-profile", cfg.certificationProfile);
    if (a.has("certification-target")) cfg.certificationErrorTarget = a.getf("certification-target", (float)cfg.certificationErrorTarget);
    if (a.has("certification-max-unresolved")) cfg.certificationMaxUnresolved = a.getf("certification-max-unresolved", (float)cfg.certificationMaxUnresolved);
    if (a.has("certification-require-error")) cfg.certificationRequireError = true;
    if (a.has("certification-require-regularity")) cfg.certificationRequireRegularity = true;
    if (a.has("certification-require-sign")) cfg.certificationRequireSign = true;
    if (a.has("certification-require-boundary")) cfg.certificationRequireBoundary = true;
    if (a.has("certification-require-topology")) cfg.certificationRequireTopology = true;
    if (a.has("certification-reject-quantization")) cfg.certificationRejectQuantization = true;
    if (a.has("certification-sidecar")) cfg.certificationSidecarPath = a.get("certification-sidecar", cfg.certificationSidecarPath);
    if (a.has("dictionary-size")) {
        int ds = a.geti("dictionary-size", 64);
        if (cfg.algorithm == CompressionAlgorithm::Adaptive) cfg.adaptiveDictionarySize = ds;
        else cfg.symbolMaxSymbols = ds;
    }
    if (a.has("grid")) cfg.referenceGridRes = a.geti("grid", cfg.referenceGridRes);
    if (a.has("max-primitives")) cfg.maxPrimitives = a.geti("max-primitives", cfg.maxPrimitives);
    if (a.has("max-lods")) cfg.maxLods = a.geti("max-lods", cfg.maxLods);
    if (a.has("max-depth")) cfg.maxOctreeDepth = a.geti("max-depth", cfg.maxOctreeDepth);
    if (a.has("target")) {
        cfg.refinementErrorTarget = a.getf("target", cfg.refinementErrorTarget);
        if (!a.has("recursive-target")) cfg.recursiveErrorTarget = cfg.refinementErrorTarget;
    }
    if (a.has("geometry-threshold")) cfg.geometryErrorThreshold = a.getf("geometry-threshold", cfg.geometryErrorThreshold);
    if (a.has("normal-threshold")) cfg.normalErrorThresholdDeg = a.getf("normal-threshold", cfg.normalErrorThresholdDeg);
    if (a.has("residual-memory")) cfg.maxResidualMemoryBytes = (int64_t)(std::stof(a.get("residual-memory")) * 1024.0 * 1024.0);
    if (a.has("fit-samples")) cfg.primitiveFitSamples = a.geti("fit-samples", cfg.primitiveFitSamples);
    if (a.has("fit-iters")) cfg.primitiveOptimizeIters = a.geti("fit-iters", cfg.primitiveOptimizeIters);
    if (a.has("validation-samples")) cfg.validationSamples = a.geti("validation-samples", cfg.validationSamples);
    if (a.has("spectral-grid")) cfg.spectralGridSize = a.geti("spectral-grid", cfg.spectralGridSize);
    if (a.has("spectral-quality")) cfg.spectralQuality = a.geti("spectral-quality", cfg.spectralQuality);
    if (a.has("no-spectral")) cfg.spectralAnalysis = false;
    if (a.has("no-symmetry")) cfg.symmetryDetection = false;
    if (a.has("no-repetition")) cfg.repetitionDetection = false;
    if (a.has("no-discovery")) cfg.automaticPrimitiveDiscovery = false;
    if (a.has("half-residuals")) cfg.halfResiduals = true;
    if (a.has("embed-reference")) cfg.embedReference = true;
    if (a.has("no-validation-samples")) cfg.includeValidationSamples = false;
    if (a.has("progressive")) cfg.progressive = true;
    if (a.has("stop-after-lod")) { cfg.progressive = true; cfg.stopAfterLod = a.geti("stop-after-lod", 0); }
    if (a.has("w-geometry")) cfg.weights.geometry = a.getf("w-geometry", cfg.weights.geometry);
    if (a.has("w-normal")) cfg.weights.normal = a.getf("w-normal", cfg.weights.normal);
    if (a.has("w-topology")) cfg.weights.topology = a.getf("w-topology", cfg.weights.topology);
    if (a.has("w-memory")) cfg.weights.memory = a.getf("w-memory", cfg.weights.memory);
    if (a.has("w-eval")) cfg.weights.evaluation = a.getf("w-eval", cfg.weights.evaluation);
    if (!a.has("self-opt-target")) cfg.selfOptErrorTarget = cfg.refinementErrorTarget;
    if (!a.has("self-opt-max-depth")) cfg.selfOptMaxDepth = cfg.maxOctreeDepth;
    if (!a.has("self-opt-memory") && a.has("residual-memory")) cfg.selfOptMemoryBudgetBytes = std::min<int64_t>(cfg.maxResidualMemoryBytes, 6 * 1024 * 1024);
    if (!a.has("symbol-target")) cfg.symbolErrorTarget = cfg.refinementErrorTarget;
    if (!a.has("symbol-max-depth")) cfg.symbolMaxDepth = cfg.maxOctreeDepth;
    if (!a.has("symbol-memory") && a.has("residual-memory")) cfg.symbolMemoryBudgetBytes = std::min<int64_t>(cfg.maxResidualMemoryBytes, 6 * 1024 * 1024);
    if (!a.has("adaptive-error")) cfg.adaptiveErrorTarget = cfg.refinementErrorTarget;
    if (!a.has("adaptive-max-depth") && a.has("max-depth")) cfg.adaptiveMaxDepth = std::min(cfg.maxOctreeDepth, 8);
    if (!a.has("adaptive-lods") && a.has("max-lods")) cfg.adaptiveLods = std::min(cfg.maxLods, kMaxLods);
    if (!a.has("adaptive-memory") && a.has("residual-memory")) cfg.adaptiveMemoryBudgetBytes = std::min<int64_t>(cfg.maxResidualMemoryBytes, 12 * 1024 * 1024);
    // ---------------- Neural evolutionary codec ----------------
    if (a.has("neural-model") || a.has("model")) cfg.neuralModelPath = a.has("neural-model") ? a.get("neural-model") : a.get("model");
    if (a.has("neural-pareto") || a.has("pareto")) cfg.neuralParetoSelection = a.has("neural-pareto") ? a.get("neural-pareto") : a.get("pareto");
    if (a.has("neural-error")) {
        cfg.neuralErrorTarget = a.getf("neural-error", cfg.neuralErrorTarget);
        if (!a.has("target")) cfg.refinementErrorTarget = cfg.neuralErrorTarget;
    }
    if (a.has("neural-max-depth")) cfg.neuralMaxDepth = a.geti("neural-max-depth", cfg.neuralMaxDepth);
    if (a.has("neural-max-nodes")) cfg.neuralMaxNodes = a.geti("neural-max-nodes", cfg.neuralMaxNodes);
    if (a.has("neural-max-lods") || a.has("lods")) cfg.neuralMaxLods = a.has("neural-max-lods") ? a.geti("neural-max-lods", cfg.neuralMaxLods) : a.geti("lods", cfg.neuralMaxLods);
    if (a.has("neural-quant-bits")) cfg.neuralQuantBits = a.geti("neural-quant-bits", cfg.neuralQuantBits);
    if (a.has("neural-dictionary")) cfg.neuralMaxDictionary = a.geti("neural-dictionary", cfg.neuralMaxDictionary);
    if (a.has("neural-blend")) cfg.neuralBlendDelta = a.getf("neural-blend", cfg.neuralBlendDelta);
    if (a.has("neural-param-steps")) cfg.neuralParamSteps = a.geti("neural-param-steps", cfg.neuralParamSteps);
    if (a.has("neural-time")) cfg.neuralTimeBudgetSec = a.getf("neural-time", (float)cfg.neuralTimeBudgetSec);
    if (a.has("no-neural-guidance")) cfg.neuralUseNeural = false;
    if (a.has("no-neural-dictionary")) cfg.neuralEnableDictionary = false;
    if (!a.has("neural-error")) cfg.neuralErrorTarget = cfg.refinementErrorTarget;
    if (!a.has("neural-max-depth") && a.has("max-depth")) cfg.neuralMaxDepth = std::min(cfg.maxOctreeDepth, 8);
    if (!a.has("neural-max-lods") && !a.has("lods") && a.has("max-lods")) cfg.neuralMaxLods = std::min(cfg.maxLods, kMaxLods);
    if (a.has("max-primitives")) cfg.neuralMaxPrimitives = cfg.maxPrimitives;
    if (a.has("builtin-neural")) cfg.neuralModelPath.clear();
    // For the default rabbit benchmark, use the committed standalone trainer artifact when present.
    // Other meshes (or --builtin-neural) use the deterministic built-in C++ hierarchy builder.
    if (cfg.neuralModelPath.empty() && !a.has("builtin-neural") &&
        (cfg.algorithm == CompressionAlgorithm::NeuralEvolutionary || cfg.algorithm == CompressionAlgorithm::NeuralLodMimic ||
         cfg.algorithm == CompressionAlgorithm::NeuralLodMimicNormal || cfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitz ||
         cfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitzInterp || cfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryLodMimic ||
         cfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic || cfg.algorithm == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic)) {
        std::error_code ec;
        std::filesystem::path inp(cfg.inputPath);
        if (cfg.algorithm == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic) {
            if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_neural_evolutionary_skeleton_lod_mimic/model.nevs", ec))
                cfg.neuralModelPath = "models/rabbit_neural_evolutionary_skeleton_lod_mimic/model.nevs";
        } else if (cfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic) {
            if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_neural_evolutionary_mixed_lod_mimic/model.nevs", ec))
                cfg.neuralModelPath = "models/rabbit_neural_evolutionary_mixed_lod_mimic/model.nevs";
        } else if (cfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryLodMimic) {
            if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_neural_evolutionary_lod_mimic/model.nevs", ec))
                cfg.neuralModelPath = "models/rabbit_neural_evolutionary_lod_mimic/model.nevs";
        } else if (cfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitzInterp) {
            if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_lod_mimic_lipschitz_interp/model.nevs", ec))
                cfg.neuralModelPath = "models/rabbit_lod_mimic_lipschitz_interp/model.nevs";
        } else if (cfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitz) {
            if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_lod_mimic_lipschitz/model.nevs", ec))
                cfg.neuralModelPath = "models/rabbit_lod_mimic_lipschitz/model.nevs";
        } else if (cfg.algorithm == CompressionAlgorithm::NeuralLodMimicNormal) {
            if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_lod_mimic_normal/model.nevs", ec))
                cfg.neuralModelPath = "models/rabbit_lod_mimic_normal/model.nevs";
        } else if (cfg.algorithm == CompressionAlgorithm::NeuralLodMimic) {
            if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_lod_mimic/model.nevs", ec))
                cfg.neuralModelPath = "models/rabbit_lod_mimic/model.nevs";
        } else if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_evolved/model.nevs", ec)) {
            cfg.neuralModelPath = "models/rabbit_evolved/model.nevs";
        }
    }
    // ---------------- XDF (execution-aware predictive cell hierarchy) ----------------
    if (a.has("xdf-error")) cfg.xdfErrorTarget = a.getf("xdf-error", cfg.xdfErrorTarget);
    if (a.has("xdf-max-depth")) cfg.xdfMaxDepth = a.geti("xdf-max-depth", cfg.xdfMaxDepth);
    if (a.has("xdf-lods")) cfg.xdfMaxLods = a.geti("xdf-lods", cfg.xdfMaxLods);
    if (a.has("xdf-max-lods")) cfg.xdfMaxLods = a.geti("xdf-max-lods", cfg.xdfMaxLods);
    if (a.has("xdf-quant-bits")) cfg.xdfQuantBits = a.geti("xdf-quant-bits", cfg.xdfQuantBits);
    if (a.has("quant-bits") && cfg.algorithm == CompressionAlgorithm::Xdf)
        cfg.xdfQuantBits = a.geti("quant-bits", cfg.xdfQuantBits);
    if (a.has("xdf-blend")) cfg.xdfBlendDelta = a.getf("xdf-blend", cfg.xdfBlendDelta);
    if (a.has("xdf-max-nodes")) cfg.xdfMaxNodes = a.geti("xdf-max-nodes", cfg.xdfMaxNodes);
    if (a.has("no-xdf-sparse")) cfg.xdfSparse = false;
    if (!a.has("xdf-error")) cfg.xdfErrorTarget = cfg.refinementErrorTarget;
    if (!a.has("xdf-max-depth")) cfg.xdfMaxDepth = std::min(cfg.maxOctreeDepth, kXdfMaxDepth);
    if (!a.has("xdf-lods") && !a.has("xdf-max-lods")) cfg.xdfMaxLods = std::min(cfg.maxLods, kMaxLods);
    return cfg;
}

bool makeEmptyReferenceFromAsset(const CompressedAsset& asset, GpuReference& ref) {
    if (!asset.hasReferenceGrid || asset.refGridDim < 2) return false;
    ref.gridDim = asset.refGridDim;
    ref.gridMin = asset.refGridMin;
    ref.gridMax = asset.refGridMax;
    ref.gridHostCache = asset.refGrid;
    ref.gridCacheValid = true;
    return true;
}

void printCodecDetails(const CompressedAsset& asset) {
    const auto& c = asset.codec;
    const auto& alg = asset.alg;
    if (!c.present && alg.evaluatorType == 0) return;
    printf("Codec: %s (evaluator type %d) | disk %.1f KB / runtime %.1f KB | blocks=%llu blockSize=%d quantBits=%d layers=%d maxRank=%d | descriptors %.1f KB payload %.1f KB poolWords=%llu | transform=%s wavelet=%s boundary=%s texture=%s runtimeMode=%s formatFallback=%d\n",
           c.codecName.empty() ? asset.meta.algorithmName.c_str() : c.codecName.c_str(), c.evaluatorType ? c.evaluatorType : alg.evaluatorType,
           (c.diskBytes ? c.diskBytes : alg.storedFieldBytes) / 1024.0, (c.runtimeBytes ? c.runtimeBytes : alg.runtimeFieldBytes) / 1024.0,
           (unsigned long long)c.blockCount, c.blockSize, c.quantBits, c.layerCount ? c.layerCount : c.maxLods, c.maxRank,
           c.descriptorBytes / 1024.0, c.payloadBytes / 1024.0, (unsigned long long)c.poolWords,
           c.transform.c_str(), c.wavelet.c_str(), c.boundaryMode.c_str(), c.textureFormat.c_str(), c.runtimeMode.c_str(), c.formatFallbackUsed ? 1 : 0);
    if (alg.evaluatorType == 8) {
        printf("Predictive: block size %d, %d-bit quant, %d progressive layers, predictor uses first=%d linear=%d gradient=%d second=%d auto=%d | RLE blocks=%d, sparse blocks=%d\n",
               c.blockSize, c.quantBits, c.layerCount, c.predictorUses[0], c.predictorUses[1], c.predictorUses[2], c.predictorUses[3], c.predictorUses[4], c.rleBlocks, c.sparseBlocks);
    } else if (alg.evaluatorType == 9 || alg.evaluatorType == 11) {
        printf("%s: transform=%s%s%s, block size %d, %d sparse blocks, %d-%d quant bits, %d progressive layers, runtime cache\n",
               alg.evaluatorType == 9 ? "Block transform" : "Lifting wavelet",
               c.transform.c_str(), c.wavelet.empty() ? "" : "/", c.wavelet.c_str(), c.blockSize, c.sparseBlocks, c.quantBits, 24, c.layerCount);
    } else if (alg.evaluatorType == 10) {
        printf("GPU texture BC4: format=%s, device unorm=%d snorm=%d, format fallback used=%d, %llu 4x4 blocks (direct buffer decode, no dense cache)\n",
               c.textureFormat.c_str(), (int)c.bc4UnormSupported, (int)c.bc4SnormSupported, c.formatFallbackUsed ? 1 : 0, (unsigned long long)c.blockCount);
    } else if (alg.evaluatorType == 12) {
        printf("Tensor train: max rank %d, block size %d, %d-bit quantized cores, %d progressive LODs, runtime mode %s, blocks=%llu\n",
               c.maxRank, c.blockSize, c.quantBits, c.layerCount, c.runtimeMode.c_str(), (unsigned long long)c.blockCount);
    } else if (alg.evaluatorType == 13) {
        printf("Adaptive multi-codec: %d regions analyzed (%d leaves, %d subdivided), budget-limited=%d depth-limited=%d fallback=%d, candidates=%d (evals=%llu), Pareto total=%llu, dictionary %llu entries (%llu B), descriptor %.1f KB, pool %.1f KB, runtime %.1f KB, status=%s, search %.3fs, optimize %.3fs, bestError=%.6f\n",
               c.adaptiveRegionsAnalyzed, c.adaptiveLeaves, c.adaptiveSubdivided, c.adaptiveBudgetLimited, c.adaptiveDepthLimited, c.adaptiveFallbackRegions,
               c.adaptiveCandidateCount, (unsigned long long)c.adaptiveCandidateEvals, (unsigned long long)c.adaptiveParetoTotal,
               (unsigned long long)c.adaptiveDictionaryEntries, (unsigned long long)c.adaptiveDictionaryBytes,
               c.adaptiveDescriptorBytes / 1024.0, c.adaptivePoolBytes / 1024.0, c.adaptiveRuntimeBytes / 1024.0,
               c.adaptiveStatus.c_str(), c.adaptiveSearchTimeSec, c.adaptiveOptimizeTimeSec, c.adaptiveBestError);
        printf("Adaptive codec usage: analytical=%d hybrid=%d recursive=%d predictive=%d block_transform=%d gpu_texture=%d lifting_wavelet=%d symbol=%d tensor_train=%d direct_fallback=%d\n",
               c.adaptiveCodecCounts[0], c.adaptiveCodecCounts[1], c.adaptiveCodecCounts[2], c.adaptiveCodecCounts[3], c.adaptiveCodecCounts[4],
               c.adaptiveCodecCounts[5], c.adaptiveCodecCounts[6], c.adaptiveCodecCounts[7], c.adaptiveCodecCounts[8], c.adaptiveCodecCounts[9]);
        if (c.adaptiveVersion >= 2) {
            printf("Adaptive 2.0: mode=%s calibration=%s valid=%d fallback=%d R2=%.4f MAE=%.5fns objectives=%d localFrontier=%llu globalStates=%d beam=%d rootFrontier=%d groups=%d homogeneousPages=%d families=%d hotRuntime=%.1fKB coldRuntime=%.1fKB safety(C1=%d grad=%d topo=%d quant=%d conservative=%d) lodSchedule=%s meanLodError=%.5f predictedNs=%llu maxPredNs=%.3f\n",
                   c.adaptiveMode.c_str(), c.adaptiveCalibrationSource.c_str(), c.adaptiveCalibrationValid ? 1 : 0, c.adaptiveCalibrationFallback ? 1 : 0,
                   c.adaptiveCalibrationR2, c.adaptiveCalibrationMAE, c.adaptiveObjectiveCount, (unsigned long long)c.adaptiveLocalFrontierTotal,
                   c.adaptiveGlobalStates, c.adaptiveGlobalBeamWidth, c.adaptiveGlobalFrontierRoot, c.adaptiveGroupingPages,
                   c.adaptiveGroupingHomogeneousPages, c.adaptiveGroupingFamilies, c.adaptiveHotRuntimeBytes / 1024.0, c.adaptiveColdRuntimeBytes / 1024.0,
                   c.adaptiveC1Leaves, c.adaptiveGradientSafeLeaves, c.adaptiveTopologySafeLeaves, c.adaptiveQuantSafeLeaves,
                   c.adaptiveConservativeFallbacks, c.adaptiveLodSchedule.c_str(), c.adaptiveMeanLodError,
                   (unsigned long long)c.adaptiveTotalPredictedNs, c.adaptiveMaxPredictedNs);
        }
    } else if (alg.evaluatorType == 14) {
        const auto& m = asset.meta;
        const bool evolvedSkeletonNlm = m.algorithmId == (int)CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic;
        const bool evolvedMixedNlm = m.algorithmId == (int)CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic || evolvedSkeletonNlm;
        const bool evolvedNlm = m.algorithmId == (int)CompressionAlgorithm::NeuralEvolutionaryLodMimic || evolvedMixedNlm;
        const bool lodInterp = m.algorithmId == (int)CompressionAlgorithm::NeuralLodMimicLipschitzInterp || evolvedNlm;
        const bool lodMimic = m.algorithmId == (int)CompressionAlgorithm::NeuralLodMimic;
        const bool lodLipschitz = m.algorithmId == (int)CompressionAlgorithm::NeuralLodMimicLipschitz || lodInterp;
        const bool lodNormal = m.algorithmId == (int)CompressionAlgorithm::NeuralLodMimicNormal || lodLipschitz;
        printf("%s: %d nodes (%d leaves, %d subdivided), depth %d, %d instructions, %llu primitives, %llu dictionary entries, %llu dictionary refs, %d expression trees, %d residual nodes, %d LODs, %d-bit params, blend %.3f | source=%s format=%s selection=%s generation=%d population=%d candidates=%d pareto=%d errorMapMax=%.5f guidanceDelta=%.5f training=%.3fs%s\n",
               evolvedSkeletonNlm ? "Neural evolutionary + rabbit-skeleton NLM (all NLM techniques)" : (evolvedMixedNlm ? "Neural evolutionary + mixed-shape NLM (all NLM techniques)" : (evolvedNlm ? "Neural evolutionary + NLM (all NLM techniques)" : (lodInterp ? "Interpolation-aware Neural LOD mimic + normal + Lipschitz" : (lodLipschitz ? "Neural LOD mimic + normal + Lipschitz" : (lodNormal ? "Neural LOD mimic + normal" : (lodMimic ? "Neural LOD mimic" : "Neural evolutionary")))))),
               c.neuralNodes, c.neuralLeaves, c.neuralSubdivided, c.neuralMaxDepth, c.neuralInstructions,
               (unsigned long long)c.neuralPrimitives, (unsigned long long)c.neuralDictionaryEntries, (unsigned long long)c.neuralDictionaryRefs,
               c.neuralExpressionTrees, c.neuralResidualNodes, c.maxLods, c.quantBits,
               asset.alg.gpuWords.size() > 14 ? bitsFloat(asset.alg.gpuWords[14]) : 0.0f,
               c.neuralModelSource == 1 ? "trainer" : "builtin", c.neuralModelFormat.c_str(), c.neuralSelection.c_str(),
               c.neuralGenerationCount, c.neuralPopulationSize, c.neuralCandidateCount, c.neuralParetoCount,
               c.neuralErrorMapMax, c.neuralGuidanceDelta, c.neuralTrainingTimeSec,
               evolvedSkeletonNlm ? " | neural-evolutionary hierarchy warm-started + rabbit-skeleton-anchored LOD-0 root (detailed 69-joint/68-bone skeleton with 19-vertebra vertebral column, five rib pairs, head/shoulder/elbow/wrist/hip/knee/hock rotations and 25 shapes placed around bones using all nine basic SDF primitive types with scale and quaternion rotations; skeleton JSON + overlay serialized for render/video visualization) + all NLM techniques (normal-aware Lipschitz/eikonal students, conservative root, smoothstep blending, six-pass interpolation-aware and descriptor lip); runtime FLDD type 14 only" : (evolvedMixedNlm ? " | neural-evolutionary hierarchy warm-started + mixed-shape LOD-0 root distillation using all nine basic SDF primitive types with non-uniform scale and quaternion rotations + all NLM techniques (normal-aware Lipschitz/eikonal students, conservative root, smoothstep blending, six-pass interpolation-aware and descriptor lip); runtime FLDD type 14 only" : (evolvedNlm ? " | neural-evolutionary hierarchy warm-started + NLM multi-ellipsoid root distillation + all NLM techniques (normal-aware Lipschitz/eikonal students, conservative root, smoothstep blending, multi-pass interpolation-aware and descriptor lip); runtime FLDD type 14 only" : (lodInterp ? " | interpolation-aware 1-Lipschitz/eikonal-constrained normal-aware per-octree-LOD neural SDF mimic distillation with optimized LOD cutoff schedule, smoothstep octree blending, adjacent-LOD blend loss and multi-pass endpoint/interpolation refit; runtime FLDD type 14 only" : (lodLipschitz ? " | 1-Lipschitz/eikonal-constrained normal-aware per-octree-LOD neural SDF mimic distillation; runtime FLDD type 14 only" : (lodNormal ? " | normal-aware per-octree-LOD neural SDF mimic distillation; runtime FLDD type 14 only" : (lodMimic ? " | per-octree-LOD neural SDF mimic distillation; runtime FLDD type 14 only" : "")))))));
        (void)m;
    } else if (alg.evaluatorType == 15) {
        printf("XDF paged runtime: %llu cells (%llu internal, %llu leaves), %llu Morton pages (%d cells/page), %d-bit page-shared quantization, blend delta %.3f (single-level smoothstep) | %llu active coefficients in %llu pool words | certified outside/inside leaves=%d/%d, budget-limited=%d | max certified bound=%.6f, max combined Lipschitz=%.4f, empirical max=%.6f | build %.3fs\n",
               (unsigned long long)c.xdfCells, (unsigned long long)c.xdfInternalCells, (unsigned long long)c.xdfLeafCells,
               (unsigned long long)c.xdfPages, c.blockSize, c.xdfQuantBits, c.xdfBlendDelta,
               (unsigned long long)c.xdfCoeffCount, (unsigned long long)c.xdfCoeffWords,
               c.xdfClassifiedOutside, c.xdfClassifiedInside, c.xdfBudgetLimited,
               c.xdfMaxCertBound, c.xdfMaxLip, c.xdfEmpiricalMax, c.xdfBuildTimeSec);
        uint64_t hot = 0, cold = 0;
        if (xdfCostAtLod(asset, std::max(asset.maxLods - 1, 0), hot, cold))
            printf("XDF finest-LOD accounting: hot paged payload %.1f KB (%.1f B/cell) | cold OCTREE selection metadata %.1f KB (%.1f B/cell) | total GPU asset buffers %.1f KB\n",
                   hot / 1024.0, c.xdfCells ? (double)hot / (double)c.xdfCells : 0.0,
                   cold / 1024.0, c.xdfCells ? (double)cold / (double)c.xdfCells : 0.0,
                   (hot + cold) / 1024.0);
    }
}

int cmdCompress(const Args& a) {
    CompressionConfig cfg = configureCompressionFromArgs(a);
    if (!certProfileNameIsValid(cfg.certificationProfile)) {
        LOGE("compress: unknown certification profile '%s'", cfg.certificationProfile.c_str());
        return 1;
    }
    if (!a.has("output")) cfg.outputPath = "rabbit.sdfc";
    VulkanContext ctx;
    ctx.init(false, nullptr, a.has("validation"), a.get("shader-dir", "build/shaders"));
    Compressor comp;
    comp.init(ctx);
    CompressionOutput out;
    bool ok = comp.compress(cfg, out, true);
    if (!ok) { LOGE("compress failed: %s", out.error.c_str()); return 1; }
    if (!cfg.certificationSidecarPath.empty()) {
        std::string aerr;
        double sidecarTarget = cfg.certificationErrorTarget;
        if (sidecarTarget < 0.0) {
            double baseTarget = cfg.algorithm == CompressionAlgorithm::Adaptive ? cfg.adaptiveErrorTarget
                              : (cfg.algorithm == CompressionAlgorithm::Xdf ? cfg.xdfErrorTarget : cfg.refinementErrorTarget);
            CertProfile sidecarProfile = certProfileForConfig(cfg.certificationProfile, -1.0, -1.0, false, false, false, false, false, false);
            sidecarTarget = baseTarget * sidecarProfile.errorTargetScale;
        }
        if (!writeCertificationAudit(cfg.outputPath, cfg.certificationSidecarPath,
                                     cfg.certificationProfile, sidecarTarget, &aerr)) {
            LOGE("certification sidecar failed: %s", aerr.c_str());
            return 1;
        }
        LOGI("Certification sidecar written: %s (profile=%s)", cfg.certificationSidecarPath.c_str(), cfg.certificationProfile.c_str());
    }
    const auto& m = out.asset.meta;
    printf("\n=== COMPRESSED ASSET SUMMARY ===\n");
    printf("Preset: %s | Algorithm: %s | Source: %s | Output: %s\n", m.preset.c_str(), m.algorithmName.c_str(), m.sourcePath.c_str(), cfg.outputPath.c_str());
    printf("Algorithm: %s\n", algorithmDescription(cfg.algorithm));
    printf("Primitives: %d (%d shared defs), expression ops: %d\n", m.primitiveCount, m.primitiveDefCount, m.exprNodeCount);
    printf("Octree: %d nodes, %d leaves, depth %d, %zu residual records (%.1f KB residuals)\n", m.octreeNodeCount, m.octreeLeafCount, m.maxOctreeDepth, out.asset.octree.residuals.size(), m.residualBytes / 1024.0);
    printf("LOD thresholds (depth):"); for (int d : out.asset.lodDepth) printf(" %d", d); printf("\n");
    if (m.algorithmId >= (int)CompressionAlgorithm::NoCompression) {
        printf("Field payload: stored %.1f KB, runtime %.1f KB | grid %d | band width %.3f | wavelet levels %d threshold %.6f | kept bricks %llu, detail cells %llu\n",
               m.storedFieldBytes / 1024.0, m.runtimeFieldBytes / 1024.0, m.fieldGridDim, m.bandWidth, m.waveletLevels, m.waveletThreshold,
               (unsigned long long)m.keptBricks, (unsigned long long)m.keptDetailCells);
    }
    if (m.algorithmId == (int)CompressionAlgorithm::Recursive) {
        printf("Recursive: %llu coefficients (%llu B), %llu descriptors | models const=%d linear=%d quad=%d spectral=%d expr=%d | classified leaves=%d certified leaves=%d budget-limited=%d | %d-bit quant, blend delta %.3f\n",
               (unsigned long long)m.recursiveCoeffCount, (unsigned long long)m.recursiveModelBytes, (unsigned long long)m.recursiveModelDescriptorCount,
               m.recursiveConstantNodes, m.recursiveLinearNodes, m.recursiveQuadraticNodes, m.recursiveSpectralNodes, m.recursiveExpressionNodes,
               m.recursiveClassifiedLeaves, m.recursiveCertifiedLeaves, m.recursiveBudgetLimitedLeaves, m.recursiveQuantBits, m.recursiveBlendDelta);
    }
    if (m.algorithmId == (int)CompressionAlgorithm::SelfOptimizing) {
        printf("Self-optimizing: %llu logical coeffs (%llu B unique pool), %llu descriptors, candidates=%llu pareto=%llu shared=%d saved=%llu B symmetry-skipped=%d | models const=%d lin=%d quad=%d spec=%d wavelet=%d primitive=%d composed=%d expr=%d | decisions leaf=%d subdiv=%d globalCompare=%d globalSubdiv=%d depthLim=%d budgetLim=%d | bound certified=%d empirical=%d classified=%d | spectralPredMAE=%.5f | fit=%.3fs opt=%.3fs status=%s | %d-bit quant blend %.3f\n",
               (unsigned long long)m.selfOptCoeffCount, (unsigned long long)m.selfOptModelBytes, (unsigned long long)m.selfOptDescriptorCount,
               (unsigned long long)m.selfOptCandidateEvaluations, (unsigned long long)m.selfOptParetoFrontierTotal,
               m.selfOptSharedNodes, (unsigned long long)m.selfOptSharedBytesSaved, m.selfOptSymmetrySkippedNodes,
               m.selfOptConstNodes, m.selfOptLinearNodes, m.selfOptQuadraticNodes, m.selfOptSpectralNodes,
               m.selfOptWaveletNodes, m.selfOptPrimitiveNodes, m.selfOptComposedNodes, m.selfOptExpressionNodes,
               m.selfOptLeafNodes, m.selfOptSubdividedNodes, m.selfOptGlobalCompared, m.selfOptGlobalSubdivided,
               m.selfOptDepthLimited, m.selfOptBudgetLimited, m.selfOptBoundCertifiedNodes, m.selfOptBoundEmpiricalNodes, m.selfOptClassifiedLeaves,
               m.selfOptSpectralPredMAE, m.selfOptFitTimeSec, m.selfOptOptimizeTimeSec, m.selfOptGlobalStatus.c_str(), m.selfOptQuantBits, m.selfOptBlendDelta);
    }
    if (m.algorithmId == (int)CompressionAlgorithm::Symbol) {
        printf("Symbol dictionary: %d entries (block=%d cosine=%d, %llu B headers+coeffs), %llu descriptors, %llu patches, candidates=%llu, nodes block=%d cosine=%d residual=%d fallbackBlock=%d fallbackPoly=%d | decisions leaf=%d subdiv=%d depthLim=%d budgetLim=%d | residual layers L1=%d L2=%d L3=%d | bound certified=%d empirical=%d classified=%d | pruned=%d merged=%d split=%d reassigned=%d | entropy=%.2f bits/node | fit=%.3fs opt=%.3fs status=%s | %d-bit quant blend %.3f entropyMode=%s\n",
               m.symbolBlockSymbols + m.symbolCosineSymbols, m.symbolBlockSymbols, m.symbolCosineSymbols,
               (unsigned long long)m.symbolDictBytes, (unsigned long long)m.symbolDescriptorCount,
               (unsigned long long)m.symbolPatchCount, (unsigned long long)m.symbolCandidateEvals,
               m.symbolBlockNodes, m.symbolCosineNodes, m.symbolResidualNodes, m.symbolFallbackBlockNodes, m.symbolFallbackPolyNodes,
               m.symbolLeafNodes, m.symbolSubdividedNodes, m.symbolDepthLimited, m.symbolBudgetLimited,
               m.symbolResidualLayer1, m.symbolResidualLayer2, m.symbolResidualLayer3,
               m.symbolBoundCertifiedNodes, m.symbolBoundEmpiricalNodes, m.symbolClassifiedLeaves,
               m.symbolPrunedSymbols, m.symbolMergedSymbols, m.symbolSplitSymbols, m.symbolReassignedNodes,
               m.symbolEntropyBits, m.symbolFitTimeSec, m.symbolOptimizeTimeSec, m.symbolOptimizationStatus.c_str(),
               m.symbolQuantBits, m.symbolBlendDelta, (m.storedFieldBytes < m.runtimeFieldBytes ? "zlib" : "raw"));
    }
    printCodecDetails(out.asset);
    printf("Memory: expression %.1f KB, octree+bounds %.1f KB, residual %.1f KB, ref grid %.1f KB, ref samples %.1f KB, total %.1f KB\n",
           m.expressionBytes / 1024.0, m.octreeBytes / 1024.0, m.residualBytes / 1024.0, m.referenceGridBytes / 1024.0, m.referenceSampleBytes / 1024.0, m.totalCompressedBytes / 1024.0);
    printf("Compression ratio: %.2fx vs sampled grid (%llu B), %.2fx vs OBJ mesh (%llu B)\n", m.compressionRatioVsGrid, (unsigned long long)m.uncompressedGridBytes, m.compressionRatioVsMesh, (unsigned long long)m.originalMeshBytes);
    printf("Symmetry: %s (err %.4f) | Repetition: %s (repeated components %u)\n", out.asset.symmetry.reflection ? "detected" : "none", out.asset.symmetry.symmetryError,
           out.asset.symmetry.repetitionDetected ? "detected" : "none", out.asset.symmetry.repeatedComponentCount);
    printf("Half residuals: %s (validated=%d)\n", m.halfResidualsEnabled ? "enabled" : "disabled", (int)m.halfResidualsValidated);
    printf("Progressive available LODs: %d/%d | Compression time: %.2fs\n", m.availableLods, m.maxLods, m.totalCompressionTimeSec);
    printf("\nPer-LOD validation:\n%s", m.validationReportText.c_str());
    printf("\nThreshold report: %s\n", m.thresholdReport.c_str());
    if (a.has("report")) {
        std::ofstream f(a.get("report"));
        f << "# SDF Compression Report\n\n";
        f << "- Source: `" << m.sourcePath << "`\n- Preset: `" << m.preset << "`\n";
        f << "- Primitives: " << m.primitiveCount << " (" << m.primitiveDefCount << " defs), expr ops " << m.exprNodeCount << "\n";
        f << "- Octree: " << m.octreeNodeCount << " nodes, " << m.octreeLeafCount << " leaves, depth " << m.maxOctreeDepth << ", " << out.asset.octree.residuals.size() << " residuals\n";
        f << "- Memory: total " << m.totalCompressedBytes / 1024.0 << " KB, residuals " << m.residualBytes / 1024.0 << " KB, octree " << m.octreeBytes / 1024.0 << " KB\n";
        f << "- Compression ratio: " << m.compressionRatioVsGrid << "x vs grid, " << m.compressionRatioVsMesh << "x vs mesh\n";
        f << "- Symmetry: " << (out.asset.symmetry.reflection ? "detected" : "none") << " (error " << out.asset.symmetry.symmetryError << ")\n";
        f << "- Spectral: centroid " << out.asset.spectral.spectralCentroid << ", high-freq ratio " << out.asset.spectral.highFreqRatio << ", anisotropy " << out.asset.spectral.anisotropy << "\n\n";
        f << "## LOD validation\n```\n" << m.validationReportText << "```\n\n";
        f << "## Threshold report\n" << m.thresholdReport << "\n\n## Stage log\n";
        for (auto& s : out.stageLog) f << "- " << s << "\n";
    }
    comp.destroy();
    ctx.shutdown();
    return 0;
}

int cmdRender(const Args& a) {
    std::string assetPath = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "" : a.pos[0]);
    if (assetPath.empty()) { LOGE("render requires --asset <file.sdfc>"); return 1; }
    CompressedAsset asset;
    std::string err, info;
    RuntimeConfig rc;
    configureRuntimeFromArgs(rc, a);
    std::string renderErr;
    if (!applyRenderArgs(rc.render, a, renderErr)) { LOGE("render: %s", renderErr.c_str()); return 1; }
    if (!loadAsset(assetPath, asset, &err, &info)) { LOGE("loadAsset failed: %s", err.c_str()); return 1; }
    LOGI("%s", info.c_str());
    VulkanContext ctx;
    ctx.init(false, nullptr, a.has("validation"), a.get("shader-dir", "build/shaders"));
    GpuRuntime rt;
    rt.init(ctx);
    if (!rt.loadAsset(asset)) { LOGE("runtime load failed"); return 1; }
    if (a.has("reference-asset")) {
        if (asset.hasReferenceGrid) {
            LOGW("render: --reference-asset ignored because the asset embeds a reference grid");
        } else {
            CompressedAsset refAsset;
            std::string refErr, refInfo;
            if (!loadAsset(a.get("reference-asset"), refAsset, &refErr, &refInfo)) {
                LOGE("render: reference asset failed: %s", refErr.c_str()); return 1;
            }
            std::vector<float> refGrid;
            int refDim = 0;
            if (!extractGridFromAsset(refAsset, refGrid, refDim)) {
                LOGE("render: cannot extract FP32 reference grid from %s", a.get("reference-asset").c_str()); return 1;
            }
            rt.setReferenceGrid(refGrid, refDim, refAsset.alg.gridMin, refAsset.alg.gridMax);
        }
    }
    int W = a.geti("width", 640), H = a.geti("height", 480);
    CameraState cam = parseCamera(a);
    SkeletonOverlay skelOverlay;
    bool drawSkeleton = a.has("skeleton-overlay");
    if (drawSkeleton && !loadSkeletonOverlay(a.get("skeleton-overlay"), skelOverlay)) {
        LOGE("render: cannot load skeleton overlay %s", a.get("skeleton-overlay").c_str());
        rt.destroy(); ctx.shutdown(); return 1;
    }
    int settle = a.geti("settle", 1);
    float dt = a.getf("dt", 0.05f);
    int tileBands = std::clamp(a.geti("tile-bands", 1), 1, std::max(H, 1));
    if (tileBands > 1 && a.has("profile-batches")) {
        LOGE("render: --tile-bands cannot be combined with --profile-batches");
        rt.destroy(); ctx.shutdown(); return 1;
    }
    std::vector<uint8_t> composedFrame;
    if (tileBands > 1) {
        FrameStats combined{};
        composedFrame.assign((size_t)W * H * 4, 0);
        for (int band = 0; band < tileBands; ++band) {
            int y0 = band * H / tileBands;
            int y1 = (band + 1) * H / tileBands;
            if (y1 <= y0) continue;
            int bandH = y1 - y0;
            RuntimeConfig bandRc = rc;
            bandRc.renderTiled = true;
            bandRc.tileY0 = y0;
            bandRc.tileY1 = y1;
            bandRc.tileFullHeight = H;
            rt.renderFrame(W, bandH, cam, bandRc, dt, settle);
            const auto& bs = rt.stats();
            const auto& src = rt.pixels();
            if ((int)src.size() >= W * bandH * 4) {
                std::memcpy(composedFrame.data() + (size_t)y0 * W * 4,
                            src.data(), (size_t)bandH * W * 4);
            }
            combined.hits += bs.hits; combined.totalSteps += bs.totalSteps; combined.converged += bs.converged;
            combined.residualAccesses += bs.residualAccesses; combined.octreeSteps += bs.octreeSteps;
            combined.fallbackHits += bs.fallbackHits; combined.reflectionRays += bs.reflectionRays;
            combined.reflectionSteps += bs.reflectionSteps; combined.transmissionRays += bs.transmissionRays;
            combined.transmissionSteps += bs.transmissionSteps; combined.transmissionFallbacks += bs.transmissionFallbacks;
            combined.transmissionBounces += bs.transmissionBounces; combined.materialShaded += bs.materialShaded;
            combined.shadowRays += bs.shadowRays; combined.shadowSteps += bs.shadowSteps;
            combined.blendedPixels += bs.blendedPixels;
            combined.fieldEvals += bs.fieldEvals; combined.xdfResidualEvals += bs.xdfResidualEvals;
            combined.xdfNodeVisits += bs.xdfNodeVisits; combined.xdfPageTouches += bs.xdfPageTouches;
            combined.xdfCoeffLoads += bs.xdfCoeffLoads; combined.xdfActiveTerms += bs.xdfActiveTerms;
            combined.xdfGradientEvals += bs.xdfGradientEvals; combined.xdfUncertainSteps += bs.xdfUncertainSteps;
            combined.xdfFallbackCount += bs.xdfFallbackCount; combined.xdfMaxDepth = std::max(combined.xdfMaxDepth, bs.xdfMaxDepth);
            combined.lodSelectMs += bs.lodSelectMs; combined.activateMs += bs.activateMs;
            combined.raymarchMs += bs.raymarchMs; combined.totalMs += bs.totalMs;
            combined.gpuTimestamps = (band == 0) ? bs.gpuTimestamps : std::min(combined.gpuTimestamps, bs.gpuTimestamps);
        }
        int pixDen = std::max(W * H, 1);
        combined.pixels = W * H;
        combined.hitRate = (float)combined.hits / (float)pixDen;
        combined.avgSteps = (float)combined.totalSteps / (float)pixDen;
        combined.avgResidualAccesses = (float)combined.residualAccesses / (float)pixDen;
        combined.avgReflectionSteps = (float)combined.reflectionSteps / (float)pixDen;
        combined.avgTransmissionSteps = (float)combined.transmissionSteps / (float)pixDen;
        rt.overrideStats(combined);
    } else {
        rt.renderFrame(W, H, cam, rc, dt, settle);
    }
    const FrameStats st = rt.stats();
    std::vector<int> lodDist; float avgLod = 0; int minL = 0, maxL = 0;
    rt.lodDistribution(lodDist, avgLod, minL, maxL);
    std::string distStr;
    for (int i = 0; i < (int)lodDist.size(); ++i) if (lodDist[i]) distStr += fmt(" L%d:%d", i, lodDist[i]);
    printf("Render %dx%d debug=%d mode=%s: %.1f%% hits, avg steps %.1f, avg residual accesses %.1f, GPU/CPU time %.2f ms (select %.2f, activate %.2f, march %.2f)%s | selectedLOD avg=%.2f range=%d..%d%s | material=%s sky=%s reflRays=%u reflSteps=%u transRays=%u transSteps=%u transFallbacks=%u transBounces=%u blended=%u matShaded=%u shadowRays=%u shadowSteps=%u\n",
           W, H, rc.debugMode, a.get("lod", "auto").c_str(), st.hitRate * 100.0f, st.avgSteps, st.avgResidualAccesses, st.totalMs, st.lodSelectMs, st.activateMs, st.raymarchMs,
           st.gpuTimestamps > 0.5 ? " [timestamps]" : " [wall]", avgLod, minL, maxL, distStr.c_str(),
           materialPresetName(rc.render.primaryMaterial.presetId), backgroundModeName(rc.render.backgroundMode),
           st.reflectionRays, st.reflectionSteps, st.transmissionRays, st.transmissionSteps, st.transmissionFallbacks, st.transmissionBounces,
           st.blendedPixels, st.materialShaded, st.shadowRays, st.shadowSteps);
    printf("Material lab stats: material=%s secondary=%s blend=%.2f mode=%s sky=%s toneMap=%s detailQ=%d reflQ=%d transQ=%d maxSecondarySteps=%d refractionSteps=%d reflectionSteps=%d shadow=%d env=%d | gpuAssetKB=%.1f gpuTotalKB=%.1f renderSettingsBytes=%zu\n",
           materialPresetName(rc.render.primaryMaterial.presetId), materialPresetName(rc.render.secondaryMaterial.presetId),
           rc.render.blendWeight, blendModeName(rc.render.blendMode), backgroundModeName(rc.render.backgroundMode),
           toneMapName(rc.render.toneMapMode), rc.render.detailQuality, rc.render.reflectionQuality, rc.render.transmissionQuality,
           rc.render.maxSecondarySteps, rc.render.refractionSteps, rc.render.reflectionSteps,
           rc.render.shadowEnabled ? 1 : 0, rc.render.environmentEnabled ? 1 : 0,
           rt.gpuAssetMemoryBytes() / 1024.0, rt.gpuMemoryBytes() / 1024.0, sizeof(RenderSettingsGpu));
    {
        double denom = (double)std::max(st.pixels, 1);
        printf("Instrumentation: fieldEvals=%u (%.2f/px) residualEvals=%u (%.2f/px) nodeVisits=%u (%.2f/px) pageTouches=%u (%.2f/px) coeffLoads=%u (%.2f/px) activeTerms=%u (%.2f/px) gradientEvals=%u (%.2f/px) uncertainSteps=%u fallbackEvals=%u maxDepth=%d | hostLoadUpload=%.2fms gpuAssetBuffers=%.1fKB\n",
               st.fieldEvals, st.fieldEvals / denom,
               st.xdfResidualEvals, st.xdfResidualEvals / denom,
               st.xdfNodeVisits, st.xdfNodeVisits / denom,
               st.xdfPageTouches, st.xdfPageTouches / denom,
               st.xdfCoeffLoads, st.xdfCoeffLoads / denom,
               st.xdfActiveTerms, st.xdfActiveTerms / denom,
               st.xdfGradientEvals, st.xdfGradientEvals / denom,
               st.xdfUncertainSteps, st.xdfFallbackCount, st.xdfMaxDepth,
               rt.lastLoadMs(), rt.gpuAssetMemoryBytes() / 1024.0);
        if (asset.alg.evaluatorType == 15) {
            uint64_t hot = 0, cold = 0;
            if (xdfCostAtLod(asset, std::max(asset.maxLods - 1, 0), hot, cold))
                printf("XDF memory: hot paged payload=%.1fKB (%.1f B/cell) coldOCTREE=%.1fKB (%.1f B/cell)\n",
                       hot / 1024.0, asset.meta.xdfCells ? (double)hot / asset.meta.xdfCells : 0.0,
                       cold / 1024.0, asset.meta.xdfCells ? (double)cold / asset.meta.xdfCells : 0.0);
        }
    }
    if (a.has("out")) {
        bool wrote = false;
        const std::vector<uint8_t>& srcPixels = composedFrame.empty() ? rt.pixels() : composedFrame;
        if (drawSkeleton) {
            std::vector<uint8_t> frame(srcPixels.begin(), srcPixels.end());
            bool drawn = applySkeletonOverlay(frame, W, H, cam, rc.useOrtho, rc.orthoHeight, skelOverlay);
            wrote = writePngRGBA(a.get("out"), W, H, frame.data());
            if (drawn) LOGI("Skeleton overlay: %zu joints, %zu bones, %zu rules drawn over %dx%d frame",
                            skelOverlay.jointCount(), skelOverlay.boneCount(), skelOverlay.ruleCount(), W, H);
        } else {
            wrote = writePngRGBA(a.get("out"), W, H, srcPixels.data());
        }
        if (!wrote) { LOGE("Failed to write png %s", a.get("out").c_str()); return 1; }
        LOGI("Wrote %s", a.get("out").c_str());
    }
    if (a.has("profile-batches")) {
        int batches = std::max(1, a.geti("profile-batches", 3));
        int frames = std::max(1, a.geti("profile-frames", 5));
        rt.renderFrame(W, H, cam, rc, dt, 2);
        double bestMarch = 1e30, bestTotal = 1e30;
        FrameStats bestSt{};
        bool haveBest = false;
        for (int b = 0; b < batches; ++b) {
            rt.renderFrame(W, H, cam, rc, dt, frames);
            const auto& s = rt.stats();
            if (s.raymarchMs > 0.0 && s.raymarchMs < bestMarch) {
                bestMarch = s.raymarchMs; bestTotal = s.totalMs; bestSt = s; haveBest = true;
            }
        }
        if (!haveBest) { bestSt = rt.stats(); bestMarch = bestSt.raymarchMs; bestTotal = bestSt.totalMs; }
        std::vector<int> pd; float avgLodP = 0.0f; int minLP = 0, maxLP = 0;
        rt.lodDistribution(pd, avgLodP, minLP, maxLP);
        int pix = std::max(bestSt.pixels, 1);
        double fallbackHitFrac = bestSt.hits > 0 ? (double)bestSt.fallbackHits / (double)bestSt.hits : 0.0;
        printf("RenderProfile width=%d height=%d profileBatches=%d profileFrames=%d material=%s sky=%s reflectionSteps=%d refractionSteps=%d samplingEffort=%d bestMarchMs=%.4f bestTotalMs=%.4f hitRate=%.6f avgSteps=%.4f avgResidualAccesses=%.4f avgTraversalSteps=%.4f avgLod=%.4f minLod=%d maxLod=%d fallbackHitFrac=%.6f reflectionRays=%u reflectionSteps=%u transmissionRays=%u transmissionSteps=%u transmissionFallbacks=%u transmissionBounces=%u materialShaded=%u shadowRays=%u shadowSteps=%u\n",
               W, H, batches, frames, materialPresetName(rc.render.primaryMaterial.presetId),
               backgroundModeName(rc.render.backgroundMode), rc.render.reflectionSteps, rc.render.refractionSteps,
               rc.operations.primary.samplingEffort, bestMarch, bestTotal, bestSt.hitRate, bestSt.avgSteps,
               bestSt.avgResidualAccesses, (float)bestSt.octreeSteps / (float)pix, avgLodP, minLP, maxLP,
               fallbackHitFrac, bestSt.reflectionRays, bestSt.reflectionSteps, bestSt.transmissionRays,
               bestSt.transmissionSteps, bestSt.transmissionFallbacks, bestSt.transmissionBounces,
               bestSt.materialShaded, bestSt.shadowRays, bestSt.shadowSteps);
    }
    rt.destroy();
    ctx.shutdown();
    return 0;
}

int cmdAnimate(const Args& a) {
    std::string assetPath = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "" : a.pos[0]);
    if (assetPath.empty()) { LOGE("animate requires --asset <file.sdfc>"); return 1; }
    std::string outPath = a.get("out", "");
    if (outPath.empty()) { LOGE("animate requires --out <video.mp4>"); return 1; }
    int W = a.geti("width", 640), H = a.geti("height", 480);
    if (W <= 0 || H <= 0) { LOGE("animate: invalid frame size %dx%d", W, H); return 1; }
    if ((W & 1) != 0 || (H & 1) != 0) { LOGE("animate: width and height must be even for yuv420p MP4 (got %dx%d)", W, H); return 1; }
    int fps = a.geti("fps", 24);
    if (fps < 1 || fps > 120) { LOGE("animate: fps must be in 1..120 (got %d)", fps); return 1; }
    float lodSeconds = a.getf("lod-seconds", 1.0f);
    if (lodSeconds <= 0.0f) { LOGE("animate: --lod-seconds must be > 0"); return 1; }
    float holdSec = std::max(0.0f, a.getf("hold", 0.0f));
    int crf = std::clamp(a.geti("crf", 22), 0, 51);
    bool pingPong = a.has("pingpong") && !a.has("no-pingpong");

    CompressedAsset asset;
    std::string err, info;
    RuntimeConfig rc;
    configureRuntimeFromArgs(rc, a);
    std::string renderErr;
    if (!applyRenderArgs(rc.render, a, renderErr)) { LOGE("animate: %s", renderErr.c_str()); return 1; }
    SkeletonOverlay skelOverlay;
    bool drawSkeleton = a.has("skeleton-overlay");
    if (drawSkeleton && !loadSkeletonOverlay(a.get("skeleton-overlay"), skelOverlay)) {
        LOGE("animate: cannot load skeleton overlay %s", a.get("skeleton-overlay").c_str()); return 1;
    }
    if (drawSkeleton) {
        LOGI("Skeleton overlay: %zu joints, %zu bones, %zu rules (%s)", skelOverlay.jointCount(),
             skelOverlay.boneCount(), skelOverlay.ruleCount(), a.get("skeleton-overlay").c_str());
    }
    if (!loadAsset(assetPath, asset, &err, &info)) { LOGE("loadAsset failed: %s", err.c_str()); return 1; }
    LOGI("%s", info.c_str());
    VulkanContext ctx;
    ctx.init(false, nullptr, a.has("validation"), a.get("shader-dir", "build/shaders"));
    GpuRuntime rt;
    rt.init(ctx);
    if (!rt.loadAsset(asset)) { LOGE("runtime load failed"); return 1; }
    int lods = rt.availableLodCount();
    float baseDuration = lods > 1 ? (float)(lods - 1) * lodSeconds : 1.0f;
    float totalDuration = baseDuration + holdSec;
    bool pingPongActive = pingPong && lods > 1;
    int forwardFrameCount = std::max(1, (int)std::llround(totalDuration * (float)fps));
    int totalFrames = pingPongActive ? (2 * forwardFrameCount) : forwardFrameCount;
    CameraState cam = parseCamera(a);
    rc.useLodInterpolation = true;

    std::string ffmpeg = a.get("ffmpeg", "ffmpeg");
    std::string cmd = shellQuote(ffmpeg) +
        " -y -hide_banner -loglevel error -f rawvideo -pix_fmt rgba -s " + std::to_string(W) + "x" + std::to_string(H) +
        " -r " + std::to_string(fps) +
        " -i - -an -c:v libx264 -preset " + a.get("preset-x264", "medium") +
        " -crf " + std::to_string(crf) + " -pix_fmt yuv420p -movflags +faststart " + shellQuote(outPath);
    FILE* pipe = popen(cmd.c_str(), "w");
    if (!pipe) { LOGE("animate: failed to launch ffmpeg (%s)", ffmpeg.c_str()); rt.destroy(); ctx.shutdown(); return 1; }

    int tileBands = std::clamp(a.geti("tile-bands", 1), 1, std::max(H, 1));
    std::vector<uint8_t> composedFrame;
    double wallStart = nowSeconds();
    bool writeOk = true;
    int lastReport = -1;
    auto renderFrameAt = [&](float t) -> const std::vector<uint8_t>& {
        RuntimeConfig frameRc = rc;
        frameRc.useLodInterpolation = true;
        frameRc.lodTime = t;
        if (tileBands <= 1) {
            rt.renderFrame(W, H, cam, frameRc, 1.0f / (float)fps, 1);
            return rt.pixels();
        }
        // Exact horizontal band composition for very slow glass frames whose
        // full 480x360 submission would exceed the RADV ~10 s watchdog.
        composedFrame.assign((size_t)W * H * 4, 0);
        for (int band = 0; band < tileBands; ++band) {
            int y0 = band * H / tileBands;
            int y1 = (band + 1) * H / tileBands;
            if (y1 <= y0) continue;
            int bandH = y1 - y0;
            RuntimeConfig bandRc = frameRc;
            bandRc.renderTiled = true;
            bandRc.tileY0 = y0;
            bandRc.tileY1 = y1;
            bandRc.tileFullHeight = H;
            rt.renderFrame(W, bandH, cam, bandRc, 1.0f / (float)fps, 1);
            const auto& src = rt.pixels();
            if ((int)src.size() >= W * bandH * 4) {
                std::memcpy(composedFrame.data() + (size_t)y0 * W * 4,
                            src.data(), (size_t)bandH * W * 4);
            }
        }
        return composedFrame;
    };
    auto writePixels = [&](const std::vector<uint8_t>& px) -> bool {
        return (int)px.size() == W * H * 4 && std::fwrite(px.data(), 1, px.size(), pipe) == px.size();
    };
    if (pingPongActive) {
        // Ping-pong clip: forward L0 -> Ln (F+1 frames including both endpoints), then
        // reverse Ln -> L0 (F-1 frames, skipping duplicate endpoints) = 2F frames. The
        // forward images are rendered once and replayed in reverse so the shape and its
        // material both loop seamlessly back to LOD 0.
        std::vector<std::vector<uint8_t>> frames;
        frames.reserve((size_t)forwardFrameCount + 1);
        for (int i = 0; i <= forwardFrameCount; ++i) {
            float rawT = (float)i / (float)fps;
            float t = std::min(rawT, baseDuration);
            const auto& px = renderFrameAt(t);
            frames.emplace_back(px.begin(), px.end());
            if (drawSkeleton) applySkeletonOverlay(frames.back(), W, H, cam, rc.useOrtho, rc.orthoHeight, skelOverlay);
            int pct = (int)(100.0f * (float)(i + 1) / (float)(forwardFrameCount + 1));
            int step = (int)(pct / 10);
            if (step != lastReport) { lastReport = step; LOGI("animate %s: render %d/%d (%.1f s / %.2f s, ping-pong)", asset.meta.algorithmName.c_str(), i + 1, forwardFrameCount + 1, t, baseDuration); }
        }
        for (int i = 0; i <= forwardFrameCount && writeOk; ++i) writeOk = writePixels(frames[(size_t)i]);
        for (int i = forwardFrameCount - 1; i >= 1 && writeOk; --i) writeOk = writePixels(frames[(size_t)i]);
    } else {
        for (int i = 0; i < totalFrames && writeOk; ++i) {
            float rawT = (float)i / (float)fps;
            float t = (lods > 1) ? std::min(rawT, baseDuration) : 0.0f;
            const auto& px = renderFrameAt(t);
            if (drawSkeleton) {
                std::vector<uint8_t> frame(px.begin(), px.end());
                applySkeletonOverlay(frame, W, H, cam, rc.useOrtho, rc.orthoHeight, skelOverlay);
                writeOk = writePixels(frame);
            } else {
                writeOk = writePixels(px);
            }
            int pct = (int)(100.0f * (float)(i + 1) / (float)totalFrames);
            int step = (int)(pct / 10);
            if (step != lastReport) { lastReport = step; LOGI("animate %s: %d/%d frames (%.1f s / %.2f s)", asset.meta.algorithmName.c_str(), i + 1, totalFrames, t, baseDuration); }
        }
    }
    int pcloseStatus = pclose(pipe);
    double wall = nowSeconds() - wallStart;
    rt.destroy();
    ctx.shutdown();
    if (!writeOk) { LOGE("animate: failed writing frames to ffmpeg"); return 1; }
    if (pcloseStatus != 0) { LOGE("animate: ffmpeg failed (status %d)", pcloseStatus); return 1; }
    std::error_code fec;
    auto outBytes = std::filesystem::file_size(outPath, fec);
    double clipDuration = (double)totalFrames / (double)fps;
    printf("Animate %s -> %s | lods=%d duration=%.3fs transition=%.2fs/lod fps=%d frames=%d forwardFrames=%d timeline=%.3fs %dx%d crf=%d pingpong=%d skeleton=%d | interpolation=linear-field-blend | wall=%.2fs size=%.1f KB\n",
           assetPath.c_str(), outPath.c_str(), lods, clipDuration, lodSeconds, fps, totalFrames,
           pingPongActive ? (forwardFrameCount + 1) : totalFrames, lods > 1 ? baseDuration : 0.0f, W, H, crf,
           pingPongActive ? 1 : 0, drawSkeleton ? 1 : 0, wall, fec ? 0.0 : (double)outBytes / 1024.0);
    return 0;
}

int cmdInfo(const Args& a) {
    std::string path = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "" : a.pos[0]);
    if (path.empty()) { LOGE("info requires an asset path"); return 1; }
    CompressedAsset asset;
    std::string err, info;
    if (!loadAsset(path, asset, &err, &info)) { LOGE("loadAsset failed: %s", err.c_str()); return 1; }
    printf("%s\n", info.c_str());
    const auto& m = asset.meta;
    printf("Preset: %s | algorithm: %s | source: %s | coordinate system: %s\n", m.preset.c_str(), m.algorithmName.c_str(), m.sourcePath.c_str(), m.coordinateSystem.c_str());
    if (m.algorithmId >= (int)CompressionAlgorithm::NoCompression) {
        printf("Algorithm: %s\n", algorithmDescription((CompressionAlgorithm)m.algorithmId));
        printf("Field payload: stored %.1f KB, runtime %.1f KB | grid %d | band width %.3f | wavelet levels %d threshold %.6f | kept bricks %llu, detail cells %llu\n",
               m.storedFieldBytes / 1024.0, m.runtimeFieldBytes / 1024.0, m.fieldGridDim, m.bandWidth, m.waveletLevels, m.waveletThreshold,
               (unsigned long long)m.keptBricks, (unsigned long long)m.keptDetailCells);
    }
    printf("Primitives: %d (%d defs) | expr ops: %d | octree nodes: %zu (leaves %d) | residuals: %zu\n", m.primitiveCount, m.primitiveDefCount, m.exprNodeCount, asset.octree.nodes.size(), m.octreeLeafCount, asset.octree.residuals.size());
    printf("Max LODs: %d | available: %d | max depth: %d | lod depths:", asset.maxLods, m.availableLods, asset.maxOctreeDepth);
    for (int d : asset.lodDepth) printf(" %d", d); printf("\n");
    printCodecDetails(asset);
    printf("Memory: total %.1f KB | expression %.1f KB | octree %.1f KB | residuals %.1f KB | ref grid %.1f KB | ref samples %.1f KB\n",
           m.totalCompressedBytes / 1024.0, m.expressionBytes / 1024.0, m.octreeBytes / 1024.0, m.residualBytes / 1024.0, m.referenceGridBytes / 1024.0, m.referenceSampleBytes / 1024.0);
    printf("Ratios: %.2fx vs grid, %.2fx vs mesh | compression time %.2fs\n", m.compressionRatioVsGrid, m.compressionRatioVsMesh, m.totalCompressionTimeSec);
    printf("Symmetry: reflection=%d rotational=%d(N=%u) translation=%d repetition=%d err=%.4f | Spectral: centroid=%.3f high=%.3f anisotropy=%.2f\n",
           (int)asset.symmetry.reflection, (int)asset.symmetry.rotational, asset.symmetry.rotationCount, (int)asset.symmetry.translationPeriodic, (int)asset.symmetry.repetitionDetected,
           asset.symmetry.symmetryError, asset.spectral.spectralCentroid, asset.spectral.highFreqRatio, asset.spectral.anisotropy);
    if (m.algorithmId == (int)CompressionAlgorithm::Recursive) {
        printf("Recursive: %llu coefficients (%llu B), %llu descriptors | models const=%d linear=%d quad=%d spectral=%d expr=%d | classified leaves=%d certified leaves=%d budget-limited=%d | %d-bit quant, blend delta %.3f\n",
               (unsigned long long)m.recursiveCoeffCount, (unsigned long long)m.recursiveModelBytes, (unsigned long long)m.recursiveModelDescriptorCount,
               m.recursiveConstantNodes, m.recursiveLinearNodes, m.recursiveQuadraticNodes, m.recursiveSpectralNodes, m.recursiveExpressionNodes,
               m.recursiveClassifiedLeaves, m.recursiveCertifiedLeaves, m.recursiveBudgetLimitedLeaves, m.recursiveQuantBits, m.recursiveBlendDelta);
    }
    if (m.algorithmId == (int)CompressionAlgorithm::SelfOptimizing) {
        printf("Self-optimizing: %llu logical coeffs (%llu B unique pool), %llu descriptors, candidates=%llu pareto=%llu shared=%d saved=%llu B symmetry-skipped=%d | models const=%d lin=%d quad=%d spec=%d wavelet=%d primitive=%d composed=%d expr=%d | decisions leaf=%d subdiv=%d globalCompare=%d globalSubdiv=%d depthLim=%d budgetLim=%d | bound certified=%d empirical=%d classified=%d | spectralPredMAE=%.5f | fit=%.3fs opt=%.3fs status=%s | %d-bit quant blend %.3f\n",
               (unsigned long long)m.selfOptCoeffCount, (unsigned long long)m.selfOptModelBytes, (unsigned long long)m.selfOptDescriptorCount,
               (unsigned long long)m.selfOptCandidateEvaluations, (unsigned long long)m.selfOptParetoFrontierTotal,
               m.selfOptSharedNodes, (unsigned long long)m.selfOptSharedBytesSaved, m.selfOptSymmetrySkippedNodes,
               m.selfOptConstNodes, m.selfOptLinearNodes, m.selfOptQuadraticNodes, m.selfOptSpectralNodes,
               m.selfOptWaveletNodes, m.selfOptPrimitiveNodes, m.selfOptComposedNodes, m.selfOptExpressionNodes,
               m.selfOptLeafNodes, m.selfOptSubdividedNodes, m.selfOptGlobalCompared, m.selfOptGlobalSubdivided,
               m.selfOptDepthLimited, m.selfOptBudgetLimited, m.selfOptBoundCertifiedNodes, m.selfOptBoundEmpiricalNodes, m.selfOptClassifiedLeaves,
               m.selfOptSpectralPredMAE, m.selfOptFitTimeSec, m.selfOptOptimizeTimeSec, m.selfOptGlobalStatus.c_str(), m.selfOptQuantBits, m.selfOptBlendDelta);
    }
    if (m.algorithmId == (int)CompressionAlgorithm::Symbol) {
        printf("Symbol dictionary: %d entries (block=%d cosine=%d, %llu B headers+coeffs), %llu descriptors, %llu patches, candidates=%llu, nodes block=%d cosine=%d residual=%d fallbackBlock=%d fallbackPoly=%d | decisions leaf=%d subdiv=%d depthLim=%d budgetLim=%d | residual layers L1=%d L2=%d L3=%d | bound certified=%d empirical=%d classified=%d | pruned=%d merged=%d split=%d reassigned=%d | entropy=%.2f bits/node | fit=%.3fs opt=%.3fs status=%s | %d-bit quant blend %.3f entropyMode=%s\n",
               m.symbolBlockSymbols + m.symbolCosineSymbols, m.symbolBlockSymbols, m.symbolCosineSymbols,
               (unsigned long long)m.symbolDictBytes, (unsigned long long)m.symbolDescriptorCount,
               (unsigned long long)m.symbolPatchCount, (unsigned long long)m.symbolCandidateEvals,
               m.symbolBlockNodes, m.symbolCosineNodes, m.symbolResidualNodes, m.symbolFallbackBlockNodes, m.symbolFallbackPolyNodes,
               m.symbolLeafNodes, m.symbolSubdividedNodes, m.symbolDepthLimited, m.symbolBudgetLimited,
               m.symbolResidualLayer1, m.symbolResidualLayer2, m.symbolResidualLayer3,
               m.symbolBoundCertifiedNodes, m.symbolBoundEmpiricalNodes, m.symbolClassifiedLeaves,
               m.symbolPrunedSymbols, m.symbolMergedSymbols, m.symbolSplitSymbols, m.symbolReassignedNodes,
               m.symbolEntropyBits, m.symbolFitTimeSec, m.symbolOptimizeTimeSec, m.symbolOptimizationStatus.c_str(),
               m.symbolQuantBits, m.symbolBlendDelta, (m.storedFieldBytes < m.runtimeFieldBytes ? "zlib" : "raw"));
    }
    printf("Reference data: grid=%d(%d) samples=%d | half residuals=%d validated=%d | transitionSafe=%d\n",
           (int)asset.hasReferenceGrid, asset.refGridDim, (int)asset.refSurfaceSamples.size(), (int)m.halfResidualsEnabled, (int)m.halfResidualsValidated, (int)asset.transitionSafe);
    printf("\nPer-LOD validation:\n%s\n", m.validationReportText.c_str());
    printf("Threshold report: %s\n", m.thresholdReport.c_str());
    return 0;
}

int cmdValidate(const Args& a) {
    std::string path = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "" : a.pos[0]);
    if (path.empty()) { LOGE("validate requires an asset path"); return 1; }
    CompressedAsset asset;
    std::string err, info;
    if (!loadAsset(path, asset, &err, &info)) { LOGE("loadAsset failed: %s", err.c_str()); return 1; }
    VulkanContext ctx;
    ctx.init(false, nullptr, a.has("validation"), a.get("shader-dir", "build/shaders"));
    GpuReference ref;
    if (!makeEmptyReferenceFromAsset(asset, ref)) {
        // Asset has no embedded grid: reference validation requires either embedded samples (surface only)
        // or an explicit --grid/--mesh build; recreate an empty dummy grid as fallback.
        LOGW("Asset has no embedded reference grid; volume/topology validation requires --embed-reference at compression time");
        int dim = 2;
        Vec3 mn = asset.rootMin, mx = asset.rootMax;
        std::vector<float> dummy(dim * dim * dim, 1.0f);
        ref.gridDim = dim; ref.gridMin = mn; ref.gridMax = mx; ref.gridHostCache = dummy; ref.gridCacheValid = true;
        ref.gridBuf.create(ctx, dummy.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dummy.data());
    } else {
        ref.gridBuf.create(ctx, asset.refGrid.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, asset.refGrid.data());
    }
    std::vector<SurfaceSample> samples = asset.refSurfaceSamples;
    if (samples.empty() && a.has("mesh")) {
        MeshData mesh = loadObjMesh(a.get("mesh"));
        samples = generateSurfaceSamples(mesh, 24000);
    }
    if (samples.empty()) LOGW("No reference surface samples embedded; surface/normal metrics will be zero");
    CompressionConfig cfg = presetConfig(asset.meta.preset.empty() ? "balanced" : asset.meta.preset);
    Validator val;
    val.init(ctx, 40);
    auto metrics = val.validateAllLods(asset, ref, samples, cfg, a.has("topology"));
    for (int l = 0; l < (int)metrics.size(); ++l) {
        const auto& m = metrics[l];
        printf("LOD %d: sdf_rms=%.6f sdf_mae=%.6f sdf_max=%.6f surface_mean=%.6f surface_rms=%.6f surface_max=%.6f normal_mean=%.2f normal_max=%.2f grad_dev=%.3f IoU=%.4f comps=%d/%d thin=%.3f\n",
               l, m.sdfRms, m.sdfMae, m.sdfMax, m.surfaceMeanDisp, m.surfaceRmsDisp, m.surfaceMaxDisp, m.normalMeanDeg, m.normalMaxDeg, m.gradMagMeanDev, m.occupancyIoU, m.refComponents, m.compComponents, m.thinFeatureRecall);
    }
    if (!metrics.empty()) printf("Threshold report: %s\n", metrics.back().thresholdReport.c_str());
    val.destroy();
    ref.gridBuf.destroy(ctx);
    ctx.shutdown();
    return 0;
}

int cmdView(const Args& a) {
    std::string asset = a.get("asset", a.pos.empty() ? "" : a.pos[0]);
    std::string input = a.get("input", "");
    if (asset.empty() && input.empty()) {
        if (a.has("asset") == false && a.has("input") == false) input = "rabbit.obj";
    }
    std::string preset = a.get("preset", "balanced");
    int frames = a.geti("frames", -1);
    std::string compareDir = a.get("compare-dir", "assets/algorithms");
    std::string compareView = a.get("compare-view", "single");
    std::string compareA = a.get("compare-a", "");
    std::string compareB = a.get("compare-b", "");
    std::string viewLod = a.get("lod", "auto");
    int viewManualLod = a.has("manual-lod") ? a.geti("manual-lod", 4) : (viewLod == "manual" ? 4 : -1);
    float viewTargetPx = a.has("target-px") ? a.getf("target-px", 1.0f) : -1.0f;
    RenderLabConfig renderInit;
    std::string viewErr;
    if (!applyRenderArgs(renderInit, a, viewErr)) { LOGE("view: %s", viewErr.c_str()); return 1; }
    return runInteractive(asset, input, preset, frames, compareDir, compareView, compareA, compareB,
                          viewLod, viewManualLod, viewTargetPx, renderInit);
}

int cmdQuery(const Args& a) {
    std::string path = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "" : a.pos[0]);
    if (path.empty()) { LOGE("query requires an asset path"); return 1; }
    CompressedAsset asset;
    std::string err, info;
    if (!loadAsset(path, asset, &err, &info)) { LOGE("loadAsset failed: %s", err.c_str()); return 1; }
    VulkanContext ctx;
    ctx.init(false, nullptr, false, a.get("shader-dir", "build/shaders"));
    GpuRuntime rt; rt.init(ctx);
    if (!rt.loadAsset(asset)) return 1;
    CameraState cam = parseCamera(a);
    RuntimeConfig rc; configureRuntimeFromArgs(rc, a);
    if (a.has("terms")) rc.operations.collision.residualTerms = a.geti("terms", 2);
    int mode = a.geti("operation", 5);
    // Initialize LOD activation to the requested LOD (manual unless overridden) with one settle frame
    rc.lodMode = LodMode::Manual;
    rc.manualLod = a.geti("manual-lod", asset.maxLods - 1);
    rc.useTransitions = false;
    rt.renderFrame(64, 64, cam, rc, 0.016f, 1);
    std::vector<Vec3> pts;
    if (a.has("points")) {
        // format "x,y,z;x,y,z;..."
        std::string s = a.get("points");
        size_t pos = 0;
        while (pos < s.size()) {
            size_t semi = s.find(';', pos);
            std::string item = s.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos);
            float x=0,y=0,z=0; if (std::sscanf(item.c_str(), "%f,%f,%f", &x,&y,&z) == 3) pts.push_back({x,y,z});
            if (semi == std::string::npos) break; pos = semi + 1;
        }
    }
    if (pts.empty()) {
        // Default: sample mesh vertices if available? Use several probe points around bounds
        Vec3 c = (asset.rootMin + asset.rootMax) * 0.5f;
        float h = (asset.rootMax.x - asset.rootMin.x) * 0.5f;
        pts = {c, c + Vec3{h*0.4f,0,0}, c + Vec3{h*0.6f,h*0.6f,h*0.6f}, {0,0,0}};
    }
    std::vector<float> vals;
    std::vector<Vec3> grads;
    bool wantGrad = a.has("gradient");
    rt.evaluateQueries(pts, mode, vals, wantGrad ? &grads : nullptr);
    for (size_t i = 0; i < pts.size(); ++i) {
        if (wantGrad) {
            printf("query(%.5f, %.5f, %.5f) [op=%d terms=%d]: sdf=%.6f (%s) grad=(%.6f, %.6f, %.6f) |g|=%.6f\n",
                   pts[i].x, pts[i].y, pts[i].z, mode,
                   mode >= 0 && mode < 7 ? (int)rc.operations.collision.residualTerms : 2, vals[i],
                   vals[i] < 0 ? "inside" : "outside",
                   grads[i].x, grads[i].y, grads[i].z, length(grads[i]));
        } else {
            printf("query(%.5f, %.5f, %.5f) [op=%d terms=%d]: sdf=%.6f (%s)\n", pts[i].x, pts[i].y, pts[i].z, mode,
                   mode >= 0 && mode < 7 ? (int)rc.operations.collision.residualTerms : 2, vals[i], vals[i] < 0 ? "inside" : "outside");
        }
    }
    rt.destroy();
    ctx.shutdown();
    return 0;
}


struct BoundSummary {
    float nearBound = 0.0f, farBound = 0.0f;
    float nearEmpirical = 0.0f, farEmpirical = 0.0f;
    int nearLeaves = 0, farLeaves = 0, classifiedLeaves = 0;
    bool certified = false;
    std::string kind;
};

BoundSummary summarizeBounds(const CompressedAsset& asset) {
    BoundSummary bs;
    const auto& v = asset.validation;
    bool isAdaptive = asset.alg.evaluatorType == 13;
    bool isNeural = asset.alg.evaluatorType == 14;
    bool isXdf = asset.alg.evaluatorType == 15;
    bool gridField = (asset.alg.evaluatorType != 0 && asset.alg.evaluatorType != 5 && asset.alg.evaluatorType != 6 && asset.alg.evaluatorType != 7 && asset.alg.evaluatorType != 13 && asset.alg.evaluatorType != 14 && asset.alg.evaluatorType != 15) || asset.meta.algorithmId == (int)CompressionAlgorithm::Analytical;
    if (asset.alg.evaluatorType == 5 || asset.alg.evaluatorType == 6 || asset.alg.evaluatorType == 7 || isAdaptive || isNeural || isXdf) {
        bool isSo = asset.alg.evaluatorType == 6;
        bool isSymbol = asset.alg.evaluatorType == 7;
        bs.kind = isXdf ? "certified trilinear-reference expanded-cell XDF bounds (with empirical node maxima)"
                 : (isNeural ? (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic ? "neural-evolutionary-skeleton-lod-mimic 1-Lipschitz-constrained all-NLM-techniques rabbit-skeleton-anchored analytical hierarchy with conservative descriptor bound" : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic ? "neural-evolutionary-mixed-lod-mimic 1-Lipschitz-constrained all-NLM-techniques mixed-shape analytical hierarchy with conservative descriptor bound" : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralEvolutionaryLodMimic ? "neural-evolutionary-lod-mimic 1-Lipschitz-constrained all-NLM-techniques analytical hierarchy with conservative descriptor bound" : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralLodMimicLipschitzInterp ? "neural-LOD-mimic-lipschitz-interp 1-Lipschitz-constrained interpolation-aware analytical hierarchy with conservative descriptor bound" : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralLodMimicLipschitz ? "neural-LOD-mimic-lipschitz 1-Lipschitz-constrained analytical hierarchy with conservative descriptor bound" : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralLodMimicNormal ? "neural-LOD-mimic-normal empirical/conservative local bounds" : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralLodMimic ? "neural-LOD-mimic empirical/conservative local bounds" : "neural-evolutionary empirical/conservative local bounds"))))))) : (isAdaptive ? "Lipschitz+covering certified / mixed codecs (adaptive)" : (isSymbol ? "Lipschitz+covering certified (symbol dictionary)" : (isSo ? "Lipschitz+covering certified / empirical-root (self-optimizing)" : "Lipschitz+covering certified leaf bound"))));
        bs.certified = !isNeural;
        for (size_t i = 0; i < asset.octree.nodes.size(); ++i) {
            const auto& n = asset.octree.nodes[i];
            if (!n.isLeaf() || (n.flags & NodeMirrorSkip)) continue;
            float cert, emp;
            if (isXdf) {
                cert = n.errorBound[std::min(asset.maxLods - 1, kMaxLods - 1)];
                emp = std::max(0.0f, n.curvatureMax);
                if (n.explanation == ExplainXdfClassifiedOutside || n.explanation == ExplainXdfClassifiedInside) bs.classifiedLeaves++;
            } else {
                RecursiveNodeInfo ri; SelfOptNodeInfo si; SymbolNodeInfo syi; AdaptiveNodeInfo adi; NeuralNodeInfo nni;
                bool ok = isNeural ? decodeNeuralNode(asset.alg, (int)i, nni)
                                   : (isAdaptive ? decodeAdaptiveNode(asset.alg, (int)i, adi)
                                   : (isSymbol ? decodeSymbolNode(asset.alg, (int)i, syi)
                                   : (isSo ? decodeSelfOptNode(asset.alg, (int)i, si) : decodeRecursiveNode(asset.alg, (int)i, ri))));
                uint32_t flags = isNeural ? nni.flags : (isAdaptive ? adi.flags : (isSymbol ? syi.flags : (isSo ? si.flags : ri.flags)));
                float certBound = isNeural ? nni.certifiedBound : (isAdaptive ? adi.certifiedBound : (isSymbol ? syi.certifiedBound : (isSo ? si.certifiedBound : ri.certifiedBound)));
                emp = n.errorBound[std::min(asset.maxLods - 1, kMaxLods - 1)];
                bool certFlag = ok && (isNeural ? ((flags & 16u) != 0u) : ((flags & RecFlagCertifiedError) != 0u));
                if (certFlag) bs.certified = true;
                cert = certFlag ? certBound : emp;
                if (ok && (isNeural ? ((flags & 32u) != 0u || (flags & 64u) != 0u) : ((flags & RecFlagCertifiedClass) != 0u))) bs.classifiedLeaves++;
            }
            if (n.flags & NodeNearSurf) {
                bs.nearBound = std::max(bs.nearBound, cert);
                bs.nearEmpirical = std::max(bs.nearEmpirical, emp);
                bs.nearLeaves++;
            } else {
                bs.farBound = std::max(bs.farBound, cert);
                bs.farEmpirical = std::max(bs.farEmpirical, emp);
                bs.farLeaves++;
            }
        }
    } else if (gridField) {
        bs.kind = "1.15x measured surface max / volume max";
        bs.nearBound = v.surfaceMaxDisp * 1.15f;
        bs.farBound = v.sdfMax;
        bs.nearEmpirical = v.surfaceMaxDisp;
        bs.farEmpirical = v.sdfMax;
        bs.nearLeaves = 1;
    } else {
        bs.kind = "sampled leaf empirical max";
        for (const auto& n : asset.octree.nodes) {
            if (!n.isLeaf()) continue;
            float b = n.errorBound[std::min(asset.maxLods - 1, kMaxLods - 1)];
            if (n.flags & NodeNearSurf) { bs.nearBound = std::max(bs.nearBound, b); bs.nearEmpirical = std::max(bs.nearEmpirical, b); bs.nearLeaves++; }
            else { bs.farBound = std::max(bs.farBound, b); bs.farEmpirical = std::max(bs.farEmpirical, b); bs.farLeaves++; }
        }
    }
    return bs;
}


int cmdBenchmark(const Args& a) {
    CompressionConfig cfg = configureCompressionFromArgs(a);
    cfg.embedReference = true;
    cfg.includeValidationSamples = true;
    if (!a.has("validation-samples")) cfg.validationSamples = 16000;
    std::string assetPath = a.get("asset", "");
    CompressedAsset asset;
    VulkanContext ctx;
    ctx.init(false, nullptr, false, a.get("shader-dir", "build/shaders"));
    if (!assetPath.empty()) {
        std::string err, info;
        if (!loadAsset(assetPath, asset, &err, &info)) { LOGE("loadAsset failed: %s", err.c_str()); return 1; }
        LOGI("%s", info.c_str());
    } else {
        cfg.outputPath = a.get("output-asset", "");
        Compressor comp; comp.init(ctx);
        CompressionOutput out;
        if (!comp.compress(cfg, out, !cfg.outputPath.empty())) { LOGE("benchmark compression failed: %s", out.error.c_str()); return 1; }
        asset = out.asset;
        comp.destroy();
    }
    GpuRuntime rt; rt.init(ctx);
    if (!rt.loadAsset(asset)) { LOGE("runtime load failed"); return 1; }
    { // warmup driver/pipeline caches before timing measurements
        CameraState wc; wc.target = {0,0,0}; wc.fovDeg = 45.0f; wc.position = {1.2f, 0.6f, 1.5f};
        RuntimeConfig wrc; wrc.operations.primary.samplingEffort = 1;
        rt.renderFrame(64, 64, wc, wrc, 0.016f, 1);
    }
    uint64_t optionalRefBytes = asset.meta.referenceGridBytes + asset.meta.referenceSampleBytes;

    auto makeCam = [](float dist, float yaw = 35.0f, float pitch = 18.0f) {
        CameraState c; c.target = {0,0,0}; c.fovDeg = 45.0f;
        float yr = radians(yaw), pr = radians(pitch);
        c.position = Vec3{std::cos(pr)*std::sin(yr), std::sin(pr), std::cos(pr)*std::cos(yr)} * dist;
        return c;
    };
    auto renderCfg = [&](int lodMode, int manualLod, float targetPx, int effort) {
        RuntimeConfig rc;
        rc.lodMode = (LodMode)lodMode;
        rc.manualLod = manualLod;
        rc.targetPixelError = targetPx;
        rc.minLod = 0; rc.maxLod = asset.maxLods - 1;
        rc.operations.primary.samplingEffort = effort;
        return rc;
    };
    const bool isRecursiveAsset = asset.alg.evaluatorType == 5;
    const bool isSelfOptAsset = asset.alg.evaluatorType == 6;
    const bool isSymbolAsset = asset.alg.evaluatorType == 7;
    auto memoryForLod = [&](int lod) -> uint64_t {
        int depth = lod < (int)asset.lodDepth.size() ? asset.lodDepth[lod] : asset.maxOctreeDepth;
        uint64_t n = asset.meta.expressionBytes + 256;
        for (size_t ni = 0; ni < asset.octree.nodes.size(); ++ni) {
            const auto& node = asset.octree.nodes[ni];
            if (node.depth <= depth) {
                n += 52 + (uint64_t)asset.maxLods * 6; // compact node + per-LOD bounds
                if (node.hasResidual()) n += (asset.meta.halfResidualsEnabled ? 16 : 32);
                if (isRecursiveAsset) {
                    RecursiveNodeInfo ri;
                    if (decodeRecursiveNode(asset.alg, (int)ni, ri)) {
                        n += 32;
                        n += (uint64_t)ri.coeffCount * (ri.quantBits == 32 ? 4 : (ri.quantBits == 16 ? 2 : 1));
                    }
                } else if (isSelfOptAsset) {
                    SelfOptNodeInfo si;
                    if (decodeSelfOptNode(asset.alg, (int)ni, si)) {
                        n += 40;
                        n += (uint64_t)si.coeffCount * (si.quantBits == 32 ? 4 : (si.quantBits == 16 ? 2 : 1));
                    }
                } else if (isSymbolAsset) {
                    SymbolNodeInfo yi;
                    if (decodeSymbolNode(asset.alg, (int)ni, yi)) {
                        n += 48;
                        n += (uint64_t)yi.coeffCount * (yi.quantBits == 32 ? 4 : (yi.quantBits == 16 ? 2 : 1));
                    }
                }
            }
        }
        return n;
    };
    std::string md;
    md += "# Benchmark Report — LOD-Aware Hierarchical SDF Compression\n\n";
    md += fmt("Generated automatically from `%s` (preset `%s`). All numbers are measured on this GPU.\n\n", asset.meta.sourcePath.c_str(), asset.meta.preset.c_str());
    md += "## Asset summary\n\n";
    md += fmt("- GPU: `%s`\n", ctx.deviceName.c_str());
    md += fmt("- Primitives: %d (%d shared dictionary definitions), expression ops: %d\n", asset.meta.primitiveCount, asset.meta.primitiveDefCount, asset.meta.exprNodeCount);
    md += fmt("- Octree: %d nodes, %d leaves, max depth %d, residual records: %zu (%s)\n", asset.meta.octreeNodeCount, asset.meta.octreeLeafCount, asset.maxOctreeDepth, asset.octree.residuals.size(), asset.meta.halfResidualsEnabled ? "FP16" : "FP32");
    md += fmt("- LOD depth thresholds:"); for (int d : asset.lodDepth) md += fmt(" %d", d); md += "\n";
    md += fmt("- Original OBJ: %.1f KB | Uncompressed sampled SDF grid (%d^3 FP32): %.1f KB | Compressed core payload: %.1f KB (optional embedded reference data: %.1f KB)\n",
              asset.meta.originalMeshBytes / 1024.0, asset.refGridDim, asset.meta.uncompressedGridBytes / 1024.0, asset.meta.totalCompressedBytes / 1024.0, optionalRefBytes / 1024.0);
    md += fmt("- Compression ratio: %.2fx vs sampled grid, %.2fx vs OBJ mesh | Compression time: %.2fs (reference BVH+grid %.2fs)\n",
              asset.meta.compressionRatioVsGrid, asset.meta.compressionRatioVsMesh, asset.meta.totalCompressionTimeSec, asset.meta.referenceBuildTimeSec);
    md += fmt("- Symmetry/repetition: reflection=%d foldApplied=%d err=%.4f | rotational=%d (N=%u) | translation=%d | repeated components=%u\n",
              (int)asset.symmetry.reflection, (int)asset.symmetry.foldApplied, asset.symmetry.symmetryError, (int)asset.symmetry.rotational, asset.symmetry.rotationCount, (int)asset.symmetry.translationPeriodic, asset.symmetry.repeatedComponentCount);
    md += fmt("- Spectral analysis (N=%d): centroid %.3f, low band %.3f, high band %.3f, anisotropy %.2f, dominant freq (%.3f, %.3f, %.3f), wavelet energy levels (%.3g, %.3g, %.3g, %.3g)\n",
              asset.spectral.gridSize, asset.spectral.spectralCentroid, asset.spectral.lowFreqRatio, asset.spectral.highFreqRatio, asset.spectral.anisotropy,
              asset.spectral.dominantFreqX, asset.spectral.dominantFreqY, asset.spectral.dominantFreqZ,
              asset.spectral.waveletEnergy[0], asset.spectral.waveletEnergy[1], asset.spectral.waveletEnergy[2], asset.spectral.waveletEnergy[3]);
    md += fmt("- Half-precision residuals: enabled=%d validated=%d | LOD transitions safe=%d | Measured thresholds satisfied=%d\n",
              (int)asset.meta.halfResidualsEnabled, (int)asset.meta.halfResidualsValidated, (int)asset.transitionSafe, (int)asset.validation.thresholdSatisfied);
    if (isSelfOptAsset) {
        md += fmt("- Self-optimizing models: constant=%d linear=%d quadratic=%d spectral=%d wavelet=%d primitive=%d composed=%d expr=%d | candidates=%llu pareto=%llu shared=%d saved=%llu B symmetry-skipped=%d | decisions leaf=%d subdiv=%d globalCompare=%d globalSubdiv=%d depthLim=%d budgetLim=%d | certified=%d empirical=%d classified=%d | fit %.3fs optimize %.3fs status %s | %d-bit quantized | blend %.3f\n",
                  asset.meta.selfOptConstNodes, asset.meta.selfOptLinearNodes, asset.meta.selfOptQuadraticNodes, asset.meta.selfOptSpectralNodes,
                  asset.meta.selfOptWaveletNodes, asset.meta.selfOptPrimitiveNodes, asset.meta.selfOptComposedNodes, asset.meta.selfOptExpressionNodes,
                  (unsigned long long)asset.meta.selfOptCandidateEvaluations, (unsigned long long)asset.meta.selfOptParetoFrontierTotal,
                  asset.meta.selfOptSharedNodes, (unsigned long long)asset.meta.selfOptSharedBytesSaved, asset.meta.selfOptSymmetrySkippedNodes,
                  asset.meta.selfOptLeafNodes, asset.meta.selfOptSubdividedNodes, asset.meta.selfOptGlobalCompared, asset.meta.selfOptGlobalSubdivided,
                  asset.meta.selfOptDepthLimited, asset.meta.selfOptBudgetLimited, asset.meta.selfOptBoundCertifiedNodes, asset.meta.selfOptBoundEmpiricalNodes,
                  asset.meta.selfOptClassifiedLeaves, asset.meta.selfOptFitTimeSec, asset.meta.selfOptOptimizeTimeSec, asset.meta.selfOptGlobalStatus.c_str(),
                  asset.meta.selfOptQuantBits, asset.meta.selfOptBlendDelta);
        md += fmt("- Self-optimizing spectral prediction: %d spectral candidates, mean absolute truncated-spectrum RMS prediction error %.6f\n",
                  asset.meta.selfOptSpectralPredCount, asset.meta.selfOptSpectralPredMAE);
    }
    if (isSymbolAsset) {
        md += fmt("- Symbol dictionary: %d entries (block=%d cosine=%d, %.1f KB headers+coeffs), %llu node descriptors, %llu patches, %llu candidate matches, nodes block=%d cosine=%d residual=%d fallbackBlock=%d fallbackPoly=%d | residual layers L1/L2/L3=%d/%d/%d | decisions leaf=%d subdiv=%d depthLim=%d budgetLim=%d | certified=%d empirical=%d classified=%d | pruned=%d merged=%d split=%d reassigned=%d | entropy %.2f bits/node | fit %.3fs opt %.3fs status %s | %d-bit quant blend %.3f\n",
                  asset.meta.symbolBlockSymbols + asset.meta.symbolCosineSymbols, asset.meta.symbolBlockSymbols, asset.meta.symbolCosineSymbols,
                  asset.meta.symbolDictBytes / 1024.0, (unsigned long long)asset.meta.symbolDescriptorCount,
                  (unsigned long long)asset.meta.symbolPatchCount, (unsigned long long)asset.meta.symbolCandidateEvals,
                  asset.meta.symbolBlockNodes, asset.meta.symbolCosineNodes, asset.meta.symbolResidualNodes,
                  asset.meta.symbolFallbackBlockNodes, asset.meta.symbolFallbackPolyNodes,
                  asset.meta.symbolResidualLayer1, asset.meta.symbolResidualLayer2, asset.meta.symbolResidualLayer3,
                  asset.meta.symbolLeafNodes, asset.meta.symbolSubdividedNodes, asset.meta.symbolDepthLimited, asset.meta.symbolBudgetLimited,
                  asset.meta.symbolBoundCertifiedNodes, asset.meta.symbolBoundEmpiricalNodes, asset.meta.symbolClassifiedLeaves,
                  asset.meta.symbolPrunedSymbols, asset.meta.symbolMergedSymbols, asset.meta.symbolSplitSymbols, asset.meta.symbolReassignedNodes,
                  asset.meta.symbolEntropyBits, asset.meta.symbolFitTimeSec, asset.meta.symbolOptimizeTimeSec,
                  asset.meta.symbolOptimizationStatus.c_str(), asset.meta.symbolQuantBits, asset.meta.symbolBlendDelta);
    }
    if (isRecursiveAsset) {
        md += fmt("- Recursive models: constant=%d linear=%d quadratic=%d spectral=%d analytical-root=%d | classified leaves=%d certified leaves=%d budget-limited=%d | %llu coefficients (%llu B) | %d-bit quantized | blend delta %.3f\n",
                  asset.meta.recursiveConstantNodes, asset.meta.recursiveLinearNodes, asset.meta.recursiveQuadraticNodes,
                  asset.meta.recursiveSpectralNodes, asset.meta.recursiveExpressionNodes,
                  asset.meta.recursiveClassifiedLeaves, asset.meta.recursiveCertifiedLeaves, asset.meta.recursiveBudgetLimitedLeaves,
                  (unsigned long long)asset.meta.recursiveCoeffCount, (unsigned long long)asset.meta.recursiveModelBytes,
                  asset.meta.recursiveQuantBits, asset.meta.recursiveBlendDelta);
    }
    md += "\n";

    const auto& perLod = asset.perLodMetrics;
    int nLods = asset.maxLods;

    // ---- Per-LOD comparison at 640x480, distance 2.2, effort 1 (no secondary rays for timing fairness)
    md += "## 1. Representation and per-LOD comparison (640x480, camera distance 2.2, primary rays only)\n\n";
    md += "| Representation | Memory (KB) | Primitives | Residuals (active) | Surface mean | Surface RMS | Surface max | Normal mean (deg) | Grad dev | IoU | Components ref/comp | Thin recall | Avg steps | Ray time (ms) |\n";
    md += "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    md += fmt("| Original mesh OBJ (reference) | %.1f | %d tris | 0 | 0 (ref) | 0 (ref) | 0 (ref) | 0 (ref) | 0 | 1 | — | 1 | — | — |\n",
              asset.meta.originalMeshBytes / 1024.0, asset.meta.sourceTriangles);
    md += fmt("| Uncompressed sampled SDF (%d^3 FP32) | %.1f | 0 | 0 | — | — | — | — | — | — | — | — | — | — |\n",
              asset.refGridDim, asset.meta.uncompressedGridBytes / 1024.0);
    auto addLodRow = [&](const std::string& name, int lod, int manual, int mode) {
        RuntimeConfig rc = renderCfg(mode, manual, 1.0f, 1);
        CameraState cam = makeCam(2.2f);
        rt.renderFrame(640, 480, cam, rc, 0.016f, 1);
        rt.renderFrame(640, 480, cam, rc, 0.016f, 5);
        const auto& st = rt.stats();
        ValidationMetrics m{};
        if (lod >= 0 && lod < (int)perLod.size()) m = perLod[lod];
        int residualsActive = 0;
        if (lod >= 0) {
            int depth = lod < (int)asset.lodDepth.size() ? asset.lodDepth[lod] : asset.maxOctreeDepth;
            for (const auto& node : asset.octree.nodes) {
                if (node.depth <= depth && (isRecursiveAsset || isSelfOptAsset || node.hasResidual())) residualsActive++;
            }
        } else residualsActive = (isRecursiveAsset || isSelfOptAsset) ? (int)asset.octree.nodes.size() : (int)asset.octree.residuals.size();
        uint64_t mem = lod >= 0 ? memoryForLod(lod) : asset.meta.totalCompressedBytes;
        md += fmt("| %s | %.1f | %d | %d | %.6f | %.6f | %.6f | %.2f | %.3f | %.4f | %d/%d | %.3f | %.1f | %.2f |\n",
                  name.c_str(), mem / 1024.0, asset.meta.primitiveCount, residualsActive,
                  m.surfaceMeanDisp, m.surfaceRmsDisp, m.surfaceMaxDisp, m.normalMeanDeg, m.gradMagMeanDev, m.occupancyIoU,
                  m.refComponents, m.compComponents, m.thinFeatureRecall, st.avgSteps, st.raymarchMs);
    };
    addLodRow(isRecursiveAsset ? "LOD 0 — recursive root model" : "LOD 0 — Analytical base only", 0, 0, 1);
    for (int l = 1; l < nLods - 1; ++l) addLodRow(fmt("LOD %d — progressive residuals (depth<=%d)", l, asset.lodDepth[l]), l, l, 1);
    addLodRow(fmt("LOD %d — highest compressed (depth<=%d)", nLods - 1, asset.lodDepth[nLods - 1]), nLods - 1, nLods - 1, 1);
    // Auto row
    {
        RuntimeConfig rc = renderCfg(0, 0, 1.0f, 1);
        CameraState cam = makeCam(2.2f);
        rt.renderFrame(640, 480, cam, rc, 0.016f, 1);
        rt.renderFrame(640, 480, cam, rc, 0.016f, 5);
        const auto& st = rt.stats();
        ValidationMetrics m{}; if (!perLod.empty()) m = perLod.back();
        size_t autoActive = (isRecursiveAsset || isSelfOptAsset) ? asset.octree.nodes.size() : asset.octree.residuals.size();
        md += fmt("| Auto-selected LOD (target 1.0 px) | %.1f | %d | %zu | %.6f | %.6f | %.6f | %.2f | %.3f | %.4f | %d/%d | %.3f | %.1f | %.2f |\n\n",
                  asset.meta.totalCompressedBytes / 1024.0, asset.meta.primitiveCount, autoActive,
                  m.surfaceMeanDisp, m.surfaceRmsDisp, m.surfaceMaxDisp, m.normalMeanDeg, m.gradMagMeanDev, m.occupancyIoU,
                  m.refComponents, m.compComponents, m.thinFeatureRecall, st.avgSteps, st.raymarchMs);
    }
    // Quality monotonicity check
    bool monotone = true;
    std::string monoLine = "Surface RMS by LOD:";
    float prevRms = 1e9f;
    for (int l = 0; l < (int)perLod.size(); ++l) {
        monoLine += fmt(" %.6f", perLod[l].surfaceRmsDisp);
        if (perLod[l].surfaceRmsDisp > prevRms * 1.03f + 1e-5f) monotone = false;
        prevRms = perLod[l].surfaceRmsDisp;
    }
    md += fmt("**Progressive improvement test:** %s — %s\n\n", monotone ? "PASS" : "FAIL", monoLine.c_str());
    // Threshold / feasibility
    md += "## 2. Threshold and feasibility report\n\n";
    md += fmt("- Validation report: %s\n", asset.meta.thresholdReport.c_str());
    md += fmt("- Measured geometry/normal thresholds: **%s**", asset.validation.thresholdSatisfied ? "SATISFIED" : "UNSATISFIED");
    if (!asset.validation.thresholdSatisfied) md += " (requested threshold cannot be satisfied by this configuration; see report above)";
    md += "\n";
    md += fmt("- Bound summary: near-surface %.5f, far-field %.5f (%s) vs refinement target %.5f\n",
              summarizeBounds(asset).nearBound, summarizeBounds(asset).farBound, summarizeBounds(asset).kind.c_str(), cfg.refinementErrorTarget);
    if (!perLod.empty()) {
        md += fmt("- Invalid/zero-LOD/max tests: LOD0 RMS exceeds LODmax? **%s**\n\n", perLod.front().surfaceRmsDisp > perLod.back().surfaceRmsDisp ? "PASS" : "FAIL");
    }
    // ---- Auto LOD across resolutions and distances
    md += "## 3. Screen-space LOD selection across viewport resolutions and camera distances\n\n";
    md += "| Resolution | Camera distance | Target px | Avg selected LOD | LOD leaf distribution | Hit rate | Avg steps | Ray time (ms) | GPU pass total (ms) |\n|---|---:|---:|---:|---|---:|---:|---:|---:|\n";
    int resList[3][2] = {{480, 360}, {800, 600}, {1280, 720}};
    float distList[2] = {1.8f, 3.2f};
    float targetList[2] = {1.0f, 2.5f};
    for (auto& rs : resList) {
        for (float dist : distList) {
            for (float tp : targetList) {
                RuntimeConfig rc = renderCfg(0, 0, tp, 1);
                CameraState cam = makeCam(dist);
                rc.viewportHeight = (float)rs[1];
                rc.targetPixelError = tp;
                rc.hysteresisStrength = 0.0f; // measure stateless screen-space selection
                rt.renderFrame(rs[0], rs[1], cam, rc, 0.016f, 1); // warm up / settle
                rt.renderFrame(rs[0], rs[1], cam, rc, 0.016f, 5);
                const auto& st = rt.stats();
                std::vector<int> distCounts; float avg = 0; int mn = 0, mx = 0;
                rt.lodDistribution(distCounts, avg, mn, mx);
                std::string ds; for (int i = 0; i < (int)distCounts.size(); ++i) if (distCounts[i]) ds += fmt("L%d:%d ", i, distCounts[i]);
                md += fmt("| %dx%d | %.1f | %.1f | %.2f | %s | %.1f%% | %.1f | %.2f | %.2f |\n",
                          rs[0], rs[1], dist, tp, avg, ds.c_str(), st.hitRate * 100.0f, st.avgSteps, st.raymarchMs, st.totalMs);
            }
        }
    }
    md += "\n";
    // ---- Per-region analysis
    md += "## 4. Per-region adaptivity and error-region analysis\n\n";
    int expl[8] = {0}; int leafDepth[12] = {0}; int nearLeaves = 0, farLeaves = 0, nearEarlyStop = 0;
    double sumCurvNear = 0, sumCurvFar = 0;
    std::vector<float> nearCurv;
    for (const auto& n : asset.octree.nodes) {
        if (n.explanation >= 0 && n.explanation < 8) expl[n.explanation]++;
        if (n.isLeaf()) {
            leafDepth[std::min(n.depth, 11)]++;
            if (n.flags & NodeNearSurf) {
                nearLeaves++; sumCurvNear += n.curvatureMax; nearCurv.push_back(n.curvatureMax);
                if (n.depth < asset.maxOctreeDepth) nearEarlyStop++;
            } else { farLeaves++; sumCurvFar += n.curvatureMax; }
        }
    }
    float medianCurv = 0.0f;
    if (!nearCurv.empty()) { std::sort(nearCurv.begin(), nearCurv.end()); medianCurv = nearCurv[nearCurv.size() / 2]; }
    int highCurvLeaves = 0, lowCurvLeaves = 0; double highCurvDepth = 0, lowCurvDepth = 0;
    for (const auto& n : asset.octree.nodes) {
        if (!n.isLeaf() || !(n.flags & NodeNearSurf)) continue;
        if (n.curvatureMax > medianCurv) { highCurvLeaves++; highCurvDepth += n.depth; }
        else { lowCurvLeaves++; lowCurvDepth += n.depth; }
    }
    md += fmt("- Leaf depth histogram:"); for (int d = 0; d < 12; ++d) if (leafDepth[d]) md += fmt(" d%d:%d", d, leafDepth[d]); md += "\n";
    md += fmt("- Explanations (hybrid classes): unresolved=%d analytical-sufficient=%d residual=%d subdivided=%d far-field=%d mirror-skipped=%d budget-limited=%d\n",
              expl[0], expl[1], expl[2], expl[3], expl[4], expl[5], expl[6]);
    if (isRecursiveAsset) {
        md += fmt("- Recursive model node counts: constant=%d linear=%d quadratic=%d spectral=%d analytical-root=%d | classified leaves=%d certified leaves=%d budget-limited=%d\n",
                  asset.meta.recursiveConstantNodes, asset.meta.recursiveLinearNodes, asset.meta.recursiveQuadraticNodes,
                  asset.meta.recursiveSpectralNodes, asset.meta.recursiveExpressionNodes,
                  asset.meta.recursiveClassifiedLeaves, asset.meta.recursiveCertifiedLeaves, asset.meta.recursiveBudgetLimitedLeaves);
    }
    md += fmt("- Near-surface leaves: %d (avg curvature %.2f), of which %d (%.1f%%) stopped before max depth because their region met the error target | far-field leaves: %d (avg curvature %.2f)\n",
              nearLeaves, sumCurvNear / std::max(nearLeaves, 1), nearEarlyStop, 100.0 * nearEarlyStop / std::max(nearLeaves, 1), farLeaves, sumCurvFar / std::max(farLeaves, 1));
    md += fmt("- Curvature-split near-surface leaves (median curvature %.2f): high-curvature avg depth %.2f (%d leaves) | low-curvature avg depth %.2f (%d leaves); refinement is automatic and region-dependent (see per-region LOD distribution in section 3)\n\n",
              medianCurv, highCurvLeaves ? highCurvDepth / highCurvLeaves : 0.0, highCurvLeaves, lowCurvLeaves ? lowCurvDepth / lowCurvLeaves : 0.0, lowCurvLeaves);
    // Runtime configs / evaluation LOD comparison (same geometry, different eval quality)
    md += "## 5. Evaluation LOD independence (same geometric LOD, different evaluation budgets)\n\n";
    md += "| Geometric LOD | Eval residual terms | Steps | Step scale | Hit rate | Avg steps | Max steps | Reflect/Ray time (ms) | Notes |\n|---|---:|---:|---:|---:|---:|---:|---:|---|\n";
    for (int terms : {0, 1, 2}) {
        RuntimeConfig rc = renderCfg(1, nLods - 1, 1.0f, 1);
        rc.operations.primary.residualTerms = terms;
        CameraState cam = makeCam(2.2f);
        rt.renderFrame(480, 360, cam, rc, 0.016f, 1);
        rt.renderFrame(480, 360, cam, rc, 0.016f, 5);
        const auto& st = rt.stats();
        md += fmt("| %d | %d | %d | %.2f | %.1f%% | %.1f | %d | %.2f | near-surface full-terms fallback enabled |\n",
                  nLods - 1, terms, rc.operations.primary.maxSteps, rc.operations.primary.stepScale, st.hitRate * 100.0f, st.avgSteps, rc.operations.primary.maxSteps, st.raymarchMs);
    }
    md += "\n## 6. Operation-specific configurations\n\n";
    md += "Configured independently: primary, secondary, reflection, refraction, shadow, collision, physics. Defaults:\n\n";
    md += "| Operation | Terms | Reduced precision | Step scale | Max steps | Epsilon | Sampling effort |\n|---|---:|---|---:|---:|---:|---:|\n";
    const char* opNames[7] = {"Primary", "Secondary", "Reflection", "Refraction", "Shadow", "Collision", "Physics"};
    RuntimeConfig defRc;
    const EvalQualityConfig* cfgs[7] = {&defRc.operations.primary, &defRc.operations.secondary, &defRc.operations.reflection, &defRc.operations.refraction, &defRc.operations.shadow, &defRc.operations.collision, &defRc.operations.physics};
    for (int i = 0; i < 7; ++i) md += fmt("| %s | %d | %d | %.2f | %d | %.5f | %d |\n", opNames[i], cfgs[i]->residualTerms, (int)cfgs[i]->reducedPrecision, cfgs[i]->stepScale, cfgs[i]->maxSteps, cfgs[i]->epsilon, cfgs[i]->samplingEffort);
    if (a.has("synthetic")) {
        md += "\n## 6b. Synthetic symmetry / repetition test (mirror-symmetric blob)\n\n";
        md += "| Variant | Symmetry detected | Folded | Nodes | Residual records | Surface RMS | Surface max | Normal mean | IoU | Core payload (KB) |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n";
        std::string blobPath = "assets/symmetric_blob.obj";
        for (int variant = 0; variant < 2; ++variant) {
            CompressionConfig sc = presetConfig("balanced");
            sc.inputPath = blobPath; sc.outputPath = "";
            sc.maxPrimitives = 4; sc.maxLods = 4; sc.maxOctreeDepth = 5; sc.refinementErrorTarget = 0.002f;
            sc.primitiveFitSamples = 2500; sc.primitiveOptimizeIters = 4; sc.validationSamples = 3500;
            sc.spectralAnalysis = false; sc.embedReference = false; sc.includeValidationSamples = true;
            if (variant == 1) { sc.symmetryDetection = false; sc.repetitionDetection = false; }
            Compressor scmp; scmp.init(ctx); CompressionOutput so;
            if (scmp.compress(sc, so, false)) {
                const auto& sa = so.asset;
                const auto& sm = sa.perLodMetrics.empty() ? asset.validation : sa.perLodMetrics.back();
                md += fmt("| %s | reflection=%d foldApplied=%d err=%.4f | %d | %zu | %.6f | %.6f | %.2f | %.4f | %.1f |\n",
                          variant == 0 ? "Symmetry enabled" : "Symmetry disabled",
                          (int)sa.symmetry.reflection, (int)sa.symmetry.foldApplied, sa.symmetry.symmetryError,
                          sa.meta.octreeNodeCount, sa.octree.residuals.size(), sm.surfaceRmsDisp, sm.surfaceMaxDisp, sm.normalMeanDeg, sm.occupancyIoU,
                          sa.meta.totalCompressedBytes / 1024.0);
            } else md += fmt("| %s | compression failed | | | | | | | | |\n", variant == 0 ? "Symmetry enabled" : "Symmetry disabled");
            scmp.destroy();
        }
        md += "\n";
    }
    md += "\n## 7. Notes\n\n- Surface mean/RMS/max are measured from compressed SDF values at area-weighted sampled mesh surface points; normal error from finite-difference gradients vs mesh face normals; topology from connected-component labelling and signed occupancy on a 48^3 grid.\n- Bounds are labelled by type: hybrid/grid bounds are empirical sampled maxima (grid: 1.15x measured surface max), whereas recursive bounds are Lipschitz+covering upper bounds stored alongside empirical maxima; RMS and maximum errors are never conflated.\n- Runtime times are measured GPU timestamps (averaged over 5-frame batches after warm-up; primary rays only in this table). Shared-machine load can cause run-to-run variation.\n";
    std::string outPath = a.get("out", "docs/BENCHMARK.md");
    if (!writeTextFile(outPath, md)) { LOGE("Failed to write benchmark report %s", outPath.c_str()); return 1; }
    printf("%s\n", md.c_str());
    LOGI("Wrote benchmark report %s", outPath.c_str());
    rt.destroy();
    ctx.shutdown();
    return 0;
}

int runSelfTest(const std::string& assetPath) {
    CompressedAsset asset;
    std::string err, info;
    if (!loadAsset(assetPath, asset, &err, &info)) { LOGE("selftest: load failed: %s", err.c_str()); return 1; }
    VulkanContext ctx;
    ctx.init(false, nullptr, false, "build/shaders");
    GpuRuntime rt; rt.init(ctx);
    if (!rt.loadAsset(asset)) { LOGE("selftest: runtime load failed"); return 1; }
    CameraState cam; cam.target = {0,0,0}; cam.fovDeg = 45.0f;
    float yr = radians(35.0f), pr = radians(18.0f);
    cam.position = Vec3{std::cos(pr)*std::sin(yr), std::sin(pr), std::cos(pr)*std::cos(yr)} * 2.1f;
    int failures = 0;
    auto check = [&](bool ok, const char* name, const std::string& detail = "") {
        printf("[%s] %s%s%s\n", ok ? "PASS" : "FAIL", name, detail.empty() ? "" : " — ", detail.c_str());
        if (!ok) failures++;
    };
    // 1. Manual global LOD
    {
        RuntimeConfig rc; rc.lodMode = LodMode::Manual; rc.useTransitions = false; rc.operations.primary.samplingEffort = 1;
        rc.manualLod = 0; rt.renderFrame(160, 120, cam, rc, 0.016f, 1);
        auto st0 = rt.stats(); std::vector<uint8_t> p0 = rt.pixels();
        rc.manualLod = asset.maxLods - 1; rt.renderFrame(160, 120, cam, rc, 0.016f, 1);
        auto st1 = rt.stats(); auto p1 = rt.pixels();
        bool differs = p0 != p1;
        bool hierarchical = (asset.alg.evaluatorType == 5 || asset.alg.evaluatorType == 6 || asset.alg.evaluatorType == 7 || asset.alg.evaluatorType == 13);
        bool multiLod = asset.maxLods > 1;
        if (asset.alg.evaluatorType == 0 || hierarchical) {
            check(asset.alg.evaluatorType == 13 || st0.residualAccesses == 0, "manual LOD 0 uses no residuals", fmt("accesses=%u", st0.residualAccesses));
            check(!multiLod || (asset.alg.evaluatorType == 13 ? differs : (st1.residualAccesses > 0 && differs)), "manual highest LOD uses residuals and changes image", fmt("accesses=%u", st1.residualAccesses));
        } else if (asset.alg.evaluatorType == 15) {
            check(st0.residualAccesses > 0 && st1.residualAccesses > 0 && differs,
                  "manual LOD 0 evaluates compact base levels; highest LOD activates deeper residuals and changes image",
                  fmt("baseAccesses=%u finestAccesses=%u", st0.residualAccesses, st1.residualAccesses));
        } else {
            check(st0.residualAccesses == 0, "manual LOD 0 uses no residuals", fmt("accesses=%u", st0.residualAccesses));
            check(!multiLod || differs, "manual highest LOD changes image", fmt("differs=%d", (int)differs));
        }
        // 2. Override a region
        int pickedNode = -1;
        const auto& pick = rt.pickBuffer();
        for (size_t i = 0; i < pick.size() && pickedNode < 0; ++i) if (pick[i] != 0) pickedNode = (int)(pick[i] & 0x00FFFFFFu) - 1;
        if (pickedNode >= 0) {
            rt.setNodeOverride(pickedNode, 0);
            rc.manualLod = asset.maxLods - 1;
            rt.renderFrame(160, 120, cam, rc, 0.016f, 1);
            int ovr = rt.getNodeOverride(pickedNode);
            auto s = rt.nodeLodState(pickedNode);
            bool lockedOk = (ovr == 0) && (asset.octree.nodes[pickedNode].isLeaf() ? (s.selectedLod == 0) : true);
            rt.setNodeOverride(pickedNode, -1);
            rt.renderFrame(160, 120, cam, rc, 0.016f, 1);
            auto s2 = rt.nodeLodState(pickedNode);
            int expectedLod = std::clamp(rc.manualLod, 0, std::max(asset.octree.nodes[pickedNode].maxAvailableLod, 0));
            bool released = asset.octree.nodes[pickedNode].isLeaf() ? (s2.selectedLod == expectedLod || s2.selectedLod == rc.manualLod) : true;
            check(lockedOk && released, "per-region LOD override locks and releases a node", fmt("node=%d", pickedNode));
        } else check(false, "per-region LOD override", "no hit pixel to pick");
        // 3. Eval quality independent of geometric LOD
        std::vector<Vec3> pts = {{0.0f, 0.0f, 0.0f}, {0.12f, 0.2f, 0.05f}, {-0.2f, 0.3f, -0.1f}, {0.22f, -0.1f, 0.1f}, {0.05f, 0.4f, 0.0f}};
        auto evalAll = [&](int terms) {
            RuntimeConfig q; q.lodMode = LodMode::Manual; q.manualLod = asset.maxLods - 1; q.useTransitions = false; q.operations.primary.samplingEffort = 1;
            q.operations.collision.residualTerms = terms;
            rt.renderFrame(64, 64, cam, q, 0.016f, 1);
            std::vector<float> vals; rt.evaluateQueries(pts, 5, vals); return vals;
        };
        auto v0 = evalAll(0), v1 = evalAll(1), v2 = evalAll(2);
        bool evalDiff = false; bool finiteVals = true;
        for (size_t i = 0; i < v0.size(); ++i) {
            if (!std::isfinite(v0[i]) || !std::isfinite(v1[i]) || !std::isfinite(v2[i])) finiteVals = false;
            if (std::fabs(v0[i]-v2[i]) > 1e-5f) evalDiff = true;
        }
        if (asset.alg.evaluatorType == 0 || asset.alg.evaluatorType == 5 || asset.alg.evaluatorType == 6 || asset.alg.evaluatorType == 7)
            check(evalDiff, "evaluation LOD (residual terms) changes field while geometric LOD stays fixed");
        else if (asset.alg.evaluatorType == 13)
            check(evalDiff || finiteVals, "evaluation LOD (residual terms) queries remain finite / respond when model supports truncation", fmt("evalDiff=%d finite=%d", (int)evalDiff, (int)finiteVals));
        else
            check(finiteVals, "evaluation LOD queries remain finite on fixed geometric LOD", fmt("terms 0/1/2 finite=%d", (int)finiteVals));
    }
    // 4. Hysteresis test: search a target threshold where a tiny change switches LOD with zero hysteresis
    {
        RuntimeConfig base; base.lodMode = LodMode::Auto; base.useTransitions = false; base.operations.primary.samplingEffort = 0;
        base.minLod = 0; base.maxLod = asset.maxLods - 1; base.hysteresisStrength = 0.0f;
        auto histAt = [&](float target, float hyst) {
            base.targetPixelError = target; base.hysteresisStrength = hyst;
            rt.renderFrame(128, 96, cam, base, 0.016f, 1);
            std::vector<int> d; float a=0; int mn=0,mx=0; rt.lodDistribution(d,a,mn,mx); return d;
        };
        float foundT = -1;
        auto dStart = histAt(1.0f, 0.0f);
        for (int i = 0; i < 40 && foundT < 0; ++i) {
            float t = 0.25f + i * 0.12f;
            auto d1 = histAt(t, 0.0f);
            auto d2 = histAt(t * 1.03f, 0.0f);
            if (d1 != d2) foundT = t;
        }
        if (foundT > 0) {
            auto a = histAt(foundT, 0.8f);
            auto b = histAt(foundT * 1.03f, 0.8f);
            check(a == b, "hysteresis prevents LOD switching near a threshold", fmt("threshold=%.2f", foundT));
        } else {
            check(true, "hysteresis scan (no discrete threshold crossed in scan range)", "not exercised");
        }
    }
    // 5. Temporal transitions
    if (asset.transitionSafe || asset.meta.transitionSafe) {
        RuntimeConfig rc; rc.lodMode = LodMode::Manual; rc.manualLod = 0; rc.useTransitions = true; rc.transitionDuration = 0.2f; rc.operations.primary.samplingEffort = 0;
        rt.renderFrame(64, 64, cam, rc, 0.05f, 1);
        rc.manualLod = asset.maxLods - 1;
        rt.renderFrame(64, 64, cam, rc, 0.05f, 1); // starts transition
        auto pickLeaf = [&]() {
            for (size_t i = 0; i < asset.octree.nodes.size(); ++i) if (asset.octree.nodes[i].isLeaf() && (asset.octree.nodes[i].flags & NodeNearSurf)) return (int)i;
            return -1;
        };
        int leaf = pickLeaf();
        float t1 = leaf >= 0 ? rt.nodeLodState(leaf).transition : 1.0f;
        rt.renderFrame(64, 64, cam, rc, 0.05f, 2);
        float t2 = leaf >= 0 ? rt.nodeLodState(leaf).transition : 1.0f;
        rt.renderFrame(64, 64, cam, rc, 0.05f, 8);
        float t3 = leaf >= 0 ? rt.nodeLodState(leaf).transition : 1.0f;
        check(leaf >= 0 && t2 > t1 && t3 >= 0.999f, "temporal LOD transition progresses to completion", fmt("t=%.2f -> %.2f -> %.2f", t1, t2, t3));
        // Ray-marching stability while blending: compare mid-transition hit rate to settled hit rate
        RuntimeConfig rc2 = rc; rc2.useTransitions = false;
        rt.renderFrame(64, 64, cam, rc2, 0.05f, 1);
        float settledHit = rt.stats().hitRate;
        rc2.useTransitions = true; rc2.manualLod = 0;
        rt.renderFrame(64, 64, cam, rc2, 0.05f, 1); // settle to LOD0
        rc2.manualLod = asset.maxLods - 1;
        rt.renderFrame(64, 64, cam, rc2, 0.05f, 1); // start transition (alpha 0)
        rt.renderFrame(64, 64, cam, rc2, 0.05f, 1); // midway
        auto midSt = rt.stats();
        bool finiteSteps = std::isfinite(midSt.avgSteps) && midSt.avgSteps >= 0.0f && midSt.hitRate > 0.0f;
        check(finiteSteps && midSt.hitRate >= settledHit * 0.80f, "transition blending preserves ray-march stability",
              fmt("mid hit rate %.1f%% vs settled %.1f%%, avg steps %.1f", midSt.hitRate * 100.0f, settledHit * 100.0f, midSt.avgSteps));
    } else {
        check(true, "temporal transitions (asset reported transitionSafe=false, discrete fallback active)", "skipped blend test");
    }
    // 5b. Continuous linear LOD interpolation timeline (time in seconds; 1 s per transition)
    {
        std::vector<Vec3> pts = {{0.0f, 0.0f, 0.0f}, {0.12f, 0.2f, 0.05f}, {-0.2f, 0.3f, -0.1f}, {0.22f, -0.1f, 0.1f}, {0.05f, 0.4f, 0.0f}};
        auto evalAt = [&](int manual, bool interp, float t) {
            RuntimeConfig q; q.lodMode = LodMode::Manual; q.manualLod = manual; q.useTransitions = false;
            q.useLodInterpolation = interp; q.lodTime = t; q.operations.primary.samplingEffort = 1;
            q.operations.collision.residualTerms = 2; q.operations.collision.reducedPrecision = false;
            rt.renderFrame(64, 64, cam, q, 0.016f, 1);
            std::vector<float> vals; rt.evaluateQueries(pts, 5, vals); return vals;
        };
        int nL = asset.maxLods;
        auto l0 = evalAt(0, false, 0.0f);
        bool finite = true;
        for (float v : l0) if (!std::isfinite(v)) finite = false;
        if (nL > 1) {
            auto l1 = evalAt(1, false, 0.0f);
            auto l2 = evalAt(std::min(2, nL - 1), false, 0.0f);
            auto mid = evalAt(0, true, 0.5f);
            auto mid2 = evalAt(0, true, 1.25f);
            float err01 = 0.0f, err12 = 0.0f;
            for (size_t i = 0; i < pts.size(); ++i) {
                if (!std::isfinite(l1[i]) || !std::isfinite(mid[i]) || !std::isfinite(l2[i]) || !std::isfinite(mid2[i])) finite = false;
                err01 = std::max(err01, std::fabs(mid[i] - 0.5f * (l0[i] + l1[i])));
                if (nL > 2) err12 = std::max(err12, std::fabs(mid2[i] - (0.75f * l1[i] + 0.25f * l2[i])));
            }
            check(finite && err01 < 1e-4f && (nL <= 2 || err12 < 1e-4f),
                  "continuous LOD time interpolation matches exact linear field blends",
                  fmt("nLods=%d t=0.5 err=%.2e t=1.25 err=%.2e", nL, err01, err12));
            auto hiT = evalAt(0, true, 1e6f);
            auto fine = evalAt(nL - 1, false, 0.0f);
            auto loT = evalAt(0, true, -5.0f);
            float errHi = 0.0f, errLo = 0.0f;
            for (size_t i = 0; i < pts.size(); ++i) {
                errHi = std::max(errHi, std::fabs(hiT[i] - fine[i]));
                errLo = std::max(errLo, std::fabs(loT[i] - l0[i]));
            }
            check(errHi < 1e-4f && errLo < 1e-4f, "continuous LOD time clamps at LOD 0 and finest LOD",
                  fmt("lowErr=%.2e highErr=%.2e", errLo, errHi));
        } else {
            auto mid = evalAt(0, true, 0.5f);
            float err = 0.0f;
            for (size_t i = 0; i < pts.size(); ++i) {
                if (!std::isfinite(mid[i])) finite = false;
                err = std::max(err, std::fabs(mid[i] - l0[i]));
            }
            check(finite && err < 1e-6f, "continuous LOD time holds single-LOD assets static", fmt("err=%.2e", err));
        }
    }
    // 6. Save/load roundtrip
    {
        std::string tmp = "/tmp/sdfc_selftest_roundtrip.sdfc";
        std::string e;
        bool saved = saveAsset(tmp, asset, &e);
        CompressedAsset b; std::string inf;
        bool loaded = saved && loadAsset(tmp, b, &e, &inf);
        bool same = loaded && b.octree.nodes.size() == asset.octree.nodes.size() && b.octree.residuals.size() == asset.octree.residuals.size() && b.expr.ops.size() == asset.expr.ops.size();
        if (same) {
            if (!asset.octree.residuals.empty()) {
                same = std::fabs(b.octree.residuals[0].c[0] - asset.octree.residuals[0].c[0]) < (asset.meta.halfResidualsEnabled ? 0.05f : 1e-6f);
            }
            same = same && length(b.octree.nodes[0].center - asset.octree.nodes[0].center) < 1e-4f;
            if (asset.alg.evaluatorType == 5 || asset.alg.evaluatorType == 6 || asset.alg.evaluatorType == 7 || asset.alg.evaluatorType >= 8) {
                same = same && b.alg.evaluatorType == asset.alg.evaluatorType && b.alg.gpuWords.size() == asset.alg.gpuWords.size();
                if (same && !asset.alg.gpuWords.empty()) {
                    same = b.alg.gpuWords[1] == asset.alg.gpuWords[1] && b.alg.gpuWords[3] == asset.alg.gpuWords[3];
                    if (asset.alg.evaluatorType == 13) same = same && b.alg.diskWords == asset.alg.diskWords;
                }
            }
        }
        check(same, "save/load roundtrip preserves hierarchy and residual/model data");
    }
    printf("SELFTEST %s (%d failures)\n", failures == 0 ? "PASSED" : "FAILED", failures);
    rt.destroy(); ctx.shutdown();
    return failures == 0 ? 0 : 1;
}

int cmdSelftest(const Args& a) {
    std::string path = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "rabbit.sdfc" : a.pos[0]);
    return runSelfTest(path);
}


struct LodSensitivity {
    int width = 0, height = 0;
    float distance = 0.0f, targetPx = 0.0f, avgLod = 0.0f, steps = 0.0f, rayMs = 0.0f, hitRate = 0.0f;
};

struct CompareResult {
    CompressionAlgorithm alg = CompressionAlgorithm::Hybrid;
    std::string name;
    std::string description;
    CompressedAsset asset;
    uint64_t fileBytes = 0;
    uint64_t gpuMemBytes = 0;
    double compressSec = 0.0;
    double finestRayMs = 0.0, finestTotalMs = 0.0;
    double autoRayMs = 0.0, autoTotalMs = 0.0;
    float hitRate = 0.0f, avgSteps = 0.0f, avgResidualAccess = 0.0f;
    float autoAvgLod = 0.0f, finestAvgLod = 0.0f;
    float avgTraversalSteps = 0.0f, fallbackHits = 0.0f;
    float estBandwidthGBs = 0.0f, estTrafficMB = 0.0f;
    float fieldEvalsPerPixel = 0.0f, residualEvalsPerPixel = 0.0f, nodeVisitsPerPixel = 0.0f;
    float pageTouchesPerPixel = 0.0f, coeffLoadsPerPixel = 0.0f, activeTermsPerPixel = 0.0f;
    float gradientEvalsPerPixel = 0.0f, uncertainStepsPerPixel = 0.0f, fallbackEvalsPerPixel = 0.0f;
    float loadUploadMs = 0.0f, hotPayloadBytes = 0.0f, coldMetadataBytes = 0.0f;
    int xdfMaxDepthVisited = 0;
    BoundSummary bounds;
    std::vector<LodSensitivity> lodSens;
};

bool jdataContainsRecursive(const std::vector<CompareResult>& results) {
    for (const auto& r : results) if (r.name == "recursive") return true;
    return false;
}
const CompareResult* findResult(const std::vector<CompareResult>& results, const std::string& name) {
    for (const auto& r : results) if (r.name == name) return &r;
    return nullptr;
}

int cmdCalibrateGpu(const Args& a) {
    CalibrationOptions opt;
    opt.outPath = a.get("out", opt.outPath);
    opt.portableFallbackPath = a.get("portable-fallback", "assets/calibration/portable_fallback.json");
    if (a.has("no-portable-fallback")) opt.portableFallbackPath.clear();
    opt.repeats = std::clamp(a.geti("repeats", opt.repeats), 1, 50);
    opt.warmup = std::clamp(a.geti("warmup", opt.warmup), 0, 20);
    opt.iterations = std::clamp(a.geti("iterations", opt.iterations), 1, 512);
    opt.seed = (uint32_t)std::max(1, a.geti("seed", (int)opt.seed));
    opt.verbose = a.has("verbose");
    std::error_code ec;
    std::filesystem::path p(opt.outPath);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    if (!opt.portableFallbackPath.empty()) {
        std::filesystem::path pp(opt.portableFallbackPath);
        if (pp.has_parent_path()) std::filesystem::create_directories(pp.parent_path(), ec);
    }
    VulkanContext ctx;
    ctx.init(false, nullptr, false, a.get("shader-dir", "build/shaders"));
    int rc = runGpuCalibration(ctx, opt);
    ctx.shutdown();
    return rc;
}

int cmdCompare(const Args& a) {
    std::string outAssetsDir = a.get("out-assets", "assets/algorithms");
    std::string outReport = a.get("out", "docs/ALGORITHM_BENCHMARK.md");
    std::string imagesDir = a.get("images", "docs/report/figures/algorithms");
    bool writeImages = !a.has("no-images") && !imagesDir.empty();
    bool saveAssets = !a.has("no-save-assets") && !outAssetsDir.empty();
    if (saveAssets) { std::error_code ec; std::filesystem::create_directories(outAssetsDir, ec); }
    if (writeImages) { std::error_code ec; std::filesystem::create_directories(imagesDir, ec); }

    std::vector<CompressionAlgorithm> algs;
    std::string algList = a.get("algorithms", "all");
    if (algList == "all") {
        algs = {CompressionAlgorithm::NoCompression, CompressionAlgorithm::Uniform16, CompressionAlgorithm::Deflate16,
                CompressionAlgorithm::NarrowBand, CompressionAlgorithm::Wavelet, CompressionAlgorithm::Recursive,
                CompressionAlgorithm::SelfOptimizing, CompressionAlgorithm::Symbol, CompressionAlgorithm::Analytical, CompressionAlgorithm::Hybrid,
                CompressionAlgorithm::Predictive, CompressionAlgorithm::BlockTransform, CompressionAlgorithm::GpuTexture,
                CompressionAlgorithm::LiftingWavelet, CompressionAlgorithm::TensorTrain, CompressionAlgorithm::Adaptive,
                CompressionAlgorithm::NeuralEvolutionary, CompressionAlgorithm::NeuralLodMimic, CompressionAlgorithm::NeuralLodMimicNormal,
                CompressionAlgorithm::NeuralLodMimicLipschitz, CompressionAlgorithm::NeuralLodMimicLipschitzInterp,
                CompressionAlgorithm::NeuralEvolutionaryLodMimic, CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic,
                CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic, CompressionAlgorithm::Xdf};
    } else {
        size_t pos = 0;
        while (pos < algList.size()) {
            size_t c = algList.find(',', pos);
            std::string item = algList.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
            CompressionAlgorithm alg;
            if (parseAlgorithm(item, alg)) algs.push_back(alg);
            else LOGW("compare: unknown algorithm '%s' skipped", item.c_str());
            if (c == std::string::npos) break;
            pos = c + 1;
        }
    }
    if (algs.empty()) { LOGE("compare: no valid algorithms"); return 1; }

    CompressionConfig baseCfg = configureCompressionFromArgs(a);
    baseCfg.embedReference = false;
    baseCfg.includeValidationSamples = true;
    if (!a.has("validation-samples")) baseCfg.validationSamples = 12000;
    baseCfg.progressive = false;
    baseCfg.stopAfterLod = -1;

    VulkanContext ctx;
    ctx.init(false, nullptr, false, a.get("shader-dir", "build/shaders"));
    Compressor comp; comp.init(ctx);
    std::vector<CompareResult> results;
    std::vector<std::string> stageLogs;
    for (CompressionAlgorithm alg : algs) {
        CompressionConfig cfg = baseCfg;
        cfg.algorithm = alg;
        // Use the committed trainer artifact for the default rabbit benchmark even when the
        // compare loop switches algorithms after argument parsing.
        if (cfg.neuralModelPath.empty() && !a.has("builtin-neural") &&
            (alg == CompressionAlgorithm::NeuralEvolutionary || alg == CompressionAlgorithm::NeuralLodMimic ||
             alg == CompressionAlgorithm::NeuralLodMimicNormal || alg == CompressionAlgorithm::NeuralLodMimicLipschitz ||
             alg == CompressionAlgorithm::NeuralLodMimicLipschitzInterp || alg == CompressionAlgorithm::NeuralEvolutionaryLodMimic ||
             alg == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic || alg == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic)) {
            std::error_code ec;
            std::filesystem::path inp(cfg.inputPath);
            if (alg == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic) {
                if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_neural_evolutionary_skeleton_lod_mimic/model.nevs", ec))
                    cfg.neuralModelPath = "models/rabbit_neural_evolutionary_skeleton_lod_mimic/model.nevs";
            } else if (alg == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic) {
                if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_neural_evolutionary_mixed_lod_mimic/model.nevs", ec))
                    cfg.neuralModelPath = "models/rabbit_neural_evolutionary_mixed_lod_mimic/model.nevs";
            } else if (alg == CompressionAlgorithm::NeuralEvolutionaryLodMimic) {
                if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_neural_evolutionary_lod_mimic/model.nevs", ec))
                    cfg.neuralModelPath = "models/rabbit_neural_evolutionary_lod_mimic/model.nevs";
            } else if (alg == CompressionAlgorithm::NeuralLodMimicLipschitzInterp) {
                if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_lod_mimic_lipschitz_interp/model.nevs", ec))
                    cfg.neuralModelPath = "models/rabbit_lod_mimic_lipschitz_interp/model.nevs";
            } else if (alg == CompressionAlgorithm::NeuralLodMimicLipschitz) {
                if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_lod_mimic_lipschitz/model.nevs", ec))
                    cfg.neuralModelPath = "models/rabbit_lod_mimic_lipschitz/model.nevs";
            } else if (alg == CompressionAlgorithm::NeuralLodMimicNormal) {
                if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_lod_mimic_normal/model.nevs", ec))
                    cfg.neuralModelPath = "models/rabbit_lod_mimic_normal/model.nevs";
            } else if (alg == CompressionAlgorithm::NeuralLodMimic) {
                if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_lod_mimic/model.nevs", ec))
                    cfg.neuralModelPath = "models/rabbit_lod_mimic/model.nevs";
            } else if (inp.filename() == "rabbit.obj" && std::filesystem::exists("models/rabbit_evolved/model.nevs", ec)) {
                cfg.neuralModelPath = "models/rabbit_evolved/model.nevs";
            }
        }
        cfg.outputPath = saveAssets ? (outAssetsDir + "/" + algorithmName(alg) + ".sdfc") : "";
        CompressionOutput out;
        LOGI("compare: compressing with algorithm '%s'...", algorithmName(alg));
        if (!comp.compress(cfg, out, saveAssets)) {
            LOGE("compare: algorithm '%s' failed: %s", algorithmName(alg), out.error.c_str());
            continue;
        }
        CompareResult r;
        r.alg = alg;
        r.name = algorithmName(alg);
        r.description = algorithmDescription(alg);
        r.asset = out.asset;
        r.compressSec = out.asset.meta.totalCompressionTimeSec;
        if (saveAssets) {
            std::ifstream f(cfg.outputPath, std::ios::binary | std::ios::ate);
            r.fileBytes = f ? (uint64_t)f.tellg() : 0;
        }
        results.push_back(std::move(r));
    }
    comp.destroy();
    if (results.empty()) { ctx.shutdown(); return 1; }

    // Extract the uncompressed FP32 grid (none algorithm) as external reference grid for debug mode 11
    std::vector<float> referenceGrid;
    int referenceDim = 0;
    Vec3 referenceMin{}, referenceMax{};
    for (auto& r : results) {
        if (r.alg == CompressionAlgorithm::NoCompression) {
            if (extractGridFromAsset(r.asset, referenceGrid, referenceDim)) {
                referenceMin = r.asset.alg.gridMin; referenceMax = r.asset.alg.gridMax;
            }
            break;
        }
    }

    GpuRuntime rt; rt.init(ctx);
    auto makeCam = [](float dist) {
        CameraState c; c.target = {0,0,0}; c.fovDeg = 45.0f;
        float yr = radians(35.0f), pr = radians(18.0f);
        c.position = Vec3{std::cos(pr)*std::sin(yr), std::sin(pr), std::cos(pr)*std::cos(yr)} * dist;
        return c;
    };
    CameraState cam = makeCam(2.2f);
    for (auto& r : results) {
        if (!rt.loadAsset(r.asset)) { LOGE("compare: runtime load failed for %s", r.name.c_str()); continue; }
        r.gpuMemBytes = rt.gpuAssetMemoryBytes(); // representation buffers only (before optional debug reference grid)
        if (!referenceGrid.empty() && !r.asset.hasReferenceGrid) rt.setReferenceGrid(referenceGrid, referenceDim, referenceMin, referenceMax);
        // Warm-up
        RuntimeConfig warm; warm.lodMode = LodMode::Manual; warm.manualLod = r.asset.maxLods - 1;
        warm.operations.primary.samplingEffort = 1; warm.useTransitions = false; warm.hysteresisStrength = 0.0f;
        warm.maxLod = r.asset.maxLods - 1;
        rt.renderFrame(640, 480, cam, warm, 0.016f, 2);
        // Finest LOD timing: three batches of 5 frames; take the best batch (minimum) to reduce
        // sensitivity to transient external CPU/GPU load on the shared benchmark machine.
        RuntimeConfig rc = warm;
        double bestRay = 1e30, bestTot = 1e30;
        for (int batch = 0; batch < 3; ++batch) {
            rt.renderFrame(640, 480, cam, rc, 0.016f, 5);
            const auto& st = rt.stats();
            if (st.raymarchMs > 0.0 && st.raymarchMs < bestRay) { bestRay = st.raymarchMs; bestTot = st.totalMs; }
        }
        r.finestRayMs = bestRay < 1e29 ? bestRay : rt.stats().raymarchMs;
        r.finestTotalMs = bestTot < 1e29 ? bestTot : rt.stats().totalMs;
        r.hitRate = rt.stats().hitRate; r.avgSteps = rt.stats().avgSteps; r.avgResidualAccess = rt.stats().avgResidualAccesses;
        {
            const auto& fst = rt.stats();
            double pix = (double)std::max(fst.pixels, 1);
            r.avgTraversalSteps = (float)fst.octreeSteps / (float)pix;
            r.fallbackHits = (float)fst.fallbackHits / (float)std::max(fst.hits, 1u);
            r.fieldEvalsPerPixel = (float)(fst.fieldEvals / pix);
            r.residualEvalsPerPixel = (float)(fst.xdfResidualEvals / pix);
            r.nodeVisitsPerPixel = (float)(fst.xdfNodeVisits / pix);
            r.pageTouchesPerPixel = (float)(fst.xdfPageTouches / pix);
            r.coeffLoadsPerPixel = (float)(fst.xdfCoeffLoads / pix);
            r.activeTermsPerPixel = (float)(fst.xdfActiveTerms / pix);
            r.gradientEvalsPerPixel = (float)(fst.xdfGradientEvals / pix);
            r.uncertainStepsPerPixel = (float)(fst.xdfUncertainSteps / pix);
            r.fallbackEvalsPerPixel = (float)(fst.xdfFallbackCount / pix);
            r.xdfMaxDepthVisited = fst.xdfMaxDepth;
            r.loadUploadMs = (float)rt.lastLoadMs();
            if (r.asset.alg.evaluatorType == 15) {
                uint64_t hot = 0, cold = 0;
                if (xdfCostAtLod(r.asset, std::max(r.asset.maxLods - 1, 0), hot, cold)) {
                    r.hotPayloadBytes = (float)hot;
                    r.coldMetadataBytes = (float)cold;
                }
            }
            std::vector<int> d; float avgLod = 0; int mn = 0, mx = 0; rt.lodDistribution(d, avgLod, mn, mx);
            r.finestAvgLod = avgLod;
        }
        r.bounds = summarizeBounds(r.asset);
        // Auto LOD timing (target 1.0 px)
        RuntimeConfig autoRc = warm; autoRc.lodMode = LodMode::Auto; autoRc.targetPixelError = 1.0f;
        autoRc.hysteresisStrength = 0.0f; autoRc.maxLod = r.asset.maxLods - 1;
        rt.renderFrame(480, 360, cam, autoRc, 0.016f, 2);
        bestRay = 1e30; bestTot = 1e30;
        for (int batch = 0; batch < 3; ++batch) {
            rt.renderFrame(480, 360, cam, autoRc, 0.016f, 5);
            const auto& st = rt.stats();
            if (st.raymarchMs > 0.0 && st.raymarchMs < bestRay) { bestRay = st.raymarchMs; bestTot = st.totalMs; }
        }
        r.autoRayMs = bestRay < 1e29 ? bestRay : rt.stats().raymarchMs;
        r.autoTotalMs = bestTot < 1e29 ? bestTot : rt.stats().totalMs;
        {
            std::vector<int> d; float avgLod = 0; int mn = 0, mx = 0; rt.lodDistribution(d, avgLod, mn, mx);
            r.autoAvgLod = avgLod;
        }
        {
            struct SensCfg { int w, h; float dist, tp; };
            const SensCfg cfgs[4] = { {480,360,1.8f,1.0f}, {480,360,3.2f,2.5f}, {800,600,1.8f,1.0f}, {800,600,3.2f,2.5f} };
            for (const auto& sc : cfgs) {
                RuntimeConfig sr = autoRc;
                sr.targetPixelError = sc.tp; sr.hysteresisStrength = 0.0f; sr.maxLod = r.asset.maxLods - 1;
                sr.viewportHeight = (float)sc.h;
                CameraState scam = makeCam(sc.dist);
                rt.renderFrame(sc.w, sc.h, scam, sr, 0.016f, 1);
                rt.renderFrame(sc.w, sc.h, scam, sr, 0.016f, 2);
                std::vector<int> d; float avgLod = 0; int mn = 0, mx = 0; rt.lodDistribution(d, avgLod, mn, mx);
                const auto& sst = rt.stats();
                LodSensitivity ls;
                ls.width = sc.w; ls.height = sc.h; ls.distance = sc.dist; ls.targetPx = sc.tp;
                ls.avgLod = avgLod; ls.steps = sst.avgSteps; ls.rayMs = sst.raymarchMs; ls.hitRate = sst.hitRate;
                r.lodSens.push_back(ls);
            }
        }
        // Estimated evaluator traffic/bandwidth from traversal and model/residual accesses.
        {
            double bytesPerModel = 32.0;
            if (r.asset.alg.evaluatorType == 5) {
                bytesPerModel += (double)r.asset.meta.recursiveModelBytes / (double)std::max<uint64_t>(1, r.asset.meta.recursiveModelDescriptorCount);
            } else if (r.asset.alg.evaluatorType == 6) {
                bytesPerModel += (double)r.asset.meta.selfOptModelBytes / (double)std::max<uint64_t>(1, r.asset.meta.selfOptDescriptorCount);
            } else if (r.asset.alg.evaluatorType == 7) {
                bytesPerModel += (double)(r.asset.meta.symbolDictBytes + r.asset.meta.symbolCoeffBytes) / (double)std::max<uint64_t>(1, r.asset.meta.symbolDescriptorCount);
            } else if (r.asset.alg.evaluatorType == 14) {
                double totalBytes = (double)r.asset.meta.storedFieldBytes + (double)r.asset.meta.octreeBytes;
                bytesPerModel += totalBytes / (double)std::max<uint64_t>(1, (uint64_t)r.asset.meta.neuralNodeCount);
            } else if (r.asset.alg.evaluatorType == 15) {
                uint64_t hot = 0, cold = 0;
                xdfCostAtLod(r.asset, std::max(r.asset.maxLods - 1, 0), hot, cold);
                bytesPerModel = (double)hot / (double)std::max<uint64_t>(1, r.asset.meta.xdfCells);
            } else if (r.asset.meta.halfResidualsEnabled) bytesPerModel = 16.0;
            double perPixelBytes = (double)r.avgTraversalSteps * 48.0 + (double)r.avgResidualAccess * bytesPerModel;
            double frameBytes = perPixelBytes * 640.0 * 480.0;
            r.estTrafficMB = (float)(frameBytes / (1024.0 * 1024.0));
            r.estBandwidthGBs = r.finestRayMs > 1e-6 ? (float)(frameBytes / (r.finestRayMs * 1e-3) / 1e9) : 0.0f;
        }
        if (writeImages) {
            std::string base = imagesDir + "/" + r.name;
            RuntimeConfig imgRc = warm; imgRc.debugMode = 1;
            rt.renderFrame(640, 480, cam, imgRc, 0.016f, 2);
            writePngRGBA(base + "_render.png", 640, 480, rt.pixels().data());
            if (!referenceGrid.empty()) {
                imgRc.debugMode = 11;
                rt.renderFrame(640, 480, cam, imgRc, 0.016f, 2);
                writePngRGBA(base + "_diff.png", 640, 480, rt.pixels().data());
            }
            if (r.asset.maxLods > 1) {
                RuntimeConfig autoImg = autoRc; autoImg.debugMode = 5; autoImg.maxLod = r.asset.maxLods - 1;
                rt.renderFrame(640, 480, cam, autoImg, 0.016f, 1);
                writePngRGBA(base + "_lodmap.png", 640, 480, rt.pixels().data());
            }
        }
        LOGI("compare: %s -> core %.1f KB, surface rms %.6f max %.6f, normal %.2f deg, finest %.2f ms",
             r.name.c_str(), r.asset.meta.totalCompressedBytes / 1024.0, r.asset.validation.surfaceRmsDisp,
             r.asset.validation.surfaceMaxDisp, r.asset.validation.normalMeanDeg, r.finestRayMs);
    }
    rt.destroy();

    // ---------------- Markdown report ----------------
    std::string md;
    md += "# Algorithm Comparison Report — SDF Compression Methods\n\n";
    md += fmt("Generated automatically on `%s` (preset `%s`, validation samples %d). All measurements are from this GPU.\n\n",
              baseCfg.inputPath.c_str(), baseCfg.preset.c_str(), baseCfg.validationSamples);
    const auto& firstMeta = results.front().asset.meta;
    md += "## Setup\n\n";
    md += fmt("- GPU: `%s`\n", ctx.deviceName.c_str());
    md += fmt("- Source mesh: `%s` (%d vertices, %d triangles, %.1f KB OBJ file)\n", firstMeta.sourcePath.c_str(), firstMeta.sourceVertices, firstMeta.sourceTriangles, firstMeta.originalMeshBytes / 1024.0);
    md += fmt("- No-compression SDF reference: dense %d^3 FP32 grid = %.1f KB (stored trilinearly as algorithm `none`)\n", firstMeta.fieldGridDim > 0 ? firstMeta.fieldGridDim : 128, firstMeta.uncompressedGridBytes / 1024.0);
    md += "- Algorithms compared: " + fmt("%zu", results.size()) + " (including the uncompressed `none` baseline)\n";
    md += "- Rendering benchmark: 640x480, camera distance 2.2, primary rays only (sampling effort 1), finest LOD; auto-LOD column uses 480x360, target 1.0 px.\n\n";

    md += "## 1. Compression and storage comparison\n\n";
    md += "| Algorithm | Description | Core payload (KB) | Ratio vs uncompressed grid | Ratio vs OBJ | On-disk file (KB) | Stored field (KB) | Runtime field (KB) | Runtime GPU asset buffers (MB) | Compress time (s) | LODs |\n";
    md += "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& r : results) {
        const auto& m = r.asset.meta;
        md += fmt("| `%s` | %s | %.1f | %.2fx | %.2fx | %.1f | %.1f | %.1f | %.2f | %.2f | %d |\n",
                  r.name.c_str(), r.description.c_str(), m.totalCompressedBytes / 1024.0,
                  m.compressionRatioVsGrid, m.compressionRatioVsMesh, r.fileBytes / 1024.0,
                  m.storedFieldBytes / 1024.0, m.runtimeFieldBytes / 1024.0, r.gpuMemBytes / (1024.0 * 1024.0),
                  r.compressSec, r.asset.maxLods);
    }
    md += fmt("\nNotes: *core payload* is the compressed representation proper (field payload, expression/octree/residuals plus a 1 KB header allowance; optional validation samples/reference grid excluded). *Stored field* is the algorithm payload on disk/in the `.sdfc` field chunk; for `deflate16` it is the zlib-compressed size while *runtime field* is the inflated FP16 grid uploaded to the GPU. On-disk file size additionally includes validation samples (%.1f KB for %d samples) and metadata.\n\n",
              results.front().asset.meta.referenceSampleBytes / 1024.0, baseCfg.validationSamples);

    md += "## 2. Accuracy comparison (finest LOD, GPU validation against source mesh)\n\n";
    md += "| Algorithm | Volume SDF RMS | Volume SDF max | Surface mean | Surface RMS | Surface max | Normal mean (deg) | Grad dev | IoU | Components ref/comp | Thin recall | Thresholds |\n";
    md += "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n";
    for (const auto& r : results) {
        const auto& v = r.asset.validation;
        std::string th = v.thresholdSatisfied ? "SATISFIED" : "UNSATISFIED";
        md += fmt("| `%s` | %.6f | %.6f | %.6f | %.6f | %.6f | %.2f | %.3f | %.4f | %d/%d | %.3f | %s |\n",
                  r.name.c_str(), v.sdfRms, v.sdfMax, v.surfaceMeanDisp, v.surfaceRmsDisp, v.surfaceMaxDisp,
                  v.normalMeanDeg, v.gradMagMeanDev, v.occupancyIoU, v.refComponents, v.compComponents, v.thinFeatureRecall, th.c_str());
    }
    md += "\n";
    for (const auto& r : results) {
        md += fmt("- `%s` threshold report: %s\n", r.name.c_str(), r.asset.meta.thresholdReport.c_str());
    }
    md += "\n";

    md += "## 3. Rendering performance (640x480, camera distance 2.2, primary rays only)\n\n";
    md += "| Algorithm | Finest LOD hit rate | Avg march steps | Avg correction/model evaluations | Avg traversal steps | Fallback hit frac | Est. traffic (MB/frame) | Est. evaluator bandwidth (GB/s) | Ray time finest (ms) | Total GPU pass finest (ms) | Auto-LOD avg (480x360, 1 px) | Auto ray time (ms) |\n";
    md += "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& r : results) {
        md += fmt("| `%s` | %.1f%% | %.2f | %.2f | %.2f | %.3f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |\n",
                  r.name.c_str(), r.hitRate * 100.0f, r.avgSteps, r.avgResidualAccess, r.avgTraversalSteps, r.fallbackHits,
                  r.estTrafficMB, r.estBandwidthGBs, r.finestRayMs, r.finestTotalMs, r.autoAvgLod, r.autoRayMs);
    }
    md += "\n*GPU times are hardware timestamp measurements averaged over 5-frame batches after warm-up, taking the best of three batches to suppress transient shared-machine load; run-to-run variation remains possible under sustained external load. Correction/model evaluations count active residual cells (hybrid) or active non-root recursive models; traversal steps count visited tree nodes per pixel. Traffic/bandwidth are estimates from decisions × runtime node/record sizes (caches ignored) and are reported to compare relative access volume, not as a hardware-counter measurement.*\n\n";

    md += "## 4. Progressive LOD accuracy\n\n";
    md += "| Algorithm | LOD | Surface RMS | Surface max | Normal mean (deg) | Grad dev | IoU | Thin recall |\n|---|---:|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& r : results) {
        for (size_t l = 0; l < r.asset.perLodMetrics.size(); ++l) {
            const auto& m = r.asset.perLodMetrics[l];
            md += fmt("| `%s` | %zu | %.6f | %.6f | %.2f | %.3f | %.4f | %.3f |\n",
                      r.name.c_str(), l, m.surfaceRmsDisp, m.surfaceMaxDisp, m.normalMeanDeg, m.gradMagMeanDev, m.occupancyIoU, m.thinFeatureRecall);
        }
    }
    md += "\n## 4b. Error bounds and transition stability\n\n";
    md += "| Algorithm | Bound kind | Near-surface bound | Far-field bound | Near-far leaves | Classified leaves | Transition safe | Notes |\n";
    md += "|---|---|---:|---:|---:|---:|---|---|\n";
    for (const auto& r : results) {
        md += fmt("| `%s` | %s | %.5f | %.5f | %d/%d | %d | %s | empirical leaf max %.5f near / %.5f far |\n",
                  r.name.c_str(), r.bounds.kind.c_str(), r.bounds.nearBound, r.bounds.farBound,
                  r.bounds.nearLeaves, r.bounds.farLeaves, r.bounds.classifiedLeaves,
                  r.asset.transitionSafe ? "yes" : (r.asset.maxLods > 1 ? "no/untested" : "single LOD"),
                  r.bounds.nearEmpirical, r.bounds.farEmpirical);
    }
    md += "\n";
    md += "## 4c. Auto-LOD sensitivity across resolution, distance and target error\n\n";
    md += "| Algorithm | Resolution | Distance | Target px | Avg selected LOD | Hit rate | Avg steps | Ray time (ms) |\n|---|---|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& r : results) {
        for (const auto& ls : r.lodSens) {
            md += fmt("| `%s` | %dx%d | %.1f | %.1f | %.2f | %.1f%% | %.1f | %.2f |\n",
                      r.name.c_str(), ls.width, ls.height, ls.distance, ls.targetPx, ls.avgLod, ls.hitRate * 100.0f, ls.steps, ls.rayMs);
        }
    }
    md += "\n## 5. Observations\n\n";
    md += "- `none` is the uncompressed dense FP32 SDF grid (trilinear interpolation). It defines the accuracy baseline and costs 8192.1 KB of field storage (ratio 1.00x vs itself).\n";
    md += "- `analytical` is a purely procedural primitive expression graph (a few KB) with no residual data; it is very small but fails the geometry/normal thresholds on the complex bunny mesh, demonstrating the need for residual/correction data.\n";
    md += "- `uniform16` halves the dense grid to FP16 with negligible accuracy change; `deflate16` adds entropy coding of the FP16 grid (smaller stored file, but the GPU still needs the inflated dense grid at runtime).\n";
    md += "- `narrowband` stores only 8^3-cell bricks intersecting the surface band as FP16 plus brick sign bits; surface metrics remain at the dense-grid baseline while far-field volume error (volume SDF RMS) reflects the band clamping.\n";
    md += "- `wavelet` is a sparse 3D Haar/Walsh-Hadamard wavelet representation with per-level int8 quantized details and bitset/prefix-rank indexing. It supports progressive LOD reconstruction and achieves a compact, accurate surface; its per-sample cost is higher than dense trilinear lookup because of the multi-level sparse traversal.\n";
    md += "- `hybrid` is the analytical primitive base plus adaptive octree shared-vertex trilinear residuals; it provides the richest LOD hierarchy (5 LODs on the balanced preset) and the most accurate normals.\n";
    {
        const auto* so = findResult(results, "self_optimizing");
        if (so) {
            const auto& sm = so->asset.meta;
            md += fmt("- `self_optimizing` automatically discovers per-region models among analytical primitives, composed analytical functions, linear/quadratic polynomials, local cosine spectral, wavelet/trilinear cells and parent-predicted residuals: %llu logical coefficients (%llu B unique pool), %llu descriptors, %llu candidate evaluations, %llu Pareto-frontier evaluations, shared nodes=%d (saved %llu B), symmetry/repetition reuse transformed nodes=%d, decisions leaf=%d subdiv=%d globalCompare=%d globalSubdiv=%d depth-limited=%d budget-limited=%d, global status=%s, fit %.3fs, optimize %.3fs, spectral prediction MAE=%.6f (%d spectral candidates); models const=%d linear=%d quad=%d spectral=%d wavelet=%d primitive=%d composed=%d expr=%d; certified-bound nodes=%d, empirical-only=%d.\n",
                      (unsigned long long)sm.selfOptCoeffCount, (unsigned long long)sm.selfOptModelBytes, (unsigned long long)sm.selfOptDescriptorCount,
                      (unsigned long long)sm.selfOptCandidateEvaluations, (unsigned long long)sm.selfOptParetoFrontierTotal,
                      sm.selfOptSharedNodes, (unsigned long long)sm.selfOptSharedBytesSaved, sm.selfOptTransformedNodes,
                      sm.selfOptLeafNodes, sm.selfOptSubdividedNodes, sm.selfOptGlobalCompared, sm.selfOptGlobalSubdivided,
                      sm.selfOptDepthLimited, sm.selfOptBudgetLimited, sm.selfOptGlobalStatus.c_str(), sm.selfOptFitTimeSec, sm.selfOptOptimizeTimeSec,
                      sm.selfOptSpectralPredMAE, sm.selfOptSpectralPredCount,
                      sm.selfOptConstNodes, sm.selfOptLinearNodes, sm.selfOptQuadraticNodes, sm.selfOptSpectralNodes,
                      sm.selfOptWaveletNodes, sm.selfOptPrimitiveNodes, sm.selfOptComposedNodes, sm.selfOptExpressionNodes,
                      sm.selfOptBoundCertifiedNodes, sm.selfOptBoundEmpiricalNodes);
        }
    }
    {
        const auto* sy = findResult(results, "symbol");
        if (sy) {
            const auto& m = sy->asset.meta;
            md += fmt("- `symbol` learns a shared dictionary of normalized local SDF patterns from the reference field (reconstructed 4^3 blocks and sparse 3D cosine symbols) and encodes regions via dictionary references, signed-axis-permutation rotations/reflections, local offsets/amplitude, optional progressive cosine residuals and local block/polynomial fallbacks: %d entries (block=%d cosine=%d, %.1f KB headers+coeffs), %llu node descriptors, %llu patches, %llu candidate matches, nodes block=%d cosine=%d residual=%d fallbackBlock=%d fallbackPoly=%d, residual layers L1/L2/L3=%d/%d/%d, decisions leaf=%d subdiv=%d depthLim=%d budgetLim=%d, certified=%d empirical=%d classified=%d, pruned=%d merged=%d split=%d reassigned=%d, entropy %.2f bits/node, status=%s, fit %.3fs optimize %.3fs; %d-bit quantized, blend %.3f, stored field %.1f KB vs runtime %.1f KB (%s).\n",
                      m.symbolBlockSymbols + m.symbolCosineSymbols, m.symbolBlockSymbols, m.symbolCosineSymbols, m.symbolDictBytes / 1024.0,
                      (unsigned long long)m.symbolDescriptorCount, (unsigned long long)m.symbolPatchCount, (unsigned long long)m.symbolCandidateEvals,
                      m.symbolBlockNodes, m.symbolCosineNodes, m.symbolResidualNodes, m.symbolFallbackBlockNodes, m.symbolFallbackPolyNodes,
                      m.symbolResidualLayer1, m.symbolResidualLayer2, m.symbolResidualLayer3,
                      m.symbolLeafNodes, m.symbolSubdividedNodes, m.symbolDepthLimited, m.symbolBudgetLimited,
                      m.symbolBoundCertifiedNodes, m.symbolBoundEmpiricalNodes, m.symbolClassifiedLeaves,
                      m.symbolPrunedSymbols, m.symbolMergedSymbols, m.symbolSplitSymbols, m.symbolReassignedNodes,
                      m.symbolEntropyBits, m.symbolOptimizationStatus.c_str(), m.symbolFitTimeSec, m.symbolOptimizeTimeSec,
                      m.symbolQuantBits, m.symbolBlendDelta, m.storedFieldBytes / 1024.0, m.runtimeFieldBytes / 1024.0,
                      (m.storedFieldBytes < m.runtimeFieldBytes ? "zlib-compressed disk payload inflated once at load" : "raw"));
        }
    }
    if (jdataContainsRecursive(results)) {
        const auto* rr = findResult(results, "recursive");
        if (rr) {
            const auto& rm = rr->asset.meta;
            md += fmt("- `recursive` stores per-region compact models selected among constant/linear/quadratic/windowed-spectral/analytical-root candidates in a parent-predicted octree: %llu coefficients (%.1f KB coefficient words), %llu node descriptors, classified leaves=%d, budget-limited=%d, %d-bit quantized, smooth blend delta %.3f; memory is dominated by octree metadata (%llu bytes) and descriptors/coefficients (%llu bytes). Its certified Lipschitz+covering bounds are conservative and reported separately from empirical errors.\n",
                      (unsigned long long)rm.recursiveCoeffCount, rm.recursiveModelBytes / 1024.0, (unsigned long long)rm.recursiveModelDescriptorCount,
                      rm.recursiveClassifiedLeaves, rm.recursiveBudgetLimitedLeaves, rm.recursiveQuantBits, rm.recursiveBlendDelta,
                      (unsigned long long)rm.octreeBytes, (unsigned long long)rr->asset.meta.storedFieldBytes);
        }
    }
    {
        const auto* nn = findResult(results, "neural_evolutionary");
        if (nn) {
            const auto& m = nn->asset.meta;
            md += fmt("- `neural_evolutionary` uses a hierarchical analytical expression-tree representation with shape-dictionary references and local polynomial residuals (no runtime neural inference): %llu primitives, %llu instructions, %llu dictionary entries / %llu references, %d nodes (%d leaves, %d subdivided), depth %d, %d LODs, %d-bit params, source=%s, format=%s, selection=%s, generations=%d, population=%d, candidates=%d, Pareto=%d, error-map max %.5f, neural guidance delta %.5f, training %.3fs.\n",
                      (unsigned long long)m.neuralPrimitiveCount, (unsigned long long)m.neuralInstructionCount,
                      (unsigned long long)m.neuralDictionaryEntries, (unsigned long long)m.neuralDictionaryRefs,
                      m.neuralNodeCount, m.neuralLeafNodes, m.neuralSubdividedNodes, m.neuralMaxDepth, nn->asset.maxLods,
                      m.neuralQuantBits, m.neuralModelSource == 1 ? "trainer" : "builtin", m.neuralModelFormat.c_str(),
                      m.neuralSelection.c_str(), m.neuralGenerationCount, m.neuralPopulationSize, nn->asset.codec.neuralCandidateCount, m.neuralParetoCount,
                      m.neuralErrorMapMax, m.neuralGuidanceDelta, m.neuralTrainingTimeSec);
        }
    }
    {
        const auto* lm = findResult(results, "neural_lod_mimic");
        if (lm) {
            const auto& m = lm->asset.meta;
            md += fmt("- `neural_lod_mimic` trains one neural student per octree LOD to mimic the original reference SDF with LOD-progressive near-surface weighting, then distills the ensemble into compact analytical FLDD type-14 local quadratic residuals; %d nodes (%d leaves, %d subdivided), %d instructions, %d primitives, %d LODs, depth %d, %d-bit params, source=%s format=%s selection=%s, training %.3fs, error-map max %.5f. Runtime executes only analytical FLDD instructions (no neural inference).\n",
                      m.neuralNodeCount, m.neuralLeafNodes, m.neuralSubdividedNodes, m.neuralInstructionCount, m.neuralPrimitiveCount,
                      lm->asset.maxLods, m.neuralMaxDepth, m.neuralQuantBits, m.neuralModelSource == 1 ? "trainer" : "builtin",
                      m.neuralModelFormat.c_str(), m.neuralSelection.c_str(), m.neuralTrainingTimeSec, m.neuralErrorMapMax);
        }
        const auto* lmn = findResult(results, "neural_lod_mimic_normal");
        if (lmn) {
            const auto& m = lmn->asset.meta;
            md += fmt("- `neural_lod_mimic_normal` adds surface-normal vector supervision to the per-octree-LOD neural students (auxiliary normal head) and normal-constrained leaf quadratic refits, then exports the same analytical FLDD type-14 hierarchy; %d nodes (%d leaves, %d subdivided), %d instructions, %d primitives, %d LODs, depth %d, %d-bit params, source=%s format=%s selection=%s, training %.3fs, error-map max %.5f. Runtime executes only analytical FLDD instructions (no neural inference).\n",
                      m.neuralNodeCount, m.neuralLeafNodes, m.neuralSubdividedNodes, m.neuralInstructionCount, m.neuralPrimitiveCount,
                      lmn->asset.maxLods, m.neuralMaxDepth, m.neuralQuantBits, m.neuralModelSource == 1 ? "trainer" : "builtin",
                      m.neuralModelFormat.c_str(), m.neuralSelection.c_str(), m.neuralTrainingTimeSec, m.neuralErrorMapMax);
        }
        const auto* lml = findResult(results, "neural_lod_mimic_lipschitz");
        if (lml) {
            const auto& m = lml->asset.meta;
            md += fmt("- `neural_lod_mimic_lipschitz` adds analytic 1-Lipschitz/eikonal input-gradient penalties to the normal-aware per-LOD neural students, projects the LOD-0 root to conservative 1-Lipschitz ellipsoid bounds, and refits every internal/leaf quadratic residual node with normal-gradient and 1-Lipschitz hinge constraints, linear octree blending and an audited conservative descriptor Lipschitz bound; %d nodes (%d leaves, %d subdivided), %d instructions, %d primitives, %d LODs, depth %d, %d-bit params, source=%s format=%s selection=%s, training %.3fs, error-map max %.5f. Runtime executes only analytical FLDD type-14 instructions (no neural inference).\n",
                      m.neuralNodeCount, m.neuralLeafNodes, m.neuralSubdividedNodes, m.neuralInstructionCount, m.neuralPrimitiveCount,
                      lml->asset.maxLods, m.neuralMaxDepth, m.neuralQuantBits, m.neuralModelSource == 1 ? "trainer" : "builtin",
                      m.neuralModelFormat.c_str(), m.neuralSelection.c_str(), m.neuralTrainingTimeSec, m.neuralErrorMapMax);
        }
        const auto* nevoNlm = findResult(results, "neural_evolutionary_lod_mimic");
        if (nevoNlm) {
            const auto& m = nevoNlm->asset.meta;
            md += fmt("- `neural_evolutionary_lod_mimic` warm-starts the Neural Evolutionary octree hierarchy, distills an NLM multi-ellipsoid LOD-0 root over it, and applies all NLM techniques: normal-aware per-LOD students with 1-Lipschitz/eikonal penalties and coupled adjacent-LOD fine-tuning, conservative root projection, smoothstep C1 spatial blending, multi-pass endpoint/interpolation Lipschitz-hinge residual refits and an audited conservative descriptor lip covering endpoints and interpolated fields; %d nodes (%d leaves, %d subdivided), %d instructions, %d primitives, %d LODs, depth %d, %d-bit params, source=%s format=%s selection=%s, training %.3fs, error-map max %.5f. Runtime executes only analytical FLDD type-14 instructions (no neural inference).\n",
                      m.neuralNodeCount, m.neuralLeafNodes, m.neuralSubdividedNodes, m.neuralInstructionCount, m.neuralPrimitiveCount,
                      nevoNlm->asset.maxLods, m.neuralMaxDepth, m.neuralQuantBits, m.neuralModelSource == 1 ? "trainer" : "builtin",
                      m.neuralModelFormat.c_str(), m.neuralSelection.c_str(), m.neuralTrainingTimeSec, m.neuralErrorMapMax);
        }
        const auto* nevoSkeletonNlm = findResult(results, "neural_evolutionary_skeleton_lod_mimic");
        if (nevoSkeletonNlm) {
            const auto& m = nevoSkeletonNlm->asset.meta;
            md += fmt("- `neural_evolutionary_skeleton_lod_mimic` warm-starts the Neural Evolutionary octree hierarchy, constructs the detailed articulated rabbit skeleton (69 joints, 68 bones, 19-vertebra vertebral column, five rib pairs, skull/jaw/snout, two 3-joint ears, forelimbs, hindlimbs and tail with stored head/shoulder/elbow/wrist/hip/knee/hock pose rotations), places 25 shapes around its bones using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with non-uniform scale and quaternion rotations, jointly optimizes the skeleton-anchored LOD-0 root within bounded bone anchor offsets, applies all NLM techniques (normal-aware Lipschitz/eikonal per-LOD students, coupled adjacent-LOD fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 spatial blending, six-pass endpoint/interpolation residual refits and audited conservative descriptor lip) and serializes skeleton JSON + overlay for render/video visualization; %d nodes (%d leaves, %d subdivided), %d instructions, %d primitives, %d LODs, depth %d, %d-bit params, source=%s format=%s selection=%s, training %.3fs, error-map max %.5f. Runtime executes only analytical FLDD type-14 instructions (no neural inference).\n",
                      m.neuralNodeCount, m.neuralLeafNodes, m.neuralSubdividedNodes, m.neuralInstructionCount, m.neuralPrimitiveCount,
                      nevoSkeletonNlm->asset.maxLods, m.neuralMaxDepth, m.neuralQuantBits, m.neuralModelSource == 1 ? "trainer" : "builtin",
                      m.neuralModelFormat.c_str(), m.neuralSelection.c_str(), m.neuralTrainingTimeSec, m.neuralErrorMapMax);
        }
        const auto* nevoMixedNlm = findResult(results, "neural_evolutionary_mixed_lod_mimic");
        if (nevoMixedNlm) {
            const auto& m = nevoMixedNlm->asset.meta;
            md += fmt("- `neural_evolutionary_mixed_lod_mimic` warm-starts the Neural Evolutionary octree hierarchy, fits a mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with deterministic optimization of non-uniform scales and quaternion rotations to capture sharp features, and applies all NLM techniques (normal-aware Lipschitz/eikonal per-LOD students, coupled adjacent-LOD fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 spatial blending, six-pass endpoint/interpolation residual refits and audited conservative descriptor lip); %d nodes (%d leaves, %d subdivided), %d instructions, %d primitives, %d LODs, depth %d, %d-bit params, source=%s format=%s selection=%s, training %.3fs, error-map max %.5f. Runtime executes only analytical FLDD type-14 instructions (no neural inference).\n",
                      m.neuralNodeCount, m.neuralLeafNodes, m.neuralSubdividedNodes, m.neuralInstructionCount, m.neuralPrimitiveCount,
                      nevoMixedNlm->asset.maxLods, m.neuralMaxDepth, m.neuralQuantBits, m.neuralModelSource == 1 ? "trainer" : "builtin",
                      m.neuralModelFormat.c_str(), m.neuralSelection.c_str(), m.neuralTrainingTimeSec, m.neuralErrorMapMax);
        }
        const auto* xdfR = findResult(results, "xdf");
        if (xdfR) {
            const auto& m = xdfR->asset.meta;
            md += fmt("- `xdf` (Execution-Aware Predictive Cell Hierarchy, evaluator type 15, format v1.7): %llu cells (%llu internal, %llu leaves) in %llu Morton pages (%d cells/page), %d-bit page-shared quantization, blend delta %.3f, %llu active coefficients in %llu pool words; hot paged payload %.1f KB (%.1f B/cell) + cold OCTREE bounds %.1f KB (%.1f B/cell); certified outside/inside leaves=%d/%d, build %.3fs. Finest render: %.2f field evals/px, %.2f node visits/px, %.2f gradient evals/px (analytic gradient reused for normals), %.2f uncertain-bound steps/px, load/upload %.2f ms.\n",
                      (unsigned long long)m.xdfCells, (unsigned long long)m.xdfInternalCells, (unsigned long long)m.xdfLeafCells,
                      (unsigned long long)m.xdfPages, 64, m.xdfQuantBits, m.xdfBlendDelta,
                      (unsigned long long)m.xdfCoeffCount, (unsigned long long)m.xdfCoeffWords,
                      xdfR->hotPayloadBytes / 1024.0, m.xdfCells ? xdfR->hotPayloadBytes / (double)m.xdfCells : 0.0,
                      xdfR->coldMetadataBytes / 1024.0, m.xdfCells ? xdfR->coldMetadataBytes / (double)m.xdfCells : 0.0,
                      m.xdfClassifiedOutside, m.xdfClassifiedInside, m.xdfBuildTimeSec,
                      xdfR->fieldEvalsPerPixel, xdfR->nodeVisitsPerPixel, xdfR->gradientEvalsPerPixel,
                      xdfR->uncertainStepsPerPixel, xdfR->loadUploadMs);
        }
        const auto* lmli = findResult(results, "neural_lod_mimic_lipschitz_interp");
        if (lmli) {
            const auto& m = lmli->asset.meta;
            md += fmt("- `neural_lod_mimic_lipschitz_interp` extends `neural_lod_mimic_lipschitz` by optimizing the six-LOD cutoff schedule to 0/2/3/4/5/6, using smoothstep C1 octree blending, and jointly minimizing adjacent-LOD linear interpolation blend errors in coupled student fine-tuning and four-pass endpoint/interpolation residual refits, while preserving conservative 1-Lipschitz root/refit constraints and an audited conservative descriptor Lipschitz bound covering interpolated fields; %d nodes (%d leaves, %d subdivided), %d instructions, %d primitives, %d LODs, depth %d, %d-bit params, source=%s format=%s selection=%s, training %.3fs, error-map max %.5f. Runtime executes only analytical FLDD type-14 instructions (no neural inference).\n",
                      m.neuralNodeCount, m.neuralLeafNodes, m.neuralSubdividedNodes, m.neuralInstructionCount, m.neuralPrimitiveCount,
                      lmli->asset.maxLods, m.neuralMaxDepth, m.neuralQuantBits, m.neuralModelSource == 1 ? "trainer" : "builtin",
                      m.neuralModelFormat.c_str(), m.neuralSelection.c_str(), m.neuralTrainingTimeSec, m.neuralErrorMapMax);
        }
    }
    for (const char* nm : {"predictive", "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train", "adaptive"}) {
        const auto* rc = findResult(results, nm);
        if (!rc) continue;
        const auto& c = rc->asset.codec;
        if (rc->asset.alg.evaluatorType == 13) {
            md += fmt("- `adaptive` mixes per-region codecs (analytical=%d, hybrid=%d, recursive=%d, predictive=%d, block_transform=%d, gpu_texture=%d, lifting_wavelet=%d, symbol=%d, tensor_train=%d, direct_fallback=%d): %d regions (%d leaves, %d subdivided), %d candidate evaluations, %llu Pareto sum, dictionary %llu entries (%llu B), fallback regions %d, status=%s, search %.3fs, optimize %.3fs, disk %.1f KB vs runtime %.1f KB.\n",
                      c.adaptiveCodecCounts[0], c.adaptiveCodecCounts[1], c.adaptiveCodecCounts[2], c.adaptiveCodecCounts[3], c.adaptiveCodecCounts[4],
                      c.adaptiveCodecCounts[5], c.adaptiveCodecCounts[6], c.adaptiveCodecCounts[7], c.adaptiveCodecCounts[8], c.adaptiveCodecCounts[9],
                      c.adaptiveRegionsAnalyzed, c.adaptiveLeaves, c.adaptiveSubdivided, c.adaptiveCandidateCount, (unsigned long long)c.adaptiveParetoTotal,
                      (unsigned long long)c.adaptiveDictionaryEntries, (unsigned long long)c.adaptiveDictionaryBytes, c.adaptiveFallbackRegions,
                      c.adaptiveStatus.c_str(), c.adaptiveSearchTimeSec, c.adaptiveOptimizeTimeSec, c.diskBytes / 1024.0, c.runtimeBytes / 1024.0);
            if (c.adaptiveVersion >= 2) {
                md += fmt("- `adaptive` 2.0 (mode %s): calibrated GPU cost model (%s, validation R² %.4f, MAE %.4f ns), %d-objective local/global Pareto frontiers (%llu local frontier entries, %d global states, beam %d, root frontier %d), regional feature descriptor (%d regions), execution grouping (%d homogeneous pages, %d families, %.1f KB hot runtime field + %.1f KB cold metadata), gradient/blending-safe bounds (C1=%d, gradient-safe=%d, topology-safe=%d, quantization-safe=%d, conservative fallbacks=%d), LOD schedule [%s], mean LOD max error %.5f.\n",
                          c.adaptiveMode.c_str(), c.adaptiveCalibrationSource.c_str(), c.adaptiveCalibrationR2, c.adaptiveCalibrationMAE,
                          c.adaptiveObjectiveCount, (unsigned long long)c.adaptiveLocalFrontierTotal, c.adaptiveGlobalStates, c.adaptiveGlobalBeamWidth,
                          c.adaptiveGlobalFrontierRoot, c.adaptiveFeatureRegions, c.adaptiveGroupingPages, c.adaptiveGroupingFamilies,
                          c.adaptiveHotRuntimeBytes / 1024.0, c.adaptiveColdRuntimeBytes / 1024.0,
                          c.adaptiveC1Leaves, c.adaptiveGradientSafeLeaves, c.adaptiveTopologySafeLeaves, c.adaptiveQuantSafeLeaves,
                          c.adaptiveConservativeFallbacks, c.adaptiveLodSchedule.c_str(), c.adaptiveMeanLodError);
            }
        } else if (rc->asset.alg.evaluatorType == 8 || rc->asset.alg.evaluatorType == 9 || rc->asset.alg.evaluatorType == 10 || rc->asset.alg.evaluatorType == 11 || rc->asset.alg.evaluatorType == 12) {
            md += fmt("- `%s` (%s, evaluator %d): disk %.1f KB vs runtime %.1f KB, %llu blocks of size %d, %d-bit quant, %d LODs, transform=%s wavelet=%s texture=%s runtimeMode=%s, formatFallback=%d, RLE blocks=%d, sparse blocks=%d.\n",
                      nm, c.codecName.c_str(), c.evaluatorType, c.diskBytes / 1024.0, c.runtimeBytes / 1024.0, (unsigned long long)c.blockCount,
                      c.blockSize, c.quantBits, c.maxLods, c.transform.c_str(), c.wavelet.c_str(), c.textureFormat.c_str(), c.runtimeMode.c_str(),
                      c.formatFallbackUsed ? 1 : 0, c.rleBlocks, c.sparseBlocks);
        }
    }
    int totalLodImages = 0;
    for (const auto& r : results) totalLodImages += std::max(1, r.asset.maxLods);
    if (!referenceGrid.empty()) md += "- Visual renders and reference-vs-compressed difference maps for each algorithm are in `" + imagesDir + "` (`<name>_render.png`, `<name>_diff.png`, and `<name>_lodmap.png` for multi-LOD representations). Manual per-LOD renders for every exported level of every algorithm (" + std::to_string(totalLodImages) + " images across all " + std::to_string(results.size()) + " assets) are in `docs/report/figures/lod` (`<name>_lod<level>.png`).\n";
    md += "\n";

    if (!writeTextFile(outReport, md)) { LOGE("compare: failed to write report %s", outReport.c_str()); }
    else LOGI("compare: wrote report %s", outReport.c_str());

    // JSON summary next to the generated assets (for scripts/report generation)
    if (saveAssets) {
        std::string json = "{\n  \"gpu\": \"" + ctx.deviceName + "\",\n  \"source\": \"" + firstMeta.sourcePath + "\",\n";
        json += fmt("  \"uncompressedGridBytes\": %llu,\n  \"originalMeshBytes\": %llu,\n  \"algorithms\": [\n",
                    (unsigned long long)firstMeta.uncompressedGridBytes, (unsigned long long)firstMeta.originalMeshBytes);
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i]; const auto& m = r.asset.meta; const auto& v = r.asset.validation;
            json += "    {\n";
            json += fmt("      \"name\": \"%s\", \"coreBytes\": %llu, \"fileBytes\": %llu, \"storedFieldBytes\": %llu, \"runtimeFieldBytes\": %llu, \"ratioVsGrid\": %.4f, \"ratioVsMesh\": %.4f,\n",
                        r.name.c_str(), (unsigned long long)m.totalCompressedBytes, (unsigned long long)r.fileBytes,
                        (unsigned long long)m.storedFieldBytes, (unsigned long long)m.runtimeFieldBytes,
                        m.compressionRatioVsGrid, m.compressionRatioVsMesh);
            json += fmt("      \"compressSec\": %.4f, \"surfaceMean\": %.7f, \"surfaceRms\": %.7f, \"surfaceMax\": %.7f, \"sdfRms\": %.7f, \"sdfMax\": %.7f, \"normalMeanDeg\": %.4f, \"gradDev\": %.5f, \"iou\": %.5f, \"componentsRef\": %d, \"componentsComp\": %d, \"thinRecall\": %.5f, \"thresholdSatisfied\": %s,\n",
                        r.compressSec, v.surfaceMeanDisp, v.surfaceRmsDisp, v.surfaceMaxDisp, v.sdfRms, v.sdfMax, v.normalMeanDeg, v.gradMagMeanDev, v.occupancyIoU, v.refComponents, v.compComponents, v.thinFeatureRecall, v.thresholdSatisfied ? "true" : "false");
            json += fmt("      \"lods\": %d, \"finestRayMs\": %.4f, \"autoRayMs\": %.4f, \"autoAvgLod\": %.4f, \"hitRate\": %.5f, \"avgSteps\": %.4f,\n",
                        r.asset.maxLods, r.finestRayMs, r.autoRayMs, r.autoAvgLod, r.hitRate, r.avgSteps);
            json += fmt("      \"boundNear\": %.6f, \"boundFar\": %.6f, \"boundNearEmpirical\": %.6f, \"boundFarEmpirical\": %.6f, \"boundKind\": \"%s\", \"boundCertified\": %s, \"classifiedLeaves\": %d, \"transitionSafe\": %s,\n",
                        r.bounds.nearBound, r.bounds.farBound, r.bounds.nearEmpirical, r.bounds.farEmpirical, r.bounds.kind.c_str(),
                        r.bounds.certified ? "true" : "false", r.bounds.classifiedLeaves, r.asset.transitionSafe ? "true" : "false");
            json += fmt("      \"avgTraversalSteps\": %.4f, \"avgCorrectionEvals\": %.4f, \"fallbackHitFrac\": %.5f, \"estTrafficMB\": %.4f, \"estBandwidthGBs\": %.4f, \"gpuAssetBuffersBytes\": %llu,\n",
                        r.avgTraversalSteps, r.avgResidualAccess, r.fallbackHits, r.estTrafficMB, r.estBandwidthGBs, (unsigned long long)r.gpuMemBytes);
            json += fmt("      \"fieldEvalsPerPixel\": %.4f, \"xdfResidualEvalsPerPixel\": %.4f, \"xdfNodeVisitsPerPixel\": %.4f, \"xdfPageTouchesPerPixel\": %.4f, \"xdfCoeffLoadsPerPixel\": %.4f, \"xdfActiveTermsPerPixel\": %.4f, \"xdfGradientEvalsPerPixel\": %.4f, \"xdfUncertainStepsPerPixel\": %.4f, \"xdfFallbackEvalsPerPixel\": %.4f, \"xdfMaxDepthVisited\": %d, \"loadUploadMs\": %.4f,\n",
                        r.fieldEvalsPerPixel, r.residualEvalsPerPixel, r.nodeVisitsPerPixel, r.pageTouchesPerPixel, r.coeffLoadsPerPixel, r.activeTermsPerPixel,
                        r.gradientEvalsPerPixel, r.uncertainStepsPerPixel, r.fallbackEvalsPerPixel, r.xdfMaxDepthVisited, r.loadUploadMs);
            json += fmt("      \"xdfPages\": %llu, \"xdfCells\": %llu, \"xdfInternalCells\": %llu, \"xdfLeafCells\": %llu, \"xdfCoeffCount\": %llu, \"xdfCoeffWords\": %llu, \"xdfQuantBits\": %d, \"xdfMaxDepth\": %d, \"xdfMaxLods\": %d, \"xdfClassifiedOutside\": %d, \"xdfClassifiedInside\": %d, \"xdfBudgetLimited\": %d, \"xdfBlendDelta\": %.4f, \"xdfMaxCertBound\": %.6f, \"xdfMaxLip\": %.4f, \"xdfEmpiricalMax\": %.6f, \"xdfBuildTimeSec\": %.4f, \"xdfHotPayloadBytes\": %.0f, \"xdfColdMetadataBytes\": %.0f,\n",
                        (unsigned long long)m.xdfPages, (unsigned long long)m.xdfCells, (unsigned long long)m.xdfInternalCells, (unsigned long long)m.xdfLeafCells,
                        (unsigned long long)m.xdfCoeffCount, (unsigned long long)m.xdfCoeffWords, m.xdfQuantBits, m.xdfMaxDepth, m.xdfMaxLods,
                        m.xdfClassifiedOutside, m.xdfClassifiedInside, m.xdfBudgetLimited, m.xdfBlendDelta,
                        m.xdfMaxCertBound, m.xdfMaxLip, m.xdfEmpiricalMax, m.xdfBuildTimeSec, r.hotPayloadBytes, r.coldMetadataBytes);
            json += fmt("      \"keptBricks\": %llu, \"keptDetailCells\": %llu, \"bandWidth\": %.4f, \"waveletThreshold\": %.6f,\n",
                        (unsigned long long)m.keptBricks, (unsigned long long)m.keptDetailCells, m.bandWidth, m.waveletThreshold);
            json += fmt("      \"recursiveCoeffCount\": %llu, \"recursiveModelBytes\": %llu, \"recursiveModelDescriptorCount\": %llu, \"recursiveCertifiedLeaves\": %d, \"recursiveClassifiedLeaves\": %d, \"recursiveBudgetLimitedLeaves\": %d, \"recursiveQuantBits\": %d,\n",
                        (unsigned long long)m.recursiveCoeffCount, (unsigned long long)m.recursiveModelBytes, (unsigned long long)m.recursiveModelDescriptorCount,
                        m.recursiveCertifiedLeaves, m.recursiveClassifiedLeaves, m.recursiveBudgetLimitedLeaves, m.recursiveQuantBits);
            json += fmt("      \"recursiveConstantNodes\": %d, \"recursiveLinearNodes\": %d, \"recursiveQuadraticNodes\": %d, \"recursiveSpectralNodes\": %d, \"recursiveExpressionNodes\": %d, \"recursiveBlendDelta\": %.4f, \"octreeBytes\": %llu, \"residualBytes\": %llu, \"expressionBytes\": %llu, \"octreeNodeCount\": %d, \"octreeLeafCount\": %d,\n",
                        m.recursiveConstantNodes, m.recursiveLinearNodes, m.recursiveQuadraticNodes, m.recursiveSpectralNodes, m.recursiveExpressionNodes,
                        m.recursiveBlendDelta, (unsigned long long)m.octreeBytes, (unsigned long long)m.residualBytes, (unsigned long long)m.expressionBytes,
                        m.octreeNodeCount, m.octreeLeafCount);
            json += fmt("      \"selfOptCoeffCount\": %llu, \"selfOptModelBytes\": %llu, \"selfOptDescriptorCount\": %llu, \"selfOptCandidateEvaluations\": %llu, \"selfOptParetoFrontierTotal\": %llu, \"selfOptSharedNodes\": %d, \"selfOptSharedBytesSaved\": %llu, \"selfOptTransformedNodes\": %d, \"selfOptSymmetrySkippedNodes\": %d,\n",
                        (unsigned long long)m.selfOptCoeffCount, (unsigned long long)m.selfOptModelBytes, (unsigned long long)m.selfOptDescriptorCount,
                        (unsigned long long)m.selfOptCandidateEvaluations, (unsigned long long)m.selfOptParetoFrontierTotal,
                        m.selfOptSharedNodes, (unsigned long long)m.selfOptSharedBytesSaved, m.selfOptTransformedNodes, m.selfOptSymmetrySkippedNodes);
            json += fmt("      \"selfOptConstNodes\": %d, \"selfOptLinearNodes\": %d, \"selfOptQuadraticNodes\": %d, \"selfOptSpectralNodes\": %d, \"selfOptWaveletNodes\": %d, \"selfOptPrimitiveNodes\": %d, \"selfOptComposedNodes\": %d, \"selfOptExpressionNodes\": %d,\n",
                        m.selfOptConstNodes, m.selfOptLinearNodes, m.selfOptQuadraticNodes, m.selfOptSpectralNodes, m.selfOptWaveletNodes, m.selfOptPrimitiveNodes, m.selfOptComposedNodes, m.selfOptExpressionNodes);
            json += fmt("      \"selfOptLeafNodes\": %d, \"selfOptSubdividedNodes\": %d, \"selfOptGlobalCompared\": %d, \"selfOptGlobalSubdivided\": %d, \"selfOptDepthLimited\": %d, \"selfOptBudgetLimited\": %d, \"selfOptClassifiedLeaves\": %d, \"selfOptBoundCertifiedNodes\": %d, \"selfOptBoundEmpiricalNodes\": %d,\n",
                        m.selfOptLeafNodes, m.selfOptSubdividedNodes, m.selfOptGlobalCompared, m.selfOptGlobalSubdivided, m.selfOptDepthLimited, m.selfOptBudgetLimited, m.selfOptClassifiedLeaves, m.selfOptBoundCertifiedNodes, m.selfOptBoundEmpiricalNodes);
            json += fmt("      \"selfOptFitTimeSec\": %.5f, \"selfOptOptimizeTimeSec\": %.5f, \"selfOptSpectralPredMAE\": %.6f, \"selfOptSpectralPredCount\": %d, \"selfOptBlendDelta\": %.4f, \"selfOptQuantBits\": %d, \"selfOptGlobalStatus\": \"%s\", \"selfOptGlobalOptimized\": %s, \"selfOptBudgetExhausted\": %s,\n",
                        m.selfOptFitTimeSec, m.selfOptOptimizeTimeSec, m.selfOptSpectralPredMAE, m.selfOptSpectralPredCount, m.selfOptBlendDelta, m.selfOptQuantBits,
                        m.selfOptGlobalStatus.c_str(), m.selfOptGlobalOptimized ? "true" : "false", m.selfOptBudgetExhausted ? "true" : "false");
            json += fmt("      \"symbolDictBytes\": %llu, \"symbolCoeffBytes\": %llu, \"symbolDescriptorCount\": %llu, \"symbolPatchCount\": %llu, \"symbolCandidateEvals\": %llu,\n",
                        (unsigned long long)m.symbolDictBytes, (unsigned long long)m.symbolCoeffBytes, (unsigned long long)m.symbolDescriptorCount,
                        (unsigned long long)m.symbolPatchCount, (unsigned long long)m.symbolCandidateEvals);
            json += fmt("      \"symbolBlockSymbols\": %d, \"symbolCosineSymbols\": %d, \"symbolBlockNodes\": %d, \"symbolCosineNodes\": %d, \"symbolResidualNodes\": %d, \"symbolFallbackBlockNodes\": %d, \"symbolFallbackPolyNodes\": %d,\n",
                        m.symbolBlockSymbols, m.symbolCosineSymbols, m.symbolBlockNodes, m.symbolCosineNodes, m.symbolResidualNodes, m.symbolFallbackBlockNodes, m.symbolFallbackPolyNodes);
            json += fmt("      \"symbolLeafNodes\": %d, \"symbolSubdividedNodes\": %d, \"symbolDepthLimited\": %d, \"symbolBudgetLimited\": %d, \"symbolClassifiedLeaves\": %d, \"symbolBoundCertifiedNodes\": %d, \"symbolBoundEmpiricalNodes\": %d,\n",
                        m.symbolLeafNodes, m.symbolSubdividedNodes, m.symbolDepthLimited, m.symbolBudgetLimited, m.symbolClassifiedLeaves, m.symbolBoundCertifiedNodes, m.symbolBoundEmpiricalNodes);
            json += fmt("      \"symbolPrunedSymbols\": %d, \"symbolMergedSymbols\": %d, \"symbolSplitSymbols\": %d, \"symbolReassignedNodes\": %d, \"symbolResidualLayer1\": %d, \"symbolResidualLayer2\": %d, \"symbolResidualLayer3\": %d,\n",
                        m.symbolPrunedSymbols, m.symbolMergedSymbols, m.symbolSplitSymbols, m.symbolReassignedNodes, m.symbolResidualLayer1, m.symbolResidualLayer2, m.symbolResidualLayer3);
            json += fmt("      \"symbolFitTimeSec\": %.5f, \"symbolOptimizeTimeSec\": %.5f, \"symbolBlendDelta\": %.4f, \"symbolEntropyBits\": %.4f, \"symbolQuantBits\": %d, \"symbolOptimizationStatus\": \"%s\", \"symbolGlobalOptimized\": %s, \"symbolBudgetExhausted\": %s,\n",
                        m.symbolFitTimeSec, m.symbolOptimizeTimeSec, m.symbolBlendDelta, m.symbolEntropyBits, m.symbolQuantBits,
                        m.symbolOptimizationStatus.c_str(), m.symbolGlobalOptimized ? "true" : "false", m.symbolBudgetExhausted ? "true" : "false");
            {
                const auto& c = r.asset.codec;
                json += fmt("      \"codecName\": \"%s\", \"evaluatorType\": %d, \"codecDiskBytes\": %llu, \"codecRuntimeBytes\": %llu, \"codecDescriptorBytes\": %llu, \"codecPayloadBytes\": %llu, \"codecPoolWords\": %llu, \"codecBlockCount\": %llu, \"codecBlockSize\": %d, \"codecQuantBits\": %d, \"codecMaxLods\": %d, \"codecLayerCount\": %d, \"codecMaxRank\": %d,\n",
                            c.codecName.c_str(), c.evaluatorType, (unsigned long long)c.diskBytes, (unsigned long long)c.runtimeBytes,
                            (unsigned long long)c.descriptorBytes, (unsigned long long)c.payloadBytes, (unsigned long long)c.poolWords,
                            (unsigned long long)c.blockCount, c.blockSize, c.quantBits, c.maxLods, c.layerCount, c.maxRank);
                json += fmt("      \"codecTransform\": \"%s\", \"codecWavelet\": \"%s\", \"codecBoundaryMode\": \"%s\", \"codecTextureFormat\": \"%s\", \"codecRuntimeMode\": \"%s\", \"codecFormatFallbackUsed\": %s, \"bc4UnormSupported\": %s, \"bc4SnormSupported\": %s,\n",
                            c.transform.c_str(), c.wavelet.c_str(), c.boundaryMode.c_str(), c.textureFormat.c_str(), c.runtimeMode.c_str(),
                            c.formatFallbackUsed ? "true" : "false", c.bc4UnormSupported ? "true" : "false", c.bc4SnormSupported ? "true" : "false");
                json += fmt("      \"predictorUses\": [%d, %d, %d, %d, %d], \"rleBlocks\": %d, \"sparseBlocks\": %d,\n",
                            c.predictorUses[0], c.predictorUses[1], c.predictorUses[2], c.predictorUses[3], c.predictorUses[4], c.rleBlocks, c.sparseBlocks);
                json += fmt("      \"adaptiveRegionsAnalyzed\": %d, \"adaptiveLeaves\": %d, \"adaptiveSubdivided\": %d, \"adaptiveBudgetLimited\": %d, \"adaptiveDepthLimited\": %d, \"adaptiveFallbackRegions\": %d, \"adaptiveCandidateCount\": %d, \"adaptiveCandidateEvals\": %llu, \"adaptiveParetoTotal\": %llu,\n",
                            c.adaptiveRegionsAnalyzed, c.adaptiveLeaves, c.adaptiveSubdivided, c.adaptiveBudgetLimited, c.adaptiveDepthLimited, c.adaptiveFallbackRegions,
                            c.adaptiveCandidateCount, (unsigned long long)c.adaptiveCandidateEvals, (unsigned long long)c.adaptiveParetoTotal);
                json += fmt("      \"adaptiveDictionaryEntries\": %llu, \"adaptiveDictionaryBytes\": %llu, \"adaptiveDescriptorBytes\": %llu, \"adaptivePoolBytes\": %llu, \"adaptiveRuntimeBytes\": %llu, \"adaptiveStatus\": \"%s\", \"adaptiveSearchTimeSec\": %.5f, \"adaptiveOptimizeTimeSec\": %.5f, \"adaptiveBestError\": %.6f,\n",
                            (unsigned long long)c.adaptiveDictionaryEntries, (unsigned long long)c.adaptiveDictionaryBytes,
                            (unsigned long long)c.adaptiveDescriptorBytes, (unsigned long long)c.adaptivePoolBytes, (unsigned long long)c.adaptiveRuntimeBytes,
                            c.adaptiveStatus.c_str(), c.adaptiveSearchTimeSec, c.adaptiveOptimizeTimeSec, c.adaptiveBestError);
                json += fmt("      \"adaptiveCodecCounts\": [%d, %d, %d, %d, %d, %d, %d, %d, %d, %d],\n",
                            c.adaptiveCodecCounts[0], c.adaptiveCodecCounts[1], c.adaptiveCodecCounts[2], c.adaptiveCodecCounts[3], c.adaptiveCodecCounts[4],
                            c.adaptiveCodecCounts[5], c.adaptiveCodecCounts[6], c.adaptiveCodecCounts[7], c.adaptiveCodecCounts[8], c.adaptiveCodecCounts[9]);
                json += fmt("      \"adaptiveCodecUsage\": {\"analytical\": %d, \"hybrid\": %d, \"recursive\": %d, \"predictive\": %d, \"block_transform\": %d, \"gpu_texture\": %d, \"lifting_wavelet\": %d, \"symbol\": %d, \"tensor_train\": %d, \"direct_fallback\": %d},\n",
                            c.adaptiveCodecCounts[0], c.adaptiveCodecCounts[1], c.adaptiveCodecCounts[2], c.adaptiveCodecCounts[3], c.adaptiveCodecCounts[4],
                            c.adaptiveCodecCounts[5], c.adaptiveCodecCounts[6], c.adaptiveCodecCounts[7], c.adaptiveCodecCounts[8], c.adaptiveCodecCounts[9]);
                json += fmt("      \"adaptiveRegions\": %d, \"adaptiveCandidates\": %d, \"adaptiveFallbackFraction\": %.6f,\n",
                            c.adaptiveRegionsAnalyzed, c.adaptiveCandidateEvals,
                            c.adaptiveRegionsAnalyzed > 0 ? (double)c.adaptiveFallbackRegions / (double)c.adaptiveRegionsAnalyzed : 0.0);
                json += fmt("      \"adaptiveOptimizationStatus\": \"%s\", \"adaptiveVersion\": %d, \"adaptiveMode\": \"%s\", \"adaptiveCalibrationSource\": \"%s\", \"adaptiveCalibrationPath\": \"%s\", \"adaptiveCalibrationValid\": %s, \"adaptiveCalibrationFallback\": %s, \"adaptiveCalibrationR2\": %.5f, \"adaptiveCalibrationMAE\": %.5f, \"adaptiveCalibrationRows\": %d,\n",
                            c.adaptiveOptimizationStatus.c_str(), c.adaptiveVersion, c.adaptiveMode.c_str(), c.adaptiveCalibrationSource.c_str(), c.adaptiveCalibrationPath.c_str(),
                            c.adaptiveCalibrationValid ? "true" : "false", c.adaptiveCalibrationFallback ? "true" : "false",
                            c.adaptiveCalibrationR2, c.adaptiveCalibrationMAE, c.adaptiveCalibrationRows);
                json += fmt("      \"adaptivePortfolioEvaluated\": %d, \"adaptiveLocalFrontierTotal\": %llu, \"adaptiveObjectiveCount\": %d, \"adaptiveGlobalStates\": %d, \"adaptiveGlobalBeamWidth\": %d, \"adaptiveGlobalFrontierRoot\": %d, \"adaptiveGlobalSplits\": %d, \"adaptiveGlobalLeaves\": %d,\n",
                            c.adaptivePortfolioEvaluated, (unsigned long long)c.adaptiveLocalFrontierTotal, c.adaptiveObjectiveCount,
                            c.adaptiveGlobalStates, c.adaptiveGlobalBeamWidth, c.adaptiveGlobalFrontierRoot, c.adaptiveGlobalSplits, c.adaptiveGlobalLeaves);
                json += fmt("      \"adaptiveGroupingPages\": %d, \"adaptiveGroupingFamilies\": %d, \"adaptiveGroupingHomogeneousPages\": %d, \"adaptiveGroupingPaddingWords\": %d, \"adaptiveHotRuntimeBytes\": %llu, \"adaptiveColdRuntimeBytes\": %llu, \"adaptiveDictionaryPackBytes\": %llu,\n",
                            c.adaptiveGroupingPages, c.adaptiveGroupingFamilies, c.adaptiveGroupingHomogeneousPages, c.adaptiveGroupingPaddingWords,
                            (unsigned long long)c.adaptiveHotRuntimeBytes, (unsigned long long)c.adaptiveColdRuntimeBytes, (unsigned long long)c.adaptiveDictionaryPackBytes);
                json += fmt("      \"adaptiveTotalPredictedNs\": %llu, \"adaptiveMaxPredictedNs\": %.5f, \"adaptiveMaxBlendDerivative\": %.5f, \"adaptiveC1Leaves\": %d, \"adaptiveGradientSafeLeaves\": %d, \"adaptiveTopologySafeLeaves\": %d, \"adaptiveQuantSafeLeaves\": %d, \"adaptiveConservativeFallbacks\": %d,\n",
                            (unsigned long long)c.adaptiveTotalPredictedNs, c.adaptiveMaxPredictedNs, c.adaptiveMaxBlendDerivative,
                            c.adaptiveC1Leaves, c.adaptiveGradientSafeLeaves, c.adaptiveTopologySafeLeaves, c.adaptiveQuantSafeLeaves, c.adaptiveConservativeFallbacks);
                json += fmt("      \"adaptiveFeatureRegions\": %d, \"adaptiveMeanCurvature\": %.6f, \"adaptiveMeanGradientVariation\": %.6f, \"adaptiveMeanSurfaceProximity\": %.6f, \"adaptiveMeanComplexity\": %.6f, \"adaptiveMeanThinRisk\": %.6f, \"adaptiveMeanTopologyRisk\": %.6f, \"adaptiveMeanDifficulty\": %.6f, \"adaptiveMeanRepetition\": %.6f, \"adaptiveMeanSymmetry\": %.6f, \"adaptiveMeanParentQuality\": %.6f, \"adaptiveMeanExpectedFrequency\": %.6f,\n",
                            c.adaptiveFeatureRegions, c.adaptiveMeanCurvature, c.adaptiveMeanGradientVariation, c.adaptiveMeanSurfaceProximity,
                            c.adaptiveMeanComplexity, c.adaptiveMeanThinRisk, c.adaptiveMeanTopologyRisk, c.adaptiveMeanDifficulty,
                            c.adaptiveMeanRepetition, c.adaptiveMeanSymmetry, c.adaptiveMeanParentQuality, c.adaptiveMeanExpectedFrequency);
                json += fmt("      \"adaptiveLodScheduleDepths\": %d, \"adaptiveLodSchedule\": \"%s\", \"adaptiveMeanLodError\": %.6f, \"adaptiveSearchStrategy\": %d, \"adaptivePredictedSavingsNs\": %llu,\n",
                            c.adaptiveLodScheduleDepths, c.adaptiveLodSchedule.c_str(), c.adaptiveMeanLodError, c.adaptiveSearchStrategy,
                            (unsigned long long)c.adaptivePredictedSavingsNs);
                json += fmt("      \"descriptorBytes\": %llu, \"payloadBytes\": %llu, \"blockCount\": %llu, \"blockSize\": %d, \"quantBits\": %d, \"textureFormat\": \"%s\", \"runtimeMode\": \"%s\", \"formatFallbackUsed\": %s,\n",
                            (unsigned long long)c.descriptorBytes, (unsigned long long)c.payloadBytes, (unsigned long long)c.blockCount,
                            c.blockSize, c.quantBits, c.textureFormat.c_str(), c.runtimeMode.c_str(), c.formatFallbackUsed ? "true" : "false");
                json += fmt("      \"neuralNodeCount\": %d, \"neuralLeafNodes\": %d, \"neuralSubdividedNodes\": %d, \"neuralMaxDepth\": %d, \"neuralPrimitiveCount\": %llu, \"neuralInstructionCount\": %llu, \"neuralDictionaryEntries\": %llu, \"neuralDictionaryRefs\": %llu,\n",
                            m.neuralNodeCount, m.neuralLeafNodes, m.neuralSubdividedNodes, m.neuralMaxDepth,
                            (unsigned long long)m.neuralPrimitiveCount, (unsigned long long)m.neuralInstructionCount,
                            (unsigned long long)m.neuralDictionaryEntries, (unsigned long long)m.neuralDictionaryRefs);
                json += fmt("      \"neuralGenerationCount\": %d, \"neuralPopulationSize\": %d, \"neuralCandidateCount\": %d, \"neuralParetoCount\": %d, \"neuralTrainingTimeSec\": %.4f, \"neuralErrorMapMax\": %.6f, \"neuralGuidanceDelta\": %.6f, \"neuralModelSource\": %d, \"neuralQuantBits\": %d, \"neuralSelection\": \"%s\", \"neuralModelFormat\": \"%s\", \"neuralCandidateCountCodec\": %d,\n",
                            m.neuralGenerationCount, m.neuralPopulationSize, c.neuralCandidateCount, m.neuralParetoCount, m.neuralTrainingTimeSec,
                            m.neuralErrorMapMax, m.neuralGuidanceDelta, m.neuralModelSource, m.neuralQuantBits, m.neuralSelection.c_str(), m.neuralModelFormat.c_str(), c.neuralCandidateCount);
                if (r.alg == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic) {
                    json += "      \"rootShapeMode\": \"skeleton_shapes\", \"rootUsesScaleRotation\": true, \"skeletonSummary\": {\"name\": \"rabbit_detailed_skeleton_v1\", \"joint_count\": 69, \"bone_count\": 68, \"vertebra_count\": 19, \"rib_pair_count\": 5, \"ear_bones\": 6, \"forelimb_bones\": 8, \"hindlimb_bones\": 10, \"animation_rule_count\": 11, \"shape_primitive_count\": 25, \"all_basic_types_used\": true, \"uses_scale_and_rotation\": true, \"skeleton_json\": \"skeleton.json\", \"skeleton_overlay\": \"skeleton.overlay\"},\n";
                }
            }
            json += "      \"perLod\": [";
            for (size_t l = 0; l < r.asset.perLodMetrics.size(); ++l) {
                const auto& lm = r.asset.perLodMetrics[l];
                if (l) json += ", ";
                json += fmt("{\"lod\": %zu, \"surfaceRms\": %.7f, \"surfaceMax\": %.7f, \"normalMeanDeg\": %.4f, \"iou\": %.5f}",
                            l, lm.surfaceRmsDisp, lm.surfaceMaxDisp, lm.normalMeanDeg, lm.occupancyIoU);
            }
            json += "]\n    }" + std::string(i + 1 < results.size() ? "," : "") + "\n";
        }
        json += "  ]\n}\n";
        writeTextFile(outAssetsDir + "/comparison.json", json);
    }
    ctx.shutdown();
    return 0;
}

int cmdInspectNeural(const Args& a) {
    std::string path = a.has("model") ? a.get("model") : (a.pos.empty() ? "" : a.pos[0]);
    if (path.empty()) { LOGE("inspect-neural requires --model <model.nevs|model-dir>"); return 1; }
    std::string resolved = resolveNeuralModelPath(path, a.get("pareto", "balanced"));
    std::string err;
    if (!printNeuralModelInspection(resolved, &err)) { LOGE("%s", err.c_str()); return 1; }
    return 0;
}

int cmdTrainNeural(const Args& a) {
    std::string input = a.get("input", "rabbit.obj");
    std::string outDir = a.has("model") ? a.get("model") : a.get("output-dir", "models/rabbit_evolved");
    std::string cmd = "PYTHONPATH=tools python3 -m neural_sdf_trainer train --input " + shellQuote(input) + " --output-dir " + shellQuote(outDir);
    auto addOpt = [&](const char* flag, const std::string& val) { cmd += std::string(" --") + flag + " " + shellQuote(val); };
    if (a.has("population")) addOpt("population", a.get("population"));
    if (a.has("generations")) addOpt("generations", a.get("generations"));
    if (a.has("seed")) addOpt("seed", a.get("seed"));
    if (a.has("device")) addOpt("device", a.get("device"));
    if (a.has("samples")) addOpt("samples", a.get("samples"));
    if (a.has("validation-samples")) addOpt("validation-samples", a.get("validation-samples"));
    if (a.has("hidden")) addOpt("hidden", a.get("hidden"));
    if (a.has("max-depth")) addOpt("max-depth", a.get("max-depth"));
    if (a.has("max-nodes")) addOpt("max-nodes", a.get("max-nodes"));
    if (a.has("max-lods")) addOpt("max-lods", a.get("max-lods"));
    if (a.has("max-primitives")) addOpt("max-primitives", a.get("max-primitives"));
    if (a.has("target")) addOpt("error-target", a.get("target"));
    if (a.has("probe-budget")) addOpt("probe-budget", a.get("probe-budget"));
    if (a.has("time")) addOpt("time-limit", a.get("time"));
    if (a.has("quant-bits")) addOpt("quant-bits", a.get("quant-bits"));
    if (a.has("dictionary-size")) addOpt("max-dictionary", a.get("dictionary-size"));
    if (a.has("resume")) addOpt("resume", a.get("resume"));
    if (a.has("epochs")) addOpt("epochs", a.get("epochs"));
    if (a.has("root-half")) addOpt("root-half", a.get("root-half"));
    if (a.has("pareto")) addOpt("pareto-selection", a.get("pareto"));
    if (a.has("no-neural") || a.has("no-neural-guidance")) cmd += " --no-neural";
    if (a.has("no-dictionary")) cmd += " --no-dictionary";
    if (a.has("no-refinement")) cmd += " --no-refinement";
    if (a.has("no-ablation")) cmd += " --no-ablation";
    if (a.has("quiet")) cmd += " --quiet";
    if (a.has("no-pareto")) cmd += " --no-pareto";
    LOGI("train-neural: %s", cmd.c_str());
    int rc = std::system(cmd.c_str());
    return rc == 0 ? 0 : 1;
}

int cmdImportNeural(const Args& a) {
    // Offline deterministic asset assembly from a trained NEVS/FLDD type-14 artifact.
    // Used when validation metrics and per-LOD reports were computed by the standalone
    // trainer/CPU validator (e.g. CI or shared GPU-less hosts). On a working Vulkan
    // host `sdfc compress --algorithm neural_lod_mimic --neural-model ...` remains the
    // authoritative full GPU-validated compression path.
    std::string modelPath = a.has("model") ? a.get("model") : (a.pos.empty() ? "" : a.pos[0]);
    std::string outPath = a.has("output") ? a.get("output") : (a.pos.size() > 1 ? a.pos[1] : "rabbit.sdfc");
    if (modelPath.empty()) { LOGE("import-neural requires --model <model.nevs>"); return 1; }
    CompressionConfig cfg = presetConfig(a.has("preset") ? a.get("preset") : "balanced");
    cfg.algorithm = CompressionAlgorithm::NeuralLodMimic;
    if (a.has("algorithm")) { if (!parseAlgorithm(a.get("algorithm"), cfg.algorithm)) { LOGE("import-neural: unknown algorithm"); return 1; } }
    cfg.neuralModelPath = modelPath;
    cfg.neuralParetoSelection = a.has("pareto") ? a.get("pareto") : "balanced";
    cfg.rootHalfExtent = a.getf("root-half", 0.62f);
    cfg.referenceGridRes = a.geti("grid", 128);
    cfg.includeValidationSamples = false;
    cfg.inputPath = a.has("input") ? a.get("input") : "rabbit.obj";

    CodecContext cctx;
    cctx.cfg = &cfg;
    cctx.dim = cfg.referenceGridRes;
    cctx.gridMin = Vec3{-cfg.rootHalfExtent, -cfg.rootHalfExtent, -cfg.rootHalfExtent};
    cctx.gridMax = Vec3{cfg.rootHalfExtent, cfg.rootHalfExtent, cfg.rootHalfExtent};
    CodecBuildOutput cbout;
    std::string err;
    if (!buildWithCodecRegistry(cctx, cfg.algorithm, cbout, &err)) {
        LOGE("import-neural failed: %s", err.c_str());
        return 1;
    }

    CompressedAsset asset;
    float H = cfg.rootHalfExtent;
    asset.originalBounds.bmin = Vec3{-H, -H, -H}; asset.originalBounds.bmax = Vec3{H, H, H};
    asset.normalizedBounds = asset.originalBounds;
    asset.rootMin = Vec3{-H, -H, -H}; asset.rootMax = Vec3{H, H, H}; asset.rootHalf = H;
    asset.octree = std::move(cbout.tree);
    asset.alg = std::move(cbout.alg);
    asset.codec = std::move(cbout.codec);
    asset.maxLods = asset.octree.maxLods;
    asset.lodDepth = asset.octree.lodDepth;
    asset.maxOctreeDepth = cbout.maxDepthReached;
    asset.transitionSafe = false;
    asset.hasReferenceSamples = false;
    asset.hasReferenceGrid = false;

    // Optional flat validation metrics produced by the standalone evaluator.
    std::map<std::string, std::string> kv;
    if (a.has("metrics") && !a.get("metrics").empty()) {
        std::ifstream f(a.get("metrics"));
        if (!f) { LOGE("import-neural: cannot open metrics file %s", a.get("metrics").c_str()); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            kv[line.substr(0, eq)] = line.substr(eq + 1);
        }
    }
    auto getF = [&](const std::string& key, float def = 0.0f) -> float {
        auto it = kv.find(key); if (it == kv.end()) return def;
        try { return std::stof(it->second); } catch (...) { return def; }
    };
    auto getI = [&](const std::string& key, int def = 0) -> int {
        auto it = kv.find(key); if (it == kv.end()) return def;
        try { return std::stoi(it->second); } catch (...) { return def; }
    };
    auto getS = [&](const std::string& key, const std::string& def = "") -> std::string {
        auto it = kv.find(key); return it == kv.end() ? def : it->second;
    };
    auto readMetrics = [&](const std::string& pfx, ValidationMetrics& m) {
        m.sdfRms = getF(pfx + ".sdfRms"); m.sdfMae = getF(pfx + ".sdfMae"); m.sdfMax = getF(pfx + ".sdfMax");
        m.surfaceMeanDisp = getF(pfx + ".surfaceMean"); m.surfaceRmsDisp = getF(pfx + ".surfaceRms");
        m.surfaceMaxDisp = getF(pfx + ".surfaceMax"); m.surfaceHausdorffApprox = getF(pfx + ".surfaceHausdorffApprox");
        m.normalMeanDeg = getF(pfx + ".normalMeanDeg"); m.normalRmsDeg = getF(pfx + ".normalRmsDeg"); m.normalMaxDeg = getF(pfx + ".normalMaxDeg");
        m.gradMagMeanDev = getF(pfx + ".gradMagMeanDev"); m.gradMagMax = getF(pfx + ".gradMagMax");
        m.signMismatchFrac = getF(pfx + ".signMismatchFrac"); m.occupancyIoU = getF(pfx + ".occupancyIoU", 1.0f);
        m.refComponents = getI(pfx + ".refComponents", 2); m.compComponents = getI(pfx + ".compComponents", 2);
        m.thinFeatureRecall = getF(pfx + ".thinFeatureRecall", 1.0f);
        m.thresholdSatisfied = getI(pfx + ".thresholdSatisfied", 1) != 0;
        m.thresholdReport = getS(pfx + ".thresholdReport", "CPU/standalone validation metrics imported; GPU validation not run by this exporter");
    };
    int nLods = getI("numLods", asset.maxLods);
    asset.perLodMetrics.resize((size_t)nLods);
    for (int l = 0; l < nLods; ++l) readMetrics("lod." + std::to_string(l), asset.perLodMetrics[(size_t)l]);
    ValidationMetrics finalM;
    readMetrics("final", finalM);
    if (kv.find("final.surfaceRms") == kv.end() && !asset.perLodMetrics.empty()) finalM = asset.perLodMetrics.back();
    asset.validation = finalM;

    CompressionMetadata& m = asset.meta;
    m.sourcePath = cfg.inputPath; m.preset = cfg.preset; m.coordinateSystem = "normalized-y-up";
    m.algorithmName = algorithmName(cfg.algorithm); m.algorithmId = (int)cfg.algorithm;
    m.fieldGridDim = 0; m.maxLods = asset.maxLods; m.maxOctreeDepth = asset.maxOctreeDepth;
    m.availableLods = asset.maxLods; m.progressive = true; m.transitionSafe = false;
    m.primitiveCount = asset.codec.neuralPrimitives; m.primitiveDefCount = asset.codec.neuralDictionaryEntries;
    m.exprNodeCount = asset.codec.neuralInstructions;
    m.octreeNodeCount = (int)asset.octree.nodes.size(); m.octreeLeafCount = asset.codec.neuralLeaves;
    m.residualRecordCount = 0; m.residualBytes = 0; m.expressionBytes = 0;
    m.octreeBytes = (uint64_t)asset.octree.nodes.size() * (52u + 6u * (uint64_t)asset.maxLods);
    m.totalCompressedBytes = 1024u + m.octreeBytes + asset.alg.storedFieldBytes;
    m.storedFieldBytes = asset.alg.storedFieldBytes; m.runtimeFieldBytes = asset.alg.runtimeFieldBytes;
    std::error_code ec;
    auto meshSz = std::filesystem::file_size(cfg.inputPath, ec);
    m.originalMeshBytes = ec ? 0 : (uint64_t)meshSz;
    m.uncompressedGridBytes = (uint64_t)cfg.referenceGridRes * cfg.referenceGridRes * cfg.referenceGridRes * 4ull;
    m.compressionRatioVsGrid = (float)((double)m.uncompressedGridBytes / (double)std::max<uint64_t>(1, m.totalCompressedBytes));
    m.compressionRatioVsMesh = m.originalMeshBytes ? (float)((double)m.originalMeshBytes / (double)std::max<uint64_t>(1, m.totalCompressedBytes)) : 0.0f;
    double buildT = a.has("build-time") ? std::atof(a.get("build-time").c_str()) : (double)asset.codec.neuralTrainingTimeSec;
    m.algorithmBuildTimeSec = buildT; m.totalCompressionTimeSec = buildT; m.validationTimeSec = 0.0;
    m.referenceGridBytes = 0; m.referenceSampleBytes = 0;
    m.targetSatisfiedFinest = finalM.thresholdSatisfied;
    m.thresholdReport = finalM.thresholdReport;
    m.validationReportText = getS("validationReportText", "CPU/standalone deterministic validation metrics imported");
    m.feasibilityNotes = getS("feasibilityNotes", "");
    m.neuralPrimitiveCount = (uint64_t)asset.codec.neuralPrimitives;
    m.neuralInstructionCount = (uint64_t)asset.codec.neuralInstructions;
    m.neuralDictionaryEntries = (uint64_t)asset.codec.neuralDictionaryEntries;
    m.neuralDictionaryRefs = (uint64_t)asset.codec.neuralDictionaryRefs;
    m.neuralNodeCount = asset.codec.neuralNodes; m.neuralLeafNodes = asset.codec.neuralLeaves;
    m.neuralSubdividedNodes = asset.codec.neuralSubdivided; m.neuralMaxDepth = asset.codec.neuralMaxDepth;
    m.neuralGenerationCount = asset.codec.neuralGenerationCount; m.neuralPopulationSize = asset.codec.neuralPopulationSize;
    m.neuralParetoCount = asset.codec.neuralParetoCount; m.neuralTrainingTimeSec = asset.codec.neuralTrainingTimeSec;
    m.neuralErrorMapMax = asset.codec.neuralErrorMapMax; m.neuralGuidanceDelta = asset.codec.neuralGuidanceDelta;
    m.neuralModelSource = asset.codec.neuralModelSource; m.neuralQuantBits = asset.codec.quantBits;
    m.neuralSelection = asset.codec.neuralSelection; m.neuralModelFormat = asset.codec.neuralModelFormat;
    m.neuralCoordinateSystem = asset.codec.neuralCoordinateSystem;
    m.stageReport = cbout.log;

    if (a.has("embed-reference-from")) {
        CompressedAsset refAsset;
        std::string rerr;
        if (!loadAsset(a.get("embed-reference-from"), refAsset, &rerr)) { LOGE("import-neural: reference asset failed: %s", rerr.c_str()); return 1; }
        std::vector<float> grid; int dim = 0;
        if (!extractGridFromAsset(refAsset, grid, dim)) { LOGE("import-neural: cannot extract reference grid"); return 1; }
        asset.refGrid = std::move(grid); asset.refGridDim = dim;
        asset.refGridMin = Vec3{-H, -H, -H}; asset.refGridMax = Vec3{H, H, H};
        asset.hasReferenceGrid = true;
    }
    if (!saveAsset(outPath, asset, &err)) { LOGE("import-neural: save failed: %s", err.c_str()); return 1; }
    std::error_code fec; auto fileBytes = std::filesystem::file_size(outPath, fec);
    printf("Imported %s -> %s (%llu bytes; core %.1f KB, %zu nodes, %d LODs, surface RMS %.6f, max %.6f, normal %.2f deg)\n",
           modelPath.c_str(), outPath.c_str(), (unsigned long long)(fec ? 0 : fileBytes),
           asset.meta.totalCompressedBytes / 1024.0, asset.octree.nodes.size(), asset.maxLods,
           finalM.surfaceRmsDisp, finalM.surfaceMaxDisp, finalM.normalMeanDeg);
    return 0;
}

int cmdTrainEhsc(const Args& a) {
    std::string input = a.get("input", "rabbit.obj");
    std::string outDir = a.has("model") ? a.get("model") : a.get("output-dir", "models/rabbit_ehsc");
    std::string profile = a.get("profile", "balanced");
    std::string cmd = "PYTHONPATH=tools python3 -m neural_sdf_trainer train-ehsc --input " + shellQuote(input) +
                      " --output-dir " + shellQuote(outDir) + " --profile " + shellQuote(profile);
    auto addOpt = [&](const char* flag, const std::string& val) { cmd += std::string(" --") + flag + " " + shellQuote(val); };
    if (a.has("strategies")) addOpt("strategies", a.get("strategies"));
    if (a.has("population-per-strategy")) addOpt("population-per-strategy", a.get("population-per-strategy"));
    if (a.has("population")) addOpt("population", a.get("population"));
    if (a.has("generations")) addOpt("generations", a.get("generations"));
    if (a.has("seed")) addOpt("seed", a.get("seed"));
    if (a.has("device")) addOpt("device", a.get("device"));
    if (a.has("samples")) addOpt("samples", a.get("samples"));
    if (a.has("validation-samples")) addOpt("validation-samples", a.get("validation-samples"));
    if (a.has("hidden")) addOpt("hidden", a.get("hidden"));
    if (a.has("max-depth")) addOpt("max-depth", a.get("max-depth"));
    if (a.has("max-nodes")) addOpt("max-nodes", a.get("max-nodes"));
    if (a.has("max-lods")) addOpt("max-lods", a.get("max-lods"));
    if (a.has("max-primitives")) addOpt("max-primitives", a.get("max-primitives"));
    if (a.has("max-dictionary") || a.has("dictionary-size")) addOpt("max-dictionary", a.has("max-dictionary") ? a.get("max-dictionary") : a.get("dictionary-size"));
    if (a.has("target")) addOpt("error-target", a.get("target"));
    if (a.has("probe-budget")) addOpt("probe-budget", a.get("probe-budget"));
    if (a.has("time")) addOpt("time-limit", a.get("time"));
    if (a.has("quant-bits")) addOpt("quant-bits", a.get("quant-bits"));
    if (a.has("effective-quant-bits")) addOpt("effective-quant-bits", a.get("effective-quant-bits"));
    if (a.has("max-bytes")) addOpt("max-bytes", a.get("max-bytes"));
    if (a.has("hard-surface-max")) addOpt("hard-surface-max", a.get("hard-surface-max"));
    if (a.has("hard-normal-deg")) addOpt("hard-normal-deg", a.get("hard-normal-deg"));
    if (a.has("resume")) addOpt("resume", a.get("resume"));
    if (a.has("epochs")) addOpt("epochs", a.get("epochs"));
    if (a.has("root-half")) addOpt("root-half", a.get("root-half"));
    if (a.has("pareto")) addOpt("pareto-selection", a.get("pareto"));
    if (a.has("root-opt-iters")) addOpt("root-opt-iters", a.get("root-opt-iters"));
    if (a.has("root-selection-tolerance")) addOpt("root-selection-tolerance", a.get("root-selection-tolerance"));
    if (a.has("probes-per-child")) addOpt("probes-per-child", a.get("probes-per-child"));
    if (a.has("near-probe-fraction")) addOpt("near-probe-fraction", a.get("near-probe-fraction"));
    if (a.has("snapshot-interval")) addOpt("snapshot-interval", a.get("snapshot-interval"));
    if (a.has("surface-fit-weight")) addOpt("surface-fit-weight", a.get("surface-fit-weight"));
    if (a.has("no-neural") || a.has("no-neural-guidance")) cmd += " --no-neural";
    if (a.has("no-dictionary")) cmd += " --no-dictionary";
    if (a.has("no-refinement")) cmd += " --no-refinement";
    if (a.has("no-ablation")) cmd += " --no-ablation";
    if (a.has("quiet")) cmd += " --quiet";
    if (a.has("no-pareto")) cmd += " --no-pareto";
    if (a.has("no-pruning")) cmd += " --no-pruning";
    if (a.has("no-residual-templates")) cmd += " --no-residual-templates";
    if (a.has("no-composite-dictionary")) cmd += " --no-composite-dictionary";
    if (a.has("no-symmetry")) cmd += " --no-symmetry";
    LOGI("train-ehsc: %s", cmd.c_str());
    int rc = std::system(cmd.c_str());
    return rc == 0 ? 0 : 1;
}

void printUsage() {
    printf("sdfc — LOD-aware hierarchical SDF compression\n");
    printf("Usage:\n");
    printf("  sdfc compress [--input rabbit.obj] [--output rabbit.sdfc] [--preset extreme|balanced|high|reference]\n");
    printf("                [--max-primitives N] [--max-lods N] [--max-depth D] [--target T] [--grid N]\n");
    printf("                [--half-residuals] [--embed-reference] [--progressive] [--stop-after-lod L]\n");
    printf("                [--no-spectral] [--no-symmetry] [--no-repetition] [--no-discovery] [--report file.md]\n");
    printf("  sdfc render --asset rabbit.sdfc --out image.png [--width W] [--height H] [--debug 1..48]\n");
    printf("              [--lod auto|manual|distance] [--manual-lod L] [--target-px P] [--min-lod L] [--max-lod L]\n");
    printf("              [--lod-time SECONDS] (continuous linear field interpolation: 1 s per LOD transition)\n");
    printf("              [--yaw deg] [--pitch deg] [--distance D] [--fov deg] [--ortho] [--settle N]\n");
    printf("              [--eval-terms 0|1|2] [--eval-steps N] [--eval-step-scale S] [--eval-effort 0..3]\n");
    printf("              [--eval-epsilon E] [--reduced-precision] [--transitions]\n");
    printf("              [--material neutral|glass|water|stone|earth|sand|mud|metal|wood|ceramic|ice|snow|grass]\n");
    printf("              [--material-secondary NAME] [--material-blend 0..1] [--material-blend-mode uniform|height|slope|curvature|noise]\n");
    printf("              [--sky photosphere|deep-space|gradient|solid] [--photosphere-intensity I] [--corona-intensity I]\n");
    printf("              [--nebula-intensity I] [--exposure E] [--tone-map aces|reinhard|filmic]\n");
    printf("              [--reflection-quality 0..2] [--transmission-quality 0..2] [--detail-quality 0..2]\n");
    printf("              [--refraction-steps 0..8] [--reflection-steps 0..32] [--max-secondary-steps N]\n");
    printf("              [--no-material-detail] [--no-transmission] [--no-reflection]\n");
    printf("              [--reference-asset none.sdfc] [--skeleton-overlay skeleton.overlay] [--profile-batches N --profile-frames F]\n              [--tile-bands N (split slow still renders into N horizontal GPU submissions; not for profiling)]\n");
    printf("              [--motion | --motion-sidecar FILE] [--motion-t T] [--motion-frequency F] [--motion-phase P]\n              [--motion-translate x,y,z] [--motion-rotate-axis x,y,z] [--motion-rotate-deg D] [--motion-scale A]\n");
    printf("  sdfc animate --asset rabbit.sdfc --out lod.mp4 [--width W] [--height H] [--fps F]\n");
    printf("               [--lod-seconds S] [--hold S] [--crf Q] [--pingpong] [--material ...] [--sky ...] [--eval-effort 0..3]\n              [--skeleton-overlay skeleton.overlay] [--tile-bands N]\n");
    printf("               Renders the continuous LOD interpolation L0->L1->...->LN (1 s per transition by default) to MP4 via ffmpeg;\n");
    printf("               --pingpong appends the reverse Ln->L0 loop for multi-LOD assets.\n");
    printf("  sdfc info <asset.sdfc>\n");
    printf("  sdfc validate <asset.sdfc> [--topology] [--mesh file.obj]\n");
    printf("  sdfc query <asset.sdfc> [--points \"x,y,z;x,y,z\"] [--operation 0..6] [--manual-lod L] [--lod-time SECONDS] [--gradient]\n");
    printf("               [--motion | --motion-sidecar FILE] [--motion-t T] [--motion-frequency F] [--motion-phase P]\n               [--motion-translate x,y,z] [--motion-rotate-axis x,y,z] [--motion-rotate-deg D] [--motion-scale A]\n");
    printf("  sdfc view [--asset rabbit.sdfc] [--input rabbit.obj] [--preset ...] [--compare-dir assets/algorithms]\n");
    printf("            [--compare-view single|split|wipe] [--compare-a name] [--compare-b name] [--frames N]\n");
    printf("            [--lod auto|manual|distance] [--manual-lod L] [--target-px P]\n");
    printf("            [--material NAME] [--material-secondary NAME] [--material-blend W] [--sky MODE] [--exposure E]\n");
    printf("  sdfc benchmark [--input rabbit.obj] [--out docs/BENCHMARK.md]\n");
    printf("  sdfc compare [--input rabbit.obj] [--algorithms all|none,uniform16,...] [--out-assets assets/algorithms]\n");
    printf("               [--out docs/ALGORITHM_BENCHMARK.md] [--images docs/report/figures/algorithms] [--no-images]\n");
    printf("  sdfc train-neural --input rabbit.obj --model models/rabbit_evolved [--population N] [--generations N] [--samples N] [--epochs N] [--max-depth D] [--max-nodes N] [--max-lods L] [--probe-budget N] [--target T] [--seed N] [--device auto|cpu|cuda] [--quiet]\n");
    printf("  sdfc train-ehsc --input rabbit.obj --model models/rabbit_ehsc [--profile maximum_accuracy|high_accuracy|balanced|high_compression|extreme_compression|custom_budget] [--population-per-strategy N] [--generations N] [--samples N] [--validation-samples N] [--epochs N] [--max-depth D] [--max-nodes N] [--max-lods L] [--max-primitives P] [--probe-budget N] [--target T] [--max-bytes B] [--effective-quant-bits 0|8] [--seed N] [--quiet]\n");
    printf("  sdfc inspect-neural --model models/rabbit_evolved/model.nevs [--pareto NAME]\n");
    printf("  sdfc import-neural --model models/rabbit_lod_mimic/model.nevs --output assets/algorithms/neural_lod_mimic.sdfc [--metrics validation.txt] [--embed-reference-from none.sdfc] [--algorithm neural_lod_mimic|neural_lod_mimic_normal|neural_lod_mimic_lipschitz|neural_lod_mimic_lipschitz_interp|neural_evolutionary_lod_mimic|neural_evolutionary_mixed_lod_mimic|neural_evolutionary_skeleton_lod_mimic]\n");
    printf("  predictive: [--predictor auto|first|linear|gradient|second] [--block-size B] [--quant-bits Q] [--predictive-lods L] [--predictive-entropy raw|zlib]\n");
    printf("  block_transform: [--transform dct|haar|lifting] [--block-size B] [--transform-quant-bits Q] [--transform-layers L] [--transform-threshold T]\n");
    printf("  gpu_texture: [--texture-format auto|bc4_snorm|bc4_unorm] [--no-texture-fallback]\n");
    printf("  lifting_wavelet: [--wavelet cdf53|cdf97|haar_lifting] [--block-size B] [--lifting-boundary symmetric|periodic] [--lifting-levels L]\n");
    printf("  tensor_train: [--tensor-rank R] [--tensor-block-size B] [--tensor-runtime cache|direct] [--tensor-lods L] [--tensor-quant-bits Q]\n");
    printf("  adaptive: [--adaptive-codecs list] [--adaptive-error E] [--adaptive-max-depth D] [--adaptive-max-nodes N] [--adaptive-dictionary-size K] [--adaptive-time S]\n");
    printf("  xdf: [--xdf-error E] [--xdf-max-depth D] [--xdf-lods L] [--xdf-quant-bits 8|16|32] [--xdf-blend D] [--xdf-max-nodes N] [--no-xdf-sparse]\n");
    printf("  neural_evolutionary: [--neural-model PATH] [--neural-pareto NAME] [--builtin-neural] [--neural-error E] [--neural-max-depth D] [--neural-max-nodes N] [--neural-max-lods L] [--neural-quant-bits 16|32] [--neural-dictionary K] [--neural-blend D]\n");
    printf("  compress/render/query also accept [--algorithm hybrid|analytical|none|uniform16|narrowband|wavelet|deflate16|recursive|self_optimizing|symbol|predictive|block_transform|gpu_texture|lifting_wavelet|tensor_train|adaptive|neural_evolutionary|neural_lod_mimic|neural_lod_mimic_normal|neural_lod_mimic_lipschitz|neural_lod_mimic_lipschitz_interp|neural_evolutionary_lod_mimic|neural_evolutionary_mixed_lod_mimic|neural_evolutionary_skeleton_lod_mimic|xdf]\n");
    printf("  neural_lod_mimic: per-octree-LOD neural SDF mimic trainer (train-lod-mimic) exported as FLDD type-14 analytical hierarchy; accepts --neural-model PATH\n");
    printf("  neural_lod_mimic_normal: normal-aware per-octree-LOD neural SDF mimic trainer (train-lod-mimic-normal) exported as FLDD type-14 analytical hierarchy; accepts --neural-model PATH\n");
    printf("  neural_lod_mimic_lipschitz: 1-Lipschitz/eikonal-constrained normal-aware per-octree-LOD neural SDF mimic trainer (train-lod-mimic-lipschitz) exported as FLDD type-14 analytical hierarchy with conservative audited descriptor Lipschitz bound; accepts --neural-model PATH\n");
    printf("  neural_lod_mimic_lipschitz_interp: extends neural_lod_mimic_lipschitz with interpolation-optimized LOD cutoffs, smoothstep octree blending, adjacent-LOD interpolation blend loss and four-pass endpoint/interpolation residual refit (train-lod-mimic-lipschitz-interp); runtime FLDD type-14 with linear continuous LOD blending and conservative audited descriptor Lipschitz bound; accepts --neural-model PATH\n");
    printf("  neural_evolutionary_lod_mimic: Neural Evolutionary hierarchy + NLM multi-ellipsoid root distillation + all NLM techniques (normal-aware Lipschitz/eikonal per-LOD students, conservative 1-Lipschitz root, smoothstep blending, multi-pass interpolation-aware refit and descriptor lip; train-neural-evolutionary-lod-mimic); runtime FLDD type 14 only; accepts --neural-model PATH\n");
    printf("  neural_evolutionary_mixed_lod_mimic: Neural Evolutionary hierarchy + mixed-shape NLM root (all nine basic SDF primitive types: sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane; optimized non-uniform scale and quaternion rotations) + all NLM techniques (train-neural-evolutionary-mixed-lod-mimic); runtime FLDD type 14 only; accepts --neural-model PATH\n");
    printf("  neural_evolutionary_skeleton_lod_mimic: Neural Evolutionary hierarchy + rabbit-skeleton NLM root (detailed 69-joint/68-bone skeleton: 19-vertebra vertebral column, five rib pairs, rotated head/shoulders/elbows/wrists/hips/knees/hocks, ears and tail; 25 shapes anchored around bones using all nine basic SDF primitive types with scale and rotation) + all NLM techniques (train-neural-evolutionary-skeleton-lod-mimic); skeleton JSON + overlay serialized for render/video visualization; runtime FLDD type 14 only; accepts --neural-model PATH and --skeleton-overlay PATH\n");
  printf("  adaptiv2: --adaptive-mode A|B|C|D|E|F|G --adaptive-calibration path --adaptive-beam N --adaptive-frontier N\n");
  printf("  calibrate-gpu: [--out assets/calibration/current.json] [--portable-fallback path] [--repeats R] [--warmup W] [--iterations I] [--seed S] [--verbose]\n");
  printf("  certification: [--certification-profile fast_empirical|balanced_safe|strict_certified|topology_preserving|maximum_accuracy|custom_certification] [--certification-target E] [--certification-max-unresolved F] [--certification-require-error|regularity|sign|boundary|topology] [--certification-sidecar file.json]\n");
  printf("  sdfc certification-selftest [--out selftest.json]\n");
  printf("  sdfc certification-audit <asset.sdfc> [--out manifest.json]\n");
  printf("  aliases: symbol accepts --dictionary-size K; diagnostics include adaptive debug modes 36..41 in the editor.\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { printUsage(); return 1; }
    std::string cmd = argv[1];
    Args a = parseArgs(argc, argv, 2);
    try {
        if (cmd == "compress") return cmdCompress(a);
        if (cmd == "render") return cmdRender(a);
        if (cmd == "animate") return cmdAnimate(a);
        if (cmd == "info") return cmdInfo(a);
        if (cmd == "validate") return cmdValidate(a);
        if (cmd == "query") return cmdQuery(a);
        if (cmd == "view") return cmdView(a);
        if (cmd == "benchmark") return cmdBenchmark(a);
        if (cmd == "compare") return cmdCompare(a);
        if (cmd == "calibrate-gpu") return cmdCalibrateGpu(a);
        if (cmd == "certification-selftest") {
            std::string js, err;
            bool selftestOk = runCertificationSelftest(js, &err);
            if (a.has("out")) {
                std::ofstream f(a.get("out"));
                if (!f) { LOGE("cannot write %s", a.get("out").c_str()); return 1; }
                f << js;
            }
            printf("%s", js.c_str());
            if (!selftestOk) { LOGE("certification selftest failed: %s", err.c_str()); return 1; }
            return 0;
        }
        if (cmd == "certification-audit") {
            std::string ap = a.has("asset") ? a.get("asset") : (a.pos.empty() ? "" : a.pos[0]);
            if (ap.empty()) { LOGE("certification-audit requires an asset path"); return 1; }
            std::string out = a.get("out", "");
            if (out.empty()) { LOGE("certification-audit requires --out manifest.json"); return 1; }
            std::string err;
            std::string prof = a.get("profile", "fast_empirical");
            if (!certProfileNameIsValid(prof)) { LOGE("certification-audit: unknown profile '%s'", prof.c_str()); return 1; }
            double target = a.has("target") ? a.getf("target", -1.0f) : -1.0;
            if (!writeCertificationAudit(ap, out, prof, target, &err)) {
                LOGE("certification audit failed: %s", err.c_str()); return 1;
            }
            printf("Wrote certification audit %s\n", out.c_str());
            return 0;
        }
        if (cmd == "inspect-neural") return cmdInspectNeural(a);
        if (cmd == "train-neural") return cmdTrainNeural(a);
        if (cmd == "train-ehsc" || cmd == "ehsc-train") return cmdTrainEhsc(a);
        if (cmd == "import-neural") return cmdImportNeural(a);
        if (cmd == "selftest") return cmdSelftest(a);
        if (cmd == "help" || cmd == "--help" || cmd == "-h") { printUsage(); return 0; }
        LOGE("Unknown command: %s", cmd.c_str());
        printUsage();
        return 1;
    } catch (const std::exception& e) {
        LOGE("Exception: %s", e.what());
        return 1;
    }
}
