#pragma once
// Render-only Photosphere & Material Lab configuration and its exact GPU buffer layout.
// This data is never part of the compressed .sdfc geometry format.
#include "Materials.hpp"
#include <cmath>
#include <cstring>
#include <cstddef>

namespace sdfc {

static constexpr int kMaxSecondaryStepsDefault = 48;
static constexpr int kMaxRefractionSteps = 8;
static constexpr int kMaxReflectionSteps = 32;

struct RenderLabConfig {
    // Environment / background
    bool environmentEnabled = true;
    int backgroundMode = 0; // 0 photosphere, 1 deep space, 2 simple gradient, 3 solid
    bool photosphereEnabled = true;
    int toneMapMode = 0;    // 0 ACES, 1 Reinhard, 2 Filmic

    // Material / quality switches
    bool materialsEnabled = true;
    bool proceduralDetail = true;
    bool transmissionEnabled = true;
    bool reflectionEnabled = true;
    bool shadowEnabled = true;
    int detailQuality = 2;        // 0 off, 1 medium, 2 high
    int reflectionQuality = 2;    // 0 off, 1 environment approximation, 2 bounded traced reflection
    int transmissionQuality = 2;  // 0 off, 1 thin one-step preview, 2 multi-step traversal
    int maxSecondarySteps = kMaxSecondaryStepsDefault;
    int refractionSteps = 4;      // 0 disabled, 1 single step, 2..8 multi-step refraction interfaces
    int reflectionSteps = 8;      // 0 environment approximation only, 1..32 traced reflection bounces

    // Material mixer
    bool mixEnabled = false;
    int blendMode = 0; // 0 uniform, 1 height, 2 slope, 3 curvature, 4 noise
    float blendWeight = 0.0f;
    float blendTransitionWidth = 0.18f;
    float maskScale = 2.5f;
    float maskContrast = 1.0f;
    float maskThreshold = 0.5f;
    float heightThreshold = 0.0f;
    float slopeThreshold = 0.35f;
    float noiseSeed = 0.0f;

    // Key lighting
    Vec3 lightDirection{0.458f, 0.815f, 0.407f}; // unit vector from surface toward light
    Vec3 lightColor{1.0f, 0.93f, 0.82f};
    float lightIntensity = 2.25f;
    float shadowStrength = 0.85f;
    Vec3 ambientColor{0.22f, 0.28f, 0.40f};
    float ambientContribution = 0.38f;

    // Post-processing
    float exposure = 1.05f;
    float backgroundExposure = 1.0f;
    float backgroundIntensity = 1.0f;
    float environmentBrightness = 1.0f;

    // Deep-space background
    Vec3 skyBaseColor{0.008f, 0.012f, 0.035f};
    float nebulaIntensity = 0.68f;
    Vec3 skyDeepColor{0.026f, 0.010f, 0.056f};
    float nebulaScale = 2.4f;
    Vec3 nebulaColorA{0.16f, 0.08f, 0.42f};
    float nebulaContrast = 1.45f;
    Vec3 nebulaColorB{0.48f, 0.10f, 0.36f};
    float dustDensity = 0.65f;
    float starDensity = 0.55f;
    float starBrightness = 1.4f;
    float starSizeVariation = 0.60f;
    Vec3 solidColor{0.05f, 0.08f, 0.14f};

    // Photosphere and corona
    Vec3 starDirection{-0.500f, -0.260f, -0.830f};
    float starAngularRadius = 0.20f; // radians (~12 degrees)
    Vec3 photosphereTint{1.0f, 0.66f, 0.30f};
    float photosphereIntensity = 1.05f;
    float limbDarkening = 0.75f;
    float granulationScale = 16.0f;
    float granulationIntensity = 1.15f;
    float surfaceDetailContrast = 1.20f;
    float coronaIntensity = 0.75f;
    float coronaSize = 1.0f;
    Vec3 coronaColor{1.0f, 0.50f, 0.18f};
    float prominenceIntensity = 0.45f;
    float prominenceDetailScale = 5.0f;

    // Materials
    MaterialParams primaryMaterial = materialPreset((int)MaterialPreset::Neutral);
    MaterialParams secondaryMaterial = materialPreset((int)MaterialPreset::Sand);
};

// Exact GPU-buffer mirror (528 bytes). Every scalar group occupies one 16-byte row.
struct alignas(16) RenderSettingsGpu {
    IVec4 info0;          // x env enabled, y background mode, z photosphere enabled, w tone-map mode
    IVec4 info1;          // x materials enabled, y procedural detail, z transmission enabled, w reflection enabled
    IVec4 quality;        // x detail quality, y reflection quality, z transmission quality, w max secondary steps
    IVec4 info2;          // x shadow enabled, y mixer enabled, z blend mode, w refraction steps
    Vec4 lightingDir;     // xyz direction toward light (normalized), w intensity
    Vec4 lightingColor;   // rgb color, w shadow strength
    Vec4 ambient;         // rgb ambient color, w ambient environment contribution
    Vec4 post;            // x exposure, y background exposure, z background intensity, w environment brightness
    Vec4 skyBase;         // rgb base deep-space color, w nebula intensity
    Vec4 skyDeep;         // rgb gradient deep color, w nebula scale
    Vec4 nebulaColorA;    // rgb, w nebula contrast
    Vec4 nebulaColorB;    // rgb, w dust density
    Vec4 starParams;      // x star density, y star brightness, z star size variation, w reflection steps
    Vec4 solidColor;      // rgb solid background color, w reserved
    Vec4 starDirection;   // xyz photosphere direction (normalized), w angular radius
    Vec4 starColor;       // rgb photosphere tint, w photosphere intensity
    Vec4 starDetail;      // x limb darkening, y granulation scale, z granulation intensity, w surface detail contrast
    Vec4 corona;          // x corona intensity, y corona size, z prominence intensity, w prominence detail scale
    Vec4 coronaColor;     // rgb corona color, w reserved
    Vec4 mixParams;       // x blend weight, y transition width, z mask scale, w mask contrast
    Vec4 mixParams2;      // x mask threshold, y height threshold, z slope threshold, w noise seed
    GpuMaterial materialA;
    GpuMaterial materialB;
};
static_assert(sizeof(RenderSettingsGpu) == 528, "RenderSettingsGpu layout must match GLSL RenderSettings (528 bytes)");
static_assert(offsetof(RenderSettingsGpu, materialA) == 336, "materialA offset must match GLSL std430 layout");
static_assert(offsetof(RenderSettingsGpu, materialB) == 432, "materialB offset must match GLSL std430 layout");

inline RenderSettingsGpu packRenderSettings(const RenderLabConfig& c) {
    RenderSettingsGpu g{};
    g.info0 = IVec4(c.environmentEnabled ? 1 : 0, std::clamp(c.backgroundMode, 0, 3), c.photosphereEnabled ? 1 : 0, std::clamp(c.toneMapMode, 0, 2));
    g.info1 = IVec4(c.materialsEnabled ? 1 : 0, c.proceduralDetail ? 1 : 0, c.transmissionEnabled ? 1 : 0, c.reflectionEnabled ? 1 : 0);
    g.quality = IVec4(std::clamp(c.detailQuality, 0, 2), std::clamp(c.reflectionQuality, 0, 2), std::clamp(c.transmissionQuality, 0, 2), std::clamp(c.maxSecondarySteps, 4, 256));
    bool mixOn = c.mixEnabled && c.blendWeight > 1e-5f && c.primaryMaterial.presetId != -1;
    g.info2 = IVec4(c.shadowEnabled ? 1 : 0, mixOn ? 1 : 0, std::clamp(c.blendMode, 0, 4), std::clamp(c.refractionSteps, 0, kMaxRefractionSteps));
    Vec3 ld = normalize(c.lightDirection);
    if (length(ld) < 1e-4f) ld = Vec3{0.458f, 0.815f, 0.407f};
    g.lightingDir = Vec4(ld, std::max(c.lightIntensity, 0.0f));
    g.lightingColor = Vec4(clampf(c.lightColor.x, 0.0f, 4.0f), clampf(c.lightColor.y, 0.0f, 4.0f), clampf(c.lightColor.z, 0.0f, 4.0f), clampf(c.shadowStrength, 0.0f, 1.0f));
    g.ambient = Vec4(clampf(c.ambientColor.x, 0.0f, 4.0f), clampf(c.ambientColor.y, 0.0f, 4.0f), clampf(c.ambientColor.z, 0.0f, 4.0f), clampf(c.ambientContribution, 0.0f, 4.0f));
    g.post = Vec4(clampf(c.exposure, 0.0f, 10.0f), clampf(c.backgroundExposure, 0.0f, 10.0f), clampf(c.backgroundIntensity, 0.0f, 10.0f), clampf(c.environmentBrightness, 0.0f, 10.0f));
    g.skyBase = Vec4(clampf(c.skyBaseColor.x, 0.0f, 4.0f), clampf(c.skyBaseColor.y, 0.0f, 4.0f), clampf(c.skyBaseColor.z, 0.0f, 4.0f), clampf(c.nebulaIntensity, 0.0f, 4.0f));
    g.skyDeep = Vec4(clampf(c.skyDeepColor.x, 0.0f, 4.0f), clampf(c.skyDeepColor.y, 0.0f, 4.0f), clampf(c.skyDeepColor.z, 0.0f, 4.0f), clampf(c.nebulaScale, 0.05f, 16.0f));
    g.nebulaColorA = Vec4(clampf(c.nebulaColorA.x, 0.0f, 4.0f), clampf(c.nebulaColorA.y, 0.0f, 4.0f), clampf(c.nebulaColorA.z, 0.0f, 4.0f), clampf(c.nebulaContrast, 0.05f, 6.0f));
    g.nebulaColorB = Vec4(clampf(c.nebulaColorB.x, 0.0f, 4.0f), clampf(c.nebulaColorB.y, 0.0f, 4.0f), clampf(c.nebulaColorB.z, 0.0f, 4.0f), clampf(c.dustDensity, 0.0f, 2.0f));
    g.starParams = Vec4(clampf(c.starDensity, 0.0f, 1.0f), clampf(c.starBrightness, 0.0f,8.0f), clampf(c.starSizeVariation, 0.0f, 1.0f), (float)std::clamp(c.reflectionSteps, 0, kMaxReflectionSteps));
    g.solidColor = Vec4(clampf(c.solidColor.x, 0.0f, 4.0f), clampf(c.solidColor.y, 0.0f, 4.0f), clampf(c.solidColor.z, 0.0f, 4.0f), 0.0f);
    Vec3 sd = normalize(c.starDirection);
    if (length(sd) < 1e-4f) sd = normalize(Vec3{-0.50f, -0.26f, -0.83f});
    g.starDirection = Vec4(sd, std::clamp(c.starAngularRadius, 0.005f, 1.3f));
    g.starColor = Vec4(clampf(c.photosphereTint.x, 0.0f, 4.0f), clampf(c.photosphereTint.y, 0.0f, 4.0f), clampf(c.photosphereTint.z, 0.0f, 4.0f), clampf(c.photosphereIntensity, 0.0f, 10.0f));
    g.starDetail = Vec4(clampf(c.limbDarkening, 0.0f, 1.0f), std::clamp(c.granulationScale, 0.1f, 128.0f), clampf(c.granulationIntensity, 0.0f, 3.0f), clampf(c.surfaceDetailContrast, 0.0f, 4.0f));
    g.corona = Vec4(clampf(c.coronaIntensity, 0.0f, 5.0f), clampf(c.coronaSize, 0.1f, 6.0f), clampf(c.prominenceIntensity, 0.0f, 5.0f), clampf(c.prominenceDetailScale, 0.2f, 40.0f));
    g.coronaColor = Vec4(clampf(c.coronaColor.x, 0.0f, 4.0f), clampf(c.coronaColor.y, 0.0f, 4.0f), clampf(c.coronaColor.z, 0.0f, 4.0f), 0.0f);
    g.mixParams = Vec4(clampf(c.blendWeight, 0.0f, 1.0f), clampf(c.blendTransitionWidth, 0.001f, 2.0f), clampf(c.maskScale, 0.05f, 64.0f), clampf(c.maskContrast, 0.05f, 8.0f));
    g.mixParams2 = Vec4(clampf(c.maskThreshold, 0.0f, 1.0f), clampf(c.heightThreshold, -4.0f, 4.0f), clampf(c.slopeThreshold, 0.0f, 1.0f), c.noiseSeed);
    g.materialA = packMaterial(c.primaryMaterial);
    g.materialB = packMaterial(c.secondaryMaterial);
    return g;
}

inline void resetEnvironmentDefaults(RenderLabConfig& c) {
    RenderLabConfig d;
    c.environmentEnabled = d.environmentEnabled;
    c.backgroundMode = d.backgroundMode;
    c.photosphereEnabled = d.photosphereEnabled;
    c.toneMapMode = d.toneMapMode;
    c.exposure = d.exposure;
    c.backgroundExposure = d.backgroundExposure;
    c.backgroundIntensity = d.backgroundIntensity;
    c.environmentBrightness = d.environmentBrightness;
    c.skyBaseColor = d.skyBaseColor;
    c.nebulaIntensity = d.nebulaIntensity;
    c.skyDeepColor = d.skyDeepColor;
    c.nebulaScale = d.nebulaScale;
    c.nebulaColorA = d.nebulaColorA;
    c.nebulaContrast = d.nebulaContrast;
    c.nebulaColorB = d.nebulaColorB;
    c.dustDensity = d.dustDensity;
    c.starDensity = d.starDensity;
    c.starBrightness = d.starBrightness;
    c.starSizeVariation = d.starSizeVariation;
    c.solidColor = d.solidColor;
    c.starDirection = d.starDirection;
    c.starAngularRadius = d.starAngularRadius;
    c.photosphereTint = d.photosphereTint;
    c.photosphereIntensity = d.photosphereIntensity;
    c.limbDarkening = d.limbDarkening;
    c.granulationScale = d.granulationScale;
    c.granulationIntensity = d.granulationIntensity;
    c.surfaceDetailContrast = d.surfaceDetailContrast;
    c.coronaIntensity = d.coronaIntensity;
    c.coronaSize = d.coronaSize;
    c.coronaColor = d.coronaColor;
    c.prominenceIntensity = d.prominenceIntensity;
    c.prominenceDetailScale = d.prominenceDetailScale;
}

inline void resetLightingDefaults(RenderLabConfig& c) {
    RenderLabConfig d;
    c.lightDirection = d.lightDirection;
    c.lightColor = d.lightColor;
    c.lightIntensity = d.lightIntensity;
    c.shadowStrength = d.shadowStrength;
    c.shadowEnabled = d.shadowEnabled;
    c.ambientColor = d.ambientColor;
    c.ambientContribution = d.ambientContribution;
}

inline void resetMixerDefaults(RenderLabConfig& c) {
    RenderLabConfig d;
    c.mixEnabled = d.mixEnabled;
    c.blendMode = d.blendMode;
    c.blendWeight = d.blendWeight;
    c.blendTransitionWidth = d.blendTransitionWidth;
    c.maskScale = d.maskScale;
    c.maskContrast = d.maskContrast;
    c.maskThreshold = d.maskThreshold;
    c.heightThreshold = d.heightThreshold;
    c.slopeThreshold = d.slopeThreshold;
    c.noiseSeed = d.noiseSeed;
}

} // namespace sdfc
