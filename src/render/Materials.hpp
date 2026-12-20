#pragma once
// Procedural material library for the Photosphere & Material Lab.
// Render-time data only: nothing here is serialized into .sdfc assets.
#include "../core/Math.hpp"
#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>

namespace sdfc {

static constexpr int kMaterialPresetCount = 13;

enum class MaterialPreset : int {
    Neutral = 0,
    Glass = 1,
    Water = 2,
    Stone = 3,
    Earth = 4,
    Sand = 5,
    Mud = 6,
    Metal = 7,
    Wood = 8,
    Ceramic = 9,
    Ice = 10,
    Snow = 11,
    Grass = 12,
    Count = 13
};

// Friendly CPU-facing material definition. Parameters are linear RGB where applicable.
struct MaterialParams {
    Vec3 albedo{0.72f, 0.69f, 0.64f};
    float roughness = 0.55f;
    float metallic = 0.0f;
    float specular = 0.5f;
    float ior = 1.5f;
    float transmission = 0.0f;
    Vec3 absorptionColor{1.0f, 1.0f, 1.0f}; // target transmitted tint; white = no absorption
    float absorptionStrength = 0.0f;
    float normalDetailStrength = 0.0f;
    float detailScale = 4.0f;
    float detailIntensity = 0.0f;
    float emission = 0.0f;
    Vec3 emissionColor{0.0f, 0.0f, 0.0f};
    float clearcoat = 0.0f;
    float clearcoatRoughness = 0.1f;
    float anisotropy = 0.0f;
    float subsurface = 0.0f; // soft scattering approximation for snow/ice/etc.
    int presetId = 0;        // selects the procedural surface-detail pattern family
};

// GPU-facing 96-byte material block. All rows are vec4 to keep std430 layout trivial.
struct alignas(16) GpuMaterial {
    Vec4 albedoRoughness{0.72f, 0.69f, 0.64f, 0.55f}; // rgb albedo, w roughness
    Vec4 optical{0.0f, 0.5f, 1.5f, 0.0f};             // x metallic, y specular, z IOR, w transmission
    Vec4 absorption{1.0f, 1.0f, 1.0f, 0.0f};          // rgb absorption/tint color, w strength
    Vec4 detail{0.0f, 4.0f, 0.0f, 0.0f};              // x normal detail strength, y detail scale, z detail intensity, w emission
    Vec4 coat{0.0f, 0.1f, 0.0f, 0.0f};                // x clearcoat, y clearcoat roughness, z anisotropy, w subsurface
    Vec4 emissionType{0.0f, 0.0f, 0.0f, 0.0f};        // rgb emission color, w material preset/pattern id
};
static_assert(sizeof(GpuMaterial) == 96, "GpuMaterial layout must match GLSL Material (96 bytes)");

inline GpuMaterial packMaterial(const MaterialParams& m) {
    GpuMaterial g;
    g.albedoRoughness = Vec4(clampf(m.albedo.x, 0.0f, 4.0f), clampf(m.albedo.y, 0.0f, 4.0f), clampf(m.albedo.z, 0.0f, 4.0f), clampf(m.roughness, 0.02f, 1.0f));
    g.optical = Vec4(clampf(m.metallic, 0.0f, 1.0f), clampf(m.specular, 0.0f, 1.0f), std::clamp(m.ior, 1.0f, 3.0f), clampf(m.transmission, 0.0f, 1.0f));
    g.absorption = Vec4(clampf(m.absorptionColor.x, 0.001f, 1.0f), clampf(m.absorptionColor.y, 0.001f, 1.0f), clampf(m.absorptionColor.z, 0.001f, 1.0f), clampf(m.absorptionStrength, 0.0f, 20.0f));
    g.detail = Vec4(clampf(m.normalDetailStrength, 0.0f, 1.0f), clampf(m.detailScale, 0.05f, 64.0f), clampf(m.detailIntensity, 0.0f, 2.0f), clampf(m.emission, 0.0f, 20.0f));
    g.coat = Vec4(clampf(m.clearcoat, 0.0f, 1.0f), clampf(m.clearcoatRoughness, 0.02f, 1.0f), clampf(m.anisotropy, 0.0f, 1.0f), clampf(m.subsurface, 0.0f, 1.0f));
    g.emissionType = Vec4(clampf(m.emissionColor.x, 0.0f, 4.0f), clampf(m.emissionColor.y, 0.0f, 4.0f), clampf(m.emissionColor.z, 0.0f, 4.0f), (float)m.presetId);
    return g;
}

inline const char* materialPresetName(int id) {
    static const char* kNames[kMaterialPresetCount] = {
        "neutral", "glass", "water", "stone", "earth", "sand", "mud",
        "metal", "wood", "ceramic", "ice", "snow", "grass"
    };
    if (id < 0 || id >= kMaterialPresetCount) return "neutral";
    return kNames[id];
}

inline const char* materialPresetDescription(int id) {
    static const char* kDesc[kMaterialPresetCount] = {
        "Neutral reference surface", "Clear dielectric glass", "Rippled water with absorption",
        "Layered mineral stone with pores and veins", "Granular earth/soil with cavities",
        "Warm sand with fine grains and ripples", "Dark wet/dry mud with cracks",
        "Brushed metallic surface", "Directional wood grain", "Smooth glazed ceramic",
        "Translucent tinted ice", "Soft diffuse snow", "Organic vegetation cover"
    };
    if (id < 0 || id >= kMaterialPresetCount) return kDesc[0];
    return kDesc[id];
}

inline MaterialParams materialPreset(int id) {
    id = std::clamp(id, 0, kMaterialPresetCount - 1);
    MaterialParams m;
    m.presetId = id;
    switch ((MaterialPreset)id) {
        case MaterialPreset::Neutral:
            m.albedo = {0.72f, 0.69f, 0.64f}; m.roughness = 0.55f; m.specular = 0.5f; m.ior = 1.5f;
            m.transmission = 0.0f; // Basic/neutral material is strictly opaque.
            m.detailScale = 4.0f; m.detailIntensity = 0.0f; m.normalDetailStrength = 0.0f;
            break;
        case MaterialPreset::Glass:
            m.albedo = {0.92f, 0.97f, 0.98f}; m.roughness = 0.035f; m.specular = 0.5f; m.ior = 1.50f;
            m.transmission = 1.0f; m.absorptionColor = {0.72f, 0.90f, 0.86f}; m.absorptionStrength = 0.35f;
            m.normalDetailStrength = 0.10f; m.detailScale = 7.0f; m.detailIntensity = 0.25f;
            m.clearcoat = 0.85f; m.clearcoatRoughness = 0.02f; m.subsurface = 0.05f;
            break;
        case MaterialPreset::Water:
            m.albedo = {0.66f, 0.84f, 0.92f}; m.roughness = 0.04f; m.specular = 0.55f; m.ior = 1.333f;
            m.transmission = 0.92f; m.absorptionColor = {0.38f, 0.78f, 0.92f}; m.absorptionStrength = 0.90f;
            m.normalDetailStrength = 0.38f; m.detailScale = 3.2f; m.detailIntensity = 0.85f;
            m.clearcoat = 1.0f; m.clearcoatRoughness = 0.02f; m.subsurface = 0.08f;
            break;
        case MaterialPreset::Stone:
            m.albedo = {0.46f, 0.43f, 0.39f}; m.roughness = 0.82f; m.specular = 0.35f; m.ior = 1.48f;
            m.normalDetailStrength = 0.55f; m.detailScale = 4.5f; m.detailIntensity = 1.0f;
            break;
        case MaterialPreset::Earth:
            m.albedo = {0.30f, 0.20f, 0.12f}; m.roughness = 0.88f; m.specular = 0.30f; m.ior = 1.45f;
            m.normalDetailStrength = 0.60f; m.detailScale = 5.5f; m.detailIntensity = 1.0f; m.subsurface = 0.02f;
            break;
        case MaterialPreset::Sand:
            m.albedo = {0.74f, 0.58f, 0.34f}; m.roughness = 0.72f; m.specular = 0.38f; m.ior = 1.50f;
            m.normalDetailStrength = 0.32f; m.detailScale = 12.0f; m.detailIntensity = 0.90f; m.subsurface = 0.04f;
            break;
        case MaterialPreset::Mud:
            m.albedo = {0.18f, 0.14f, 0.10f}; m.roughness = 0.55f; m.specular = 0.40f; m.ior = 1.42f;
            m.normalDetailStrength = 0.44f; m.detailScale = 3.8f; m.detailIntensity = 1.0f;
            m.clearcoat = 0.12f; m.clearcoatRoughness = 0.18f; m.subsurface = 0.02f;
            break;
        case MaterialPreset::Metal:
            m.albedo = {0.72f, 0.72f, 0.76f}; m.roughness = 0.22f; m.metallic = 1.0f; m.specular = 0.5f;
            m.normalDetailStrength = 0.18f; m.detailScale = 8.0f; m.detailIntensity = 0.75f; m.anisotropy = 0.65f;
            break;
        case MaterialPreset::Wood:
            m.albedo = {0.46f, 0.29f, 0.16f}; m.roughness = 0.55f; m.specular = 0.40f; m.ior = 1.50f;
            m.normalDetailStrength = 0.30f; m.detailScale = 3.0f; m.detailIntensity = 0.90f;
            m.clearcoat = 0.08f; m.clearcoatRoughness = 0.25f;
            break;
        case MaterialPreset::Ceramic:
            m.albedo = {0.82f, 0.80f, 0.76f}; m.roughness = 0.12f; m.specular = 0.50f; m.ior = 1.58f;
            m.normalDetailStrength = 0.07f; m.detailScale = 10.0f; m.detailIntensity = 0.35f;
            m.clearcoat = 0.55f; m.clearcoatRoughness = 0.06f;
            break;
        case MaterialPreset::Ice:
            m.albedo = {0.72f, 0.86f, 0.95f}; m.roughness = 0.10f; m.specular = 0.50f; m.ior = 1.31f;
            m.transmission = 0.72f; m.absorptionColor = {0.55f, 0.78f, 0.96f}; m.absorptionStrength = 0.75f;
            m.normalDetailStrength = 0.24f; m.detailScale = 6.5f; m.detailIntensity = 0.65f;
            m.clearcoat = 0.35f; m.clearcoatRoughness = 0.08f; m.subsurface = 0.25f;
            break;
        case MaterialPreset::Snow:
            m.albedo = {0.86f, 0.88f, 0.92f}; m.roughness = 0.84f; m.specular = 0.35f; m.ior = 1.31f;
            m.normalDetailStrength = 0.28f; m.detailScale = 9.0f; m.detailIntensity = 0.80f; m.subsurface = 0.45f;
            break;
        case MaterialPreset::Grass:
            m.albedo = {0.16f, 0.36f, 0.12f}; m.roughness = 0.82f; m.specular = 0.32f; m.ior = 1.42f;
            m.normalDetailStrength = 0.34f; m.detailScale = 7.5f; m.detailIntensity = 0.90f; m.subsurface = 0.08f;
            break;
        default: break;
    }
    return m;
}

inline void resetMaterialToPreset(MaterialParams& m, int id) { m = materialPreset(id); }

inline std::string normalizeRenderKey(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (char c : in) {
        if (c == '-' || c == ' ' || c == '/') out.push_back('_');
        else out.push_back((char)std::tolower((unsigned char)c));
    }
    return out;
}

inline bool parseMaterialPreset(const std::string& nameIn, int& outId) {
    std::string n = normalizeRenderKey(nameIn);
    if (n.empty()) return false;
    // Remove common punctuation aliases while keeping names readable.
    for (const char* ch : {".", "(", ")"}) { (void)ch; }
    auto strip = [](std::string s, const std::string& pat) {
        size_t p = 0; while ((p = s.find(pat, p)) != std::string::npos) s.erase(p, pat.size()); return s;
    };
    n = strip(n, "_");
    struct Entry { const char* key; int id; };
    static const Entry kEntries[] = {
        {"neutral", 0}, {"default", 0}, {"none", 0},
        {"glass", 1}, {"crystal", 1}, {"clear", 1},
        {"water", 2}, {"liquid", 2}, {"pond", 2},
        {"stone", 3}, {"rock", 3}, {"granite", 3},
        {"earth", 4}, {"soil", 4}, {"earthsoil", 4}, {"dirt", 4}, {"ground", 4},
        {"sand", 5}, {"sandstone", 5},
        {"mud", 6}, {"muddy", 6}, {"clay", 6},
        {"metal", 7}, {"metallic", 7}, {"steel", 7}, {"iron", 7}, {"brushedmetal", 7},
        {"wood", 8}, {"timber", 8}, {"oak", 8},
        {"ceramic", 9}, {"porcelain", 9}, {"glazed", 9},
        {"ice", 10}, {"frozen", 10},
        {"snow", 11}, {"frost", 11},
        {"grass", 12}, {"vegetation", 12}, {"grassvegetation", 12}, {"plant", 12}, {"moss", 12}
    };
    for (const auto& e : kEntries) if (n == e.key) { outId = e.id; return true; }
    return false;
}

inline bool parseBackgroundMode(const std::string& nameIn, int& outMode) {
    std::string n = normalizeRenderKey(nameIn);
    if (n == "photosphere" || n == "stars" || n == "cosmic" || n == "default") { outMode = 0; return true; }
    if (n == "deep_space" || n == "deepspace" || n == "space" || n == "interstellar") { outMode = 1; return true; }
    if (n == "gradient" || n == "simple_gradient" || n == "simplegradient") { outMode = 2; return true; }
    if (n == "solid" || n == "solid_background" || n == "solidbackground" || n == "flat") { outMode = 3; return true; }
    return false;
}

inline const char* backgroundModeName(int mode) {
    static const char* kNames[4] = {"photosphere", "deep-space", "gradient", "solid"};
    return kNames[std::clamp(mode, 0, 3)];
}

inline bool parseBlendMode(const std::string& nameIn, int& outMode) {
    std::string n = normalizeRenderKey(nameIn);
    if (n == "uniform" || n == "constant") { outMode = 0; return true; }
    if (n == "height" || n == "world_height") { outMode = 1; return true; }
    if (n == "slope" || n == "normal_slope") { outMode = 2; return true; }
    if (n == "curvature") { outMode = 3; return true; }
    if (n == "noise" || n == "procedural" || n == "fbm") { outMode = 4; return true; }
    return false;
}

inline const char* blendModeName(int mode) {
    static const char* kNames[5] = {"uniform", "height", "slope", "curvature", "noise"};
    return kNames[std::clamp(mode, 0, 4)];
}

inline bool parseToneMapMode(const std::string& nameIn, int& outMode) {
    std::string n = normalizeRenderKey(nameIn);
    if (n == "aces" || n == "filmic_aces" || n == "0") { outMode = 0; return true; }
    if (n == "reinhard" || n == "1") { outMode = 1; return true; }
    if (n == "filmic" || n == "uncharted" || n == "2") { outMode = 2; return true; }
    return false;
}

inline const char* toneMapName(int mode) {
    static const char* kNames[3] = {"aces", "reinhard", "filmic"};
    return kNames[std::clamp(mode, 0, 2)];
}

} // namespace sdfc
