#ifndef SDFC_RENDER_SETTINGS_GLSL
#define SDFC_RENDER_SETTINGS_GLSL

// Exact mirror of sdfc::RenderSettingsGpu (src/render/RenderSettings.hpp), 528 bytes.
// Every scalar group is laid out as a vec4/ivec4 row (16-byte alignment in std430).
struct Material {
    vec4 albedoRoughness; // rgb albedo, w roughness
    vec4 optical;         // x metallic, y specular, z ior, w transmission
    vec4 absorption;      // rgb absorption/tint color, w absorption strength
    vec4 detail;          // x normal detail strength, y detail scale, z detail intensity, w emission
    vec4 coat;            // x clearcoat, y clearcoat roughness, z anisotropy, w subsurface
    vec4 emissionType;    // rgb emission color, w material preset/pattern id
};

struct RenderSettings {
    ivec4 info0;        // x env enabled, y background mode, z photosphere enabled, w tone-map mode
    ivec4 info1;        // x materials enabled, y procedural detail, z transmission enabled, w reflection enabled
    ivec4 quality;      // x detail quality, y reflection quality, z transmission quality, w max secondary steps
    ivec4 info2;        // x shadow enabled, y mixer enabled, z blend mode, w refraction steps 0..8
    vec4 lightingDir;   // xyz direction toward light, w intensity
    vec4 lightingColor; // rgb light color, w shadow strength
    vec4 ambient;       // rgb ambient color, w ambient environment contribution
    vec4 post;          // x exposure, y background exposure, z background intensity, w environment brightness
    vec4 skyBase;       // rgb base color, w nebula intensity
    vec4 skyDeep;       // rgb deep gradient color, w nebula scale
    vec4 nebulaColorA;  // rgb nebula color A, w nebula contrast
    vec4 nebulaColorB;  // rgb nebula color B, w dust density
    vec4 starParams;    // x density, y brightness, z size variation, w traced reflection steps 0..32
    vec4 solidColor;    // rgb solid background color, w reserved
    vec4 starDirection; // xyz photosphere direction, w angular radius
    vec4 starColor;     // rgb photosphere tint, w photosphere intensity
    vec4 starDetail;    // x limb darkening, y granulation scale, z granulation intensity, w surface detail contrast
    vec4 corona;        // x corona intensity, y corona size, z prominence intensity, w prominence detail scale
    vec4 coronaColor;   // rgb corona color, w reserved
    vec4 mixParams;     // x blend weight, y transition width, z mask scale, w mask contrast
    vec4 mixParams2;    // x mask threshold, y height threshold, z slope threshold, w noise seed
    Material materialA;
    Material materialB;
};

layout(std430, binding = 14) readonly buffer RenderSettingsBuffer { RenderSettings gRS; };

#endif
