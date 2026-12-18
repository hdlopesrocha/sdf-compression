#ifndef SDFC_MATERIALS_GLSL
#define SDFC_MATERIALS_GLSL

#include "render_settings.glsl"
#include "proc_noise.glsl"

const float kPi = 3.14159265359;

struct MaterialDetail {
    vec3 albedoMul;
    float roughAdd;
    vec3 grad; // analytic height-field gradient in material coordinate space
};

MaterialDetail emptyDetail() {
    MaterialDetail d;
    d.albedoMul = vec3(1.0);
    d.roughAdd = 0.0;
    d.grad = vec3(0.0);
    return d;
}

// Material-specific procedural surfaces. All patterns are evaluated from stable 3D
// object/world-space coordinates (no UVs, no mesh tangents, no extra SDF samples) and
// return analytic/derivative-based albedo, roughness and bump-gradient changes.
MaterialDetail sampleMaterialDetail(Material m, vec3 p, int quality) {
    MaterialDetail outD = emptyDetail();
    float inten = m.detail.z;
    float nstr = m.detail.x;
    if (quality <= 0 || (inten <= 0.0001 && nstr <= 0.0001)) return outD;

    float scale = max(m.detail.y, 0.05);
    vec3 q = p * scale;
    int id = int(m.emissionType.w + 0.5);
    int oq = quality >= 2 ? 3 : 2;
    int oq2 = quality >= 2 ? 2 : 1;

    vec3 albedoMul = vec3(1.0);
    float roughAdd = 0.0;
    vec3 grad = vec3(0.0);

    if (id == 0) {
        // Neutral: optional very subtle micro-roughness / surface variation.
        vec4 n = pFbm3Grad(q, oq2);
        albedoMul = vec3(1.0) + vec3(0.08) * (n.x - 0.5) * inten;
        roughAdd = 0.05 * (n.x - 0.5) * inten;
        grad = n.yzw * 0.08;
    } else if (id == 1) {
        // Glass: subtle surface imperfections and sparse micro-scratches.
        vec4 micro = pFbm3Grad(q * 1.3 + vec3(1.2, 4.4, 2.7), oq2);
        float scratch = pNoise3(vec3(q.x * 1.4, q.y * 9.0, q.z * 1.4) + vec3(7.1, 2.3, 5.5));
        scratch = smoothstep(0.72, 0.90, scratch);
        albedoMul = vec3(1.0) + vec3(0.025) * (micro.x - 0.5) * inten - vec3(0.03) * scratch * inten;
        roughAdd = (0.018 * (micro.x - 0.5) + 0.03 * scratch) * inten;
        grad = micro.yzw * 0.12;
        grad.y += scratch * 0.05;
    } else if (id == 2) {
        // Water: smooth multi-scale wave/ripple height field with analytic gradient.
        float low = pFbm3(q * 0.65 + vec3(0.8, 2.2, 1.5), oq2);
        vec3 dir1 = normalize(vec3(1.0, 0.0, 1.0));
        vec3 dir2 = normalize(vec3(-0.6, 0.2, 1.0));
        float ph1 = dot(q, dir1) * 2.6 + low * 3.6;
        float ph2 = dot(q, dir2) * 4.3 + low * 2.4;
        float ph3 = q.y * 2.2 + low * 4.1;
        vec4 micro = pFbm3Grad(q * 1.45 + vec3(3.1, 1.0, 2.2), oq2);
        vec3 waveGrad = dir1 * (2.6 * cos(ph1) * 0.55)
                      + dir2 * (4.3 * cos(ph2) * 0.30)
                      + vec3(0.0, 1.0, 0.0) * (2.2 * cos(ph3) * 0.15);
        albedoMul = vec3(1.0) + vec3(0.08, 0.12, 0.14) * (micro.x - 0.5) * inten;
        roughAdd = 0.04 * (micro.x - 0.5) * inten;
        grad = mix(vec3(0.0), waveGrad + micro.yzw * 0.28, clamp(inten, 0.0, 1.5));
    } else if (id == 3) {
        // Stone: layered mineral noise, dark pores and bright fracture-like veins.
        vec4 base = pFbm3Grad(q * 1.05 + vec3(0.3, 1.4, 2.1), oq);
        vec4 layer = pFbm3Grad(q * 2.35 + vec3(4.7, 1.2, 8.3), oq2);
        vec4 pores = pFbm3Grad(q * 4.1 + vec3(8.1, 3.3, 1.7), oq2);
        float veinField = pFbm3(q * 1.65 + vec3(2.1, 0.7, 4.3), 2);
        float vein = smoothstep(0.80, 0.96, 1.0 - abs(2.0 * veinField - 1.0));
        float pore = smoothstep(0.58, 0.76, pores.x);
        albedoMul = vec3(1.0) + vec3(0.62, 0.58, 0.52) * (base.x - 0.5) * inten
                  + vec3(0.30, 0.27, 0.23) * (layer.x - 0.5) * inten
                  - vec3(0.62, 0.58, 0.52) * pore * 0.65 * inten
                  + vec3(0.45, 0.42, 0.36) * vein * 0.50 * inten;
        roughAdd = (0.18 * (pores.x - 0.5) + 0.12 * pore - 0.05 * vein) * inten;
        grad = (base.yzw * 0.55 + layer.yzw * 0.24 + pores.yzw * 0.22 * (1.0 - 0.5 * pore)) * inten;
        grad += normalize(q + vec3(1e-4)) * (vein * 0.15);
    } else if (id == 4) {
        // Earth / soil: clumpy layers, grains and small cavities.
        vec4 clump = pFbm3Grad(q * 0.95 + vec3(1.1, 3.7, 0.4), oq);
        vec4 grain = pFbm3Grad(q * 3.1 + vec3(6.2, 0.8, 4.1), oq);
        vec4 clump2 = pFbm3Grad(q * 1.8 + vec3(9.4, 5.2, 2.7), oq2);
        float cavity = smoothstep(0.62, 0.80, grain.x) * smoothstep(0.35, 0.7, 1.0 - clump.x);
        albedoMul = vec3(1.0) + vec3(0.50, 0.38, 0.26) * (clump.x - 0.5) * inten
                  + vec3(0.26, 0.20, 0.12) * (clump2.x - 0.5) * inten
                  - vec3(0.55, 0.48, 0.40) * cavity * 0.7 * inten;
        roughAdd = (0.08 * (grain.x - 0.5) + 0.10 * cavity) * inten;
        grad = (clump.yzw * 0.58 + clump2.yzw * 0.25 + grain.yzw * 0.34 * (1.0 - 0.4 * cavity)) * inten;
    } else if (id == 5) {
        // Sand: fine grains plus subtle directional ripples.
        vec3 rippleDir = normalize(vec3(0.82, 0.12, 0.42));
        float low = pFbm3(q * 0.55 + vec3(2.4, 0.6, 1.1), oq2);
        float ph = dot(q, rippleDir) * 4.2 + low * 3.4;
        float rip = sin(ph);
        vec4 grain = pFbm3Grad(q * 5.8 + vec3(1.7, 4.1, 2.2), oq);
        vec4 grainB = pFbm3Grad(q * 11.0 + vec3(3.2, 7.4, 1.5), oq2);
        albedoMul = vec3(1.0) + vec3(0.22, 0.15, 0.08) * rip * inten
                  + vec3(0.30, 0.25, 0.18) * (grain.x - 0.5) * inten
                  + vec3(0.12, 0.10, 0.07) * (grainB.x - 0.5) * inten;
        roughAdd = (0.10 * (grain.x - 0.5) + 0.05 * (grainB.x - 0.5)) * inten;
        grad = (rippleDir * (4.2 * cos(ph) * 0.42) + grain.yzw * 0.52 + grainB.yzw * 0.22) * inten;
    } else if (id == 6) {
        // Mud: smooth wet regions, rough dry regions and irregular cracks.
        vec4 base = pFbm3Grad(q * 0.85 + vec3(2.5, 0.4, 5.1), oq);
        vec4 fine = pFbm3Grad(q * 3.6 + vec3(4.4, 7.2, 1.3), oq2);
        vec4 crackN = pFbm3Grad(q * 1.75 + vec3(3.3, 5.5, 2.2), 2);
        float wet = smoothstep(0.32, 0.68, base.x + 0.15 * fine.x);
        float crack = smoothstep(0.76, 0.95, 1.0 - abs(2.0 * crackN.x - 1.0));
        albedoMul = mix(vec3(0.78, 0.74, 0.68), vec3(1.28, 1.20, 1.08), wet) * inten
                  + vec3(1.0) * (1.0 - inten)
                  - vec3(0.45, 0.40, 0.34) * crack * 0.55 * inten;
        roughAdd = mix(0.24, -0.26, wet) * inten + (crack * 0.14 + (fine.x - 0.5) * 0.10) * inten;
        grad = (base.yzw * (0.28 + 0.34 * (1.0 - wet)) + fine.yzw * 0.22 + crackN.yzw * 0.30 * crack) * inten;
    } else if (id == 7) {
        // Metal: brushed directional streaks, fine scratches and roughness variation.
        vec4 brush = pFbm3Grad(vec3(q.x * 6.5, q.y * 0.85, q.z * 6.5) + vec3(1.4, 2.7, 0.6), oq2);
        vec4 fine = pFbm3Grad(vec3(q.x * 2.2, q.y * 11.0, q.z * 2.2) + vec3(5.1, 2.2, 8.3), oq2);
        float scratch = smoothstep(0.76, 0.92, fine.x);
        albedoMul = vec3(1.0) + vec3(0.14, 0.13, 0.12) * (brush.x - 0.5) * inten - vec3(0.12) * scratch * inten;
        roughAdd = (0.14 * (brush.x - 0.5) + 0.10 * scratch) * inten;
        grad = (brush.yzw * 0.34 + fine.yzw * 0.42 * scratch + pFbm3Grad(q * 1.8, 2).yzw * 0.12) * inten;
    } else if (id == 8) {
        // Wood: directional growth-ring bands and fine fibre relief.
        vec4 fiber = pFbm3Grad(q * vec3(0.85, 0.35, 0.85) + vec3(0.7, 2.2, 4.3), oq);
        vec4 fine = pFbm3Grad(vec3(q.x * 4.3, q.y * 1.1, q.z * 4.3) + vec3(3.8, 1.7, 5.2), oq2);
        vec2 qxz = q.xz + vec2(0.36 * fiber.x, 0.27 * pFbm3(q * 1.7 + vec3(1.0, 4.0, 2.0), 2) - 0.135);
        float rr = max(length(qxz), 0.002);
        float ringCoord = rr * (1.0 + 0.10 * sin(q.y * 1.6)) + q.y * 0.35 + 0.11 * fiber.x;
        float ring = sin(ringCoord * 9.5 + 0.7);
        float band = sin(ringCoord * 19.0 + 1.3);
        vec2 rdir = qxz / rr;
        vec3 ringGrad = vec3(rdir.x, 0.0, rdir.y) * (9.5 * cos(ringCoord * 9.5 + 0.7))
                      + vec3(0.0, 0.35, 0.0) * (9.5 * cos(ringCoord * 9.5 + 0.7));
        albedoMul = vec3(1.0) + vec3(0.34, 0.20, 0.09) * ring * 0.6 * inten
                  + vec3(0.12, 0.08, 0.04) * band * 0.5 * inten
                  + vec3(0.18, 0.13, 0.09) * (fiber.x - 0.5) * inten;
        roughAdd = (0.08 * (fiber.x - 0.5) + 0.04 * ring) * inten;
        grad = (ringGrad * 0.36 + fiber.yzw * 0.22 + fine.yzw * 0.30) * inten;
    } else if (id == 9) {
        // Ceramic: smooth glaze with sparse speckle and tiny roughness variation.
        vec4 glaze = pFbm3Grad(q * 1.4 + vec3(2.2, 0.7, 4.1), oq2);
        vec4 speckN = pFbm3Grad(q * 7.5 + vec3(6.3, 3.1, 1.9), oq2);
        float speck = smoothstep(0.68, 0.82, speckN.x);
        albedoMul = vec3(1.0) + vec3(0.035) * (glaze.x - 0.5) * inten - vec3(0.10) * speck * inten;
        roughAdd = (0.025 * (glaze.x - 0.5) + 0.05 * speck) * inten;
        grad = (glaze.yzw * 0.10 + speckN.yzw * 0.08) * inten;
    } else if (id == 10) {
        // Ice: crystalline frost facets and cloudy internal tint variation.
        vec4 base = pFbm3Grad(q * 1.25 + vec3(1.3, 3.9, 0.8), oq);
        vec4 frost = pFbm3Grad(q * 3.4 + vec3(5.1, 1.7, 6.2), oq2);
        vec4 fine = pFbm3Grad(q * 5.6 + vec3(2.2, 7.3, 4.4), oq2);
        float facet = smoothstep(0.55, 0.92, 1.0 - abs(2.0 * frost.x - 1.0));
        albedoMul = vec3(1.0) + vec3(0.08, 0.11, 0.14) * (base.x - 0.5) * inten
                  + vec3(0.10, 0.12, 0.15) * (facet - 0.35) * inten;
        roughAdd = (0.05 * (frost.x - 0.5) + 0.08 * facet) * inten;
        grad = (base.yzw * 0.32 + frost.yzw * 0.50 + fine.yzw * 0.25) * inten;
    } else if (id == 11) {
        // Snow: granular crystals, clumps and tiny cold sparkles.
        vec4 clump = pFbm3Grad(q * 1.1 + vec3(0.4, 2.6, 1.8), oq);
        vec4 fine = pFbm3Grad(q * 6.0 + vec3(4.2, 1.3, 7.1), oq);
        float sparkle = pow(max(pNoise3(q * 12.5 + vec3(2.7, 5.4, 1.1)), 0.0), 8.0);
        albedoMul = vec3(1.0) + vec3(0.06, 0.07, 0.09) * (fine.x - 0.5) * inten
                  + vec3(0.08, 0.09, 0.11) * (clump.x - 0.5) * inten
                  + vec3(0.30, 0.32, 0.38) * sparkle * inten;
        roughAdd = (0.10 * (fine.x - 0.5) + 0.05 * sparkle) * inten;
        grad = (fine.yzw * 0.44 + clump.yzw * 0.30) * inten;
    } else {
        // Grass / vegetation: organic clumps, blade-like streaks and colour variation.
        vec4 clump = pFbm3Grad(q * 1.05 + vec3(3.4, 1.8, 5.2), oq);
        vec4 blade = pFbm3Grad(vec3(q.x * 4.8, q.y * 1.5, q.z * 4.8) + vec3(1.6, 4.3, 2.5), oq2);
        vec4 fine = pFbm3Grad(q * 3.8 + vec3(6.1, 2.2, 0.7), oq2);
        float bladeMask = smoothstep(0.52, 0.82, blade.x);
        float tip = smoothstep(0.58, 0.88, clump.x);
        albedoMul = vec3(1.0) + vec3(-0.38, 0.30, -0.32) * (clump.x - 0.5) * inten
                  + vec3(0.32, 0.26, 0.06) * (tip - 0.45) * inten
                  + vec3(-0.28, 0.18, -0.22) * (blade.x - 0.5) * inten
                  + vec3(0.10, 0.12, 0.04) * (fine.x - 0.5) * inten;
        roughAdd = (0.12 * (clump.x - 0.5) - 0.08 * bladeMask + 0.05 * (fine.x - 0.5)) * inten;
        grad = (clump.yzw * 0.52 + blade.yzw * 0.42 + fine.yzw * 0.22) * inten;
    }

    outD.albedoMul = albedoMul;
    outD.roughAdd = roughAdd;
    outD.grad = grad;
    return outD;
}

vec3 perturbSurfaceNormal(vec3 nGeom, vec3 grad, float strength) {
    if (strength <= 0.0001) return nGeom;
    vec3 g = grad - nGeom * dot(grad, nGeom);
    g *= strength * 0.38;
    float gl = length(g);
    if (gl > 0.62) g *= 0.62 / gl;
    vec3 nn = normalize(nGeom - g);
    if (dot(nn, nGeom) < 0.15) nn = normalize(mix(nGeom, nn, 0.85));
    return nn;
}

// ---- Physically based microfacet shading primitives ----
float evalGGX(float NdotH, float roughness) {
    float a = max(roughness * roughness, 0.0025);
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(kPi * denom * denom, 1e-7);
}

float evalGGXAniso(float NdotH, float TdotH, float BdotH, float at, float ab) {
    float a2 = at * ab;
    vec3 v = vec3(ab * TdotH, at * BdotH, a2 * NdotH);
    float v2 = dot(v, v);
    float w2 = a2 / max(v2, 1e-7);
    return a2 * w2 * w2 / max(kPi, 1e-5);
}

float evalSmithG1(float NdotX, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotX / max(NdotX * (1.0 - k) + k, 1e-7);
}

float evalSmithG(float NdotV, float NdotL, float roughness) {
    return evalSmithG1(NdotV, roughness) * evalSmithG1(NdotL, roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    float f = pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
    return F0 + (vec3(1.0) - F0) * f;
}

vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    float f = pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * f;
}

vec3 dielectricF0(float ior, float specular) {
    float n = max(ior, 1.0);
    float f0 = pow((n - 1.0) / (n + 1.0), 2.0);
    return vec3(clamp(f0 * clamp(specular * 2.0, 0.0, 2.0), 0.0, 0.5));
}

vec3 materialF0(float metallic, float specular, float ior, vec3 albedo) {
    vec3 f0d = dielectricF0(ior, specular);
    return mix(f0d, clamp(albedo, 0.0, 1.0), clamp(metallic, 0.0, 1.0));
}

vec3 hemiTangent(vec3 n) {
    vec3 up = abs(n.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    return normalize(cross(up, n));
}

// Returns direct diffuse+specular contributions separately so transmission can compose them.
void evalDirectLightBRDF(vec3 n, vec3 v, vec3 l, vec3 albedo, float roughness, float metallic,
                         float specular, float ior, float clearcoat, float clearcoatRoughness,
                         float anisotropy, float subsurface, vec3 lightColor, float lightIntensity,
                         float shadowFactor, out vec3 diffOut, out vec3 specOut) {
    float NdotL = max(dot(n, l), 0.0);
    float NdotV = max(dot(n, v), 1e-5);
    vec3 F0 = materialF0(metallic, specular, ior, albedo);
    vec3 hsum = v + l;
    vec3 H = length(hsum) > 1e-5 ? normalize(hsum) : n;
    float NdotH = max(dot(n, H), 0.0);
    float VdotH = max(dot(v, H), 0.0);
    vec3 F = fresnelSchlick(VdotH, F0);
    float D;
    if (anisotropy > 0.01) {
        vec3 tg = hemiTangent(n);
        vec3 bg = cross(n, tg);
        float aspect = sqrt(max(1.0 - 0.9 * clamp(anisotropy, 0.0, 1.0), 0.05));
        float at = max(roughness / aspect, 0.03);
        float ab = max(roughness * aspect, 0.03);
        D = evalGGXAniso(NdotH, dot(tg, H), dot(bg, H), at, ab);
    } else {
        D = evalGGX(NdotH, roughness);
    }
    float G = evalSmithG(NdotV, NdotL, roughness);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-5);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    float wrap = clamp((dot(n, l) + subsurface * 0.55) / (1.0 + subsurface * 0.55), 0.0, 1.0);
    float diffTerm = mix(NdotL, wrap, clamp(subsurface, 0.0, 1.0));
    vec3 diff = kD * albedo / kPi * diffTerm;
    if (clearcoat > 0.001) {
        float ccR = max(clearcoatRoughness, 0.02);
        float ccD = evalGGX(NdotH, ccR);
        float ccG = evalSmithG(NdotV, NdotL, ccR);
        vec3 ccF = fresnelSchlick(VdotH, vec3(0.04)) * clearcoat;
        vec3 ccSpec = (ccD * ccG * ccF) / max(4.0 * NdotV * NdotL, 1e-5);
        spec = spec * (1.0 - clearcoat * 0.35) + ccSpec;
        diff *= (1.0 - clearcoat * 0.25);
    }
    vec3 radiance = lightColor * lightIntensity * shadowFactor;
    diffOut = diff * radiance;
    specOut = spec * radiance * NdotL;
}

vec3 emissionContribution(Material m) {
    return m.emissionType.rgb * m.detail.w;
}

#endif
