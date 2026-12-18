#ifndef SDFC_MATERIAL_LAB_GLSL
#define SDFC_MATERIAL_LAB_GLSL

// Requires raymarch.comp definitions available before inclusion:
//   ExprView, MarchResult, gP, evalField(), marchRay(), evalNormal()
#include "render_settings.glsl"
#include "sky.glsl"
#include "proc_noise.glsl"
#include "materials.glsl"

struct LabStats {
    int reflectionRays;
    int reflectionSteps;
    int transmissionRays;
    int transmissionSteps;
    int transmissionFallbacks;
    int transmissionBounces;
    int materialShaded;
    int shadowRays;
    int shadowSteps;
    int blendedPixels;
};

bool labFinite(float x) { return (x == x) && abs(x) < 1e20; }

LabStats emptyLabStats() {
    LabStats s;
    s.reflectionRays = 0;
    s.reflectionSteps = 0;
    s.transmissionRays = 0;
    s.transmissionSteps = 0;
    s.transmissionFallbacks = 0;
    s.transmissionBounces = 0;
    s.materialShaded = 0;
    s.shadowRays = 0;
    s.shadowSteps = 0;
    s.blendedPixels = 0;
    return s;
}

struct SurfaceParams {
    vec3 albedo;
    float roughness;
    float metallic;
    float specular;
    float ior;
    float transmission;
    vec3 absorptionColor;
    float absorptionStrength;
    vec3 normal; // shading normal (geometric normal perturbed by procedural detail)
    vec3 emissionColor;
    float emission;
    float clearcoat;
    float clearcoatRoughness;
    float anisotropy;
    float subsurface;
};

float curvatureProxy(vec3 p, ExprView v) {
    // Bounded 3D SDF Laplacian proxy: (sum of 6 axis neighbours - 6 f(p)) / h^2.
    float h = 0.004;
    int leafTmp; float magTmp; float errTmp; float certTmp; float lipTmp; int acc = 0; int oct = 0;
    float f0 = evalField(p, v, true, 2, false, leafTmp, magTmp, acc, oct, errTmp, certTmp, lipTmp);
    float sum = 0.0;
    for (int ci = 0; ci < 6; ++ci) {
        vec3 off = vec3(0.0);
        if (ci == 0) off = vec3(h, 0.0, 0.0);
        else if (ci == 1) off = vec3(-h, 0.0, 0.0);
        else if (ci == 2) off = vec3(0.0, h, 0.0);
        else if (ci == 3) off = vec3(0.0, -h, 0.0);
        else if (ci == 4) off = vec3(0.0, 0.0, h);
        else off = vec3(0.0, 0.0, -h);
        sum += evalField(p + off, v, true, 2, false, leafTmp, magTmp, acc, oct, errTmp, certTmp, lipTmp);
    }
    float lap = (sum - 6.0 * f0) / (h * h);
    if (!labFinite(lap)) return 0.0;
    return clamp(abs(lap) * 0.35, 0.0, 2.5);
}

// Spatial mask for the two-layer material mixer. Returns secondary contribution in [0, weight].
float computeMixMask(vec3 p, vec3 nGeom, ExprView v) {
    if (gRS.info2.y == 0) return 0.0;
    float weight = clamp(gRS.mixParams.x, 0.0, 1.0);
    if (weight <= 0.0001) return 0.0;
    int mode = gRS.info2.z;
    float tw = max(gRS.mixParams.y, 0.001);
    float contrast = max(gRS.mixParams.w, 0.05);
    float scale = max(gRS.mixParams.z, 0.05);
    float seed = gRS.mixParams2.w;
    if (mode == 0) {
        return weight;
    } else if (mode == 1) {
        float m = smoothstep(gRS.mixParams2.y - tw, gRS.mixParams2.y + tw, p.y);
        return m * weight;
    } else if (mode == 2) {
        float slope = 1.0 - clamp(abs(nGeom.y), 0.0, 1.0);
        float m = smoothstep(gRS.mixParams2.z - tw, gRS.mixParams2.z + tw, slope);
        return m * weight;
    } else if (mode == 3) {
        float curv = curvatureProxy(p, v);
        float m = smoothstep(gRS.mixParams2.x - tw, gRS.mixParams2.x + tw, curv);
        return m * weight;
    } else {
        vec3 q = p * scale + vec3(seed * 1.73 + 4.1, seed * 0.37 + 1.7, seed * 2.11 + 8.3);
        float n = pFbm3(q, 3);
        n = clamp(0.5 + (n - 0.5) * contrast, 0.0, 1.0);
        float m = smoothstep(gRS.mixParams2.x - tw, gRS.mixParams2.x + tw, n);
        return m * weight;
    }
}

SurfaceParams evaluateSurfaceAt(vec3 p, vec3 nGeom, ExprView v, int detailQ, out float maskOut) {
    float w = computeMixMask(p, nGeom, v);
    maskOut = w;
    Material a = gRS.materialA;
    Material b = gRS.materialB;
    int q = gRS.info1.y != 0 ? clamp(detailQ, 0, 2) : 0;

    SurfaceParams sp;
    if (w <= 0.001) {
        MaterialDetail d = sampleMaterialDetail(a, p, q);
        sp.albedo = clamp(a.albedoRoughness.rgb * d.albedoMul, 0.0, 1.0);
        sp.roughness = clamp(a.albedoRoughness.w + d.roughAdd, 0.02, 1.0);
        sp.metallic = clamp(a.optical.x, 0.0, 1.0);
        sp.specular = clamp(a.optical.y, 0.0, 1.0);
        sp.ior = clamp(a.optical.z, 1.0, 3.0);
        sp.transmission = clamp(a.optical.w, 0.0, 1.0);
        sp.absorptionColor = clamp(a.absorption.rgb, 0.001, 1.0);
        sp.absorptionStrength = clamp(a.absorption.w, 0.0, 20.0);
        sp.emissionColor = a.emissionType.rgb;
        sp.emission = a.detail.w;
        sp.clearcoat = clamp(a.coat.x, 0.0, 1.0);
        sp.clearcoatRoughness = clamp(a.coat.y, 0.02, 1.0);
        sp.anisotropy = clamp(a.coat.z, 0.0, 1.0);
        sp.subsurface = clamp(a.coat.w, 0.0, 1.0);
        sp.normal = perturbSurfaceNormal(nGeom, d.grad, a.detail.x);
    } else if (w >= 0.999) {
        MaterialDetail d = sampleMaterialDetail(b, p, q);
        sp.albedo = clamp(b.albedoRoughness.rgb * d.albedoMul, 0.0, 1.0);
        sp.roughness = clamp(b.albedoRoughness.w + d.roughAdd, 0.02, 1.0);
        sp.metallic = clamp(b.optical.x, 0.0, 1.0);
        sp.specular = clamp(b.optical.y, 0.0, 1.0);
        sp.ior = clamp(b.optical.z, 1.0, 3.0);
        sp.transmission = clamp(b.optical.w, 0.0, 1.0);
        sp.absorptionColor = clamp(b.absorption.rgb, 0.001, 1.0);
        sp.absorptionStrength = clamp(b.absorption.w, 0.0, 20.0);
        sp.emissionColor = b.emissionType.rgb;
        sp.emission = b.detail.w;
        sp.clearcoat = clamp(b.coat.x, 0.0, 1.0);
        sp.clearcoatRoughness = clamp(b.coat.y, 0.02, 1.0);
        sp.anisotropy = clamp(b.coat.z, 0.0, 1.0);
        sp.subsurface = clamp(b.coat.w, 0.0, 1.0);
        sp.normal = perturbSurfaceNormal(nGeom, d.grad, b.detail.x);
    } else {
        MaterialDetail da = sampleMaterialDetail(a, p, q);
        MaterialDetail db = sampleMaterialDetail(b, p, q);
        vec3 albedoA = clamp(a.albedoRoughness.rgb * da.albedoMul, 0.0, 1.0);
        vec3 albedoB = clamp(b.albedoRoughness.rgb * db.albedoMul, 0.0, 1.0);
        float roughA = clamp(a.albedoRoughness.w + da.roughAdd, 0.02, 1.0);
        float roughB = clamp(b.albedoRoughness.w + db.roughAdd, 0.02, 1.0);
        sp.albedo = mix(albedoA, albedoB, w);
        sp.roughness = mix(roughA, roughB, w);
        sp.metallic = clamp(mix(a.optical.x, b.optical.x, w), 0.0, 1.0);
        sp.specular = clamp(mix(a.optical.y, b.optical.y, w), 0.0, 1.0);
        sp.ior = clamp(mix(a.optical.z, b.optical.z, w), 1.0, 3.0);
        sp.transmission = clamp(mix(a.optical.w, b.optical.w, w), 0.0, 1.0);
        sp.absorptionColor = clamp(mix(a.absorption.rgb, b.absorption.rgb, w), 0.001, 1.0);
        sp.absorptionStrength = clamp(mix(a.absorption.w, b.absorption.w, w), 0.0, 20.0);
        sp.emissionColor = mix(a.emissionType.rgb, b.emissionType.rgb, w);
        sp.emission = mix(a.detail.w, b.detail.w, w);
        sp.clearcoat = clamp(mix(a.coat.x, b.coat.x, w), 0.0, 1.0);
        sp.clearcoatRoughness = clamp(mix(a.coat.y, b.coat.y, w), 0.02, 1.0);
        sp.anisotropy = clamp(mix(a.coat.z, b.coat.z, w), 0.0, 1.0);
        sp.subsurface = clamp(mix(a.coat.w, b.coat.w, w), 0.0, 1.0);
        vec3 grad = mix(da.grad, db.grad, w);
        sp.normal = perturbSurfaceNormal(nGeom, grad, mix(a.detail.x, b.detail.x, w));
    }
    sp.emission = max(sp.emission, 0.0);
    return sp;
}

vec3 emissionOf(const SurfaceParams sp) {
    return sp.emissionColor * sp.emission;
}

vec3 shadeSecondaryPoint(vec3 p, vec3 rd, ExprView v);

// Analytic approximation of environment specular reflection. When reflectionQuality >= 2
// and the material is smooth/metallic/transmissive, one bounded reflection ray is traced;
// rough or opaque materials use a single procedural sky lookup instead.
vec3 evaluateEnvironmentSpecular(vec3 p, vec3 nGeom, vec3 nShade, vec3 vDir, const SurfaceParams sp,
                                 ExprView v, inout LabStats stats) {
    if (gRS.info1.w == 0 || gRS.quality.y <= 0) return vec3(0.0);
    if (gP.evalB[0].w < 1.5) return vec3(0.0); // low sampling effort: no env-reflection path
    float NdotV = max(dot(nShade, vDir), 1e-4);
    vec3 F0 = materialF0(sp.metallic, sp.specular, sp.ior, sp.albedo);
    vec3 R = normalize(reflect(-vDir, nShade));
    float rough = clamp(sp.roughness, 0.01, 1.0);
    float primaryEffort = gP.evalB[0].w;
    bool traceRay = primaryEffort >= 1.5 && gRS.quality.y >= 2 && int(gRS.quality.w) >= 8 &&
                    (primaryEffort >= 2.5 || sp.metallic > 0.55 || sp.transmission > 0.08 || rough < 0.26);
    vec3 envCol;
    if (traceRay) {
        int maxSec = clamp(int(gRS.quality.w), 4, 256);
        MarchResult rr = marchRay(p + nGeom * 0.006, R, v, 2, true, 0.0, false, maxSec);
        stats.reflectionRays++;
        stats.reflectionSteps += rr.steps;
        if (rr.hit) envCol = shadeSecondaryPoint(p + nGeom * 0.006 + R * rr.t, R, v);
        else envCol = evaluateSky(R);
    } else {
        vec3 blurDir = normalize(mix(R, nShade, clamp(rough * 0.92, 0.0, 0.86)));
        envCol = evaluateSky(blurDir);
    }
    vec3 Fenv = fresnelSchlickRoughness(NdotV, F0, rough);
    float specOcc = mix(1.0, 0.28, rough * rough);
    return Fenv * envCol * specOcc;
}

struct InteriorHit {
    bool hit;
    vec3 position;
    float distance;
    int steps;
};

// Bounded interior traversal from inside a closed signed field to its exit crossing.
// Uses the existing refraction evaluation configuration (terms, precision, step scale,
// epsilon, step limit) combined with the render-quality secondary step cap.
InteriorHit marchInterior(vec3 ro, vec3 rd, ExprView v, float tMax, int stepCap) {
    InteriorHit outH;
    outH.hit = false;
    outH.position = ro;
    outH.distance = 0.0;
    outH.steps = 0;
    vec4 A = gP.evalA[3];
    int terms = int(A.x);
    bool reduced = A.z > 0.5;
    float stepScale = max(gP.evalB[3].x, 0.05);
    float eps = max(gP.evalB[3].y, 1e-5);
    int maxSteps = max(int(A.w), 8);
    if (stepCap > 0) maxSteps = min(maxSteps, stepCap);
    if (maxSteps < 1) return outH;
    int leafTmp; float magTmp; float errTmp; float certTmp; float lipTmp; int acc = 0; int oct = 0;
    float t = 0.0;
    float d = 1.0;
    float prevT = 0.0;
    float prevD = 1.0;
    int used = 0;
    for (int s = 0; s < maxSteps; ++s) {
        used = s + 1;
        d = evalField(ro + rd * t, v, true, terms, reduced, leafTmp, magTmp, acc, oct, errTmp, certTmp, lipTmp);
        if (!labFinite(d)) break;
        if (s == 0 && !(d < 0.0)) {
            // Entry point may be slightly outside due to approximation; nudge inward once.
            t = eps * 6.0;
            prevT = t;
            prevD = d;
            continue;
        }
        if (d >= 0.0) {
            // Refine the exit crossing with bounded bisection.
            float a = prevT;
            float b = t;
            for (int it = 0; it < 7; ++it) {
                float m = 0.5 * (a + b);
                float dm = evalField(ro + rd * m, v, true, terms, reduced, leafTmp, magTmp, acc, oct, errTmp, certTmp, lipTmp);
                if (dm < 0.0) a = m; else b = m;
            }
            outH.hit = true;
            outH.distance = b;
            outH.position = ro + rd * b;
            outH.steps = used;
            return outH;
        }
        if (d > -eps * 0.6) {
            outH.hit = true;
            outH.distance = t;
            outH.position = ro + rd * t;
            outH.steps = used;
            return outH;
        }
        float stepLen = max(-d * stepScale, eps * 0.9);
        prevT = t;
        prevD = d;
        t += stepLen;
        if (t > tMax) break;
    }
    outH.steps = min(used, maxSteps);
    return outH;
}

// Non-recursive shading for a secondary surface hit (reflection or transmitted surface).
// Uses the selected material's raw optical parameters (fast secondary approximation).
vec3 shadeSecondaryPoint(vec3 p, vec3 rd, ExprView v) {
    vec3 nGeom = evalNormal(p, v);
    Material a = gRS.materialA;
    Material b = gRS.materialB;
    float w = (gRS.info2.y != 0) ? clamp(gRS.mixParams.x, 0.0, 1.0) : 0.0;
    vec3 albedo = mix(a.albedoRoughness.rgb, b.albedoRoughness.rgb, w);
    float roughness = clamp(mix(a.albedoRoughness.w, b.albedoRoughness.w, w), 0.02, 1.0);
    float metallic = mix(a.optical.x, b.optical.x, w);
    float specular = mix(a.optical.y, b.optical.y, w);
    float ior = mix(a.optical.z, b.optical.z, w);
    vec3 emissionColor = mix(a.emissionType.rgb, b.emissionType.rgb, w);
    float emission = mix(a.detail.w, b.detail.w, w);
    float clearcoat = mix(a.coat.x, b.coat.x, w);
    float ccRough = mix(a.coat.y, b.coat.y, w);
    float aniso = mix(a.coat.z, b.coat.z, w);
    float subsurface = mix(a.coat.w, b.coat.w, w);
    vec3 vDir = -rd;
    vec3 l = normalize(gRS.lightingDir.xyz);
    vec3 diff, spec;
    evalDirectLightBRDF(nGeom, vDir, l, albedo, roughness, metallic, specular, ior,
                        clearcoat, ccRough, aniso, subsurface, gRS.lightingColor.rgb,
                        gRS.lightingDir.w, 1.0, diff, spec);
    vec3 amb = gRS.ambient.rgb * gRS.ambient.w * albedo;
    return diff + spec + amb + emissionColor * emission;
}

// Returns transmitted radiance (environment or one bounded opaque surface hit) with
// Beer-Lambert absorption over the path travelled inside the volume.
vec3 computeTransmission(vec3 entryP, vec3 entryN, vec3 rd, const SurfaceParams sp,
                         ExprView v, inout LabStats stats) {
    stats.transmissionRays++;
    SkySettings sky = makeSkySettings();
    float ior = clamp(sp.ior, 1.0001, 3.0);
    vec3 nEntry = entryN;
    if (dot(rd, nEntry) > 0.0) nEntry = -nEntry;
    vec3 rdIn = refract(rd, nEntry, 1.0 / ior);
    if (dot(rdIn, rdIn) < 0.25) rdIn = rd;
    vec3 coeff = -log(clamp(sp.absorptionColor, vec3(0.001), vec3(1.0))) * sp.absorptionStrength;
    float eps = max(gP.evalB[3].y, 1e-5);
    float tMax = 3.6 * max(gP.rootCenterHalf.w, 0.1);
    int maxSec = clamp(int(gRS.quality.w), 4, 256);
    int tq = clamp(int(gRS.quality.z), 0, 2);

    if (tq <= 1) {
        // Thin-surface preview / safe fallback: one refraction + fixed thickness attenuation.
        stats.transmissionSteps += 1;
        vec3 behind = evaluateSky(rdIn, sky);
        vec3 trans = exp(-coeff * 0.30);
        return behind * trans * mix(vec3(1.0), sp.albedo, 0.30);
    }

    vec3 start = entryP - nEntry * (eps * 1.5) + rdIn * (eps * 2.0);
    vec3 curDir = rdIn;
    vec3 segStart = start;
    float totalDist = 0.0;
    int remSteps = maxSec;
    bool exited = false;
    vec3 outDir = rdIn;
    vec3 exitP = start;
    for (int bounce = 0; bounce < 3; ++bounce) {
        if (remSteps <= 0) break;
        InteriorHit ih = marchInterior(segStart, curDir, v, tMax, remSteps);
        stats.transmissionSteps += ih.steps;
        remSteps = max(remSteps - ih.steps, 0);
        if (!ih.hit) break;
        totalDist += ih.distance;
        vec3 nExit = evalNormal(ih.position, v);
        // Orient the outward exit normal against the travelling ray.
        if (dot(nExit, curDir) < 0.0) nExit = -nExit;
        float cosI = clamp(dot(curDir, nExit), 0.0, 1.0);
        float eta = ior; // exiting from IOR to 1.0: n1/n2 = ior
        float k = 1.0 - eta * eta * (1.0 - cosI * cosI);
        if (k < 0.0) {
            // Total internal reflection: reflect back inside and continue bounded traversal.
            stats.transmissionBounces++;
            curDir = normalize(reflect(curDir, nExit));
            segStart = ih.position + curDir * (eps * 3.0) - nExit * (eps * 1.5);
            continue;
        }
        vec3 refr = refract(curDir, -nExit, eta);
        if (dot(refr, refr) < 0.25 || dot(refr, nExit) <= 0.0) {
            // Numerically degenerate exit: fall back to safe current direction.
            refr = normalize(curDir);
        }
        outDir = normalize(refr);
        exitP = ih.position + nExit * (eps * 4.0);
        exited = true;
        break;
    }

    float boundedDist = totalDist > 1e-4 ? totalDist : 0.30;
    if (!exited) {
        stats.transmissionFallbacks++;
        vec3 behind = evaluateSky(outDir, sky);
        vec3 trans = exp(-coeff * min(boundedDist, 1.5));
        return behind * trans * mix(vec3(1.0), sp.albedo, 0.30) * 0.92;
    }

    vec3 behind = evaluateSky(outDir, sky);
    if (tq >= 2 && gP.evalB[0].w >= 2.5 && remSteps > 4) {
        // Sample a bounded opaque surface along the transmitted direction if one exists.
        int limit = min(remSteps, maxSec);
        MarchResult br = marchRay(exitP, outDir, v, 3, true, tMax, false, limit);
        stats.transmissionSteps += br.steps;
        if (br.hit) behind = shadeSecondaryPoint(exitP + outDir * br.t, outDir, v);
    }
    vec3 trans = exp(-coeff * min(totalDist, 8.0));
    return behind * trans * mix(vec3(1.0), sp.albedo, 0.30);
}

// Primary material-lab surface shading. Returns linear HDR radiance; tone mapping and
// gamma conversion are applied exactly once by finalizeMaterialLabColor().
vec3 shadePrimaryMaterialLab(vec3 ro, vec3 rd, MarchResult hit, vec3 nGeom, ExprView v, inout LabStats stats) {
    vec3 p = ro + rd * hit.t;
    vec3 vDir = -rd;
    int detailQ = int(gRS.quality.x);
    float mask = 0.0;
    SurfaceParams sp = evaluateSurfaceAt(p, nGeom, v, detailQ, mask);
    if (gRS.info2.y != 0) stats.blendedPixels++;
    stats.materialShaded++;

    vec3 l = normalize(gRS.lightingDir.xyz);
    float shadowFactor = 1.0;
    float strength = clamp(gRS.lightingColor.w, 0.0, 1.0);
    float NdotL = max(dot(sp.normal, l), 0.0);
    if (gRS.info2.x != 0 && gP.evalB[0].w >= 1.5 && strength > 0.001 && NdotL > 0.001) {
        int maxSec = clamp(int(gRS.quality.w), 4, 256);
        MarchResult sr = marchRay(p + nGeom * 0.005, l, v, 4, true, 2.5, false, maxSec);
        stats.shadowRays++;
        stats.shadowSteps += sr.steps;
        if (sr.hit) shadowFactor = 1.0 - 0.90 * strength;
    }

    vec3 diff, spec;
    evalDirectLightBRDF(sp.normal, vDir, l, sp.albedo, sp.roughness, sp.metallic, sp.specular,
                        sp.ior, sp.clearcoat, sp.clearcoatRoughness, sp.anisotropy, sp.subsurface,
                        gRS.lightingColor.rgb, gRS.lightingDir.w, shadowFactor, diff, spec);
    vec3 ambient = gRS.ambient.rgb * gRS.ambient.w * sp.albedo;
    vec3 envSpec = evaluateEnvironmentSpecular(p, nGeom, sp.normal, vDir, sp, v, stats);
    vec3 emission = emissionOf(sp);

    bool transmissive = sp.transmission > 0.01 && gRS.info1.z != 0 && gRS.quality.z > 0;
    if (!transmissive) {
        return diff + spec + ambient + envSpec + emission;
    }

    float NdotV = max(dot(sp.normal, vDir), 1e-4);
    vec3 F0 = materialF0(sp.metallic, sp.specular, sp.ior, sp.albedo);
    vec3 F = fresnelSchlick(NdotV, F0);
    vec3 transmitted = computeTransmission(p, nGeom, rd, sp, v, stats);
    float tWeight = clamp(sp.transmission, 0.0, 1.0);
    vec3 opaqueFrac = (diff + ambient + emission) * (1.0 - tWeight);
    return opaqueFrac + spec + envSpec + (vec3(1.0) - F) * tWeight * transmitted;
}

vec3 toneMapLabColor(vec3 color, int mode) {
    vec3 c = max(color, vec3(0.0));
    if (mode == 1) {
        return clamp(c / (vec3(1.0) + c), 0.0, 1.0);
    }
    if (mode == 2) {
        vec3 x = c * 2.0;
        vec3 num = x * (0.15 * x + 0.05) + 0.004;
        vec3 den = x * (0.15 * x + 0.50) + 0.06;
        vec3 mapped = num / den;
        vec3 white = vec3(11.2);
        vec3 wnum = white * (0.15 * white + 0.05) + 0.004;
        vec3 wden = white * (0.15 * white + 0.50) + 0.06;
        mapped = mapped / (wnum / wden);
        return clamp(mapped, 0.0, 1.0);
    }
    // ACES fitted curve (Narkowicz)
    vec3 x = c * 0.92;
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 finalizeMaterialLabColor(vec3 linearColor) {
    if (!labFinite(linearColor.x) || !labFinite(linearColor.y) || !labFinite(linearColor.z)) {
        linearColor = vec3(0.0);
    }
    vec3 exposed = max(linearColor, vec3(0.0)) * max(gRS.post.x, 0.0);
    vec3 mapped = toneMapLabColor(exposed, int(gRS.info0.w));
    return pow(clamp(mapped, 0.0, 1.0), vec3(1.0 / 2.2));
}

#endif
