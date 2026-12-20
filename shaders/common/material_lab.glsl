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

const int kMaxRefractionSteps = 8;
const int kMaxReflectionSteps = 32;

// Effective UI/GPU path budgets. Transmission quality 0 disables refraction, 1 requests
// the single-step thin preview, 2 uses the configured refraction step count (0..8).
// Reflection quality 0 disables reflection, 1 uses the environment approximation only,
// 2 uses the configured traced reflection steps (0..32; 0 also uses the approximation).
int configuredRefractionSteps() {
    int s = clamp(int(gRS.info2.w), 0, kMaxRefractionSteps);
    if (gRS.info1.z == 0 || gRS.quality.z <= 0) return 0;
    if (gRS.quality.z <= 1) return min(s, 1);
    return s;
}

int configuredReflectionSteps() {
    int s = clamp(int(gRS.starParams.w + 0.5), 0, kMaxReflectionSteps);
    if (gRS.info1.w == 0 || gRS.quality.y <= 1) return 0;
    return s;
}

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

SurfaceParams evaluateSecondarySurface(vec3 p, vec3 nGeom, ExprView v) {
    float mask = 0.0;
    return evaluateSurfaceAt(p, nGeom, v, 0, mask);
}

vec3 shadeLocalSurface(vec3 rd, const SurfaceParams sp) {
    vec3 vDir = -rd;
    vec3 nf = sp.normal;
    if (dot(nf, vDir) < 0.0) nf = -nf;
    vec3 l = normalize(gRS.lightingDir.xyz);
    vec3 diff, spec;
    evalDirectLightBRDF(nf, vDir, l, sp.albedo, sp.roughness, sp.metallic, sp.specular, sp.ior,
                        sp.clearcoat, sp.clearcoatRoughness, sp.anisotropy, sp.subsurface,
                        gRS.lightingColor.rgb, gRS.lightingDir.w, 1.0, diff, spec);
    vec3 amb = gRS.ambient.rgb * gRS.ambient.w * sp.albedo;
    float trans = (gRS.info1.z != 0 && configuredRefractionSteps() > 0) ? clamp(sp.transmission, 0.0, 1.0) : 0.0;
    return (diff + amb + emissionOf(sp)) * (1.0 - trans) + spec;
}

// Bounded iterative specular reflection path. Each bounce uses the reflection evaluation
// configuration; secondary hits evaluate the actual material surface, add local shading,
// approximate thin transmission for glass-like hits, and continue the reflected ray until
// the configured step budget, throughput cutoff or a sky miss. No recursion is used.
vec3 traceReflectionPath(vec3 ro, vec3 rd, ExprView v, inout LabStats stats, int maxBounces) {
    vec3 radiance = vec3(0.0);
    vec3 throughput = vec3(1.0);
    vec3 pos = ro;
    vec3 dir = normalize(rd);
    int cap = clamp(maxBounces, 1, kMaxReflectionSteps);
    int maxSec = clamp(int(gRS.quality.w), 4, 256);
    float eps = max(gP.evalB[2].y, 1e-5);
    bool continuing = true;
    for (int b = 0; b < kMaxReflectionSteps; ++b) {
        if (!continuing || b >= cap) break;
        MarchResult rr = marchRay(pos, dir, v, 2, true, 0.0, false, maxSec);
        stats.reflectionRays++;
        stats.reflectionSteps += rr.steps;
        if (!rr.hit) {
            radiance += throughput * evaluateSky(dir);
            continuing = false;
            break;
        }
        vec3 hp = pos + dir * rr.t;
        vec3 nGeom = evalNormal(hp, v);
        if (dot(nGeom, nGeom) < 1e-8) {
            radiance += throughput * evaluateSky(dir);
            continuing = false;
            break;
        }
        nGeom = normalize(nGeom);
        SurfaceParams sp = evaluateSecondarySurface(hp, nGeom, v);
        radiance += throughput * shadeLocalSurface(dir, sp);
        vec3 nf = sp.normal;
        if (dot(nf, -dir) < 0.0) nf = -nf;
        float NdotV = max(dot(nf, -dir), 1e-4);
        vec3 F0 = materialF0(sp.metallic, sp.specular, sp.ior, sp.albedo);
        vec3 F = fresnelSchlick(NdotV, F0);
        float rough = clamp(sp.roughness, 0.01, 1.0);
        float specOcc = mix(1.0, 0.28, rough * rough);
        if (configuredRefractionSteps() > 0 && sp.transmission > 0.01) {
            vec3 rdIn = refract(dir, nf, 1.0 / clamp(sp.ior, 1.0001, 3.0));
            if (dot(rdIn, rdIn) >= 0.25) {
                vec3 coeff = -log(clamp(sp.absorptionColor, vec3(0.001), vec3(1.0))) * sp.absorptionStrength;
                vec3 tint = mix(vec3(1.0), clamp(sp.albedo, 0.0, 1.0), 0.30);
                vec3 behind = evaluateSky(normalize(rdIn));
                radiance += throughput * (vec3(1.0) - F) * clamp(sp.transmission, 0.0, 1.0)
                          * tint * exp(-coeff * 0.30) * behind;
            }
        }
        vec3 nextThroughput = throughput * F * specOcc;
        if (max(max(nextThroughput.x, nextThroughput.y), nextThroughput.z) < 1e-3) {
            continuing = false;
            break;
        }
        dir = normalize(reflect(dir, nf));
        pos = hp + nf * max(eps * 6.0, 0.003);
        throughput = nextThroughput;
    }
    if (continuing) radiance += throughput * evaluateSky(dir);
    return radiance;
}

// Analytic approximation of environment specular reflection. When reflectionQuality >= 2,
// reflection steps > 0 and the material is smooth/metallic/transmissive, an iterative
// bounded reflection path is traced; rough or opaque materials use a procedural sky lookup.
vec3 evaluateEnvironmentSpecular(vec3 p, vec3 nGeom, vec3 nShade, vec3 vDir, const SurfaceParams sp,
                                 ExprView v, inout LabStats stats) {
    if (gRS.info1.w == 0 || gRS.quality.y <= 0) return vec3(0.0);
    if (gP.evalB[0].w < 1.5) return vec3(0.0); // low sampling effort: no env-reflection path
    float NdotV = max(dot(nShade, vDir), 1e-4);
    vec3 F0 = materialF0(sp.metallic, sp.specular, sp.ior, sp.albedo);
    vec3 R = normalize(reflect(-vDir, nShade));
    float rough = clamp(sp.roughness, 0.01, 1.0);
    float primaryEffort = gP.evalB[0].w;
    int reflSteps = configuredReflectionSteps();
    bool traceRay = primaryEffort >= 1.5 && gRS.quality.y >= 2 && int(gRS.quality.w) >= 8 && reflSteps > 0 &&
                    (primaryEffort >= 2.5 || sp.metallic > 0.55 || sp.transmission > 0.08 || rough < 0.26);
    vec3 envCol;
    if (traceRay) {
        envCol = traceReflectionPath(p + nGeom * 0.03, R, v, stats, reflSteps);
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

// Returns transmitted radiance through one or more bounded refraction interfaces, with
// Beer-Lambert absorption per traversed interior segment. Refraction steps count interface
// interactions: 1 is the thin preview, 2 enters and exits a single medium, and 2..8 allow
// further TIR/internal segments or re-entry through additional glass surfaces. No recursion.
vec3 computeTransmission(vec3 entryP, vec3 entryN, vec3 rd, const SurfaceParams sp,
                         ExprView v, inout LabStats stats) {
    stats.transmissionRays++;
    SkySettings sky = makeSkySettings();
    float ior = clamp(sp.ior, 1.0001, 3.0);
    vec3 coeff = -log(clamp(sp.absorptionColor, vec3(0.001), vec3(1.0))) * sp.absorptionStrength;
    float eps = max(gP.evalB[3].y, 1e-5);
    float tMax = 3.6 * max(gP.rootCenterHalf.w, 0.1);
    int maxSec = clamp(int(gRS.quality.w), 4, 256);
    int maxRefr = configuredRefractionSteps();
    if (maxRefr <= 0) return vec3(0.0);

    if (maxRefr <= 1) {
        // Thin-surface preview / single-step refraction.
        stats.transmissionSteps += 1;
        vec3 nEntry = entryN;
        if (dot(rd, nEntry) > 0.0) nEntry = -nEntry;
        vec3 rdIn = refract(rd, nEntry, 1.0 / ior);
        if (dot(rdIn, rdIn) < 0.25) rdIn = rd;
        vec3 behind = evaluateSky(rdIn, sky);
        vec3 trans = exp(-coeff * 0.30);
        return behind * trans * mix(vec3(1.0), sp.albedo, 0.30);
    }

    vec3 accum = vec3(0.0);
    vec3 through = vec3(1.0);
    vec3 curPos = entryP;
    vec3 curDir = normalize(rd);
    bool inside = false;
    bool first = true;
    bool finished = false;
    float curIor = ior;
    vec3 curAbs = coeff;
    int refrUsed = 0;
    int remMarch = maxSec;

    for (int iter = 0; iter < kMaxRefractionSteps && !finished; ++iter) {
        if (inside) {
            if (remMarch <= 0) {
                stats.transmissionFallbacks++;
                accum += through * exp(-curAbs * 0.30) * evaluateSky(curDir, sky);
                finished = true;
                break;
            }
            InteriorHit ih = marchInterior(curPos, curDir, v, tMax, remMarch);
            stats.transmissionSteps += ih.steps;
            remMarch = max(remMarch - ih.steps, 0);
            if (!ih.hit) {
                stats.transmissionFallbacks++;
                accum += through * exp(-curAbs * 0.30) * evaluateSky(curDir, sky);
                finished = true;
                break;
            }
            through *= exp(-curAbs * min(ih.distance, 8.0));
            if (refrUsed >= maxRefr) {
                stats.transmissionFallbacks++;
                accum += through * exp(-curAbs * 0.30) * evaluateSky(curDir, sky);
                finished = true;
                break;
            }
            refrUsed++;
            vec3 nExit = evalNormal(ih.position, v);
            if (dot(nExit, curDir) < 0.0) nExit = -nExit;
            float cosI = clamp(dot(curDir, nExit), 0.0, 1.0);
            float eta = curIor; // exiting from medium IOR to 1.0
            float k = 1.0 - eta * eta * (1.0 - cosI * cosI);
            if (k < 0.0) {
                // Total internal reflection: stay inside and continue bounded traversal.
                stats.transmissionBounces++;
                refrUsed--;
                curDir = normalize(reflect(curDir, nExit));
                curPos = ih.position - nExit * (eps * 1.5) + curDir * (eps * 2.0);
                continue;
            }
            vec3 refr = refract(curDir, -nExit, eta);
            if (dot(refr, refr) < 0.25 || dot(refr, nExit) <= 0.0) refr = normalize(curDir);
            curDir = normalize(refr);
            curPos = ih.position + nExit * max(eps * 4.0, 0.0015);
            inside = false;
            if (refrUsed >= maxRefr) {
                accum += through * evaluateSky(curDir, sky);
                finished = true;
                break;
            }
            continue;
        }

        vec3 hitP = entryP;
        vec3 nGeom = entryN;
        vec3 incoming = curDir;
        SurfaceParams sHit = sp;
        if (first) {
            first = false;
        } else {
            if (remMarch <= 0) {
                accum += through * evaluateSky(curDir, sky);
                finished = true;
                break;
            }
            MarchResult br = marchRay(curPos, curDir, v, 3, true, tMax, false, remMarch);
            stats.transmissionSteps += br.steps;
            remMarch = max(remMarch - br.steps, 0);
            if (!br.hit) {
                accum += through * evaluateSky(curDir, sky);
                finished = true;
                break;
            }
            hitP = curPos + curDir * br.t;
            nGeom = evalNormal(hitP, v);
            if (dot(nGeom, nGeom) < 1e-8) {
                accum += through * evaluateSky(curDir, sky);
                finished = true;
                break;
            }
            nGeom = normalize(nGeom);
            sHit = evaluateSecondarySurface(hitP, nGeom, v);
        }

        bool transmissiveHit = sHit.transmission > 0.01 && gRS.info1.z != 0 && configuredRefractionSteps() > 0;
        int remainingRefr = maxRefr - refrUsed;
        if (!transmissiveHit) {
            accum += through * shadeLocalSurface(incoming, sHit);
            finished = true;
            break;
        }
        if (remainingRefr < 2) {
            // Only one interface step remains: thin transmitted preview and terminate.
            if (remainingRefr > 0) refrUsed++;
            vec3 nEntry = nGeom;
            if (dot(incoming, nEntry) > 0.0) nEntry = -nEntry;
            float iorHit = clamp(sHit.ior, 1.0001, 3.0);
            vec3 rdir = refract(normalize(incoming), nEntry, 1.0 / iorHit);
            if (dot(rdir, rdir) < 0.25) rdir = normalize(incoming);
            vec3 c2 = -log(clamp(sHit.absorptionColor, vec3(0.001), vec3(1.0))) * sHit.absorptionStrength;
            vec3 tint2 = mix(vec3(1.0), clamp(sHit.albedo, 0.0, 1.0), 0.30);
            vec3 F0s = materialF0(sHit.metallic, sHit.specular, iorHit, sHit.albedo);
            float ndv2 = max(dot(nEntry, -incoming), 1e-4);
            vec3 Fs = fresnelSchlick(ndv2, F0s);
            vec3 behind = evaluateSky(normalize(rdir), sky);
            accum += through * (vec3(1.0) - Fs) * clamp(sHit.transmission, 0.0, 1.0)
                   * tint2 * exp(-c2 * 0.30) * behind;
            finished = true;
            break;
        }

        // Enter the transmissive medium: consume one refraction-interface step.
        refrUsed++;
        vec3 nEntry = nGeom;
        if (dot(incoming, nEntry) > 0.0) nEntry = -nEntry;
        float iorHit = clamp(sHit.ior, 1.0001, 3.0);
        vec3 refrDir = refract(normalize(incoming), nEntry, 1.0 / iorHit);
        if (dot(refrDir, refrDir) < 0.25) refrDir = normalize(incoming);
        curIor = iorHit;
        curAbs = -log(clamp(sHit.absorptionColor, vec3(0.001), vec3(1.0))) * sHit.absorptionStrength;
        through *= mix(vec3(1.0), clamp(sHit.albedo, 0.0, 1.0), 0.30);
        inside = true;
        curDir = normalize(refrDir);
        curPos = hitP - nEntry * (eps * 1.5) + curDir * (eps * 2.0);
    }

    if (!finished) {
        if (inside) {
            stats.transmissionFallbacks++;
            accum += through * exp(-curAbs * 0.30) * evaluateSky(curDir, sky);
        } else {
            accum += through * evaluateSky(curDir, sky);
        }
    }
    return accum;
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
        MarchResult sr = marchRay(p + nGeom * 0.035, l, v, 4, true, 2.5, false, maxSec);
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

    bool transmissive = sp.transmission > 0.01 && gRS.info1.z != 0 && gRS.quality.z > 0 && configuredRefractionSteps() > 0;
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
