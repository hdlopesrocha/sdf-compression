#ifndef SDFC_SKY_GLSL
#define SDFC_SKY_GLSL

#include "render_settings.glsl"
#include "proc_noise.glsl"

struct SkySettings {
    int enabled;
    int backgroundMode; // 0 photosphere, 1 deep space, 2 simple gradient, 3 solid
    int photosphereEnabled;
    vec3 skyBaseColor;
    float nebulaIntensity;
    vec3 skyDeepColor;
    float nebulaScale;
    vec3 nebulaColorA;
    float nebulaContrast;
    vec3 nebulaColorB;
    float dustDensity;
    float starDensity;
    float starBrightness;
    float starSizeVariation;
    vec3 solidColor;
    vec3 starDir;
    float starRadius;
    vec3 starTint;
    float photoIntensity;
    float limbDarkening;
    float granScale;
    float granIntensity;
    float surfaceContrast;
    float coronaIntensity;
    float coronaSize;
    vec3 coronaColor;
    float prominenceIntensity;
    float promScale;
    float backgroundExposure;
    float backgroundIntensity;
    float overallBrightness;
};

SkySettings makeSkySettings() {
    SkySettings s;
    s.enabled = gRS.info0.x;
    s.backgroundMode = gRS.info0.y;
    s.photosphereEnabled = gRS.info0.z;
    s.skyBaseColor = gRS.skyBase.rgb;
    s.nebulaIntensity = gRS.skyBase.w;
    s.skyDeepColor = gRS.skyDeep.rgb;
    s.nebulaScale = gRS.skyDeep.w;
    s.nebulaColorA = gRS.nebulaColorA.rgb;
    s.nebulaContrast = gRS.nebulaColorA.w;
    s.nebulaColorB = gRS.nebulaColorB.rgb;
    s.dustDensity = gRS.nebulaColorB.w;
    s.starDensity = gRS.starParams.x;
    s.starBrightness = gRS.starParams.y;
    s.starSizeVariation = gRS.starParams.z;
    s.solidColor = gRS.solidColor.rgb;
    s.starDir = normalize(gRS.starDirection.xyz);
    s.starRadius = gRS.starDirection.w;
    s.starTint = gRS.starColor.rgb;
    s.photoIntensity = gRS.starColor.w;
    s.limbDarkening = gRS.starDetail.x;
    s.granScale = gRS.starDetail.y;
    s.granIntensity = gRS.starDetail.z;
    s.surfaceContrast = gRS.starDetail.w;
    s.coronaIntensity = gRS.corona.x;
    s.coronaSize = gRS.corona.y;
    s.prominenceIntensity = gRS.corona.z;
    s.promScale = gRS.corona.w;
    s.coronaColor = gRS.coronaColor.rgb;
    s.backgroundExposure = gRS.post.y;
    s.backgroundIntensity = gRS.post.z;
    s.overallBrightness = gRS.post.w;
    return s;
}

vec3 legacySkyGradient(vec3 rd) {
    return mix(vec3(0.06, 0.08, 0.12), vec3(0.16, 0.20, 0.28), clamp(rd.y * 0.5 + 0.5, 0.0, 1.0));
}

vec3 starLayer(vec3 rd, float scale, float density, float sizeVar, float layerSeed) {
    vec3 n = normalize(rd);
    vec3 an = abs(n);
    vec2 uv;
    float face;
    if (an.x >= an.y && an.x >= an.z) {
        uv = n.zy / max(an.x, 1e-5); face = (n.x >= 0.0) ? 0.0 : 1.0;
    } else if (an.y >= an.z) {
        uv = n.xz / max(an.y, 1e-5); face = (n.y >= 0.0) ? 2.0 : 3.0;
    } else {
        uv = n.xy / max(an.z, 1e-5); face = (n.z >= 0.0) ? 4.0 : 5.0;
    }
    vec2 g = uv * scale;
    vec2 base = floor(g);
    vec3 acc = vec3(0.0);
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 cell = base + vec2(float(i), float(j));
            vec3 seed = vec3(cell.x + face * 17.13 + layerSeed * 5.71, cell.y - face * 9.41 + layerSeed * 2.33, face * 3.17 + layerSeed);
            vec3 h = pHash33(seed);
            if (h.z > density) continue;
            vec2 center = cell + vec2(0.18 + 0.64 * h.x, 0.18 + 0.64 * h.y);
            float hb = pHash13(seed + vec3(11.7, 5.3, 8.1));
            float hc = pHash13(seed + vec3(3.1, 14.2, 1.9));
            float radius = 0.045 + 0.10 * sizeVar * hb;
            float d = length(g - center);
            if (d > radius * 4.5) continue;
            float core = exp(-d * d / max(radius * radius, 1e-6) * 3.3);
            float halo = 0.16 * exp(-d / max(radius, 1e-4) * 2.4);
            float lum = (0.12 + 0.88 * hc * hc) * (core + halo);
            vec3 tint = mix(vec3(0.62, 0.76, 1.0), vec3(1.0, 0.84, 0.62), smoothstep(0.25, 0.85, hb));
            if (hc > 0.86) tint = mix(tint, vec3(1.0, 0.96, 0.90), 0.5);
            acc += tint * lum;
        }
    }
    return acc;
}

vec3 evaluateDeepSpace(vec3 rd, SkySettings s) {
    vec3 dir = normalize(rd);
    float h = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 col = mix(s.skyBaseColor, s.skyDeepColor, smoothstep(0.05, 0.92, h));
    float var = 0.5 + 0.5 * dot(dir, normalize(vec3(0.55, 0.22, -0.80)));
    col = mix(col, col * vec3(1.22, 0.84, 1.16), var * 0.42);
    // faint large-scale magenta/blue dust veil
    col += s.nebulaColorA * 0.035 * smoothstep(0.1, 0.9, var);

    float scale = max(s.nebulaScale, 0.05);
    vec3 p = dir * scale;
    vec3 warp = vec3(
        pFbm3(p * 0.65 + vec3(0.0, 1.7, 3.1), 2),
        pFbm3(p * 0.65 + vec3(5.2, 2.4, 0.7), 2),
        pFbm3(p * 0.65 + vec3(8.3, 1.1, 4.9), 2)) - 0.5;
    vec3 q = p + warp * 1.35;
    float n1 = pFbm3(q * 1.15 + vec3(3.1, 1.7, 4.2), 4);
    float n2 = pFbm3(q * 2.35 + vec3(8.7, 2.4, 1.3), 3);
    float n3 = pFbm3(q * 4.8 + vec3(1.9, 6.3, 2.8), 2);
    float base = clamp((n1 - 0.34) / 0.46, 0.0, 1.0);
    float clouds = pow(base, max(s.nebulaContrast, 0.05));
    float wisps = smoothstep(0.42, 0.82, n2) * smoothstep(0.12, 0.72, n1);
    float fine = smoothstep(0.50, 0.86, n3) * 0.35;
    vec3 neb = mix(s.nebulaColorA, s.nebulaColorB, clamp(n2 * 1.25 + n3 * 0.25 - 0.15, 0.0, 1.0));
    float band = 0.35 + 0.85 * smoothstep(-0.25, 0.72, sin(dir.y * 2.4 + n1 * 2.2 + dir.x * 1.3));
    col += neb * (clouds * 0.72 + wisps * 0.36 + fine * clouds) * band * s.nebulaIntensity;

    // Coherent dark dust lanes layered over the nebula.
    float d1 = pFbm3(q * 1.35 + vec3(-4.0, 6.0, 2.0), 3);
    float d2 = pFbm3(q * 3.30 + vec3(2.5, -1.3, 7.2), 2);
    float lane = smoothstep(0.46, 0.68, d1) * smoothstep(0.28, 0.74, d2);
    float dust = clamp(lane * s.dustDensity, 0.0, 1.0);
    col *= 1.0 - dust * 0.64;
    col = mix(col, col * vec3(0.52, 0.36, 0.44), dust * 0.55);

    // Three star layers with distinct cell scales, densities and sizes.
    float dens = clamp(s.starDensity, 0.0, 1.0);
    vec3 stars = vec3(0.0);
    stars += starLayer(dir, 22.0, dens * 0.90, s.starSizeVariation, 1.0) * 1.00;
    stars += starLayer(dir, 47.0, dens * 0.62, s.starSizeVariation, 2.0) * 0.62;
    stars += starLayer(dir, 92.0, dens * 0.42, s.starSizeVariation, 3.0) * 0.38;
    col += stars * (0.55 + 1.65 * s.starBrightness) * (1.0 - dust * 0.70);
    return col;
}

vec3 evaluatePhotosphere(vec3 rd, SkySettings s) {
    vec3 n = normalize(rd);
    vec3 sd = normalize(s.starDir);
    float cosAng = clamp(dot(n, sd), -1.0, 1.0);
    float ang = acos(cosAng);
    float rho = max(s.starRadius, 0.006);

    vec3 refUp = abs(sd.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 rx = normalize(cross(refUp, sd));
    vec3 ry = cross(sd, rx);
    vec2 loc = vec2(dot(n, rx), dot(n, ry));

    vec3 col = vec3(0.0);
    // Stellar surface disc with smooth fade at the limb into the corona.
    float discMask = 1.0 - smoothstep(rho * 0.982, rho * 1.012, ang);
    if (discMask > 0.001) {
        float rn = clamp(ang / rho, 0.0, 1.0);
        float mu = sqrt(max(1.0 - rn * rn, 0.0));
        float limb = mix(1.0, pow(max(mu, 0.0001), 0.68), clamp(s.limbDarkening, 0.0, 1.0));
        vec3 q = n * max(s.granScale, 0.5);
        vec3 warp = vec3(pFbm3(q * 1.10 + vec3(0.2, 3.0, 5.1), 2),
                         pFbm3(q * 1.10 + vec3(4.3, 1.2, 2.8), 2),
                         pFbm3(q * 1.10 + vec3(7.1, 5.6, 0.9), 2)) - 0.5;
        float n1 = pFbm3(q * 0.52 + vec3(1.7, 4.2, 2.3), 4);
        float n2 = pFbm3(q * 1.35 + vec3(8.0, 1.5, 3.7), 3);
        float conv = pFbm3(q * 1.02 + warp * 2.8 + vec3(2.0, 1.0, 3.0), 3);
        float gran = ((n1 - 0.5) * 1.45 + (n2 - 0.5) * 0.80 + (conv - 0.5) * 1.85) * s.granIntensity;
        float contrast = max(s.surfaceContrast, 0.0);
        float detail = clamp(1.0 + gran * (1.10 + 0.80 * contrast), 0.20, 2.45);
        vec3 base = s.starTint * (0.28 + 0.72 * limb) * detail;
        // Cooler convection lanes shift toward deep orange, hot cells toward yellow-white.
        float cool = clamp(-gran * 1.65, 0.0, 0.82);
        base = mix(base, base * vec3(1.25, 0.45, 0.16), cool);
        float hot = clamp((1.0 - rn * rn) * 0.07 + max(gran, 0.0) * 0.80, 0.0, 0.62);
        base = mix(base, vec3(1.0, 0.95, 0.82) * (0.75 + 0.25 * s.photoIntensity), hot * 0.55);
        // Limb brightening of the chromosphere just inside the disc edge.
        float rim = exp(-max(rho - ang, 0.0) / max(rho * 0.065, 0.002));
        base += s.starTint * rim * 0.30 * s.photoIntensity;
        col += base * s.photoIntensity * discMask;
    }

    // Multi-scale corona, radial irregularity and limb prominences outside the disc.
    float x = max(ang - rho, 0.0) / rho; // normalized distance beyond photosphere limb
    float cs = max(s.coronaSize, 0.15);
    float inner = exp(-x * 5.0 / cs) * 0.85 + 1.0 / (1.0 + (x * 4.0 / cs) * (x * 4.0 / cs));
    float outer = 0.35 * exp(-x * 1.55 / cs) + 0.22 / (1.0 + (x * 1.45 / cs) * (x * 1.45 / cs));
    float angVar = 0.55 + 0.90 * pFbm3(n * 5.0 + vec3(1.3, 7.1, 3.2), 3);
    float radial = max(pFbm3(n * (8.0 + 2.5 * s.promScale) + vec3(4.0, 2.0, 6.0), 3), 0.0);
    radial = radial * radial;
    vec3 glow = s.coronaColor * ((inner * 0.72 + outer * 0.34) * angVar + radial * inner * 0.55) * s.coronaIntensity;
    // Prominences: irregular bright arcs/flares hugging the limb.
    float promBase = pFbm3(n * 7.5 * max(s.promScale, 0.2) + vec3(-1.0, 3.0, 2.0), 3);
    float promAngle = pFbm3(n * 16.0 * max(s.promScale, 0.2) + vec3(5.0, 0.5, 7.0), 2);
    float prom = pow(max(promBase + promAngle * 0.20 - 0.40, 0.0), 1.5);
    float promShape = exp(-x * 2.4) * smoothstep(0.0, 0.25, x + 0.08);
    col += s.starTint * prom * promShape * s.prominenceIntensity * 0.95;
    col += glow;
    // Keep the interior limb continuous with the bright chromosphere.
    col += s.starTint * exp(-x * 8.0) * s.photoIntensity * 0.10;
    return col;
}

vec3 evaluateSky(vec3 rayDirection, SkySettings s) {
    vec3 rd = normalize(rayDirection);
    if (s.enabled == 0) return legacySkyGradient(rd);
    if (s.backgroundMode == 2) {
        return legacySkyGradient(rd) * s.backgroundIntensity * s.backgroundExposure * s.overallBrightness;
    }
    if (s.backgroundMode == 3) {
        return s.solidColor * s.backgroundIntensity * s.backgroundExposure * s.overallBrightness;
    }
    vec3 col = evaluateDeepSpace(rd, s) * s.backgroundIntensity;
    if (s.backgroundMode == 0 && s.photosphereEnabled != 0) {
        col += evaluatePhotosphere(rd, s);
    }
    return col * (s.backgroundExposure * s.overallBrightness);
}

vec3 evaluateSky(vec3 rayDirection) {
    return evaluateSky(rayDirection, makeSkySettings());
}

#endif
