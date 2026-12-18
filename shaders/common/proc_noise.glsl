#ifndef SDFC_PROC_NOISE_GLSL
#define SDFC_PROC_NOISE_GLSL

// Deterministic, hash-based procedural noise shared by the sky and material lab.
// No time, frame counter or external texture is used.

float pHash13(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

vec2 pHash23(vec3 p3) {
    p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

vec3 pHash33(vec3 p3) {
    p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

// Trilinear value noise in [0,1].
float pNoise3(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float c000 = pHash13(i + vec3(0.0, 0.0, 0.0));
    float c100 = pHash13(i + vec3(1.0, 0.0, 0.0));
    float c010 = pHash13(i + vec3(0.0, 1.0, 0.0));
    float c110 = pHash13(i + vec3(1.0, 1.0, 0.0));
    float c001 = pHash13(i + vec3(0.0, 0.0, 1.0));
    float c101 = pHash13(i + vec3(1.0, 0.0, 1.0));
    float c011 = pHash13(i + vec3(0.0, 1.0, 1.0));
    float c111 = pHash13(i + vec3(1.0, 1.0, 1.0));
    float k0 = c000;
    float k1 = c100 - c000;
    float k2 = c010 - c000;
    float k3 = c001 - c000;
    float k4 = c110 - c100 - c010 + c000;
    float k5 = c101 - c100 - c001 + c000;
    float k6 = c011 - c010 - c001 + c000;
    float k7 = c111 - c110 - c101 - c011 + c100 + c010 + c001 - c000;
    return k0 + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.x * u.z + k6 * u.y * u.z + k7 * u.x * u.y * u.z;
}

// Value noise with its analytic spatial gradient: (value, d/dx, d/dy, d/dz).
vec4 pNoise3Grad(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    vec3 u = f * f * (3.0 - 2.0 * f);
    vec3 du = 6.0 * f * (1.0 - f);
    float c000 = pHash13(i + vec3(0.0, 0.0, 0.0));
    float c100 = pHash13(i + vec3(1.0, 0.0, 0.0));
    float c010 = pHash13(i + vec3(0.0, 1.0, 0.0));
    float c110 = pHash13(i + vec3(1.0, 1.0, 0.0));
    float c001 = pHash13(i + vec3(0.0, 0.0, 1.0));
    float c101 = pHash13(i + vec3(1.0, 0.0, 1.0));
    float c011 = pHash13(i + vec3(0.0, 1.0, 1.0));
    float c111 = pHash13(i + vec3(1.0, 1.0, 1.0));
    float k0 = c000;
    float k1 = c100 - c000;
    float k2 = c010 - c000;
    float k3 = c001 - c000;
    float k4 = c110 - c100 - c010 + c000;
    float k5 = c101 - c100 - c001 + c000;
    float k6 = c011 - c010 - c001 + c000;
    float k7 = c111 - c110 - c101 - c011 + c100 + c010 + c001 - c000;
    float v = k0 + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.x * u.z + k6 * u.y * u.z + k7 * u.x * u.y * u.z;
    float gx = du.x * (k1 + k4 * u.y + k5 * u.z + k7 * u.y * u.z);
    float gy = du.y * (k2 + k4 * u.x + k6 * u.z + k7 * u.x * u.z);
    float gz = du.z * (k3 + k5 * u.x + k6 * u.y + k7 * u.x * u.y);
    return vec4(v, gx, gy, gz);
}

// Fractal Brownian motion with analytic gradient. octaves clamped to [1,5].
vec4 pFbm3Grad(vec3 p, int octaves) {
    vec4 acc = vec4(0.0);
    float amp = 0.5;
    float freq = 1.0;
    float norm = 0.0;
    int n = clamp(octaves, 1, 5);
    for (int o = 0; o < 5; ++o) {
        if (o >= n) break;
        vec4 nv = pNoise3Grad(p * freq + vec3(1.3, 7.1, 4.7) * float(o));
        acc.x += amp * nv.x;
        acc.yzw += amp * freq * nv.yzw;
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    return acc / max(norm, 1e-5);
}

float pFbm3(vec3 p, int octaves) {
    return pFbm3Grad(p, octaves).x;
}

// Ridged fBm in [0,1]: sharp crests useful for veins, cracks, ice and snow.
float pRidged3(vec3 p, int octaves) {
    return 1.0 - abs(2.0 * pFbm3(p, octaves) - 1.0);
}

#endif
