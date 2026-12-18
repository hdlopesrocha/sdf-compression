#ifndef SDFC_PRIMITIVES_GLSL
#define SDFC_PRIMITIVES_GLSL

#include "types.glsl"

// ---- Analytical SDF primitives in local coordinates ----
float sdSphere(vec3 q, float r) { return length(q) - r; }

float sdEllipsoid(vec3 q, vec3 r, vec3 invR) {
    vec3 qr = q * invR;
    float k0 = length(qr);
    float k1 = length(qr * invR);
    if (k1 < 1e-8) return -min(r.x, min(r.y, r.z));
    return k0 * (k0 - 1.0) / k1;
}

float sdBox(vec3 q, vec3 b) {
    vec3 d = abs(q) - b;
    return length(max(d, 0.0)) + min(max(d.x, max(d.y, d.z)), 0.0);
}

float sdRoundedBox(vec3 q, vec3 b, float r) {
    r = min(r, min(b.x, min(b.y, b.z)) * 0.999);
    return sdBox(q, b - r) - r;
}

// capsule along local Y axis, half-length h, radius r
float sdCapsuleY(vec3 q, float h, float r) {
    q.y -= clamp(q.y, -h, h);
    return length(q) - r;
}

// capped cylinder along local Y axis
float sdCylinderY(vec3 q, float h, float r) {
    vec2 d = vec2(length(q.xz) - r, abs(q.y) - h);
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}

// capped cone along local Y axis: half height h, r1 at y=-h, r2 at y=+h
float sdCappedCone(vec3 p, float h, float r1, float r2) {
    vec2 q = vec2(length(p.xz), p.y);
    vec2 k1 = vec2(r2, h);
    vec2 k2 = vec2(r2 - r1, 2.0 * h);
    vec2 ca = vec2(q.x - min(q.x, (q.y < 0.0) ? r1 : r2), abs(q.y) - h);
    vec2 cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / max(dot(k2, k2), 1e-8), 0.0, 1.0);
    float s = (cb.x < 0.0 && ca.y < 0.0) ? -1.0 : 1.0;
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}

float sdTorusY(vec3 q, float R, float r) {
    vec2 t = vec2(length(q.xz) - R, q.y);
    return length(t) - r;
}

// plane along local Y: y - h
float sdPlaneY(vec3 q, float h) { return q.y - h; }

float primitiveSDF(GpuPrimDef def, vec3 q) {
    switch (def.type) {
        case 0u: return sdSphere(q, def.p[0]);
        case 1u: {
            vec3 r = max(vec3(def.p[0], def.p[1], def.p[2]), vec3(1e-5));
            vec3 invR = def.p[4] > 0.0 ? vec3(def.p[4], def.p[5], def.p[6]) : 1.0 / r;
            return sdEllipsoid(q, r, invR);
        }
        case 2u: return sdBox(q, vec3(def.p[0], def.p[1], def.p[2]));
        case 3u: return sdRoundedBox(q, vec3(def.p[0], def.p[1], def.p[2]), def.p[3]);
        case 4u: return sdCapsuleY(q, def.p[0], def.p[1]);
        case 5u: return sdCylinderY(q, def.p[0], def.p[1]);
        case 6u: return sdCappedCone(q, def.p[0], def.p[1], def.p[2]);
        case 7u: return sdTorusY(q, def.p[0], def.p[1]);
        case 8u: return sdPlaneY(q, def.p[0]);
        default: return 1e9;
    }
}

float estimatePrimBoundRadius(GpuPrimDef def) {
    switch (def.type) {
        case 0u: return abs(def.p[0]);
        case 1u: return max(abs(def.p[0]), max(abs(def.p[1]), abs(def.p[2])));
        case 2u: return length(vec3(def.p[0], def.p[1], def.p[2]));
        case 3u: return length(vec3(def.p[0], def.p[1], def.p[2])) + abs(def.p[3]);
        case 4u: return abs(def.p[0]) + abs(def.p[1]);
        case 5u: return length(vec2(def.p[0], def.p[1]));
        case 6u: return length(vec2(max(abs(def.p[1]), abs(def.p[2])), def.p[0]));
        case 7u: return abs(def.p[0]) + abs(def.p[1]);
        case 8u: return 1e9;
        default: return 0.0;
    }
}

vec3 applyInstanceFolds(vec3 q, GpuPrimInstance inst) {
    uint f = inst.foldFlags;
    if ((f & (FOLD_MIRROR_X | FOLD_MIRROR_Y | FOLD_MIRROR_Z)) != 0u) {
        if ((f & FOLD_MIRROR_X) != 0u) q.x = abs(q.x);
        if ((f & FOLD_MIRROR_Y) != 0u) q.y = abs(q.y);
        if ((f & FOLD_MIRROR_Z) != 0u) q.z = abs(q.z);
    }
    if ((f & (FOLD_REPEAT_X | FOLD_REPEAT_Y | FOLD_REPEAT_Z)) != 0u) {
        if ((f & FOLD_REPEAT_X) != 0u && inst.foldParams[0] > 1e-6) q.x -= inst.foldParams[0] * round(q.x / inst.foldParams[0]);
        if ((f & FOLD_REPEAT_Y) != 0u && inst.foldParams[1] > 1e-6) q.y -= inst.foldParams[1] * round(q.y / inst.foldParams[1]);
        if ((f & FOLD_REPEAT_Z) != 0u && inst.foldParams[2] > 1e-6) q.z -= inst.foldParams[2] * round(q.z / inst.foldParams[2]);
    }
    if ((f & FOLD_RADIAL) != 0u) {
        float n = inst.foldParams[3];
        if (n > 1.5) {
            float sector = 6.28318530718 / n;
            float ang = atan(q.z, q.x);
            float folded = mod(ang + 0.5 * sector, sector) - 0.5 * sector;
            float r = length(q.xz);
            q.x = r * cos(folded);
            q.z = r * sin(folded);
        }
    }
    return q;
}

float evalPrimInstance(GpuPrimDef def, GpuPrimInstance inst, vec3 p) {
    vec3 local = vec3(
        inst.invM[0] * p.x + inst.invM[1] * p.y + inst.invM[2] * p.z + inst.invM[3],
        inst.invM[4] * p.x + inst.invM[5] * p.y + inst.invM[6] * p.z + inst.invM[7],
        inst.invM[8] * p.x + inst.invM[9] * p.y + inst.invM[10] * p.z + inst.invM[11]);
    local = applyInstanceFolds(local, inst);
    return primitiveSDF(def, local) * inst.distScale;
}

#endif
