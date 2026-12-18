#ifndef SDFC_BLOCK_FIELD_GLSL
#define SDFC_BLOCK_FIELD_GLSL

// Evaluator types 8, 9, 11 (FP16 runtime cache grids), type 10 (direct BC4 buffer decoding)
// and type 12 (tensor-train direct contraction or cache). This file is included after gAlg
// and the common alg helpers in alg_field.glsl.

const uint SDFC_RUNTIME_CACHE_BIT = 0x80000000u;

float blkCacheHalfSample(int wordOff, int index) {
    uint word = gAlg[wordOff + (index >> 1)];
    return algHalfFromWord(word, index & 1);
}

float evalBlockCacheField(vec3 p, int lod) {
    int dim = int(gAlg[1]);
    int numLods = max(int(gAlg[4]), 1);
    lod = clamp(lod, 0, numLods - 1);
    vec3 mn = algGridMin();
    vec3 mx = algGridMax();
    vec3 rel = clamp((p - mn) / max(mx - mn, vec3(1e-6)), 0.0, 1.0);
    vec3 fc = rel * float(dim - 1);
    ivec3 i0 = clamp(ivec3(floor(fc)), ivec3(0), ivec3(dim - 2));
    vec3 f = clamp(fc - vec3(i0), 0.0, 1.0);
    int samples = dim * dim * dim;
    int halfWords = (samples + 1) / 2;
    int base = 16 + lod * halfWords;
    int strideY = dim;
    int strideZ = dim * dim;
    // Decode the eight corners explicitly (the low/high half packing depends on the sample index).
    ivec3 i1 = i0 + ivec3(1);
    int s000 = i0.x + i0.y * strideY + i0.z * strideZ;
    int s100 = i1.x + i0.y * strideY + i0.z * strideZ;
    int s010 = i0.x + i1.y * strideY + i0.z * strideZ;
    int s110 = i1.x + i1.y * strideY + i0.z * strideZ;
    int s001 = i0.x + i0.y * strideY + i1.z * strideZ;
    int s101 = i1.x + i0.y * strideY + i1.z * strideZ;
    int s011 = i0.x + i1.y * strideY + i1.z * strideZ;
    int s111 = i1.x + i1.y * strideY + i1.z * strideZ;
    float c000 = algHalfFromWord(gAlg[base + (s000 >> 1)], s000 & 1);
    float c100 = algHalfFromWord(gAlg[base + (s100 >> 1)], s100 & 1);
    float c010 = algHalfFromWord(gAlg[base + (s010 >> 1)], s010 & 1);
    float c110 = algHalfFromWord(gAlg[base + (s110 >> 1)], s110 & 1);
    float c001 = algHalfFromWord(gAlg[base + (s001 >> 1)], s001 & 1);
    float c101 = algHalfFromWord(gAlg[base + (s101 >> 1)], s101 & 1);
    float c011 = algHalfFromWord(gAlg[base + (s011 >> 1)], s011 & 1);
    float c111 = algHalfFromWord(gAlg[base + (s111 >> 1)], s111 & 1);
    float c00 = mix(c000, c100, f.x);
    float c10 = mix(c010, c110, f.x);
    float c01 = mix(c001, c101, f.x);
    float c11 = mix(c011, c111, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

// ---------------- BC4 block decoding (shared with the adaptive local texture model) ----------------
void sdfcBC4Palette(uint b0, uint b1, int formatMode, out float pal[8]) {
    bool snorm = (formatMode & 3) == 1;
    float f0, f1;
    bool eight;
    if (snorm) {
        int s0 = int(b0 & 0xFFu); if (s0 >= 128) s0 -= 256;
        int s1 = int(b1 & 0xFFu); if (s1 >= 128) s1 -= 256;
        f0 = clamp(float(s0) / 127.0, -1.0, 1.0);
        f1 = clamp(float(s1) / 127.0, -1.0, 1.0);
        eight = s0 > s1;
    } else {
        f0 = float(b0 & 0xFFu) / 255.0;
        f1 = float(b1 & 0xFFu) / 255.0;
        eight = (b0 & 0xFFu) > (b1 & 0xFFu);
    }
    pal[0] = f0;
    pal[1] = f1;
    if (eight) {
        for (int i = 1; i <= 6; ++i) {
            float t = float(i) / 7.0;
            pal[1 + i] = mix(f0, f1, t);
        }
    } else {
        for (int i = 1; i <= 4; ++i) {
            float t = float(i) / 5.0;
            pal[1 + i] = mix(f0, f1, t);
        }
        pal[6] = snorm ? -1.0 : 0.0;
        pal[7] = 1.0;
    }
}

float sdfcBC4Texel(uint word0, uint word1, int formatMode, int texel) {
    uint b0 = word0 & 0xFFu;
    uint b1 = (word0 >> 8u) & 0xFFu;
    float pal[8];
    sdfcBC4Palette(b0, b1, formatMode, pal);
    uint lo = (word0 >> 16u) | ((word1 & 0xFFFFu) << 16u);
    uint hi = word1 >> 16u;
    int bitPos = 3 * texel;
    uint code;
    if (bitPos < 30) code = (lo >> uint(bitPos)) & 7u;
    else if (bitPos < 32) code = ((lo >> uint(bitPos)) | (hi << uint(32 - bitPos))) & 7u;
    else code = (hi >> uint(bitPos - 32)) & 7u;
    return pal[int(code)];
}

float evalBC4DirectField(vec3 p) {
    int dim = int(gAlg[1]);
    int fmt = int(gAlg[2]) & 3;
    int blocksAxis = int(gAlg[3]);
    float offset = uintBitsToFloat(gAlg[12]);
    float scale = uintBitsToFloat(gAlg[13]);
    vec3 mn = algGridMin();
    vec3 mx = algGridMax();
    vec3 rel = clamp((p - mn) / max(mx - mn, vec3(1e-6)), 0.0, 1.0);
    vec3 fc = rel * float(dim - 1);
    ivec3 i0 = clamp(ivec3(floor(fc)), ivec3(0), ivec3(dim - 2));
    vec3 f = clamp(fc - vec3(i0), 0.0, 1.0);
    ivec3 i1 = i0 + ivec3(1);
    float vals[8];
    for (int k = 0; k < 8; ++k) {
        ivec3 c = ivec3(((k & 1) != 0) ? i1.x : i0.x,
                        ((k & 2) != 0) ? i1.y : i0.y,
                        ((k & 4) != 0) ? i1.z : i0.z);
        int bx = c.x >> 2;
        int by = c.y >> 2;
        int lx = c.x & 3;
        int ly = c.y & 3;
        int blockIdx = (c.z * blocksAxis + by) * blocksAxis + bx;
        int wb = 16 + blockIdx * 2;
        float tex = sdfcBC4Texel(gAlg[wb], gAlg[wb + 1], fmt, lx + 4 * ly);
        vals[k] = offset + scale * tex;
    }
    float c00 = mix(vals[0], vals[1], f.x);
    float c10 = mix(vals[2], vals[3], f.x);
    float c01 = mix(vals[4], vals[5], f.x);
    float c11 = mix(vals[6], vals[7], f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

// ---------------- Tensor-train direct contraction ----------------
float blkTTVoxel(ivec3 vox, int lod, int B, int blocksAxis, int numLods) {
    int bx = vox.x / B, by = vox.y / B, bz = vox.z / B;
    int i = vox.x - bx * B, j = vox.y - by * B, k = vox.z - bz * B;
    int blockIdx = bx + blocksAxis * (by + blocksAxis * bz);
    int base = 16 + blockIdx * 12;
    uint w0 = gAlg[base + 0];
    int r1 = int(w0 & 0xFFu);
    int r2 = int((w0 >> 8u) & 0xFFu);
    int coreOff = int(gAlg[base + 1]);
    int ar1 = clamp((r1 * (clamp(lod, 0, numLods - 1) + 1) + numLods - 1) / numLods, 1, r1);
    int ar2 = clamp((r2 * (clamp(lod, 0, numLods - 1) + 1) + numLods - 1) / numLods, 1, r2);
    int g1Off = coreOff;
    int g2Off = coreOff + B * r1;
    int g3Off = g2Off + r1 * B * r2;
    float s = 0.0;
    for (int a = 0; a < 16; ++a) {
        if (a >= ar1) break;
        float v1 = uintBitsToFloat(gAlg[g1Off + i * r1 + a]);
        for (int b = 0; b < 16; ++b) {
            if (b >= ar2) break;
            float v2 = uintBitsToFloat(gAlg[g2Off + (a * B + j) * r2 + b]);
            float v3 = uintBitsToFloat(gAlg[g3Off + b * B + k]);
            s += v1 * v2 * v3;
        }
    }
    return s;
}

float evalTTDirectField(vec3 p, int lod) {
    int dim = int(gAlg[1]);
    int B = int(gAlg[2]);
    int blocksAxis = int(gAlg[3]);
    int numLods = max(int(gAlg[4]), 1);
    vec3 mn = algGridMin();
    vec3 mx = algGridMax();
    vec3 rel = clamp((p - mn) / max(mx - mn, vec3(1e-6)), 0.0, 1.0);
    vec3 fc = rel * float(dim - 1);
    ivec3 i0 = clamp(ivec3(floor(fc)), ivec3(0), ivec3(dim - 2));
    vec3 f = clamp(fc - vec3(i0), 0.0, 1.0);
    ivec3 i1 = i0 + ivec3(1);
    float vals[8];
    for (int k = 0; k < 8; ++k) {
        ivec3 c = ivec3(((k & 1) != 0) ? i1.x : i0.x,
                        ((k & 2) != 0) ? i1.y : i0.y,
                        ((k & 4) != 0) ? i1.z : i0.z);
        vals[k] = blkTTVoxel(c, lod, B, blocksAxis, numLods);
    }
    float c00 = mix(vals[0], vals[1], f.x);
    float c10 = mix(vals[2], vals[3], f.x);
    float c01 = mix(vals[4], vals[5], f.x);
    float c11 = mix(vals[6], vals[7], f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

float evalBlockCodecField(vec3 p, int cutoff) {
    uint t = gAlg[0];
    if (t == 8u || t == 9u || t == 11u) return evalBlockCacheField(p, cutoff);
    if (t == 10u) return evalBC4DirectField(p);
    if (t == 12u) {
        if ((gAlg[15] & SDFC_RUNTIME_CACHE_BIT) != 0u) return evalBlockCacheField(p, cutoff);
        return evalTTDirectField(p, cutoff);
    }
    return 0.0;
}

#endif
