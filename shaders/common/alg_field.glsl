#ifndef SDFC_ALG_FIELD_GLSL
#define SDFC_ALG_FIELD_GLSL

// Alternative compressed-field evaluators (dense grid FP32/FP16, narrow-band sparse bricks,
// sparse 3D Haar/Walsh-Hadamard wavelet). The buffer binding is defined by the including
// shader through SDFC_ALG_BINDING. Word layout is documented in src/compression/Algorithms.hpp.
#ifndef SDFC_ALG_BINDING
#define SDFC_ALG_BINDING 7
#endif

layout(std430, binding = SDFC_ALG_BINDING) readonly buffer AlgFieldData { uint gAlg[]; };

bool algIsGridField() { return gAlg[0] != 0u; }

float algBitsFloat(int wordIndex) { return uintBitsToFloat(gAlg[wordIndex]); }

float algHalfFromWord(uint word, int high) {
    vec2 h = unpackHalf2x16(word);
    return high != 0 ? h.y : h.x;
}

vec3 algGridMin() { return vec3(algBitsFloat(6), algBitsFloat(7), algBitsFloat(8)); }
vec3 algGridMax() { return vec3(algBitsFloat(9), algBitsFloat(10), algBitsFloat(11)); }

// ---------------- Dense FP32 / FP16 grid ----------------
float algDenseSample(ivec3 idx, int dim, bool halfMode) {
    int index = (idx.z * dim + idx.y) * dim + idx.x;
    int payload = 16;
    if (!halfMode) return uintBitsToFloat(gAlg[payload + index]);
    uint word = gAlg[payload + (index >> 1)];
    return algHalfFromWord(word, index & 1);
}

float evalDenseGridAlg(vec3 p, bool halfMode) {
    int dim = int(gAlg[1]);
    vec3 mn = algGridMin(), mx = algGridMax();
    vec3 rel = clamp((p - mn) / max(mx - mn, vec3(1e-6)), 0.0, 1.0);
    vec3 fc = rel * float(dim - 1);
    ivec3 i0 = clamp(ivec3(floor(fc)), ivec3(0), ivec3(dim - 2));
    vec3 f = clamp(fc - vec3(i0), 0.0, 1.0);
    ivec3 i1 = i0 + ivec3(1);
    float c000 = algDenseSample(ivec3(i0.x, i0.y, i0.z), dim, halfMode);
    float c100 = algDenseSample(ivec3(i1.x, i0.y, i0.z), dim, halfMode);
    float c010 = algDenseSample(ivec3(i0.x, i1.y, i0.z), dim, halfMode);
    float c110 = algDenseSample(ivec3(i1.x, i1.y, i0.z), dim, halfMode);
    float c001 = algDenseSample(ivec3(i0.x, i0.y, i1.z), dim, halfMode);
    float c101 = algDenseSample(ivec3(i1.x, i0.y, i1.z), dim, halfMode);
    float c011 = algDenseSample(ivec3(i0.x, i1.y, i1.z), dim, halfMode);
    float c111 = algDenseSample(ivec3(i1.x, i1.y, i1.z), dim, halfMode);
    float c00 = mix(c000, c100, f.x);
    float c10 = mix(c010, c110, f.x);
    float c01 = mix(c001, c101, f.x);
    float c11 = mix(c011, c111, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

// ---------------- Sparse narrow-band bricks ----------------
float algBrickHalf(int baseWord, int cornerIndex) {
    uint word = gAlg[baseWord + (cornerIndex >> 1)];
    return algHalfFromWord(word, cornerIndex & 1);
}

float algCoarseHalf(int baseWord, int index) {
    uint word = gAlg[baseWord + (index >> 1)];
    return algHalfFromWord(word, index & 1);
}

float evalNarrowBandAlg(vec3 p) {
    int dim = int(gAlg[1]);
    int B = int(gAlg[2]);
    int bricksAxis = int(gAlg[3]);
    float band = algBitsFloat(14);
    vec3 mn = algGridMin(), mx = algGridMax();
    vec3 rel = clamp((p - mn) / max(mx - mn, vec3(1e-6)), 0.0, 1.0);
    vec3 fc = rel * float(dim - 1);
    ivec3 i0 = clamp(ivec3(floor(fc)), ivec3(0), ivec3(dim - 2));
    vec3 f = clamp(fc - vec3(i0), 0.0, 1.0);
    int totalBricks = bricksAxis * bricksAxis * bricksAxis;
    int lookupBase = 16;
    int signBase = lookupBase + totalBricks;
    ivec3 brick = i0 / B;
    brick = clamp(brick, ivec3(0), ivec3(bricksAxis - 1));
    int brickIdx = brick.x + bricksAxis * (brick.y + bricksAxis * brick.z);
    int code = int(gAlg[lookupBase + brickIdx]);
    if (code == 0) {
        uint bitsWord = gAlg[signBase + (brickIdx >> 5)];
        bool inside = ((bitsWord >> uint(brickIdx & 31)) & 1u) != 0u;
        int coarseDim = int(gAlg[12]);
        int coarseBase = int(gAlg[15]);
        if (coarseDim > 1 && coarseBase > 0) {
            vec3 fcC = rel * float(coarseDim - 1);
            ivec3 co = clamp(ivec3(floor(fcC)), ivec3(0), ivec3(coarseDim - 2));
            vec3 cf = clamp(fcC - vec3(co), 0.0, 1.0);
            ivec3 c1 = co + ivec3(1);
            int cp = coarseDim * coarseDim;
            int idx000 = co.z * cp + co.y * coarseDim + co.x;
            int idx100 = co.z * cp + co.y * coarseDim + c1.x;
            int idx010 = co.z * cp + c1.y * coarseDim + co.x;
            int idx110 = co.z * cp + c1.y * coarseDim + c1.x;
            int idx001 = c1.z * cp + co.y * coarseDim + co.x;
            int idx101 = c1.z * cp + co.y * coarseDim + c1.x;
            int idx011 = c1.z * cp + c1.y * coarseDim + co.x;
            int idx111 = c1.z * cp + c1.y * coarseDim + c1.x;
            float v000 = algCoarseHalf(coarseBase, idx000), v100 = algCoarseHalf(coarseBase, idx100);
            float v010 = algCoarseHalf(coarseBase, idx010), v110 = algCoarseHalf(coarseBase, idx110);
            float v001 = algCoarseHalf(coarseBase, idx001), v101 = algCoarseHalf(coarseBase, idx101);
            float v011 = algCoarseHalf(coarseBase, idx011), v111 = algCoarseHalf(coarseBase, idx111);
            float cc00 = mix(v000, v100, cf.x);
            float cc10 = mix(v010, v110, cf.x);
            float cc01 = mix(v001, v101, cf.x);
            float cc11 = mix(v011, v111, cf.x);
            float cv = mix(mix(cc00, cc10, cf.y), mix(cc01, cc11, cf.y), cf.z);
            // 0.95 safety factor keeps the far-field estimate conservative for sphere tracing.
            float mag = max(abs(cv) * 0.95, band);
            return inside ? -mag : mag;
        }
        return inside ? -band : band;
    }
    int baseWord = code - 1;
    ivec3 bstart = brick * B;
    vec3 local = clamp(vec3(i0 - bstart) + f, vec3(0.0), vec3(float(B)));
    ivec3 l0 = clamp(ivec3(floor(local)), ivec3(0), ivec3(B));
    vec3 lf = clamp(local - vec3(l0), 0.0, 1.0);
    ivec3 l1 = min(l0 + ivec3(1), ivec3(B));
    int L = B + 1;
    int c000 = l0.x + L * (l0.y + L * l0.z);
    int c100 = l1.x + L * (l0.y + L * l0.z);
    int c010 = l0.x + L * (l1.y + L * l0.z);
    int c110 = l1.x + L * (l1.y + L * l0.z);
    int c001 = l0.x + L * (l0.y + L * l1.z);
    int c101 = l1.x + L * (l0.y + L * l1.z);
    int c011 = l0.x + L * (l1.y + L * l1.z);
    int c111 = l1.x + L * (l1.y + L * l1.z);
    float v000 = algBrickHalf(baseWord, c000), v100 = algBrickHalf(baseWord, c100);
    float v010 = algBrickHalf(baseWord, c010), v110 = algBrickHalf(baseWord, c110);
    float v001 = algBrickHalf(baseWord, c001), v101 = algBrickHalf(baseWord, c101);
    float v011 = algBrickHalf(baseWord, c011), v111 = algBrickHalf(baseWord, c111);
    float c00 = mix(v000, v100, lf.x);
    float c10 = mix(v010, v110, lf.x);
    float c01 = mix(v001, v101, lf.x);
    float c11 = mix(v011, v111, lf.x);
    return mix(mix(c00, c10, lf.y), mix(c01, c11, lf.y), lf.z);
}

// ---------------- Sparse 3D Haar / Walsh-Hadamard wavelet ----------------
float algSignedByteVal(uint b) {
    int v = int(b);
    if (v >= 128) v -= 256;
    return float(v);
}

// Decode 7 signed int8 coefficients packed at an arbitrary byte offset using 3 word loads.
void algDecode7Coeffs(int byteBase, out float c1, out float c2, out float c3, out float c4,
                      out float c5, out float c6, out float c7) {
    int wi = byteBase >> 2;
    int sh = (byteBase & 3) * 8;
    uint w0 = gAlg[wi];
    uint w1 = gAlg[wi + 1];
    uint lo, hi;
    if (sh == 0) {
        lo = w0;
        hi = w1;
    } else {
        uint w2 = gAlg[wi + 2];
        uint ish = uint(sh);
        uint rsh = uint(32 - sh);
        lo = (w0 >> ish) | (w1 << rsh);
        hi = (w1 >> ish) | (w2 << rsh);
    }
    c1 = algSignedByteVal(lo & 0xFFu);
    c2 = algSignedByteVal((lo >> 8) & 0xFFu);
    c3 = algSignedByteVal((lo >> 16) & 0xFFu);
    c4 = algSignedByteVal((lo >> 24) & 0xFFu);
    c5 = algSignedByteVal(hi & 0xFFu);
    c6 = algSignedByteVal((hi >> 8) & 0xFFu);
    c7 = algSignedByteVal((hi >> 16) & 0xFFu);
}

// Contribution of one wavelet detail level at a voxel coordinate.
float evalWaveletLevel(int l, int maxLevel, ivec3 vox) {
    int parentShift = maxLevel - (l - 1);
    int n = 1 << (l - 1);
    int px = vox.x >> parentShift;
    int py = vox.y >> parentShift;
    int pz = vox.z >> parentShift;
    int pid = px + n * (py + n * pz);
    int wordIdx = pid >> 5;
    int bitIn = pid & 31;
    int tableBase = 16 + (l - 1) * 4;
    int bitBase = int(gAlg[tableBase]);
    uint bits = gAlg[bitBase + wordIdx];
    if (((bits >> uint(bitIn)) & 1u) == 0u) return 0.0;
    int prefixBase = int(gAlg[tableBase + 1]);
    int coeffByteBase = int(gAlg[tableBase + 2]);
    float scale = algBitsFloat(tableBase + 3);
    uint lowerMask = bitIn == 0 ? 0u : ((1u << uint(bitIn)) - 1u);
    uint rank = gAlg[prefixBase + wordIdx] + uint(bitCount(bits & lowerMask));
    int byteBase = coeffByteBase + int(rank) * 7;
    float c[8];
    algDecode7Coeffs(byteBase, c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    int childShift = maxLevel - l;
    int childMask = ((vox.x >> childShift) & 1) | (((vox.y >> childShift) & 1) << 1) | (((vox.z >> childShift) & 1) << 2);
    float sum = 0.0;
    for (int m = 1; m <= 7; ++m) {
        int parity = bitCount(uint(m & childMask)) & 1;
        sum += parity != 0 ? -c[m] : c[m];
    }
    return sum * scale / 127.0;
}

float evalWaveletAlg(vec3 p, int cutoff) {
    int dim = int(gAlg[1]);
    int maxLevel = int(gAlg[4]);
    cutoff = clamp(cutoff, 0, maxLevel);
    vec3 mn = algGridMin(), mx = algGridMax();
    vec3 rel = clamp((p - mn) / max(mx - mn, vec3(1e-6)), 0.0, 1.0);
    vec3 fc = rel * float(dim - 1);
    ivec3 i0 = clamp(ivec3(floor(fc)), ivec3(0), ivec3(dim - 2));
    vec3 f = clamp(fc - vec3(i0), 0.0, 1.0);
    ivec3 i1 = i0 + ivec3(1);
    float sharedVal = algBitsFloat(5); // root mean + levels shared by all 8 trilinear corners
    float ce[8] = float[8](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (int l = 1; l <= cutoff; ++l) {
        int childShift = maxLevel - l;
        // If all 8 trilinear corners fall into the same wavelet child cell, the level's
        // contribution is constant across the cell and can be added once (large win at coarse levels).
        if ((i0.x >> childShift) == (i1.x >> childShift) &&
            (i0.y >> childShift) == (i1.y >> childShift) &&
            (i0.z >> childShift) == (i1.z >> childShift)) {
            sharedVal += evalWaveletLevel(l, maxLevel, i0);
        } else {
            for (int k = 0; k < 8; ++k) {
                ivec3 vox = ivec3(i0.x + (k & 1), i0.y + ((k >> 1) & 1), i0.z + ((k >> 2) & 1));
                ce[k] += evalWaveletLevel(l, maxLevel, vox);
            }
        }
    }
    float c00 = mix(ce[0], ce[1], f.x);
    float c10 = mix(ce[2], ce[3], f.x);
    float c01 = mix(ce[4], ce[5], f.x);
    float c11 = mix(ce[6], ce[7], f.x);
    return sharedVal + mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

#include "block_field.glsl"

float evalAlgField(vec3 p, int cutoff) {
    uint t = gAlg[0];
    if (t == 1u) return evalDenseGridAlg(p, false);
    if (t == 2u) return evalDenseGridAlg(p, true);
    if (t == 3u) return evalNarrowBandAlg(p);
    if (t == 4u) return evalWaveletAlg(p, cutoff);
    if (t >= 8u && t <= 12u) return evalBlockCodecField(p, cutoff);
    return 0.0;
}

#endif
