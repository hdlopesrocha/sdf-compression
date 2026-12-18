#ifndef SDFC_RECURSIVE_FIELD_GLSL
#define SDFC_RECURSIVE_FIELD_GLSL

// Recursive parent-predicted SDF evaluator (FLDD evaluator type 5).
// Requires gAlg (alg_field.glsl), gNodes (nodes.glsl), evalExpression (expr_buffers.glsl),
// halfQuantize (residual.glsl). When SDFC_REC_ACTIVATION is defined, gActivation must be in scope.
//
// gAlg header words:
//  0 evaluator type (5), 1 descriptor base word, 2 coefficient base word, 3 node count,
//  4 blend delta float bits, 5 quantization bits, 6 root index, 7 max depth
// Model descriptor (8 words per node at descriptorBase + 8*node):
//  w0 type|flags<<8, w1 coeffWordOffset, w2 coeffCount, w3 step bits, w4 local lip bits,
//  w5 spectral mode mask, w6 certified bound bits, w7 empirical error bits.

float recDecodeCoeff(int wordOff, int k, int quantBits, float step, bool reduced) {
    float v = 0.0;
    if (quantBits == 32) {
        v = uintBitsToFloat(gAlg[wordOff + k]);
    } else if (quantBits == 16) {
        uint word = gAlg[wordOff + (k >> 1)];
        uint u = ((k & 1) != 0) ? (word >> 16) : (word & 0xFFFFu);
        int s = int(u);
        if (s >= 32768) s -= 65536;
        v = float(s) * step;
    } else {
        uint word = gAlg[wordOff + (k >> 2)];
        uint u = (word >> uint((k & 3) * 8)) & 0xFFu;
        int s = int(u);
        if (s >= 128) s -= 256;
        v = float(s) * step;
    }
    return reduced ? halfQuantize(v) : v;
}

float recModelValue(int nodeIdx, vec3 p, int terms, bool reduced, ExprView v, out float libLocal) {
    int base = int(gAlg[1]) + nodeIdx * 8;
    uint w0 = gAlg[base + 0];
    int type = int(w0 & 0xFFu);
    int wordOff = int(gAlg[base + 1]);
    int count = int(gAlg[base + 2]);
    float step = uintBitsToFloat(gAlg[base + 3]);
    libLocal = uintBitsToFloat(gAlg[base + 4]);
    uint modeMask = gAlg[base + 5];
    int quantBits = int(gAlg[5]);
    if (type == 4) {
        float val = evalExpression(v, p);
        return reduced ? halfQuantize(val) : val;
    }
    if (count <= 0) return 0.0;
    if (type == 0) return recDecodeCoeff(wordOff, 0, quantBits, step, reduced);
    vec3 center = gNodes[nodeIdx].centerHalf.xyz;
    float half_ = max(gNodes[nodeIdx].centerHalf.w, 1e-8);
    vec3 u = (p - center) / half_;
    if (type == 1) {
        float c0 = recDecodeCoeff(wordOff, 0, quantBits, step, reduced);
        if (terms <= 0) return c0;
        float c1 = recDecodeCoeff(wordOff, 1, quantBits, step, reduced);
        float c2 = recDecodeCoeff(wordOff, 2, quantBits, step, reduced);
        float c3 = recDecodeCoeff(wordOff, 3, quantBits, step, reduced);
        return c0 + c1 * u.x + c2 * u.y + c3 * u.z;
    }
    if (type == 2) {
        float c0 = recDecodeCoeff(wordOff, 0, quantBits, step, reduced);
        if (terms <= 0) return c0;
        float c1 = recDecodeCoeff(wordOff, 1, quantBits, step, reduced);
        float c2 = recDecodeCoeff(wordOff, 2, quantBits, step, reduced);
        float c3 = recDecodeCoeff(wordOff, 3, quantBits, step, reduced);
        float lin = c0 + c1 * u.x + c2 * u.y + c3 * u.z;
        if (terms == 1) return lin;
        float c4 = recDecodeCoeff(wordOff, 4, quantBits, step, reduced);
        float c5 = recDecodeCoeff(wordOff, 5, quantBits, step, reduced);
        float c6 = recDecodeCoeff(wordOff, 6, quantBits, step, reduced);
        float c7 = recDecodeCoeff(wordOff, 7, quantBits, step, reduced);
        float c8 = recDecodeCoeff(wordOff, 8, quantBits, step, reduced);
        float c9 = recDecodeCoeff(wordOff, 9, quantBits, step, reduced);
        return lin + c4 * u.x * u.x + c5 * u.x * u.y + c6 * u.x * u.z
                   + c7 * u.y * u.y + c8 * u.y * u.z + c9 * u.z * u.z;
    }
    // Spectral cosine basis: mode index = i + 3*j + 9*k, i,j,k in {0,1,2}.
    // cos(2*theta) = 2*cos(theta)^2 - 1 avoids transcendental calls inside the mode loop.
    float theta = 1.57079632679;
    float cx = cos(theta * (u.x + 1.0));
    float cy = cos(theta * (u.y + 1.0));
    float cz = cos(theta * (u.z + 1.0));
    float bx[3] = float[3](1.0, cx, 2.0 * cx * cx - 1.0);
    float by[3] = float[3](1.0, cy, 2.0 * cy * cy - 1.0);
    float bz[3] = float[3](1.0, cz, 2.0 * cz * cz - 1.0);
    float val = 0.0;
    int ci = 0;
    uint mask = modeMask;
    for (int mode = 0; mode < 27; ++mode) {
        if ((mask & 1u) == 0u) { mask >>= 1u; continue; }
        mask >>= 1u;
        if (ci >= count) break;
        int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
        int freq = i + j + k;
        if (terms <= 0 && freq > 0) { ++ci; continue; }
        if (terms == 1 && freq > 1) { ++ci; continue; }
        float c = recDecodeCoeff(wordOff, ci, quantBits, step, reduced);
        val += c * bx[i] * by[j] * bz[k];
        ++ci;
    }
    return val;
}

float recAxisWeightPlus(float u, float delta) {
    float t = clamp((u + delta) / (2.0 * delta), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

float recNodeActivation(int idx, int depth, int cutoffDepth) {
#ifdef SDFC_REC_ACTIVATION
    if (cutoffDepth < 0) return gActivation[idx];
#endif
    return (depth <= cutoffDepth) ? 1.0 : 0.0;
}

// Per-workgroup traversal stacks in shared memory (fast LDS instead of private scratch).
// Compute shaders including this file use local_size_x = 64 (or 64 threads total).
const int kRecStack = 16;
const int kRecThreads = 64;
shared int gRecStackNode[kRecThreads * kRecStack];
shared float gRecStackW[kRecThreads * kRecStack];
shared float gRecStackParent[kRecThreads * kRecStack];
shared float gRecStackErr[kRecThreads * kRecStack];

// Bounded iterative traversal with smooth octant-weight blending. Returns field value.
// Fast path: points away from midplanes follow a single child path without touching the
// traversal stack. Near midplanes (|u_axis| < blendDelta) up to 8 children are blended with
// product smoothstep weights that form a partition of unity.
// resAcc counts active non-root correction models evaluated (root/LOD0 = 0); octSteps counts visited nodes.
float evalRecursiveField(ExprView v, vec3 p, int cutoffDepth, int terms, bool reduced,
                         out int leafOut, out float resMag, out float errBound,
                         inout int resAcc, inout int octSteps) {
    const int kStack = kRecStack;
    int tbase = int(gl_LocalInvocationIndex) * kStack;
    int sp = 0;
    bool haveCur = true;
    int curNode = int(gAlg[6]);
    float curW = 1.0;
    float curParent = 0.0;
    float curParentErr = 0.0;
    float result = 0.0;
    float bestW = -1.0;
    int bestNode = int(gAlg[6]);
    float maxCorr = 0.0;
    float maxErr = 0.0;
    int visited = 0;
    int activeModels = 0;
    const int maxVisited = 160;
    float delta = max(abs(uintBitsToFloat(gAlg[4])), 1e-4);
    while (haveCur || sp > 0) {
        if (!haveCur) {
            --sp;
            curNode = gRecStackNode[tbase + sp];
            curW = gRecStackW[tbase + sp];
            curParent = gRecStackParent[tbase + sp];
            curParentErr = gRecStackErr[tbase + sp];
            haveCur = true;
        }
        if (visited >= maxVisited) break;
        GpuNode n = gNodes[curNode];
        visited++;
        int depth = n.info.y;
        float act = recNodeActivation(curNode, depth, cutoffDepth);
        float localLip = 0.0;
        float mval = (act > 0.002) ? recModelValue(curNode, p, terms, reduced, v, localLip) : 0.0;
        float nodeTotal = curParent + act * mval;
        int desc = int(gAlg[1]) + curNode * 8;
        uint w0 = gAlg[desc + 0];
        uint mflags = (w0 >> 8) & 0xFu;
        float nodeEmp = uintBitsToFloat(gAlg[desc + 7]);
        float nodeCert = uintBitsToFloat(gAlg[desc + 6]);
        // Effective total-field error estimate of the active model along this path:
        // a node's residual model replaces its parent's error when active (empirical w7
        // for runtime stepping/fallback; certified w6 is exposed for inspection/debug).
        float effErr = (act > 0.002) ? nodeEmp : curParentErr;
        if (act > 0.002) {
            if (depth > 0) activeModels++;
            float contrib = abs(act * mval);
            if (contrib > maxCorr) maxCorr = contrib;
        }
        if (n.cp.x < 0) {
            // Certified classification safety: a certified outside/inside leaf never changes sign.
            if (act > 0.002) {
                if ((mflags & 3u) == 1u) nodeTotal = max(nodeTotal, 1e-5);
                else if ((mflags & 3u) == 2u) nodeTotal = min(nodeTotal, -1e-5);
            }
            result += curW * nodeTotal;
            maxErr = max(maxErr, effErr);
            if (curW > bestW) { bestW = curW; bestNode = curNode; }
            haveCur = false;
            continue;
        }
        vec3 u = (p - n.centerHalf.xyz) / max(n.centerHalf.w, 1e-8);
        float wpx = recAxisWeightPlus(u.x, delta);
        float wpy = recAxisWeightPlus(u.y, delta);
        float wpz = recAxisWeightPlus(u.z, delta);
        bool bx = abs(u.x) < delta;
        bool by = abs(u.y) < delta;
        bool bz = abs(u.z) < delta;
        bool split = bx || by || bz;
        if (!split) {
            int oct = ((u.x >= 0.0) ? 1 : 0) | ((u.y >= 0.0) ? 2 : 0) | ((u.z >= 0.0) ? 4 : 0);
            int child = n.cp.x + oct;
            GpuNode cn = gNodes[child];
            float cact = recNodeActivation(child, cn.info.y, cutoffDepth);
            if (cact <= 0.002) {
                result += curW * nodeTotal;
                maxErr = max(maxErr, effErr);
                if (curW > bestW) { bestW = curW; bestNode = child; }
                haveCur = false;
            } else {
                curNode = child;
                curParent = nodeTotal;
                curParentErr = effErr;
            }
            continue;
        }
        int nx = bx ? 2 : 1;
        int ny = by ? 2 : 1;
        int nz = bz ? 2 : 1;
        int sxBase = (!bx && u.x >= 0.0) ? 1 : 0;
        int syBase = (!by && u.y >= 0.0) ? 1 : 0;
        int szBase = (!bz && u.z >= 0.0) ? 1 : 0;
        for (int iz = 0; iz < nz; ++iz) {
            int sz = bz ? iz : szBase;
            float wz = bz ? ((sz != 0) ? wpz : (1.0 - wpz)) : 1.0;
            if (wz <= 0.0) continue;
            for (int iy = 0; iy < ny; ++iy) {
                int sy = by ? iy : syBase;
                float wy = by ? ((sy != 0) ? wpy : (1.0 - wpy)) : 1.0;
                if (wy <= 0.0) continue;
                for (int ix = 0; ix < nx; ++ix) {
                    int sx = bx ? ix : sxBase;
                    float wx = bx ? ((sx != 0) ? wpx : (1.0 - wpx)) : 1.0;
                    if (wx <= 0.0) continue;
                    int oct = sx | (sy << 1) | (sz << 2);
                    float childW = curW * wx * wy * wz;
                    if (childW < 1e-4) {
                        // Preserve partition of unity: tiny weights retain the inherited parent value.
                        result += childW * nodeTotal;
                        continue;
                    }
                    int child = n.cp.x + oct;
                    GpuNode cn = gNodes[child];
                    float cact = recNodeActivation(child, cn.info.y, cutoffDepth);
                    if (cact <= 0.002) {
                        result += childW * nodeTotal;
                        maxErr = max(maxErr, effErr);
                        if (childW > bestW) { bestW = childW; bestNode = child; }
                        continue;
                    }
                    if (sp < kStack) {
                        gRecStackNode[tbase + sp] = child;
                        gRecStackW[tbase + sp] = childW;
                        gRecStackParent[tbase + sp] = nodeTotal;
                        gRecStackErr[tbase + sp] = effErr;
                        sp++;
                    } else {
                        result += childW * nodeTotal;
                        maxErr = max(maxErr, effErr);
                    }
                }
            }
        }
        haveCur = false;
    }
    leafOut = bestNode;
    resMag = maxCorr;
    errBound = maxErr;
    resAcc += activeModels;
    octSteps += visited;
    return result;
}

#endif
