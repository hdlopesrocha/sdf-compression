#ifndef SDFC_SYMBOL_FIELD_GLSL
#define SDFC_SYMBOL_FIELD_GLSL

// Learned SDF symbol-dictionary evaluator (FLDD evaluator type 7).
// Requires gAlg, gNodes, evalExpression/halfQuantize and shared traversal stacks from
// recursive_field.glsl. Header words:
// 0 type(7), 1 descBase(16), 2 dictBase, 3 nodeCount, 4 blendDelta bits,
// 5 quantBits, 6 root(0), 7 maxDepth, 8 coeffBase, 9 dictCount, 10 maxLods,
// 11 poolWords, 12 reserved, 13 validityClass, 14-15 reserved.
// Node descriptor (12 words) and dictionary entry (8 words) layouts are documented in
// src/compression/Algorithms.hpp / docs/FORMAT.md.

float symDecodeCoeff(int wordOff, int k, int quantBits, float step, bool reduced) {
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

float symSignedByte(uint u) {
    int s = int(u & 0xFFu);
    if (s >= 128) s -= 256;
    return float(s);
}

vec3 symApplyTransform(vec3 u, int transformId, int oxRaw, int oyRaw, int ozRaw, uint quatWord) {
    vec3 a = u + vec3(symSignedByte(uint(oxRaw)), symSignedByte(uint(oyRaw)), symSignedByte(uint(ozRaw))) / 64.0;
    int permId = clamp(transformId / 8, 0, 5);
    int signs = clamp(transformId % 8, 0, 7);
    ivec3 p;
    if (permId == 0) p = ivec3(0, 1, 2);
    else if (permId == 1) p = ivec3(0, 2, 1);
    else if (permId == 2) p = ivec3(1, 0, 2);
    else if (permId == 3) p = ivec3(1, 2, 0);
    else if (permId == 4) p = ivec3(2, 0, 1);
    else p = ivec3(2, 1, 0);
    vec3 b = vec3(a[p.x], a[p.y], a[p.z]);
    if ((signs & 1) != 0) b.x = -b.x;
    if ((signs & 2) != 0) b.y = -b.y;
    if ((signs & 4) != 0) b.z = -b.z;
    vec4 q = vec4(symSignedByte(quatWord & 0xFFu),
                  symSignedByte((quatWord >> 8u) & 0xFFu),
                  symSignedByte((quatWord >> 16u) & 0xFFu),
                  symSignedByte((quatWord >> 24u) & 0xFFu)) / 127.0;
    float ql = length(q);
    if (ql < 1e-5) return b;
    q /= ql;
    vec3 t = 2.0 * cross(q.xyz, b);
    return b + q.w * t + cross(q.xyz, t);
}

float symBlockCornerN(int wordOff, int quantBits, float step, bool reduced, ivec3 id, int N) {
    int idx = id.x + N * (id.y + N * id.z);
    return symDecodeCoeff(wordOff, idx, quantBits, step, reduced);
}

float symBlockEvalN(int wordOff, int quantBits, float step, bool reduced, vec3 v, int N) {
    float fm = float(N - 1);
    vec3 g = clamp((v + 1.0) * 0.5 * fm, 0.0, fm);
    ivec3 i0 = min(ivec3(floor(g)), ivec3(N - 2));
    vec3 f = clamp(g - vec3(i0), 0.0, 1.0);
    int x = i0.x, y = i0.y, z = i0.z;
    float c000 = symBlockCornerN(wordOff, quantBits, step, reduced, ivec3(x,     y,     z), N);
    float c100 = symBlockCornerN(wordOff, quantBits, step, reduced, ivec3(x + 1, y,     z), N);
    float c010 = symBlockCornerN(wordOff, quantBits, step, reduced, ivec3(x,     y + 1, z), N);
    float c110 = symBlockCornerN(wordOff, quantBits, step, reduced, ivec3(x + 1, y + 1, z), N);
    float c001 = symBlockCornerN(wordOff, quantBits, step, reduced, ivec3(x,     y,     z + 1), N);
    float c101 = symBlockCornerN(wordOff, quantBits, step, reduced, ivec3(x + 1, y,     z + 1), N);
    float c011 = symBlockCornerN(wordOff, quantBits, step, reduced, ivec3(x,     y + 1, z + 1), N);
    float c111 = symBlockCornerN(wordOff, quantBits, step, reduced, ivec3(x + 1, y + 1, z + 1), N);
    float c00 = mix(c000, c100, f.x);
    float c10 = mix(c010, c110, f.x);
    float c01 = mix(c001, c101, f.x);
    float c11 = mix(c011, c111, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

float symCosEval(int wordOff, int quantBits, float step, bool reduced, uint mask, int count, vec3 v) {
    float theta = 1.57079632679;
    float cx = cos(theta * (v.x + 1.0));
    float cy = cos(theta * (v.y + 1.0));
    float cz = cos(theta * (v.z + 1.0));
    float bx[3] = float[3](1.0, cx, 2.0 * cx * cx - 1.0);
    float by[3] = float[3](1.0, cy, 2.0 * cy * cy - 1.0);
    float bz[3] = float[3](1.0, cz, 2.0 * cz * cz - 1.0);
    float val = 0.0;
    int ci = 0;
    for (int mode = 0; mode < 27; ++mode) {
        if ((mask & (1u << uint(mode))) == 0u) continue;
        if (ci >= count) break;
        int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
        float c = symDecodeCoeff(wordOff, ci, quantBits, step, reduced);
        val += c * bx[i] * by[j] * bz[k];
        ++ci;
    }
    return val;
}

float symResidualEval(int wordOff, int quantBits, float step, bool reduced,
                      int count, int layers, int terms, vec3 u) {
    if (count <= 0 || layers <= 0) return 0.0;
    int tier = clamp(terms, 0, 2);
    int activeTerms = count;
    if (tier <= 0) activeTerms = max(1, (count + 2) / 3);
    else if (tier == 1) activeTerms = max(1, (2 * count + 2) / 3);
    activeTerms = clamp(activeTerms, 1, count);
    uint maskLo = gAlg[wordOff];
    uint maskHi = gAlg[wordOff + 1];
    int coeffBase = wordOff + 2;
    float tx[4], ty[4], tz[4];
    float tX = (u.x + 1.0) * 1.5;
    float tY = (u.y + 1.0) * 1.5;
    float tZ = (u.z + 1.0) * 1.5;
    float cX = cos(0.7853981633974483 * (tX + 0.5));
    float cY = cos(0.7853981633974483 * (tY + 0.5));
    float cZ = cos(0.7853981633974483 * (tZ + 0.5));
    const float a = 0.7071067811865476;
    tx[0] = 0.5; tx[1] = a * cX; tx[2] = a * (2.0 * cX * cX - 1.0); tx[3] = a * (4.0 * cX * cX * cX - 3.0 * cX);
    ty[0] = 0.5; ty[1] = a * cY; ty[2] = a * (2.0 * cY * cY - 1.0); ty[3] = a * (4.0 * cY * cY * cY - 3.0 * cY);
    tz[0] = 0.5; tz[1] = a * cZ; tz[2] = a * (2.0 * cZ * cZ - 1.0); tz[3] = a * (4.0 * cZ * cZ * cZ - 3.0 * cZ);
    float val = 0.0;
    int ci = 0;
    for (int mode = 0; mode < 64; ++mode) {
        bool on = (mode < 32) ? (((maskLo >> uint(mode)) & 1u) != 0u)
                              : (((maskHi >> uint(mode - 32)) & 1u) != 0u);
        if (!on) continue;
        if (ci >= activeTerms || ci >= count) break;
        float co = symDecodeCoeff(coeffBase, ci, quantBits, step, reduced);
        int kx = mode & 3;
        int ky = (mode >> 2) & 3;
        int kz = (mode >> 4) & 3;
        val += co * tx[kx] * ty[ky] * tz[kz];
        ++ci;
    }
    return val;
}

float symDictionaryEval(int symIdx, vec3 v, int quantBits, bool reduced, out float dictLip) {
    dictLip = 1.0;
    int dictCount = int(gAlg[9]);
    if (symIdx < 0 || symIdx >= dictCount) return 0.0;
    int base = int(gAlg[2]) + symIdx * 8;
    int family = int(gAlg[base] & 0xFFu);
    int wordOff = int(gAlg[base + 1]);
    int count = int(gAlg[base + 2]);
    float step = uintBitsToFloat(gAlg[base + 3]);
    dictLip = uintBitsToFloat(gAlg[base + 4]);
    uint mask = gAlg[base + 5];
    if (family == 0) return symBlockEvalN(wordOff, quantBits, step, reduced, v, 4);
    return symCosEval(wordOff, quantBits, step, reduced, mask, count, v);
}

// Evaluate the additive local model of nodeIdx in world units. terms is the independent
// evaluation-LOD residual/fallback truncation level (0,1,2); reduced half-quantizes decoded
// coefficients. localLip returns the node's stored field-Lipschitz bound.
float symModelValue(int nodeIdx, vec3 p, int terms, bool reduced, out float localLip) {
    int base = int(gAlg[1]) + nodeIdx * 12;
    uint w0 = gAlg[base + 0];
    int kind = int(w0 & 0xFFu);
    int transformId = int((w0 >> 16u) & 0xFFu);
    int resLayers = int((w0 >> 24u) & 0xFu);
    int resKind = int((w0 >> 28u) & 0xFu);
    uint w1 = gAlg[base + 1];
    uint w2 = gAlg[base + 2];
    int symIdx = int(w1 & 0xFFFFu);
    int ox = int((w1 >> 16u) & 0xFFu);
    int oy = int((w1 >> 24u) & 0xFFu);
    int oz = int(w2 & 0xFFu);
    uint quatWord = gAlg[base + 11];
    int ampRaw = int((w2 >> 8u) & 0xFFu);
    if (ampRaw >= 128) ampRaw -= 256;
    float amp = float(ampRaw) / 64.0;
    if (amp <= 0.01) amp = 1.0;
    int coeffOff = int(gAlg[base + 3]);
    int coeffCount = int(gAlg[base + 4]);
    float step = uintBitsToFloat(gAlg[base + 5]);
    uint metaWord = gAlg[base + 10];
    localLip = unpackHalf2x16(metaWord >> 16).x;
    if (localLip < 1.0) localLip = uintBitsToFloat(gAlg[base + 6]);
    if (localLip < 1.0) localLip = 1.0;
    int quantBits = int(gAlg[5]);
    vec3 center = gNodes[nodeIdx].centerHalf.xyz;
    float half_ = max(gNodes[nodeIdx].centerHalf.w, 1e-8);
    vec3 u = (p - center) / half_;
    vec3 v = symApplyTransform(u, transformId, ox, oy, oz, quatWord);
    float norm = 0.0;
    if (kind == 0 || kind == 1) {
        float dictLip = 1.0;
        float f = symDictionaryEval(symIdx, v, quantBits, reduced, dictLip);
        norm = amp * f;
        if (resKind == 1 && resLayers > 0 && coeffCount > 0)
            norm += symResidualEval(coeffOff, quantBits, step, reduced, coeffCount, resLayers, terms, u);
    } else if (kind == 2 || kind == 4) {
        int blkDim = 4;
        if (kind == 4) blkDim = coeffCount > 1000 ? 16 : 8;
        norm = symBlockEvalN(coeffOff, quantBits, step, reduced, v, blkDim);
    } else {
        int count = min(coeffCount, 10);
        int limit = count;
        if (terms <= 0) limit = 1;
        else if (terms == 1) limit = min(count, 4);
        float val = 0.0;
        for (int k = 0; k < limit; ++k) {
            float c = symDecodeCoeff(coeffOff, k, quantBits, step, reduced);
            if (k == 0) val += c;
            else if (k == 1) val += c * v.x;
            else if (k == 2) val += c * v.y;
            else if (k == 3) val += c * v.z;
            else if (k == 4) val += c * v.x * v.x;
            else if (k == 5) val += c * v.x * v.y;
            else if (k == 6) val += c * v.x * v.z;
            else if (k == 7) val += c * v.y * v.y;
            else if (k == 8) val += c * v.y * v.z;
            else val += c * v.z * v.z;
        }
        norm = val;
    }
    return half_ * norm;
}

float symNodeActivation(int idx, int depth, int cutoffDepth) {
#ifdef SDFC_REC_ACTIVATION
    if (cutoffDepth < 0) return gActivation[idx];
#endif
    return (depth <= cutoffDepth) ? 1.0 : 0.0;
}

// Bounded iterative traversal for absolute regional symbol models with spatial octant
// blending and per-leaf LOD activation mixing. At coarse LOD a parent cell's absolute
// approximation is used; finer LODs replace it by deeper child absolute models. During
// temporal transitions the child activation fraction blends parent and child absolute fields.
// No shader recursion: a bounded shared-memory stack walks active octants.
float evalSymbolField(ExprView v, vec3 p, int cutoffDepth, int terms, bool reduced,
                      out int leafOut, out float resMag, out float empErrOut, out float certErrOut,
                      out float lipOut, inout int resAcc, inout int octSteps) {
    const int kStack = kRecStack;
    int tbase = int(gl_LocalInvocationIndex) * kStack;
    gRecStackNode[tbase] = int(gAlg[6]);
    gRecStackW[tbase] = 1.0;
    gRecStackParent[tbase] = 0.0; // 0 = normal activation blend, 1 = forced fine-field traversal
    int sp = 1;
    float delta = max(abs(uintBitsToFloat(gAlg[4])), 1e-4);
    float result = 0.0;
    float maxEmp = 0.0;
    float maxCert = 0.0;
    bool allCert = true;
    float maxLip = 0.0;
    float maxRes = 0.0;
    float bestW = -1.0;
    int bestNode = int(gAlg[6]);
    int visited = 0;
    const int maxVisited = 160;
    int descBase = int(gAlg[1]);
    int maxDepth = int(gAlg[7]);
    while (sp > 0) {
        --sp;
        int curNode = gRecStackNode[tbase + sp];
        float w = gRecStackW[tbase + sp];
        bool forceFine = gRecStackParent[tbase + sp] > 0.5;
        if (visited >= maxVisited) break;
        if (w < 1e-4) continue;
        visited++;
        GpuNode n = gNodes[curNode];
        int depth = n.info.y;
        if (symNodeActivation(curNode, depth, cutoffDepth) <= 0.002) continue;
        bool hasChildren = (n.cp.x >= 0) && (depth < maxDepth);
        bool evalNode = false;
        float nodeW = w;
        if (hasChildren) {
            vec3 u = (p - n.centerHalf.xyz) / max(n.centerHalf.w, 1e-8);
            bool bx = abs(u.x) < delta;
            bool by = abs(u.y) < delta;
            bool bz = abs(u.z) < delta;
            if (!bx && !by && !bz) {
                int oct = ((u.x >= 0.0) ? 1 : 0) | ((u.y >= 0.0) ? 2 : 0) | ((u.z >= 0.0) ? 4 : 0);
                int child = n.cp.x + oct;
                float ca = symNodeActivation(child, gNodes[child].info.y, cutoffDepth);
                if (forceFine) {
                    if (ca > 0.002 && sp < kStack) {
                        gRecStackNode[tbase + sp] = child;
                        gRecStackW[tbase + sp] = w;
                        gRecStackParent[tbase + sp] = 1.0;
                        sp++;
                        continue;
                    }
                    evalNode = true;
                    nodeW = w;
                } else if (ca >= 0.998) {
                    if (sp < kStack) {
                        gRecStackNode[tbase + sp] = child;
                        gRecStackW[tbase + sp] = w;
                        gRecStackParent[tbase + sp] = 0.0;
                        sp++;
                        continue;
                    }
                    evalNode = true; nodeW = w;
                } else if (ca > 0.002) {
                    // First fractional activation boundary in a temporal LOD transition:
                    // blend this node's absolute field with the forced fine-field subtree.
                    if (sp < kStack) {
                        gRecStackNode[tbase + sp] = child;
                        gRecStackW[tbase + sp] = w * ca;
                        gRecStackParent[tbase + sp] = 1.0;
                        sp++;
                    }
                    nodeW = w * (1.0 - ca);
                    evalNode = nodeW > 0.0005;
                } else {
                    evalNode = true;
                    nodeW = w;
                }
            } else {
                float wpx = recAxisWeightPlus(u.x, delta);
                float wpy = recAxisWeightPlus(u.y, delta);
                float wpz = recAxisWeightPlus(u.z, delta);
                float wx0 = bx ? (1.0 - wpx) : (u.x < 0.0 ? 1.0 : 0.0);
                float wx1 = bx ? wpx : (u.x >= 0.0 ? 1.0 : 0.0);
                float wy0 = by ? (1.0 - wpy) : (u.y < 0.0 ? 1.0 : 0.0);
                float wy1 = by ? wpy : (u.y >= 0.0 ? 1.0 : 0.0);
                float wz0 = bz ? (1.0 - wpz) : (u.z < 0.0 ? 1.0 : 0.0);
                float wz1 = bz ? wpz : (u.z >= 0.0 ? 1.0 : 0.0);
                float nodeFrac = 0.0;
                for (int oct = 0; oct < 8; ++oct) {
                    float wc = ((oct & 1) != 0 ? wx1 : wx0) *
                               ((oct & 2) != 0 ? wy1 : wy0) *
                               ((oct & 4) != 0 ? wz1 : wz0);
                    if (wc < 1e-4) continue;
                    int child = n.cp.x + oct;
                    float ca = symNodeActivation(child, gNodes[child].info.y, cutoffDepth);
                    if (forceFine) {
                        if (ca > 0.002 && sp < kStack) {
                            gRecStackNode[tbase + sp] = child;
                            gRecStackW[tbase + sp] = w * wc;
                            gRecStackParent[tbase + sp] = 1.0;
                            sp++;
                        } else {
                            nodeFrac += wc;
                        }
                    } else if (ca <= 0.002) {
                        nodeFrac += wc;
                    } else if (ca >= 0.998) {
                        if (sp < kStack) {
                            gRecStackNode[tbase + sp] = child;
                            gRecStackW[tbase + sp] = w * wc;
                            gRecStackParent[tbase + sp] = 0.0;
                            sp++;
                        } else {
                            nodeFrac += wc;
                        }
                    } else {
                        nodeFrac += wc * (1.0 - ca);
                        if (sp < kStack) {
                            gRecStackNode[tbase + sp] = child;
                            gRecStackW[tbase + sp] = w * wc * ca;
                            gRecStackParent[tbase + sp] = 1.0;
                            sp++;
                        } else {
                            nodeFrac += wc * ca;
                        }
                    }
                }
                nodeW = w * nodeFrac;
                evalNode = nodeW > 0.0005;
            }
        } else {
            evalNode = true;
        }
        if (!evalNode) continue;
        float lip = 1.0;
        float val = symModelValue(curNode, p, terms, reduced, lip);
        int desc = descBase + curNode * 12;
        uint flags = (gAlg[desc] >> 8u) & 0xFFu;
        if ((flags & 3u) == 1u) val = max(val, 1e-5);
        else if ((flags & 3u) == 2u) val = min(val, -1e-5);
        float contrib = nodeW * val;
        result += contrib;
        float emp = uintBitsToFloat(gAlg[desc + 8]);
        float cert = uintBitsToFloat(gAlg[desc + 7]);
        bool certValid = (flags & 8u) != 0u;
        maxEmp = max(maxEmp, emp);
        if (certValid) maxCert = max(maxCert, cert); else allCert = false;
        maxLip = max(maxLip, max(lip, 1.0));
        maxRes = max(maxRes, abs(contrib));
        if (depth > 0) resAcc++;
        if (nodeW > bestW) { bestW = nodeW; bestNode = curNode; }
    }
    leafOut = bestNode;
    resMag = maxRes;
    empErrOut = maxEmp;
    certErrOut = allCert ? maxCert : -1.0;
    lipOut = max(maxLip, 1.0);
    octSteps += visited;
    return result;
}

#endif
