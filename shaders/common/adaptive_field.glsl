#ifndef SDFC_ADAPTIVE_FIELD_GLSL
#define SDFC_ADAPTIVE_FIELD_GLSL

// Adaptive multi-codec hierarchical evaluator (FLDD evaluator type 13).
// Header words: 0 type(13), 1 descBase(16), 2 dictBase, 3 nodeCount, 4 blendDelta bits,
// 5 quantBits, 6 root(0), 7 maxDepth, 8 dictCount, 9 poolBase, 10 maxLods, 11 poolWords.
// Runtime node descriptor (16 words) and per-codec payload layout mirror AdaptiveBuilder.cpp.

float adaptiveHalfAt(int wordOff, int index) {
    uint word = gAlg[wordOff + (index >> 1)];
    return algHalfFromWord(word, index & 1);
}

float adaptiveTrilinearHalf(int wordOff, vec3 u) {
    vec3 g = clamp((u + 1.0) * 1.5, 0.0, 3.0);
    ivec3 i0 = min(ivec3(floor(g)), ivec3(2));
    vec3 f = clamp(g - vec3(i0), 0.0, 1.0);
    ivec3 i1 = i0 + ivec3(1);
    int x0 = i0.x, y0 = i0.y, z0 = i0.z;
    int x1 = i1.x, y1 = i1.y, z1 = i1.z;
    float c000 = adaptiveHalfAt(wordOff, x0 + 4 * (y0 + 4 * z0));
    float c100 = adaptiveHalfAt(wordOff, x1 + 4 * (y0 + 4 * z0));
    float c010 = adaptiveHalfAt(wordOff, x0 + 4 * (y1 + 4 * z0));
    float c110 = adaptiveHalfAt(wordOff, x1 + 4 * (y1 + 4 * z0));
    float c001 = adaptiveHalfAt(wordOff, x0 + 4 * (y0 + 4 * z1));
    float c101 = adaptiveHalfAt(wordOff, x1 + 4 * (y0 + 4 * z1));
    float c011 = adaptiveHalfAt(wordOff, x0 + 4 * (y1 + 4 * z1));
    float c111 = adaptiveHalfAt(wordOff, x1 + 4 * (y1 + 4 * z1));
    float c00 = mix(c000, c100, f.x);
    float c10 = mix(c010, c110, f.x);
    float c01 = mix(c001, c101, f.x);
    float c11 = mix(c011, c111, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

vec3 adaptiveTransformLocal(vec3 u, int transformId) {
    int permId = clamp(transformId / 8, 0, 5);
    int signs = clamp(transformId % 8, 0, 7);
    vec3 p;
    if (permId == 0) p = vec3(u.x, u.y, u.z);
    else if (permId == 1) p = vec3(u.x, u.z, u.y);
    else if (permId == 2) p = vec3(u.y, u.x, u.z);
    else if (permId == 3) p = vec3(u.y, u.z, u.x);
    else if (permId == 4) p = vec3(u.z, u.x, u.y);
    else p = vec3(u.z, u.y, u.x);
    if ((signs & 1) != 0) p.x = -p.x;
    if ((signs & 2) != 0) p.y = -p.y;
    if ((signs & 4) != 0) p.z = -p.z;
    return p;
}

float adaptivePolyEval(int wordOff, vec3 u, int terms) {
    int lim = 10;
    if (terms <= 0) lim = 1;
    else if (terms == 1) lim = 4;
    float c[10];
    for (int k = 0; k < 10; ++k) c[k] = uintBitsToFloat(gAlg[wordOff + k]);
    float val = 0.0;
    if (lim > 0) val += c[0];
    if (lim > 1) val += c[1] * u.x;
    if (lim > 2) val += c[2] * u.y;
    if (lim > 3) val += c[3] * u.z;
    if (lim > 4) val += c[4] * u.x * u.x;
    if (lim > 5) val += c[5] * u.x * u.y;
    if (lim > 6) val += c[6] * u.x * u.z;
    if (lim > 7) val += c[7] * u.y * u.y;
    if (lim > 8) val += c[8] * u.y * u.z;
    if (lim > 9) val += c[9] * u.z * u.z;
    return val;
}

float adaptiveBlockTransformEval(int pOff, int K, vec3 u, int terms) {
    if (K <= 0) return 0.0;
    int per = (K + 1) / 2;
    int activeTerms = K;
    if (terms <= 0) activeTerms = max(1, K / 4);
    else if (terms == 1) activeTerms = max(1, (3 * K) / 4);
    activeTerms = clamp(activeTerms, 1, K);
    float cx[4], cy[4], cz[4];
    float halfPi = 1.57079632679;
    for (int k = 0; k < 4; ++k) {
        cx[k] = cos(float(k) * halfPi * (u.x + 1.0));
        cy[k] = cos(float(k) * halfPi * (u.y + 1.0));
        cz[k] = cos(float(k) * halfPi * (u.z + 1.0));
    }
    float val = 0.0;
    for (int j = 0; j < 64; ++j) {
        if (j >= activeTerms) break;
        uint iw = gAlg[pOff + (j >> 1)];
        int ci = int((j & 1) != 0 ? ((iw >> 16u) & 0xFFFFu) : (iw & 0xFFFFu));
        if (ci < 0 || ci >= 64) continue;
        float co = uintBitsToFloat(gAlg[pOff + per + j]);
        int kx = ci & 3;
        int ky = (ci >> 2) & 3;
        int kz = (ci >> 4) & 3;
        val += co * cx[kx] * cy[ky] * cz[kz];
    }
    return val;
}

float adaptiveBC4LocalSample(int pOff, float offset, float range, ivec3 c) {
    int z = clamp(c.z, 0, 3);
    int x = clamp(c.x, 0, 3);
    int y = clamp(c.y, 0, 3);
    uint w0 = gAlg[pOff + z * 2];
    uint w1 = gAlg[pOff + z * 2 + 1];
    float tex = sdfcBC4Texel(w0, w1, 0, x + 4 * y);
    return offset + range * tex;
}

float adaptiveBC4LocalEval(int pOff, float offset, float range, vec3 u) {
    vec3 g = clamp((u + 1.0) * 1.5, 0.0, 3.0);
    ivec3 i0 = min(ivec3(floor(g)), ivec3(2));
    vec3 f = clamp(g - vec3(i0), 0.0, 1.0);
    ivec3 i1 = i0 + ivec3(1);
    float vals[8];
    for (int k = 0; k < 8; ++k) {
        ivec3 c = ivec3(((k & 1) != 0) ? i1.x : i0.x,
                        ((k & 2) != 0) ? i1.y : i0.y,
                        ((k & 4) != 0) ? i1.z : i0.z);
        vals[k] = adaptiveBC4LocalSample(pOff, offset, range, c);
    }
    float c00 = mix(vals[0], vals[1], f.x);
    float c10 = mix(vals[2], vals[3], f.x);
    float c01 = mix(vals[4], vals[5], f.x);
    float c11 = mix(vals[6], vals[7], f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

float adaptiveTTCorner(int pOff, int r1, int r2, int x, int y, int z) {
    int B = 4;
    int g1Off = pOff;
    int g2Off = pOff + B * r1;
    int g3Off = g2Off + r1 * B * r2;
    float s = 0.0;
    for (int a = 0; a < 4; ++a) {
        if (a >= r1) break;
        float v1 = uintBitsToFloat(gAlg[g1Off + x * r1 + a]);
        for (int b = 0; b < 4; ++b) {
            if (b >= r2) break;
            float v2 = uintBitsToFloat(gAlg[g2Off + (a * B + y) * r2 + b]);
            float v3 = uintBitsToFloat(gAlg[g3Off + b * B + z]);
            s += v1 * v2 * v3;
        }
    }
    return s;
}

float adaptiveTTLocalEval(int pOff, int r1, int r2, vec3 u) {
    vec3 g = clamp((u + 1.0) * 1.5, 0.0, 3.0);
    ivec3 i0 = min(ivec3(floor(g)), ivec3(2));
    vec3 f = clamp(g - vec3(i0), 0.0, 1.0);
    ivec3 i1 = i0 + ivec3(1);
    float vals[8];
    for (int k = 0; k < 8; ++k) {
        ivec3 c = ivec3(((k & 1) != 0) ? i1.x : i0.x,
                        ((k & 2) != 0) ? i1.y : i0.y,
                        ((k & 4) != 0) ? i1.z : i0.z);
        vals[k] = adaptiveTTCorner(pOff, r1, r2, c.x, c.y, c.z);
    }
    float c00 = mix(vals[0], vals[1], f.x);
    float c10 = mix(vals[2], vals[3], f.x);
    float c01 = mix(vals[4], vals[5], f.x);
    float c11 = mix(vals[6], vals[7], f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

bool adaptiveDescriptorIsRelative(int idx) {
    int base = int(gAlg[1]) + idx * 16;
    uint w0 = gAlg[base];
    int codec = int(w0 & 0xFFu);
    uint flags = w0 >> 16u;
    return codec == 2 && (flags & 16u) != 0u;
}

// Evaluate the model stored at node idx. Parent-predicted recursive models are relative
// corrections (isRelative=true); all other codecs return an absolute approximation.
float adaptiveModelRaw(int idx, vec3 p, ExprView v, int terms, bool reduced,
                       out float localLip, out bool isRelative) {
    int base = int(gAlg[1]) + idx * 16;
    uint w0 = gAlg[base + 0];
    int codec = int(w0 & 0xFFu);
    uint flags = w0 >> 16u;
    uint w3 = gAlg[base + 3];
    uint w4 = gAlg[base + 4];
    uint w5 = gAlg[base + 5];
    int pOff = int(gAlg[base + 1]);
    uint w12 = gAlg[base + 12];
    localLip = max(uintBitsToFloat(gAlg[base + 6]), 0.0);
    isRelative = (codec == 2 && (flags & 16u) != 0u);
    vec3 center = gNodes[idx].centerHalf.xyz;
    float half_ = max(gNodes[idx].centerHalf.w, 1e-8);
    vec3 u = (p - center) / half_;
    float val = 0.0;
    if (codec == 0) { // analytical expression
        val = (v.opCount > 0) ? evalExpression(v, p) : 0.0;
    } else if (codec == 1) { // hybrid expression + local quadratic
        float ev = (v.opCount > 0) ? evalExpression(v, p) : 0.0;
        val = ev + half_ * adaptivePolyEval(pOff, u, terms);
    } else if (codec == 2) { // recursive quadratic (absolute or parent-relative)
        val = half_ * adaptivePolyEval(pOff, u, terms);
    } else if (codec == 3) { // local predictive lattice
        val = half_ * adaptiveTrilinearHalf(pOff, u);
    } else if (codec == 4) { // sparse continuous cosine transform
        val = half_ * adaptiveBlockTransformEval(pOff, int(w12 & 0xFFFFu), u, terms);
    } else if (codec == 5) { // local BC4 texture blocks
        float offset = uintBitsToFloat(w4);
        float range = uintBitsToFloat(w5);
        val = half_ * adaptiveBC4LocalEval(pOff, offset, range, u);
    } else if (codec == 6) { // local lifting wavelet lattice
        val = half_ * adaptiveTrilinearHalf(pOff, u);
    } else if (codec == 7) { // shared symbol dictionary entry
        int symIdx = int(w3 & 0xFFFFu);
        int transformId = int((w3 >> 16u) & 0xFFFFu);
        int dictBase = int(gAlg[2]);
        int dictCount = int(gAlg[8]);
        if (symIdx >= 0 && symIdx < dictCount) {
            vec3 tv = adaptiveTransformLocal(u, transformId);
            float pat = adaptiveTrilinearHalf(dictBase + symIdx * 32, tv);
            float amp = uintBitsToFloat(w4);
            float bias = uintBitsToFloat(w5);
            float resid = adaptiveBlockTransformEval(pOff, int(w12 & 0xFFFFu), u, terms);
            val = half_ * (amp * pat + bias + resid);
        }
    } else if (codec == 8) { // local tensor-train cores
        int r1 = int(w12 & 0xFFu);
        int r2 = int((w12 >> 8u) & 0xFFu);
        val = half_ * adaptiveTTLocalEval(pOff, max(r1, 1), max(r2, 1), u);
    } else { // direct quantized lattice fallback
        val = half_ * adaptiveTrilinearHalf(pOff, u);
    }
    if (reduced) val = halfQuantize(val);
    return val;
}

float adaptiveNodeAbsoluteValue(int idx, vec3 p, ExprView v, int terms, bool reduced,
                                out float lipOut) {
    int path[10];
    int n = 0;
    int cur = idx;
    for (int i = 0; i < 10 && cur >= 0; ++i) {
        path[n++] = cur;
        cur = gNodes[cur].cp.y;
    }
    int baseK = -1;
    for (int k = 0; k < n; ++k) {
        if (!adaptiveDescriptorIsRelative(path[k])) { baseK = k; break; }
    }
    int startK = (baseK >= 0) ? baseK : (n - 1);
    float val = 0.0;
    float maxLip = 0.0;
    for (int k = startK; k >= 0; --k) {
        float ltmp = 0.0; bool rel = false;
        float mv = adaptiveModelRaw(path[k], p, v, terms, reduced, ltmp, rel);
        if (k == startK) {
            if (rel) val += mv; else val = mv;
        } else {
            val += mv;
        }
        maxLip = max(maxLip, ltmp);
    }
    lipOut = max(maxLip, 0.0);
    return val;
}

float adaptiveNodeActivation(int idx, int depth, int cutoffDepth) {
#ifdef SDFC_REC_ACTIVATION
    if (cutoffDepth < 0) return gActivation[idx];
#endif
    return (depth <= cutoffDepth) ? 1.0 : 0.0;
}

float evalAdaptiveField(ExprView v, vec3 p, int cutoffDepth, int terms, bool reduced,
                        out int leafOut, out float resMag, out float empErrOut, out float certErrOut,
                        out float lipOut, inout int resAcc, inout int octSteps) {
    const int kStack = kRecStack;
    int tbase = int(gl_LocalInvocationIndex) * kStack;
    int root = int(gAlg[6]);
    gRecStackNode[tbase] = root;
    gRecStackW[tbase] = 1.0;
    gRecStackParent[tbase] = 0.0;
    int sp = 1;
    float delta = max(abs(uintBitsToFloat(gAlg[4])), 1e-4);
    float result = 0.0;
    float maxEmp = 0.0;
    float maxCert = 0.0;
    bool allCert = true;
    float maxLip = 0.0;
    float maxRes = 0.0;
    float bestW = -1.0;
    int bestNode = root;
    int visited = 0;
    const int maxVisited = 192;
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
        if (adaptiveNodeActivation(curNode, depth, cutoffDepth) <= 0.002) continue;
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
                float ca = adaptiveNodeActivation(child, gNodes[child].info.y, cutoffDepth);
                if (forceFine) {
                    if (ca > 0.002 && sp < kStack) {
                        gRecStackNode[tbase + sp] = child;
                        gRecStackW[tbase + sp] = w;
                        gRecStackParent[tbase + sp] = 1.0;
                        sp++;
                        continue;
                    }
                    evalNode = true; nodeW = w;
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
                    if (sp < kStack) {
                        gRecStackNode[tbase + sp] = child;
                        gRecStackW[tbase + sp] = w * ca;
                        gRecStackParent[tbase + sp] = 1.0;
                        sp++;
                    }
                    nodeW = w * (1.0 - ca);
                    evalNode = nodeW > 0.0005;
                } else {
                    evalNode = true; nodeW = w;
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
                    float ca = adaptiveNodeActivation(child, gNodes[child].info.y, cutoffDepth);
                    if (forceFine) {
                        if (ca > 0.002 && sp < kStack) {
                            gRecStackNode[tbase + sp] = child;
                            gRecStackW[tbase + sp] = w * wc;
                            gRecStackParent[tbase + sp] = 1.0;
                            sp++;
                        } else nodeFrac += wc;
                    } else if (ca <= 0.002) {
                        nodeFrac += wc;
                    } else if (ca >= 0.998) {
                        if (sp < kStack) {
                            gRecStackNode[tbase + sp] = child;
                            gRecStackW[tbase + sp] = w * wc;
                            gRecStackParent[tbase + sp] = 0.0;
                            sp++;
                        } else nodeFrac += wc;
                    } else {
                        nodeFrac += wc * (1.0 - ca);
                        if (sp < kStack) {
                            gRecStackNode[tbase + sp] = child;
                            gRecStackW[tbase + sp] = w * wc * ca;
                            gRecStackParent[tbase + sp] = 1.0;
                            sp++;
                        } else nodeFrac += wc * ca;
                    }
                }
                nodeW = w * nodeFrac;
                evalNode = nodeW > 0.0005;
            }
        } else {
            evalNode = true;
        }
        if (!evalNode) continue;
        float lip = 0.0;
        float val = adaptiveNodeAbsoluteValue(curNode, p, v, terms, reduced, lip);
        uint w0 = gAlg[descBase + curNode * 16];
        uint flags = w0 >> 16u;
        if ((flags & 3u) == 1u) val = max(val, 1e-5);
        else if ((flags & 3u) == 2u) val = min(val, -1e-5);
        float contrib = nodeW * val;
        result += contrib;
        int desc = descBase + curNode * 16;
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

// ----------------------------------------------------------------------------
// Adaptive 2.0: analytic polynomial gradients, smooth blend-weight derivatives
// and the exact weighted-field gradient rule
//   grad D = sum_i (w_i grad D_i + D_i grad w_i).
// Optional specialized pipeline path (enabled with SDFC_ADAPTIVE_GRADIENT);
// the portable default uses the tetrahedral field-difference normal path,
// which differentiates the blended field including spatial blend weights.
// ----------------------------------------------------------------------------
#ifdef SDFC_ADAPTIVE_GRADIENT
vec3 adaptivePolyGrad(int wordOff, vec3 u, int maxTerms) {
    float c[10];
    int lim = clamp(maxTerms, 1, 10);
    for (int k = 0; k < 10; ++k) c[k] = uintBitsToFloat(gAlg[wordOff + k]);
    vec3 g = vec3(0.0);
    if (lim >= 2) g.x += c[1];
    if (lim >= 3) g.y += c[2];
    if (lim >= 4) g.z += c[3];
    if (lim >= 10) {
        g.x += 2.0 * c[4] * u.x + c[5] * u.y + c[6] * u.z;
        g.y += c[5] * u.x + 2.0 * c[7] * u.y + c[8] * u.z;
        g.z += c[6] * u.x + c[8] * u.y + 2.0 * c[9] * u.z;
    }
    return g;
}

vec3 adaptiveExpressionGrad(ExprView v, vec3 p, float eps) {
    if (v.opCount <= 0) return vec3(0.0);
    return vec3(
        (evalExpression(v, p + vec3(eps, 0.0, 0.0)) - evalExpression(v, p - vec3(eps, 0.0, 0.0))) / (2.0 * eps),
        (evalExpression(v, p + vec3(0.0, eps, 0.0)) - evalExpression(v, p - vec3(0.0, eps, 0.0))) / (2.0 * eps),
        (evalExpression(v, p + vec3(0.0, 0.0, eps)) - evalExpression(v, p - vec3(0.0, 0.0, eps))) / (2.0 * eps));
}

void adaptiveModelValueGradRaw(int idx, vec3 p, ExprView v, int terms, bool reduced,
                               out float val, out vec3 grad, out float localLip, out bool isRelative) {
    int base = int(gAlg[1]) + idx * 16;
    uint w0 = gAlg[base + 0];
    int codec = int(w0 & 0xFFu);
    int pOff = int(gAlg[base + 1]);
    uint w13 = gAlg[base + 13];
    int activeTerms = int(w13 & 0xFFFFu);
    if (activeTerms <= 0 || activeTerms > 10) activeTerms = 10;
    float lipTmp = 0.0; bool relTmp = false;
    val = adaptiveModelRaw(idx, p, v, terms, reduced, lipTmp, relTmp);
    localLip = lipTmp; isRelative = relTmp;
    vec3 center = gNodes[idx].centerHalf.xyz;
    float half_ = max(gNodes[idx].centerHalf.w, 1e-8);
    vec3 u = (p - center) / half_;
    if (codec == 2) {
        int lim = (terms <= 0) ? 1 : ((terms == 1) ? 4 : 10);
        lim = min(lim, activeTerms);
        grad = adaptivePolyGrad(pOff, u, lim);
        return;
    }
    if (codec == 1) {
        float eps = max(half_ * 0.002, 1e-5);
        int lim = (terms <= 0) ? 1 : ((terms == 1) ? 4 : 10);
        lim = min(lim, activeTerms);
        grad = adaptivePolyGrad(pOff, u, lim) + adaptiveExpressionGrad(v, p, eps);
        return;
    }
    float eps = max(half_ * 0.002, 1e-5);
    if (codec == 0) {
        grad = adaptiveExpressionGrad(v, p, eps);
        return;
    }
    float lip1, lip2; bool rel1, rel2;
    float vpx = adaptiveModelRaw(idx, p + vec3(eps, 0.0, 0.0), v, terms, false, lip1, rel1);
    float vmx = adaptiveModelRaw(idx, p - vec3(eps, 0.0, 0.0), v, terms, false, lip2, rel2);
    float vpy = adaptiveModelRaw(idx, p + vec3(0.0, eps, 0.0), v, terms, false, lip1, rel1);
    float vmy = adaptiveModelRaw(idx, p - vec3(0.0, eps, 0.0), v, terms, false, lip2, rel2);
    float vpz = adaptiveModelRaw(idx, p + vec3(0.0, 0.0, eps), v, terms, false, lip1, rel1);
    float vmz = adaptiveModelRaw(idx, p - vec3(0.0, 0.0, eps), v, terms, false, lip2, rel2);
    grad = vec3((vpx - vmx) / (2.0 * eps), (vpy - vmy) / (2.0 * eps), (vpz - vmz) / (2.0 * eps));
}

float recAdaptiveWeightDeriv(float u, float delta) {
    float t = clamp((u + delta) / (2.0 * delta), 0.0, 1.0);
    if (t <= 0.0 || t >= 1.0) return 0.0;
    return 6.0 * t * (1.0 - t) / (2.0 * delta);
}

shared float gAdStackGY[kRecThreads * kRecStack];
shared float gAdStackGZ[kRecThreads * kRecStack];

vec3 evalAdaptiveGradient(ExprView v, vec3 p, int cutoffDepth, int terms, bool reduced,
                          out float valueOut, out float lipOut) {
    const int kStack = kRecStack;
    int tbase = int(gl_LocalInvocationIndex) * kStack;
    int root = int(gAlg[6]);
    gRecStackNode[tbase] = root;
    gRecStackW[tbase] = 1.0;
    gRecStackParent[tbase] = 0.0;
    gRecStackErr[tbase] = 0.0;      // weight gradient x
    gAdStackGY[tbase] = 0.0;
    gAdStackGZ[tbase] = 0.0;
    int sp = 1;
    float delta = max(abs(uintBitsToFloat(gAlg[4])), 1e-4);
    float result = 0.0;
    vec3 grad = vec3(0.0);
    float maxLip = 1.0;
    int maxDepth = int(gAlg[7]);
    int visited = 0;
    while (sp > 0) {
        --sp;
        int curNode = gRecStackNode[tbase + sp];
        float w = gRecStackW[tbase + sp];
        vec3 wg = vec3(gRecStackErr[tbase + sp], gAdStackGY[tbase + sp], gAdStackGZ[tbase + sp]);
        bool forceFine = gRecStackParent[tbase + sp] > 0.5;
        if (visited >= 192) break;
        if (w < 1e-4) continue;
        visited++;
        GpuNode n = gNodes[curNode];
        int depth = n.info.y;
        if (adaptiveNodeActivation(curNode, depth, cutoffDepth) <= 0.002) continue;
        bool hasChildren = (n.cp.x >= 0) && (depth < maxDepth);
        bool evalNode = false;
        float nodeW = w;
        vec3 nodeWGrad = wg;
        if (hasChildren) {
            float invH = 1.0 / max(n.centerHalf.w, 1e-8);
            vec3 u = (p - n.centerHalf.xyz) / max(n.centerHalf.w, 1e-8);
            bool bx = abs(u.x) < delta, by = abs(u.y) < delta, bz = abs(u.z) < delta;
            if (!bx && !by && !bz) {
                int oct = ((u.x >= 0.0) ? 1 : 0) | ((u.y >= 0.0) ? 2 : 0) | ((u.z >= 0.0) ? 4 : 0);
                int child = n.cp.x + oct;
                float ca = adaptiveNodeActivation(child, gNodes[child].info.y, cutoffDepth);
                if (forceFine) {
                    if (ca > 0.002 && sp < kStack) {
                        gRecStackNode[tbase + sp] = child; gRecStackW[tbase + sp] = w; gRecStackParent[tbase + sp] = 1.0;
                        gRecStackErr[tbase + sp] = wg.x; gAdStackGY[tbase + sp] = wg.y; gAdStackGZ[tbase + sp] = wg.z;
                        sp++; continue;
                    }
                    evalNode = true; nodeW = w; nodeWGrad = wg;
                } else if (ca >= 0.998) {
                    if (sp < kStack) {
                        gRecStackNode[tbase + sp] = child; gRecStackW[tbase + sp] = w; gRecStackParent[tbase + sp] = 0.0;
                        gRecStackErr[tbase + sp] = wg.x; gAdStackGY[tbase + sp] = wg.y; gAdStackGZ[tbase + sp] = wg.z;
                        sp++; continue;
                    }
                    evalNode = true; nodeW = w; nodeWGrad = wg;
                } else if (ca > 0.002) {
                    if (sp < kStack) {
                        gRecStackNode[tbase + sp] = child; gRecStackW[tbase + sp] = w * ca; gRecStackParent[tbase + sp] = 1.0;
                        gRecStackErr[tbase + sp] = wg.x * ca; gAdStackGY[tbase + sp] = wg.y * ca; gAdStackGZ[tbase + sp] = wg.z * ca;
                        sp++;
                    }
                    nodeW = w * (1.0 - ca); nodeWGrad = wg * (1.0 - ca);
                    evalNode = nodeW > 0.0005;
                } else {
                    evalNode = true; nodeW = w; nodeWGrad = wg;
                }
            } else {
                float wpx = recAxisWeightPlus(u.x, delta);
                float wpy = recAxisWeightPlus(u.y, delta);
                float wpz = recAxisWeightPlus(u.z, delta);
                float dwpx = recAdaptiveWeightDeriv(u.x, delta) * invH;
                float dwpy = recAdaptiveWeightDeriv(u.y, delta) * invH;
                float dwpz = recAdaptiveWeightDeriv(u.z, delta) * invH;
                float wx0 = bx ? (1.0 - wpx) : (u.x < 0.0 ? 1.0 : 0.0);
                float wx1 = bx ? wpx : (u.x >= 0.0 ? 1.0 : 0.0);
                float wy0 = by ? (1.0 - wpy) : (u.y < 0.0 ? 1.0 : 0.0);
                float wy1 = by ? wpy : (u.y >= 0.0 ? 1.0 : 0.0);
                float wz0 = bz ? (1.0 - wpz) : (u.z < 0.0 ? 1.0 : 0.0);
                float wz1 = bz ? wpz : (u.z >= 0.0 ? 1.0 : 0.0);
                float dwx0 = bx ? -dwpx : 0.0, dwx1 = bx ? dwpx : 0.0;
                float dwy0 = by ? -dwpy : 0.0, dwy1 = by ? dwpy : 0.0;
                float dwz0 = bz ? -dwpz : 0.0, dwz1 = bz ? dwpz : 0.0;
                float nodeFrac = 0.0;
                vec3 nodeFracGrad = vec3(0.0);
                for (int oct = 0; oct < 8; ++oct) {
                    float wx = ((oct & 1) != 0 ? wx1 : wx0);
                    float wy = ((oct & 2) != 0 ? wy1 : wy0);
                    float wz = ((oct & 4) != 0 ? wz1 : wz0);
                    float dwx = ((oct & 1) != 0 ? dwx1 : dwx0);
                    float dwy = ((oct & 2) != 0 ? dwy1 : dwy0);
                    float dwz = ((oct & 4) != 0 ? dwz1 : dwz0);
                    float wc = wx * wy * wz;
                    if (wc < 1e-4) continue;
                    vec3 dwc = vec3(dwx * wy * wz, wx * dwy * wz, wx * wy * dwz);
                    int child = n.cp.x + oct;
                    float ca = adaptiveNodeActivation(child, gNodes[child].info.y, cutoffDepth);
                    vec3 childWGrad = wg * wc + w * dwc;
                    if (forceFine) {
                        if (ca > 0.002 && sp < kStack) {
                            gRecStackNode[tbase + sp] = child; gRecStackW[tbase + sp] = w * wc; gRecStackParent[tbase + sp] = 1.0;
                            gRecStackErr[tbase + sp] = childWGrad.x; gAdStackGY[tbase + sp] = childWGrad.y; gAdStackGZ[tbase + sp] = childWGrad.z;
                            sp++;
                        } else { nodeFrac += wc; nodeFracGrad += dwc; }
                    } else if (ca <= 0.002) {
                        nodeFrac += wc; nodeFracGrad += dwc;
                    } else if (ca >= 0.998) {
                        if (sp < kStack) {
                            gRecStackNode[tbase + sp] = child; gRecStackW[tbase + sp] = w * wc; gRecStackParent[tbase + sp] = 0.0;
                            gRecStackErr[tbase + sp] = childWGrad.x; gAdStackGY[tbase + sp] = childWGrad.y; gAdStackGZ[tbase + sp] = childWGrad.z;
                            sp++;
                        } else { nodeFrac += wc; nodeFracGrad += dwc; }
                    } else {
                        nodeFrac += wc * (1.0 - ca);
                        nodeFracGrad += dwc * (1.0 - ca);
                        if (sp < kStack) {
                            gRecStackNode[tbase + sp] = child; gRecStackW[tbase + sp] = w * wc * ca; gRecStackParent[tbase + sp] = 1.0;
                            gRecStackErr[tbase + sp] = childWGrad.x * ca; gAdStackGY[tbase + sp] = childWGrad.y * ca; gAdStackGZ[tbase + sp] = childWGrad.z * ca;
                            sp++;
                        } else { nodeFrac += wc * ca; nodeFracGrad += dwc * ca; }
                    }
                }
                nodeW = w * nodeFrac;
                nodeWGrad = wg * nodeFrac + w * nodeFracGrad;
                evalNode = nodeW > 0.0005;
            }
        } else {
            evalNode = true;
        }
        if (!evalNode) continue;
        int path[10];
        int pn = 0;
        int cur = curNode;
        for (int i = 0; i < 10 && cur >= 0; ++i) { path[pn++] = cur; cur = gNodes[cur].cp.y; }
        int baseK = -1;
        for (int k = 0; k < pn; ++k) { if (!adaptiveDescriptorIsRelative(path[k])) { baseK = k; break; } }
        int startK = (baseK >= 0) ? baseK : (pn - 1);
        float val = 0.0;
        vec3 gpath = vec3(0.0);
        for (int k = startK; k >= 0; --k) {
            float mv; vec3 mg; float ltmp; bool relTmp;
            adaptiveModelValueGradRaw(path[k], p, v, terms, reduced, mv, mg, ltmp, relTmp);
            maxLip = max(maxLip, max(ltmp, 1.0));
            if (k == startK) { if (relTmp) { val += mv; gpath += mg; } else { val = mv; gpath = mg; } }
            else { val += mv; gpath += mg; }
        }
        uint w0 = gAlg[int(gAlg[1]) + curNode * 16];
        uint flags = w0 >> 16u;
        if ((flags & 3u) == 1u && val < 1e-5) { val = 1e-5; gpath = vec3(0.0); }
        else if ((flags & 3u) == 2u && val > -1e-5) { val = -1e-5; gpath = vec3(0.0); }
        result += nodeW * val;
        grad += nodeW * gpath + val * nodeWGrad;
    }
    valueOut = result;
    lipOut = max(maxLip, 1.0);
    return grad;
}
#endif // SDFC_ADAPTIVE_GRADIENT

#endif
