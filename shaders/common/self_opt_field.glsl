#ifndef SDFC_SELF_OPT_FIELD_GLSL
#define SDFC_SELF_OPT_FIELD_GLSL

// Self-optimizing hierarchical SDF evaluator (FLDD evaluator type 6).
// Requires gAlg, gNodes, evalExpression and shared traversal stack arrays/constants
// from recursive_field.glsl. When SDFC_REC_ACTIVATION is defined, gActivation must exist.
//
// Header: 0 type(6), 1 descBase(16), 2 coeffBase, 3 nodeCount, 4 blendDelta bits,
// 5 quantBits, 6 root(0), 7 maxDepth, 8 totalCoeffs, 9 uniqueCoeffWords, 10 maxLods,
// 11 usesExpression, 12 flags, 13 validityClass, 14-15 reserved.
// Descriptor (10 words): 0 type|flags<<8, 1 coeffOffset, 2 coeffCount, 3 stepBits,
// 4 localLipBits, 5 aux(mask/prim), 6 certifiedBoundBits, 7 empiricalErrorBits,
// 8 evalCostBits, 9 meta(candidateCount|paretoCount<<8|decision<<16|boundType<<24).

shared float gRecStackLip[kRecThreads * kRecStack];
shared float gRecStackCert[kRecThreads * kRecStack];

float soDecodeCoeff(int wordOff, int k, int quantBits, float step, bool reduced) {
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

float soEvalLocalPrimitive(int type, int wordOff, int cstart, int quantBits, float step, bool reduced,
                           vec3 u, float half_) {
    vec3 center = vec3(soDecodeCoeff(wordOff, cstart + 8, quantBits, step, reduced),
                       soDecodeCoeff(wordOff, cstart + 9, quantBits, step, reduced),
                       soDecodeCoeff(wordOff, cstart + 10, quantBits, step, reduced));
    float scale = soDecodeCoeff(wordOff, cstart + 11, quantBits, step, reduced);
    float bias = soDecodeCoeff(wordOff, cstart + 12, quantBits, step, reduced);
    vec3 q = u - center;
    float d = 1e9;
    if (type == 0) {
        float r = max(soDecodeCoeff(wordOff, cstart + 0, quantBits, step, reduced), 1e-5);
        d = length(q) - r;
    } else if (type == 1) {
        vec3 r = max(vec3(soDecodeCoeff(wordOff, cstart + 0, quantBits, step, reduced),
                          soDecodeCoeff(wordOff, cstart + 1, quantBits, step, reduced),
                          soDecodeCoeff(wordOff, cstart + 2, quantBits, step, reduced)), vec3(1e-5));
        vec3 qr = q / r;
        float k0 = length(qr);
        float k1 = length(qr / r);
        if (k1 < 1e-8) d = -min(r.x, min(r.y, r.z));
        else d = k0 * (k0 - 1.0) / k1;
    } else if (type == 2) {
        vec3 b = vec3(soDecodeCoeff(wordOff, cstart + 0, quantBits, step, reduced),
                      soDecodeCoeff(wordOff, cstart + 1, quantBits, step, reduced),
                      soDecodeCoeff(wordOff, cstart + 2, quantBits, step, reduced));
        d = sdBox(q, b);
    } else if (type == 3) {
        vec3 b = vec3(soDecodeCoeff(wordOff, cstart + 0, quantBits, step, reduced),
                      soDecodeCoeff(wordOff, cstart + 1, quantBits, step, reduced),
                      soDecodeCoeff(wordOff, cstart + 2, quantBits, step, reduced));
        float r = soDecodeCoeff(wordOff, cstart + 3, quantBits, step, reduced);
        d = sdRoundedBox(q, b, r);
    } else if (type == 4) {
        float h = soDecodeCoeff(wordOff, cstart + 0, quantBits, step, reduced);
        float r = soDecodeCoeff(wordOff, cstart + 1, quantBits, step, reduced);
        d = sdCapsuleY(q, h, r);
    } else if (type == 5) {
        float h = soDecodeCoeff(wordOff, cstart + 0, quantBits, step, reduced);
        float r = soDecodeCoeff(wordOff, cstart + 1, quantBits, step, reduced);
        d = sdCylinderY(q, h, r);
    } else if (type == 6) {
        float h = soDecodeCoeff(wordOff, cstart + 0, quantBits, step, reduced);
        float r1 = soDecodeCoeff(wordOff, cstart + 1, quantBits, step, reduced);
        float r2 = soDecodeCoeff(wordOff, cstart + 2, quantBits, step, reduced);
        d = sdCappedCone(q, h, r1, r2);
    } else if (type == 7) {
        float R = soDecodeCoeff(wordOff, cstart + 0, quantBits, step, reduced);
        float r = soDecodeCoeff(wordOff, cstart + 1, quantBits, step, reduced);
        d = sdTorusY(q, R, r);
    } else if (type == 8) {
        vec3 n = vec3(soDecodeCoeff(wordOff, cstart + 0, quantBits, step, reduced),
                      soDecodeCoeff(wordOff, cstart + 1, quantBits, step, reduced),
                      soDecodeCoeff(wordOff, cstart + 2, quantBits, step, reduced));
        float off = soDecodeCoeff(wordOff, cstart + 3, quantBits, step, reduced);
        d = dot(n, q) - off;
    }
    return half_ * scale * d + bias;
}

float soModelValue(int nodeIdx, vec3 p, int terms, bool reduced, ExprView v, out float localLip) {
    int base = int(gAlg[1]) + nodeIdx * 10;
    uint w0 = gAlg[base + 0];
    int type = int(w0 & 0xFFu);
    uint flags = (w0 >> 8);
    int transform = int((flags >> 8u) & 7u);
    int wordOff = int(gAlg[base + 1]);
    int count = int(gAlg[base + 2]);
    float step = uintBitsToFloat(gAlg[base + 3]);
    uint metaWord = gAlg[base + 9];
    localLip = unpackHalf2x16(metaWord >> 16).x;
    if (localLip < 1.0) localLip = uintBitsToFloat(gAlg[base + 4]);
    if (localLip < 1.0) localLip = 1.0;
    uint aux = gAlg[base + 5];
    int quantBits = int(gAlg[5]);
    if (type == 4) {
        float val = evalExpression(v, p);
        return reduced ? halfQuantize(val) : val;
    }
    if (count <= 0) return 0.0;
    if (type == 0) return soDecodeCoeff(wordOff, 0, quantBits, step, reduced);
    vec3 center = gNodes[nodeIdx].centerHalf.xyz;
    float half_ = max(gNodes[nodeIdx].centerHalf.w, 1e-8);
    vec3 u = (p - center) / half_;
    if (type == 1) {
        if ((transform & 1) != 0) u.x = -u.x;
        if ((transform & 2) != 0) u.y = -u.y;
        if ((transform & 4) != 0) u.z = -u.z;
        float c0 = soDecodeCoeff(wordOff, 0, quantBits, step, reduced);
        if (terms <= 0) return c0;
        float c1 = soDecodeCoeff(wordOff, 1, quantBits, step, reduced);
        float c2 = soDecodeCoeff(wordOff, 2, quantBits, step, reduced);
        float c3 = soDecodeCoeff(wordOff, 3, quantBits, step, reduced);
        return c0 + c1 * u.x + c2 * u.y + c3 * u.z;
    }
    if (type == 2) {
        if ((transform & 1) != 0) u.x = -u.x;
        if ((transform & 2) != 0) u.y = -u.y;
        if ((transform & 4) != 0) u.z = -u.z;
        float c0 = soDecodeCoeff(wordOff, 0, quantBits, step, reduced);
        if (terms <= 0) return c0;
        float c1 = soDecodeCoeff(wordOff, 1, quantBits, step, reduced);
        float c2 = soDecodeCoeff(wordOff, 2, quantBits, step, reduced);
        float c3 = soDecodeCoeff(wordOff, 3, quantBits, step, reduced);
        float lin = c0 + c1 * u.x + c2 * u.y + c3 * u.z;
        if (terms == 1) return lin;
        float c4 = soDecodeCoeff(wordOff, 4, quantBits, step, reduced);
        float c5 = soDecodeCoeff(wordOff, 5, quantBits, step, reduced);
        float c6 = soDecodeCoeff(wordOff, 6, quantBits, step, reduced);
        float c7 = soDecodeCoeff(wordOff, 7, quantBits, step, reduced);
        float c8 = soDecodeCoeff(wordOff, 8, quantBits, step, reduced);
        float c9 = soDecodeCoeff(wordOff, 9, quantBits, step, reduced);
        return lin + c4 * u.x * u.x + c5 * u.x * u.y + c6 * u.x * u.z
                   + c7 * u.y * u.y + c8 * u.y * u.z + c9 * u.z * u.z;
    }
    if (type == 3) {
        if ((transform & 1) != 0) u.x = -u.x;
        if ((transform & 2) != 0) u.y = -u.y;
        if ((transform & 4) != 0) u.z = -u.z;
        float theta = 1.57079632679;
        float cx = cos(theta * (u.x + 1.0));
        float cy = cos(theta * (u.y + 1.0));
        float cz = cos(theta * (u.z + 1.0));
        float bx[3] = float[3](1.0, cx, 2.0 * cx * cx - 1.0);
        float by[3] = float[3](1.0, cy, 2.0 * cy * cy - 1.0);
        float bz[3] = float[3](1.0, cz, 2.0 * cz * cz - 1.0);
        float val = 0.0;
        int ci = 0;
        uint mask = aux;
        for (int mode = 0; mode < 27; ++mode) {
            if ((mask & 1u) == 0u) { mask >>= 1u; continue; }
            mask >>= 1u;
            if (ci >= count) break;
            int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
            int freq = i + j + k;
            float c = soDecodeCoeff(wordOff, ci, quantBits, step, reduced);
            ++ci;
            if (terms <= 0 && freq > 0) continue;
            if (terms == 1 && freq > 1) continue;
            val += c * bx[i] * by[j] * bz[k];
        }
        return val;
    }
    if (type == 5) {
        return soEvalLocalPrimitive(int(aux & 0xFu), wordOff, 0, quantBits, step, reduced, u, half_);
    }
    if (type == 6) {
        if ((transform & 1) != 0) u.x = -u.x;
        if ((transform & 2) != 0) u.y = -u.y;
        if ((transform & 4) != 0) u.z = -u.z;
        float val = 0.0;
        int ci = 0;
        uint mask = aux;
        for (int mode = 0; mode < 8; ++mode) {
            if ((mask & 1u) == 0u) { mask >>= 1u; continue; }
            mask >>= 1u;
            if (ci >= count) break;
            float c = soDecodeCoeff(wordOff, ci, quantBits, step, reduced);
            ++ci;
            int degree = ((mode & 1) != 0 ? 1 : 0) + ((mode & 2) != 0 ? 1 : 0) + ((mode & 4) != 0 ? 1 : 0);
            if (terms <= 0 && degree > 0) continue;
            if (terms == 1 && degree > 1) continue;
            float b = 1.0;
            if ((mode & 1) != 0) b *= u.x;
            if ((mode & 2) != 0) b *= u.y;
            if ((mode & 4) != 0) b *= u.z;
            val += c * b;
        }
        return val;
    }
    if (type == 7) {
        int op = int(aux & 7u);
        int t1 = int((aux >> 4u) & 0xFu);
        int t2 = int((aux >> 8u) & 0xFu);
        float v1 = soEvalLocalPrimitive(t1, wordOff, 0, quantBits, step, reduced, u, half_);
        float v2 = soEvalLocalPrimitive(t2, wordOff, 13, quantBits, step, reduced, u, half_);
        if (op == 0) return v1 + v2;
        if (op == 1) return min(v1, v2);
        if (op == 2) {
            float k = soDecodeCoeff(wordOff, 26, quantBits, step, reduced);
            return sminPoly(v1, v2, k);
        }
        if (op == 3) return max(v1, v2);
        if (op == 4) return max(v1, -v2);
        return v1;
    }
    return 0.0;
}

float soNodeActivation(int idx, int depth, int cutoffDepth) {
#ifdef SDFC_REC_ACTIVATION
    if (cutoffDepth < 0) return gActivation[idx];
#endif
    return (depth <= cutoffDepth) ? 1.0 : 0.0;
}

// Bounded iterative traversal with smooth octant blending; returns field value and
// effective empirical/certified error bounds and accumulated Lipschitz path bound.
float evalSelfOptField(ExprView v, vec3 p, int cutoffDepth, int terms, bool reduced,
                       out int leafOut, out float resMag, out float empErrOut, out float certErrOut,
                       out float lipOut, inout int resAcc, inout int octSteps) {
    const int kStack = kRecStack;
    int tbase = int(gl_LocalInvocationIndex) * kStack;
    int sp = 0;
    bool haveCur = true;
    int curNode = int(gAlg[6]);
    float curW = 1.0;
    float curParent = 0.0;
    float curEmp = 0.0;
    float curCert = 0.0;
    float curLip = 0.0;
    float result = 0.0;
    float bestW = -1.0;
    int bestNode = int(gAlg[6]);
    float maxCorr = 0.0;
    float maxEmp = 0.0;
    float maxCert = 1e9;
    bool allCert = true;
    float maxLip = 0.0;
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
            curEmp = gRecStackErr[tbase + sp];
            curCert = gRecStackCert[tbase + sp];
            curLip = gRecStackLip[tbase + sp];
            haveCur = true;
        }
        if (visited >= maxVisited) break;
        GpuNode n = gNodes[curNode];
        visited++;
        int depth = n.info.y;
        float act = soNodeActivation(curNode, depth, cutoffDepth);
        float localLip = 0.0;
        float mval = (act > 0.002) ? soModelValue(curNode, p, terms, reduced, v, localLip) : 0.0;
        float nodeTotal = curParent + act * mval;
        int desc = int(gAlg[1]) + curNode * 10;
        uint w0 = gAlg[desc + 0];
        uint flags = (w0 >> 8);
        uint mflags = flags & 0xFFu;
        float nodeEmp = uintBitsToFloat(gAlg[desc + 7]);
        float nodeCert = uintBitsToFloat(gAlg[desc + 6]);
        bool certValid = (mflags & 8u) != 0u;
        float effEmp = (act > 0.002) ? nodeEmp : curEmp;
        float effCert = (act > 0.002) ? (certValid ? nodeCert : -1.0) : curCert;
        float effLip = (act > 0.002) ? max(localLip, 1.0) : curLip;
        if (act > 0.002) {
            if (depth > 0) activeModels++;
            float contrib = abs(act * mval);
            if (contrib > maxCorr) maxCorr = contrib;
        }
        if (n.cp.x < 0) {
            if (act > 0.002) {
                if ((mflags & 3u) == 1u) nodeTotal = max(nodeTotal, 1e-5);
                else if ((mflags & 3u) == 2u) nodeTotal = min(nodeTotal, -1e-5);
            }
            result += curW * nodeTotal;
            maxEmp = max(maxEmp, effEmp);
            if (effCert < 0.0) allCert = false; else maxCert = min(maxCert, maxCert + 0.0) + 0.0;
            if (effCert >= 0.0) maxCert = max(maxCert > 1e8 ? 0.0 : maxCert, effCert); else allCert = false;
            maxLip = max(maxLip, effLip);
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
            float cact = soNodeActivation(child, gNodes[child].info.y, cutoffDepth);
            if (cact <= 0.002) {
                result += curW * nodeTotal;
                maxEmp = max(maxEmp, effEmp);
                if (effCert < 0.0) allCert = false; else maxCert = max(maxCert > 1e8 ? 0.0 : maxCert, effCert);
                maxLip = max(maxLip, effLip);
                if (curW > bestW) { bestW = curW; bestNode = child; }
                haveCur = false;
            } else {
                curNode = child;
                curParent = nodeTotal;
                curEmp = effEmp;
                curCert = effCert;
                curLip = effLip;
            }
            continue;
        }
        int nx = bx ? 2 : 1, ny = by ? 2 : 1, nz = bz ? 2 : 1;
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
                        result += childW * nodeTotal;
                        maxEmp = max(maxEmp, effEmp);
                        if (effCert < 0.0) allCert = false; else maxCert = max(maxCert > 1e8 ? 0.0 : maxCert, effCert);
                        continue;
                    }
                    int child = n.cp.x + oct;
                    float cact = soNodeActivation(child, gNodes[child].info.y, cutoffDepth);
                    if (cact <= 0.002) {
                        result += childW * nodeTotal;
                        maxEmp = max(maxEmp, effEmp);
                        if (effCert < 0.0) allCert = false; else maxCert = max(maxCert > 1e8 ? 0.0 : maxCert, effCert);
                        maxLip = max(maxLip, effLip);
                        if (childW > bestW) { bestW = childW; bestNode = child; }
                        continue;
                    }
                    if (sp < kStack) {
                        gRecStackNode[tbase + sp] = child;
                        gRecStackW[tbase + sp] = childW;
                        gRecStackParent[tbase + sp] = nodeTotal;
                        gRecStackErr[tbase + sp] = effEmp;
                        gRecStackCert[tbase + sp] = effCert;
                        gRecStackLip[tbase + sp] = effLip;
                        sp++;
                    } else {
                        result += childW * nodeTotal;
                        maxEmp = max(maxEmp, effEmp);
                        if (effCert < 0.0) allCert = false; else maxCert = max(maxCert > 1e8 ? 0.0 : maxCert, effCert);
                        maxLip = max(maxLip, effLip);
                    }
                }
            }
        }
        haveCur = false;
    }
    leafOut = bestNode;
    resMag = maxCorr;
    empErrOut = maxEmp;
    certErrOut = allCert ? maxCert : -1.0;
    lipOut = max(maxLip, 1.0);
    resAcc += activeModels;
    octSteps += visited;
    return result;
}

#endif
