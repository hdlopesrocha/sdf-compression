#ifndef SDFC_NEURAL_FIELD_GLSL
#define SDFC_NEURAL_FIELD_GLSL

// Neural evolutionary hierarchical analytical SDF evaluator (FLDD evaluator type 14).
// Requires gAlg (alg_field.glsl), gNodes (nodes.glsl), primitiveSDF (primitives.glsl),
// halfQuantize (residual.glsl) and shared traversal stacks from recursive_field.glsl.
// Runtime never performs neural inference: only compact analytical instructions execute.

const int kNeuralMaxInstr = 96;
const int kNeuralMaxDictInstr = 32;
const int kNeuralMaxStack = 16;

float neuralReadParam(int idx) {
    int quantBits = int(gAlg[5]);
    int poolBase = int(gAlg[11]);
    if (quantBits == 32) return uintBitsToFloat(gAlg[poolBase + idx]);
    uint word = gAlg[poolBase + (idx >> 1)];
    vec2 h = unpackHalf2x16(word);
    return ((idx & 1) != 0) ? h.y : h.x;
}

vec3 neuralRotate(vec3 v, vec4 q) {
    float l = length(q);
    if (l < 1e-5) return v;
    q /= l;
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

vec3 neuralApplyFolds(vec3 q, uint flags, vec4 fp) {
    if ((flags & (FOLD_MIRROR_X | FOLD_MIRROR_Y | FOLD_MIRROR_Z)) != 0u) {
        if ((flags & FOLD_MIRROR_X) != 0u) q.x = abs(q.x);
        if ((flags & FOLD_MIRROR_Y) != 0u) q.y = abs(q.y);
        if ((flags & FOLD_MIRROR_Z) != 0u) q.z = abs(q.z);
    }
    if ((flags & (FOLD_REPEAT_X | FOLD_REPEAT_Y | FOLD_REPEAT_Z)) != 0u) {
        if ((flags & FOLD_REPEAT_X) != 0u && fp.x > 1e-6) q.x -= fp.x * round(q.x / fp.x);
        if ((flags & FOLD_REPEAT_Y) != 0u && fp.y > 1e-6) q.y -= fp.y * round(q.y / fp.y);
        if ((flags & FOLD_REPEAT_Z) != 0u && fp.z > 1e-6) q.z -= fp.z * round(q.z / fp.z);
    }
    if ((flags & FOLD_RADIAL) != 0u) {
        float n = fp.w;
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

float neuralPrimitiveLeaf(vec3 p, int paramOff, int primType, uint foldFlags) {
    vec3 center = vec3(neuralReadParam(paramOff + 0), neuralReadParam(paramOff + 1), neuralReadParam(paramOff + 2));
    vec4 q = vec4(neuralReadParam(paramOff + 3), neuralReadParam(paramOff + 4),
                  neuralReadParam(paramOff + 5), neuralReadParam(paramOff + 6));
    vec3 scale = max(vec3(neuralReadParam(paramOff + 7), neuralReadParam(paramOff + 8), neuralReadParam(paramOff + 9)), vec3(1e-5));
    float amp = neuralReadParam(paramOff + 10);
    float bias = neuralReadParam(paramOff + 11);
    float shape[8];
    for (int i = 0; i < 8; ++i) shape[i] = neuralReadParam(paramOff + 12 + i);
    vec4 foldParams = vec4(neuralReadParam(paramOff + 20), neuralReadParam(paramOff + 21),
                           neuralReadParam(paramOff + 22), neuralReadParam(paramOff + 23));
    vec3 local = neuralRotate(p - center, q) / scale;
    local = neuralApplyFolds(local, foldFlags, foldParams);
    GpuPrimDef def;
    def.type = uint(primType);
    def.reserved = 0u;
    for (int i = 0; i < 8; ++i) def.p[i] = shape[i];
    float d = primitiveSDF(def, local);
    float sf = min(scale.x, min(scale.y, scale.z));
    return amp * (sf * d) + bias;
}

float neuralPolyValue(int paramOff, int count, vec3 u, int terms) {
    int lim = count;
    if (terms <= 0) lim = 1;
    else if (terms == 1) lim = min(count, 4);
    lim = clamp(lim, 1, min(count, 10));
    float c[10];
    for (int i = 0; i < 10; ++i) c[i] = (i < count) ? neuralReadParam(paramOff + i) : 0.0;
    float x = u.x, y = u.y, z = u.z;
    float val = 0.0;
    if (lim > 0) val += c[0];
    if (lim > 1) val += c[1] * x;
    if (lim > 2) val += c[2] * y;
    if (lim > 3) val += c[3] * z;
    if (lim > 4) val += c[4] * x * x;
    if (lim > 5) val += c[5] * x * y;
    if (lim > 6) val += c[6] * x * z;
    if (lim > 7) val += c[7] * y * y;
    if (lim > 8) val += c[8] * y * z;
    if (lim > 9) val += c[9] * z * z;
    return val;
}

float neuralCombineOp(int op, float a, float b, float k) {
    if (op == 2) return min(a, b);
    if (op == 3) return max(a, b);
    if (op == 4) return max(a, -b);
    if (op == 5) return sminPoly(a, b, k);
    if (op == 6) return smaxPoly(a, b, k);
    if (op == 7) return smaxPoly(a, -b, k);
    if (op == 8) return a + b;
    return min(a, b);
}

// Dictionary entry evaluation: dictionary instructions may reference only primitives, polynomials
// and operators (validated; no nested dictionary references).
float neuralDictRefLeaf(vec3 p, int paramOff, int dictIdx, uint foldFlags) {
    vec3 center = vec3(neuralReadParam(paramOff + 0), neuralReadParam(paramOff + 1), neuralReadParam(paramOff + 2));
    vec4 q = vec4(neuralReadParam(paramOff + 3), neuralReadParam(paramOff + 4),
                  neuralReadParam(paramOff + 5), neuralReadParam(paramOff + 6));
    vec3 scale = max(vec3(neuralReadParam(paramOff + 7), neuralReadParam(paramOff + 8), neuralReadParam(paramOff + 9)), vec3(1e-5));
    float amp = neuralReadParam(paramOff + 10);
    float bias = neuralReadParam(paramOff + 11);
    vec4 foldParams = vec4(neuralReadParam(paramOff + 12), neuralReadParam(paramOff + 13),
                           neuralReadParam(paramOff + 14), neuralReadParam(paramOff + 15));
    vec3 local = neuralRotate(p - center, q) / scale;
    local = neuralApplyFolds(local, foldFlags, foldParams);
    int dictCount = int(gAlg[8]);
    if (dictIdx < 0 || dictIdx >= dictCount) return 1e9;
    int entry = int(gAlg[4]) + dictIdx * 8;
    int start = int(gAlg[entry + 1]);
    int count = clamp(int(gAlg[entry + 2]), 0, kNeuralMaxDictInstr);
    float st[kNeuralMaxStack];
    int sp = 0;
    for (int i = 0; i < kNeuralMaxDictInstr; ++i) {
        if (i >= count) break;
        int ib = start + i * 4;
        if (ib + 3 >= gAlg.length()) break;
        uint w0 = gAlg[ib];
        int op = int(w0 & 0xFFu);
        if (op == 0) {
            int type = int(gAlg[ib + 2]);
            uint folds = gAlg[ib + 3];
            float v = neuralPrimitiveLeaf(local, int(gAlg[ib + 1]), type, folds);
            if (sp < kNeuralMaxStack) st[sp++] = v;
        } else if (op == 9) {
            int off = int(gAlg[ib + 1]);
            int cc = int(gAlg[ib + 2]);
            float v = neuralPolyValue(off, cc, local, 2);
            if (sp < kNeuralMaxStack) st[sp++] = v;
        } else if (op >= 2 && op <= 8) {
            if (sp < 2) break;
            float b = st[--sp];
            float a = st[--sp];
            float k = uintBitsToFloat(gAlg[ib + 1]);
            st[sp++] = neuralCombineOp(op, a, b, k);
        }
    }
    float d = (sp == 1) ? st[0] : 1e9;
    float sf = min(scale.x, min(scale.y, scale.z));
    return amp * (sf * d) + bias;
}

float neuralEvalInstructions(int start, int count, vec3 p, vec3 nodeCenter, float nodeHalf,
                             int terms, bool reduced) {
    count = clamp(count, 0, kNeuralMaxInstr);
    float st[kNeuralMaxStack];
    int sp = 0;
    vec3 u = (p - nodeCenter) / max(nodeHalf, 1e-8);
    for (int i = 0; i < kNeuralMaxInstr; ++i) {
        if (i >= count) break;
        int ib = start + i * 4;
        if (ib + 3 >= gAlg.length()) break;
        uint w0 = gAlg[ib];
        int op = int(w0 & 0xFFu);
        float val = 0.0;
        bool push = false;
        if (op == 0) {
            val = neuralPrimitiveLeaf(p, int(gAlg[ib + 1]), int(gAlg[ib + 2]), gAlg[ib + 3]);
            push = true;
        } else if (op == 1) {
            val = neuralDictRefLeaf(p, int(gAlg[ib + 1]), int(gAlg[ib + 2]), gAlg[ib + 3]);
            push = true;
        } else if (op == 9) {
            int off = int(gAlg[ib + 1]);
            int cc = int(gAlg[ib + 2]);
            val = nodeHalf * neuralPolyValue(off, cc, u, terms);
            push = true;
        } else if (op >= 2 && op <= 8) {
            if (sp < 2) break;
            float b = st[--sp];
            float a = st[--sp];
            float k = uintBitsToFloat(gAlg[ib + 1]);
            val = neuralCombineOp(op, a, b, k);
            push = true;
        }
        if (push && sp < kNeuralMaxStack) st[sp++] = val;
    }
    float d = (sp >= 1) ? st[sp - 1] : 1e9;
    if (reduced) d = halfQuantize(d);
    return d;
}

// Evaluate absolute model of node (walking ancestor chain and combining absolute base + relative corrections).
float neuralModelValue(int nodeIdx, vec3 p, int terms, bool reduced, out float localLip) {
    int path[16];
    int n = 0;
    int cur = nodeIdx;
    for (int i = 0; i < 16 && cur >= 0; ++i) {
        path[n++] = cur;
        cur = gNodes[cur].cp.y;
    }
    int descBase = int(gAlg[1]);
    float val = 0.0;
    bool have = false;
    float lip = 1.0;
    for (int k = n - 1; k >= 0; --k) {
        int ni = path[k];
        int base = descBase + ni * 12;
        uint w0 = gAlg[base];
        int kind = int(w0 & 0xFFu);
        int cnt = int(gAlg[base + 2]);
        lip = max(lip, uintBitsToFloat(gAlg[base + 3]));
        if (kind == 1 || cnt <= 0) continue;
        vec3 center = gNodes[ni].centerHalf.xyz;
        float half_ = max(gNodes[ni].centerHalf.w, 1e-8);
        float mv = neuralEvalInstructions(int(gAlg[base + 1]), cnt, p, center, half_, terms, reduced);
        if (kind == 0) { val = mv; have = true; }
        else if (kind == 2) { val = have ? (val + mv) : mv; have = true; }
    }
    localLip = max(lip, 1.0);
    return have ? val : 1e9;
}

float neuralNodeActivation(int idx, int depth, int cutoffDepth) {
#ifdef SDFC_REC_ACTIVATION
    if (cutoffDepth < 0) return gActivation[idx];
#endif
    return (depth <= cutoffDepth) ? 1.0 : 0.0;
}

// Bounded iterative spatial traversal with smooth octant blending and LOD activation.
float evalNeuralField(ExprView v, vec3 p, int cutoffDepth, int terms, bool reduced,
                      out int leafOut, out float resMag, out float empErrOut, out float certErrOut,
                      out float lipOut, inout int resAcc, inout int octSteps) {
    const int kStack = kRecStack;
    int tbase = int(gl_LocalInvocationIndex) * kStack;
    gRecStackNode[tbase] = int(gAlg[6]);
    gRecStackW[tbase] = 1.0;
    gRecStackParent[tbase] = 0.0;
    int sp = 1;
    float delta = max(abs(uintBitsToFloat(gAlg[14])), 1e-4);
    float result = 0.0;
    float maxEmp = 0.0;
    float maxCert = 0.0;
    bool allCert = true;
    float maxLip = 1.0;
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
        if (neuralNodeActivation(curNode, depth, cutoffDepth) <= 0.002) continue;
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
                float ca = neuralNodeActivation(child, gNodes[child].info.y, cutoffDepth);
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
                    float ca = neuralNodeActivation(child, gNodes[child].info.y, cutoffDepth);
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
        float val = neuralModelValue(curNode, p, terms, reduced, lip);
        int desc = descBase + curNode * 12;
        uint flags = (gAlg[desc] >> 8u) & 0xFFu;
        if ((flags & 32u) != 0u) val = max(val, 1e-5);
        else if ((flags & 64u) != 0u) val = min(val, -1e-5);
        float contrib = nodeW * val;
        result += contrib;
        float emp = uintBitsToFloat(gAlg[desc + 4]);
        float cert = uintBitsToFloat(gAlg[desc + 5]);
        bool certValid = (flags & 16u) != 0u;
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
