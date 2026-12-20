#ifndef SDFC_NEURAL_FIELD_GLSL
#define SDFC_NEURAL_FIELD_GLSL

// Neural evolutionary hierarchical analytical SDF evaluator (FLDD evaluator type 14).
// Requires gAlg (alg_field.glsl), gNodes (nodes.glsl), primitiveSDF (primitives.glsl),
// halfQuantize (residual.glsl) and shared traversal stacks from recursive_field.glsl.
// Runtime never performs neural inference: only compact analytical instructions execute.

const int kNeuralMaxInstr = 96;
const int kNeuralMaxStack = 16;
shared float gNeuralEvalStack[64 * kNeuralMaxStack];

float neuralReadParam(int idx) {
    int poolBase = int(gAlg[11]);
    if (int(gAlg[5]) == 32) return uintBitsToFloat(gAlg[poolBase + idx]);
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
    GpuPrimInstance inst;
    inst.primDef = 0u;
    inst.foldFlags = flags;
    inst.distScale = 1.0;
    inst.foldParams[0] = fp.x; inst.foldParams[1] = fp.y; inst.foldParams[2] = fp.z; inst.foldParams[3] = fp.w;
    return applyInstanceFolds(q, inst);
}

vec3 neuralSafeScale(vec3 s) {
    return vec3(abs(s.x) < 1e-5 ? (s.x < 0.0 ? -1e-5 : 1e-5) : s.x,
                abs(s.y) < 1e-5 ? (s.y < 0.0 ? -1e-5 : 1e-5) : s.y,
                abs(s.z) < 1e-5 ? (s.z < 0.0 ? -1e-5 : 1e-5) : s.z);
}

float neuralShapeSDF(int primType, int shapeOff, vec3 q, bool conservative) {
    if (primType == 1 && conservative) {
        // 1-Lipschitz conservative ellipsoid SDF: exact same zero surface, gradient norm <= 1.
        vec3 r = max(vec3(neuralReadParam(shapeOff + 0), neuralReadParam(shapeOff + 1),
                          neuralReadParam(shapeOff + 2)), vec3(1e-5));
        return (length(q / r) - 1.0) * min(r.x, min(r.y, r.z));
    }
    GpuPrimDef def;
    def.type = uint(primType);
    def.reserved = 0u;
    def.p[0] = neuralReadParam(shapeOff + 0);
    def.p[1] = neuralReadParam(shapeOff + 1);
    def.p[2] = neuralReadParam(shapeOff + 2);
    def.p[3] = neuralReadParam(shapeOff + 3);
    def.p[4] = neuralReadParam(shapeOff + 4);
    def.p[5] = neuralReadParam(shapeOff + 5);
    def.p[6] = neuralReadParam(shapeOff + 6);
    def.p[7] = neuralReadParam(shapeOff + 7);
    return primitiveSDF(def, q);
}

float neuralPrimitiveLeaf(vec3 p, int paramOff, int primType, uint foldFlags) {
    vec3 center = vec3(neuralReadParam(paramOff + 0), neuralReadParam(paramOff + 1), neuralReadParam(paramOff + 2));
    vec4 q = vec4(neuralReadParam(paramOff + 3), neuralReadParam(paramOff + 4),
                  neuralReadParam(paramOff + 5), neuralReadParam(paramOff + 6));
    vec3 scale = neuralSafeScale(vec3(neuralReadParam(paramOff + 7), neuralReadParam(paramOff + 8), neuralReadParam(paramOff + 9)));
    float amp = neuralReadParam(paramOff + 10);
    float bias = neuralReadParam(paramOff + 11);
    vec4 foldParams = vec4(neuralReadParam(paramOff + 20), neuralReadParam(paramOff + 21),
                           neuralReadParam(paramOff + 22), neuralReadParam(paramOff + 23));
    vec3 local = neuralRotate(p - center, q) / scale;
    local = neuralApplyFolds(local, foldFlags, foldParams);
    float d = neuralShapeSDF(primType, paramOff + 12, local, (foldFlags & 128u) != 0u);
    float sf = min(abs(scale.x), min(abs(scale.y), abs(scale.z)));
    return amp * (sf * d) + bias;
}

float neuralPolyValue(int paramOff, int count, vec3 u, int terms) {
    int lim = count;
    if (terms <= 0) lim = 1;
    else if (terms == 1) lim = min(count, 4);
    lim = clamp(lim, 1, min(count, 10));
    float c0 = neuralReadParam(paramOff + 0);
    float c1 = (lim > 1) ? neuralReadParam(paramOff + 1) : 0.0;
    float c2 = (lim > 2) ? neuralReadParam(paramOff + 2) : 0.0;
    float c3 = (lim > 3) ? neuralReadParam(paramOff + 3) : 0.0;
    float c4 = (lim > 4) ? neuralReadParam(paramOff + 4) : 0.0;
    float c5 = (lim > 5) ? neuralReadParam(paramOff + 5) : 0.0;
    float c6 = (lim > 6) ? neuralReadParam(paramOff + 6) : 0.0;
    float c7 = (lim > 7) ? neuralReadParam(paramOff + 7) : 0.0;
    float c8 = (lim > 8) ? neuralReadParam(paramOff + 8) : 0.0;
    float c9 = (lim > 9) ? neuralReadParam(paramOff + 9) : 0.0;
    float x = u.x, y = u.y, z = u.z;
    return c0 + c1 * x + c2 * y + c3 * z + c4 * x * x + c5 * x * y
         + c6 * x * z + c7 * y * y + c8 * y * z + c9 * z * z;
}

float neuralCombineOp(int op, float a, float b, float k) {
    if (op == 2) return combineExprK(OP_UNION, a, b, k);
    if (op == 3) return combineExprK(OP_INTERSECT, a, b, k);
    if (op == 4) return combineExprK(OP_SUBTRACT, a, b, k);
    if (op == 5) return combineExprK(OP_SMOOTH_UNION, a, b, k);
    if (op == 6) return combineExprK(OP_SMOOTH_INTERSECT, a, b, k);
    if (op == 7) return combineExprK(OP_SMOOTH_SUBTRACT, a, b, k);
    if (op == 8) return a + b;
    return combineExprK(OP_UNION, a, b, k);
}

// Dictionary entry evaluation: entries are reusable primitive templates stored as one primitive
// instruction; the reference transform maps world points into dictionary-local coordinates.
float neuralDictRefLeaf(vec3 p, int paramOff, int dictIdx, uint foldFlags) {
    vec3 center = vec3(neuralReadParam(paramOff + 0), neuralReadParam(paramOff + 1), neuralReadParam(paramOff + 2));
    vec4 q = vec4(neuralReadParam(paramOff + 3), neuralReadParam(paramOff + 4),
                  neuralReadParam(paramOff + 5), neuralReadParam(paramOff + 6));
    vec3 scale = neuralSafeScale(vec3(neuralReadParam(paramOff + 7), neuralReadParam(paramOff + 8), neuralReadParam(paramOff + 9)));
    float amp = neuralReadParam(paramOff + 10);
    float bias = neuralReadParam(paramOff + 11);
    vec4 foldParams = vec4(neuralReadParam(paramOff + 12), neuralReadParam(paramOff + 13),
                           neuralReadParam(paramOff + 14), neuralReadParam(paramOff + 15));
    vec3 local = neuralRotate(p - center, q) / scale;
    local = neuralApplyFolds(local, foldFlags, foldParams);
    int dictCount = int(gAlg[8]);
    if (dictIdx < 0 || dictIdx >= dictCount) return 1e9;
    int entry = int(gAlg[4]) + dictIdx * 8;
    int istart = int(gAlg[entry + 1]);
    if ((gAlg[istart] & 0xFFu) != 0u) return 1e9;
    int primType = int(gAlg[istart + 2]);
    int shapeOff = int(gAlg[istart + 1]) + 12;
    float d = neuralShapeSDF(primType, shapeOff, local, false);
    float sf = min(abs(scale.x), min(abs(scale.y), abs(scale.z)));
    return amp * (sf * d) + bias;
}

// C1 compact-support window for residual corrections in the Lipschitz-constrained hierarchy
// (descriptor flag bit 7). It is identically zero with zero gradient in the octree blending
// band |u| >= 1 - 2*blendDelta, so blending sibling/parent nodes introduces no gradient spikes.
float neuralWindowAxis(float u, float edge, float inv) {
    float s = clamp((edge - abs(u)) * inv, 0.0, 1.0);
    return s * s * (3.0 - 2.0 * s);
}

float neuralAxisWeightPlus(float u, float delta) {
    float t = clamp((u + delta) / (2.0 * delta), 0.0, 1.0);
    if ((gAlg[15] & 4u) != 0u) return t;
    return t * t * (3.0 - 2.0 * t);
}

float neuralResidualWindow(vec3 u) {
    float delta = max(abs(uintBitsToFloat(gAlg[14])), 1e-4);
    float edge = max(0.55, 1.0 - 2.0 * delta);
    float inner = max(edge - 0.30, 0.0);
    float inv = 1.0 / max(edge - inner, 1e-3);
    return neuralWindowAxis(u.x, edge, inv) * neuralWindowAxis(u.y, edge, inv) * neuralWindowAxis(u.z, edge, inv);
}

float neuralEvalInstructions(int start, int count, vec3 p, vec3 nodeCenter, float nodeHalf,
                             int terms, bool reduced) {
    count = clamp(count, 0, kNeuralMaxInstr);
    int sbase = int(gl_LocalInvocationIndex) * kNeuralMaxStack;
    int sp = 0;
    vec3 u = (p - nodeCenter) / max(nodeHalf, 1e-8);
    int i = 0;
    while (i < count && i < kNeuralMaxInstr) {
        int ib = start + i * 4;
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
            float b = gNeuralEvalStack[sbase + --sp];
            float a = gNeuralEvalStack[sbase + --sp];
            float k = uintBitsToFloat(gAlg[ib + 1]);
            val = neuralCombineOp(op, a, b, k);
            push = true;
        }
        if (push && sp < kNeuralMaxStack) gNeuralEvalStack[sbase + sp++] = val;
        ++i;
    }
    float d = (sp >= 1) ? gNeuralEvalStack[sbase + sp - 1] : 1e9;
    if (reduced) d = halfQuantize(d);
    return d;
}

// Evaluate absolute model of node (walking ancestor chain and combining absolute base + relative corrections).
float neuralModelValue(int nodeIdx, vec3 p, int terms, bool reduced, out float localLip) {
    int descBase = int(gAlg[1]);
    float corr = 0.0;
    float lip = 1.0;
    int cur = nodeIdx;
    float baseVal = 1e9;
    bool haveBase = false;
    int rootIdx = int(gAlg[6]);
    for (int i = 0; i < 16 && cur >= 0; ++i) {
        int base = descBase + cur * 12;
        uint w0 = gAlg[base];
        int kind = int(w0 & 0xFFu);
        int cnt = int(gAlg[base + 2]);
        lip = max(lip, uintBitsToFloat(gAlg[base + 3]));
        if (cnt > 0 && kind != 1) {
            vec3 center = gNodes[cur].centerHalf.xyz;
            float half_ = max(gNodes[cur].centerHalf.w, 1e-8);
            float mv = neuralEvalInstructions(int(gAlg[base + 1]), cnt, p, center, half_, terms, reduced);
            if (kind == 0) {
                baseVal = mv;
                haveBase = true;
                break;
            } else if (kind == 2) {
                uint flags = (w0 >> 8u) & 0xFFu;
                if ((flags & 128u) != 0u) {
                    vec3 u = (p - center) / half_;
                    mv *= neuralResidualWindow(u);
                }
                corr += mv;
            }
        }
        if (cur == rootIdx) break;
        cur = gNodes[cur].cp.y;
    }
    localLip = max(lip, 1.0);
    return haveBase ? (baseVal + corr) : (corr + 1e9);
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
                float wpx = neuralAxisWeightPlus(u.x, delta);
                float wpy = neuralAxisWeightPlus(u.y, delta);
                float wpz = neuralAxisWeightPlus(u.z, delta);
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
