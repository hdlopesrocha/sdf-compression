#ifndef SDFC_XDF_FIELD_GLSL
#define SDFC_XDF_FIELD_GLSL

// Execution-Aware Predictive Cell Hierarchy (XDF) evaluator (FLDD evaluator type 15).
// Fixed-size 24-byte hot cell record in Morton page order:
//   w0 coeffWordOffset, w1 termMask|count<<10|flags<<14|pageIndex<<17,
//   w2 certified error bound, w3 combined Lipschitz bound, w4 page scale,
//   w5 first child global cell index (-1 leaf).
// State-carrying traversal evaluates each visited cell once, propagates value,
// analytic gradient, certified error and Lipschitz bounds, and blends sibling cells
// with smoothstep weights including d(weight)/dp terms. Local coordinates beyond a
// cell face use a C1 bounded extension (|u_ext| <= 1.08) matching the certified domain.

struct XdfEvalResult {
    float value;
    vec3 gradient;
    float errBound;
    float lipBound;
    int leaf;
    int visited;
    int residualEvals;
    int pageLookups;
    int coeffLoads;
    int activeTerms;
    int maxDepth;
};

struct XdfNodeEval {
    bool internal;
    uint flags;
    float act;
    float value;
    vec3 gradient;
    float errBound;
    float lipBound;
    vec3 u;
    int childBase;
};

float xdfDecodeCoeff(int base, int k, int qb, float scale, bool reduced) {
    float v;
    if (qb == 32) {
        v = uintBitsToFloat(gAlg[base + k]);
    } else if (qb == 16) {
        uint w = gAlg[base + (k >> 1)];
        uint u = ((k & 1) != 0) ? (w >> 16) : (w & 0xFFFFu);
        int s = int(u);
        if (s >= 32768) s -= 65536;
        v = float(s) * scale;
    } else {
        uint w = gAlg[base + (k >> 2)];
        uint u = (w >> uint((k & 3) * 8)) & 0xFFu;
        int s = int(u);
        if (s >= 128) s -= 256;
        v = float(s) * scale;
    }
    return reduced ? halfQuantize(v) : v;
}

void xdfEvalLocalModel(int wordOff, int mask, int terms, int qb, float scale, bool reduced,
                       vec3 u, out float val, out vec3 gradU, out int loaded, out int activeTermsOut) {
    val = 0.0;
    gradU = vec3(0.0);
    loaded = 0;
    activeTermsOut = 0;
    int allowed = 1;
    if (terms == 1) allowed = 0x00F;
    else if (terms >= 2) allowed = 0x3FF;
    float x = u.x, y = u.y, z = u.z;
    if (mask == 1) {
        val = xdfDecodeCoeff(wordOff, 0, qb, scale, reduced);
        loaded = 1; activeTermsOut = 1;
        return;
    }
    if (mask == 0x00F && terms >= 1) {
        float c0 = xdfDecodeCoeff(wordOff, 0, qb, scale, reduced);
        float c1 = xdfDecodeCoeff(wordOff, 1, qb, scale, reduced);
        float c2 = xdfDecodeCoeff(wordOff, 2, qb, scale, reduced);
        float c3 = xdfDecodeCoeff(wordOff, 3, qb, scale, reduced);
        val = c0 + c1 * x + c2 * y + c3 * z;
        gradU = vec3(c1, c2, c3);
        loaded = 4; activeTermsOut = (terms >= 2) ? 4 : ((terms == 1) ? 4 : 1);
        return;
    }
    if (mask == 0x3FF && terms >= 2) {
        float c0 = xdfDecodeCoeff(wordOff, 0, qb, scale, reduced);
        float c1 = xdfDecodeCoeff(wordOff, 1, qb, scale, reduced);
        float c2 = xdfDecodeCoeff(wordOff, 2, qb, scale, reduced);
        float c3 = xdfDecodeCoeff(wordOff, 3, qb, scale, reduced);
        float c4 = xdfDecodeCoeff(wordOff, 4, qb, scale, reduced);
        float c5 = xdfDecodeCoeff(wordOff, 5, qb, scale, reduced);
        float c6 = xdfDecodeCoeff(wordOff, 6, qb, scale, reduced);
        float c7 = xdfDecodeCoeff(wordOff, 7, qb, scale, reduced);
        float c8 = xdfDecodeCoeff(wordOff, 8, qb, scale, reduced);
        float c9 = xdfDecodeCoeff(wordOff, 9, qb, scale, reduced);
        val = c0 + c1*x + c2*y + c3*z + c4*x*x + c5*x*y + c6*x*z + c7*y*y + c8*y*z + c9*z*z;
        gradU = vec3(c1 + 2.0*c4*x + c5*y + c6*z,
                     c2 + c5*x + 2.0*c7*y + c8*z,
                     c3 + c6*x + c8*y + 2.0*c9*z);
        loaded = 10; activeTermsOut = 10;
        return;
    }
    int ci = 0;
    int termLoops = clamp(max(int(gAlg[1]), 1), 1, 2) * 10;
    if (termLoops > 10) termLoops = 10;
    for (int t = 0; t < termLoops; ++t) {
        if ((mask & (1 << t)) == 0) continue;
        float c = xdfDecodeCoeff(wordOff, ci, qb, scale, reduced);
        ++ci;
        loaded++;
        if ((allowed & (1 << t)) == 0) continue;
        activeTermsOut++;
        float bx = 0.0;
        float dx = 0.0, dy = 0.0, dz = 0.0;
        if (t == 0) { bx = 1.0; }
        else if (t == 1) { bx = x; dx = 1.0; }
        else if (t == 2) { bx = y; dy = 1.0; }
        else if (t == 3) { bx = z; dz = 1.0; }
        else if (t == 4) { bx = x * x; dx = 2.0 * x; }
        else if (t == 5) { bx = x * y; dx = y; dy = x; }
        else if (t == 6) { bx = x * z; dx = z; dz = x; }
        else if (t == 7) { bx = y * y; dy = 2.0 * y; }
        else if (t == 8) { bx = y * z; dy = z; dz = y; }
        else { bx = z * z; dz = 2.0 * z; }
        val += c * bx;
        gradU += c * vec3(dx, dy, dz);
    }
}

float xdfExtendAxis(float u, out float du) {
    float a = abs(u);
    if (a <= 1.0) { du = 1.0; return u; }
    float eps = 0.08;
    float t = a - 1.0;
    float e = exp(-t / eps);
    du = e;
    float mag = 1.0 + eps * (1.0 - e);
    return (u >= 0.0) ? mag : -mag;
}

float xdfActivation(int cellIdx, int depth, int cutoffDepth) {
    if (depth == 0) return 1.0;
    if (cutoffDepth >= 0) return (depth <= cutoffDepth) ? 1.0 : 0.0;
#ifdef SDFC_REC_ACTIVATION
    return gActivation[cellIdx];
#else
    return 1.0;
#endif
}

XdfNodeEval xdfApplyCell(int cellIdx, int depth, vec3 center, float halfExt, vec3 p,
                         float inVal, vec3 inGrad, float inErr, float inLip,
                         int cutoffDepth, int terms, bool reduced, out int loaded, out int activeTerms) {
    XdfNodeEval r;
    int cw = int(gAlg[10]) + cellIdx * 6;
    int coeffOff = int(gAlg[cw + 0]);
    uint meta = gAlg[cw + 1];
    int mask = int(meta & 0x3FFu);
    uint flags = (meta >> 14u) & 7u;
    float cert = uintBitsToFloat(gAlg[cw + 2]);
    float lipCell = uintBitsToFloat(gAlg[cw + 3]);
    float scale = uintBitsToFloat(gAlg[cw + 4]);
    int childBase = int(gAlg[cw + 5]);
    float h = max(halfExt, 1e-8);
    vec3 uRaw = (p - center) / h;
    float dux, duy, duz;
    vec3 u = vec3(xdfExtendAxis(uRaw.x, dux), xdfExtendAxis(uRaw.y, duy), xdfExtendAxis(uRaw.z, duz));
    float rv;
    vec3 gradU;
    int qb = int(gAlg[4]);
    xdfEvalLocalModel(coeffOff, mask, terms, qb, scale, reduced, u, rv, gradU, loaded, activeTerms);
    float a = xdfActivation(cellIdx, depth, cutoffDepth);
    vec3 gradWorld = gradU * vec3(dux, duy, duz) / h;
    r.flags = flags;
    r.internal = (flags & 1u) != 0u;
    r.childBase = childBase;
    r.act = a;
    r.u = uRaw;
    r.value = inVal + a * rv;
    r.gradient = inGrad + a * gradWorld;
    if (a <= 0.001) {
        r.errBound = inErr;
        r.lipBound = inLip;
    } else if (a >= 0.999) {
        r.errBound = cert;
        r.lipBound = lipCell;
    } else {
        r.errBound = max(inErr, cert);
        r.lipBound = max(inLip, lipCell);
    }
    return r;
}

void xdfAxisWeights(float u, float delta, out float w0, out float w1, out float dw0, out float dw1) {
    if (abs(u) < delta) {
        float t = clamp((u + delta) / (2.0 * delta), 0.0, 1.0);
        float s = t * t * (3.0 - 2.0 * t);
        float ds = 6.0 * t * (1.0 - t) / (2.0 * delta);
        w0 = 1.0 - s; w1 = s;
        dw0 = -ds; dw1 = ds;
    } else if (u >= 0.0) {
        w0 = 0.0; w1 = 1.0; dw0 = 0.0; dw1 = 0.0;
    } else {
        w0 = 1.0; w1 = 0.0; dw0 = 0.0; dw1 = 0.0;
    }
}

struct XdfFrame {
    int cellIdx;
    int depth;
    vec3 center;
    float halfExt;
    float inVal;
    vec3 inGrad;
    float inErr;
    float inLip;
    float w;
    vec3 gw;
};

XdfEvalResult xdfEvalField(vec3 p, int cutoffDepth, int terms, bool reduced,
                           vec3 rootCenter, float rootHalf) {
    XdfEvalResult res;
    res.value = 0.0; res.gradient = vec3(0.0); res.errBound = 0.0; res.lipBound = 0.0;
    res.leaf = 0; res.visited = 0; res.residualEvals = 0; res.pageLookups = 0;
    res.coeffLoads = 0; res.activeTerms = 0; res.maxDepth = 0;

    int maxDepth = int(gAlg[2]);
    float delta = clamp(abs(uintBitsToFloat(gAlg[5])), 1e-4, 0.30);
    int iterLoops = clamp(int(gAlg[2]) + 2, 2, 12);
    int childLoops = clamp(int(gAlg[1]) * 8, 0, 8);

    // Bounded local DFS stack. Because smoothstep bands are disjoint across levels per
    // axis, at most one branch per axis (<=3 nested branch levels) occurs on any path.
    XdfFrame stk[8];
    int sp = 0;
    XdfFrame f;
    f.cellIdx = 0; f.depth = 0; f.center = rootCenter; f.halfExt = rootHalf;
    f.inVal = 0.0; f.inGrad = vec3(0.0); f.inErr = 0.0; f.inLip = 0.0;
    f.w = 1.0; f.gw = vec3(0.0);
    bool haveFrame = true;
    float rootVal = 0.0;
    float bestW = -1.0;
    float gradBase = 0.0;
    vec3 gradAcc = vec3(0.0);
    vec3 gradWeight = vec3(0.0);
    vec3 gwSum = vec3(0.0);
    float termVal[8];
    float termGwLen[8];
    int termCount = 0;

    while (haveFrame) {
        float curV = f.inVal, curE = f.inErr, curL = f.inLip;
        vec3 curG = f.inGrad;
        bool terminated = false;
        bool branched = false;
        for (int iter = 0; iter < iterLoops; ++iter) {
            int loaded = 0, activeTerms = 0;
            XdfNodeEval ne = xdfApplyCell(f.cellIdx, f.depth, f.center, f.halfExt, p,
                                          f.inVal, f.inGrad, f.inErr, f.inLip,
                                          cutoffDepth, terms, reduced, loaded, activeTerms);
            curV = ne.value; curG = ne.gradient; curE = ne.errBound; curL = ne.lipBound;
            res.visited++;
            res.pageLookups++;
            res.residualEvals++;
            res.coeffLoads += loaded;
            res.activeTerms += activeTerms;
            res.maxDepth = max(res.maxDepth, f.depth);
            if (f.depth == 0) rootVal = curV;

            bool terminal = !ne.internal || f.depth >= maxDepth || ne.childBase < 0;
            if (cutoffDepth >= 0 && f.depth >= cutoffDepth) terminal = true;
            if (ne.act <= 0.001) terminal = true;

            if (terminal) {
                res.value += f.w * curV;
                gradAcc += f.w * curG;
                gradWeight += curV * f.gw;
                gwSum += f.gw;
                res.errBound += f.w * curE;
                res.lipBound += f.w * curL;
                if (termCount < 8) {
                    termVal[termCount] = curV;
                    termGwLen[termCount] = length(f.gw);
                    termCount++;
                } else {
                    res.lipBound += abs(curV - rootVal) * length(f.gw);
                }
                if (f.w > bestW) { bestW = f.w; res.leaf = f.cellIdx; }
                terminated = true;
                break;
            }

            vec3 u = ne.u;
            bool bx = abs(u.x) < delta;
            bool by = abs(u.y) < delta;
            bool bz = abs(u.z) < delta;
            if (bx || by || bz) {
                float w0x, w1x, d0x, d1x, w0y, w1y, d0y, d1y, w0z, w1z, d0z, d1z;
                xdfAxisWeights(u.x, delta, w0x, w1x, d0x, d1x);
                xdfAxisWeights(u.y, delta, w0y, w1y, d0y, d1y);
                xdfAxisWeights(u.z, delta, w0z, w1z, d0z, d1z);
                float halfSafe = max(f.halfExt, 1e-8);
                for (int ci = 0; ci < childLoops; ++ci) {
                    bool sxu = (ci & 1) != 0;
                    bool syu = (ci & 2) != 0;
                    bool szu = (ci & 4) != 0;
                    float wX = sxu ? w1x : w0x; float dX = sxu ? d1x : d0x;
                    float wY = syu ? w1y : w0y; float dY = syu ? d1y : d0y;
                    float wZ = szu ? w1z : w0z; float dZ = szu ? d1z : d0z;
                    float cwgt = wX * wY * wZ;
                    if (cwgt <= 0.0) continue;
                    float childHalf = f.halfExt * 0.5;
                    XdfFrame cf;
                    cf.cellIdx = ne.childBase + ci;
                    cf.depth = f.depth + 1;
                    cf.center = f.center + vec3(sxu ? childHalf : -childHalf,
                                                syu ? childHalf : -childHalf,
                                                szu ? childHalf : -childHalf);
                    cf.halfExt = childHalf;
                    cf.inVal = curV; cf.inGrad = curG; cf.inErr = curE; cf.inLip = curL;
                    cf.w = f.w * cwgt;
                    vec3 localGw = vec3(dX * wY * wZ, wX * dY * wZ, wX * wY * dZ) / halfSafe;
                    cf.gw = f.w * localGw + cwgt * f.gw;
                    if (sp < 8) stk[sp++] = cf;
                }
                branched = true;
                break;
            }

            int oct = ((u.x >= 0.0) ? 1 : 0) | ((u.y >= 0.0) ? 2 : 0) | ((u.z >= 0.0) ? 4 : 0);
            float childHalf = f.halfExt * 0.5;
            f.center = f.center + vec3(((oct & 1) != 0) ? childHalf : -childHalf,
                                       ((oct & 2) != 0) ? childHalf : -childHalf,
                                       ((oct & 4) != 0) ? childHalf : -childHalf);
            f.halfExt = childHalf;
            f.depth++;
            f.cellIdx = ne.childBase + oct;
            f.inVal = curV; f.inGrad = curG; f.inErr = curE; f.inLip = curL;
        }
        if (!terminated && !branched) {
            res.value += f.w * curV;
            gradAcc += f.w * curG;
            gradWeight += curV * f.gw;
            gwSum += f.gw;
            res.errBound += f.w * curE;
            res.lipBound += f.w * curL;
            if (termCount < 8) {
                termVal[termCount] = curV;
                termGwLen[termCount] = length(f.gw);
                termCount++;
            } else {
                res.lipBound += abs(curV - rootVal) * length(f.gw);
            }
            if (f.w > bestW) { bestW = f.w; res.leaf = f.cellIdx; }
        }
        if (sp > 0) {
            f = stk[--sp];
            haveFrame = true;
        } else {
            haveFrame = false;
        }
    }
    float Fbar = res.value;
    res.gradient = gradAcc + gradWeight - Fbar * gwSum;
    for (int ti = 0; ti < termCount; ++ti) {
        res.lipBound += abs(termVal[ti] - Fbar) * termGwLen[ti];
    }
    return res;
}

#endif
