// Shared scene, contract-preserving scalar field and inline shading helpers for
// the Prompt 10 SDF runtime scheduler research prototype.
// Bindings:
// 0 PrimBuffer, 1 NodeBuffer, 2 LeafPrimBuffer, 3 ParamBuffer,
// 4 PixelBuffer, 5 DepthBuffer, 6 StateBuffer, 7 QueueBuffer,
// 8 CounterBuffer, 9 LodBuffer, 10 RayStatsBuffer.

struct Prim {
    vec4 a; // center/point.xyz, primitive type id in w
    vec4 b; // parameters
    vec4 c; // parameters
    vec4 meta; // x=material, y=csg op (0 union,1 subtract), z=lod level, w=pad
};

struct Node {
    vec4 bmin;    // xyz, w=depth
    vec4 bmax;    // xyz
    vec4 bounds;  // x=lo, y=hi, z=centerSDF, w=rho
    vec4 lodError; // x=e0,y=e1,z=e2
    ivec4 child03;
    ivec4 child47;
    ivec4 meta;   // x=leaf_offset, y=leaf_count, z=isLeaf
};

struct Params {
    vec4 camPos;   // xyz camera position, w=tanHalfFov
    vec4 camFwd;   // xyz forward, w=aspect
    vec4 camRight; // xyz right, w=width
    vec4 camUp;    // xyz up, w=height
    vec4 opts;     // x=maxLodCap (-1 uncapped), y=hysteresis, z=targetPx, w=frame
    vec4 flags;    // x=enableShadow, y=enableReflection, z=enableTransmission, w=persistentGroups
    vec4 counts;   // x=numPrims, y=numNodes, z=numLeafPrims, w=queueCapacity
    vec4 trace;    // x=tmax, y=eps, z=stepScale, w=maxSteps
};

struct PixState {
    vec4 baseColor; // rgb base, a=hit flag
    vec4 diffuse;   // rgb diffuse contribution, a=material id
    vec4 geom;      // xyz normal, w=hit distance
    vec4 shadow;    // x=shadow visibility (1 default)
    vec4 refl;      // rgb reflection color, a=reflection weight
    vec4 trans;     // rgb transmission color, a=transmission weight
};

struct Cnt {
    uint field;
    uint prim;
    uint steps;
    uint nodeTests;
    uint leafVisits;
    uint shadow;
    uint refl;
    uint trans;
    uint skipped;
    uint hits;
    uint bg;
    uint maxFail;
};

layout(std430, binding = 0) readonly buffer PrimBuffer { Prim prims[]; };
layout(std430, binding = 1) readonly buffer NodeBuffer { Node nodes[]; };
layout(std430, binding = 2) readonly buffer LeafPrimBuffer { uint leafPrimes[]; };
layout(std430, binding = 3) readonly buffer ParamBuffer { Params prm; };
layout(std430, binding = 4) buffer PixelBuffer { uint pixels[]; };
layout(std430, binding = 5) buffer DepthBuffer { float depths[]; };
layout(std430, binding = 6) buffer StateBuffer { PixState states[]; };
layout(std430, binding = 7) buffer QueueBuffer { uint queueIds[]; };
layout(std430, binding = 8) buffer CounterBuffer { uint counters[]; };
layout(std430, binding = 9) buffer LodBuffer { uint lodBuf[]; };
layout(std430, binding = 10) buffer RayStatsBuffer { uvec4 rayStats[]; };

#define C_FIELD 0u
#define C_PRIM 1u
#define C_STEPS 2u
#define C_NODE_TESTS 3u
#define C_LEAF_VISITS 4u
#define C_SHADOW 5u
#define C_REFL 6u
#define C_TRANS 7u
#define C_SKIPPED 8u
#define C_HITS 9u
#define C_BG 10u
#define C_MAXFAIL 11u
#define C_QUEUE_PUSHES 12u
#define C_QUEUE_OVERFLOW 13u
#define C_QUEUE_SHADOW 14u
#define C_QUEUE_REFL 15u
#define C_QUEUE_TRANS 16u
#define C_ACTIVE_RAYS 17u
#define C_LOD_CHANGES 18u
#define C_PERSISTENT_COUNTER 19u
#define C_COMPACT_ACTIVE 20u
#define C_TEMPORAL_HITS 21u
#define C_TEMPORAL_INVALIDATIONS 22u
#define C_DEFERRED_SHADOW 23u
#define C_DEFERRED_REFL 24u
#define C_DEFERRED_TRANS 25u
#define C_COMPACT_TESTED 26u
#define C_COMPACT_INLINE_FALLBACK 27u
#define C_MAXFAIL_LIMIT 1u

Cnt emptyCnt() {
    Cnt c;
    c.field=0u; c.prim=0u; c.steps=0u; c.nodeTests=0u; c.leafVisits=0u;
    c.shadow=0u; c.refl=0u; c.trans=0u; c.skipped=0u; c.hits=0u; c.bg=0u; c.maxFail=0u;
    return c;
}

void flushCnt(Cnt c) {
    if (c.field>0u) atomicAdd(counters[C_FIELD], c.field);
    if (c.prim>0u) atomicAdd(counters[C_PRIM], c.prim);
    if (c.steps>0u) atomicAdd(counters[C_STEPS], c.steps);
    if (c.nodeTests>0u) atomicAdd(counters[C_NODE_TESTS], c.nodeTests);
    if (c.leafVisits>0u) atomicAdd(counters[C_LEAF_VISITS], c.leafVisits);
    if (c.shadow>0u) atomicAdd(counters[C_SHADOW], c.shadow);
    if (c.refl>0u) atomicAdd(counters[C_REFL], c.refl);
    if (c.trans>0u) atomicAdd(counters[C_TRANS], c.trans);
    if (c.skipped>0u) atomicAdd(counters[C_SKIPPED], c.skipped);
    if (c.hits>0u) atomicAdd(counters[C_HITS], c.hits);
    if (c.bg>0u) atomicAdd(counters[C_BG], c.bg);
    if (c.maxFail>0u) atomicAdd(counters[C_MAXFAIL], c.maxFail);
}

float evalPrim(int pid, vec3 p) {
    Prim pr = prims[pid];
    int typ = int(pr.a.w + 0.5);
    vec3 ctr = pr.a.xyz;
    if (typ == 0) {
        return length(p - ctr) - pr.b.x;
    } else if (typ == 1) {
        vec3 q = abs(p - ctr) - pr.b.xyz;
        return length(max(q, vec3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
    } else if (typ == 2) {
        float r = pr.c.x;
        vec3 q = abs(p - ctr) - (pr.b.xyz - vec3(r));
        return length(max(q, vec3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
    } else if (typ == 3) {
        vec3 ba = pr.b.xyz - ctr;
        vec3 pa = p - ctr;
        float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
        return length(pa - ba * h) - pr.c.x;
    } else if (typ == 4) {
        vec3 d = p - ctr;
        vec2 q = vec2(length(d.xz) - pr.b.x, abs(d.y) - pr.b.y);
        return min(max(q.x, q.y), 0.0) + length(max(q, vec2(0.0)));
    } else {
        vec3 d = p - ctr;
        vec2 q = vec2(length(d.xz) - pr.b.x, d.y);
        return length(q) - pr.b.y;
    }
}

float evalAll(vec3 p, inout Cnt c, out int mat) {
    int n = int(prm.counts.x + 0.5);
    float d = 1.0e6;
    mat = 0;
    c.field++;
    for (int i = 0; i < n; ++i) {
        Prim pr = prims[i];
        float f = evalPrim(i, p);
        c.prim++;
        int op = int(pr.meta.y + 0.5);
        int m = int(pr.meta.x + 0.5);
        if (op == 0) {
            if (f < d) { d = f; mat = m; }
        } else {
            float g = -f;
            if (g > d) { d = g; mat = m; }
        }
    }
    return d;
}

float evalLeaf(int nodeIdx, vec3 p, int lod, bool adaptive, inout Cnt c, out int mat) {
    Node nd = nodes[nodeIdx];
    int off = nd.meta.x;
    int count = nd.meta.y;
    float d = 1.0e6;
    mat = 0;
    c.field++;
    for (int k = 0; k < count; ++k) {
        int pid = int(leafPrimes[off + k]);
        Prim pr = prims[pid];
        int plod = int(pr.meta.z + 0.5);
        if (adaptive && plod > lod) continue;
        float f = evalPrim(pid, p);
        c.prim++;
        int op = int(pr.meta.y + 0.5);
        int m = int(pr.meta.x + 0.5);
        if (op == 0) {
            if (f < d) { d = f; mat = m; }
        } else {
            float g = -f;
            if (g > d) { d = g; mat = m; }
        }
    }
    return d;
}

int childAt(Node nd, int code) {
    if (code == 0) return nd.child03.x;
    if (code == 1) return nd.child03.y;
    if (code == 2) return nd.child03.z;
    if (code == 3) return nd.child03.w;
    if (code == 4) return nd.child47.x;
    if (code == 5) return nd.child47.y;
    if (code == 6) return nd.child47.z;
    return nd.child47.w;
}

bool intersectBox(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax, out float t0, out float t1) {
    vec3 inv = 1.0 / vec3(abs(rd.x) < 1e-9 ? 1e-9 : rd.x,
                          abs(rd.y) < 1e-9 ? 1e-9 : rd.y,
                          abs(rd.z) < 1e-9 ? 1e-9 : rd.z);
    vec3 a = (bmin - ro) * inv;
    vec3 b = (bmax - ro) * inv;
    vec3 tsm = min(a, b);
    vec3 tbg = max(a, b);
    t0 = max(max(tsm.x, tsm.y), tsm.z);
    t1 = min(min(tbg.x, tbg.y), tbg.z);
    return t1 >= max(t0, 0.0);
}

#ifndef HIER_PRUNE
#define HIER_PRUNE 1
#endif
#ifndef HIER_ADAPTIVE
#define HIER_ADAPTIVE 0
#endif
#ifndef HIER_LOD_CAP_MODE
#define HIER_LOD_CAP_MODE 0
#endif

float evalPointHier(vec3 p, int lod, inout Cnt c, out int mat) {
    Node nd = nodes[0];
    if (any(lessThan(p, nd.bmin.xyz)) || any(greaterThan(p, nd.bmax.xyz))) {
        return evalAll(p, c, mat);
    }
    int nodeIdx = 0;
    for (int iter = 0; iter < 8; ++iter) {
        nd = nodes[nodeIdx];
        if (nd.meta.z == 1) {
            return evalLeaf(nodeIdx, p, lod, false, c, mat);
        }
        vec3 center = 0.5 * (nd.bmin.xyz + nd.bmax.xyz);
        int oct = ((p.x >= center.x) ? 1 : 0) | ((p.y >= center.y) ? 2 : 0) | ((p.z >= center.z) ? 4 : 0);
        int ci = childAt(nd, oct);
        if (ci < 0) return evalAll(p, c, mat);
        nodeIdx = ci;
    }
    return evalAll(p, c, mat);
}

float evalPoint(vec3 p, int lod, inout Cnt c, out int mat) {
#ifdef USE_BASELINE
    return evalAll(p, c, mat);
#else
    return evalPointHier(p, lod, c, mat);
#endif
}

struct RayHit {
    float t;
    int mat;
    int leaf;
    bool hit;
};

RayHit traceDirect(vec3 ro, vec3 rd, float tmin, float tmax, inout Cnt c) {
    RayHit h;
    h.t = 0.0; h.mat = 0; h.leaf = -1; h.hit = false;
    float eps = max(prm.trace.y, 1e-5);
    float stepScale = max(prm.trace.z, 0.05);
    int maxSteps = max(int(prm.trace.w + 0.5), 1);
    float t = max(tmin, 0.0);
    int mat = 0;
    for (int i = 0; i < maxSteps; ++i) {
        c.steps++;
        float d = evalAll(ro + rd * t, c, mat);
        if (d < eps) {
            h.t = t; h.mat = mat; h.hit = true; h.leaf = -1;
            return h;
        }
        t += max(d * stepScale, eps * 0.5);
        if (t > tmax) break;
    }
    if (t <= tmax) c.maxFail++;
    return h;
}

RayHit traceHier(vec3 ro, vec3 rd, float tmin, float tmax, int lodCap, bool adaptive, inout Cnt c) {
    RayHit best;
    best.t = 0.0; best.mat = 0; best.leaf = -1; best.hit = false;
    float bestT = tmax + 1.0;
    float eps = max(prm.trace.y, 1e-5);
    float stepScale = max(prm.trace.z, 0.05);
    int stackNodes[64];
    int sp = 0;
    stackNodes[sp++] = 0;
    while (sp > 0) {
        int ni = stackNodes[--sp];
        Node nd = nodes[ni];
        c.nodeTests++;
        if (HIER_PRUNE != 0 && (nd.bounds.x > 0.0 || nd.bounds.y < 0.0)) continue;
        float t0, t1;
        if (!intersectBox(ro, rd, nd.bmin.xyz, nd.bmax.xyz, t0, t1)) continue;
        float a = max(t0, tmin);
        float b = min(t1, tmax);
        if (b < a) continue;
        if (a >= bestT) continue;
        if (nd.meta.z == 1) {
            c.leafVisits++;
            int lod = 2;
            if (adaptive) {
                uint rawL = lodBuf[ni];
                lod = int(min(rawL, 2u));
                if (lodCap >= 0) lod = min(lod, lodCap);
            }
            float t = a;
            for (int k = 0; k < 96; ++k) {
                c.steps++;
                int mat = -1;
                float f = evalLeaf(ni, ro + rd * t, lod, adaptive, c, mat);
                if (f < eps) {
                    if (t < bestT) {
                        bestT = t; best.mat = mat; best.leaf = ni; best.hit = true; best.t = t;
                    }
                    break;
                }
                t += max(f * stepScale, eps * 0.5);
                if (t > b) break;
            }
            continue;
        }
        int cand[8];
        float cT[8];
        int cnt = 0;
        for (int code = 0; code < 8; ++code) {
            int ci = childAt(nd, code);
            if (ci < 0) continue;
            Node ch = nodes[ci];
            float ct0, ct1;
            if (!intersectBox(ro, rd, ch.bmin.xyz, ch.bmax.xyz, ct0, ct1)) continue;
            float ca = max(ct0, tmin);
            float cb = min(ct1, tmax);
            if (cb < ca || ca >= bestT) continue;
            cand[cnt] = ci;
            cT[cnt] = ca;
            cnt++;
        }
        for (int i = 1; i < cnt; ++i) {
            int ci = cand[i];
            float ct = cT[i];
            int j = i - 1;
            while (j >= 0 && cT[j] > ct) {
                cand[j + 1] = cand[j];
                cT[j + 1] = cT[j];
                j--;
            }
            cand[j + 1] = ci;
            cT[j + 1] = ct;
        }
        for (int i = cnt - 1; i >= 0; --i) {
            if (sp < 63) stackNodes[sp++] = cand[i];
        }
    }
    if (best.hit) best.t = bestT;
    return best;
}

RayHit traceScene(vec3 ro, vec3 rd, float tmin, float tmax, inout Cnt c) {
#ifdef USE_BASELINE
    return traceDirect(ro, rd, tmin, tmax, c);
#else
    int lodCap = -1;
    if (prm.opts.x >= 0.0) lodCap = int(prm.opts.x + 0.5);
    return traceHier(ro, rd, tmin, tmax, lodCap, HIER_ADAPTIVE != 0, c);
#endif
}

vec3 background(vec3 rd) {
    vec3 sky = mix(vec3(0.055, 0.085, 0.15), vec3(0.42, 0.56, 0.78),
                   clamp(rd.y * 0.5 + 0.5, 0.0, 1.0));
    vec3 sunDir = normalize(vec3(0.45, 0.8, 0.4));
    float sun = pow(max(dot(rd, sunDir), 0.0), 64.0);
    return sky + vec3(1.0, 0.88, 0.68) * sun * 0.35;
}

vec3 albedoFor(int m) {
    if (m == 1) return vec3(0.65, 0.86, 1.0);
    if (m == 2) return vec3(0.85, 0.87, 0.92);
    if (m == 3) return vec3(1.0, 0.72, 0.25);
    if (m == 4) return vec3(0.20, 0.56, 0.23);
    if (m == 5) return vec3(0.46, 0.37, 0.23);
    if (m == 6) return vec3(0.62, 0.36, 0.28);
    if (m == 7) return vec3(0.25, 0.20, 0.18);
    return vec3(0.72, 0.68, 0.62);
}

void cameraRay(uint px, out vec3 ro, out vec3 rd) {
    uint W = uint(prm.camRight.w + 0.5);
    uint H = uint(prm.camUp.w + 0.5);
    float fx = float(px % W) + 0.5;
    float fy = float(px / W) + 0.5;
    float ndcX = fx / float(W) * 2.0 - 1.0;
    float ndcY = 1.0 - fy / float(H) * 2.0;
    float aspect = prm.camFwd.w;
    float tanHalf = prm.camPos.w;
    ro = prm.camPos.xyz;
    rd = normalize(prm.camFwd.xyz + prm.camRight.xyz * ndcX * aspect * tanHalf + prm.camUp.xyz * ndcY * tanHalf);
}

float fieldAt(vec3 p, int lod, inout Cnt c) {
    int m;
    return evalPoint(p, lod, c, m);
}

vec3 normalAt(vec3 p, inout Cnt c) {
    float e = 0.012;
    vec3 v0 = vec3(1.0, -1.0, -1.0);
    vec3 v1 = vec3(-1.0, -1.0, 1.0);
    vec3 v2 = vec3(-1.0, 1.0, -1.0);
    vec3 v3 = vec3(1.0, 1.0, 1.0);
    vec3 g = v0 * fieldAt(p + v0 * e, 2, c) + v1 * fieldAt(p + v1 * e, 2, c)
           + v2 * fieldAt(p + v2 * e, 2, c) + v3 * fieldAt(p + v3 * e, 2, c);
    g /= (4.0 * e);
    float l = length(g);
    return l > 1e-8 ? g / l : vec3(0.0, 1.0, 0.0);
}

vec3 secondarySurfaceColor(int mat, vec3 rd) {
    if (mat >= 0) return clamp(albedoFor(mat) * 0.55 + 0.06, 0.0, 1.0);
    return background(rd);
}

float traceShadow(vec3 p, vec3 n, inout Cnt c) {
    vec3 L = normalize(vec3(0.45, 0.8, 0.4));
    RayHit h = traceScene(p + n * 0.012, L, 0.0, prm.trace.x, c);
    c.shadow++;
    return h.hit ? 0.0 : 1.0;
}

vec3 traceReflection(vec3 p, vec3 n, vec3 rd, inout Cnt c) {
    vec3 dir = normalize(reflect(rd, n));
    RayHit h = traceScene(p + n * 0.012, dir, 0.0, prm.trace.x, c);
    c.refl++;
    return h.hit ? secondarySurfaceColor(h.mat, dir) : background(dir);
}

vec3 traceTransmission(vec3 p, vec3 n, vec3 rd, inout Cnt c) {
    c.trans++;
    vec3 o = p + rd * 0.006;
    float t = 0.0;
    float eps = max(prm.trace.y, 1e-5);
    for (int i = 0; i < 64; ++i) {
        c.steps++;
        float f = fieldAt(o + rd * t, 2, c);
        if (f >= -eps) break;
        t += max(-f * 0.45, 0.012);
    }
    vec3 start = o + rd * (t + 0.012);
    RayHit h = traceScene(start, rd, 0.0, prm.trace.x, c);
    return h.hit ? secondarySurfaceColor(h.mat, rd) : background(rd);
}

struct QueryFlags {
    bool shadow;
    bool refl;
    bool trans;
};

void setupPrimaryState(vec3 p, vec3 n, vec3 rd, float t, int mat,
                       out PixState st, out QueryFlags q, inout Cnt c) {
    vec3 alb = albedoFor(mat);
    vec3 L = normalize(vec3(0.45, 0.8, 0.4));
    float ndotl = max(dot(n, L), 0.0);
    bool enShadow = prm.flags.x > 0.5;
    bool enRefl = prm.flags.y > 0.5;
    bool enTrans = prm.flags.z > 0.5;
    st.baseColor = vec4(0.0, 0.0, 0.0, 1.0);
    st.diffuse = vec4(0.0, 0.0, 0.0, float(mat));
    st.geom = vec4(n, t);
    st.shadow = vec4(1.0, 0.0, 0.0, 0.0);
    st.refl = vec4(0.0, 0.0, 0.0, 0.0);
    st.trans = vec4(0.0, 0.0, 0.0, 0.0);
    q.shadow = false; q.refl = false; q.trans = false;
    if (mat == 1) {
        st.baseColor.rgb = alb * 0.12;
        st.trans.a = enTrans ? 0.80 : 0.0;
        st.refl.a = enRefl ? 0.12 : 0.0;
        q.trans = enTrans;
        if (!enTrans) { c.skipped++; atomicAdd(counters[C_DEFERRED_TRANS], 1u); }
        q.refl = enRefl;
        if (!enRefl) { c.skipped++; atomicAdd(counters[C_DEFERRED_REFL], 1u); }
    } else if (mat == 2) {
        st.baseColor.rgb = alb * 0.10;
        st.diffuse.rgb = alb * (enRefl ? 0.25 : 0.85) * ndotl;
        st.refl.a = enRefl ? 0.80 : 0.0;
        q.refl = enRefl;
        if (!enRefl && ndotl > 0.01) { c.skipped++; atomicAdd(counters[C_DEFERRED_REFL], 1u); }
    } else if (mat == 3) {
        st.baseColor.rgb = alb;
    } else {
        st.baseColor.rgb = alb * 0.18;
        st.diffuse.rgb = alb * 0.82 * ndotl;
        q.shadow = enShadow && ndotl > 0.01;
        if (!enShadow && ndotl > 0.01) { c.skipped++; atomicAdd(counters[C_DEFERRED_SHADOW], 1u); }
    }
}

vec3 resolveColor(PixState st) {
    if (st.baseColor.a < 0.5) return st.baseColor.rgb;
    return st.baseColor.rgb + st.diffuse.rgb * st.shadow.x + st.refl.rgb * st.refl.a + st.trans.rgb * st.trans.a;
}

uint packColor(vec3 c) {
    c = clamp(c, vec3(0.0), vec3(1.0));
    return packUnorm4x8(vec4(c, 1.0));
}

void writeBackground(uint px, vec3 ro, vec3 rd, inout Cnt c) {
    vec3 bg = background(rd);
    PixState st;
    st.baseColor = vec4(bg, 0.0);
    st.diffuse = vec4(0.0, 0.0, 0.0, 0.0);
    st.geom = vec4(0.0, 0.0, 1.0, 0.0);
    st.shadow = vec4(1.0, 0.0, 0.0, 0.0);
    st.refl = vec4(0.0, 0.0, 0.0, 0.0);
    st.trans = vec4(0.0, 0.0, 0.0, 0.0);
    states[px] = st;
    depths[px] = -1.0;
    pixels[px] = packColor(bg);
    c.bg++;
}

void inlineTracePixel(uint px, inout Cnt c) {
    vec3 ro, rd;
    cameraRay(px, ro, rd);
    RayHit h = traceScene(ro, rd, 0.0, prm.trace.x, c);
    uint pSteps = c.steps;
    uint pField = c.field;
    uint pNode = c.nodeTests;
    if (!h.hit) {
        writeBackground(px, ro, rd, c);
        rayStats[px] = uvec4(0u, 0u, 0u, 255u);
        return;
    }
    uint hitLod = 2u;
#if HIER_ADAPTIVE
    if (h.leaf >= 0) {
        hitLod = min(lodBuf[h.leaf], 2u);
        if (prm.opts.x >= 0.0) hitLod = min(hitLod, uint(int(prm.opts.x + 0.5)));
    }
#endif
    c.hits++;
    vec3 p = ro + rd * h.t;
    vec3 n = normalAt(p, c);
    PixState st;
    QueryFlags q;
    setupPrimaryState(p, n, rd, h.t, h.mat, st, q, c);
    if (q.shadow) st.shadow.x = traceShadow(p, n, c);
    if (q.refl) st.refl.rgb = traceReflection(p, n, rd, c);
    if (q.trans) st.trans.rgb = traceTransmission(p, n, rd, c);
    vec3 col = resolveColor(st);
    states[px] = st;
    depths[px] = h.t;
    pixels[px] = packColor(col);
    rayStats[px] = uvec4(pSteps, pField, pNode, hitLod);
}

// Push helper for wavefront primary (overflow-safe; primary visibility is never dropped).
bool pushQueue(uint seg, uint px, uint cap, uint countIdx) {
    uint idx = atomicAdd(counters[countIdx], 1u);
    if (idx < cap) {
        queueIds[seg * cap + idx] = px;
        atomicAdd(counters[C_QUEUE_PUSHES], 1u);
        return true;
    }
    atomicAdd(counters[C_QUEUE_OVERFLOW], 1u);
    return false;
}


// Wavefront secondary query kernels share this entry logic through the three
// tiny shaders (shadow / reflection / transmission); the runner dispatches the
// compacted queue with ceil(count/64) groups after reading the queue counter.
void wavefrontShadowMain() {
    uint idx = gl_GlobalInvocationID.x;
    uint cap = uint(prm.counts.w + 0.5);
    uint cnt = min(counters[C_QUEUE_SHADOW], cap);
    if (idx >= cnt) return;
    uint px = queueIds[idx];
    uint W = uint(prm.camRight.w + 0.5);
    uint H = uint(prm.camUp.w + 0.5);
    if (px >= W * H) return;
    Cnt c = emptyCnt();
    vec3 ro, rd;
    cameraRay(px, ro, rd);
    PixState st = states[px];
    float t = depths[px];
    if (t < 0.0) { flushCnt(c); return; }
    vec3 p = ro + rd * t;
    vec3 n = st.geom.xyz;
    st.shadow.x = traceShadow(p, n, c);
    states[px] = st;
    flushCnt(c);
}

void wavefrontReflectionMain() {
    uint idx = gl_GlobalInvocationID.x;
    uint cap = uint(prm.counts.w + 0.5);
    uint cnt = min(counters[C_QUEUE_REFL], cap);
    if (idx >= cnt) return;
    uint px = queueIds[cap + idx];
    uint W = uint(prm.camRight.w + 0.5);
    uint H = uint(prm.camUp.w + 0.5);
    if (px >= W * H) return;
    Cnt c = emptyCnt();
    vec3 ro, rd;
    cameraRay(px, ro, rd);
    PixState st = states[px];
    float t = depths[px];
    if (t < 0.0) { flushCnt(c); return; }
    vec3 p = ro + rd * t;
    vec3 n = st.geom.xyz;
    st.refl.rgb = traceReflection(p, n, rd, c);
    states[px] = st;
    flushCnt(c);
}

void wavefrontTransmissionMain() {
    uint idx = gl_GlobalInvocationID.x;
    uint cap = uint(prm.counts.w + 0.5);
    uint cnt = min(counters[C_QUEUE_TRANS], cap);
    if (idx >= cnt) return;
    uint px = queueIds[2u * cap + idx];
    uint W = uint(prm.camRight.w + 0.5);
    uint H = uint(prm.camUp.w + 0.5);
    if (px >= W * H) return;
    Cnt c = emptyCnt();
    vec3 ro, rd;
    cameraRay(px, ro, rd);
    PixState st = states[px];
    float t = depths[px];
    if (t < 0.0) { flushCnt(c); return; }
    vec3 p = ro + rd * t;
    vec3 n = st.geom.xyz;
    st.trans.rgb = traceTransmission(p, n, rd, c);
    states[px] = st;
    flushCnt(c);
}
