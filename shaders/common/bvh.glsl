#ifndef SDFC_BVH_GLSL
#define SDFC_BVH_GLSL

#ifndef BVH_BINDING_BASE
#define BVH_BINDING_BASE 0
#endif

struct BvhNode {
    vec4 bmin;
    vec4 bmax;
};

layout(std430, binding = BVH_BINDING_BASE + 0) readonly buffer BvhNodeBuf { BvhNode gBvhNodes[]; };
layout(std430, binding = BVH_BINDING_BASE + 1) readonly buffer LeafTriBuf { int gLeafTri[]; };
layout(std430, binding = BVH_BINDING_BASE + 2) readonly buffer BvhTriBuf { float gBvhTriVerts[]; };

float triClosestDistSq(vec3 p, vec3 a, vec3 b, vec3 c) {
    vec3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { vec3 q = p - a; return dot(q, q); }
    vec3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { vec3 q = p - b; return dot(q, q); }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        float v = d1 / max(d1 - d3, 1e-20);
        vec3 q = p - (a + v * ab); return dot(q, q);
    }
    vec3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { vec3 q = p - c; return dot(q, q); }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        float w = d2 / max(d2 - d6, 1e-20);
        vec3 q = p - (a + w * ac); return dot(q, q);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        float w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-20);
        vec3 q = p - (b + w * (c - b)); return dot(q, q);
    }
    float denom = 1.0 / max(va + vb + vc, 1e-20);
    float v = vb * denom;
    float w = vc * denom;
    vec3 q = p - (a + ab * v + ac * w);
    return dot(q, q);
}

float aabbPointDistSq(vec3 p, vec4 bmin, vec4 bmax) {
    if (bmin.x > bmax.x) return 1e30;
    vec3 c = clamp(p, bmin.xyz, bmax.xyz);
    vec3 d = p - c;
    return dot(d, d);
}

// Per-thread traversal stack in LDS (stride 33 avoids bank conflicts).
shared int gBvhSharedStack[64 * 33];

float bvhUnsignedDist(vec3 p, int M) {
    int sbase = int(gl_LocalInvocationID.x) * 33;
    float best = 1e30;
    int sp = 0;
    gBvhSharedStack[sbase + sp++] = 1;
    while (sp > 0) {
        int ni = gBvhSharedStack[sbase + --sp];
        BvhNode n = gBvhNodes[ni];
        if (aabbPointDistSq(p, n.bmin, n.bmax) >= best) continue;
        if (ni >= M) {
            int ti = gLeafTri[ni - M];
            if (ti >= 0) {
                int o = ti * 9;
                vec3 a = vec3(gBvhTriVerts[o + 0], gBvhTriVerts[o + 1], gBvhTriVerts[o + 2]);
                vec3 b = vec3(gBvhTriVerts[o + 3], gBvhTriVerts[o + 4], gBvhTriVerts[o + 5]);
                vec3 c = vec3(gBvhTriVerts[o + 6], gBvhTriVerts[o + 7], gBvhTriVerts[o + 8]);
                best = min(best, triClosestDistSq(p, a, b, c));
            }
        } else {
            BvhNode l = gBvhNodes[ni * 2];
            BvhNode r = gBvhNodes[ni * 2 + 1];
            float dl = aabbPointDistSq(p, l.bmin, l.bmax);
            float dr = aabbPointDistSq(p, r.bmin, r.bmax);
            int nearC = (dl < dr) ? ni * 2 : ni * 2 + 1;
            int farC = (dl < dr) ? ni * 2 + 1 : ni * 2;
            if (max(dl, dr) < best) gBvhSharedStack[sbase + sp++] = farC;
            if (min(dl, dr) < best) gBvhSharedStack[sbase + sp++] = nearC;
        }
    }
    return sqrt(max(best, 0.0));
}

bool rayAabb(vec3 ro, vec3 invDir, vec4 bmin, vec4 bmax) {
    if (bmin.x > bmax.x) return false;
    vec3 t0 = (bmin.xyz - ro) * invDir;
    vec3 t1 = (bmax.xyz - ro) * invDir;
    vec3 tsm = min(t0, t1);
    vec3 tbg = max(t0, t1);
    float tn = max(max(tsm.x, tsm.y), tsm.z);
    float tf = min(min(tbg.x, tbg.y), tbg.z);
    return tf >= max(tn, 0.0);
}

bool bvhRayParityDir(vec3 p, vec3 dir, int M) {
    vec3 invDir = 1.0 / dir;
    int hits = 0;
    int sbase = int(gl_LocalInvocationID.x) * 33;
    int sp = 0;
    gBvhSharedStack[sbase + sp++] = 1;
    while (sp > 0) {
        int ni = gBvhSharedStack[sbase + --sp];
        BvhNode n = gBvhNodes[ni];
        if (!rayAabb(p, invDir, n.bmin, n.bmax)) continue;
        if (ni >= M) {
            int ti = gLeafTri[ni - M];
            if (ti >= 0) {
                int o = ti * 9;
                vec3 a = vec3(gBvhTriVerts[o + 0], gBvhTriVerts[o + 1], gBvhTriVerts[o + 2]);
                vec3 b = vec3(gBvhTriVerts[o + 3], gBvhTriVerts[o + 4], gBvhTriVerts[o + 5]);
                vec3 c = vec3(gBvhTriVerts[o + 6], gBvhTriVerts[o + 7], gBvhTriVerts[o + 8]);
                vec3 e1 = b - a, e2 = c - a;
                vec3 h = cross(dir, e2);
                float det = dot(e1, h);
                if (abs(det) > 1e-12) {
                    float invDet = 1.0 / det;
                    vec3 s = p - a;
                    float u = dot(s, h) * invDet;
                    if (u >= 0.0 && u <= 1.0) {
                        vec3 q = cross(s, e1);
                        float v = dot(dir, q) * invDet;
                        if (v >= 0.0 && u + v <= 1.0) {
                            float t = dot(e2, q) * invDet;
                            if (t > 1e-5) hits++;
                        }
                    }
                }
            }
        } else {
            BvhNode l = gBvhNodes[ni * 2];
            BvhNode r = gBvhNodes[ni * 2 + 1];
            if (rayAabb(p, invDir, l.bmin, l.bmax)) gBvhSharedStack[sbase + sp++] = ni * 2;
            if (rayAabb(p, invDir, r.bmin, r.bmax)) gBvhSharedStack[sbase + sp++] = ni * 2 + 1;
        }
    }
    return (hits & 1) == 1;
}

// Exact unsigned distance plus 3-ray majority parity for robust inside/outside classification
// on meshes with small holes or non-manifold edges.
float exactMeshSDF(vec3 p, int M) {
    float dist = bvhUnsignedDist(p, M);
    vec3 d0 = normalize(vec3(0.57735027, 0.57735027, 0.57735027) + vec3(0.0131, -0.0217, 0.0331));
    vec3 d1 = normalize(vec3(0.831, -0.337, 0.442));
    vec3 d2 = normalize(vec3(-0.271, 0.821, -0.505));
    int votes = (bvhRayParityDir(p, d0, M) ? 1 : 0)
              + (bvhRayParityDir(p, d1, M) ? 1 : 0)
              + (bvhRayParityDir(p, d2, M) ? 1 : 0);
    bool inside = votes >= 2;
    return inside ? -dist : dist;
}

#endif
