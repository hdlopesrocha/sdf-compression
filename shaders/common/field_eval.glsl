#ifndef SDFC_FIELD_EVAL_GLSL
#define SDFC_FIELD_EVAL_GLSL

#include "types.glsl"
#include "expr_buffers.glsl"
#include "nodes.glsl"
#include "residual.glsl"
#include "alg_field.glsl"
#include "xdf_field.glsl"
#include "recursive_field.glsl"
#include "self_opt_field.glsl"
#include "symbol_field.glsl"
#include "adaptive_field.glsl"
#include "neural_field.glsl"

// Evaluate the compressed field at p for a global LOD cutoff depth:
// D(p) = base(p) + sum of residuals on the octree path with depth <= cutoffDepth.
// cutoffDepth == 0 yields the pure analytical base.
float evalCompressedGlobal(ExprView v, vec3 pOrig, vec3 rootCenter, float rootHalf, int cutoffDepth,
                           int terms, bool reducedPrecision, vec4 foldPlane, int foldEnabled) {
    if (gAlg[0] == 15u) {
        XdfEvalResult xr = xdfEvalField(pOrig, cutoffDepth, terms, reducedPrecision, rootCenter, rootHalf);
        return xr.value;
    }
    if (gAlg[0] == 5u) {
        int leafTmp; float magTmp; float errTmp; int accTmp = 0; int octTmp = 0;
        return evalRecursiveField(v, pOrig, cutoffDepth, terms, reducedPrecision, leafTmp, magTmp, errTmp, accTmp, octTmp);
    }
    if (gAlg[0] == 6u) {
        vec3 p = pOrig;
        if (foldEnabled != 0) {
            float sd = dot(p, foldPlane.xyz) - foldPlane.w;
            if (sd < 0.0) p -= 2.0 * sd * foldPlane.xyz;
        }
        int leafTmp; float magTmp; float empTmp; float certTmp; float lipTmp; int accTmp = 0; int octTmp = 0;
        return evalSelfOptField(v, p, cutoffDepth, terms, reducedPrecision, leafTmp, magTmp, empTmp, certTmp, lipTmp, accTmp, octTmp);
    }
    if (gAlg[0] == 7u) {
        int leafTmp; float magTmp; float empTmp; float certTmp; float lipTmp; int accTmp = 0; int octTmp = 0;
        return evalSymbolField(v, pOrig, cutoffDepth, terms, reducedPrecision, leafTmp, magTmp, empTmp, certTmp, lipTmp, accTmp, octTmp);
    }
    if (gAlg[0] == 13u) {
        int leafTmp; float magTmp; float empTmp; float certTmp; float lipTmp; int accTmp = 0; int octTmp = 0;
        return evalAdaptiveField(v, pOrig, cutoffDepth, terms, reducedPrecision, leafTmp, magTmp, empTmp, certTmp, lipTmp, accTmp, octTmp);
    }
    if (gAlg[0] == 14u) {
        int leafTmp; float magTmp; float empTmp; float certTmp; float lipTmp; int accTmp = 0; int octTmp = 0;
        return evalNeuralField(v, pOrig, cutoffDepth, terms, reducedPrecision, leafTmp, magTmp, empTmp, certTmp, lipTmp, accTmp, octTmp);
    }
    if (gAlg[0] != 0u) return evalAlgField(pOrig, cutoffDepth);
    vec3 p = pOrig;
    if (foldEnabled != 0) {
        float sd = dot(p, foldPlane.xyz) - foldPlane.w;
        if (sd < 0.0) p -= 2.0 * sd * foldPlane.xyz;
    }
    float d = evalExpression(v, p);
    if (cutoffDepth <= 0) return d;
    vec3 rel = abs(p - rootCenter);
    if (any(greaterThan(rel, vec3(rootHalf)))) return d;
    int cur = 0;
    for (int iter = 0; iter < 12 && cur >= 0; ++iter) {
        GpuNode n = gNodes[cur];
        int dep = n.info.y;
        if (dep <= cutoffDepth && n.cp.z >= 0) {
            vec3 u = (p - n.centerHalf.xyz) / max(n.centerHalf.w, 1e-8);
            d += evalResidual(gResiduals[n.cp.z], u, terms, reducedPrecision);
        }
        if (dep >= cutoffDepth || n.cp.x < 0) break;
        vec3 c = n.centerHalf.xyz;
        int oct = ((p.x >= c.x) ? 1 : 0) | ((p.y >= c.y) ? 2 : 0) | ((p.z >= c.z) ? 4 : 0);
        cur = n.cp.x + oct;
    }
    return d;
}

#endif
