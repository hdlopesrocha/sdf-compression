#ifndef SDFC_HIERARCHY_COMP_GLSL
#define SDFC_HIERARCHY_COMP_GLSL

#include "types.glsl"
#include "expr_buffers.glsl"
#include "nodes.glsl"
#include "refgrid.glsl"
#include "residual.glsl"

float evalNodeResidual(GpuNode node, vec3 p, int terms, bool reducedPrecision) {
    if (node.cp.z < 0) return 0.0;
    vec3 u = (p - node.centerHalf.xyz) / max(node.centerHalf.w, 1e-8);
    return evalResidual(gResiduals[node.cp.z], u, terms, reducedPrecision);
}

// Base + residuals of all strict ancestors of nodeIdx.
float evalParentField(ExprView v, int nodeIdx, vec3 p) {
    float d = evalExpression(v, p);
    int cur = gNodes[nodeIdx].cp.y;
    while (cur >= 0) {
        GpuNode n = gNodes[cur];
        d += evalNodeResidual(n, p, 2, false);
        cur = n.cp.y;
    }
    return d;
}

// Base + residuals along path from startNode to root, restricted to node depth <= depthLimit.
float evalPathField(ExprView v, int startNode, vec3 p, int depthLimit) {
    float d = evalExpression(v, p);
    int cur = startNode;
    while (cur >= 0) {
        GpuNode n = gNodes[cur];
        if (n.info.y <= depthLimit) d += evalNodeResidual(n, p, 2, false);
        cur = n.cp.y;
    }
    return d;
}

#endif
