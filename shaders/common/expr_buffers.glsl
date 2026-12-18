#ifndef SDFC_EXPR_BUFFERS_GLSL
#define SDFC_EXPR_BUFFERS_GLSL

#include "types.glsl"
#include "primitives.glsl"

// Standard expression bindings (shared by all evaluator shaders):
//   binding 0: GpuPrimDef[]
//   binding 1: GpuPrimInstance[]
//   binding 2: GpuExprInst[]
layout(std430, binding = 0) readonly buffer ExprDefs { GpuPrimDef gDefs[]; };
layout(std430, binding = 1) readonly buffer ExprInsts { GpuPrimInstance gInsts[]; };
layout(std430, binding = 2) readonly buffer ExprOps { GpuExprInst gOps[]; };

float sminPoly(float a, float b, float k) {
    if (k <= 1e-6) return min(a, b);
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}
float smaxPoly(float a, float b, float k) {
    return -sminPoly(-a, -b, k);
}

float combineExprK(uint op, float a, float b, float k) {
    if (op == OP_UNION) return min(a, b);
    if (op == OP_INTERSECT) return max(a, b);
    if (op == OP_SUBTRACT) return max(a, -b);
    if (op == OP_SMOOTH_UNION) return sminPoly(a, b, k);
    if (op == OP_SMOOTH_SUBTRACT) return smaxPoly(a, -b, k);
    if (op == OP_SMOOTH_INTERSECT) return smaxPoly(a, b, k);
    return 1e9;
}

float evalExpression(ExprView v, vec3 p) {
    // All compiled assets store a left-deep chain (PRIM, PRIM, OP, PRIM, OP, ...;
    // validated at load time), so evaluation uses two registers and no stack array.
    if (v.opCount <= 0) return 1e9;
    float acc = 1e9;
    float rhs = 1e9;
    bool hasAcc = false;
    for (int i = 0; i < v.opCount; ++i) {
        GpuExprInst op = gOps[v.opOffset + i];
        if (op.op == OP_PRIM) {
            uint idx = v.instOffset + op.arg;
            GpuPrimInstance inst = gInsts[idx];
            GpuPrimDef def = gDefs[v.defOffset + inst.primDef];
            float d = evalPrimInstance(def, inst, p);
            if (!hasAcc) { acc = d; hasAcc = true; }
            else rhs = d;
        } else {
            acc = combineExprK(op.op, acc, rhs, op.k);
        }
    }
    return hasAcc ? acc : 1e9;
}

// Plain-union view whose operands are all leaf primitives in sequence.
bool isPlainUnion(ExprView v) {
    if (v.opCount < 1) return false;
    int prims = 0;
    for (int i = 0; i < v.opCount; ++i) {
        uint op = gOps[v.opOffset + i].op;
        if (op == OP_PRIM) prims++;
        else if (op == OP_UNION || op == OP_SMOOTH_UNION) { /* ok */ }
        else return false;
    }
    return prims == v.opCount - (prims - 1);
}

#endif
