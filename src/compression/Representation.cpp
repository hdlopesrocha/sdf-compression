#include "Representation.hpp"
#include "../core/Util.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <bit>
#include "Serialization.hpp"

namespace sdfc {

int Expression::primitiveCount() const {
    int n = 0;
    for (auto& op : ops) if (op.op == ExprOp::Prim) n++;
    return n;
}

static float opCost(ExprOp op) {
    switch (op) {
        case ExprOp::Prim: return 1.0f;
        case ExprOp::Union: case ExprOp::Intersect: case ExprOp::Subtract: return 1.0f;
        default: return 2.5f; // smooth ops use polynomial smin
    }
}

int Expression::instructionCost() const {
    float c = 0;
    for (auto& op : ops) c += opCost(op.op);
    return (int)std::ceil(c);
}

float Expression::estimatedEvalCost() const {
    float c = 0;
    for (auto& op : ops) {
        if (op.op == ExprOp::Prim) {
            if (op.arg < insts.size()) {
                const auto& inst = insts[op.arg];
                if (inst.primDef < defs.size()) c += primitiveCost(defs[inst.primDef].type);
            }
        } else c += opCost(op.op);
    }
    return c;
}

bool Expression::isPlainUnion() const {
    if (ops.empty()) return false;
    int prims = 0, unions = 0;
    for (auto& op : ops) {
        if (op.op == ExprOp::Prim) prims++;
        else if (op.op == ExprOp::Union || op.op == ExprOp::SmoothUnion) unions++;
        else return false;
    }
    return prims == unions + 1;
}

float Expression::primitiveCost(PrimType t) {
    switch (t) {
        case PrimType::Sphere: return 1.0f;
        case PrimType::Box: return 1.3f;
        case PrimType::Capsule: return 1.5f;
        case PrimType::Cylinder: return 1.6f;
        case PrimType::RoundedBox: return 2.2f;
        case PrimType::Torus: return 1.8f;
        case PrimType::Cone: return 2.6f;
        case PrimType::Ellipsoid: return 3.2f;
        case PrimType::Plane: return 0.7f;
        default: return 1.0f;
    }
}

const char* Expression::primitiveTypeName(PrimType t) {
    switch (t) {
        case PrimType::Sphere: return "sphere";
        case PrimType::Ellipsoid: return "ellipsoid";
        case PrimType::Box: return "box";
        case PrimType::RoundedBox: return "rounded_box";
        case PrimType::Capsule: return "capsule";
        case PrimType::Cylinder: return "cylinder";
        case PrimType::Cone: return "cone";
        case PrimType::Torus: return "torus";
        case PrimType::Plane: return "plane";
        default: return "unknown";
    }
}

const char* Expression::opName(ExprOp op) {
    switch (op) {
        case ExprOp::Prim: return "prim";
        case ExprOp::Union: return "union";
        case ExprOp::Intersect: return "intersect";
        case ExprOp::Subtract: return "subtract";
        case ExprOp::SmoothUnion: return "smooth_union";
        case ExprOp::SmoothSubtract: return "smooth_subtract";
        case ExprOp::SmoothIntersect: return "smooth_intersect";
        default: return "?";
    }
}

static bool sameDef(const PrimitiveDef& a, const PrimitiveDef& b) {
    if (a.type != b.type) return false;
    for (int i = 0; i < 8; ++i) if (std::fabs(a.p[i] - b.p[i]) > 1e-6f) return false;
    return true;
}
static bool sameInstance(const PrimitiveInstance& a, const PrimitiveInstance& b) {
    if (a.primDef != b.primDef || a.foldFlags != b.foldFlags) return false;
    if (std::fabs(a.distScale - b.distScale) > 1e-6f) return false;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) if (std::fabs(a.invRot.m[i][j] - b.invRot.m[i][j]) > 1e-6f) return false;
        if (std::fabs(a.invTrans[i] - b.invTrans[i]) > 1e-6f) return false;
    }
    for (int i = 0; i < 4; ++i) if (std::fabs(a.foldParams[i] - b.foldParams[i]) > 1e-6f) return false;
    return true;
}

void Expression::dedupe(bool shareDefs, bool shareInstances) {
    if (!shareDefs && !shareInstances) return;
    // Dedupe instances first, remapping their primDef indices separately below.
    if (shareInstances) {
        std::vector<PrimitiveInstance> newInsts;
        std::vector<int> remap(insts.size(), 0);
        for (size_t i = 0; i < insts.size(); ++i) {
            int found = -1;
            for (size_t j = 0; j < newInsts.size(); ++j) if (sameInstance(insts[i], newInsts[j])) { found = (int)j; break; }
            if (found < 0) { found = (int)newInsts.size(); newInsts.push_back(insts[i]); }
            remap[i] = found;
        }
        insts = std::move(newInsts);
        for (auto& op : ops) if (op.op == ExprOp::Prim) op.arg = (uint32_t)remap[op.arg];
    }
    if (shareDefs) {
        // Map old def indices to new via instances.
        std::vector<int> defRemap(defs.size(), -1);
        std::vector<PrimitiveDef> newDefs;
        for (auto& inst : insts) {
            int old = (int)inst.primDef;
            if (old < 0 || old >= (int)defs.size()) continue;
            if (defRemap[old] < 0) {
                int found = -1;
                for (size_t j = 0; j < newDefs.size(); ++j) if (sameDef(defs[old], newDefs[j])) { found = (int)j; break; }
                if (found < 0) { found = (int)newDefs.size(); newDefs.push_back(defs[old]); }
                defRemap[old] = found;
            }
            inst.primDef = (uint32_t)defRemap[old];
        }
        defs = std::move(newDefs);
    }
}

uint32_t Expression::appendPrimitive(const PrimitiveDef& def, const PrimitiveInstance& inst,
                                     ExprOp chainOp, float k, bool shareDefs, bool shareInstances) {
    // Find or add def
    uint32_t defIdx = (uint32_t)defs.size();
    if (shareDefs) {
        for (size_t i = 0; i < defs.size(); ++i) if (sameDef(defs[i], def)) { defIdx = (uint32_t)i; break; }
    }
    if (defIdx == defs.size()) defs.push_back(def);
    PrimitiveInstance ii = inst;
    ii.primDef = defIdx;
    uint32_t instIdx = (uint32_t)insts.size();
    if (shareInstances) {
        for (size_t i = 0; i < insts.size(); ++i) if (sameInstance(insts[i], ii)) { instIdx = (uint32_t)i; break; }
    }
    if (instIdx == insts.size()) insts.push_back(ii);
    ExprInstr prim; prim.op = ExprOp::Prim; prim.arg = instIdx; prim.k = 0;
    ops.push_back(prim);
    if (ops.size() > 1 || chainOp != ExprOp::Union) {
        // If this is the first primitive (only one Prim instruction and no ops) we don't add a boolean op.
    }
    int primCount = 0;
    for (auto& o : ops) if (o.op == ExprOp::Prim) primCount++;
    if (primCount > 1) {
        ExprInstr op; op.op = chainOp; op.arg = 0; op.k = k;
        ops.push_back(op);
    }
    return instIdx;
}

void Expression::keepChainPrimitives(const std::vector<int>& keepIndices,
                                     const std::vector<ExprOp>& chainOps,
                                     const std::vector<float>& chainKs) {
    // Rebuild a chain expression keeping specified primitive ordinals (0..P-1).
    Expression out;
    int ordinal = 0;
    std::vector<uint32_t> keptInst;
    std::vector<ExprOp> opsUsed;
    std::vector<float> ksUsed;
    bool first = true;
    for (size_t i = 0; i < ops.size(); ++i) {
        if (ops[i].op != ExprOp::Prim) continue;
        bool keep = std::find(keepIndices.begin(), keepIndices.end(), ordinal) != keepIndices.end();
        if (keep) {
            uint32_t instIdx = out.insts.size();
            // copy instance and def from source
            PrimitiveInstance inst = insts[ops[i].arg];
            PrimitiveDef def = defs[inst.primDef];
            inst.primDef = 0;
            // find or add
            uint32_t dIdx = (uint32_t)out.defs.size();
            for (size_t d = 0; d < out.defs.size(); ++d) if (sameDef(out.defs[d], def)) { dIdx = (uint32_t)d; break; }
            if (dIdx == out.defs.size()) out.defs.push_back(def);
            inst.primDef = dIdx;
            out.insts.push_back(inst);
            ExprInstr pi; pi.op = ExprOp::Prim; pi.arg = instIdx; pi.k = 0;
            out.ops.push_back(pi);
            if (!first) {
                ExprOp co = ExprOp::Union; float ck = 0.0f;
                int ci = ordinal - 1;
                if (ci >= 0 && ci < (int)chainOps.size()) { co = chainOps[ci]; ck = ci < (int)chainKs.size() ? chainKs[ci] : 0.0f; }
                ExprInstr oi; oi.op = co; oi.arg = 0; oi.k = ck;
                out.ops.push_back(oi);
            }
            first = false;
        }
        ordinal++;
    }
    *this = std::move(out);
}

PrimitiveInstance makeInstance(const PrimitiveDef& def, const Vec3& center, const Mat3& rot, const Vec3& scale) {
    PrimitiveInstance inst;
    (void)def;
    Mat3 rT = rot.transpose();
    // local = diag(1/scale) * R^T * (p - center)
    Mat3 invRot;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            invRot.m[i][j] = rT.m[i][j] / scale[i];
    inst.invRot = invRot;
    inst.invTrans = -(invRot * center);
    inst.distScale = std::min(scale.x, std::min(scale.y, scale.z));
    inst.primDef = 0;
    inst.foldFlags = 0;
    return inst;
}

void mirrorInstanceX(PrimitiveInstance& inst, float planeX) {
    // Reflect the world-space mapping across plane x = planeX.
    // World shape S = { p : local(p) in shape }. Mirrored shape S' = M(S).
    // Local'(p) = Local(M(p)), M(p) = (2*planeX - p.x, p.y, p.z).
    // invM' = invM * M_linear, with translation adjusted by M(p) = M_lin p + (2*planeX,0,0).
    Mat3 M = inst.invRot;
    // Multiply invRot by diag(-1,1,1)
    M.m[0][0] *= -1.0f; M.m[1][0] *= -1.0f; M.m[2][0] *= -1.0f;
    inst.invRot = M;
    // local'(p) = invRot_new * p + invTrans + invRot_old * (2*planeX,0,0)
    // invRot_old * (2*planeX,0,0) = -invRot_new * (2*planeX,0,0)
    inst.invTrans = inst.invTrans - inst.invRot * Vec3{2.0f * planeX, 0.0f, 0.0f};
}

PrimitiveDef makeSphere(float r) { PrimitiveDef d; d.type = PrimType::Sphere; d.p[0] = r; return d; }
PrimitiveDef makeEllipsoid(float rx, float ry, float rz) { PrimitiveDef d; d.type = PrimType::Ellipsoid; d.p[0]=rx; d.p[1]=ry; d.p[2]=rz; return d; }
PrimitiveDef makeBox(const Vec3& h) { PrimitiveDef d; d.type = PrimType::Box; d.p[0]=h.x; d.p[1]=h.y; d.p[2]=h.z; return d; }
PrimitiveDef makeRoundedBox(const Vec3& h, float r) { PrimitiveDef d; d.type = PrimType::RoundedBox; d.p[0]=h.x; d.p[1]=h.y; d.p[2]=h.z; d.p[3]=r; return d; }
PrimitiveDef makeCapsule(float hh, float r) { PrimitiveDef d; d.type = PrimType::Capsule; d.p[0]=hh; d.p[1]=r; return d; }
PrimitiveDef makeCylinder(float hh, float r) { PrimitiveDef d; d.type = PrimType::Cylinder; d.p[0]=hh; d.p[1]=r; return d; }
PrimitiveDef makeCone(float hh, float r1, float r2) { PrimitiveDef d; d.type = PrimType::Cone; d.p[0]=hh; d.p[1]=r1; d.p[2]=r2; return d; }
PrimitiveDef makeTorus(float R, float r) { PrimitiveDef d; d.type = PrimType::Torus; d.p[0]=R; d.p[1]=r; return d; }
PrimitiveDef makePlane(float off) { PrimitiveDef d; d.type = PrimType::Plane; d.p[0]=off; return d; }

GpuPrimDef toGpuPrimDef(const PrimitiveDef& d) {
    GpuPrimDef g{};
    g.type = (uint32_t)d.type;
    for (int i = 0; i < 8; ++i) g.p[i] = d.p[i];
    // Precompute inverse radii for ellipsoid distance eval (avoids divisions per field sample);
    // p[4..7] are unused by all other primitive types and remain available for packing hints.
    if (d.type == PrimType::Ellipsoid) {
        for (int k = 0; k < 3; ++k) g.p[4 + k] = 1.0f / std::max(d.p[k], 1e-5f);
    }
    return g;
}
GpuPrimInstance toGpuPrimInstance(const PrimitiveInstance& i) {
    GpuPrimInstance g{};
    g.primDef = i.primDef;
    g.foldFlags = i.foldFlags;
    g.invM[0] = i.invRot.m[0][0]; g.invM[1] = i.invRot.m[0][1]; g.invM[2] = i.invRot.m[0][2]; g.invM[3] = i.invTrans.x;
    g.invM[4] = i.invRot.m[1][0]; g.invM[5] = i.invRot.m[1][1]; g.invM[6] = i.invRot.m[1][2]; g.invM[7] = i.invTrans.y;
    g.invM[8] = i.invRot.m[2][0]; g.invM[9] = i.invRot.m[2][1]; g.invM[10]= i.invRot.m[2][2]; g.invM[11]= i.invTrans.z;
    g.distScale = i.distScale;
    for (int k = 0; k < 4; ++k) g.foldParams[k] = i.foldParams[k];
    return g;
}
GpuExprInst toGpuExprInst(const ExprInstr& op) {
    GpuExprInst g{};
    g.op = (uint32_t)op.op;
    g.arg = op.arg;
    g.k = op.k;
    g.pad = 0;
    return g;
}

std::vector<GpuNode> CompressedAsset::packGpuNodes() const {
    std::vector<GpuNode> out(octree.nodes.size());
    for (size_t i = 0; i < octree.nodes.size(); ++i) {
        const auto& n = octree.nodes[i];
        GpuNode& g = out[i];
        g.centerHalf = Vec4(n.center, n.half);
        g.firstChild = n.firstChild;
        g.parent = n.parent;
        g.residualIndex = n.residualIndex;
        g.flags = n.flags | (n.isLeaf() ? 1u : 0u) | (n.hasResidual() ? 2u : 0u);
        g.maxAvailableLod = n.maxAvailableLod;
        g.depth = n.depth;
        g.primitiveCount = n.primitiveCount;
        g.explanation = n.explanation;
    }
    return out;
}

void CompressedAsset::packExpressionBuffers(std::vector<GpuPrimDef>& defs, std::vector<GpuPrimInstance>& insts, std::vector<GpuExprInst>& ops) const {
    defs.resize(expr.defs.size());
    for (size_t i = 0; i < expr.defs.size(); ++i) defs[i] = toGpuPrimDef(expr.defs[i]);
    insts.resize(expr.insts.size());
    for (size_t i = 0; i < expr.insts.size(); ++i) insts[i] = toGpuPrimInstance(expr.insts[i]);
    ops.resize(expr.ops.size());
    for (size_t i = 0; i < expr.ops.size(); ++i) ops[i] = toGpuExprInst(expr.ops[i]);
    // Flag left-deep chain expressions (the format produced by the compressor) in ops[0].pad.
    // The shader can then evaluate with two registers instead of a dynamically indexed stack.
    bool chain = !ops.empty();
    int primCount = 0;
    for (const auto& op : expr.ops) if (op.op == ExprOp::Prim) primCount++;
    if (chain) {
        chain = primCount > 0 && ops.size() == (size_t)(2 * primCount - 1);
        if (chain) {
            for (size_t i = 0; i < ops.size(); ++i) {
                bool expectPrim = (i == 0) || (i % 2 == 1);
                bool isPrim = ops[i].op == (uint32_t)ExprOp::Prim;
                if (expectPrim != isPrim) { chain = false; break; }
            }
        }
        ops[0].pad = chain ? 1.0f : 0.0f;
    }
}

uint64_t CompressedAsset::serializedSizeEstimate() const {
    uint64_t s = 256;
    s += expr.defs.size() * sizeof(GpuPrimDef) + expr.insts.size() * sizeof(GpuPrimInstance) + expr.ops.size() * sizeof(GpuExprInst);
    s += octree.nodes.size() * 128; // compact node metadata estimate
    s += octree.residuals.size() * (meta.halfResidualsEnabled ? 24 : sizeof(ResidualData));
    s += octree.errorBounds.size() * 4 + octree.rmsErrors.size() * 4;
    if (hasReferenceGrid) s += refGrid.size() * 4;
    if (hasReferenceSamples) s += refSurfaceSamples.size() * sizeof(SurfaceSample);
    return s;
}

} // namespace sdfc

namespace sdfc {

namespace {
inline float bitsToFloatLocal(uint32_t u) { return std::bit_cast<float>(u); }
}

const char* recursiveModelTypeName(int type) {
    switch (type) {
        case RecModelConstant: return "constant";
        case RecModelLinear: return "linear";
        case RecModelQuadratic: return "quadratic";
        case RecModelSpectral: return "spectral";
        case RecModelExpression: return "analytical-expression";
        default: return "unknown";
    }
}

bool decodeRecursiveNode(const AlgorithmData& alg, int nodeIndex, RecursiveNodeInfo& out) {
    out = RecursiveNodeInfo();
    if (alg.evaluatorType != 5 || nodeIndex < 0) return false;
    const auto& w = alg.gpuWords;
    if (w.size() < 16 || w[0] != 5u) return false;
    int descBase = (int)w[1];
    int nodeCount = (int)w[3];
    if (nodeIndex >= nodeCount) return false;
    size_t base = (size_t)descBase + (size_t)nodeIndex * 8;
    if (base + 7 >= w.size()) return false;
    uint32_t w0 = w[base + 0];
    out.modelType = (int)(w0 & 0xFFu);
    out.flags = (w0 >> 8) & 0xFu;
    out.coeffWordOffset = (int)w[base + 1];
    out.coeffCount = (int)w[base + 2];
    out.step = bitsToFloatLocal(w[base + 3]);
    out.localLip = bitsToFloatLocal(w[base + 4]);
    out.modeMask = w[base + 5];
    out.certifiedBound = bitsToFloatLocal(w[base + 6]);
    out.empiricalError = bitsToFloatLocal(w[base + 7]);
    out.quantBits = (int)w[5];
    out.hasValidDescriptor = true;
    return true;
}

bool decodeRecursiveCoefficients(const AlgorithmData& alg, int nodeIndex, std::vector<float>& out) {
    out.clear();
    RecursiveNodeInfo info;
    if (!decodeRecursiveNode(alg, nodeIndex, info)) return false;
    if (info.coeffCount <= 0) return true;
    const auto& w = alg.gpuWords;
    int bits = info.quantBits;
    if (bits != 8 && bits != 16 && bits != 32) bits = 16;
    int wordsNeeded = bits == 32 ? info.coeffCount : (info.coeffCount + (bits == 16 ? 2 : 4) - 1) / (bits == 16 ? 2 : 4);
    if (info.coeffWordOffset < 0 || (size_t)info.coeffWordOffset + (size_t)wordsNeeded > w.size()) return false;
    out.resize(info.coeffCount);
    for (int k = 0; k < info.coeffCount; ++k) {
        if (bits == 32) {
            out[k] = bitsToFloatLocal(w[(size_t)info.coeffWordOffset + k]);
        } else if (bits == 16) {
            uint32_t word = w[(size_t)info.coeffWordOffset + (k >> 1)];
            uint32_t u = (k & 1) ? (word >> 16) : (word & 0xFFFFu);
            int s = (int)u; if (s >= 32768) s -= 65536;
            out[k] = (float)s * info.step;
        } else {
            uint32_t word = w[(size_t)info.coeffWordOffset + (k >> 2)];
            uint32_t u = (word >> ((k & 3) * 8)) & 0xFFu;
            int s = (int)u; if (s >= 128) s -= 256;
            out[k] = (float)s * info.step;
        }
    }
    return true;
}

} // namespace sdfc

namespace sdfc {

const char* selfOptModelTypeName(int type) {
    switch (type) {
        case SelfModelConstant: return "constant";
        case SelfModelLinear: return "linear";
        case SelfModelQuadratic: return "quadratic";
        case SelfModelSpectral: return "spectral-cosine";
        case SelfModelExpression: return "analytical-expression";
        case SelfModelPrimitive: return "local-primitive";
        case SelfModelWavelet: return "wavelet-trilinear";
        case SelfModelComposed: return "composed-analytical";
        default: return "unknown";
    }
}

bool decodeSelfOptNode(const AlgorithmData& alg, int nodeIndex, SelfOptNodeInfo& out) {
    out = SelfOptNodeInfo();
    if (alg.evaluatorType != 6 || nodeIndex < 0) return false;
    const auto& w = alg.gpuWords;
    if (w.size() < 16 || w[0] != 6u) return false;
    int descBase = (int)w[1];
    int nodeCount = (int)w[3];
    if (nodeIndex >= nodeCount) return false;
    size_t base = (size_t)descBase + (size_t)nodeIndex * 10;
    if (base + 9 >= w.size()) return false;
    uint32_t w0 = w[base + 0];
    out.modelType = (int)(w0 & 0xFFu);
    out.flags = (w0 >> 8) & 0xFFFFFFu;
    out.transformMask = (int)((out.flags >> 8) & 7u);
    out.coeffWordOffset = (int)w[base + 1];
    out.coeffCount = (int)w[base + 2];
    out.step = bitsToFloatLocal(w[base + 3]);
    out.localLip = bitsToFloatLocal(w[base + 4]);
    out.aux = w[base + 5];
    out.certifiedBound = bitsToFloatLocal(w[base + 6]);
    out.empiricalError = bitsToFloatLocal(w[base + 7]);
    out.evalCost = bitsToFloatLocal(w[base + 8]);
    uint32_t meta = w[base + 9];
    out.candidateCount = (int)(meta & 63u);
    out.paretoCount = (int)((meta >> 6) & 63u);
    out.decisionCode = (int)((meta >> 12) & 7u);
    out.boundType = (int)((meta >> 15) & 1u);
    out.fieldLip = decodeHalfBits((uint16_t)(meta >> 16));
    out.quantBits = (int)w[5];
    out.hasValidDescriptor = true;
    return true;
}

bool decodeSelfOptCoefficients(const AlgorithmData& alg, int nodeIndex, std::vector<float>& out) {
    out.clear();
    SelfOptNodeInfo info;
    if (!decodeSelfOptNode(alg, nodeIndex, info)) return false;
    if (info.coeffCount <= 0) return true;
    const auto& w = alg.gpuWords;
    int bits = info.quantBits;
    if (bits != 8 && bits != 16 && bits != 32) bits = 16;
    int per = bits == 32 ? 1 : (bits == 16 ? 2 : 4);
    int wordsNeeded = (info.coeffCount + per - 1) / per;
    if (info.coeffWordOffset < 0 || (size_t)info.coeffWordOffset + (size_t)wordsNeeded > w.size()) return false;
    out.resize(info.coeffCount);
    for (int k = 0; k < info.coeffCount; ++k) {
        if (bits == 32) {
            out[k] = bitsToFloatLocal(w[(size_t)info.coeffWordOffset + k]);
        } else if (bits == 16) {
            uint32_t word = w[(size_t)info.coeffWordOffset + (k >> 1)];
            uint32_t u = (k & 1) ? (word >> 16) : (word & 0xFFFFu);
            int sig = (int)u; if (sig >= 32768) sig -= 65536;
            out[k] = (float)sig * info.step;
        } else {
            uint32_t word = w[(size_t)info.coeffWordOffset + (k >> 2)];
            uint32_t u = (word >> ((k & 3) * 8)) & 0xFFu;
            int sig = (int)u; if (sig >= 128) sig -= 256;
            out[k] = (float)sig * info.step;
        }
    }
    return true;
}

} // namespace sdfc

namespace sdfc {

const char* symbolFamilyName(int family) {
    switch (family) {
        case SymbolFamilyBlock: return "reconstructed-block";
        case SymbolFamilyCosine: return "sparse-cosine";
        default: return "unknown";
    }
}

const char* symbolModelKindName(int kind) {
    switch (kind) {
        case SymbolModelDictBlock: return "dictionary-block";
        case SymbolModelDictCosine: return "dictionary-cosine";
        case SymbolModelLocalBlock: return "local-block-fallback";
        case SymbolModelPoly: return "quadratic-fallback";
        case SymbolModelRootBlock: return "root-coarse-block-fallback";
        default: return "unknown";
    }
}

const char* symbolDecisionName(int code) {
    switch (code) {
        case SymbolDecisionLeaf: return "symbol leaf";
        case SymbolDecisionResidualLeaf: return "symbol+residual leaf";
        case SymbolDecisionLocalBlock: return "local block fallback";
        case SymbolDecisionPolyFallback: return "quadratic fallback";
        case SymbolDecisionSubdivided: return "subdivided";
        case SymbolDecisionDepthLimited: return "depth limited";
        case SymbolDecisionBudgetLimited: return "budget limited";
        case SymbolDecisionErrorLimited: return "error limited";
        default: return "unknown";
    }
}

static bool decodeSymbolCoeffRange(const AlgorithmData& alg, int offset, int count, float step,
                                   std::vector<float>& out) {
    out.clear();
    if (count <= 0) return true;
    const auto& w = alg.gpuWords;
    int bits = alg.gpuWords.size() > 5 ? (int)alg.gpuWords[5] : 16;
    if (bits != 8 && bits != 16 && bits != 32) bits = 16;
    int per = bits == 32 ? 1 : (bits == 16 ? 2 : 4);
    int wordsNeeded = (count + per - 1) / per;
    if (offset < 0 || (size_t)offset + (size_t)wordsNeeded > w.size()) return false;
    out.resize(count);
    for (int k = 0; k < count; ++k) {
        if (bits == 32) {
            out[k] = bitsToFloatLocal(w[(size_t)offset + k]);
        } else if (bits == 16) {
            uint32_t word = w[(size_t)offset + (k >> 1)];
            uint32_t u = (k & 1) ? (word >> 16) : (word & 0xFFFFu);
            int sig = (int)u; if (sig >= 32768) sig -= 65536;
            out[k] = (float)sig * step;
        } else {
            uint32_t word = w[(size_t)offset + (k >> 2)];
            uint32_t u = (word >> ((k & 3) * 8)) & 0xFFu;
            int sig = (int)u; if (sig >= 128) sig -= 256;
            out[k] = (float)sig * step;
        }
    }
    return true;
}

bool decodeSymbolNode(const AlgorithmData& alg, int nodeIndex, SymbolNodeInfo& out) {
    out = SymbolNodeInfo();
    if (alg.evaluatorType != 7 || nodeIndex < 0) return false;
    const auto& w = alg.gpuWords;
    if (w.size() < 16 || w[0] != 7u) return false;
    int descBase = (int)w[1];
    int nodeCount = (int)w[3];
    if (nodeIndex >= nodeCount) return false;
    size_t base = (size_t)descBase + (size_t)nodeIndex * 12;
    if (base + 11 >= w.size()) return false;
    uint32_t w0 = w[base + 0];
    out.kind = (int)(w0 & 0xFFu);
    out.flags = (w0 >> 8) & 0xFFu;
    out.transformId = (int)((w0 >> 16) & 0xFFu);
    out.residualLayers = (int)((w0 >> 24) & 0xFu);
    out.residualKind = (int)((w0 >> 28) & 0xFu);
    uint32_t w1 = w[base + 1];
    out.symbolIndex = (int)(w1 & 0xFFFFu);
    out.offsetX = (int)(int8_t)((w1 >> 16) & 0xFFu);
    out.offsetY = (int)(int8_t)((w1 >> 24) & 0xFFu);
    uint32_t w2 = w[base + 2];
    out.offsetZ = (int)(int8_t)(w2 & 0xFFu);
    out.amplitude = (float)((int)(int8_t)((w2 >> 8) & 0xFFu)) / 64.0f;
    out.coeffWordOffset = (int)w[base + 3];
    out.coeffCount = (int)w[base + 4];
    out.step = bitsToFloatLocal(w[base + 5]);
    out.localLip = bitsToFloatLocal(w[base + 6]);
    out.certifiedBound = bitsToFloatLocal(w[base + 7]);
    out.empiricalError = bitsToFloatLocal(w[base + 8]);
    out.evalCost = bitsToFloatLocal(w[base + 9]);
    uint32_t meta = w[base + 10];
    out.candidateCount = (int)(meta & 63u);
    out.shortlistCount = (int)((meta >> 6) & 63u);
    out.decisionCode = (int)((meta >> 12) & 7u);
    out.boundType = (int)((meta >> 15) & 1u);
    out.fieldLip = decodeHalfBits((uint16_t)(meta >> 16));
    uint32_t qw = w[base + 11];
    out.quatX = (int)(int8_t)(qw & 0xFFu);
    out.quatY = (int)(int8_t)((qw >> 8) & 0xFFu);
    out.quatZ = (int)(int8_t)((qw >> 16) & 0xFFu);
    out.quatW = (int)(int8_t)((qw >> 24) & 0xFFu);
    out.boundaryError = 0.0f;
    out.quantBits = (int)w[5];
    out.hasValidDescriptor = true;
    return true;
}

bool decodeSymbolNodeCoefficients(const AlgorithmData& alg, int nodeIndex, std::vector<float>& out) {
    out.clear();
    SymbolNodeInfo info;
    if (!decodeSymbolNode(alg, nodeIndex, info)) return false;
    int header = ((info.kind == SymbolModelDictBlock || info.kind == SymbolModelDictCosine) &&
                  info.residualKind == SymbolResidualCosine && info.coeffCount > 0) ? 2 : 0;
    int off = info.coeffWordOffset + header;
    if (info.coeffCount > 0 && off < info.coeffWordOffset) return false;
    return decodeSymbolCoeffRange(alg, off, info.coeffCount, info.step, out);
}

bool decodeSymbolDictEntry(const AlgorithmData& alg, int dictIndex, SymbolDictEntryInfo& out) {
    out = SymbolDictEntryInfo();
    if (alg.evaluatorType != 7 || dictIndex < 0) return false;
    const auto& w = alg.gpuWords;
    if (w.size() < 16 || w[0] != 7u) return false;
    int dictBase = (int)w[2];
    int dictCount = (int)w[9];
    if (dictIndex >= dictCount) return false;
    size_t base = (size_t)dictBase + (size_t)dictIndex * 8;
    if (base + 7 >= w.size()) return false;
    uint32_t w0 = w[base + 0];
    out.family = (int)(w0 & 0xFFu);
    out.flags = (w0 >> 8) & 0xFFFFFFu;
    out.coeffWordOffset = (int)w[base + 1];
    out.coeffCount = (int)w[base + 2];
    out.step = bitsToFloatLocal(w[base + 3]);
    out.localLip = bitsToFloatLocal(w[base + 4]);
    out.modeMask = w[base + 5];
    out.error = bitsToFloatLocal(w[base + 6]);
    out.usageCount = (int)w[base + 7];
    out.quantBits = (int)w[5];
    out.hasValidEntry = true;
    return true;
}

bool decodeSymbolDictCoefficients(const AlgorithmData& alg, int dictIndex, std::vector<float>& out) {
    out.clear();
    SymbolDictEntryInfo info;
    if (!decodeSymbolDictEntry(alg, dictIndex, info)) return false;
    return decodeSymbolCoeffRange(alg, info.coeffWordOffset, info.coeffCount, info.step, out);
}

// ---------------------------------------------------------------------------
// Neural evolutionary FLDD (evaluator type 14) decoded descriptors.
// ---------------------------------------------------------------------------
const char* neuralNodeKindName(int kind) {
    switch (kind) {
        case 0: return "absolute-expression";
        case 1: return "inherit-parent";
        case 2: return "relative-correction";
        default: return "unknown";
    }
}

const char* neuralOpcodeName(int op) {
    switch (op) {
        case NeuralOpPrimitive: return "primitive";
        case NeuralOpDictionaryRef: return "dictionary-ref";
        case NeuralOpUnion: return "union";
        case NeuralOpIntersect: return "intersect";
        case NeuralOpSubtract: return "subtract";
        case NeuralOpSmoothUnion: return "smooth-union";
        case NeuralOpSmoothIntersect: return "smooth-intersect";
        case NeuralOpSmoothSubtract: return "smooth-subtract";
        case NeuralOpAdd: return "add";
        case NeuralOpPolynomial: return "polynomial-residual";
        case NeuralOpPolynomialTemplate: return "polynomial-template";
        default: return "unknown";
    }
}

bool decodeNeuralNode(const AlgorithmData& alg, int nodeIndex, NeuralNodeInfo& out) {
    out = NeuralNodeInfo();
    if (alg.evaluatorType != 14 || nodeIndex < 0) return false;
    const auto& w = alg.gpuWords;
    if (w.size() < 16 || w[0] != 14u) return false;
    int descBase = (int)w[1], N = (int)w[3];
    if (nodeIndex >= N || descBase < 16) return false;
    size_t base = (size_t)descBase + (size_t)nodeIndex * 12;
    if (base + 11 >= w.size()) return false;
    uint32_t w0 = w[base + 0];
    out.kind = (int)(w0 & 0xFFu);
    out.flags = (w0 >> 8u) & 0xFFu;
    out.instrStart = (int)w[base + 1];
    out.instrCount = (int)w[base + 2];
    out.localLip = bitsFloat(w[base + 3]);
    out.empiricalError = bitsFloat(w[base + 4]);
    out.certifiedBound = bitsFloat(w[base + 5]);
    out.evalCost = bitsFloat(w[base + 6]);
    out.primitiveCount = (int)w[base + 7];
    out.dictRefCount = (int)w[base + 8];
    uint32_t meta = w[base + 9];
    out.candidateCount = (int)(meta & 0xFFu);
    out.paretoCount = (int)((meta >> 8u) & 0xFFu);
    out.decisionCode = (int)((meta >> 16u) & 0xFFu);
    out.boundType = (int)((meta >> 24u) & 0xFFu);
    out.storageBytes = bitsFloat(w[base + 10]);
    out.hasValidDescriptor = true;
    return true;
}

bool decodeNeuralDictEntry(const AlgorithmData& alg, int dictIndex, NeuralDictEntryInfo& out) {
    out = NeuralDictEntryInfo();
    if (alg.evaluatorType != 14 || dictIndex < 0) return false;
    const auto& w = alg.gpuWords;
    if (w.size() < 16 || w[0] != 14u) return false;
    int dictBase = (int)w[4], D = (int)w[8];
    if (dictIndex >= D || dictBase < 16) return false;
    size_t base = (size_t)dictBase + (size_t)dictIndex * 8;
    if (base + 7 >= w.size()) return false;
    uint32_t w0 = w[base + 0];
    out.kind = (int)(w0 & 0xFFu);
    out.flags = (w0 >> 8u) & 0xFFu;
    out.version = (int)((w0 >> 16u) & 0xFFFFu);
    out.instrStart = (int)w[base + 1];
    out.instrCount = (int)w[base + 2];
    out.boundingRadius = bitsFloat(w[base + 3]);
    out.errorEstimate = bitsFloat(w[base + 4]);
    out.lipEstimate = bitsFloat(w[base + 5]);
    out.usageCount = (int)(w[base + 6] & 0xFFFFu);
    out.complexity = (int)((w[base + 6] >> 16u) & 0xFFFFu);
    out.hasValidEntry = true;
    return true;
}

} // namespace sdfc
