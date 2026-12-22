#include "NeuralEvolutionaryBuilder.hpp"
#include "Algorithms.hpp"
#include "Serialization.hpp"
#include "RecursiveBuilder.hpp"
#include "../core/Util.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <string>
#include <vector>

namespace sdfc {
namespace {

constexpr int kNeuralDescWords = 12;
constexpr int kNeuralDictWords = 8;
constexpr int kNeuralMaxInstr = 96;
constexpr int kNeuralMaxDictInstr = 32;
constexpr int kNeuralMaxStack = 16;
constexpr int kNeuralMaxNodes = 20000;
constexpr int kNeuralMaxDict = 512;
constexpr int kNeuralMaxDepth = 8;

inline uint32_t fbits(float f) { return std::bit_cast<uint32_t>(f); }
inline float bitsf(uint32_t u) { return std::bit_cast<float>(u); }
inline float roundHalf(float v) { return decodeHalfBits(encodeHalfBits(v)); }

struct BinReader {
    const uint8_t* p = nullptr;
    size_t n = 0, pos = 0;
    bool need(size_t k) const { return pos + k <= n; }
    bool bytes(void* dst, size_t k) { if (!need(k)) return false; std::memcpy(dst, p + pos, k); pos += k; return true; }
    bool u32(uint32_t& v) { return bytes(&v, 4); }
    bool i32(int32_t& v) { return bytes(&v, 4); }
    bool f32(float& v) { return bytes(&v, 4); }
};

void fillStatsFromWords(const std::vector<uint32_t>& w, CodecMetadata& cm) {
    if (w.size() < 16 || w[0] != 14u) return;
    int descBase = (int)w[1], instrBase = (int)w[2], N = (int)w[3], dictBase = (int)w[4];
    int D = (int)w[8], I = (int)w[9];
    cm.neuralNodes = N;
    cm.neuralInstructions = I;
    cm.neuralDictionaryEntries = D;
    cm.neuralMaxDepth = (int)w[7];
    cm.quantBits = (int)w[5];
    if (instrBase >= 0 && I >= 0 && (size_t)instrBase + (size_t)I * 4 <= w.size()) {
        int prim = 0, dref = 0;
        for (int i = 0; i < I; ++i) {
            uint32_t op = w[(size_t)instrBase + (size_t)i * 4] & 0xFFu;
            if (op == NeuralOpPrimitive) prim++;
            else if (op == NeuralOpDictionaryRef || op == NeuralOpPolynomialTemplate) dref++;
        }
        cm.neuralPrimitives = prim;
        cm.neuralDictionaryRefs = dref;
    }
    int leaves = 0, subdiv = 0, exprTrees = 0, residualNodes = 0;
    if (descBase >= 0 && N > 0 && (size_t)descBase + (size_t)N * kNeuralDescWords <= w.size()) {
        for (int i = 0; i < N; ++i) {
            size_t base = (size_t)descBase + (size_t)i * kNeuralDescWords;
            uint32_t w0 = w[base];
            int kind = (int)(w0 & 0xFFu);
            uint32_t fl = (w0 >> 8u) & 0xFFu;
            if (fl & 1u) leaves++;
            if (fl & 2u) subdiv++;
            if (kind != 1 && w[base + 2] > 0) exprTrees++;
            if (kind == 2) residualNodes++;
        }
    }
    cm.neuralLeaves = leaves;
    cm.neuralSubdivided = subdiv;
    cm.neuralExpressionTrees = exprTrees;
    cm.neuralResidualNodes = residualNodes;
    (void)dictBase;
}

// ---------------------------------------------------------------------------
// .nevs trainer artifact reader
// ---------------------------------------------------------------------------
bool readNeuralHeader(BinReader& r, NeuralModelPackage& out, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = "invalid .nevs model: " + m; return false; };
    char magic[4];
    if (!r.bytes(magic, 4) || std::memcmp(magic, "NEVS", 4) != 0) return fail("bad magic (expected NEVS)");
    uint32_t version = 0, jsonLen = 0, flddCount = 0, nodeCount = 0, maxLods = 0, maxDepth = 0, flags = 0, reserved = 0;
    float blend = 0.0f;
    if (!r.u32(version) || !r.u32(jsonLen) || !r.u32(flddCount) || !r.u32(nodeCount) ||
        !r.u32(maxLods) || !r.f32(blend) || !r.u32(maxDepth) ||
        !r.f32(out.rootMin.x) || !r.f32(out.rootMin.y) || !r.f32(out.rootMin.z) ||
        !r.f32(out.rootMax.x) || !r.f32(out.rootMax.y) || !r.f32(out.rootMax.z))
        return fail("truncated header");
    out.lodDepth.resize(kMaxLods);
    for (int i = 0; i < kMaxLods; ++i) if (!r.i32(out.lodDepth[i])) return fail("truncated LOD table");
    if (!r.u32(flags) || !r.u32(reserved)) return fail("truncated header flags");
    if (version != 1) return fail(fmt("unsupported model version %u", version));
    if (jsonLen > (1u << 24) || flddCount < 16 || flddCount > (1u << 28)) return fail("unreasonable counts");
    if (nodeCount == 0 || nodeCount > (uint32_t)kNeuralMaxNodes) return fail("node count out of supported range");
    if (maxLods == 0 || maxLods > (uint32_t)kMaxLods) return fail("invalid LOD count");
    if (maxDepth > (uint32_t)kNeuralMaxDepth) return fail("max depth out of range");
    out.version = version;
    out.maxLods = (int)maxLods;
    out.maxDepth = (int)maxDepth;
    out.blendDelta = blend;
    out.flags = flags;
    out.metadataJson.resize(jsonLen);
    if (!r.bytes(out.metadataJson.data(), jsonLen)) return fail("truncated JSON metadata");
    out.flddWords.resize(flddCount);
    for (uint32_t i = 0; i < flddCount; ++i) if (!r.u32(out.flddWords[i])) return fail("truncated FLDD payload");
    out.nodes.resize(nodeCount);
    for (uint32_t i = 0; i < nodeCount; ++i) {
        auto& nr = out.nodes[i];
        if (!r.f32(nr.center.x) || !r.f32(nr.center.y) || !r.f32(nr.center.z) || !r.f32(nr.half)) return fail("truncated node header");
        if (!r.i32(nr.parent) || !r.i32(nr.firstChild) || !r.i32(nr.depth) || !r.u32(nr.flags) ||
            !r.i32(nr.maxAvailableLod) || !r.i32(nr.primitiveCount) || !r.i32(nr.explanation)) return fail("truncated node fields");
        if (!r.f32(nr.empiricalError) || !r.f32(nr.certifiedBound) || !r.f32(nr.evalCost)) return fail("truncated node stats");
        nr.errorBounds.resize(maxLods);
        nr.rmsErrors.resize(maxLods);
        for (uint32_t l = 0; l < maxLods; ++l) if (!r.f32(nr.errorBounds[l])) return fail("truncated node error bounds");
        for (uint32_t l = 0; l < maxLods; ++l) if (!r.f32(nr.rmsErrors[l])) return fail("truncated node rms bounds");
    }
    if (r.pos != r.n) return fail("unexpected trailing bytes");
    return true;
}

double jsonNumber(const std::string& json, const std::string& key, double defVal) {
    std::string needle = "\"" + key + "\"";
    size_t p = json.find(needle);
    if (p == std::string::npos) return defVal;
    p = json.find(':', p + needle.size());
    if (p == std::string::npos) return defVal;
    ++p;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' || json[p] == '\r')) ++p;
    size_t q = p;
    while (q < json.size() && (std::isdigit((unsigned char)json[q]) || json[q] == '-' || json[q] == '+' || json[q] == '.' || json[q] == 'e' || json[q] == 'E')) ++q;
    if (q == p) return defVal;
    try { return std::stod(json.substr(p, q - p)); } catch (...) { return defVal; }
}
std::string jsonString(const std::string& json, const std::string& key, const std::string& defVal) {
    std::string needle = "\"" + key + "\"";
    size_t p = json.find(needle);
    if (p == std::string::npos) return defVal;
    p = json.find(':', p + needle.size());
    if (p == std::string::npos) return defVal;
    p = json.find('"', p + 1);
    if (p == std::string::npos) return defVal;
    size_t e = json.find('"', p + 1);
    if (e == std::string::npos) return defVal;
    return json.substr(p + 1, e - p - 1);
}

// ---------------------------------------------------------------------------
// Built-in deterministic hierarchical expression builder
// ---------------------------------------------------------------------------
struct BuildInstr {
    uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
};
struct BuildDictEntry {
    int kind = 0;
    uint32_t flags = 0;
    int instrIndex = 0, instrCount = 0;
    float radius = 0.0f, error = 0.0f, lip = 0.0f;
    int usage = 0, complexity = 0, version = 1;
};
struct BuildNode {
    Vec3 center{};
    float half = 0.0f;
    int parent = -1, firstChild = -1, depth = 0;
    uint32_t flags = NodeLeaf;
    int kind = 0; // 0 absolute, 1 inherit, 2 relative
    int instrIndex = 0, instrCount = 0;
    int polyInstrIndex = -1;
    std::array<float, 10> poly{};
    float empErr = 0.0f, rmsErr = 0.0f;
    float lip = 1.0f;
    float evalCost = 1.0f;
    float storageBytes = 0.0f;
    int primCount = 0, dictRefCount = 0;
    int explanation = 0;
    bool depthLimited = false, budgetLimited = false;
};

struct BuildState {
    int quantBits = 16;
    std::vector<BuildInstr> instrs;
    std::vector<float> params;
    std::vector<BuildDictEntry> dicts;
    int addParams(const std::vector<float>& vals) {
        int off = (int)params.size();
        params.insert(params.end(), vals.begin(), vals.end());
        return off;
    }
    int emitPrimitive(int primType, const Vec3& center, const Quat& q, const Vec3& scale,
                      const float shape[8], uint32_t foldFlags, const float foldParams[4],
                      float amp = 1.0f, float bias = 0.0f) {
        std::vector<float> p;
        p.reserve(24);
        p.push_back(center.x); p.push_back(center.y); p.push_back(center.z);
        p.push_back(q.x); p.push_back(q.y); p.push_back(q.z); p.push_back(q.w);
        p.push_back(scale.x); p.push_back(scale.y); p.push_back(scale.z);
        p.push_back(amp); p.push_back(bias);
        for (int i = 0; i < 8; ++i) p.push_back(shape[i]);
        for (int i = 0; i < 4; ++i) p.push_back(foldParams[i]);
        int off = addParams(p);
        BuildInstr in;
        in.w0 = NeuralOpPrimitive;
        in.w1 = (uint32_t)off;
        in.w2 = (uint32_t)primType;
        in.w3 = foldFlags;
        instrs.push_back(in);
        return (int)instrs.size() - 1;
    }
    int emitDictRef(int dictIdx, const Vec3& center, const Quat& q, const Vec3& scale,
                    uint32_t foldFlags, const float foldParams[4], float amp = 1.0f, float bias = 0.0f) {
        std::vector<float> p;
        p.reserve(16);
        p.push_back(center.x); p.push_back(center.y); p.push_back(center.z);
        p.push_back(q.x); p.push_back(q.y); p.push_back(q.z); p.push_back(q.w);
        p.push_back(scale.x); p.push_back(scale.y); p.push_back(scale.z);
        p.push_back(amp); p.push_back(bias);
        for (int i = 0; i < 4; ++i) p.push_back(foldParams[i]);
        int off = addParams(p);
        BuildInstr in;
        in.w0 = NeuralOpDictionaryRef;
        in.w1 = (uint32_t)off;
        in.w2 = (uint32_t)dictIdx;
        in.w3 = foldFlags;
        instrs.push_back(in);
        return (int)instrs.size() - 1;
    }
    int emitPoly(const std::array<float, 10>& coeffs) {
        std::vector<float> p(coeffs.begin(), coeffs.end());
        int off = addParams(p);
        BuildInstr in;
        in.w0 = NeuralOpPolynomial;
        in.w1 = (uint32_t)off;
        in.w2 = 10u;
        in.w3 = 0u;
        instrs.push_back(in);
        return (int)instrs.size() - 1;
    }
    int emitOp(uint32_t opcode, float k) {
        BuildInstr in;
        in.w0 = opcode;
        in.w1 = fbits(k);
        in.w2 = 0; in.w3 = 0;
        instrs.push_back(in);
        return (int)instrs.size() - 1;
    }
};

float polyEval(const std::array<float, 10>& c, const Vec3& p, const Vec3& center, float half) {
    float ih = 1.0f / std::max(half, 1e-8f);
    float x = (p.x - center.x) * ih, y = (p.y - center.y) * ih, z = (p.z - center.z) * ih;
    return c[0] + c[1] * x + c[2] * y + c[3] * z + c[4] * x * x + c[5] * x * y + c[6] * x * z
         + c[7] * y * y + c[8] * y * z + c[9] * z * z;
}

bool solve10(double A[10][10], double b[10], double x[10]) {
    for (int col = 0; col < 10; ++col) {
        int piv = col;
        double best = std::fabs(A[col][col]);
        for (int r = col + 1; r < 10; ++r) {
            double v = std::fabs(A[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-16 || !std::isfinite(best)) return false;
        if (piv != col) {
            for (int c = 0; c < 10; ++c) std::swap(A[piv][c], A[col][c]);
            std::swap(b[piv], b[col]);
        }
        double inv = 1.0 / A[col][col];
        for (int r = col + 1; r < 10; ++r) {
            double f = A[r][col] * inv;
            if (f == 0.0) continue;
            for (int c = col; c < 10; ++c) A[r][c] -= f * A[col][c];
            b[r] -= f * b[col];
        }
    }
    for (int r = 9; r >= 0; --r) {
        double s = b[r];
        for (int c = r + 1; c < 10; ++c) s -= A[r][c] * x[c];
        if (std::fabs(A[r][r]) < 1e-16) return false;
        x[r] = s / A[r][r];
        if (!std::isfinite(x[r])) return false;
    }
    return true;
}

void sampleNodePoints(const Vec3& center, float half, int n, std::vector<Vec3>& pts) {
    pts.clear();
    pts.reserve((size_t)n * n * n);
    for (int iz = 0; iz < n; ++iz) {
        float z = -1.0f + 2.0f * ((float)iz + 0.5f) / (float)n;
        for (int iy = 0; iy < n; ++iy) {
            float y = -1.0f + 2.0f * ((float)iy + 0.5f) / (float)n;
            for (int ix = 0; ix < n; ++ix) {
                float x = -1.0f + 2.0f * ((float)ix + 0.5f) / (float)n;
                pts.push_back(center + Vec3{x, y, z} * half);
            }
        }
    }
}

float computePolyGradMax(const std::array<float, 10>& c, float half) {
    float gmax = 0.0f;
    for (int corner = 0; corner < 8; ++corner) {
        float x = (corner & 1) ? 1.0f : -1.0f;
        float y = (corner & 2) ? 1.0f : -1.0f;
        float z = (corner & 4) ? 1.0f : -1.0f;
        float gx = c[1] + 2.0f * c[4] * x + c[5] * y + c[6] * z;
        float gy = c[2] + c[5] * x + 2.0f * c[7] * y + c[8] * z;
        float gz = c[3] + c[6] * x + c[8] * y + 2.0f * c[9] * z;
        gmax = std::max(gmax, std::sqrt(gx * gx + gy * gy + gz * gz));
    }
    (void)half;
    return gmax;
}

float fitPolynomial(const std::vector<Vec3>& pts, const std::vector<float>& targets,
                    const Vec3& center, float half, std::array<float, 10>& outCoeffs,
                    float& maxErrOut, float& rmsErrOut) {
    double A[10][10] = {};
    double b[10] = {};
    int n = (int)pts.size();
    std::vector<Vec3> u(n);
    for (int k = 0; k < n; ++k) {
        Vec3 q = (pts[(size_t)k] - center) / std::max(half, 1e-8f);
        u[(size_t)k] = q;
        double bas[10] = {1.0, q.x, q.y, q.z, q.x * q.x, q.x * q.y, q.x * q.z, q.y * q.y, q.y * q.z, q.z * q.z};
        double y = (double)targets[(size_t)k] / std::max(half, 1e-8f);
        for (int i = 0; i < 10; ++i) {
            b[i] += bas[i] * y;
            for (int j = 0; j < 10; ++j) A[i][j] += bas[i] * bas[j];
        }
    }
    for (int i = 0; i < 10; ++i) A[i][i] += 1e-8 * std::max(1.0, (double)n);
    double sol[10] = {};
    if (!solve10(A, b, sol)) {
        outCoeffs.fill(0.0f);
        maxErrOut = 0.0f; rmsErrOut = 0.0f;
        for (int k = 0; k < n; ++k) {
            float e = std::fabs(targets[(size_t)k]);
            maxErrOut = std::max(maxErrOut, e);
            rmsErrOut += e * e;
        }
        rmsErrOut = std::sqrt(rmsErrOut / std::max(1, n));
        return false;
    }
    for (int i = 0; i < 10; ++i) outCoeffs[(size_t)i] = roundHalf((float)sol[i]);
    double sumSq = 0.0;
    float mx = 0.0f;
    for (int k = 0; k < n; ++k) {
        float pred = half * polyEval(outCoeffs, pts[(size_t)k], center, half);
        float e = pred - targets[(size_t)k];
        mx = std::max(mx, std::fabs(e));
        sumSq += (double)e * (double)e;
    }
    maxErrOut = mx;
    rmsErrOut = (float)std::sqrt(sumSq / std::max(1, n));
    return true;
}

float expressionLip(const Expression& expr) {
    float maxLip = 0.0f;
    for (const auto& inst : expr.insts) {
        if (inst.primDef >= expr.defs.size()) continue;
        const auto& def = expr.defs[(size_t)inst.primDef];
        float primLip = 1.0f;
        if (def.type == PrimType::Ellipsoid) primLip = 2.0f;
        else if (def.type == PrimType::Cone) primLip = 1.6f;
        float rowMax = 0.0f;
        for (int r = 0; r < 3; ++r) {
            float nn = std::sqrt(inst.invRot.m[r][0] * inst.invRot.m[r][0] +
                                 inst.invRot.m[r][1] * inst.invRot.m[r][1] +
                                 inst.invRot.m[r][2] * inst.invRot.m[r][2]);
            rowMax = std::max(rowMax, nn);
        }
        float lip = primLip * rowMax * std::fabs(inst.distScale);
        if (lip > 0.0f && std::isfinite(lip)) maxLip = std::max(maxLip, lip);
    }
    if (!(maxLip > 0.0f) || !std::isfinite(maxLip)) maxLip = 1.0f;
    return maxLip;
}

void decomposeInstance(const PrimitiveInstance& inst, Vec3& center, Quat& q, Vec3& scale, float foldParams[4]) {
    Mat3 invRot = inst.invRot;
    float s[3];
    Mat3 Rt;
    for (int i = 0; i < 3; ++i) {
        float len = std::sqrt(invRot.m[i][0] * invRot.m[i][0] + invRot.m[i][1] * invRot.m[i][1] + invRot.m[i][2] * invRot.m[i][2]);
        s[i] = 1.0f / std::max(len, 1e-6f);
        for (int j = 0; j < 3; ++j) Rt.m[i][j] = invRot.m[i][j] * s[i];
    }
    // Normalize rows to a proper rotation for quaternion conversion.
    for (int i = 0; i < 3; ++i) {
        float l = std::sqrt(Rt.m[i][0] * Rt.m[i][0] + Rt.m[i][1] * Rt.m[i][1] + Rt.m[i][2] * Rt.m[i][2]);
        if (l > 1e-8f) for (int j = 0; j < 3; ++j) Rt.m[i][j] /= l;
    }
    q = Quat::fromMat3(Rt);
    Mat3 invInv = invRot.inverse();
    Vec3 c = -(invInv * inst.invTrans);
    center = c;
    scale = Vec3{s[0], s[1], s[2]};
    for (int i = 0; i < 4; ++i) foldParams[i] = inst.foldParams[i];
}

void convertExpression(const Expression& expr, BuildState& st, int& startOut, int& countOut, int& primOut, int& dictOut) {
    startOut = (int)st.instrs.size();
    primOut = 0; dictOut = 0;
    for (const auto& op : expr.ops) {
        if (op.op == ExprOp::Prim) {
            if (op.arg >= expr.insts.size()) continue;
            const auto& inst = expr.insts[op.arg];
            if (inst.primDef >= expr.defs.size()) continue;
            const auto& def = expr.defs[(size_t)inst.primDef];
            Vec3 center; Quat q; Vec3 scale; float fp[4] = {0,0,0,0};
            decomposeInstance(inst, center, q, scale, fp);
            float foldP[4] = {inst.foldParams[0], inst.foldParams[1], inst.foldParams[2], inst.foldParams[3]};
            (void)fp;
            st.emitPrimitive((int)def.type, center, q, scale, def.p, inst.foldFlags, foldP);
            primOut++;
        } else {
            uint32_t opc = NeuralOpUnion;
            switch (op.op) {
                case ExprOp::Union: opc = NeuralOpUnion; break;
                case ExprOp::Intersect: opc = NeuralOpIntersect; break;
                case ExprOp::Subtract: opc = NeuralOpSubtract; break;
                case ExprOp::SmoothUnion: opc = NeuralOpSmoothUnion; break;
                case ExprOp::SmoothIntersect: opc = NeuralOpSmoothIntersect; break;
                case ExprOp::SmoothSubtract: opc = NeuralOpSmoothSubtract; break;
                default: opc = NeuralOpUnion; break;
            }
            st.emitOp(opc, op.k);
        }
    }
    countOut = (int)st.instrs.size() - startOut;
}

float evalNodeField(const std::vector<BuildNode>& nodes, const Expression& rootExpr, int nodeIdx, const Vec3& p) {
    int path[16];
    int n = 0;
    for (int cur = nodeIdx; cur >= 0 && n < 16; cur = nodes[(size_t)cur].parent) path[n++] = cur;
    float v = evalExpressionCpu(rootExpr, p);
    for (int k = n - 1; k >= 0; --k) {
        const auto& nd = nodes[(size_t)path[k]];
        if (nd.polyInstrIndex >= 0) {
            float pp = polyEval(nd.poly, p, nd.center, nd.half);
            v += pp * nd.half;
        }
    }
    return v;
}

bool buildBuiltInModel(CodecContext& ctx, CodecBuildOutput& out, std::string* err) {
    const CompressionConfig& cfg = *ctx.cfg;
    Vec3 rootCenter = (ctx.gridMin + ctx.gridMax) * 0.5f;
    float rootHalf = std::max((ctx.gridMax.x - ctx.gridMin.x) * 0.5f, 1e-3f);
    Expression rootExpr;
    if (ctx.expression && !ctx.expression->empty()) rootExpr = *ctx.expression;
    if (rootExpr.empty()) {
        // Bounding ellipsoid fallback from occupied reference grid cells.
        Vec3 bmin{1e9f,1e9f,1e9f}, bmax{-1e9f,-1e9f,-1e9f};
        bool found = false;
        if (ctx.grid && ctx.dim >= 2) {
            for (int z = 0; z < ctx.dim; ++z) for (int y = 0; y < ctx.dim; ++y) for (int x = 0; x < ctx.dim; ++x) {
                float v = ctx.sampleGridAt(x, y, z);
                if (v < 0.02f) {
                    Vec3 p{ctx.gridMin.x + (ctx.gridMax.x - ctx.gridMin.x) * (float)x / (float)(ctx.dim - 1),
                           ctx.gridMin.y + (ctx.gridMax.y - ctx.gridMin.y) * (float)y / (float)(ctx.dim - 1),
                           ctx.gridMin.z + (ctx.gridMax.z - ctx.gridMin.z) * (float)z / (float)(ctx.dim - 1)};
                    bmin = vmin(bmin, p); bmax = vmax(bmax, p); found = true;
                }
            }
        }
        Vec3 c = rootCenter, r{rootHalf * 0.55f, rootHalf * 0.48f, rootHalf * 0.58f};
        if (found) {
            c = (bmin + bmax) * 0.5f;
            Vec3 ext = (bmax - bmin) * 0.5f;
            r = Vec3{std::max(ext.x, 0.03f), std::max(ext.y, 0.03f), std::max(ext.z, 0.03f)};
        }
        PrimitiveDef def = makeEllipsoid(r.x, r.y, r.z);
        PrimitiveInstance inst = makeInstance(def, c, Mat3::identity(), Vec3{1,1,1});
        rootExpr.appendPrimitive(def, inst, ExprOp::Union, 0.0f);
    }

    BuildState st;
    st.quantBits = (cfg.neuralQuantBits == 32) ? 32 : 16;
    int rootInstrStart = 0, rootInstrCount = 0, rootPrim = 0, rootDict = 0;
    convertExpression(rootExpr, st, rootInstrStart, rootInstrCount, rootPrim, rootDict);

    BuildNode root;
    root.center = rootCenter; root.half = rootHalf; root.parent = -1; root.firstChild = -1; root.depth = 0;
    root.kind = 0; root.instrIndex = rootInstrStart; root.instrCount = rootInstrCount;
    root.flags = NodeLeaf; root.lip = expressionLip(rootExpr); root.primCount = rootPrim; root.dictRefCount = rootDict;
    root.explanation = 40; // ExplainNeuralBase

    // Fit a global residual polynomial and append [Poly, Add] to the root expression.
    std::vector<BuildNode> nodes;
    nodes.push_back(root);
    std::vector<Vec3> rootPts; std::vector<float> rootTargets;
    sampleNodePoints(rootCenter, rootHalf, 6, rootPts);
    rootTargets.resize(rootPts.size());
    for (size_t i = 0; i < rootPts.size(); ++i) {
        float ref = ctx.sampleGrid(rootPts[i]);
        rootTargets[i] = ref - evalExpressionCpu(rootExpr, rootPts[i]);
    }
    std::array<float, 10> rootPoly{};
    float rootMax = 0.0f, rootRms = 0.0f;
    fitPolynomial(rootPts, rootTargets, rootCenter, rootHalf, rootPoly, rootMax, rootRms);
    nodes[0].poly = rootPoly;
    nodes[0].polyInstrIndex = st.emitPoly(rootPoly);
    st.emitOp(NeuralOpAdd, 0.0f);
    nodes[0].instrCount = (int)st.instrs.size() - rootInstrStart;
    nodes[0].empErr = rootMax; nodes[0].rmsErr = rootRms;
    nodes[0].lip = std::max(nodes[0].lip, 1.0f + computePolyGradMax(rootPoly, rootHalf));

    int maxNodes = std::clamp(cfg.neuralMaxNodes, 10, kNeuralMaxNodes);
    int maxDepth = std::clamp(cfg.neuralMaxDepth, 0, kNeuralMaxDepth);
    float target = std::clamp(cfg.neuralErrorTarget, 1e-4f, 0.25f);
    double tStart = nowSeconds();
    double timeBudget = cfg.neuralTimeBudgetSec > 0.2 ? cfg.neuralTimeBudgetSec : 30.0;

    struct QItem { float err; int idx; bool operator<(const QItem& o) const { return err < o.err; } };
    std::priority_queue<QItem> pq;
    if (nodes[0].empErr > target && maxDepth > 0) pq.push({nodes[0].empErr, 0});
    bool timeStopped = false, nodeStopped = false;
    while (!pq.empty()) {
        if (nodes.size() + 8 > (size_t)maxNodes) { nodeStopped = true; break; }
        if (nowSeconds() - tStart > timeBudget) { timeStopped = true; break; }
        QItem it = pq.top(); pq.pop();
        int pi = it.idx;
        if (nodes[(size_t)pi].firstChild >= 0) continue;
        auto& parent = nodes[(size_t)pi];
        if (parent.depth >= maxDepth) { parent.depthLimited = true; continue; }
        if (parent.empErr <= target) continue;
        int firstChild = (int)nodes.size();
        Vec3 pc = parent.center; float ph = parent.half;
        int parentDepth = parent.depth; float parentLip = parent.lip;
        parent.firstChild = firstChild;
        parent.flags &= ~NodeLeaf;
        parent.explanation = 44; // ExplainNeuralSubdivided
        for (int oct = 0; oct < 8; ++oct) {
            BuildNode ch;
            Vec3 sgn{(oct & 1) ? 1.0f : -1.0f, (oct & 2) ? 1.0f : -1.0f, (oct & 4) ? 1.0f : -1.0f};
            ch.center = pc + sgn * (ph * 0.5f);
            ch.half = ph * 0.5f;
            ch.parent = pi;
            ch.depth = parentDepth + 1;
            ch.kind = 2;
            ch.flags = NodeLeaf | NodeHasResidual;
            ch.primCount = 0; ch.dictRefCount = 0;
            ch.explanation = 43; // ExplainNeuralResidual
            // Sample reference residual relative to the parent absolute field.
            std::vector<Vec3> pts; sampleNodePoints(ch.center, ch.half, 4, pts);
            std::vector<float> targets(pts.size());
            for (size_t k = 0; k < pts.size(); ++k) {
                float parentField = evalNodeField(nodes, rootExpr, pi, pts[k]);
                targets[k] = ctx.sampleGrid(pts[k]) - parentField;
            }
            float cm = 0.0f, cr = 0.0f;
            fitPolynomial(pts, targets, ch.center, ch.half, ch.poly, cm, cr);
            ch.empErr = cm; ch.rmsErr = cr;
            float polyLip = computePolyGradMax(ch.poly, ch.half);
            ch.lip = std::max(parentLip + polyLip, 1.0f);
            ch.polyInstrIndex = st.emitPoly(ch.poly);
            ch.instrIndex = ch.polyInstrIndex;
            ch.instrCount = 1;
            nodes.push_back(ch);
            int ci = (int)nodes.size() - 1;
            if (cm > target && ch.depth < maxDepth) pq.push({cm, ci});
            else if (cm > target && ch.depth >= maxDepth) nodes[(size_t)ci].depthLimited = true;
        }
    }
    if (nodeStopped || timeStopped) {
        for (auto& nd : nodes) {
            if (nd.firstChild < 0 && nd.empErr > target && nd.depth >= maxDepth) nd.depthLimited = true;
        }
    }

    int actualDepth = 0;
    for (const auto& nd : nodes) actualDepth = std::max(actualDepth, nd.depth);
    int maxLods = std::clamp(cfg.neuralMaxLods, 1, kMaxLods);
    if (maxLods > actualDepth + 1) maxLods = actualDepth + 1;
    if (maxLods < 1) maxLods = 1;
    std::vector<int> lodDepth;
    if (maxLods == 1) lodDepth = {0};
    else {
        lodDepth.resize(maxLods);
        lodDepth[0] = 0;
        for (int l = 1; l < maxLods; ++l) {
            int d;
            if (l == maxLods - 1) d = actualDepth;
            else {
                d = (int)std::llround((double)l * actualDepth / (double)(maxLods - 1));
                int maxAllowed = actualDepth - (maxLods - 1 - l);
                d = std::clamp(d, lodDepth[l - 1] + 1, std::max(lodDepth[l - 1] + 1, maxAllowed));
            }
            lodDepth[l] = std::min(d, actualDepth);
        }
    }

    // LOD availability and bounds.
    int N = (int)nodes.size();
    for (auto& nd : nodes) {
        nd.flags |= NodeLeaf;
        if (nd.firstChild >= 0) nd.flags &= ~NodeLeaf;
        int maxAvail = maxLods - 1;
        for (int l = 0; l < maxLods; ++l) if (lodDepth[l] >= nd.depth) { maxAvail = l; break; }
        nd.budgetLimited = (nodeStopped || timeStopped) && nd.empErr > target;
    }
    std::vector<int> maxAvail(N, maxLods - 1);
    for (int i = N - 1; i >= 0; --i) {
        const auto& nd = nodes[(size_t)i];
        if (nd.firstChild < 0) {
            int mv = maxLods - 1;
            for (int l = 0; l < maxLods; ++l) if (lodDepth[l] >= nd.depth) { mv = l; break; }
            maxAvail[i] = mv;
        } else {
            int mv = 0;
            for (int k = 0; k < 8 && nd.firstChild + k < N; ++k) mv = std::max(mv, maxAvail[nd.firstChild + k]);
            maxAvail[i] = mv;
        }
    }

    // Estimate storage/eval cost per node and pack FLDD words.
    int D = (int)st.dicts.size();
    int I = (int)st.instrs.size();
    int descBase = 16, instrBase = descBase + kNeuralDescWords * N;
    int dictBase = instrBase + 4 * I;
    int poolBase = dictBase + kNeuralDictWords * D;
    std::vector<uint32_t> poolWords;
    if (st.quantBits == 16) {
        poolWords.reserve((st.params.size() + 1) / 2);
        for (size_t i = 0; i < st.params.size(); i += 2) {
            uint16_t lo = encodeHalfBits(st.params[i]);
            uint16_t hi = (i + 1 < st.params.size()) ? encodeHalfBits(st.params[i + 1]) : 0;
            poolWords.push_back((uint32_t)lo | ((uint32_t)hi << 16));
        }
    } else {
        poolWords.reserve(st.params.size());
        for (float f : st.params) poolWords.push_back(fbits(f));
    }
    std::vector<uint32_t> w((size_t)poolBase + poolWords.size(), 0u);
    w[0] = 14u; w[1] = (uint32_t)descBase; w[2] = (uint32_t)instrBase; w[3] = (uint32_t)N;
    w[4] = (uint32_t)dictBase; w[5] = (uint32_t)st.quantBits; w[6] = 0u; w[7] = (uint32_t)actualDepth;
    w[8] = (uint32_t)D; w[9] = (uint32_t)I; w[10] = (uint32_t)maxLods; w[11] = (uint32_t)poolBase;
    w[12] = (uint32_t)poolWords.size(); w[13] = 1u; w[14] = fbits(cfg.neuralBlendDelta > 0.001f ? cfg.neuralBlendDelta : 0.04f);
    w[15] = (D > 0 ? 1u : 0u) | ((st.quantBits == 32) ? 2u : 0u);

    // Build OCTREE node array and per-LOD bounds.
    OctreeData tree;
    tree.maxLods = maxLods; tree.lodDepth = lodDepth;
    tree.nodes.resize(N);
    tree.leafCount = 0;
    tree.allocateBounds();
    for (int i = 0; i < N; ++i) {
        const auto& nd = nodes[(size_t)i];
        OctreeNode& on = tree.nodes[(size_t)i];
        on.center = nd.center; on.half = nd.half; on.parent = nd.parent; on.firstChild = nd.firstChild;
        on.depth = nd.depth; on.flags = nd.flags; on.residualIndex = -1;
        on.maxAvailableLod = maxAvail[i]; on.primitiveCount = nd.primCount;
        on.explanation = nd.explanation;
        on.fitErrorBefore = nd.empErr; on.fitErrorAfter = nd.empErr;
        on.surfaceProximity = std::max(0.0f, 1.0f - nd.empErr / std::max(target * 4.0f, 1e-4f));
        // Classify cells as near-surface when any of their 8 octant centres is close to the
        // reference zero level set; the runtime LOD/transition selftest and validation report
        // use this flag to distinguish near-surface from far-field leaves.
        bool nearSurf = false;
        for (int corner = 0; corner < 8 && !nearSurf; ++corner) {
            Vec3 sgn{(corner & 1) ? 1.0f : -1.0f, (corner & 2) ? 1.0f : -1.0f, (corner & 4) ? 1.0f : -1.0f};
            Vec3 q = nd.center + sgn * (nd.half * 0.55f);
            if (std::fabs(ctx.sampleGrid(q)) <= std::max(nd.half * 1.15f, 0.02f)) nearSurf = true;
        }
        if (nd.depth == 0) nearSurf = true;
        if (nearSurf) on.flags |= NodeNearSurf;
        if (nd.firstChild < 0) tree.leafCount++;
        int localPrims = nd.kind == 2 ? 0 : nd.primCount;
        int localDict = nd.kind == 2 ? 0 : nd.dictRefCount;
        // Effective local error for LOD bounds.
        float ancErr = nd.empErr, ancRms = nd.rmsErr;
        std::vector<int> path;
        for (int cur = i; cur >= 0; cur = nodes[(size_t)cur].parent) path.push_back(cur);
        for (int l = 0; l < maxLods; ++l) {
            int cutoff = lodDepth[l];
            int activeIdx = 0;
            for (int k = (int)path.size() - 1; k >= 0; --k) {
                if (nodes[(size_t)path[(size_t)k]].depth <= cutoff) activeIdx = path[(size_t)k];
                else break;
            }
            const auto& an = nodes[(size_t)activeIdx];
            float b = std::max(std::max(an.empErr, an.rmsErr) * 1.35f + 8e-5f, an.rmsErr * 1.2f + 5e-5f);
            b = std::max(b, 1e-4f);
            float r = std::max(an.rmsErr, 1e-4f);
            on.errorBound[l] = b; on.rmsError[l] = r;
            tree.errorBounds[(size_t)i * maxLods + l] = b;
            tree.rmsErrors[(size_t)i * maxLods + l] = r;
        }
        // Descriptor write.
        float instrCost = (float)nd.instrCount * 0.8f + (float)nd.primCount * 1.4f + (nd.kind == 2 ? 1.5f : 0.0f);
        if (instrCost < 1.0f) instrCost = 1.0f;
        float storage = (float)(kNeuralDescWords * 4) + (float)(nd.instrCount * 16);
        // Count local parameter slots for this node's instruction range.
        int localParamSlots = 0;
        if (nd.instrIndex >= 0 && nd.instrCount > 0) {
            for (int k = 0; k < nd.instrCount && nd.instrIndex + k < I; ++k) {
                uint32_t op = st.instrs[(size_t)(nd.instrIndex + k)].w0 & 0xFFu;
                if (op == NeuralOpPrimitive) localParamSlots += 24;
                else if (op == NeuralOpDictionaryRef) localParamSlots += 16;
                else if (op == NeuralOpPolynomial) localParamSlots += 10;
            }
        }
        storage += (float)((localParamSlots * (st.quantBits == 16 ? 1 : 2) + 3) / 4 * 4);
        on.memoryBytes = storage; on.evalCost = instrCost;
        on.primitiveCount = localPrims;
        on.gradientMagMean = nd.lip; on.gradientMagMax = nd.lip;
        on.waveletDetail = (float)(nd.kind == 2 ? 1 : 0);
        on.curvatureMean = 0.0f; on.curvatureMax = 0.0f;

        size_t db = (size_t)descBase + (size_t)i * kNeuralDescWords;
        uint32_t flags = 0;
        if (nd.firstChild < 0) flags |= 1u;
        if (nd.firstChild >= 0) flags |= 2u;
        if (nd.depthLimited) flags |= 4u;
        if (nd.budgetLimited) flags |= 8u;
        w[db + 0] = (uint32_t)(nd.kind & 0xFF) | (flags << 8u);
        w[db + 1] = (uint32_t)(instrBase + nd.instrIndex * 4);
        w[db + 2] = (uint32_t)nd.instrCount;
        w[db + 3] = fbits(nd.lip);
        w[db + 4] = fbits(nd.empErr);
        w[db + 5] = fbits(on.errorBound[maxLods - 1]);
        w[db + 6] = fbits(instrCost);
        w[db + 7] = (uint32_t)localPrims;
        w[db + 8] = (uint32_t)localDict;
        w[db + 9] = (uint32_t)(0u | (1u << 8u) | ((nd.empErr > target ? 5u : 0u) << 16u)); // candidate=0, pareto=1, decision code
        w[db + 10] = fbits(storage);
        w[db + 11] = 0u;
    }
    // Instructions.
    for (int i = 0; i < I; ++i) {
        const auto& in = st.instrs[(size_t)i];
        size_t b = (size_t)instrBase + (size_t)i * 4;
        w[b + 0] = in.w0; w[b + 1] = in.w1; w[b + 2] = in.w2; w[b + 3] = in.w3;
    }
    // Dictionary entries.
    for (int d = 0; d < D; ++d) {
        const auto& de = st.dicts[(size_t)d];
        size_t b = (size_t)dictBase + (size_t)d * kNeuralDictWords;
        w[b + 0] = (uint32_t)(de.kind & 0xFF) | (de.flags << 8u) | ((uint32_t)(de.version & 0xFFFF) << 16u);
        w[b + 1] = (uint32_t)(instrBase + de.instrIndex * 4);
        w[b + 2] = (uint32_t)de.instrCount;
        w[b + 3] = fbits(de.radius);
        w[b + 4] = fbits(de.error);
        w[b + 5] = fbits(de.lip);
        w[b + 6] = (uint32_t)(de.usage & 0xFFFF) | ((uint32_t)(de.complexity & 0xFFFF) << 16);
        w[b + 7] = 0u;
    }
    for (size_t i = 0; i < poolWords.size(); ++i) w[(size_t)poolBase + i] = poolWords[i];

    AlgorithmData alg;
    CompressionAlgorithm builtAlg = cfg.algorithm == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic
        ? CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic : (cfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic
        ? CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic : (cfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryLodMimic
        ? CompressionAlgorithm::NeuralEvolutionaryLodMimic : (cfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitzInterp
        ? CompressionAlgorithm::NeuralLodMimicLipschitzInterp : (cfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitz
        ? CompressionAlgorithm::NeuralLodMimicLipschitz : (cfg.algorithm == CompressionAlgorithm::NeuralLodMimicNormal
        ? CompressionAlgorithm::NeuralLodMimicNormal : (cfg.algorithm == CompressionAlgorithm::NeuralLodMimic
        ? CompressionAlgorithm::NeuralLodMimic : CompressionAlgorithm::NeuralEvolutionary))))));
    alg.algorithm = builtAlg;
    alg.evaluatorType = 14;
    alg.gridDim = ctx.dim; alg.gridMin = ctx.gridMin; alg.gridMax = ctx.gridMax;
    alg.gpuWords = w; alg.diskWords = w;
    alg.storedFieldBytes = (uint64_t)w.size() * 4;
    alg.runtimeFieldBytes = alg.storedFieldBytes;

    CodecMetadata cm;
    cm.present = true; cm.registryVersion = codecRegistryVersion();
    cm.evaluatorType = 14; cm.codecName = algorithmName(builtAlg);
    cm.diskBytes = alg.storedFieldBytes; cm.runtimeBytes = alg.runtimeFieldBytes;
    cm.descriptorBytes = (uint64_t)N * kNeuralDescWords * 4;
    cm.payloadBytes = (uint64_t)(4 * I + kNeuralDictWords * D + poolWords.size()) * 4;
    cm.poolWords = poolWords.size(); cm.blockCount = N;
    cm.quantBits = st.quantBits; cm.blockSize = 1; cm.maxLods = maxLods; cm.layerCount = maxLods;
    cm.runtimeMode = "direct-analytical-hierarchical";
    cm.transform = builtAlg == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic ? "neural-evolutionary-skeleton-lod-mimic-hierarchy" : (builtAlg == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic ? "neural-evolutionary-mixed-lod-mimic-hierarchy" : (builtAlg == CompressionAlgorithm::NeuralEvolutionaryLodMimic ? "neural-evolutionary-lod-mimic-hierarchy" : (builtAlg == CompressionAlgorithm::NeuralLodMimicLipschitzInterp ? "neural-lod-mimic-lipschitz-interp-hierarchy" : (builtAlg == CompressionAlgorithm::NeuralLodMimicLipschitz ? "neural-lod-mimic-lipschitz-hierarchy" : (builtAlg == CompressionAlgorithm::NeuralLodMimicNormal ? "neural-lod-mimic-normal-hierarchy" : (builtAlg == CompressionAlgorithm::NeuralLodMimic ? "neural-lod-mimic-hierarchy" : "hierarchical-expression-tree"))))));
    cm.wavelet = "none"; cm.textureFormat = "none"; cm.boundaryMode = "embedded-analysis";
    fillStatsFromWords(w, cm);
    cm.neuralMaxDepth = actualDepth;
    cm.neuralExpressionTrees = N;
    cm.neuralResidualNodes = std::max(0, N - 1);
    cm.neuralCandidateCount = 0;
    cm.neuralParetoCount = 1;
    cm.neuralGenerationCount = 0;
    cm.neuralPopulationSize = 1;
    cm.neuralTrainingTimeSec = 0.0;
    float emax = 0.0f; for (const auto& nd : nodes) emax = std::max(emax, nd.empErr);
    cm.neuralErrorMapMax = emax;
    cm.neuralGuidanceDelta = 0.0f;
    cm.neuralModelSource = 0;
    cm.neuralSelection = cfg.neuralParetoSelection;
    cm.neuralModelFormat = "builtin-type14";
    cm.neuralCoordinateSystem = "normalized-y-up";

    out.tree = std::move(tree); out.alg = std::move(alg); out.codec = std::move(cm);
    out.maxDepthReached = actualDepth;
    out.log.push_back(fmt("Neural evolutionary built-in hierarchy: %d nodes (%d leaves, %d subdivided), depth %d, %d instructions, %d primitives, %d dictionary entries, %d LODs, %d-bit params, max empirical residual %.5f, search %.3fs%s",
                          N, out.tree.leafCount, N - out.tree.leafCount, actualDepth, I, cm.neuralPrimitives, D, maxLods, st.quantBits,
                          emax, nowSeconds() - tStart, nodeStopped || timeStopped ? " (budget-limited)" : ""));
    return true;
}

} // namespace

bool loadNeuralModelPackage(const std::string& path, NeuralModelPackage& out, std::string* errOut) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { if (errOut) *errOut = "cannot open neural model: " + path; return false; }
    size_t sz = (size_t)f.tellg();
    if (sz < 96) { if (errOut) *errOut = "neural model too small"; return false; }
    std::vector<uint8_t> buf(sz);
    f.seekg(0); f.read((char*)buf.data(), (std::streamsize)sz);
    BinReader r{buf.data(), buf.size(), 0};
    return readNeuralHeader(r, out, errOut);
}

std::string resolveNeuralModelPath(const std::string& path, const std::string& paretoSelection) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (path.empty()) return path;
    fs::path p(path);
    if (!fs::exists(p, ec)) return path;
    if (fs::is_regular_file(p, ec)) return p.string();
    if (!fs::is_directory(p, ec)) return path;
    auto tryFile = [&](const fs::path& cand) -> std::string {
        return fs::exists(cand, ec) && fs::is_regular_file(cand, ec) ? cand.string() : std::string();
    };
    if (!paretoSelection.empty()) {
        std::string s = tryFile(p / "pareto" / (paretoSelection + ".nevs"));
        if (!s.empty()) return s;
        s = tryFile(p / (paretoSelection + ".nevs"));
        if (!s.empty()) return s;
    }
    std::string s = tryFile(p / "model.nevs");
    if (!s.empty()) return s;
    s = tryFile(p / "model.json");
    if (!s.empty()) return s;
    return path;
}

bool printNeuralModelInspection(const std::string& path, std::string* errOut) {
    NeuralModelPackage pkg;
    if (!loadNeuralModelPackage(path, pkg, errOut)) return false;
    const auto& w = pkg.flddWords;
    int N = (int)pkg.nodes.size();
    int descBase = (int)w[1], instrBase = (int)w[2], dictBase = (int)w[4];
    int I = (int)w[9], D = (int)w[8];
    int leaves = 0, subdiv = 0, prims = 0, drefs = 0;
    for (int i = 0; i < N && descBase + i * kNeuralDescWords + 2 < (int)w.size(); ++i) {
        uint32_t fl = (w[(size_t)descBase + (size_t)i * kNeuralDescWords] >> 8u) & 0xFFu;
        if (fl & 1u) leaves++;
        if (fl & 2u) subdiv++;
    }
    for (int i = 0; i < I && instrBase + i * 4 < (int)w.size(); ++i) {
        uint32_t op = w[(size_t)instrBase + (size_t)i * 4] & 0xFFu;
        if (op == NeuralOpPrimitive) prims++;
        if (op == NeuralOpDictionaryRef || op == NeuralOpPolynomialTemplate) drefs++;
    }
    printf("Neural evolutionary model: %s (NEVS v%u)\n", path.c_str(), pkg.version);
    printf("  nodes=%d leaves=%d subdivided=%d maxDepth=%d maxLods=%d\n", N, leaves, subdiv, pkg.maxDepth, pkg.maxLods);
    printf("  instructions=%d primitives=%d dictionaryEntries=%d dictionaryRefs=%d quantBits=%d FLDD words=%zu\n",
           I, prims, D, drefs, (int)w[5], w.size());
    printf("  blendDelta=%.4f domain=[%.3f,%.3f,%.3f]..[%.3f,%.3f,%.3f] LOD depths:", pkg.blendDelta,
           pkg.rootMin.x, pkg.rootMin.y, pkg.rootMin.z, pkg.rootMax.x, pkg.rootMax.y, pkg.rootMax.z);
    for (int l = 0; l < pkg.maxLods; ++l) printf(" %d", l < (int)pkg.lodDepth.size() ? pkg.lodDepth[l] : 0);
    printf("\n");
    double gen = jsonNumber(pkg.metadataJson, "generations_completed", 0);
    double pop = jsonNumber(pkg.metadataJson, "population_size", 0);
    double cand = jsonNumber(pkg.metadataJson, "candidate_count", 0);
    double pareto = jsonNumber(pkg.metadataJson, "pareto_count", 0);
    double tt = jsonNumber(pkg.metadataJson, "training_time_sec", 0);
    double gd = jsonNumber(pkg.metadataJson, "neural_guidance_delta", 0);
    double em = jsonNumber(pkg.metadataJson, "error_map_max", 0);
    printf("  training metadata: generations=%.0f population=%.0f candidates=%.0f pareto=%.0f neuralGuidanceDelta=%.5f errorMapMax=%.5f trainingTime=%.3fs selection=%s\n",
           gen, pop, cand, pareto, gd, em, tt, jsonString(pkg.metadataJson, "selection", "balanced").c_str());
    if (!pkg.metadataJson.empty()) printf("  JSON metadata: %.600s%s\n", pkg.metadataJson.c_str(), pkg.metadataJson.size() > 600 ? "..." : "");
    (void)dictBase;
    return true;
}

bool validateNeuralEvolutionaryConfig(const CompressionConfig& cfg, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    if (cfg.neuralMaxDepth < 0 || cfg.neuralMaxDepth > kNeuralMaxDepth) return fail("neural max depth must be 0..8");
    if (cfg.neuralMaxNodes < 1 || cfg.neuralMaxNodes > kNeuralMaxNodes) return fail("neural max nodes out of supported range");
    if (cfg.neuralMaxLods < 1 || cfg.neuralMaxLods > kMaxLods) return fail("neural max LODs out of supported range");
    if (!(cfg.neuralQuantBits == 16 || cfg.neuralQuantBits == 32)) return fail("neural quant bits must be 16 or 32");
    if (!(cfg.neuralErrorTarget > 0.0f) || cfg.neuralErrorTarget > 0.5f) return fail("neural error target out of range");
    if (cfg.neuralMaxDictionary < 0 || cfg.neuralMaxDictionary > kNeuralMaxDict) return fail("neural dictionary size out of range");
    return true;
}

bool buildNeuralEvolutionaryAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err) {
    if (!ctx.cfg) { if (err) *err = "neural codec requires compression config"; return false; }
    const CompressionConfig& cfg = *ctx.cfg;
    if (!validateNeuralEvolutionaryConfig(cfg, err)) return false;
    if (!cfg.neuralModelPath.empty()) {
        std::string resolved = resolveNeuralModelPath(cfg.neuralModelPath, cfg.neuralParetoSelection);
        NeuralModelPackage pkg;
        std::string perr;
        if (!loadNeuralModelPackage(resolved, pkg, &perr)) { if (err) *err = perr; return false; }
        // Domain consistency check against the reference grid.
        float tol = 2e-3f;
        if (std::fabs(pkg.rootMin.x - ctx.gridMin.x) > tol || std::fabs(pkg.rootMin.y - ctx.gridMin.y) > tol ||
            std::fabs(pkg.rootMin.z - ctx.gridMin.z) > tol || std::fabs(pkg.rootMax.x - ctx.gridMax.x) > tol ||
            std::fabs(pkg.rootMax.y - ctx.gridMax.y) > tol || std::fabs(pkg.rootMax.z - ctx.gridMax.z) > tol) {
            if (err) *err = fmt("neural model domain [%.3f..%.3f] does not match reference grid domain [%.3f..%.3f]",
                                pkg.rootMin.x, pkg.rootMax.x, ctx.gridMin.x, ctx.gridMax.x);
            return false;
        }
        OctreeData tree;
        tree.maxLods = pkg.maxLods;
        tree.lodDepth = pkg.lodDepth;
        if ((int)tree.lodDepth.size() < pkg.maxLods) tree.lodDepth.resize(pkg.maxLods, pkg.maxDepth);
        tree.nodes.resize(pkg.nodes.size());
        tree.leafCount = 0;
        tree.allocateBounds();
        for (size_t i = 0; i < pkg.nodes.size(); ++i) {
            const auto& nr = pkg.nodes[i];
            OctreeNode& on = tree.nodes[i];
            on.center = nr.center; on.half = nr.half; on.parent = nr.parent; on.firstChild = nr.firstChild;
            on.depth = nr.depth; on.flags = nr.flags; on.residualIndex = -1;
            on.maxAvailableLod = nr.maxAvailableLod; on.primitiveCount = nr.primitiveCount;
            on.explanation = nr.explanation;
            on.memoryBytes = 56.0f + (float)nr.errorBounds.size() * 8.0f;
            on.evalCost = nr.evalCost;
            on.fitErrorBefore = nr.empiricalError; on.fitErrorAfter = nr.empiricalError;
            if (nr.firstChild < 0) tree.leafCount++;
            for (int l = 0; l < pkg.maxLods; ++l) {
                float b = l < (int)nr.errorBounds.size() ? nr.errorBounds[l] : nr.empiricalError;
                float r = l < (int)nr.rmsErrors.size() ? nr.rmsErrors[l] : nr.empiricalError * 0.5f;
                on.errorBound[l] = b; on.rmsError[l] = r;
                tree.errorBounds[i * (size_t)pkg.maxLods + (size_t)l] = b;
                tree.rmsErrors[i * (size_t)pkg.maxLods + (size_t)l] = r;
            }
        }
        bool isEvolvedSkeletonNlm = cfg.algorithm == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic;
        bool isEvolvedMixedNlm = cfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic || isEvolvedSkeletonNlm;
        bool isEvolvedNlm = cfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryLodMimic || isEvolvedMixedNlm;
        bool isLodInterp = cfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitzInterp || isEvolvedNlm;
        bool isLodLipschitz = cfg.algorithm == CompressionAlgorithm::NeuralLodMimicLipschitz || isLodInterp;
        bool isLodNormal = cfg.algorithm == CompressionAlgorithm::NeuralLodMimicNormal || isLodLipschitz;
        bool isLodMimic = cfg.algorithm == CompressionAlgorithm::NeuralLodMimic || isLodNormal;
        CompressionAlgorithm builtAlg = isEvolvedSkeletonNlm ? CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic : (isEvolvedMixedNlm ? CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic : (cfg.algorithm == CompressionAlgorithm::NeuralEvolutionaryLodMimic ? CompressionAlgorithm::NeuralEvolutionaryLodMimic : (isLodInterp ? CompressionAlgorithm::NeuralLodMimicLipschitzInterp : (isLodLipschitz ? CompressionAlgorithm::NeuralLodMimicLipschitz : (cfg.algorithm == CompressionAlgorithm::NeuralLodMimicNormal ? CompressionAlgorithm::NeuralLodMimicNormal : (isLodMimic ? CompressionAlgorithm::NeuralLodMimic : CompressionAlgorithm::NeuralEvolutionary))))));
        AlgorithmData alg;
        alg.algorithm = builtAlg;
        alg.evaluatorType = 14;
        alg.gridDim = ctx.dim; alg.gridMin = ctx.gridMin; alg.gridMax = ctx.gridMax;
        alg.gpuWords = pkg.flddWords;
        alg.diskWords = pkg.flddWords;
        alg.storedFieldBytes = (uint64_t)pkg.flddWords.size() * 4;
        alg.runtimeFieldBytes = alg.storedFieldBytes;
        CodecMetadata cm;
        cm.present = true; cm.registryVersion = codecRegistryVersion();
        cm.evaluatorType = 14; cm.codecName = algorithmName(builtAlg);
        cm.diskBytes = alg.storedFieldBytes; cm.runtimeBytes = alg.runtimeFieldBytes;
        int N = (int)pkg.nodes.size();
        int I = (int)pkg.flddWords[9], D = (int)pkg.flddWords[8], qbits = (int)pkg.flddWords[5];
        cm.descriptorBytes = (uint64_t)N * kNeuralDescWords * 4;
        cm.poolWords = pkg.flddWords.size() > 12 ? pkg.flddWords[12] : 0;
        cm.payloadBytes = (uint64_t)pkg.flddWords.size() * 4 > cm.descriptorBytes ? (uint64_t)pkg.flddWords.size() * 4 - cm.descriptorBytes : 0;
        cm.blockCount = N; cm.quantBits = qbits; cm.blockSize = 1; cm.maxLods = pkg.maxLods; cm.layerCount = pkg.maxLods;
        cm.runtimeMode = "direct-analytical-hierarchical";
        cm.transform = isEvolvedSkeletonNlm ? "imported-neural-evolutionary-skeleton-lod-mimic" : (isEvolvedMixedNlm ? "imported-neural-evolutionary-mixed-lod-mimic" : (isEvolvedNlm ? "imported-neural-evolutionary-lod-mimic" : (isLodInterp ? "imported-neural-lod-mimic-lipschitz-interp" : (isLodLipschitz ? "imported-neural-lod-mimic-lipschitz" : (isLodNormal ? "imported-neural-lod-mimic-normal" : (isLodMimic ? "imported-neural-lod-mimic" : "imported-neural-evolutionary"))))));
        cm.boundaryMode = "trainer-exported";
        fillStatsFromWords(pkg.flddWords, cm);
        cm.neuralMaxDepth = pkg.maxDepth;
        cm.neuralCandidateCount = (int)std::llround(jsonNumber(pkg.metadataJson, "candidate_count", 0));
        cm.neuralParetoCount = (int)std::llround(jsonNumber(pkg.metadataJson, "pareto_count", 1));
        cm.neuralGenerationCount = (int)std::llround(jsonNumber(pkg.metadataJson, "generations_completed", 0));
        cm.neuralPopulationSize = (int)std::llround(jsonNumber(pkg.metadataJson, "population_size", 0));
        cm.neuralTrainingTimeSec = jsonNumber(pkg.metadataJson, "training_time_sec", 0.0);
        cm.neuralGuidanceDelta = (float)jsonNumber(pkg.metadataJson, "neural_guidance_delta", 0.0);
        cm.neuralErrorMapMax = (float)jsonNumber(pkg.metadataJson, "error_map_max", 0.0);
        cm.neuralModelSource = 1;
        cm.neuralSelection = jsonString(pkg.metadataJson, "selection", cfg.neuralParetoSelection);
        cm.neuralModelFormat = "nevs-v1";
        cm.neuralCoordinateSystem = jsonString(pkg.metadataJson, "coordinate_system", "normalized-y-up");
        (void)I; (void)D;

        // Validate before returning the build output.
        CompressedAsset tmp;
        tmp.alg = alg; tmp.octree = tree; tmp.maxLods = pkg.maxLods;
        std::string verr;
        if (!validateNeuralEvolutionaryPayload(tmp, &verr)) { if (err) *err = verr; return false; }

        out.tree = std::move(tree); out.alg = std::move(alg);
        out.codec = std::move(cm);
        out.maxDepthReached = pkg.maxDepth;
        out.log.push_back(fmt("%s imported model %s (NEVS v%u): %d nodes, %d instructions, %d primitives, %d dictionary entries, %d LODs, quant %d-bit, source=%s, selection=%s, generation=%d, pareto=%d",
                              isEvolvedSkeletonNlm ? "Neural evolutionary + rabbit-skeleton NLM" : (isEvolvedMixedNlm ? "Neural evolutionary + mixed-shape NLM" : (isEvolvedNlm ? "Neural evolutionary + NLM" : (isLodInterp ? "Neural LOD mimic + normal + Lipschitz + interp" : (isLodLipschitz ? "Neural LOD mimic + normal + Lipschitz" : (isLodNormal ? "Neural LOD mimic + normal" : (isLodMimic ? "Neural LOD mimic" : "Neural evolutionary")))))),
                              resolved.c_str(), pkg.version, N, I, out.codec.neuralPrimitives, D, pkg.maxLods, qbits,
                              "trainer", out.codec.neuralSelection.c_str(), out.codec.neuralGenerationCount, out.codec.neuralParetoCount));
        return true;
    }
    return buildBuiltInModel(ctx, out, err);
}

namespace {

bool validateInstructionRange(const std::vector<uint32_t>& w, int startWord, int instrCount, int maxInstr,
                              int dictCount, int quantBits, int poolBase, int paramSlots,
                              int* primCount, int* dictRefCount, std::string& why, bool allowDict) {
    if (instrCount < 1 || instrCount > maxInstr) { why = "invalid expression instruction count"; return false; }
    if (startWord < 16 || (size_t)startWord + (size_t)instrCount * 4 > w.size()) { why = "instruction range out of bounds"; return false; }
    int sp = 0;
    int prims = 0, drefs = 0;
    for (int i = 0; i < instrCount; ++i) {
        size_t b = (size_t)startWord + (size_t)i * 4;
        uint32_t op = w[b] & 0xFFu;
        if (op == NeuralOpPrimitive) {
            int primType = (int)w[b + 2];
            int off = (int)w[b + 1];
            if (primType < 0 || primType > 8) { why = "invalid primitive type"; return false; }
            if (off < 0 || off + 24 > paramSlots) { why = "primitive parameter pool range out of bounds"; return false; }
            prims++;
            if (sp >= kNeuralMaxStack) { why = "expression stack overflow"; return false; }
            sp++;
        } else if (op == NeuralOpDictionaryRef) {
            int dictIdx = (int)w[b + 2];
            int off = (int)w[b + 1];
            if (!allowDict) { why = "nested dictionary reference inside dictionary entry"; return false; }
            if (dictIdx < 0 || dictIdx >= dictCount) { why = "dictionary index out of range"; return false; }
            if (off < 0 || off + 16 > paramSlots) { why = "dictionary reference parameter range out of bounds"; return false; }
            drefs++;
            if (sp >= kNeuralMaxStack) { why = "expression stack overflow"; return false; }
            sp++;
        } else if (op == NeuralOpPolynomial) {
            int count = (int)w[b + 2];
            int off = (int)w[b + 1];
            if (count < 1 || count > 10) { why = "invalid polynomial coefficient count"; return false; }
            if (off < 0 || off + count > paramSlots) { why = "polynomial parameter range out of bounds"; return false; }
            if (sp >= kNeuralMaxStack) { why = "expression stack overflow"; return false; }
            sp++;
        } else if (op == NeuralOpPolynomialTemplate) {
            int dictIdx = (int)w[b + 2];
            if (!allowDict) { why = "nested dictionary reference inside dictionary entry"; return false; }
            if (dictIdx < 0 || dictIdx >= dictCount) { why = "dictionary index out of range"; return false; }
            float sc = bitsf(w[b + 1]), bi = bitsf(w[b + 3]);
            if (!std::isfinite(sc) || !std::isfinite(bi)) { why = "non-finite polynomial template parameters"; return false; }
            drefs++;
            if (sp >= kNeuralMaxStack) { why = "expression stack overflow"; return false; }
            sp++;
        } else if (op >= NeuralOpUnion && op <= NeuralOpAdd) {
            if (sp < 2) { why = "expression stack underflow"; return false; }
            float k = bitsf(w[b + 1]);
            if (!std::isfinite(k)) { why = "non-finite smooth operator radius"; return false; }
            sp--;
        } else {
            why = "invalid neural expression opcode";
            return false;
        }
    }
    if (sp != 1) { why = "expression did not reduce to one stack value"; return false; }
    if (primCount) *primCount = prims;
    if (dictRefCount) *dictRefCount = drefs;
    (void)quantBits; (void)poolBase;
    return true;
}

} // namespace

bool validateNeuralEvolutionaryPayload(const CompressedAsset& asset, std::string* err) {
    const auto& w = asset.alg.diskWords.empty() ? asset.alg.gpuWords : asset.alg.diskWords;
    auto fail = [&](const std::string& m) { if (err) *err = "invalid neural evolutionary FLDD payload: " + m; return false; };
    if (w.size() < 16) return fail("truncated header");
    if (w[0] != 14u) return fail("evaluator type mismatch");
    int descBase = (int)w[1], instrBase = (int)w[2], N = (int)w[3], dictBase = (int)w[4];
    int quantBits = (int)w[5], root = (int)w[6], maxDepth = (int)w[7], D = (int)w[8], I = (int)w[9];
    int maxLods = (int)w[10], poolBase = (int)w[11], poolWords = (int)w[12], validity = (int)w[13];
    if (descBase != 16) return fail("descriptor base must be 16");
    if (N <= 0 || N > kNeuralMaxNodes) return fail("node count out of supported range");
    if (!asset.octree.nodes.empty() && (int)asset.octree.nodes.size() != N) return fail("node count does not match octree");
    if (root != 0) return fail("root index must be 0");
    if (maxDepth < 0 || maxDepth > kNeuralMaxDepth) return fail("max depth out of range");
    if (!(quantBits == 16 || quantBits == 32)) return fail("quantization bits must be 16 or 32");
    if (maxLods < 1 || maxLods > kMaxLods) return fail("invalid max LODs");
    if (validity != 1) return fail("invalid validity class");
    if (D < 0 || D > kNeuralMaxDict) return fail("dictionary count out of supported range");
    if (I < 1 || I > (1 << 20)) return fail("instruction count out of supported range");
    int expectInstr = descBase + kNeuralDescWords * N;
    if (instrBase != expectInstr) return fail("instruction base mismatch");
    int expectDict = instrBase + 4 * I;
    if (dictBase != expectDict) return fail("dictionary base mismatch");
    int expectPool = dictBase + kNeuralDictWords * D;
    if (poolBase != expectPool) return fail("param pool base mismatch");
    if (poolWords < 0 || (size_t)poolBase + (size_t)poolWords > w.size()) return fail("param pool exceeds payload");
    if ((size_t)poolBase + (size_t)poolWords != w.size()) return fail("unexpected trailing FLDD words");
    int paramSlots = (quantBits == 16) ? poolWords * 2 : poolWords;
    std::vector<int> dictKinds((size_t)D, 0);
    for (int d = 0; d < D; ++d) {
        size_t b = (size_t)dictBase + (size_t)d * kNeuralDictWords;
        uint32_t w0 = w[b];
        int kind = (int)(w0 & 0xFFu);
        int version = (int)((w0 >> 16u) & 0xFFFFu);
        if (kind < 0 || kind > 2) return fail("invalid dictionary entry kind");
        dictKinds[(size_t)d] = kind;
        if (version < 1) return fail("invalid dictionary entry version");
        int start = (int)w[b + 1], count = (int)w[b + 2];
        if (start < instrBase || start >= instrBase + 4 * I) return fail("dictionary instruction start out of bounds");
        if ((start - instrBase) % 4 != 0) return fail("dictionary instruction start not word-aligned");
        if (count < 1 || count > kNeuralMaxDictInstr) return fail("dictionary entry instruction count out of range");
        if (kind == 0) {
            if (count != 1) return fail("primitive dictionary entry must contain one instruction");
            if ((w[(size_t)start] & 0xFFu) != NeuralOpPrimitive) return fail("primitive dictionary entry is not a primitive");
        } else if (kind == 2) {
            if (count != 1) return fail("residual dictionary entry must contain one polynomial instruction");
            if ((w[(size_t)start] & 0xFFu) != NeuralOpPolynomial) return fail("residual dictionary entry is not a polynomial");
        }
        std::string why;
        if (!validateInstructionRange(w, start, count, kNeuralMaxDictInstr, D, quantBits, poolBase, paramSlots, nullptr, nullptr, why, false))
            return fail("dictionary entry: " + why);
        float radius = bitsf(w[b + 3]), derr = bitsf(w[b + 4]), dlip = bitsf(w[b + 5]);
        if (!std::isfinite(radius) || radius < 0.0f || !std::isfinite(derr) || derr < 0.0f || !std::isfinite(dlip) || dlip < 0.0f)
            return fail("non-finite/invalid dictionary metadata");
    }
    // Validate dictionary-reference target kinds and composite transform constraints
    // required by the bounded GPU runtime lowering.
    auto readPoolParam = [&](int slot) -> float {
        if (slot < 0 || slot >= paramSlots) return std::numeric_limits<float>::quiet_NaN();
        if (quantBits == 32) return bitsf(w[(size_t)poolBase + (size_t)slot]);
        uint32_t word = w[(size_t)poolBase + (size_t)(slot >> 1)];
        uint16_t h = (uint16_t)((slot & 1) ? (word >> 16) : (word & 0xFFFFu));
        return decodeHalfBits(h);
    };
    for (int ii = 0; ii < I; ++ii) {
        size_t ib = (size_t)instrBase + (size_t)ii * 4;
        uint32_t op = w[ib] & 0xFFu;
        if (op == NeuralOpDictionaryRef) {
            int di = (int)w[ib + 2];
            if (di >= 0 && di < D && dictKinds[(size_t)di] == 2)
                return fail("dictionary reference targets residual template");
            if (di >= 0 && di < D && dictKinds[(size_t)di] == 1) {
                int off = (int)w[ib + 1];
                if ((w[ib + 3] & 0xFFu) != 0u) return fail("composite dictionary reference has unsupported fold flags");
                if (off + 16 > paramSlots) continue;
                float qx = readPoolParam(off + 3), qy = readPoolParam(off + 4),
                      qz = readPoolParam(off + 5), qw = readPoolParam(off + 6);
                float sx = readPoolParam(off + 7), sy = readPoolParam(off + 8), sz = readPoolParam(off + 9);
                float amp = readPoolParam(off + 10);
                if (!std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz) || !std::isfinite(qw) ||
                    qx * qx + qy * qy + qz * qz + qw * qw < 1e-8f)
                    return fail("composite dictionary reference has invalid rotation quaternion");
                float smax = std::max(sx, std::max(sy, sz)), smin = std::min(sx, std::min(sy, sz));
                if (!(sx > 0.0f && sy > 0.0f && sz > 0.0f && (smax - smin) <= 1e-3f * smax + 1e-6f))
                    return fail("composite dictionary reference requires uniform positive scale");
                if (!std::isfinite(amp) || !(amp > 0.0f))
                    return fail("composite dictionary reference requires positive amplitude");
            }
        } else if (op == NeuralOpPolynomialTemplate) {
            int di = (int)w[ib + 2];
            if (di >= 0 && di < D && dictKinds[(size_t)di] != 2)
                return fail("polynomial template reference does not target a kind-2 dictionary entry");
        }
    }
    // Validate octree node structure.
    if (!asset.octree.nodes.empty()) {
        for (int i = 0; i < N; ++i) {
            const auto& nd = asset.octree.nodes[(size_t)i];
            if (i == 0) { if (nd.parent != -1) return fail("root has a parent"); }
            else if (nd.parent < 0 || nd.parent >= i) return fail("invalid/cyclic node parent");
            if (nd.depth < 0 || nd.depth > maxDepth) return fail("node depth exceeds header max depth");
            if (nd.firstChild >= 0 && nd.firstChild + 7 >= N) return fail("child range exceeds node array");
        }
    }
    bool haveAbsolute = false;
    for (int i = 0; i < N; ++i) {
        size_t b = (size_t)descBase + (size_t)i * kNeuralDescWords;
        if (b + kNeuralDescWords > w.size()) return fail("truncated node descriptor");
        uint32_t w0 = w[b];
        int kind = (int)(w0 & 0xFFu);
        uint32_t flags = (w0 >> 8u) & 0xFFu;
        if (kind > 2) return fail("invalid node model kind");
        if (kind == 0) haveAbsolute = true;
        int start = (int)w[b + 1], count = (int)w[b + 2];
        int prims = 0, drefs = 0;
        if (kind == 1) {
            if (count != 0) return fail("inherit node must not carry instructions");
        } else {
            if (start < instrBase || start >= instrBase + 4 * I || (start - instrBase) % 4 != 0)
                return fail("node instruction start out of bounds/misaligned");
            // Map descriptor start to instruction word and validate contiguity within instr range.
            int startIdx = (start - instrBase) / 4;
            if (startIdx < 0 || startIdx + count > I) return fail("node instruction range exceeds instruction array");
            std::string why;
            if (!validateInstructionRange(w, start, count, kNeuralMaxInstr, D, quantBits, poolBase, paramSlots, &prims, &drefs, why, true))
                return fail("node " + std::to_string(i) + ": " + why);
        }
        int declPrim = (int)w[b + 7], declDict = (int)w[b + 8];
        if (kind != 1 && (declPrim != prims || declDict != drefs)) return fail("node primitive/dictionary count mismatch");
        float lip = bitsf(w[b + 3]), emp = bitsf(w[b + 4]), cert = bitsf(w[b + 5]), ecost = bitsf(w[b + 6]), storage = bitsf(w[b + 10]);
        if (!std::isfinite(lip) || lip < 0.0f || !std::isfinite(emp) || emp < 0.0f || !std::isfinite(cert) || cert < 0.0f ||
            !std::isfinite(ecost) || ecost < 0.0f || !std::isfinite(storage) || storage < 0.0f)
            return fail("non-finite/invalid node metrics");
        uint32_t meta = w[b + 9];
        int boundType = (int)((meta >> 24u) & 0xFFu);
        if (boundType > 1) return fail("invalid bound type");
        if ((flags & 16u) != 0u && cert + 1e-4f < emp) return fail("certified bound below empirical error");
    }
    if (!haveAbsolute) return fail("hierarchy has no absolute base model");
    // Validate octree bounds arrays if present.
    if (!asset.octree.errorBounds.empty()) {
        if (asset.octree.errorBounds.size() != (size_t)N * (size_t)maxLods) return fail("octree error bound array size mismatch");
        for (float f : asset.octree.errorBounds) if (!std::isfinite(f) || f < 0.0f) return fail("invalid octree error bound value");
    }
    return true;
}


std::vector<uint32_t> lowerNeuralEvolutionaryRuntimeWords(const std::vector<uint32_t>& src) {
    if (src.size() < 16 || src[0] != 14u) return src;
    const int descBase = (int)src[1], instrBase = (int)src[2], N = (int)src[3], dictBase = (int)src[4];
    const int quantBits = (int)src[5], D = (int)src[8], I = (int)src[9], maxLods = (int)src[10];
    const int poolBase = (int)src[11], poolWords = (int)src[12];
    if (descBase != 16 || N <= 0 || N > kNeuralMaxNodes || D < 0 || D > kNeuralMaxDict || I < 1) return src;
    if (!(quantBits == 16 || quantBits == 32)) return src;
    if ((size_t)poolBase + (size_t)poolWords > src.size()) return src;
    if ((size_t)descBase + (size_t)N * kNeuralDescWords > src.size()) return src;
    const int srcDictBase = dictBase;
    if ((size_t)srcDictBase + (size_t)D * kNeuralDictWords > src.size()) return src;

    struct DictInfo { int kind = 0, startIdx = 0, count = 0; };
    std::vector<DictInfo> dicts((size_t)D);
    for (int d = 0; d < D; ++d) {
        size_t b = (size_t)srcDictBase + (size_t)d * kNeuralDictWords;
        int kind = (int)(src[b] & 0xFFu);
        int start = (int)src[b + 1], count = (int)src[b + 2];
        if (start < instrBase || (start - instrBase) % 4 != 0) return src;
        int stIdx = (start - instrBase) / 4;
        if (stIdx < 0 || stIdx + count > I || count < 1 || count > kNeuralMaxDictInstr) return src;
        dicts[(size_t)d] = {kind, stIdx, count};
    }

    auto getInstr = [&](int idx) -> const uint32_t* { return &src[(size_t)instrBase + (size_t)idx * 4]; };
    const int srcParamSlots = (quantBits == 16) ? poolWords * 2 : poolWords;
    std::vector<float> params((size_t)srcParamSlots, 0.0f);
    auto srcParam = [&](int idx) -> float {
        if (idx < 0 || idx >= srcParamSlots) return 0.0f;
        if (quantBits == 32) return bitsf(src[(size_t)poolBase + idx]);
        uint32_t word = src[(size_t)poolBase + (idx >> 1)];
        uint16_t h = (uint16_t)((idx & 1) ? (word >> 16) : (word & 0xFFFFu));
        return decodeHalfBits(h);
    };
    for (int i = 0; i < srcParamSlots; ++i) params[(size_t)i] = srcParam(i);

    // Detect whether any node references a composite dictionary entry or opcode 10.
    bool needsLower = false;
    for (int ni = 0; ni < N && !needsLower; ++ni) {
        size_t b = (size_t)descBase + (size_t)ni * kNeuralDescWords;
        int kind = (int)(src[b] & 0xFFu);
        int count = (int)src[b + 2];
        if (kind == 1 || count <= 0) continue;
        int start = (int)src[b + 1];
        if (start < instrBase || (start - instrBase) % 4 != 0) continue;
        int stIdx = (start - instrBase) / 4;
        for (int j = 0; j < count && stIdx + j < I; ++j) {
            const uint32_t* ins = getInstr(stIdx + j);
            int op = (int)(ins[0] & 0xFFu);
            if (op == 10) { needsLower = true; break; }
            if (op == 1) {
                int di = (int)ins[2];
                if (di >= 0 && di < D && dicts[(size_t)di].kind == 1) { needsLower = true; break; }
            }
        }
    }
    if (!needsLower) return src;

    const int newInstrBase = descBase + kNeuralDescWords * N;
    std::vector<uint32_t> outInstrs;
    outInstrs.reserve((size_t)I * 4 + 64);
    auto emitIns = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        outInstrs.push_back(a); outInstrs.push_back(b); outInstrs.push_back(c); outInstrs.push_back(d);
    };
    auto appendParams = [&](const float* vals, int n) -> int {
        int off = (int)params.size();
        for (int i = 0; i < n; ++i) params.push_back(vals[i]);
        return off;
    };

    // Dictionary instruction blocks stay in the runtime stream for metadata/decode compatibility;
    // composite and polynomial entries are additionally lowered inline at their use sites.
    std::vector<int> dictNewStart((size_t)D, 0);
    std::vector<int> dictNewCount((size_t)D, 0);
    for (int d = 0; d < D; ++d) {
        dictNewStart[(size_t)d] = (int)(outInstrs.size() / 4);
        dictNewCount[(size_t)d] = dicts[(size_t)d].count;
        for (int j = 0; j < dicts[(size_t)d].count; ++j) {
            const uint32_t* ins = getInstr(dicts[(size_t)d].startIdx + j);
            emitIns(ins[0], ins[1], ins[2], ins[3]);
        }
    }

    // Parse a kind-1 composite dictionary template into a small postfix AST.
    struct TNode { int kind = 0; const uint32_t* ins = nullptr; int left = -1, right = -1; };
    struct TemplateTree { std::vector<TNode> nodes; int root = -1; bool valid = true; };
    std::vector<TemplateTree> templates((size_t)D);
    std::vector<bool> templateBuilt((size_t)D, false);
    auto getTemplate = [&](int d) -> TemplateTree& {
        TemplateTree& tt = templates[(size_t)d];
        if (templateBuilt[(size_t)d]) return tt;
        templateBuilt[(size_t)d] = true;
        std::vector<int> st;
        const DictInfo& di = dicts[(size_t)d];
        for (int j = 0; j < di.count; ++j) {
            const uint32_t* ins = getInstr(di.startIdx + j);
            int op = (int)(ins[0] & 0xFFu);
            TNode nd; nd.kind = op; nd.ins = ins;
            if (op == 0 || op == 9) {
                nd.left = nd.right = -1;
            } else if (op >= 2 && op <= 8) {
                if (st.size() < 2) { tt.valid = false; return tt; }
                int r = st.back(); st.pop_back();
                int l = st.back(); st.pop_back();
                nd.left = l; nd.right = r;
            } else { tt.valid = false; return tt; }
            tt.nodes.push_back(nd);
            st.push_back((int)tt.nodes.size() - 1);
        }
        if (st.size() != 1) tt.valid = false;
        else tt.root = st.back();
        return tt;
    };

    auto emitTemplateWithBias = [&](int d, const float* refVals, float ampRef, float biasRef,
                                    uint32_t refFoldFlags, int& emittedCount) -> bool {
        if (refFoldFlags != 0u) return false;
        float qx = refVals[3], qy = refVals[4], qz = refVals[5], qw = refVals[6];
        if (!std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz) || !std::isfinite(qw) ||
            qx * qx + qy * qy + qz * qz + qw * qw < 1e-8f) return false;
        float sx = refVals[7], sy = refVals[8], sz = refVals[9];
        if (!(sx > 0.0f && sy > 0.0f && sz > 0.0f)) return false;
        float smax = std::max(sx, std::max(sy, sz)), smin = std::min(sx, std::min(sy, sz));
        if (smax <= 1e-7f || (smax - smin) > 1e-3f * smax + 1e-6f) return false;
        if (!(ampRef > 0.0f)) return false;
        const float s = refVals[7];
        const float m = ampRef * s;
        const TemplateTree& tt = getTemplate(d);
        if (!tt.valid || tt.root < 0) return false;
        auto qnorm = [](const float q[4], float out[4]) {
            float l = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
            if (l < 1e-9f) { out[0]=0; out[1]=0; out[2]=0; out[3]=1; return; }
            out[0]=q[0]/l; out[1]=q[1]/l; out[2]=q[2]/l; out[3]=q[3]/l;
        };
        auto qmul = [](const float a[4], const float b[4], float out[4]) {
            out[0] = a[3]*b[0] + a[0]*b[3] + a[1]*b[2] - a[2]*b[1];
            out[1] = a[3]*b[1] - a[0]*b[2] + a[1]*b[3] + a[2]*b[0];
            out[2] = a[3]*b[2] + a[0]*b[1] - a[1]*b[0] + a[2]*b[3];
            out[3] = a[3]*b[3] - a[0]*b[0] - a[1]*b[1] - a[2]*b[2];
        };
        auto qrot = [](const float v[3], const float qin[4], float out[3]) {
            float qn[4]; float l = std::sqrt(qin[0]*qin[0]+qin[1]*qin[1]+qin[2]*qin[2]+qin[3]*qin[3]);
            if (l < 1e-9f) { out[0]=v[0]; out[1]=v[1]; out[2]=v[2]; return; }
            qn[0]=qin[0]/l; qn[1]=qin[1]/l; qn[2]=qin[2]/l; qn[3]=qin[3]/l;
            float ux=qn[0], uy=qn[1], uz=qn[2], w=qn[3];
            float tx = 2.0f*(uy*v[2]-uz*v[1]);
            float ty = 2.0f*(uz*v[0]-ux*v[2]);
            float tz = 2.0f*(ux*v[1]-uy*v[0]);
            out[0] = v[0] + w*tx + (uy*tz - uz*ty);
            out[1] = v[1] + w*ty + (uz*tx - ux*tz);
            out[2] = v[2] + w*tz + (ux*ty - uy*tx);
        };
        float refQ[4] = {refVals[3], refVals[4], refVals[5], refVals[6]};
        qnorm(refQ, refQ);
        float refQInv[4] = {-refQ[0], -refQ[1], -refQ[2], refQ[3]};
        std::function<bool(int, float, float)> emitNode = [&](int idx, float mul, float add) -> bool {
            const TNode& nd = tt.nodes[(size_t)idx];
            const uint32_t* ins = nd.ins;
            if (nd.kind == 0) {
                int off = (int)ins[1];
                if (off < 0 || off + 24 > srcParamSlots) return false;
                float v[24];
                for (int k = 0; k < 24; ++k) v[k] = params[(size_t)off + k];
                float cRot[3];
                float cT[3] = {v[0], v[1], v[2]};
                qrot(cT, refQInv, cRot);
                float worldCenter[3] = {
                    refVals[0] + s * cRot[0],
                    refVals[1] + s * cRot[1],
                    refVals[2] + s * cRot[2]
                };
                float qT[4] = {v[3], v[4], v[5], v[6]};
                float qTNorm[4]; qnorm(qT, qTNorm);
                float worldQuat[4]; qmul(qTNorm, refQ, worldQuat); qnorm(worldQuat, worldQuat);
                float worldScale[3] = { s * v[7], s * v[8], s * v[9] };
                float worldAmp = ampRef * v[10];
                float worldBias = m * v[11] + add;
                std::vector<float> np(24);
                for (int k = 0; k < 3; ++k) np[(size_t)k] = worldCenter[k];
                for (int k = 0; k < 4; ++k) np[(size_t)(3 + k)] = worldQuat[k];
                for (int k = 0; k < 3; ++k) np[(size_t)(7 + k)] = worldScale[k];
                np[10] = worldAmp; np[11] = worldBias;
                for (int k = 0; k < 8; ++k) np[(size_t)(12 + k)] = v[12 + k];
                for (int k = 0; k < 4; ++k) np[(size_t)(20 + k)] = v[20 + k];
                int noff = appendParams(np.data(), 24);
                emitIns(0u, (uint32_t)noff, ins[2], ins[3]);
                ++emittedCount;
                return true;
            }
            if (nd.kind == 2 || nd.kind == 3 || nd.kind == 5 || nd.kind == 6) {
                if (!emitNode(nd.left, mul, add)) return false;
                if (!emitNode(nd.right, mul, add)) return false;
                uint32_t kbits = ins[1];
                if (nd.kind == 5 || nd.kind == 6) kbits = fbits(bitsf(ins[1]) * mul);
                emitIns(ins[0], kbits, 0u, 0u);
                ++emittedCount;
                return true;
            }
            if (nd.kind == 4 || nd.kind == 7) {
                if (!emitNode(nd.left, mul, add)) return false;
                if (!emitNode(nd.right, mul, -add)) return false;
                uint32_t kbits = ins[1];
                if (nd.kind == 7) kbits = fbits(bitsf(ins[1]) * mul);
                emitIns(ins[0], kbits, 0u, 0u);
                ++emittedCount;
                return true;
            }
            if (nd.kind == 8) {
                if (!emitNode(nd.left, mul, add)) return false;
                if (!emitNode(nd.right, mul, 0.0f)) return false;
                emitIns(ins[0], ins[1], 0u, 0u);
                ++emittedCount;
                return true;
            }
            return false;
        };
        // Wait: the root multiplier must preserve reference amp scaling; pass m and add=biasRef.
        return emitNode(tt.root, m, biasRef);
    };

    std::vector<int> nodeNewStart((size_t)N, 0), nodeNewCount((size_t)N, 0);
    bool anyLowerOk = true;
    for (int ni = 0; ni < N && anyLowerOk; ++ni) {
        size_t b = (size_t)descBase + (size_t)ni * kNeuralDescWords;
        int kind = (int)(src[b] & 0xFFu);
        int count = (int)src[b + 2];
        if (kind == 1 || count <= 0) { nodeNewStart[(size_t)ni] = 0; nodeNewCount[(size_t)ni] = 0; continue; }
        int start = (int)src[b + 1];
        if (start < instrBase || (start - instrBase) % 4 != 0) { anyLowerOk = false; break; }
        int stIdx = (start - instrBase) / 4;
        int outStart = (int)(outInstrs.size() / 4);
        int outCount = 0;
        for (int j = 0; j < count; ++j) {
            if (stIdx + j >= I) { anyLowerOk = false; break; }
            const uint32_t* ins = getInstr(stIdx + j);
            int op = (int)(ins[0] & 0xFFu);
            if (op == 1) {
                int di = (int)ins[2];
                if (di < 0 || di >= D) { anyLowerOk = false; break; }
                int dk = dicts[(size_t)di].kind;
                if (dk == 0) {
                    emitIns(ins[0], ins[1], ins[2], ins[3]);
                    ++outCount;
                } else if (dk == 1) {
                    int poff = (int)ins[1];
                    if (poff < 0 || poff + 16 > srcParamSlots) { anyLowerOk = false; break; }
                    float refVals[16];
                    for (int k = 0; k < 16; ++k) refVals[k] = params[(size_t)poff + k];
                    float ampRef = refVals[10], biasRef = refVals[11];
                    int before = (int)(outInstrs.size() / 4);
                    if (!emitTemplateWithBias(di, refVals, ampRef, biasRef, ins[3], outCount)) { anyLowerOk = false; break; }
                    (void)before;
                } else {
                    anyLowerOk = false; break;
                }
            } else if (op == 10) {
                int di = (int)ins[2];
                if (di < 0 || di >= D || dicts[(size_t)di].kind != 2) { anyLowerOk = false; break; }
                const DictInfo& dinfo = dicts[(size_t)di];
                if (dinfo.count != 1) { anyLowerOk = false; break; }
                const uint32_t* dins = getInstr(dinfo.startIdx);
                if ((dins[0] & 0xFFu) != 9u) { anyLowerOk = false; break; }
                int coff = (int)dins[1], cc = (int)dins[2];
                if (cc < 1 || cc > 10 || coff < 0 || coff + cc > srcParamSlots) { anyLowerOk = false; break; }
                float sc = bitsf(ins[1]), bi = bitsf(ins[3]);
                float nc[10] = {0,0,0,0,0,0,0,0,0,0};
                for (int k = 0; k < cc; ++k) nc[k] = sc * params[(size_t)coff + k];
                nc[0] += bi;
                int noff = appendParams(nc, cc);
                emitIns(9u, (uint32_t)noff, (uint32_t)cc, 0u);
                ++outCount;
            } else {
                emitIns(ins[0], ins[1], ins[2], ins[3]);
                ++outCount;
            }
        }
        if (!anyLowerOk) break;
        nodeNewStart[(size_t)ni] = outStart;
        nodeNewCount[(size_t)ni] = outCount;
    }
    if (!anyLowerOk) return src;

    const int newI = (int)(outInstrs.size() / 4);
    const int newDictBase = newInstrBase + 4 * newI;
    const int newPoolBase = newDictBase + kNeuralDictWords * D;
    int newPoolWords = 0;
    std::vector<uint32_t> newPool;
    if (quantBits == 32) {
        newPoolWords = (int)params.size();
        newPool.resize((size_t)newPoolWords);
        for (int i = 0; i < newPoolWords; ++i) newPool[(size_t)i] = fbits(params[(size_t)i]);
    } else {
        newPoolWords = ((int)params.size() + 1) / 2;
        newPool.assign((size_t)newPoolWords, 0u);
        for (int i = 0; i < newPoolWords; ++i) {
            uint16_t lo = encodeHalfBits(params[(size_t)i * 2]);
            uint16_t hi = (i * 2 + 1 < (int)params.size()) ? encodeHalfBits(params[(size_t)i * 2 + 1]) : 0u;
            newPool[(size_t)i] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
    }
    std::vector<uint32_t> out((size_t)newPoolBase + (size_t)newPoolWords, 0u);
    for (int k = 0; k < 16; ++k) out[(size_t)k] = src[(size_t)k];
    out[0] = 14u; out[1] = (uint32_t)descBase; out[2] = (uint32_t)newInstrBase;
    out[3] = (uint32_t)N; out[4] = (uint32_t)newDictBase; out[5] = (uint32_t)quantBits;
    out[8] = (uint32_t)D; out[9] = (uint32_t)newI; out[10] = (uint32_t)maxLods;
    out[11] = (uint32_t)newPoolBase; out[12] = (uint32_t)newPoolWords;
    // Node descriptors.
    for (int ni = 0; ni < N; ++ni) {
        size_t sb = (size_t)descBase + (size_t)ni * kNeuralDescWords;
        size_t db = (size_t)descBase + (size_t)ni * kNeuralDescWords;
        for (int k = 0; k < kNeuralDescWords; ++k) out[db + k] = src[sb + k];
        int kind = (int)(src[sb] & 0xFFu);
        int count = (int)src[sb + 2];
        if (kind == 1 || count <= 0) {
            out[db + 1] = 0u; out[db + 2] = 0u;
        } else {
            out[db + 1] = (uint32_t)(newInstrBase + 4 * nodeNewStart[(size_t)ni]);
            out[db + 2] = (uint32_t)nodeNewCount[(size_t)ni];
        }
    }
    // Dictionary table.
    for (int d = 0; d < D; ++d) {
        size_t sb = (size_t)srcDictBase + (size_t)d * kNeuralDictWords;
        size_t db = (size_t)newDictBase + (size_t)d * kNeuralDictWords;
        for (int k = 0; k < kNeuralDictWords; ++k) out[db + k] = src[sb + k];
        out[db + 1] = (uint32_t)(newInstrBase + 4 * dictNewStart[(size_t)d]);
        out[db + 2] = (uint32_t)dictNewCount[(size_t)d];
    }
    for (size_t i = 0; i < outInstrs.size(); ++i) out[(size_t)newInstrBase + i] = outInstrs[i];
    for (size_t i = 0; i < newPool.size(); ++i) out[(size_t)newPoolBase + i] = newPool[i];
    return out;
}

bool prepareNeuralEvolutionaryRuntime(CompressedAsset& asset, std::string* err) {
    AlgorithmData& alg = asset.alg;
    if (alg.diskWords.empty()) {
        if (alg.gpuWords.empty()) { if (err) *err = "neural evolutionary asset has no payload"; return false; }
        alg.diskWords = alg.gpuWords;
    }
    if (!validateNeuralEvolutionaryPayload(asset, err)) return false;
    alg.gpuWords = alg.diskWords;
    alg.evaluatorType = 14;
    alg.algorithm = asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic
        ? CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic
        ? CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralEvolutionaryLodMimic
        ? CompressionAlgorithm::NeuralEvolutionaryLodMimic : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralLodMimicLipschitzInterp
        ? CompressionAlgorithm::NeuralLodMimicLipschitzInterp : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralLodMimicLipschitz
        ? CompressionAlgorithm::NeuralLodMimicLipschitz : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralLodMimicNormal
        ? CompressionAlgorithm::NeuralLodMimicNormal : (asset.meta.algorithmId == (int)CompressionAlgorithm::NeuralLodMimic
        ? CompressionAlgorithm::NeuralLodMimic : CompressionAlgorithm::NeuralEvolutionary))))));
    if (alg.storedFieldBytes == 0) alg.storedFieldBytes = (uint64_t)alg.diskWords.size() * 4;
    if (alg.runtimeFieldBytes == 0) alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;
    return true;
}

} // namespace sdfc
