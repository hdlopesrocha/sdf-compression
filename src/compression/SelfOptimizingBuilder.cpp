#include "SelfOptimizingBuilder.hpp"
#include "Algorithms.hpp"
#include "Serialization.hpp"
#include "Certification.hpp"
#include "../core/Util.hpp"
#include <cmath>
#include <algorithm>
#include <array>
#include <unordered_map>
#include <functional>
#include <cstring>
#include <limits>

namespace sdfc {
namespace {

constexpr int kSelfDescWords = 10;
constexpr int kLatticeN = 5;
constexpr int kLatticePts = kLatticeN * kLatticeN * kLatticeN;
constexpr int kPolyTerms = 10;
constexpr int kSpectralModes = 27;
constexpr int kWaveletModes = 8;
constexpr float kPi = 3.14159265358979323846f;
// Correct 5^3 lattice covering ratio sqrt(3)/(N-1) (Prompt 05 covering audit).
constexpr float kCoverRatio = 1.7320508075688772f / (float)(kLatticeN - 1);

constexpr int kDecisionLeaf = 0;
constexpr int kDecisionSubdivided = 1;
constexpr int kDecisionGlobalLeaf = 2;
constexpr int kDecisionGlobalSubdivided = 3;
constexpr int kDecisionDepthLimited = 4;
constexpr int kDecisionBudgetLimited = 5;
constexpr int kDecisionMirrorSkipped = 6;
constexpr int kDecisionErrorLimited = 7;

struct SelfModel {
    int type = SelfModelConstant;
    uint32_t flags = 0;
    uint32_t modeMask = 0;
    int primType = 0, primType2 = 0, compOp = 0;
    int quantBits = 16;
    float step = 1.0f;
    float lip = 0.0f;
    std::vector<float> coeff;
    std::vector<int32_t> q;
};


inline float smoothMinF(float a, float b, float k) {
    if (k <= 1e-6f) return std::min(a, b);
    float h = std::max(k - std::fabs(a - b), 0.0f) / k;
    return std::min(a, b) - h * h * k * 0.25f;
}
inline float dot3(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Local primitive semantic: p[8] holds primitive shape parameters, center[3], scale, bias.
// The evaluated local correction is half * scale * primitiveSDF(type, u - center) + bias.
// Plane type 8 uses p[0..2] as an arbitrary unit normal and p[3] as offset.
float evalLocalPrimitiveRaw(int type, const float* p, const Vec3& q) {
    if (type == (int)PrimType::Plane) {
        Vec3 n{p[0], p[1], p[2]};
        return dot3(n, q) - p[3];
    }
    PrimitiveDef d;
    d.type = (PrimType)type;
    for (int i = 0; i < 8; ++i) d.p[i] = p[i];
    return evalPrimitiveSdfCpu(d, q);
}

float evalLocalPrimCoeffs(const std::vector<float>& c, int base, int type, const Vec3& u, float half) {
    if (base < 0 || (int)c.size() < base + 13) return 0.0f;
    float p[8];
    for (int i = 0; i < 8; ++i) p[i] = c[base + i];
    Vec3 center{c[base + 8], c[base + 9], c[base + 10]};
    float scale = c[base + 11];
    float bias = c[base + 12];
    Vec3 q = u - center;
    return half * scale * evalLocalPrimitiveRaw(type, p, q) + bias;
}

float evalModelLocalU(const SelfModel& m, const Vec3& u, float half, const Expression* expr,
                      const Vec3& worldP, int terms = 2) {
    const auto& c = m.coeff;
    switch (m.type) {
        case SelfModelConstant: return c.empty() ? 0.0f : c[0];
        case SelfModelLinear: {
            if (c.size() < 4) return c.empty() ? 0.0f : c[0];
            return c[0] + c[1] * u.x + c[2] * u.y + c[3] * u.z;
        }
        case SelfModelQuadratic: {
            if (c.size() < 10) return c.empty() ? 0.0f : c[0];
            return c[0] + c[1] * u.x + c[2] * u.y + c[3] * u.z +
                   c[4] * u.x * u.x + c[5] * u.x * u.y + c[6] * u.x * u.z +
                   c[7] * u.y * u.y + c[8] * u.y * u.z + c[9] * u.z * u.z;
        }
        case SelfModelSpectral: {
            float val = 0.0f;
            int ci = 0;
            for (int mode = 0; mode < kSpectralModes; ++mode) {
                if ((m.modeMask & (1u << mode)) == 0u) continue;
                if (ci >= (int)c.size()) break;
                int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
                int freq = i + j + k;
                float cv = c[ci++];
                if (terms <= 0 && freq > 0) continue;
                if (terms == 1 && freq > 1) continue;
                float b = std::cos((float)i * (kPi * 0.5f) * (u.x + 1.0f)) *
                          std::cos((float)j * (kPi * 0.5f) * (u.y + 1.0f)) *
                          std::cos((float)k * (kPi * 0.5f) * (u.z + 1.0f));
                val += cv * b;
            }
            return val;
        }
        case SelfModelExpression:
            return expr ? evalExpressionCpu(*expr, worldP) : 1e9f;
        case SelfModelPrimitive:
            return evalLocalPrimCoeffs(c, 0, m.primType, u, half);
        case SelfModelWavelet: {
            float val = 0.0f;
            int ci = 0;
            for (int mode = 0; mode < kWaveletModes; ++mode) {
                if ((m.modeMask & (1u << mode)) == 0u) continue;
                if (ci >= (int)c.size()) break;
                float cv = c[ci++];
                int degree = __builtin_popcount((unsigned)mode);
                if (terms <= 0 && degree > 0) continue;
                if (terms == 1 && degree > 1) continue;
                float b = 1.0f;
                if (mode & 1) b *= u.x;
                if (mode & 2) b *= u.y;
                if (mode & 4) b *= u.z;
                val += cv * b;
            }
            return val;
        }
        case SelfModelComposed: {
            if (c.size() < 26) return 0.0f;
            float v1 = evalLocalPrimCoeffs(c, 0, m.primType, u, half);
            float v2 = evalLocalPrimCoeffs(c, 13, m.primType2, u, half);
            float k = c.size() > 26 ? c[26] : 0.0f;
            switch (m.compOp) {
                case 0: return v1 + v2;
                case 1: return std::min(v1, v2);
                case 2: return smoothMinF(v1, v2, k);
                case 3: return std::max(v1, v2);
                case 4: return std::max(v1, -v2);
                default: return v1;
            }
        }
        default: return 0.0f;
    }
}

float evalModelWorldCpu(const SelfModel& m, const Vec3& center, float half, const Vec3& worldP,
                        const Expression* expr, int terms = 2) {
    if (m.type == SelfModelExpression) return expr ? evalExpressionCpu(*expr, worldP) : 1e9f;
    Vec3 u{(worldP.x - center.x) / std::max(half, 1e-8f),
           (worldP.y - center.y) / std::max(half, 1e-8f),
           (worldP.z - center.z) / std::max(half, 1e-8f)};
    return evalModelLocalU(m, u, half, expr, worldP, terms);
}

float primitiveLipFactor(int type) {
    switch (type) {
        case (int)PrimType::Ellipsoid: return 2.0f;
        case (int)PrimType::Cone: return 1.6f;
        default: return 1.0f;
    }
}

float expressionLipBoundCpu(const Expression& expr) {
    float maxLip = 0.0f;
    for (const auto& inst : expr.insts) {
        if (inst.primDef >= expr.defs.size()) continue;
        const auto& def = expr.defs[(size_t)inst.primDef];
        float primLip = 1.0f;
        if (def.type == PrimType::Ellipsoid) primLip = 2.0f;
        else if (def.type == PrimType::Cone) primLip = 1.6f;
        float rowMax = 0.0f;
        for (int r = 0; r < 3; ++r) {
            float n = std::sqrt(inst.invRot.m[r][0] * inst.invRot.m[r][0] +
                                inst.invRot.m[r][1] * inst.invRot.m[r][1] +
                                inst.invRot.m[r][2] * inst.invRot.m[r][2]);
            rowMax = std::max(rowMax, n);
        }
        float lip = primLip * rowMax * std::fabs(inst.distScale);
        if (inst.foldFlags & FoldRadial) lip *= 4.0f;
        maxLip = std::max(maxLip, lip);
    }
    if (!(maxLip > 0.0f) || !std::isfinite(maxLip)) maxLip = 1.0f;
    return maxLip;
}

float modelLipBound(const SelfModel& m, float half, const Expression* expr) {
    const auto& c = m.coeff;
    switch (m.type) {
        case SelfModelConstant: return 0.0f;
        case SelfModelLinear: {
            if (c.size() < 4) return 0.0f;
            return std::sqrt(c[1] * c[1] + c[2] * c[2] + c[3] * c[3]) / std::max(half, 1e-8f);
        }
        case SelfModelQuadratic: {
            if (c.size() < 10) return 0.0f;
            float maxG = 0.0f;
            for (int corner = 0; corner < 8; ++corner) {
                float x = (corner & 1) ? 1.0f : -1.0f;
                float y = (corner & 2) ? 1.0f : -1.0f;
                float z = (corner & 4) ? 1.0f : -1.0f;
                float gx = c[1] + 2.0f * c[4] * x + c[5] * y + c[6] * z;
                float gy = c[2] + c[5] * x + 2.0f * c[7] * y + c[8] * z;
                float gz = c[3] + c[6] * x + c[8] * y + 2.0f * c[9] * z;
                maxG = std::max(maxG, std::sqrt(gx * gx + gy * gy + gz * gz));
            }
            return maxG / std::max(half, 1e-8f);
        }
        case SelfModelSpectral: {
            if (m.modeMask == 0u) return 0.0f;
            float bound = 0.0f;
            int ci = 0;
            for (int mode = 0; mode < kSpectralModes; ++mode) {
                if ((m.modeMask & (1u << mode)) == 0u) continue;
                if (ci >= (int)c.size()) break;
                float cv = std::fabs(c[ci++]);
                int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
                float freq = (kPi * 0.5f) * std::sqrt((float)(i * i + j * j + k * k));
                bound += cv * freq;
            }
            return bound / std::max(half, 1e-8f);
        }
        case SelfModelExpression:
            return expr ? expressionLipBoundCpu(*expr) : 4.0f;
        case SelfModelPrimitive:
            if (c.size() >= 13) return std::fabs(c[11]) * primitiveLipFactor(m.primType);
            return 1.0f;
        case SelfModelWavelet: {
            float bound = 0.0f;
            int ci = 0;
            for (int mode = 0; mode < kWaveletModes; ++mode) {
                if ((m.modeMask & (1u << mode)) == 0u) continue;
                if (ci >= (int)c.size()) break;
                int degree = __builtin_popcount((unsigned)mode);
                bound += std::fabs(c[ci++]) * (float)degree;
            }
            return bound / std::max(half, 1e-8f);
        }
        case SelfModelComposed: {
            if (c.size() < 26) return 1.0f;
            float l1 = std::fabs(c[11]) * primitiveLipFactor(m.primType);
            float l2 = std::fabs(c[24]) * primitiveLipFactor(m.primType2);
            return (m.compOp == 0) ? (l1 + l2) : std::max(l1, l2);
        }
        default: return 1.0f;
    }
}

float modelEvalCost(const SelfModel& m, const Expression* expr) {
    int K = (int)m.coeff.size();
    switch (m.type) {
        case SelfModelConstant: return 1.0f;
        case SelfModelLinear: return 2.0f;
        case SelfModelQuadratic: return 5.0f;
        case SelfModelSpectral: return 5.0f + 2.0f * (float)K;
        case SelfModelExpression: return expr && !expr->empty() ? std::max(2.0f, expr->estimatedEvalCost()) : 4.0f;
        case SelfModelPrimitive: {
            switch (m.primType) {
                case (int)PrimType::Sphere: return 3.0f;
                case (int)PrimType::Ellipsoid: return 8.0f;
                case (int)PrimType::Box: return 5.0f;
                case (int)PrimType::RoundedBox: return 7.0f;
                case (int)PrimType::Capsule: return 4.0f;
                case (int)PrimType::Cylinder: return 5.0f;
                case (int)PrimType::Cone: return 8.0f;
                case (int)PrimType::Torus: return 6.0f;
                case (int)PrimType::Plane: return 1.5f;
                default: return 4.0f;
            }
        }
        case SelfModelWavelet: return 2.0f + 0.6f * (float)K;
        case SelfModelComposed: return 8.0f + 4.0f * (float)K * 0.25f;
        default: return 4.0f;
    }
}

int modelAux(const SelfModel& m) {
    switch (m.type) {
        case SelfModelSpectral:
        case SelfModelWavelet: return m.modeMask;
        case SelfModelPrimitive: return (uint32_t)(m.primType & 0xF);
        case SelfModelComposed: return (uint32_t)(m.compOp & 0x7) | ((uint32_t)(m.primType & 0xF) << 4) | ((uint32_t)(m.primType2 & 0xF) << 8);
        default: return 0u;
    }
}

int coeffWordsFor(int count, int quantBits) {
    if (count <= 0) return 0;
    if (quantBits == 32) return count;
    int per = quantBits == 16 ? 2 : 4;
    return (count + per - 1) / per;
}

void quantizeModel(SelfModel& m, int quantBits) {
    m.quantBits = quantBits;
    m.q.clear();
    if (quantBits == 32 || m.coeff.empty()) {
        m.step = 1.0f;
        return;
    }
    int qmax = quantBits == 16 ? 32767 : 127;
    float maxAbs = 0.0f;
    for (float v : m.coeff) maxAbs = std::max(maxAbs, std::fabs(v));
    float step = maxAbs > 1e-10f ? maxAbs / (float)qmax : 1.0f;
    m.step = step;
    m.q.resize(m.coeff.size());
    for (size_t i = 0; i < m.coeff.size(); ++i) {
        int qv = (int)std::lround(std::clamp((double)m.coeff[i] / (double)step, -(double)qmax, (double)qmax));
        m.q[i] = qv;
        m.coeff[i] = (float)qv * step;
    }
}

struct RawCandidate {
    SelfModel model;
    float spectralPredRms = 0.0f;
    double fitMetric = 0.0;
};

struct FitSample {
    Vec3 world;
    Vec3 u;
    float ref = 0.0f;
    float parent = 0.0f;
    float residual = 0.0f;
    int latticeIndex = 0;
    bool boundary = false;
};

struct GradProbe {
    Vec3 world;
    Vec3 u;
    Vec3 refGrad;
    Vec3 parentGrad;
};

struct FitContext {
    Vec3 center;
    float half = 0.0f;
    int depth = 0;
    bool foldedRoot = false;
    std::vector<FitSample> samples;
    std::vector<GradProbe> probes;
    const Expression* expr = nullptr;
    const CompressionConfig* cfg = nullptr;
    const RawCandidate* seedPrimitive = nullptr;
    float targetErr = 0.004f;
    int spectralBudgetEff = 8;
    int waveletBudgetEff = 8;
    float ancestorEvalCost = 0.0f;
};

struct CandidateStats {
    float maxError = 0.0f;
    float rmsError = 0.0f;
    float nearSurfaceError = 0.0f;
    float zeroDisp = 0.0f;
    float boundaryError = 0.0f;
    float normalMeanDeg = 0.0f;
    float gradDeviation = 0.0f;
    float maxModelGrad = 0.0f;
    float fieldLipEstimate = 1.0f;
    float lipBound = 0.0f;
    float spectralPredRms = 0.0f;
    float serializedBytes = 0.0f;
    float evalCost = 0.0f;
    bool hardValid = false;
    bool validLeaf = false;
    bool pareto = false;
    float objective = 0.0f;
};

struct EvaluatedCandidate {
    SelfModel model;
    CandidateStats st;
};

// ---------------- Numerical fitting helpers ----------------
bool solveLinearSystem(std::vector<std::vector<double>> A, std::vector<double> b, std::vector<double>& x) {
    int n = (int)b.size();
    x.assign(n, 0.0);
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r) if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
        if (std::fabs(A[piv][col]) < 1e-14) return false;
        if (piv != col) { std::swap(A[piv], A[col]); std::swap(b[piv], b[col]); }
        double d = A[col][col];
        for (int j = col; j < n; ++j) A[col][j] /= d;
        b[col] /= d;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = A[r][col];
            if (f == 0.0) continue;
            for (int j = col; j < n; ++j) A[r][j] -= f * A[col][j];
            b[r] -= f * b[col];
        }
    }
    x = b;
    return true;
}

template <typename BasisAt>
bool fitLS(const FitContext& ctx, int nTerms, const BasisAt& basisAt, std::vector<double>& coeffOut,
           double ridge = 1e-8, const std::vector<float>* rhsOverride = nullptr) {
    int ns = (int)ctx.samples.size();
    if (ns < 1 || nTerms < 1) return false;
    std::vector<std::vector<double>> A(nTerms, std::vector<double>(nTerms, 0.0));
    std::vector<double> rhs(nTerms, 0.0);
    std::vector<double> row(nTerms);
    for (int si = 0; si < ns; ++si) {
        const auto& s = ctx.samples[si];
        double y = rhsOverride ? (double)(*rhsOverride)[si] : (double)s.residual;
        basisAt(s, row.data());
        for (int i = 0; i < nTerms; ++i) {
            rhs[i] += row[i] * y;
            for (int j = 0; j < nTerms; ++j) A[i][j] += row[i] * row[j];
        }
    }
    double trace = 0.0;
    for (int i = 0; i < nTerms; ++i) trace += A[i][i];
    double ridgeVal = 1e-10 + ridge * std::max(trace / (double)nTerms, 1e-9);
    for (int i = 0; i < nTerms; ++i) A[i][i] += ridgeVal;
    return solveLinearSystem(A, rhs, coeffOut);
}

// ---------------- Candidate evaluation ----------------
CandidateStats evaluateCandidate(const SelfModel& m, const FitContext& ctx, float fixedNodeBytes) {
    CandidateStats st;
    int ns = (int)ctx.samples.size();
    if (ns == 0) return st;
    double sq = 0.0;
    float maxErr = 0.0f, nearErr = 0.0f, zeroDisp = 0.0f, boundaryErr = 0.0f;
    float nearBand = std::max(0.04f, ctx.targetErr * 4.0f);
    float signMargin = std::max(ctx.targetErr * 4.0f, 0.01f);
    bool finite = true;
    bool signSafe = true;
    for (const auto& s : ctx.samples) {
        float pred = evalModelWorldCpu(m, ctx.center, ctx.half, s.world, ctx.expr, 2);
        if (!std::isfinite(pred)) { finite = false; break; }
        float e = s.residual - pred;
        float ae = std::fabs(e);
        maxErr = std::max(maxErr, ae);
        sq += (double)e * e;
        if (s.boundary) boundaryErr = std::max(boundaryErr, ae);
        if (std::fabs(s.ref) <= nearBand) nearErr = std::max(nearErr, ae);
        if (std::fabs(s.ref) <= std::max(ctx.targetErr * 2.0f, 0.006f)) zeroDisp = std::max(zeroDisp, ae);
        if (std::fabs(s.ref) > signMargin) {
            float total = s.parent + pred;
            if ((total < 0.0f) != (s.ref < 0.0f)) signSafe = false;
        }
    }
    if (!finite) return st;
    st.maxError = maxErr;
    st.rmsError = (float)std::sqrt(sq / (double)ns);
    st.nearSurfaceError = nearErr;
    st.zeroDisp = zeroDisp;
    st.boundaryError = boundaryErr;
    st.spectralPredRms = 0.0f;

    // Gradient / normal / SDF-validity probes.
    float eps = std::max(1e-4f, ctx.half * 0.04f);
    float angSum = 0.0f, gradDevSum = 0.0f, maxModelGrad = 0.0f, maxFieldGrad = 1.0f;
    int probeCount = 0;
    for (const auto& pr : ctx.probes) {
        Vec3 pmx{pr.world.x - eps, pr.world.y, pr.world.z};
        Vec3 ppx{pr.world.x + eps, pr.world.y, pr.world.z};
        Vec3 pmy{pr.world.x, pr.world.y - eps, pr.world.z};
        Vec3 ppy{pr.world.x, pr.world.y + eps, pr.world.z};
        Vec3 pmz{pr.world.x, pr.world.y, pr.world.z - eps};
        Vec3 ppz{pr.world.x, pr.world.y, pr.world.z + eps};
        float fxm = evalModelWorldCpu(m, ctx.center, ctx.half, pmx, ctx.expr, 2);
        float fxp = evalModelWorldCpu(m, ctx.center, ctx.half, ppx, ctx.expr, 2);
        float fym = evalModelWorldCpu(m, ctx.center, ctx.half, pmy, ctx.expr, 2);
        float fyp = evalModelWorldCpu(m, ctx.center, ctx.half, ppy, ctx.expr, 2);
        float fzm = evalModelWorldCpu(m, ctx.center, ctx.half, pmz, ctx.expr, 2);
        float fzp = evalModelWorldCpu(m, ctx.center, ctx.half, ppz, ctx.expr, 2);
        if (!std::isfinite(fxm) || !std::isfinite(fxp) || !std::isfinite(fym) || !std::isfinite(fyp) ||
            !std::isfinite(fzm) || !std::isfinite(fzp)) { finite = false; break; }
        Vec3 mg{(fxp - fxm) / (2 * eps), (fyp - fym) / (2 * eps), (fzp - fzm) / (2 * eps)};
        float mgl = std::sqrt(dot3(mg, mg));
        maxModelGrad = std::max(maxModelGrad, mgl);
        Vec3 fg{pr.parentGrad.x + mg.x, pr.parentGrad.y + mg.y, pr.parentGrad.z + mg.z};
        float fgl = std::sqrt(dot3(fg, fg));
        maxFieldGrad = std::max(maxFieldGrad, fgl);
        float rgl = std::sqrt(dot3(pr.refGrad, pr.refGrad));
        if (rgl > 1e-5f && fgl > 1e-5f) {
            float c = std::clamp(dot3(fg, pr.refGrad) / (fgl * rgl), -1.0f, 1.0f);
            angSum += std::acos(c) * 57.2957795f;
        } else if (rgl > 1e-5f) {
            angSum += 90.0f;
        }
        gradDevSum += std::fabs(fgl - 1.0f);
        probeCount++;
    }
    if (!finite) return st;
    st.normalMeanDeg = probeCount > 0 ? angSum / (float)probeCount : 0.0f;
    st.gradDeviation = probeCount > 0 ? gradDevSum / (float)probeCount : 0.0f;
    st.maxModelGrad = maxModelGrad;
    st.fieldLipEstimate = std::max(1.0f, maxFieldGrad);
    st.lipBound = modelLipBound(m, ctx.half, ctx.expr);
    st.evalCost = modelEvalCost(m, ctx.expr);
    int cw = coeffWordsFor((int)m.coeff.size(), m.quantBits);
    st.serializedBytes = fixedNodeBytes + (float)(cw * 4);
    bool finiteParams = std::isfinite(st.lipBound) && std::isfinite(maxErr) && std::isfinite(st.rmsError) && std::isfinite(st.evalCost);
    bool hardError = maxErr <= std::max(0.5f, ctx.targetErr * 60.0f);
    bool gradientStable = st.lipBound <= 16.0f && maxModelGrad <= 24.0f;
    bool paramsOk = (int)m.coeff.size() == 0 || (int)m.coeff.size() <= 27;
    bool boundaryOk = !ctx.cfg->selfOptBoundaryConstraints || boundaryErr <= std::max(ctx.targetErr * 6.0f, 0.08f);
    st.hardValid = finite && finiteParams && hardError && gradientStable && paramsOk && boundaryOk;
    st.validLeaf = st.hardValid && signSafe && maxErr <= ctx.targetErr + 1e-6f;
    return st;
}

float computeObjective(const CandidateStats& st, float targetErr, const CompressionConfig& cfg) {
    double wE = cfg.selfOptWeightError, wS = cfg.selfOptWeightStorage, wC = cfg.selfOptWeightEval;
    double wM = cfg.selfOptWeightMemory, wB = cfg.selfOptWeightBoundary;
    if (!cfg.selfOptBoundaryConstraints) wB = 0.0;
    if (cfg.selfOptParetoSelection == "accuracy") { wE *= 3.0; wS *= 0.4; wC *= 0.5; wM *= 0.5; wB *= 0.7; }
    else if (cfg.selfOptParetoSelection == "size") { wS *= 3.0; wM *= 2.0; wE *= 0.5; wC *= 0.5; wB *= 0.5; }
    else if (cfg.selfOptParetoSelection == "speed") { wC *= 3.0; wE *= 0.5; wS *= 0.5; wM *= 0.5; }
    else if (cfg.selfOptParetoSelection == "memory") { wM *= 3.0; wS *= 2.0; wE *= 0.5; wC *= 0.5; }
    double E = (double)st.maxError / std::max(targetErr, 1e-6f);
    double S = (double)st.serializedBytes / 256.0;
    double C = (double)st.evalCost / 16.0;
    double M = (double)st.serializedBytes / 256.0;
    double B = (double)st.boundaryError / std::max(targetErr, 1e-6f);
    return (float)(wE * E + wS * S + wC * C + wM * M + wB * B);
}

// ---------------- Modular candidate family interface ----------------
class CandidateFamily {
public:
    virtual ~CandidateFamily() = default;
    virtual const char* name() const = 0;
    virtual int typeId() const = 0;
    virtual const char* boundaryBehavior() const = 0;
    virtual const char* boundCapability() const = 0;
    virtual void generate(const FitContext& ctx, std::vector<RawCandidate>& out) const = 0;
};

class ConstantFamily final : public CandidateFamily {
public:
    const char* name() const override { return "constant"; }
    int typeId() const override { return SelfModelConstant; }
    const char* boundaryBehavior() const override { return "C0 via smooth octant blending"; }
    const char* boundCapability() const override { return "Lipschitz+covering"; }
    void generate(const FitContext& ctx, std::vector<RawCandidate>& out) const override {
        std::vector<double> c;
        if (!fitLS(ctx, 1, [](const FitSample&, double* row) { row[0] = 1.0; }, c)) return;
        SelfModel m; m.type = SelfModelConstant; m.coeff = {(float)c[0]};
        RawCandidate rc; rc.model = m; double sq = 0; for (auto& s : ctx.samples) { double e = s.residual - c[0]; sq += e * e; } rc.fitMetric = sq;
        out.push_back(rc);
    }
};

class LinearFamily final : public CandidateFamily {
public:
    const char* name() const override { return "linear"; }
    int typeId() const override { return SelfModelLinear; }
    const char* boundaryBehavior() const override { return "smooth local polynomial; blended at faces"; }
    const char* boundCapability() const override { return "Lipschitz+covering"; }
    void generate(const FitContext& ctx, std::vector<RawCandidate>& out) const override {
        if (!ctx.cfg->selfOptEnableLinear || ctx.cfg->selfOptPolynomialOrder < 1) return;
        std::vector<double> c;
        if (!fitLS(ctx, 4, [](const FitSample& s, double* row) {
                row[0] = 1.0; row[1] = s.u.x; row[2] = s.u.y; row[3] = s.u.z;
            }, c)) return;
        SelfModel m; m.type = SelfModelLinear;
        m.coeff.resize(4);
        for (int i = 0; i < 4; ++i) m.coeff[i] = (float)c[i];
        RawCandidate rc; rc.model = m; double sq = 0;
        for (auto& s : ctx.samples) { double e = s.residual - (c[0] + c[1]*s.u.x + c[2]*s.u.y + c[3]*s.u.z); sq += e*e; }
        rc.fitMetric = sq; out.push_back(rc);
    }
};

class QuadraticFamily final : public CandidateFamily {
public:
    const char* name() const override { return "quadratic"; }
    int typeId() const override { return SelfModelQuadratic; }
    const char* boundaryBehavior() const override { return "smooth local quadratic; blended at faces"; }
    const char* boundCapability() const override { return "Lipschitz+covering"; }
    void generate(const FitContext& ctx, std::vector<RawCandidate>& out) const override {
        if (!ctx.cfg->selfOptEnableQuadratic || ctx.cfg->selfOptPolynomialOrder < 2) return;
        std::vector<double> c;
        if (!fitLS(ctx, 10, [](const FitSample& s, double* row) {
                double x = s.u.x, y = s.u.y, z = s.u.z;
                row[0]=1.0; row[1]=x; row[2]=y; row[3]=z;
                row[4]=x*x; row[5]=x*y; row[6]=x*z; row[7]=y*y; row[8]=y*z; row[9]=z*z;
            }, c)) return;
        SelfModel m; m.type = SelfModelQuadratic;
        m.coeff.resize(10);
        for (int i = 0; i < 10; ++i) m.coeff[i] = (float)c[i];
        RawCandidate rc; rc.model = m; double sq = 0;
        for (auto& s : ctx.samples) {
            double e = s.residual - evalModelLocalU(m, s.u, ctx.half, ctx.expr, s.world, 2);
            sq += e * e;
        }
        rc.fitMetric = sq; out.push_back(rc);
    }
};

class SpectralFamily final : public CandidateFamily {
public:
    const char* name() const override { return "local-spectral-cosine"; }
    int typeId() const override { return SelfModelSpectral; }
    const char* boundaryBehavior() const override { return "smooth cosine sum; band truncation avoids edge leakage"; }
    const char* boundCapability() const override { return "Lipschitz+covering"; }
    void generate(const FitContext& ctx, std::vector<RawCandidate>& out) const override {
        if (!ctx.cfg->selfOptEnableSpectral || ctx.spectralBudgetEff < 2) return;
        int Kmax = std::min({ctx.spectralBudgetEff, kSpectralModes, 16});
        int ns = (int)ctx.samples.size();
        if (ns < 2) return;
        auto basis = [](const FitSample& s, int mode) {
            int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
            return std::cos((float)i * (kPi * 0.5f) * (s.u.x + 1.0f)) *
                   std::cos((float)j * (kPi * 0.5f) * (s.u.y + 1.0f)) *
                   std::cos((float)k * (kPi * 0.5f) * (s.u.z + 1.0f));
        };
        std::array<double, kSpectralModes> energy{};
        double totalSS = 0.0;
        for (int mode = 0; mode < kSpectralModes; ++mode) {
            double num = 0.0, den = 0.0;
            for (const auto& s : ctx.samples) {
                double b = basis(s, mode);
                num += b * s.residual; den += b * b;
                if (mode == 0) totalSS += (double)s.residual * s.residual;
            }
            energy[mode] = den > 1e-12 ? std::fabs(num / den) : 0.0;
        }
        std::vector<int> order;
        for (int mode = 1; mode < kSpectralModes; ++mode) {
            if (energy[mode] > 1e-7) order.push_back(mode);
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return energy[a] > energy[b]; });
        std::vector<int> chosen; chosen.push_back(0);
        for (int mode : order) { if ((int)chosen.size() >= Kmax) break; chosen.push_back(mode); }
        std::sort(chosen.begin(), chosen.end());
        int K = (int)chosen.size();
        std::vector<double> c;
        if (!fitLS(ctx, K, [&](const FitSample& s, double* row) {
                for (int i = 0; i < K; ++i) row[i] = basis(s, chosen[i]);
            }, c)) return;
        SelfModel m; m.type = SelfModelSpectral; m.modeMask = 0;
        m.coeff.resize(K);
        for (int i = 0; i < K; ++i) { m.coeff[i] = (float)c[i]; m.modeMask |= (1u << chosen[i]); }
        double explained = 0.0;
        for (int mode : chosen) {
            double num = 0.0, den = 0.0;
            for (const auto& s : ctx.samples) {
                double b = basis(s, mode); num += b * s.residual; den += b * b;
            }
            if (den > 1e-12) explained += num * num / den;
        }
        double predSq = std::max(0.0, totalSS - explained) / (double)ns;
        RawCandidate rc; rc.model = m; rc.spectralPredRms = (float)std::sqrt(predSq);
        double sq = 0.0;
        for (auto& s : ctx.samples) {
            double e = s.residual - evalModelLocalU(m, s.u, ctx.half, ctx.expr, s.world, 2);
            sq += e * e;
        }
        rc.fitMetric = sq; out.push_back(rc);
    }
};

class WaveletFamily final : public CandidateFamily {
public:
    const char* name() const override { return "wavelet-haar-trilinear"; }
    int typeId() const override { return SelfModelWavelet; }
    const char* boundaryBehavior() const override { return "multilinear/Haar cell; continuous by trilinear basis and blending"; }
    const char* boundCapability() const override { return "Lipschitz+covering"; }
    void generate(const FitContext& ctx, std::vector<RawCandidate>& out) const override {
        if (!ctx.cfg->selfOptEnableWavelet || ctx.waveletBudgetEff < 1) return;
        int Kmax = std::min(ctx.waveletBudgetEff, kWaveletModes);
        int ns = (int)ctx.samples.size();
        if (ns < 1) return;
        auto basis = [](const FitSample& s, int mode) {
            double b = 1.0;
            if (mode & 1) b *= s.u.x;
            if (mode & 2) b *= s.u.y;
            if (mode & 4) b *= s.u.z;
            return b;
        };
        std::array<double, kWaveletModes> energy{};
        for (int mode = 0; mode < kWaveletModes; ++mode) {
            double num = 0.0, den = 0.0;
            for (const auto& s : ctx.samples) {
                double b = basis(s, mode); num += b * s.residual; den += b * b;
            }
            energy[mode] = den > 1e-12 ? std::fabs(num / den) : 0.0;
        }
        std::vector<int> order;
        for (int mode = 1; mode < kWaveletModes; ++mode) if (energy[mode] > 1e-8) order.push_back(mode);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return energy[a] > energy[b]; });
        std::vector<int> chosen; chosen.push_back(0);
        for (int mode : order) { if ((int)chosen.size() >= Kmax) break; chosen.push_back(mode); }
        std::sort(chosen.begin(), chosen.end());
        int K = (int)chosen.size();
        std::vector<double> c;
        if (!fitLS(ctx, K, [&](const FitSample& s, double* row) {
                for (int i = 0; i < K; ++i) row[i] = basis(s, chosen[i]);
            }, c)) return;
        SelfModel m; m.type = SelfModelWavelet; m.modeMask = 0;
        m.coeff.resize(K);
        for (int i = 0; i < K; ++i) { m.coeff[i] = (float)c[i]; m.modeMask |= (1u << chosen[i]); }
        RawCandidate rc; rc.model = m; double sq = 0;
        for (auto& s : ctx.samples) {
            double e = s.residual - evalModelLocalU(m, s.u, ctx.half, ctx.expr, s.world, 2);
            sq += e * e;
        }
        rc.fitMetric = sq; out.push_back(rc);
    }
};

// Primitive parameter layouts: theta = [cx,cy,cz, shape params...]
void primitiveThetaInit(int type, float estR, std::vector<float>& th) {
    switch (type) {
        case (int)PrimType::Sphere: th = {0,0,0, estR}; break;
        case (int)PrimType::Ellipsoid: th = {0,0,0, estR, estR, estR}; break;
        case (int)PrimType::Box: th = {0,0,0, estR, estR, estR}; break;
        case (int)PrimType::RoundedBox: th = {0,0,0, estR, estR, estR, 0.12f}; break;
        case (int)PrimType::Capsule: th = {0,0,0, estR * 0.75f, estR * 0.45f}; break;
        case (int)PrimType::Cylinder: th = {0,0,0, estR * 0.7f, estR * 0.55f}; break;
        case (int)PrimType::Cone: th = {0,0,0, estR * 0.8f, estR * 0.55f, estR * 0.2f}; break;
        case (int)PrimType::Torus: th = {0,0,0, estR * 0.8f, estR * 0.35f}; break;
        default: th = {0,0,0, estR}; break;
    }
}

float primitiveThetaBound(int type, int d, float val) {
    if (d < 3) return std::clamp(val, -0.8f, 0.8f);
    int sd = d - 3;
    switch (type) {
        case (int)PrimType::Sphere: return std::clamp(val, 0.03f, 2.2f);
        case (int)PrimType::Ellipsoid:
        case (int)PrimType::Box: return std::clamp(val, 0.03f, 2.2f);
        case (int)PrimType::RoundedBox:
            if (sd < 3) return std::clamp(val, 0.05f, 2.2f);
            return std::clamp(val, 0.005f, 0.45f);
        case (int)PrimType::Capsule:
        case (int)PrimType::Cylinder:
            return std::clamp(val, 0.02f, 2.2f);
        case (int)PrimType::Cone:
            if (sd < 2) return std::clamp(val, 0.03f, 2.2f);
            return std::clamp(val, 0.01f, 1.5f);
        case (int)PrimType::Torus:
            if (sd == 0) return std::clamp(val, 0.05f, 1.8f);
            return std::clamp(val, 0.02f, 1.0f);
        default: return val;
    }
}

float primitiveThetaSdf(int type, const std::vector<float>& th, const Vec3& u) {
    Vec3 q{u.x - th[0], u.y - th[1], u.z - th[2]};
    float p[8] = {0,0,0,0,0,0,0,0};
    switch (type) {
        case (int)PrimType::Sphere: p[0] = th[3]; break;
        case (int)PrimType::Ellipsoid: p[0] = th[3]; p[1] = th[4]; p[2] = th[5]; break;
        case (int)PrimType::Box: p[0] = th[3]; p[1] = th[4]; p[2] = th[5]; break;
        case (int)PrimType::RoundedBox: p[0] = th[3]; p[1] = th[4]; p[2] = th[5]; p[3] = th[6]; break;
        case (int)PrimType::Capsule: p[0] = th[3]; p[1] = th[4]; break;
        case (int)PrimType::Cylinder: p[0] = th[3]; p[1] = th[4]; break;
        case (int)PrimType::Cone: p[0] = th[3]; p[1] = th[4]; p[2] = th[5]; break;
        case (int)PrimType::Torus: p[0] = th[3]; p[1] = th[4]; break;
        default: return 0.0f;
    }
    return evalLocalPrimitiveRaw(type, p, q);
}

bool fitPrimitiveTheta(const FitContext& ctx, int type, std::vector<float> theta, float half,
                       const std::vector<float>& y, float& outScale, float& outBias, double& outSSE) {
    int ns = (int)ctx.samples.size();
    if (ns < 2) return false;
    double aa = 0.0, ab = 0.0, bb = 0.0, ay = 0.0, by = 0.0;
    std::vector<double> pvals(ns);
    for (int i = 0; i < ns; ++i) {
        float pv = primitiveThetaSdf(type, theta, ctx.samples[i].u);
        if (!std::isfinite(pv)) return false;
        double a = (double)half * pv;
        double yi = y[i];
        pvals[i] = a;
        aa += a * a; ab += a; bb += 1.0; ay += a * yi; by += yi;
    }
    double det = aa * bb - ab * ab;
    if (std::fabs(det) < 1e-12) return false;
    double s = (ay * bb - by * ab) / det;
    double bias = (by * aa - ay * ab) / det;
    if (!std::isfinite(s) || !std::isfinite(bias) || std::fabs(s) > 50.0) return false;
    double sse = 0.0;
    for (int i = 0; i < ns; ++i) {
        double e = y[i] - (s * pvals[i] + bias);
        sse += e * e;
    }
    outScale = (float)s; outBias = (float)bias; outSSE = sse;
    return std::isfinite(sse);
}

void buildPrimitiveCoeff(int type, const std::vector<float>& theta, float scale, float bias, std::vector<float>& coeff) {
    coeff.assign(13, 0.0f);
    float p[8] = {0,0,0,0,0,0,0,0};
    switch (type) {
        case (int)PrimType::Sphere: p[0] = theta[3]; break;
        case (int)PrimType::Ellipsoid:
            p[0] = theta[3]; p[1] = theta[4]; p[2] = theta[5];
            for (int k = 0; k < 3; ++k) p[4 + k] = 1.0f / std::max(theta[3 + k], 1e-4f);
            break;
        case (int)PrimType::Box: p[0] = theta[3]; p[1] = theta[4]; p[2] = theta[5]; break;
        case (int)PrimType::RoundedBox: p[0] = theta[3]; p[1] = theta[4]; p[2] = theta[5]; p[3] = theta[6]; break;
        case (int)PrimType::Capsule: p[0] = theta[3]; p[1] = theta[4]; break;
        case (int)PrimType::Cylinder: p[0] = theta[3]; p[1] = theta[4]; break;
        case (int)PrimType::Cone: p[0] = theta[3]; p[1] = theta[4]; p[2] = theta[5]; break;
        case (int)PrimType::Torus: p[0] = theta[3]; p[1] = theta[4]; break;
        default: break;
    }
    for (int i = 0; i < 8; ++i) coeff[i] = p[i];
    coeff[8] = theta[0]; coeff[9] = theta[1]; coeff[10] = theta[2];
    coeff[11] = scale; coeff[12] = bias;
}

// Fit one local primitive type to explicit residual values y (same ordering as ctx.samples).
bool fitLocalPrimitiveType(const FitContext& ctx, int type, const std::vector<float>& y,
                           int iterations, SelfModel& outModel, double& sseOut) {
    if (type == (int)PrimType::Plane) {
        std::vector<double> c;
        if (!fitLS(ctx, 4, [](const FitSample& s, double* row) {
                row[0]=1.0; row[1]=s.u.x; row[2]=s.u.y; row[3]=s.u.z;
            }, c, 1e-8, &y)) return false;
        double gn = std::sqrt(c[1]*c[1] + c[2]*c[2] + c[3]*c[3]);
        if (gn < 1e-6) return false;
        float nx = (float)(c[1] / gn), ny = (float)(c[2] / gn), nz = (float)(c[3] / gn);
        float offset = (float)(-c[0] / gn);
        float scale = (float)(gn / std::max(ctx.half, 1e-8f));
        outModel = SelfModel();
        outModel.type = SelfModelPrimitive; outModel.primType = type;
        outModel.coeff.assign(13, 0.0f);
        outModel.coeff[0] = nx; outModel.coeff[1] = ny; outModel.coeff[2] = nz; outModel.coeff[3] = offset;
        outModel.coeff[11] = scale; outModel.coeff[12] = 0.0f;
        double sse = 0.0;
        for (size_t i = 0; i < ctx.samples.size(); ++i) {
            float pv = evalModelLocalU(outModel, ctx.samples[i].u, ctx.half, ctx.expr, ctx.samples[i].world, 2);
            double e = (double)y[i] - pv; sse += e * e;
        }
        sseOut = sse;
        return std::isfinite(sse);
    }
    float estR = 0.5f;
    // Estimate a characteristic local radius from zero crossings along the coordinate axes.
    std::vector<float> crossings;
    for (int axis = 0; axis < 3; ++axis) {
        std::vector<std::pair<float, float>> line;
        for (const auto& s : ctx.samples) {
            if (axis == 0 && std::fabs(s.u.y) < 1e-4f && std::fabs(s.u.z) < 1e-4f) line.push_back({s.u.x, s.residual});
            if (axis == 1 && std::fabs(s.u.x) < 1e-4f && std::fabs(s.u.z) < 1e-4f) line.push_back({s.u.y, s.residual});
            if (axis == 2 && std::fabs(s.u.x) < 1e-4f && std::fabs(s.u.y) < 1e-4f) line.push_back({s.u.z, s.residual});
        }
        std::sort(line.begin(), line.end());
        for (size_t i = 0; i + 1 < line.size(); ++i) {
            if ((line[i].second <= 0.0f && line[i + 1].second > 0.0f) || (line[i].second >= 0.0f && line[i + 1].second < 0.0f)) {
                float t = std::fabs(line[i].second) / (std::fabs(line[i].second) + std::fabs(line[i + 1].second) + 1e-12f);
                float ucross = line[i].first + t * (line[i + 1].first - line[i].first);
                if (std::fabs(ucross) > 0.05f && std::fabs(ucross) < 1.2f) crossings.push_back(std::fabs(ucross));
            }
        }
    }
    if (!crossings.empty()) {
        double sum = 0.0; for (float v : crossings) sum += v;
        estR = (float)(sum / (double)crossings.size());
        estR = std::clamp(estR, 0.08f, 1.4f);
    }
    std::vector<float> theta;
    primitiveThetaInit(type, estR, theta);
    int dim = (int)theta.size();
    float step = 0.42f;
    float bestScale = 1.0f, bestBias = 0.0f; double bestSSE = 1e30;
    if (!fitPrimitiveTheta(ctx, type, theta, ctx.half, y, bestScale, bestBias, bestSSE)) return false;
    int iters = std::clamp(iterations, 1, 8);
    for (int it = 0; it < iters; ++it) {
        bool improved = false;
        for (int d = 0; d < dim; ++d) {
            for (int sgn = 0; sgn < 2; ++sgn) {
                std::vector<float> cand = theta;
                cand[d] = primitiveThetaBound(type, d, theta[d] + (sgn == 0 ? step : -step));
                if (std::fabs(cand[d] - theta[d]) < 1e-6f) continue;
                float sc = 1.0f, bi = 0.0f; double sse = 1e30;
                if (fitPrimitiveTheta(ctx, type, cand, ctx.half, y, sc, bi, sse) && sse < bestSSE * (1.0 - 1e-6)) {
                    theta = cand; bestScale = sc; bestBias = bi; bestSSE = sse; improved = true; break;
                }
            }
        }
        if (!improved) step *= 0.5f;
        if (step < 0.02f) break;
    }
    outModel = SelfModel();
    outModel.type = SelfModelPrimitive;
    outModel.primType = type;
    buildPrimitiveCoeff(type, theta, bestScale, bestBias, outModel.coeff);
    for (float v : outModel.coeff) if (!std::isfinite(v)) return false;
    sseOut = bestSSE;
    return std::isfinite(bestSSE);
}

class PrimitiveFamily final : public CandidateFamily {
public:
    const char* name() const override { return "local-analytical-primitive"; }
    int typeId() const override { return SelfModelPrimitive; }
    const char* boundaryBehavior() const override { return "local transformed primitive; smooth blending at faces"; }
    const char* boundCapability() const override { return "Lipschitz+covering (analytic primitive Lip bound)"; }
    void generate(const FitContext& ctx, std::vector<RawCandidate>& out) const override {
        if (!ctx.cfg->selfOptEnablePrimitives || ctx.cfg->selfOptMaxPrimitives <= 0) return;
        if (ctx.depth > ctx.cfg->selfOptPrimitiveMaxDepth) return;
        int ns = (int)ctx.samples.size();
        std::vector<float> y(ns);
        for (int i = 0; i < ns; ++i) y[i] = ctx.samples[i].residual;
        std::vector<RawCandidate> fits;
        const int types[] = { (int)PrimType::Sphere, (int)PrimType::Ellipsoid, (int)PrimType::Box,
                              (int)PrimType::RoundedBox, (int)PrimType::Capsule, (int)PrimType::Cylinder,
                              (int)PrimType::Cone, (int)PrimType::Torus, (int)PrimType::Plane };
        for (int type : types) {
            SelfModel m; double sse = 1e30;
            if (fitLocalPrimitiveType(ctx, type, y, ctx.cfg->selfOptFittingIterations, m, sse)) {
                RawCandidate rc; rc.model = m; rc.fitMetric = sse; fits.push_back(rc);
            }
        }
        std::sort(fits.begin(), fits.end(), [](const RawCandidate& a, const RawCandidate& b) { return a.fitMetric < b.fitMetric; });
        int keep = std::min((int)fits.size(), std::max(1, ctx.cfg->selfOptMaxPrimitives));
        for (int i = 0; i < keep; ++i) out.push_back(fits[i]);
    }
};

class ComposedFamily final : public CandidateFamily {
public:
    const char* name() const override { return "composed-analytical"; }
    int typeId() const override { return SelfModelComposed; }
    const char* boundaryBehavior() const override { return "composition of two local primitives (sum/union/smooth/intersection); blended"; }
    const char* boundCapability() const override { return "Lipschitz+covering (CSG primitive bounds)"; }
    void generate(const FitContext& ctx, std::vector<RawCandidate>& out) const override {
        if (!ctx.cfg->selfOptEnableComposed || ctx.depth > ctx.cfg->selfOptPrimitiveMaxDepth) return;
        if (!ctx.seedPrimitive) return;
        const RawCandidate& seed = *ctx.seedPrimitive;
        int ns = (int)ctx.samples.size();
        std::vector<float> rem(ns);
        for (int i = 0; i < ns; ++i) {
            float v1 = evalModelWorldCpu(seed.model, ctx.center, ctx.half, ctx.samples[i].world, ctx.expr, 2);
            rem[i] = ctx.samples[i].residual - v1;
        }
        FitContext ctx2 = ctx;
        for (int i = 0; i < ns; ++i) ctx2.samples[i].residual = rem[i];
        std::vector<float> y(ns);
        for (int i = 0; i < ns; ++i) y[i] = rem[i];
        int ptypes[] = { (int)PrimType::Sphere, (int)PrimType::Box, (int)PrimType::Plane, (int)PrimType::RoundedBox };
        SelfModel best2; double bestSSE = 1e30; bool have = false;
        for (int type : ptypes) {
            SelfModel m2; double sse = 1e30;
            if (fitLocalPrimitiveType(ctx2, type, y, std::min(2, ctx.cfg->selfOptFittingIterations), m2, sse)) {
                if (!have || sse < bestSSE) { best2 = m2; bestSSE = sse; have = true; }
            }
        }
        if (!have) return;
        const int ops[] = {0, 1, 2};
        double bestSSEop = 1e30; SelfModel bestComposed; bool haveOp = false;
        for (int op : ops) {
            SelfModel m; m.type = SelfModelComposed;
            m.primType = seed.model.primType; m.primType2 = best2.primType; m.compOp = op;
            m.coeff = seed.model.coeff;
            m.coeff.insert(m.coeff.end(), best2.coeff.begin(), best2.coeff.end());
            m.coeff.push_back(0.05f);
            double sse = 0.0;
            for (int i = 0; i < ns; ++i) {
                float v = evalModelWorldCpu(m, ctx.center, ctx.half, ctx.samples[i].world, ctx.expr, 2);
                double e = (double)ctx.samples[i].residual - v; sse += e * e;
                if (!std::isfinite(sse)) { sse = 1e30; break; }
            }
            if (!haveOp || sse < bestSSEop) { bestComposed = m; bestSSEop = sse; haveOp = true; }
        }
        if (haveOp) {
            RawCandidate rc; rc.model = bestComposed; rc.fitMetric = bestSSEop;
            out.push_back(rc);
        }
    }
};

class ExpressionFamily final : public CandidateFamily {
public:
    const char* name() const override { return "analytical-root-expression"; }
    int typeId() const override { return SelfModelExpression; }
    const char* boundaryBehavior() const override { return "global left-deep CSG chain; smooth per evaluator"; }
    const char* boundCapability() const override { return "empirical-only (no formal bound)"; }
    void generate(const FitContext& ctx, std::vector<RawCandidate>& out) const override {
        if (!ctx.cfg->selfOptEnableExpression || ctx.depth != 0 || !ctx.expr || ctx.expr->empty()) return;
        SelfModel m; m.type = SelfModelExpression; m.flags |= SelfFlagEmpiricalOnly;
        RawCandidate rc; rc.model = m;
        double sq = 0.0;
        for (auto& s : ctx.samples) {
            double e = s.residual - evalExpressionCpu(*ctx.expr, s.world); sq += e * e;
        }
        rc.fitMetric = sq; out.push_back(rc);
    }
};

// ---------------- Hierarchy builder / optimizer ----------------
struct BuildNode {
    Vec3 center{};
    float half = 0.0f;
    int parent = -1;
    int firstChild = -1;
    int depth = 0;
    bool leaf = true;
    bool mirrorSkip = false;
    bool depthLimited = false;
    bool budgetLimited = false;
    bool currentDecisionLimited = false;
    SelfModel model;
    uint32_t flags = 0;
    int candidateCount = 0;
    int paretoCount = 0;
    int decisionCode = kDecisionLeaf;
    int boundType = 0; // 0 empirical, 1 Lipschitz+covering certified
    float empError = 0.0f;
    float rmsError = 0.0f;
    float certifiedBound = 0.0f;
    float totalLip = 0.0f;
    float parentEmpError = 0.0f;
    float parentCertBound = 0.0f;
    float boundaryError = 0.0f;
    float fieldLip = 1.0f;
    float evalCost = 0.0f;
    float minAbsSample = 0.0f;
    float fitTimeLocal = 0.0f;
};

struct SharedKey {
    int type = 0, quantBits = 0, coeffCount = 0;
    uint32_t aux = 0, stepBits = 0;
    std::vector<int32_t> q;
    std::vector<uint32_t> fbits;
    bool operator==(const SharedKey& o) const {
        return type == o.type && quantBits == o.quantBits && coeffCount == o.coeffCount &&
               aux == o.aux && stepBits == o.stepBits && q == o.q && fbits == o.fbits;
    }
};
struct SharedKeyHash {
    size_t operator()(const SharedKey& k) const {
        size_t h = 1469598103934665603ull;
        auto mix = [&](uint64_t v) { h ^= (size_t)v; h *= 1099511628211ull; };
        mix((uint64_t)k.type); mix((uint64_t)k.quantBits); mix((uint64_t)k.coeffCount);
        mix((uint64_t)k.aux); mix((uint64_t)k.stepBits);
        for (int32_t v : k.q) mix((uint64_t)(uint32_t)v);
        for (uint32_t v : k.fbits) mix((uint64_t)v);
        return h;
    }
};

struct Builder {
    GpuReference& ref;
    const std::vector<float>& grid;
    int dim;
    Vec3 gridMin, gridMax;
    const CompressionConfig& cfg;
    const Expression& expr;
    const SymmetryInfo& sym;
    const SpectralInfo& spectral;
    SelfOptimizingBuildResult& out;

    int maxDepth;
    int maxLods;
    std::vector<int> lodDepth;
    float targetErr;
    int quantBits;
    int64_t memoryBudget;
    float blendDelta;
    double Lref = 1.0;
    int spectralBudgetEff = 8;
    int waveletBudgetEff = 8;
    bool foldApplied = false;
    Vec3 foldNormal{1,0,0};
    float foldOffset = 0.0f;
    bool usesExpression = false;
    bool budgetExhausted = false;
    bool timeAborted = false;
    std::string globalStatus = "bounded_dp";
    uint64_t exprBytes = 0;

    int nodeLimit = 60000;
    int64_t projectedFixedBytes = 0; // sum of octree+descriptor+bounds for existing nodes
    uint64_t projectedCoeffWords = 0;
    uint64_t candidateEvaluations = 0;
    uint64_t paretoFrontierTotal = 0;
    uint64_t globalTryCount = 0;
    double tStart = 0.0, tFit = 0.0, tOptimize = 0.0;
    double spectralPredAbsSum = 0.0;
    int spectralPredCount = 0;
    std::vector<BuildNode> nodes;

    std::array<float, kLatticeN> lu{};
    std::array<Vec3, kLatticePts> luv{};
    std::array<std::array<float, kPolyTerms>, kLatticePts> polyBasis{};
    std::array<std::array<float, kSpectralModes>, kLatticePts> cosBasis{};
    std::array<std::array<float, kWaveletModes>, kLatticePts> wavBasis{};
    std::array<std::array<int, 3>, kSpectralModes> modes{};

    Builder(GpuReference& r, const CompressionConfig& c, const Expression& e, const SymmetryInfo& s,
            const SpectralInfo& sp, SelfOptimizingBuildResult& o)
        : ref(r), grid(r.gridHostCache), dim(r.gridDim), gridMin(r.gridMin), gridMax(r.gridMax),
          cfg(c), expr(e), sym(s), spectral(sp), out(o) {
        maxDepth = std::clamp(cfg.selfOptMaxDepth > 0 ? cfg.selfOptMaxDepth : cfg.maxOctreeDepth, 1, 8);
        maxLods = std::clamp(cfg.maxLods, 1, maxDepth + 1);
        if (maxLods <= 1) lodDepth = {maxDepth};
        else {
            lodDepth.resize(maxLods);
            for (int k = 0; k < maxLods; ++k) {
                lodDepth[k] = std::clamp((int)std::lround((double)k * maxDepth / std::max(1, maxLods - 1)), 0, maxDepth);
            }
            lodDepth[0] = 0; lodDepth.back() = maxDepth;
            for (int k = 1; k < maxLods; ++k) if (lodDepth[k] <= lodDepth[k - 1]) lodDepth[k] = std::min(maxDepth, lodDepth[k - 1] + 1);
            for (int k = maxLods - 2; k >= 0; --k) if (lodDepth[k] >= lodDepth[k + 1]) lodDepth[k] = std::max(0, lodDepth[k + 1] - 1);
        }
        targetErr = std::max(1e-5f, cfg.selfOptErrorTarget);
        quantBits = cfg.selfOptQuantBits;
        if (quantBits != 8 && quantBits != 16 && quantBits != 32) quantBits = 16;
        memoryBudget = cfg.selfOptMemoryBudgetBytes > 0 ? cfg.selfOptMemoryBudgetBytes : (int64_t)1 << 60;
        blendDelta = cfg.selfOptBlendDelta;
        nodeLimit = std::max(1, cfg.selfOptMaxNodes);
        exprBytes = expr.defs.size() * 40 + expr.insts.size() * 76 + expr.ops.size() * 16;
        foldApplied = sym.enabled && sym.reflection && sym.foldApplied;
        foldNormal = sym.mirrorNormal;
        foldOffset = sym.mirrorOffset;
        spectralBudgetEff = cfg.selfOptEnableSpectral ? std::max(0, cfg.selfOptSpectralBudget) : 0;
        if (spectral.enabled && spectral.fftComputed && spectralBudgetEff > 1) {
            float g = std::clamp(1.0f - 0.5f * (spectral.spectralCentroid + spectral.highFreqRatio), 0.25f, 1.0f);
            spectralBudgetEff = std::max(1, (int)std::lround((float)spectralBudgetEff * g));
        }
        waveletBudgetEff = cfg.selfOptEnableWavelet ? std::max(0, std::min(cfg.selfOptWaveletBudget, kWaveletModes)) : 0;
        precompute();
        computeLref();
    }

    void precompute() {
        for (int i = 0; i < kLatticeN; ++i) lu[i] = -1.0f + 2.0f * (float)i / (float)(kLatticeN - 1);
        int idx = 0;
        for (int iz = 0; iz < kLatticeN; ++iz) for (int iy = 0; iy < kLatticeN; ++iy) for (int ix = 0; ix < kLatticeN; ++ix) {
            float x = lu[ix], y = lu[iy], z = lu[iz];
            luv[idx] = {x, y, z};
            auto& b = polyBasis[idx];
            b[0] = 1.0f; b[1] = x; b[2] = y; b[3] = z;
            b[4] = x*x; b[5] = x*y; b[6] = x*z; b[7] = y*y; b[8] = y*z; b[9] = z*z;
            auto& w = wavBasis[idx];
            w[0] = 1.0f; w[1] = x; w[2] = y; w[3] = x*y; w[4] = z; w[5] = x*z; w[6] = y*z; w[7] = x*y*z;
            ++idx;
        }
        for (int mode = 0; mode < kSpectralModes; ++mode) {
            int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
            modes[mode] = {i, j, k};
            for (int s = 0; s < kLatticePts; ++s) {
                float x = luv[s].x, y = luv[s].y, z = luv[s].z;
                cosBasis[s][mode] = std::cos((float)i * (kPi * 0.5f) * (x + 1.0f)) *
                                    std::cos((float)j * (kPi * 0.5f) * (y + 1.0f)) *
                                    std::cos((float)k * (kPi * 0.5f) * (z + 1.0f));
            }
        }
    }

    void computeLref() {
        float h = (gridMax.x - gridMin.x) / (float)(dim - 1);
        float maxDx = 0, maxDy = 0, maxDz = 0;
        for (int z = 0; z < dim; ++z) for (int y = 0; y < dim; ++y) for (int x = 0; x < dim; ++x) {
            size_t i0 = ((size_t)z * dim + y) * dim + x;
            float v = grid[i0];
            if (x + 1 < dim) maxDx = std::max(maxDx, std::fabs(grid[i0 + 1] - v) / h);
            if (y + 1 < dim) maxDy = std::max(maxDy, std::fabs(grid[i0 + dim] - v) / h);
            if (z + 1 < dim) maxDz = std::max(maxDz, std::fabs(grid[i0 + (size_t)dim * dim] - v) / h);
        }
        Lref = std::sqrt((double)maxDx * maxDx + (double)maxDy * maxDy + (double)maxDz * maxDz);
        if (!std::isfinite(Lref) || Lref < 1.0) Lref = 1.0;
    }

    Vec3 foldPoint(const Vec3& p) const {
        if (!foldApplied) return p;
        float sd = dot3(p, foldNormal) - foldOffset;
        if (sd < 0.0f) return p - foldNormal * (2.0f * sd);
        return p;
    }
    bool isNegativeSide(const Vec3& p) const {
        return foldApplied && (dot3(p, foldNormal) - foldOffset) < -1e-7f;
    }
    inline float sampleRef(const Vec3& p) {
        return ref.sampleGridCPU(foldApplied ? foldPoint(p) : p);
    }

    float evalAncestors(const std::vector<int>& ancestors, const Vec3& worldP) {
        Vec3 p = foldApplied ? foldPoint(worldP) : worldP;
        float sum = 0.0f;
        for (int ai : ancestors) {
            const auto& an = nodes[ai];
            sum += evalModelWorldCpu(an.model, an.center, an.half, p, &expr, 2);
        }
        return sum;
    }

    int64_t projectedBytesFor(bool withCandidateExpr, uint64_t addFixed, uint64_t addCoeffWords) const {
        int64_t b = 1024;
        if (withCandidateExpr && !expr.empty()) b += (int64_t)exprBytes;
        b += (int64_t)(projectedFixedBytes + addFixed);
        b += 64; // FLDD 16-word header
        b += (int64_t)(projectedCoeffWords + addCoeffWords) * 4;
        return b;
    }
    int64_t fixedBytesPerNode() const { return 52 + 6 * maxLods + kSelfDescWords * 4; }

    void addNodeAccounting(const BuildNode& n) {
        projectedFixedBytes += fixedBytesPerNode();
        projectedCoeffWords += (uint64_t)coeffWordsFor((int)n.model.coeff.size(), n.model.quantBits);
    }
    void removeLastNodes(size_t oldSize, int64_t oldFixed, uint64_t oldCoeff, bool oldUsesExpr) {
        nodes.resize(oldSize);
        projectedFixedBytes = oldFixed;
        projectedCoeffWords = oldCoeff;
        usesExpression = oldUsesExpr;
    }

    bool canFitNewModel(const SelfModel& model) const {
        uint64_t addWords = (uint64_t)coeffWordsFor((int)model.coeff.size(), model.quantBits);
        bool ne = usesExpression || model.type == SelfModelExpression;
        int64_t total = projectedBytesFor(ne, 0, addWords);
        return total <= memoryBudget;
    }

    void chooseModelForExistingNode(int idx, const SelfModel& newModel) {
        auto& n = nodes[idx];
        uint64_t oldWords = (uint64_t)coeffWordsFor((int)n.model.coeff.size(), n.model.quantBits);
        int64_t newWords = coeffWordsFor((int)newModel.coeff.size(), newModel.quantBits);
        projectedCoeffWords = projectedCoeffWords - oldWords + (uint64_t)std::max<int64_t>(newWords, 0);
        n.model = newModel;
        if (newModel.type == SelfModelExpression) usesExpression = true;
    }

    // Evaluate all generated candidates, compute Pareto frontier and objective.
    void evaluateCandidates(std::vector<RawCandidate>& raw, const FitContext& ctx, std::vector<EvaluatedCandidate>& evals) {
        int maxC = std::max(1, cfg.selfOptMaxCandidatesPerRegion);
        int evalBudget = std::max(1, cfg.selfOptCandidateEvalBudget);
        // Evaluate at most maxCandidatesPerRegion candidates (keep generation order; simple families first).
        int cnt = 0;
        for (auto& rc : raw) {
            if (cnt >= maxC) break;
            if (candidateEvaluations >= (uint64_t)evalBudget) { budgetExhausted = true; globalStatus = "bounded_heuristic"; break; }
            double t0 = nowSeconds();
            SelfModel m = rc.model;
            quantizeModel(m, quantBits);
            if (m.type == SelfModelExpression) {
                m.flags |= SelfFlagEmpiricalOnly;
                m.lip = modelLipBound(m, ctx.half, &expr);
            } else {
                m.lip = modelLipBound(m, ctx.half, &expr);
            }
            CandidateStats st = evaluateCandidate(m, ctx, (float)fixedBytesPerNode());
            st.spectralPredRms = rc.spectralPredRms;
            if (m.type == SelfModelSpectral) {
                double diff = std::fabs((double)rc.spectralPredRms - (double)st.rmsError);
                if (std::isfinite(diff)) { spectralPredAbsSum += diff; spectralPredCount++; }
            }
            st.objective = computeObjective(st, targetErr, cfg);
            candidateEvaluations++;
            cnt++;
            tFit += nowSeconds() - t0;
            EvaluatedCandidate ec; ec.model = m; ec.st = st;
            evals.push_back(ec);
        }
        // Pareto frontier in (maxError, serializedBytes, evalCost, boundaryError) minimizing all.
        int ne = (int)evals.size();
        for (int i = 0; i < ne; ++i) {
            bool dominated = false;
            for (int j = 0; j < ne; ++j) {
                if (i == j) continue;
                const auto& a = evals[i].st; const auto& b = evals[j].st;
                bool jBetterOrEq = b.maxError <= a.maxError + 1e-9f && b.serializedBytes <= a.serializedBytes + 1e-6f &&
                                   b.evalCost <= a.evalCost + 1e-6f && b.boundaryError <= a.boundaryError + 1e-9f;
                bool jStrict = b.maxError < a.maxError - 1e-9f || b.serializedBytes < a.serializedBytes - 1e-6f ||
                               b.evalCost < a.evalCost - 1e-6f || b.boundaryError < a.boundaryError - 1e-9f;
                if (jBetterOrEq && jStrict) { dominated = true; break; }
            }
            evals[i].st.pareto = !dominated;
        }
        int paretoCount = 0;
        for (auto& e : evals) if (e.st.pareto) paretoCount++;
        paretoFrontierTotal += (uint64_t)paretoCount;
        // store counts temporarily in ctx? caller needs; return via member? We'll compute in buildNode from evals.
        (void)paretoCount;
    }

    int pickBestValidLeaf(const std::vector<EvaluatedCandidate>& evals) const {
        int best = -1; float bestJ = 1e30f;
        for (size_t i = 0; i < evals.size(); ++i) {
            if (!evals[i].st.validLeaf) continue;
            if (evals[i].st.objective < bestJ) { bestJ = evals[i].st.objective; best = (int)i; }
        }
        return best;
    }
    int pickBestHardValid(const std::vector<EvaluatedCandidate>& evals) const {
        int best = -1; float bestJ = 1e30f;
        for (size_t i = 0; i < evals.size(); ++i) {
            if (!evals[i].st.hardValid) continue;
            if (evals[i].st.objective < bestJ) { bestJ = evals[i].st.objective; best = (int)i; }
        }
        return best;
    }
    int pickCheapestValid(const std::vector<EvaluatedCandidate>& evals, int excludeIdx) const {
        int best = -1; float bestBytes = 1e30f; float bestErr = 1e30f;
        for (size_t i = 0; i < evals.size(); ++i) {
            if ((int)i == excludeIdx || !evals[i].st.hardValid) continue;
            float b = evals[i].st.serializedBytes;
            if (b < bestBytes - 1e-3f || (std::fabs(b - bestBytes) <= 1e-3f && evals[i].st.maxError < bestErr)) {
                best = (int)i; bestBytes = b; bestErr = evals[i].st.maxError;
            }
        }
        return best;
    }
    int pickBestError(const std::vector<EvaluatedCandidate>& evals) const {
        int best = -1; float bestE = 1e30f;
        for (size_t i = 0; i < evals.size(); ++i) {
            if (!evals[i].st.hardValid) continue;
            if (evals[i].st.maxError < bestE || (std::fabs(evals[i].st.maxError - bestE) < 1e-9f && evals[i].st.objective < (best >= 0 ? evals[best].st.objective : 1e30f))) {
                bestE = evals[i].st.maxError; best = (int)i;
            }
        }
        if (best < 0) {
            bestE = 1e30f;
            for (size_t i = 0; i < evals.size(); ++i) {
                if (evals[i].st.maxError < bestE) { bestE = evals[i].st.maxError; best = (int)i; }
            }
        }
        return best;
    }

    int pickFittingCandidate(int idx, std::vector<EvaluatedCandidate>& evals, int desired, const FitContext& ctx) {
        float evalBudget = cfg.selfOptEvalCostBudget;
        auto fitsEval = [&](const EvaluatedCandidate& ec) {
            return evalBudget <= 0.0f || ctx.ancestorEvalCost + ec.st.evalCost <= evalBudget;
        };
        if (desired >= 0 && desired < (int)evals.size() && canFitNewModel(evals[desired].model) && fitsEval(evals[desired])) return desired;
        int best = -1; float bestObj = 1e30f;
        for (int i = 0; i < (int)evals.size(); ++i) {
            if (!evals[i].st.hardValid) continue;
            if (!canFitNewModel(evals[i].model) || !fitsEval(evals[i])) continue;
            if (evals[i].st.objective < bestObj) { bestObj = evals[i].st.objective; best = i; }
        }
        if (best >= 0) {
            if (nodes[idx].currentDecisionLimited) nodes[idx].budgetLimited = true;
            return best;
        }
        // If only the GPU evaluation-cost budget blocked all preferred candidates, choose the
        // cheapest valid candidate and flag the region as budget constrained.
        int cheapestEval = -1; float minEval = 1e30f;
        for (int i = 0; i < (int)evals.size(); ++i) {
            if (!evals[i].st.hardValid || !canFitNewModel(evals[i].model)) continue;
            if (evals[i].st.evalCost < minEval) { minEval = evals[i].st.evalCost; cheapestEval = i; }
        }
        if (cheapestEval >= 0) { nodes[idx].budgetLimited = true; return cheapestEval; }
        SelfModel zero; zero.type = SelfModelConstant; zero.quantBits = quantBits; zero.step = 1.0f; zero.lip = 0.0f;
        EvaluatedCandidate ec; ec.model = zero;
        double sq = 0.0; float mx = 0.0f, bx = 0.0f;
        for (const auto& s : ctx.samples) {
            float e = s.residual; mx = std::max(mx, std::fabs(e)); bx = std::max(bx, std::fabs(e));
            sq += (double)e * e;
        }
        ec.st.maxError = mx; ec.st.rmsError = ctx.samples.empty() ? 0.0f : (float)std::sqrt(sq / (double)ctx.samples.size());
        ec.st.boundaryError = bx; ec.st.evalCost = 1.0f; ec.st.serializedBytes = (float)fixedBytesPerNode();
        ec.st.hardValid = true; ec.st.validLeaf = mx <= targetErr; ec.st.lipBound = 0.0f;
        ec.st.objective = computeObjective(ec.st, targetErr, cfg);
        evals.push_back(ec);
        nodes[idx].budgetLimited = true;
        return (int)evals.size() - 1;
    }

    float pathEvalCost(const std::vector<int>& ancestors, const SelfModel& m) const {
        float sum = modelEvalCost(m, &expr);
        for (int ai : ancestors) sum += nodes[ai].evalCost;
        return sum;
    }

    void commitNodeModel(int idx, const EvaluatedCandidate& ec, const FitContext& ctx,
                         float parentLip, float parentEmpErr, float parentCertBound,
                         const std::vector<int>& ancestors, bool classifiedOutside, bool classifiedInside, bool classified) {
        BuildNode& n = nodes[idx];
        SelfModel m = ec.model;
        m.lip = ec.st.lipBound;
        m.flags &= ~(SelfFlagClassOutside | SelfFlagClassInside | SelfFlagCertifiedClass | SelfFlagEmpiricalOnly);
        if (classified) {
            m.flags |= SelfFlagCertifiedClass;
            if (classifiedOutside) m.flags |= SelfFlagClassOutside;
            if (classifiedInside) m.flags |= SelfFlagClassInside;
        }
        bool certified = (m.type != SelfModelExpression) && std::isfinite(ec.st.lipBound);
        if (m.type == SelfModelExpression) m.flags |= SelfFlagEmpiricalOnly;
        if (certified) m.flags |= SelfFlagCertifiedError;
        n.model = m;
        if (m.type == SelfModelExpression) usesExpression = true;
        n.empError = ec.st.maxError;
        n.rmsError = ec.st.rmsError;
        n.boundaryError = ec.st.boundaryError;
        n.evalCost = ec.st.evalCost;
        n.fieldLip = std::max(1.0f, ec.st.fieldLipEstimate);
        n.flags = m.flags;
        n.totalLip = parentLip + m.lip;
        n.parentEmpError = parentEmpErr;
        n.parentCertBound = parentCertBound;
        float rLat = (float)certTrueCoveringRadius((double)n.half, kLatticeN);
        if (certified) {
            float cb = n.empError + ((float)Lref + n.totalLip) * rLat + 1e-4f;
            n.certifiedBound = std::isfinite(cb) ? cb : n.empError;
            n.boundType = 1;
        } else {
            n.certifiedBound = n.empError;
            n.boundType = 0;
        }
        (void)ancestors;
    }

    void runBuildNode(int idx, const std::vector<int>& ancestors) {
        if (timeAborted) return;
        double tNode0 = nowSeconds();
        if ((double)(nowSeconds() - tStart) > cfg.selfOptTimeBudgetSec || tFit > cfg.selfOptFitTimeBudgetSec) {
            timeAborted = true; budgetExhausted = true; globalStatus = "bounded_heuristic";
        }
        const Vec3 center = nodes[idx].center;
        const float half = nodes[idx].half;
        const int depth = nodes[idx].depth;

        // Folded symmetry: negative-side nodes are mirror-skipped and carry no coefficients.
        if (depth > 0 && isNegativeSide(center)) {
            auto& n = nodes[idx];
            n.leaf = true; n.mirrorSkip = true; n.decisionCode = kDecisionMirrorSkipped;
            SelfModel zero; zero.type = SelfModelConstant; zero.quantBits = quantBits; zero.step = 1.0f; zero.lip = 0.0f;
            n.model = zero;
            float parentLip = 0.0f, parentEmp = 0.0f, parentCert = 0.0f;
            for (int ai : ancestors) { parentLip += nodes[ai].model.lip; parentEmp = std::max(parentEmp, nodes[ai].empError); parentCert = std::max(parentCert, nodes[ai].certifiedBound); }
            n.totalLip = parentLip; n.parentEmpError = parentEmp; n.parentCertBound = parentCert;
            n.empError = parentEmp; n.rmsError = 0.0f; n.certifiedBound = parentCert; n.boundType = 1;
            n.flags |= SelfFlagMirrorSkipped;
            n.evalCost = 0.0f;
            n.minAbsSample = 1.0f;
            if (ancestors.empty()) { n.empError = 0.0f; n.certifiedBound = 0.0f; }
            return;
        }

        // Sample reference and ancestor parent approximation on the local 5^3 lattice.
        FitContext ctx;
        ctx.center = center; ctx.half = half; ctx.depth = depth;
        ctx.expr = &expr; ctx.cfg = &cfg; ctx.targetErr = targetErr;
        ctx.spectralBudgetEff = spectralBudgetEff; ctx.waveletBudgetEff = waveletBudgetEff;
        ctx.ancestorEvalCost = 0.0f;
        for (int ai : ancestors) ctx.ancestorEvalCost += nodes[ai].evalCost;
        ctx.foldedRoot = foldApplied && depth == 0;
        float minV = 1e9f, maxV = -1e9f, minAbs = 1e9f;
        ctx.samples.reserve(kLatticePts);
        for (int s = 0; s < kLatticePts; ++s) {
            Vec3 u = luv[s];
            Vec3 world{center.x + u.x * half, center.y + u.y * half, center.z + u.z * half};
            if (ctx.foldedRoot && isNegativeSide(world)) continue;
            FitSample fs;
            fs.world = world; fs.u = u; fs.ref = sampleRef(world);
            fs.parent = evalAncestors(ancestors, world);
            fs.residual = fs.ref - fs.parent;
            fs.latticeIndex = s;
            int ix = s % kLatticeN, iy = (s / kLatticeN) % kLatticeN, iz = s / (kLatticeN * kLatticeN);
            fs.boundary = (ix == 0 || ix == kLatticeN - 1 || iy == 0 || iy == kLatticeN - 1 || iz == 0 || iz == kLatticeN - 1);
            minV = std::min(minV, fs.ref); maxV = std::max(maxV, fs.ref);
            minAbs = std::min(minAbs, std::fabs(fs.ref));
            ctx.samples.push_back(fs);
        }
        nodes[idx].minAbsSample = minAbs;
        if (ctx.samples.empty()) {
            nodes[idx].leaf = true; nodes[idx].decisionCode = kDecisionErrorLimited;
            SelfModel zero; zero.type = SelfModelConstant; zero.quantBits = quantBits; zero.step = 1.0f; zero.lip = 0.0f;
            nodes[idx].model = zero; nodes[idx].empError = 0.0f; nodes[idx].rmsError = 0.0f; nodes[idx].certifiedBound = 0.0f; nodes[idx].boundType = 0;
            nodes[idx].flags |= SelfFlagEmpiricalOnly;
            return;
        }
        // Gradient probes: center and six axial half-way points (folded to positive half when folding).
        Vec3 probeU[7] = { {0,0,0}, {0.5f,0,0}, {-0.5f,0,0}, {0,0.5f,0}, {0,-0.5f,0}, {0,0,0.5f}, {0,0,-0.5f} };
        float probeEps = std::max(1e-4f, half * 0.04f);
        for (int pi = 0; pi < 7; ++pi) {
            Vec3 pw{center.x + probeU[pi].x * half, center.y + probeU[pi].y * half, center.z + probeU[pi].z * half};
            if (ctx.foldedRoot) pw = foldPoint(pw);
            Vec3 pu{(pw.x - center.x) / std::max(half, 1e-8f), (pw.y - center.y) / std::max(half, 1e-8f), (pw.z - center.z) / std::max(half, 1e-8f)};
            auto refAt = [&](const Vec3& q) { return ref.sampleGridCPU(q); };
            auto parentAt = [&](const Vec3& q) {
                float sum = 0.0f;
                for (int ai : ancestors) sum += evalModelWorldCpu(nodes[ai].model, nodes[ai].center, nodes[ai].half, q, &expr, 2);
                return sum;
            };
            Vec3 rg{(refAt({pw.x+probeEps,pw.y,pw.z}) - refAt({pw.x-probeEps,pw.y,pw.z})) / (2*probeEps),
                    (refAt({pw.x,pw.y+probeEps,pw.z}) - refAt({pw.x,pw.y-probeEps,pw.z})) / (2*probeEps),
                    (refAt({pw.x,pw.y,pw.z+probeEps}) - refAt({pw.x,pw.y,pw.z-probeEps})) / (2*probeEps)};
            Vec3 pg{(parentAt({pw.x+probeEps,pw.y,pw.z}) - parentAt({pw.x-probeEps,pw.y,pw.z})) / (2*probeEps),
                    (parentAt({pw.x,pw.y+probeEps,pw.z}) - parentAt({pw.x,pw.y-probeEps,pw.z})) / (2*probeEps),
                    (parentAt({pw.x,pw.y,pw.z+probeEps}) - parentAt({pw.x,pw.y,pw.z-probeEps})) / (2*probeEps)};
            GradProbe gp; gp.world = pw; gp.u = pu; gp.refGrad = rg; gp.parentGrad = pg;
            ctx.probes.push_back(gp);
        }

        // Generate candidates using modular families.
        std::vector<CandidateFamily*> simpleFamilies;
        ConstantFamily cf; LinearFamily lf; QuadraticFamily qf; SpectralFamily sf; WaveletFamily wf;
        PrimitiveFamily pf; ComposedFamily compf; ExpressionFamily ef;
        simpleFamilies = {&cf, &lf, &qf, &sf, &wf, &ef};
        double tGen0 = nowSeconds();
        std::vector<RawCandidate> raw;
        for (auto* fam : simpleFamilies) {
            if (timeAborted) break;
            std::vector<RawCandidate> one;
            fam->generate(ctx, one);
            for (auto& rc : one) raw.push_back(std::move(rc));
        }
        if (!timeAborted) {
            std::vector<RawCandidate> prims;
            pf.generate(ctx, prims);
            if (!prims.empty()) {
                const RawCandidate* bestPrim = nullptr;
                for (const auto& rc : prims) if (!bestPrim || rc.fitMetric < bestPrim->fitMetric) bestPrim = &rc;
                ctx.seedPrimitive = bestPrim;
                for (auto& rc : prims) raw.push_back(rc);
                if (ctx.seedPrimitive && cfg.selfOptEnableComposed) {
                    std::vector<RawCandidate> comps;
                    compf.generate(ctx, comps);
                    for (auto& rc : comps) raw.push_back(std::move(rc));
                }
                ctx.seedPrimitive = nullptr;
            }
        }
        tFit += nowSeconds() - tGen0;
        if (timeAborted) globalStatus = "bounded_heuristic";

        std::vector<EvaluatedCandidate> evals;
        evaluateCandidates(raw, ctx, evals);
        int paretoCount = 0;
        for (auto& e : evals) if (e.st.pareto) paretoCount++;
        if (evals.empty()) {
            SelfModel zero; zero.type = SelfModelConstant; zero.coeff = {0.0f}; quantizeModel(zero, quantBits); zero.lip = 0.0f;
            CandidateStats st; st.maxError = 0.0f; st.rmsError = 0.0f; st.serializedBytes = (float)(fixedBytesPerNode() + coeffWordsFor(1, quantBits) * 4); st.evalCost = 1.0f; st.hardValid = true; st.validLeaf = true;
            EvaluatedCandidate ec; ec.model = zero; ec.st = st; evals.push_back(ec);
            paretoCount = 1;
        }
        nodes[idx].candidateCount = (int)evals.size();
        nodes[idx].paretoCount = paretoCount;

        int leafIdx = pickBestValidLeaf(evals);
        auto applyClassificationFlags = [&](int candIdx, bool& outCertOutside, bool& outCertInside, bool& outClassified) {
            float rLat = (float)certTrueCoveringRadius((double)half, kLatticeN);
            float margin = (float)Lref * rLat + 1e-4f;
            outCertOutside = cfg.selfOptEnableClassification && minV > margin;
            outCertInside = cfg.selfOptEnableClassification && maxV < -margin;
            outClassified = outCertOutside || outCertInside;
            (void)candIdx;
        };

        float parentLip = 0.0f, parentEmp = 0.0f, parentCert = 0.0f;
        for (int ai : ancestors) {
            parentLip += nodes[ai].model.lip;
            parentEmp = std::max(parentEmp, nodes[ai].empError);
            parentCert = std::max(parentCert, nodes[ai].certifiedBound);
        }
        float fixedB = (float)fixedBytesPerNode();
        bool canExpand = depth < maxDepth && (int)nodes.size() + 8 <= nodeLimit && !timeAborted;
        if (canExpand) {
            float minPath = parentLip; (void)minPath;
            int pathBytesNeeded = (int)(fixedB * 8);
            bool exprMaybe = usesExpression;
            if (projectedBytesFor(exprMaybe, (uint64_t)pathBytesNeeded, 8) > memoryBudget) canExpand = false;
        }
        if (canExpand && depth >= maxDepth) canExpand = false;

        // Option A/B: if a valid leaf exists, optionally compare against a simpler parent + optimized children.
        if (leafIdx >= 0) {
            int chosenIdx = leafIdx;
            bool didTentative = false;
            bool tryGlobal = cfg.selfOptGlobalOptimization && cfg.selfOptParentPrediction && canExpand && globalTryCount < 48 &&
                             evals[leafIdx].model.type != SelfModelConstant && evals[leafIdx].model.type != SelfModelLinear;
            if (tryGlobal) {
                int simpleIdx = pickCheapestValid(evals, leafIdx);
                if (simpleIdx < 0) simpleIdx = leafIdx;
                if (simpleIdx != leafIdx && evals[simpleIdx].st.serializedBytes < evals[leafIdx].st.serializedBytes - 1e-3f &&
                    canFitNewModel(evals[simpleIdx].model)) {
                    size_t oldSize = nodes.size();
                    int64_t oldFixed = projectedFixedBytes;
                    uint64_t oldCoeff = projectedCoeffWords;
                    bool oldExpr = usesExpression;
                    BuildNode savedNode = nodes[idx];
                    bool co = false, ci = false, cl = false;
                    applyClassificationFlags(simpleIdx, co, ci, cl);
                    commitNodeModel(idx, evals[simpleIdx], ctx, parentLip, parentEmp, parentCert, ancestors, co, ci, cl);
                    projectedCoeffWords += (uint64_t)coeffWordsFor((int)nodes[idx].model.coeff.size(), nodes[idx].model.quantBits);
                    int first = (int)nodes.size();
                    nodes[idx].leaf = false; nodes[idx].firstChild = first;
                    nodes.resize(first + 8);
                    for (int o = 0; o < 8; ++o) {
                        BuildNode& c = nodes[first + o];
                        c = BuildNode();
                        c.center = Vec3{center.x + ((o & 1) ? half * 0.5f : -half * 0.5f),
                                        center.y + ((o & 2) ? half * 0.5f : -half * 0.5f),
                                        center.z + ((o & 4) ? half * 0.5f : -half * 0.5f)};
                        c.half = half * 0.5f; c.parent = idx; c.depth = depth + 1;
                        projectedFixedBytes += fixedBytesPerNode();
                    }
                    std::vector<int> childAnc = ancestors;
                    childAnc.push_back(idx);
                    for (int o = 0; o < 8; ++o) {
                        runBuildNode(first + o, childAnc);
                        if (timeAborted) break;
                    }
                    globalTryCount++;
                    double subBytes = 0.0, subEval = 0.0, subErr = 0.0, subBoundary = 0.0;
                    for (size_t ni = first; ni < nodes.size(); ++ni) {
                        subBytes += (double)(fixedBytesPerNode() + coeffWordsFor((int)nodes[ni].model.coeff.size(), nodes[ni].model.quantBits) * 4);
                        subEval += (double)nodes[ni].evalCost;
                        if (!nodes[ni].mirrorSkip) {
                            subErr = std::max(subErr, (double)nodes[ni].empError);
                            subBoundary = std::max(subBoundary, (double)nodes[ni].boundaryError);
                        }
                    }
                    double wE = cfg.selfOptWeightError, wS = cfg.selfOptWeightStorage, wC = cfg.selfOptWeightEval;
                    double wM = cfg.selfOptWeightMemory, wB = cfg.selfOptWeightBoundary;
                    if (cfg.selfOptParetoSelection == "accuracy") { wE *= 3.0; wS *= 0.4; wC *= 0.5; wM *= 0.5; wB *= 0.7; }
                    else if (cfg.selfOptParetoSelection == "size") { wS *= 3.0; wM *= 2.0; wE *= 0.5; wC *= 0.5; wB *= 0.5; }
                    else if (cfg.selfOptParetoSelection == "speed") { wC *= 3.0; wE *= 0.5; wS *= 0.5; wM *= 0.5; }
                    else if (cfg.selfOptParetoSelection == "memory") { wM *= 3.0; wS *= 2.0; wE *= 0.5; wC *= 0.5; }
                    double parentBytes = (double)evals[simpleIdx].st.serializedBytes;
                    double Jsub = wE * (subErr / targetErr) + wS * (subBytes / 256.0) + wC * (subEval / 16.0) + wM * (subBytes / 256.0) + wB * (subBoundary / targetErr);
                    Jsub += wS * (parentBytes / 256.0) + wM * (parentBytes / 256.0) + wC * ((double)evals[simpleIdx].st.evalCost / 16.0);
                    double Jleaf = (double)evals[leafIdx].st.objective;
                    out.globalCompared++;
                    if (Jsub < Jleaf && !timeAborted) {
                        nodes[idx].decisionCode = kDecisionGlobalSubdivided;
                        nodes[idx].leaf = false;
                        didTentative = true;
                    } else {
                        nodes.resize(oldSize);
                        projectedFixedBytes = oldFixed;
                        projectedCoeffWords = oldCoeff;
                        usesExpression = oldExpr;
                        nodes[idx] = savedNode;
                        chosenIdx = pickFittingCandidate(idx, evals, leafIdx, ctx);
                        bool co2 = false, ci2 = false, cl2 = false;
                        applyClassificationFlags(chosenIdx, co2, ci2, cl2);
                        commitNodeModel(idx, evals[chosenIdx], ctx, parentLip, parentEmp, parentCert, ancestors, co2, ci2, cl2);
                        projectedCoeffWords += (uint64_t)coeffWordsFor((int)nodes[idx].model.coeff.size(), nodes[idx].model.quantBits);
                        nodes[idx].leaf = true; nodes[idx].firstChild = -1;
                        nodes[idx].decisionCode = kDecisionGlobalLeaf;
                        didTentative = true;
                    }
                }
            }
            if (!didTentative) {
                chosenIdx = pickFittingCandidate(idx, evals, leafIdx, ctx);
                bool co = false, ci = false, cl = false;
                applyClassificationFlags(chosenIdx, co, ci, cl);
                commitNodeModel(idx, evals[chosenIdx], ctx, parentLip, parentEmp, parentCert, ancestors, co, ci, cl);
                projectedCoeffWords += (uint64_t)coeffWordsFor((int)nodes[idx].model.coeff.size(), nodes[idx].model.quantBits);
                nodes[idx].leaf = true; nodes[idx].firstChild = -1;
                nodes[idx].decisionCode = kDecisionLeaf;
            }
            nodes[idx].fitTimeLocal = (float)(nowSeconds() - tNode0);
            return;
        }

        // No valid leaf: subdivide if possible, otherwise commit the best available candidate as limited leaf.
        if (canExpand) {
            bool co = false, ci = false, cl = false;
            if (!cfg.selfOptParentPrediction) {
                // Parent prediction disabled: internal nodes store a zero correction and
                // leaves fit their own absolute correction relative to zero ancestors.
                SelfModel zero; zero.type = SelfModelConstant; zero.quantBits = quantBits; zero.step = 1.0f; zero.lip = 0.0f;
                nodes[idx].model = zero;
                nodes[idx].empError = parentEmp; nodes[idx].rmsError = 0.0f; nodes[idx].certifiedBound = parentCert;
                nodes[idx].totalLip = 0.0f; nodes[idx].parentEmpError = parentEmp; nodes[idx].boundType = 0;
                nodes[idx].flags = SelfFlagEmpiricalOnly; nodes[idx].evalCost = 0.0f; nodes[idx].fieldLip = 1.0f;
                nodes[idx].leaf = false; nodes[idx].firstChild = (int)nodes.size(); nodes[idx].decisionCode = kDecisionSubdivided;
                int first = (int)nodes.size();
                out.subdividedNodes++;
                nodes.resize(first + 8);
                for (int o = 0; o < 8; ++o) {
                    BuildNode& c = nodes[first + o];
                    c = BuildNode();
                    c.center = Vec3{center.x + ((o & 1) ? half * 0.5f : -half * 0.5f),
                                    center.y + ((o & 2) ? half * 0.5f : -half * 0.5f),
                                    center.z + ((o & 4) ? half * 0.5f : -half * 0.5f)};
                    c.half = half * 0.5f; c.parent = idx; c.depth = depth + 1;
                    projectedFixedBytes += fixedBytesPerNode();
                }
                std::vector<int> childAnc = ancestors;
                childAnc.push_back(idx);
                for (int o = 0; o < 8; ++o) { runBuildNode(first + o, childAnc); if (timeAborted) break; }
                nodes[idx].fitTimeLocal = (float)(nowSeconds() - tNode0);
                return;
            }
            int parentIdx = pickBestHardValid(evals);
            if (parentIdx < 0) parentIdx = pickBestError(evals);
            parentIdx = pickFittingCandidate(idx, evals, parentIdx, ctx);
            applyClassificationFlags(parentIdx, co, ci, cl);
            commitNodeModel(idx, evals[parentIdx], ctx, parentLip, parentEmp, parentCert, ancestors, co, ci, cl);
            projectedCoeffWords += (uint64_t)coeffWordsFor((int)nodes[idx].model.coeff.size(), nodes[idx].model.quantBits);
            int first = (int)nodes.size();
            nodes[idx].leaf = false; nodes[idx].firstChild = first;
            nodes[idx].decisionCode = kDecisionSubdivided;
            out.subdividedNodes++;
            nodes.resize(first + 8);
            for (int o = 0; o < 8; ++o) {
                BuildNode& c = nodes[first + o];
                c = BuildNode();
                c.center = Vec3{center.x + ((o & 1) ? half * 0.5f : -half * 0.5f),
                                center.y + ((o & 2) ? half * 0.5f : -half * 0.5f),
                                center.z + ((o & 4) ? half * 0.5f : -half * 0.5f)};
                c.half = half * 0.5f; c.parent = idx; c.depth = depth + 1;
                projectedFixedBytes += fixedBytesPerNode();
            }
            std::vector<int> childAnc = ancestors;
            childAnc.push_back(idx);
            for (int o = 0; o < 8; ++o) {
                runBuildNode(first + o, childAnc);
                if (timeAborted) break;
            }
            nodes[idx].fitTimeLocal = (float)(nowSeconds() - tNode0);
            return;
        }

        // Limited leaf (depth, memory/node/time/error bound).
        if (depth < maxDepth) {
            bool blockedByBudget = timeAborted || ((int)nodes.size() + 8 > nodeLimit) ||
                (projectedBytesFor(usesExpression, (uint64_t)(fixedBytesPerNode() * 8), 8) > memoryBudget);
            if (blockedByBudget) {
                nodes[idx].budgetLimited = true;
                budgetExhausted = true;
                if (globalStatus != "disabled") globalStatus = "bounded_heuristic";
            }
        }
        int limIdx = pickBestError(evals);
        if (limIdx < 0) limIdx = 0;
        nodes[idx].currentDecisionLimited = true;
        limIdx = pickFittingCandidate(idx, evals, limIdx, ctx);
        nodes[idx].currentDecisionLimited = false;
        bool co = false, ci = false, cl = false;
        applyClassificationFlags(limIdx, co, ci, cl);
        commitNodeModel(idx, evals[limIdx], ctx, parentLip, parentEmp, parentCert, ancestors, co, ci, cl);
        projectedCoeffWords += (uint64_t)coeffWordsFor((int)nodes[idx].model.coeff.size(), nodes[idx].model.quantBits);
        nodes[idx].leaf = true; nodes[idx].firstChild = -1;
        if (depth >= maxDepth) { nodes[idx].depthLimited = true; nodes[idx].decisionCode = kDecisionDepthLimited; }
        else if (nodes[idx].budgetLimited || timeAborted) { nodes[idx].budgetLimited = true; nodes[idx].decisionCode = kDecisionBudgetLimited; }
        else { nodes[idx].decisionCode = kDecisionErrorLimited; }
        nodes[idx].fitTimeLocal = (float)(nowSeconds() - tNode0);
    }

    void canonicalizeFlip(SelfModel& m, uint32_t& bestFlip, std::vector<int32_t>& bestQ, std::vector<float>& bestF) {
        bestFlip = 0; bestQ = m.q; bestF = m.coeff;
        if (!(m.type == SelfModelConstant || m.type == SelfModelLinear || m.type == SelfModelQuadratic ||
              m.type == SelfModelSpectral || m.type == SelfModelWavelet)) return;
        std::vector<int> axesMask(m.coeff.size(), 0);
        if (m.type == SelfModelLinear || m.type == SelfModelQuadratic) {
            static const int linAxes[4] = {0, 1, 2, 4};
            static const int quadAxes[10] = {0, 1, 2, 4, 0, 3, 5, 0, 6, 0};
            const int* ax = m.type == SelfModelLinear ? linAxes : quadAxes;
            for (size_t k = 0; k < axesMask.size() && k < 10; ++k) axesMask[k] = ax[k];
        } else if (m.type == SelfModelSpectral) {
            int ci = 0;
            for (int mode = 0; mode < kSpectralModes; ++mode) {
                if ((m.modeMask & (1u << mode)) == 0u) continue;
                if (ci >= (int)axesMask.size()) break;
                int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
                axesMask[ci++] = (i & 1) | ((j & 1) << 1) | ((k & 1) << 2);
            }
        } else if (m.type == SelfModelWavelet) {
            int ci = 0;
            for (int mode = 0; mode < kWaveletModes; ++mode) {
                if ((m.modeMask & (1u << mode)) == 0u) continue;
                if (ci >= (int)axesMask.size()) break;
                axesMask[ci++] = mode;
            }
        }
        auto lexLessQ = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            if (b.empty()) return false;
            return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end());
        };
        for (uint32_t flip = 1; flip < 8; ++flip) {
            std::vector<int32_t> qc(m.q.size());
            std::vector<float> fc(m.coeff.size());
            for (size_t k = 0; k < m.q.size(); ++k) {
                int parity = __builtin_popcount((unsigned)(flip & (uint32_t)axesMask[k])) & 1;
                int32_t sgn = parity ? -1 : 1;
                qc[k] = m.q[k] * sgn;
            }
            for (size_t k = 0; k < m.coeff.size(); ++k) {
                int parity = __builtin_popcount((unsigned)(flip & (uint32_t)axesMask[k])) & 1;
                fc[k] = parity ? -m.coeff[k] : m.coeff[k];
            }
            bool less = false;
            if (!m.q.empty()) less = lexLessQ(qc, bestQ);
            else {
                for (size_t k = 0; k < fc.size(); ++k) {
                    uint32_t ba = floatBits(fc[k]), bbest = floatBits(bestF[k]);
                    if (ba != bbest) { less = ba < bbest; break; }
                }
            }
            if (less) { bestFlip = flip; bestQ = std::move(qc); bestF = std::move(fc); }
        }
    }

    void packAndFinalize(SelfOptimizingBuildResult& res) {
        // Build OCTREE tree nodes and per-LOD effective bounds.
        OctreeData tree;
        tree.maxLods = maxLods; tree.lodDepth = lodDepth;
        tree.nodes.resize(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& n = nodes[i];
            OctreeNode o;
            o.center = n.center; o.half = n.half; o.parent = n.parent; o.firstChild = n.firstChild;
            o.depth = n.depth;
            o.flags = (n.leaf ? NodeLeaf : 0u) | ((n.minAbsSample < 0.06f || n.depth == 0) ? NodeNearSurf : 0u) |
                      (n.mirrorSkip ? NodeMirrorSkip : 0u);
            o.residualIndex = -1;
            o.maxAvailableLod = maxLods - 1;
            o.primitiveCount = (int)n.model.coeff.size();
            if (n.mirrorSkip) o.explanation = ExplainSelfMirrorSkipped;
            else o.explanation = ExplainSelfConstant + std::clamp(n.model.type, 0, 7);
            o.memoryBytes = (float)(fixedBytesPerNode() + coeffWordsFor((int)n.model.coeff.size(), n.model.quantBits) * 4);
            o.evalCost = n.evalCost;
            o.gradientMagMax = n.totalLip;
            o.gradientMagMean = n.model.lip;
            o.curvatureMax = n.empError;
            o.curvatureMean = n.rmsError;
            o.waveletDetail = (n.model.type == SelfModelSpectral || n.model.type == SelfModelWavelet) ? (float)__builtin_popcount(n.model.modeMask) : 0.0f;
            o.surfaceProximity = n.minAbsSample;
            o.fitErrorBefore = n.parentEmpError;
            o.fitErrorAfter = n.empError;
            if (n.leaf) tree.leafCount++;
            tree.nodes[i] = o;
        }
        tree.allocateBounds();
        for (size_t i = 0; i < nodes.size(); ++i) {
            for (int l = 0; l < maxLods; ++l) {
                int cutoff = lodDepth[std::min(l, (int)lodDepth.size() - 1)];
                int cur = (int)i;
                while (cur >= 0 && nodes[cur].depth > cutoff) cur = nodes[cur].parent;
                if (cur < 0) cur = 0;
                tree.errorBounds[i * maxLods + l] = nodes[cur].empError;
                tree.rmsErrors[i * maxLods + l] = nodes[cur].rmsError;
                tree.nodes[i].errorBound[l] = nodes[cur].empError;
                tree.nodes[i].rmsError[l] = nodes[cur].rmsError;
            }
        }

        // Canonicalize/deduplicate coefficient pools and assign offsets.
        int N = (int)nodes.size();
        int coeffBase = kAlgHeaderWords + kSelfDescWords * N;
        struct NodePack { int offset = 0; uint32_t flip = 0; bool shared = false; bool flipped = false; std::vector<int32_t> q; std::vector<float> f; };
        std::vector<NodePack> packs(N);
        std::vector<SharedKey> nodeKeys(N);
        std::vector<bool> hasKey(N, false);
        std::vector<uint32_t> nodeFlips(N, 0);
        std::vector<std::vector<int32_t>> canonQ(N);
        std::vector<std::vector<float>> canonF(N);
        std::unordered_map<SharedKey, int, SharedKeyHash> keyCounts;
        for (int i = 0; i < N; ++i) {
            const auto& n = nodes[i];
            if (n.mirrorSkip || n.model.type == SelfModelExpression || n.model.coeff.empty()) continue;
            SelfModel m = n.model;
            uint32_t flip = 0;
            std::vector<int32_t> qc; std::vector<float> fc;
            canonicalizeFlip(m, flip, qc, fc);
            SharedKey key;
            key.type = m.type; key.quantBits = m.quantBits; key.coeffCount = (int)m.coeff.size();
            key.aux = (uint32_t)modelAux(m); key.stepBits = floatBits(m.step);
            if (m.quantBits == 32) {
                for (float v : fc) key.fbits.push_back(floatBits(v));
            } else {
                key.q = qc;
            }
            nodeKeys[i] = key; hasKey[i] = true; nodeFlips[i] = flip;
            canonQ[i] = std::move(qc); canonF[i] = std::move(fc);
            keyCounts[key]++;
        }
        std::unordered_map<SharedKey, int, SharedKeyHash> table;
        int uniqueWords = 0;
        uint64_t sharedBytesSaved = 0;
        int sharedNodes = 0, transformedNodes = 0;
        for (int i = 0; i < N; ++i) {
            const auto& n = nodes[i];
            if (!hasKey[i]) {
                packs[i].offset = coeffBase + uniqueWords;
                continue;
            }
            const SharedKey& key = nodeKeys[i];
            int cw = coeffWordsFor((int)n.model.coeff.size(), n.model.quantBits);
            bool sharedGroup = cfg.selfOptSharedRepresentation && keyCounts[key] > 1;
            if (sharedGroup) {
                auto it = table.find(key);
                if (it == table.end()) {
                    packs[i].offset = coeffBase + uniqueWords;
                    table.emplace(key, packs[i].offset);
                    uniqueWords += cw;
                    packs[i].q = std::move(canonQ[i]);
                    packs[i].f = std::move(canonF[i]);
                    packs[i].flip = nodeFlips[i];
                } else {
                    packs[i].offset = it->second;
                    packs[i].shared = true;
                    packs[i].flip = nodeFlips[i];
                    sharedNodes++;
                    sharedBytesSaved += (uint64_t)cw * 4;
                }
                if (nodeFlips[i] != 0) transformedNodes++;
            } else {
                // Unique template: store its own coefficients without an unnecessary coordinate flip.
                packs[i].offset = coeffBase + uniqueWords;
                uniqueWords += cw;
                packs[i].q = n.model.q;
                packs[i].f = n.model.coeff;
                packs[i].flip = 0;
            }
        }
        std::vector<uint32_t> words((size_t)coeffBase + uniqueWords, 0u);
        // Write coefficient pool for first occurrences.
        for (int i = 0; i < N; ++i) {
            const auto& n = nodes[i];
            if (n.mirrorSkip || n.model.type == SelfModelExpression || n.model.coeff.empty()) continue;
            int cw = coeffWordsFor((int)nodes[i].model.coeff.size(), nodes[i].model.quantBits);
            if (cw <= 0) continue;
            if (packs[i].shared) continue;
            int c = (int)nodes[i].model.coeff.size();
            size_t base = (size_t)(packs[i].offset - coeffBase) + coeffBase;
            if (nodes[i].model.quantBits == 32) {
                for (int k = 0; k < c; ++k) words[base + k] = floatBits(packs[i].f[k]);
            } else if (nodes[i].model.quantBits == 16) {
                for (int k = 0; k < c; ++k) {
                    uint32_t q = (uint32_t)((uint16_t)(int16_t)packs[i].q[k]);
                    if ((k & 1) == 0) words[base + (k >> 1)] |= q;
                    else words[base + (k >> 1)] |= (q << 16);
                }
            } else {
                for (int k = 0; k < c; ++k) {
                    uint32_t q = (uint32_t)((uint8_t)(int8_t)packs[i].q[k]);
                    words[base + (k >> 2)] |= (q << ((k & 3) * 8));
                }
            }
        }
        // Write descriptors.
        uint64_t logicalCoeffCount = 0;
        for (int i = 0; i < N; ++i) {
            const auto& n = nodes[i];
            int wbase = kAlgHeaderWords + kSelfDescWords * i;
            uint32_t flags = n.flags & 0xFFFF;
            if (packs[i].shared) flags |= SelfFlagShared;
            if (packs[i].flip != 0) flags |= SelfFlagSharedTransform;
            flags |= ((uint32_t)(packs[i].flip & 7u) << 8);
            uint32_t w0 = (uint32_t)(n.model.type & 0xFF) | (flags << 8);
            int count = (int)n.model.coeff.size();
            uint32_t meta = ((uint32_t)std::min(n.candidateCount, 63) & 63u) |
                            (((uint32_t)std::min(n.paretoCount, 63) & 63u) << 6) |
                            (((uint32_t)(n.decisionCode & 7)) << 12) |
                            (((uint32_t)(n.boundType & 1)) << 15) |
                            ((uint32_t)encodeHalfBits(std::max(n.fieldLip, 1.0f)) << 16);
            words[wbase + 0] = w0;
            words[wbase + 1] = (uint32_t)packs[i].offset;
            words[wbase + 2] = (uint32_t)count;
            words[wbase + 3] = floatBits(n.model.step);
            words[wbase + 4] = floatBits(n.model.lip);
            words[wbase + 5] = (uint32_t)modelAux(n.model);
            words[wbase + 6] = floatBits(n.certifiedBound);
            words[wbase + 7] = floatBits(n.empError);
            words[wbase + 8] = floatBits(n.evalCost);
            words[wbase + 9] = meta;
            logicalCoeffCount += (uint64_t)count;
        }
        // Header (16 words).
        auto hdr = defaultAlgHeaderWords();
        hdr.assign(kAlgHeaderWords, 0u);
        hdr[0] = 6u;
        hdr[1] = (uint32_t)kAlgHeaderWords;
        hdr[2] = (uint32_t)coeffBase;
        hdr[3] = (uint32_t)N;
        hdr[4] = floatBits(blendDelta);
        hdr[5] = (uint32_t)quantBits;
        hdr[6] = 0u;
        hdr[7] = (uint32_t)maxDepth;
        hdr[8] = (uint32_t)logicalCoeffCount;
        hdr[9] = (uint32_t)uniqueWords;
        hdr[10] = (uint32_t)maxLods;
        hdr[11] = usesExpression ? 1u : 0u;
        hdr[12] = 0u; hdr[13] = 1u; // validity class: Lipschitz-bounded approximate scalar field
        hdr[14] = 0u; hdr[15] = 0u;
        for (int i = 0; i < kAlgHeaderWords; ++i) words[i] = hdr[i];

        AlgorithmData alg;
        alg.algorithm = CompressionAlgorithm::SelfOptimizing;
        alg.evaluatorType = 6;
        alg.gpuWords = std::move(words);
        alg.storedFieldBytes = alg.gpuWords.size() * 4;
        alg.runtimeFieldBytes = alg.storedFieldBytes;

        // Fill result statistics.
        res.tree = std::move(tree);
        res.alg = std::move(alg);
        res.usesExpression = usesExpression;
        res.coefficientCount = logicalCoeffCount;
        res.coefficientBytes = (uint64_t)uniqueWords * 4;
        res.modelDescriptorCount = N;
        res.candidateEvaluations = candidateEvaluations;
        res.paretoFrontierTotal = paretoFrontierTotal;
        res.sharedBytesSaved = sharedBytesSaved;
        res.sharedNodes = sharedNodes;
        res.transformedNodes = transformedNodes;
        res.blendDelta = blendDelta;
        res.quantBits = quantBits;
        res.buildTimeSec = nowSeconds() - tStart;
        res.fitTimeSec = tFit;
        res.optimizeTimeSec = tOptimize;
        res.globalOptimized = (globalStatus == "bounded_dp");
        res.budgetExhausted = budgetExhausted;
        res.globalStatus = globalStatus;
        res.spectralPredCount = spectralPredCount;
        res.spectralPredMAE = spectralPredCount > 0 ? (float)(spectralPredAbsSum / spectralPredCount) : 0.0f;
        int cc = 0, cl = 0, cq = 0, cs = 0, ce = 0, cp = 0, cw = 0, ccomp = 0;
        int leaves = 0, subdiv = 0, depthLim = 0, budgetLim = 0, classLeaves = 0, certNodes = 0, empNodes = 0, symSkip = 0;
        for (const auto& n : nodes) {
            if (n.mirrorSkip) symSkip++;
            if (n.leaf) leaves++;
            if (!n.leaf) subdiv++;
            if (n.depthLimited) depthLim++;
            if (n.budgetLimited) budgetLim++;
            if (!n.mirrorSkip) {
                switch (n.model.type) {
                    case SelfModelConstant: cc++; break;
                    case SelfModelLinear: cl++; break;
                    case SelfModelQuadratic: cq++; break;
                    case SelfModelSpectral: cs++; break;
                    case SelfModelExpression: ce++; break;
                    case SelfModelPrimitive: cp++; break;
                    case SelfModelWavelet: cw++; break;
                    case SelfModelComposed: ccomp++; break;
                }
                if (n.boundType == 1 && n.model.type != SelfModelExpression) certNodes++;
                else empNodes++;
            }
            if (n.leaf && (n.flags & SelfFlagCertifiedClass)) classLeaves++;
        }
        res.modelNodeCounts[0]=cc; res.modelNodeCounts[1]=cl; res.modelNodeCounts[2]=cq; res.modelNodeCounts[3]=cs;
        res.modelNodeCounts[4]=ce; res.modelNodeCounts[5]=cp; res.modelNodeCounts[6]=cw; res.modelNodeCounts[7]=ccomp;
        res.leafNodes = leaves; res.subdividedNodes = subdiv; res.depthLimited = depthLim; res.budgetLimited = budgetLim;
        res.classifiedLeaves = classLeaves; res.boundCertifiedNodes = certNodes; res.boundEmpiricalNodes = empNodes;
        res.symmetrySkippedNodes = symSkip;
        res.globalCompared = (int)std::min<uint64_t>(globalTryCount, 1000000ull);
        res.globalSubdivided = 0;
        // globalSubdivided counted during build in out.globalSubdivided; preserve if any.
    }

    bool run(SelfOptimizingBuildResult& res, std::string* errOut) {
        tStart = nowSeconds();
        if (dim < 2 || grid.size() != (size_t)dim * dim * dim) {
            if (errOut) *errOut = "invalid reference grid for self-optimizing algorithm";
            return false;
        }
        nodes.clear();
        BuildNode root;
        root.center = (gridMin + gridMax) * 0.5f;
        root.half = (gridMax.x - gridMin.x) * 0.5f;
        root.parent = -1; root.depth = 0;
        nodes.push_back(root);
        projectedFixedBytes = fixedBytesPerNode();
        projectedCoeffWords = 0;
        candidateEvaluations = 0; paretoFrontierTotal = 0; out.globalSubdivided = 0; globalTryCount = 0;
        if (!cfg.selfOptGlobalOptimization) globalStatus = "disabled";
        std::vector<int> anc;
        runBuildNode(0, anc);
        if (timeAborted || budgetExhausted) { budgetExhausted = true; if (globalStatus != "disabled") globalStatus = "bounded_heuristic"; }
        if (cfg.selfOptGlobalOptimization && !timeAborted && !budgetExhausted) globalStatus = "bounded_dp";
        out.globalSubdivided = 0;
        // preserve globalSubdivided counter from trial decisions: use a local member? We count via node decisions after pack.
        tOptimize = nowSeconds() - tStart - tFit;
        packAndFinalize(res);
        int globSub = 0;
        for (const auto& n : nodes) if (n.decisionCode == kDecisionGlobalSubdivided) globSub++;
        res.globalSubdivided = globSub;
        res.globalStatus = globalStatus;
        res.globalOptimized = (globalStatus == "bounded_dp");
        res.budgetExhausted = budgetExhausted;
        // Log summary.
        res.log.push_back(fmt("Self-optimizing algorithm: %d nodes (%d leaves, depth %d), %llu logical coefficients (%d unique words), modelTypes const=%d linear=%d quad=%d spectral=%d wavelet=%d primitive=%d composed=%d expr=%d, candidates=%llu pareto=%llu shared=%d saved=%llu B, mirrored-skipped=%d, decisions leaf=%d subdiv=%d globalCompare=%d globalSubdiv=%d depthLimited=%d budgetLimited=%d, status=%s, quant=%d-bit, blend=%.3f, fit=%.3fs optimize=%.3fs total=%.3fs",
            (int)nodes.size(), res.leafNodes, maxDepth,
            (unsigned long long)res.coefficientCount, (int)(res.coefficientBytes / 4),
            ccOf(res,0), ccOf(res,1), ccOf(res,2), ccOf(res,3), ccOf(res,6), ccOf(res,5), ccOf(res,7), ccOf(res,4),
            (unsigned long long)candidateEvaluations, (unsigned long long)paretoFrontierTotal,
            res.sharedNodes, (unsigned long long)res.sharedBytesSaved, res.symmetrySkippedNodes,
            res.leafNodes, res.subdividedNodes, res.globalCompared, globSub, res.depthLimited, res.budgetLimited,
            globalStatus.c_str(), quantBits, blendDelta, res.fitTimeSec, res.optimizeTimeSec, res.buildTimeSec));
        return true;
    }
    static int ccOf(const SelfOptimizingBuildResult& r, int i) { return r.modelNodeCounts[i]; }
    int symSkipCount() const { int c = 0; for (auto& n : nodes) if (n.mirrorSkip) c++; return c; }
};

} // namespace

bool buildSelfOptimizingAlgorithm(GpuReference& ref, const CompressionConfig& cfg, const Expression& expr,
                                  const SymmetryInfo& sym, const SpectralInfo& spectral,
                                  SelfOptimizingBuildResult& out, std::string* errOut) {
    Builder b(ref, cfg, expr, sym, spectral, out);
    return b.run(out, errOut);
}

} // namespace sdfc
