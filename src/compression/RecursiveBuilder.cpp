#include "RecursiveBuilder.hpp"
#include "Serialization.hpp"
#include "Algorithms.hpp"
#include "Certification.hpp"
#include "../core/Util.hpp"
#include <cmath>
#include <algorithm>
#include <array>
#include <map>
#include <cstring>

namespace sdfc {

namespace {

constexpr int kDescWords = 8;
constexpr int kLatticeN = 5;
constexpr int kLatticePts = kLatticeN * kLatticeN * kLatticeN;
constexpr int kPolyTerms = 10;
constexpr int kSpectralModes = 27;
constexpr float kPi = 3.14159265358979323846f;
// Correct covering radius for the N^3 tensor lattice on [-H,H]^3 is
// sqrt(3)*H/(N-1).  The earlier sqrt(3)/(2*(N-1)) constant omitted half the
// geometric covering radius (audited and corrected in Prompt 05); use the
// shared certification helper rather than duplicating the constant.
constexpr float kCoverRatio = 1.7320508075688772f / (float)(kLatticeN - 1);

// Local model type aliases (public enum in Representation.hpp).
constexpr int MtConstant = RecModelConstant;
constexpr int MtLinear = RecModelLinear;
constexpr int MtQuadratic = RecModelQuadratic;
constexpr int MtSpectral = RecModelSpectral;
constexpr int MtExpression = RecModelExpression;

struct Model {
    int type = MtConstant;
    uint32_t flags = 0;
    uint32_t modeMask = 0;
    std::vector<float> coeff;  // decoded coefficients used by CPU and runtime validation
    std::vector<int32_t> q;    // quantized integer coefficients for packing (when bits < 32)
    float step = 1.0f;
    float lip = 0.0f;
    int quantBits = 16;
    int coeffCount() const { return (int)coeff.size(); }
    int coeffWords() const {
        int c = coeffCount();
        if (c <= 0) return 0;
        if (quantBits == 32) return c;
        int per = quantBits == 16 ? 2 : 4;
        return (c + per - 1) / per;
    }
    int packedBytes() const { return coeffWords() * 4; }
};

struct RecBuildNode {
    Vec3 center{};
    float half = 0.0f;
    int parent = -1;
    int firstChild = -1;
    int depth = 0;
    bool leaf = true;
    bool nearSurf = false;
    bool budgetLimited = false;
    bool depthLimited = false;
    bool certified = false;
    bool classified = false;
    int modelType = MtConstant;
    Model model;
    float empError = 0.0f;
    float rmsError = 0.0f;
    float certifiedBound = 0.0f;
    float totalLip = 0.0f;
    float parentEmpError = 0.0f;
    float minAbsSample = 0.0f;
};

inline float smoothMin(float a, float b, float k) {
    if (k <= 1e-6f) return std::min(a, b);
    float h = std::max(k - std::fabs(a - b), 0.0f) / k;
    return std::min(a, b) - h * h * k * 0.25f;
}
inline float smoothMax(float a, float b, float k) { return -smoothMin(-a, -b, k); }

float primitiveSdfCpu(const PrimitiveDef& d, const Vec3& q) {
    switch (d.type) {
        case PrimType::Sphere: return length(q) - d.p[0];
        case PrimType::Ellipsoid: {
            float rx = std::max(d.p[0], 1e-5f), ry = std::max(d.p[1], 1e-5f), rz = std::max(d.p[2], 1e-5f);
            Vec3 r{rx, ry, rz};
            Vec3 qr{q.x / rx, q.y / ry, q.z / rz};
            float k0 = length(qr);
            Vec3 qr2{qr.x / rx, qr.y / ry, qr.z / rz};
            float k1 = length(qr2);
            if (k1 < 1e-8f) return -std::min(rx, std::min(ry, rz));
            return k0 * (k0 - 1.0f) / k1;
        }
        case PrimType::Box: {
            Vec3 dd{std::fabs(q.x) - d.p[0], std::fabs(q.y) - d.p[1], std::fabs(q.z) - d.p[2]};
            Vec3 mx{std::max(dd.x, 0.0f), std::max(dd.y, 0.0f), std::max(dd.z, 0.0f)};
            return length(mx) + std::min(std::max(dd.x, std::max(dd.y, dd.z)), 0.0f);
        }
        case PrimType::RoundedBox: {
            float rr = std::min(d.p[3], std::min(d.p[0], std::min(d.p[1], d.p[2])) * 0.999f);
            Vec3 dd{std::fabs(q.x) - (d.p[0] - rr), std::fabs(q.y) - (d.p[1] - rr), std::fabs(q.z) - (d.p[2] - rr)};
            Vec3 mx{std::max(dd.x, 0.0f), std::max(dd.y, 0.0f), std::max(dd.z, 0.0f)};
            return length(mx) + std::min(std::max(dd.x, std::max(dd.y, dd.z)), 0.0f) - rr;
        }
        case PrimType::Capsule: {
            float y = q.y - std::clamp(q.y, -d.p[0], d.p[0]);
            return std::sqrt(q.x * q.x + y * y + q.z * q.z) - d.p[1];
        }
        case PrimType::Cylinder: {
            float dx = std::sqrt(q.x * q.x + q.z * q.z) - d.p[1];
            float dy = std::fabs(q.y) - d.p[0];
            float ox = std::max(dx, 0.0f), oy = std::max(dy, 0.0f);
            return std::min(std::max(dx, dy), 0.0f) + std::sqrt(ox * ox + oy * oy);
        }
        case PrimType::Cone: {
            float h = d.p[0], r1 = d.p[1], r2 = d.p[2];
            float qx = std::sqrt(q.x * q.x + q.z * q.z), qy = q.y;
            float k1x = r2, k1y = h;
            float k2x = r2 - r1, k2y = 2.0f * h;
            float cax = qx - std::min(qx, (qy < 0.0f) ? r1 : r2);
            float cay = std::fabs(qy) - h;
            float t = std::clamp(((k1x - qx) * k2x + (k1y - qy) * k2y) / std::max(k2x * k2x + k2y * k2y, 1e-8f), 0.0f, 1.0f);
            float cbx = qx - k1x + k2x * t, cby = qy - k1y + k2y * t;
            float s = (cbx < 0.0f && cay < 0.0f) ? -1.0f : 1.0f;
            return s * std::sqrt(std::min(cax * cax + cay * cay, cbx * cbx + cby * cby));
        }
        case PrimType::Torus: {
            float tx = std::sqrt(q.x * q.x + q.z * q.z) - d.p[0];
            return std::sqrt(tx * tx + q.y * q.y) - d.p[1];
        }
        case PrimType::Plane: return q.y - d.p[0];
        default: return 1e9f;
    }
}

} // namespace

float evalPrimitiveSdfCpu(const PrimitiveDef& d, const Vec3& q) {
    return primitiveSdfCpu(d, q);
}

float evalExpressionCpu(const Expression& expr, const Vec3& p) {
    if (expr.ops.empty()) return 1e9f;
    float acc = 1e9f, rhs = 1e9f;
    bool hasAcc = false;
    for (const auto& op : expr.ops) {
        if (op.op == ExprOp::Prim) {
            if (op.arg >= expr.insts.size()) continue;
            const auto& inst = expr.insts[op.arg];
            const auto& def = expr.defs[inst.primDef];
            Vec3 local{
                inst.invRot.m[0][0] * p.x + inst.invRot.m[0][1] * p.y + inst.invRot.m[0][2] * p.z + inst.invTrans.x,
                inst.invRot.m[1][0] * p.x + inst.invRot.m[1][1] * p.y + inst.invRot.m[1][2] * p.z + inst.invTrans.y,
                inst.invRot.m[2][0] * p.x + inst.invRot.m[2][1] * p.y + inst.invRot.m[2][2] * p.z + inst.invTrans.z};
            uint32_t ff = inst.foldFlags;
            if (ff & FoldMirrorX) local.x = std::fabs(local.x);
            if (ff & FoldMirrorY) local.y = std::fabs(local.y);
            if (ff & FoldMirrorZ) local.z = std::fabs(local.z);
            if (ff & FoldRepeatX) if (inst.foldParams[0] > 1e-6f) local.x -= inst.foldParams[0] * std::round(local.x / inst.foldParams[0]);
            if (ff & FoldRepeatY) if (inst.foldParams[1] > 1e-6f) local.y -= inst.foldParams[1] * std::round(local.y / inst.foldParams[1]);
            if (ff & FoldRepeatZ) if (inst.foldParams[2] > 1e-6f) local.z -= inst.foldParams[2] * std::round(local.z / inst.foldParams[2]);
            if (ff & FoldRadial) {
                float n = inst.foldParams[3];
                if (n > 1.5f) {
                    float sector = 2.0f * kPi / n;
                    float ang = std::atan2(local.z, local.x);
                    float folded = std::fmod(ang + 0.5f * sector, sector) - 0.5f * sector;
                    if (folded < -0.5f * sector) folded += sector;
                    float rr = std::sqrt(local.x * local.x + local.z * local.z);
                    local.x = rr * std::cos(folded);
                    local.z = rr * std::sin(folded);
                }
            }
            float d = primitiveSdfCpu(def, local) * inst.distScale;
            if (!hasAcc) { acc = d; hasAcc = true; }
            else rhs = d;
        } else {
            float a = acc, b = rhs;
            switch (op.op) {
                case ExprOp::Union: acc = std::min(a, b); break;
                case ExprOp::Intersect: acc = std::max(a, b); break;
                case ExprOp::Subtract: acc = std::max(a, -b); break;
                case ExprOp::SmoothUnion: acc = smoothMin(a, b, op.k); break;
                case ExprOp::SmoothSubtract: acc = smoothMax(a, -b, op.k); break;
                case ExprOp::SmoothIntersect: acc = smoothMax(a, b, op.k); break;
                default: acc = std::min(a, b); break;
            }
        }
    }
    return hasAcc ? acc : 1e9f;
}

namespace {

float expressionLipBound(const Expression& expr) {
    float maxLip = 0.0f;
    for (const auto& inst : expr.insts) {
        if (inst.primDef >= expr.defs.size()) continue;
        const auto& def = expr.defs[(size_t)inst.primDef];
        float primLip = 1.0f;
        switch (def.type) {
            case PrimType::Ellipsoid: primLip = 2.0f; break;
            case PrimType::Cone: primLip = 1.6f; break;
            default: primLip = 1.0f; break;
        }
        float rowMax = 0.0f;
        for (int r = 0; r < 3; ++r) {
            float n = std::sqrt(inst.invRot.m[r][0] * inst.invRot.m[r][0] +
                                inst.invRot.m[r][1] * inst.invRot.m[r][1] +
                                inst.invRot.m[r][2] * inst.invRot.m[r][2]);
            rowMax = std::max(rowMax, n);
        }
        float lip = primLip * rowMax * std::fabs(inst.distScale);
        if (inst.foldFlags & FoldRadial) lip *= 4.0f; // conservative for radial fold discontinuity
        maxLip = std::max(maxLip, lip);
    }
    if (!(maxLip > 0.0f) || !std::isfinite(maxLip)) maxLip = 1.0f;
    return maxLip;
}

struct Builder {
    GpuReference& ref;
    const std::vector<float>& grid;
    int dim;
    Vec3 gridMin, gridMax;
    const CompressionConfig& cfg;
    const Expression& expr;
    const SpectralInfo& spectral;
    RecursiveBuildResult& out;

    int maxDepth;
    int maxLods;
    std::vector<int> lodDepth;
    float targetErr;
    float farTol;
    int quantBits;
    int spectralBudgetEff;
    int64_t memoryBudget;
    int64_t projectedBytes = 1024;
    float blendDelta;
    double Lref = 1.0;
    float exprLip = 1.0f;

    std::vector<RecBuildNode> nodes;
    uint64_t totalCoeffCount = 0;
    uint64_t totalCoeffWords = 0;
    uint64_t exprBytes = 0;
    bool usesExpression = false;
    int budgetLimitedLeaves = 0;
    int certifiedLeaves = 0;
    int certifiedTargetLeaves = 0;
    int classifiedLeaves = 0;
    int modelCounts[5] = {0, 0, 0, 0, 0};
    int nodeLimit = 250000;
    double t0 = 0.0;

    std::array<float, kLatticeN> lu{};
    std::array<Vec3, kLatticePts> luv{};
    std::array<std::array<float, kPolyTerms>, kLatticePts> polyBasis{};
    std::array<std::array<float, kSpectralModes>, kLatticePts> cosBasis{};
    std::array<std::array<int, 3>, kSpectralModes> modes{};

    Builder(GpuReference& r, const CompressionConfig& c, const Expression& e, const SpectralInfo& s, RecursiveBuildResult& o)
        : ref(r), grid(r.gridHostCache), dim(r.gridDim), gridMin(r.gridMin), gridMax(r.gridMax), cfg(c), expr(e), spectral(s), out(o) {
        maxDepth = std::clamp(cfg.maxOctreeDepth, 1, 8);
        maxLods = std::clamp(cfg.maxLods, 1, maxDepth + 1);
        if (maxLods <= 1) lodDepth = {maxDepth};
        else {
            lodDepth.resize(maxLods);
            for (int k = 0; k < maxLods; ++k) {
                int v = (int)std::lround((double)k * maxDepth / std::max(1, maxLods - 1));
                lodDepth[k] = std::clamp(v, 0, maxDepth);
            }
            lodDepth[0] = 0; lodDepth.back() = maxDepth;
            for (int k = 1; k < maxLods; ++k) if (lodDepth[k] <= lodDepth[k - 1]) lodDepth[k] = std::min(maxDepth, lodDepth[k - 1] + 1);
            for (int k = maxLods - 2; k >= 0; --k) if (lodDepth[k] >= lodDepth[k + 1]) lodDepth[k] = std::max(0, lodDepth[k + 1] - 1);
        }
        targetErr = std::max(1e-5f, cfg.recursiveErrorTarget * std::max(0.05f, cfg.recursiveSubdivisionThreshold));
        farTol = std::max(targetErr * 0.9f, 1e-4f);
        quantBits = cfg.recursiveQuantBits;
        if (quantBits != 8 && quantBits != 16 && quantBits != 32) quantBits = 16;
        // Global GPU spectral statistics modulate the local spectral coefficient budget:
        // low-frequency (smooth) fields retain the full budget, while high-frequency/centroid
        // content spends fewer modes per node and prefers polynomial/subdivision refinement.
        spectralBudgetEff = cfg.recursiveEnableSpectral ? std::max(0, cfg.recursiveSpectralBudget) : 0;
        if (spectral.enabled && spectral.fftComputed && spectralBudgetEff > 1) {
            float g = std::clamp(1.0f - 0.5f * (spectral.spectralCentroid + spectral.highFreqRatio), 0.25f, 1.0f);
            spectralBudgetEff = std::max(1, (int)std::lround((float)spectralBudgetEff * g));
        }
        memoryBudget = cfg.recursiveMemoryBudgetBytes > 0 ? cfg.recursiveMemoryBudgetBytes : (int64_t)1 << 60;
        blendDelta = cfg.recursiveBlendDelta;
        exprBytes = expr.defs.size() * 40 + expr.insts.size() * 76 + expr.ops.size() * 16;
        exprLip = expressionLipBound(expr);
        precompute();
        computeLref();
    }

    inline float gridSample(const Vec3& p) {
        return ref.sampleGridCPU(p);
    }

    void precompute() {
        for (int i = 0; i < kLatticeN; ++i) lu[i] = -1.0f + 2.0f * (float)i / (float)(kLatticeN - 1);
        int idx = 0;
        for (int iz = 0; iz < kLatticeN; ++iz) {
            for (int iy = 0; iy < kLatticeN; ++iy) {
                for (int ix = 0; ix < kLatticeN; ++ix) {
                    float x = lu[ix], y = lu[iy], z = lu[iz];
                    luv[idx] = {x, y, z};
                    auto& b = polyBasis[idx];
                    b[0] = 1.0f; b[1] = x; b[2] = y; b[3] = z;
                    b[4] = x * x; b[5] = x * y; b[6] = x * z; b[7] = y * y; b[8] = y * z; b[9] = z * z;
                    ++idx;
                }
            }
        }
        // Low-frequency cosine basis: mode index = i + 3*j + 9*k, i,j,k in {0,1,2}.
        // (Bit 0 is the constant mode; adaptive selection picks up to K modes by energy.)
        for (int mode = 0; mode < kSpectralModes; ++mode) {
            int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
            modes[mode] = {i, j, k};
            for (int s = 0; s < kLatticePts; ++s) {
                float x = luv[s].x, y = luv[s].y, z = luv[s].z;
                cosBasis[s][mode] = std::cos(i * kPi * (x + 1.0f) * 0.5f) *
                                    std::cos(j * kPi * (y + 1.0f) * 0.5f) *
                                    std::cos(k * kPi * (z + 1.0f) * 0.5f);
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

    static double solveLinear(std::vector<std::vector<double>> A, std::vector<double> b, std::vector<double>& x) {
        int n = (int)b.size();
        x.assign(n, 0.0);
        for (int col = 0; col < n; ++col) {
            int piv = col;
            for (int r = col + 1; r < n; ++r) if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
            if (std::fabs(A[piv][col]) < 1e-14) return 0.0;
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
        return 1.0;
    }

    template <typename BasisFn>
    bool fitBasis(int nTerms, const std::vector<float>& residual, const BasisFn& basisAt,
                  float predictionStrength, std::vector<float>& coeffOut) const {
        std::vector<std::vector<double>> A(nTerms, std::vector<double>(nTerms, 0.0));
        std::vector<double> rhs(nTerms, 0.0);
        double row[kPolyTerms];
        for (int s = 0; s < kLatticePts; ++s) {
            basisAt(s, row);
            double r = residual[s];
            for (int i = 0; i < nTerms; ++i) {
                rhs[i] += row[i] * r;
                for (int j = 0; j < nTerms; ++j) A[i][j] += row[i] * row[j];
            }
        }
        double trace = 0.0; for (int i = 0; i < nTerms; ++i) trace += A[i][i];
        double ridge = 1e-9 + (1.0 - std::clamp((double)predictionStrength, 0.0, 1.0)) * 0.02 * std::max(trace / std::max(nTerms, 1), 1e-6);
        for (int i = 0; i < nTerms; ++i) { A[i][i] += ridge; }
        std::vector<double> x;
        if (solveLinear(A, rhs, x) < 0.5) { coeffOut.assign(nTerms, 0.0f); return false; }
        coeffOut.resize(nTerms);
        for (int i = 0; i < nTerms; ++i) coeffOut[i] = (float)x[i];
        return true;
    }

    void quantize(Model& m, const std::vector<float>& raw) const {
        m.coeff = raw;
        m.quantBits = quantBits;
        m.q.clear();
        if (quantBits == 32) {
            m.step = 1.0f;
            return;
        }
        int qmax = quantBits == 16 ? 32767 : 127;
        float maxAbs = 0.0f;
        for (float v : raw) maxAbs = std::max(maxAbs, std::fabs(v));
        float step = maxAbs > 1e-8f ? maxAbs / (float)qmax : 1.0f;
        m.step = step;
        m.q.resize(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            int qv = (int)std::lround(std::clamp(raw[i] / step, -(float)qmax, (float)qmax));
            m.q[i] = qv;
            m.coeff[i] = (float)qv * step;
        }
    }

    float evalModelLocal(const Model& m, const Vec3& u) const {
        const auto& c = m.coeff;
        if (m.type == MtConstant) return c.empty() ? 0.0f : c[0];
        if (m.type == MtLinear) {
            if (c.size() < 4) return 0.0f;
            return c[0] + c[1] * u.x + c[2] * u.y + c[3] * u.z;
        }
        if (m.type == MtQuadratic) {
            if (c.size() < 10) return 0.0f;
            return c[0] + c[1] * u.x + c[2] * u.y + c[3] * u.z +
                   c[4] * u.x * u.x + c[5] * u.x * u.y + c[6] * u.x * u.z +
                   c[7] * u.y * u.y + c[8] * u.y * u.z + c[9] * u.z * u.z;
        }
        if (m.type == MtSpectral) {
            float v = 0.0f;
            int ci = 0;
            for (int mode = 0; mode < kSpectralModes; ++mode) {
                if ((m.modeMask & (1u << mode)) == 0u) continue;
                if (ci >= (int)c.size()) break;
                int i = modes[mode][0], j = modes[mode][1], k = modes[mode][2];
                float b = std::cos(i * kPi * (u.x + 1.0f) * 0.5f) *
                          std::cos(j * kPi * (u.y + 1.0f) * 0.5f) *
                          std::cos(k * kPi * (u.z + 1.0f) * 0.5f);
                v += c[ci++] * b;
            }
            return v;
        }
        return 0.0f;
    }

    float evalModelWorld(const Model& m, const Vec3& center, float half, const Vec3& p) const {
        if (m.type == MtExpression) return evalExpressionCpu(expr, p);
        Vec3 u{(p.x - center.x) / half, (p.y - center.y) / half, (p.z - center.z) / half};
        return evalModelLocal(m, u);
    }

    std::vector<float> evalModelOnLattice(const Model& m) const {
        std::vector<float> vals(kLatticePts, 0.0f);
        if (m.type == MtConstant) {
            float v = m.coeff.empty() ? 0.0f : m.coeff[0];
            std::fill(vals.begin(), vals.end(), v);
        } else if (m.type == MtLinear || m.type == MtQuadratic) {
            int n = m.type == MtLinear ? 4 : 10;
            if ((int)m.coeff.size() < n) return vals;
            for (int s = 0; s < kLatticePts; ++s) {
                float v = 0.0f;
                for (int k = 0; k < n; ++k) v += m.coeff[k] * polyBasis[s][k];
                vals[s] = v;
            }
        } else if (m.type == MtSpectral) {
            int ci = 0;
            for (int mode = 0; mode < kSpectralModes; ++mode) {
                if ((m.modeMask & (1u << mode)) == 0u) continue;
                if (ci >= (int)m.coeff.size()) break;
                float cv = m.coeff[ci++];
                for (int s = 0; s < kLatticePts; ++s) vals[s] += cv * cosBasis[s][mode];
            }
        }
        return vals;
    }

    void computeModelLip(Model& m, float half) const {
        float lip = 0.0f;
        const auto& c = m.coeff;
        if (m.type == MtConstant) lip = 0.0f;
        else if (m.type == MtLinear && c.size() >= 4) {
            lip = std::sqrt(c[1] * c[1] + c[2] * c[2] + c[3] * c[3]) / std::max(half, 1e-8f);
        } else if (m.type == MtQuadratic && c.size() >= 10) {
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
            lip = maxG / std::max(half, 1e-8f);
        } else if (m.type == MtSpectral) {
            float bound = 0.0f;
            int ci = 0;
            for (int mode = 0; mode < kSpectralModes; ++mode) {
                if ((m.modeMask & (1u << mode)) == 0u) continue;
                if (ci >= (int)c.size()) break;
                float cv = std::fabs(c[ci++]);
                int i = modes[mode][0], j = modes[mode][1], k = modes[mode][2];
                float freq = kPi * 0.5f * std::sqrt((float)(i * i + j * j + k * k));
                bound += cv * freq;
            }
            lip = bound / std::max(half, 1e-8f);
        } else if (m.type == MtExpression) {
            lip = exprLip; // per-primitive CSG chain bound (includes fold conservatism)
        }
        m.lip = lip;
    }

    Model makeConstant(float v) const {
        Model m; m.type = MtConstant; std::vector<float> raw{v}; return m; // quantized later
    }

    std::vector<Model> fitCandidates(const Vec3& center, float half, const std::vector<float>& residual,
                                     bool isRoot, bool& outHasLinear, bool& outHasQuad, bool& outHasSpec) const {
        std::vector<Model> cands;
        outHasLinear = outHasQuad = outHasSpec = false;
        // Constant
        {
            Model m; m.type = MtConstant;
            std::vector<float> raw(1, 0.0f);
            fitBasis(1, residual, [](int s, double* row) { row[0] = 1.0; }, cfg.recursivePredictionStrength, raw);
            quantize(m, raw);
            cands.push_back(m);
        }
        if (cfg.recursiveEnableLinear && cfg.recursiveMaxCoeffs >= 4) {
            Model m; m.type = MtLinear;
            std::vector<float> raw;
            if (fitBasis(4, residual, [&](int s, double* row) {
                    for (int i = 0; i < 4; ++i) row[i] = polyBasis[s][i];
                }, cfg.recursivePredictionStrength, raw)) {
                quantize(m, raw); cands.push_back(m); outHasLinear = true;
            }
        }
        if (cfg.recursiveEnableQuadratic && cfg.recursiveMaxCoeffs >= 10) {
            Model m; m.type = MtQuadratic;
            std::vector<float> raw;
            if (fitBasis(10, residual, [&](int s, double* row) {
                    for (int i = 0; i < 10; ++i) row[i] = polyBasis[s][i];
                }, cfg.recursivePredictionStrength, raw)) {
                quantize(m, raw); cands.push_back(m); outHasQuad = true;
            }
        }
        if (cfg.recursiveEnableSpectral && spectralBudgetEff > 0 && cfg.recursiveMaxCoeffs >= 2) {
            int Kmax = std::min({spectralBudgetEff, cfg.recursiveMaxCoeffs, kSpectralModes});
            if (Kmax >= 2) {
                // Projection magnitudes for adaptive frequency selection (constant mode forced).
                std::array<double, kSpectralModes> energy{};
                double maxRes = 0.0;
                for (float r : residual) maxRes = std::max(maxRes, (double)std::fabs(r));
                for (int mode = 0; mode < kSpectralModes; ++mode) {
                    double num = 0.0, den = 0.0;
                    for (int s = 0; s < kLatticePts; ++s) {
                        double b = cosBasis[s][mode];
                        num += b * residual[s]; den += b * b;
                    }
                    energy[mode] = den > 1e-12 ? std::fabs(num / den) : 0.0;
                }
                std::vector<int> order;
                for (int mode = 1; mode < kSpectralModes; ++mode)
                    if (energy[mode] > std::max(1e-6, 0.001 * maxRes)) order.push_back(mode);
                std::sort(order.begin(), order.end(), [&](int a, int b) { return energy[a] > energy[b]; });
                std::vector<int> chosen; chosen.push_back(0);
                for (int mode : order) { if ((int)chosen.size() >= Kmax) break; chosen.push_back(mode); }
                // Ensure mask/coeff order is ascending by mode index.
                std::sort(chosen.begin(), chosen.end());
                int K = (int)chosen.size();
                std::vector<std::vector<double>> A(K, std::vector<double>(K, 0.0));
                std::vector<double> rhs(K, 0.0);
                std::vector<double> row(K);
                for (int s = 0; s < kLatticePts; ++s) {
                    for (int i = 0; i < K; ++i) row[i] = cosBasis[s][chosen[i]];
                    double r = residual[s];
                    for (int i = 0; i < K; ++i) {
                        rhs[i] += row[i] * r;
                        for (int j = 0; j < K; ++j) A[i][j] += row[i] * row[j];
                    }
                }
                double trace = 0.0; for (int i = 0; i < K; ++i) trace += A[i][i];
                double ridge = 1e-9 + (1.0 - std::clamp((double)cfg.recursivePredictionStrength, 0.0, 1.0)) * 0.02 * std::max(trace / K, 1e-6);
                for (int i = 0; i < K; ++i) A[i][i] += ridge;
                std::vector<double> x;
                if (solveLinear(A, rhs, x) > 0.5) {
                    Model m; m.type = MtSpectral; m.modeMask = 0;
                    std::vector<float> raw(K);
                    for (int i = 0; i < K; ++i) { raw[i] = (float)x[i]; m.modeMask |= (1u << chosen[i]); }
                    quantize(m, raw);
                    cands.push_back(m); outHasSpec = true;
                }
            }
        }
        if (isRoot && cfg.recursiveEnableAnalytical && !expr.ops.empty()) {
            Model m; m.type = MtExpression; m.flags = 0;
            // Absolute root candidate: residual is reference minus parent (zero at root). Evaluate directly.
            auto vals = std::vector<float>(kLatticePts, 0.0f);
            for (int s = 0; s < kLatticePts; ++s) {
                Vec3 p{center.x + luv[s].x * half, center.y + luv[s].y * half, center.z + luv[s].z * half};
                vals[s] = evalExpressionCpu(expr, p);
            }
            // The caller measures expression error separately against absolute reference.
            m.coeff.clear(); m.step = 1.0f; m.quantBits = 32;
            cands.push_back(m);
        }
        return cands;
    }

    static const char* typeName(int t) {
        switch (t) {
            case MtConstant: return "constant";
            case MtLinear: return "linear";
            case MtQuadratic: return "quadratic";
            case MtSpectral: return "spectral";
            case MtExpression: return "analytical";
            default: return "unknown";
        }
    }

    int modelCost(const Model& m) const {
        if (m.type == MtExpression) return 256;
        if (m.type == MtSpectral) return (int)m.coeff.size();
        if (m.type == MtQuadratic) return 10;
        if (m.type == MtLinear) return 4;
        return 1;
    }

    int64_t projectedAfterAddingNodes(int addNodes, int addCoeffWords, bool exprUsed) const {
        int64_t n = (int64_t)nodes.size() + addNodes;
        int64_t oct = n * (52 + 6 * maxLods);
        int64_t fieldBytes = (16 + (int64_t)kDescWords * n + ((int64_t)totalCoeffWords + addCoeffWords)) * 4;
        return 1024 + (exprUsed ? (int64_t)exprBytes : 0) + oct + fieldBytes;
    }

    void buildNode(int idx, const std::vector<int>& ancestors) {
        if ((int)nodes.size() >= nodeLimit) return;
        const Vec3 center = nodes[idx].center;
        const float half = nodes[idx].half;
        const int depth = nodes[idx].depth;

        // Evaluate reference field on local 5^3 lattice.
        std::array<float, kLatticePts> refVals{};
        std::array<Vec3, kLatticePts> worldPts{};
        float minV = 1e9f, maxV = -1e9f, minAbs = 1e9f;
        for (int s = 0; s < kLatticePts; ++s) {
            Vec3 p{center.x + luv[s].x * half, center.y + luv[s].y * half, center.z + luv[s].z * half};
            worldPts[s] = p;
            float v = gridSample(p);
            refVals[s] = v;
            minV = std::min(minV, v); maxV = std::max(maxV, v);
            minAbs = std::min(minAbs, std::fabs(v));
        }
        std::array<float, kLatticePts> parentVals{};
        for (int a : ancestors) {
            const auto& an = nodes[a];
            for (int s = 0; s < kLatticePts; ++s) parentVals[s] += evalModelWorld(an.model, an.center, an.half, worldPts[s]);
        }
        std::vector<float> residual(kLatticePts);
        for (int s = 0; s < kLatticePts; ++s) residual[s] = refVals[s] - parentVals[s];
        bool hasLinear = false, hasQuad = false, hasSpec = false;
        std::vector<Model> cands = fitCandidates(center, half, residual, depth == 0, hasLinear, hasQuad, hasSpec);

        // Evaluate each candidate (quantized already) on the lattice.
        struct Eval { float maxErr = 0.0f, rms = 0.0f; };
        std::vector<Eval> evals(cands.size());
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            Model& m = cands[ci];
            computeModelLip(m, half);
            std::array<float, kLatticePts> mv{};
            if (m.type == MtExpression) {
                for (int s = 0; s < kLatticePts; ++s) mv[s] = evalExpressionCpu(expr, worldPts[s]);
            } else {
                auto vals = evalModelOnLattice(m);
                for (int s = 0; s < kLatticePts; ++s) mv[s] = vals[s];
            }
            double sq = 0.0; float mx = 0.0f;
            for (int s = 0; s < kLatticePts; ++s) {
                float e = residual[s] - mv[s];
                // For expression root candidate: residual at root is ref (parentVals zero).
                mx = std::max(mx, std::fabs(e)); sq += (double)e * e;
            }
            evals[ci].maxErr = mx;
            evals[ci].rms = (float)std::sqrt(sq / kLatticePts);
        }

        // Conservative classification check relative to the trilinear reference field Lipschitz bound.
        float rLat = (float)certTrueCoveringRadius((double)half, kLatticeN);
        float margin = (float)Lref * rLat + 1e-4f;
        bool certOutside = cfg.recursiveEnableClassification && minV > margin;
        bool certInside = cfg.recursiveEnableClassification && maxV < -margin;
        bool classified = false;
        int chosen = -1;

        if (certOutside || certInside) {
            float minBound = certOutside ? (minV - margin) : (-(maxV + margin));
            int bestCheap = -1;
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                const Model& m = cands[ci];
                if (m.type == MtSpectral || m.type == MtExpression) continue;
                if (evals[ci].maxErr <= farTol && evals[ci].maxErr <= std::max(1e-5f, minBound * 0.85f)) {
                    if (bestCheap < 0 || modelCost(m) < modelCost(cands[bestCheap]) ||
                        (modelCost(m) == modelCost(cands[bestCheap]) && evals[ci].maxErr < evals[bestCheap].maxErr))
                        bestCheap = (int)ci;
                }
            }
            if (bestCheap >= 0) {
                chosen = bestCheap;
                classified = true;
                cands[chosen].flags |= RecFlagCertifiedClass;
                cands[chosen].flags |= certOutside ? RecFlagClassOutside : RecFlagClassInside;
            }
        }

        bool leaf = false;
        bool budgetLimited = false;
        if (chosen < 0) {
            // Leaf criterion: cheapest candidate meeting target error.
            int bestCostLeaf = 1 << 30;
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                if (evals[ci].maxErr <= targetErr) {
                    int cost = modelCost(cands[ci]);
                    if (cost < bestCostLeaf || (cost == bestCostLeaf && (chosen < 0 || evals[ci].maxErr < evals[chosen].maxErr))) {
                        bestCostLeaf = cost; chosen = (int)ci;
                    }
                }
            }
            if (chosen >= 0) leaf = true;
        }
        if (chosen < 0) {
            // Choose parent/internal model: best accuracy (prefer cheaper if within 3%).
            int best = 0;
            for (size_t ci = 1; ci < cands.size(); ++ci) {
                if (evals[ci].maxErr < evals[best].maxErr - std::max(1e-6f, evals[best].maxErr * 0.02f)) best = (int)ci;
                else if (std::fabs(evals[ci].maxErr - evals[best].maxErr) <= std::max(1e-6f, evals[best].maxErr * 0.02f) &&
                         modelCost(cands[ci]) < modelCost(cands[best])) best = (int)ci;
            }
            // Extra 3% pass to prefer cheaper model with near-best error.
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                if (evals[ci].maxErr <= evals[best].maxErr * 1.03f + 1e-6f && modelCost(cands[ci]) < modelCost(cands[best]))
                    best = (int)ci;
            }
            chosen = best;
        }

        // Commit chosen model. Hard memory-budget guard: if the fitted coefficients would
        // exceed the configured budget, fall back to a zero-coefficient constant correction and
        // terminate the branch, marking it budget-limited.
        Model model = cands[chosen];
        int addWords = model.coeffWords();
        if (projectedAfterAddingNodes(0, addWords, usesExpression || model.type == MtExpression) > memoryBudget) {
            Model zero;
            zero.type = MtConstant; zero.quantBits = quantBits; zero.step = 1.0f; zero.lip = 0.0f;
            model = zero;
            addWords = 0;
            classified = false;
            leaf = true;
            budgetLimited = true;
            budgetLimitedLeaves++;
            double sq = 0.0; float mx = 0.0f;
            for (int s = 0; s < kLatticePts; ++s) { float e = residual[s]; mx = std::max(mx, std::fabs(e)); sq += (double)e * e; }
            evals[chosen].maxErr = mx;
            evals[chosen].rms = (float)std::sqrt(sq / kLatticePts);
        }
        nodes[idx].model = model;
        nodes[idx].modelType = model.type;
        nodes[idx].classified = classified;
        nodes[idx].budgetLimited = budgetLimited;
        nodes[idx].certified = (model.type != MtExpression);
        nodes[idx].empError = evals[chosen].maxErr;
        nodes[idx].rmsError = evals[chosen].rms;
        nodes[idx].minAbsSample = minAbs;
        float parentLip = 0.0f;
        float parentErr = 0.0f;
        for (int a : ancestors) { parentLip += nodes[a].model.lip; parentErr = std::max(parentErr, nodes[a].empError); }
        nodes[idx].totalLip = parentLip + model.lip;
        nodes[idx].parentEmpError = parentErr;
        if (model.type == MtExpression) usesExpression = true;
        if (classified) {
            nodes[idx].model.flags |= RecFlagCertifiedClass;
            classifiedLeaves++;
        }
        float certBound = nodes[idx].empError + ((float)Lref + nodes[idx].totalLip) * rLat + 1e-4f;
        if (model.type != MtExpression) {
            nodes[idx].certifiedBound = certBound;
            nodes[idx].model.flags |= RecFlagCertifiedError;
        } else {
            nodes[idx].certifiedBound = nodes[idx].empError; // explicitly empirical
        }
        nodes[idx].leaf = classified || leaf || budgetLimited;
        if (nodes[idx].leaf) {
            if (nodes[idx].certified) certifiedLeaves++;
            if (nodes[idx].certified && nodes[idx].certifiedBound <= targetErr) certifiedTargetLeaves++;
        }
        totalCoeffCount += model.coeffCount();
        totalCoeffWords += addWords;
        projectedBytes = projectedAfterAddingNodes(0, 0, usesExpression);
        modelCounts[std::clamp(model.type, 0, 4)]++;
        if (budgetLimited) return;

        if (nodes[idx].leaf) return;
        if (depth >= maxDepth) {
            nodes[idx].leaf = true;
            nodes[idx].depthLimited = true;
            return;
        }
        // Check memory budget for adding 8 children (descriptors + octree/bounds + at least constant coeffs).
        int64_t projectedWithChildren = projectedAfterAddingNodes(8, 8, usesExpression);
        if (projectedWithChildren > memoryBudget || (int)nodes.size() + 8 > nodeLimit) {
            nodes[idx].leaf = true;
            nodes[idx].budgetLimited = true;
            budgetLimitedLeaves++;
            return;
        }
        int first = (int)nodes.size();
        nodes.resize(first + 8);
        nodes[idx].firstChild = first;
        nodes[idx].leaf = false;
        float childHalf = half * 0.5f;
        std::vector<int> childAnc = ancestors;
        childAnc.push_back(idx);
        for (int oct = 0; oct < 8; ++oct) {
            RecBuildNode& c = nodes[first + oct];
            c.center.x = center.x + ((oct & 1) ? childHalf : -childHalf);
            c.center.y = center.y + ((oct & 2) ? childHalf : -childHalf);
            c.center.z = center.z + ((oct & 4) ? childHalf : -childHalf);
            c.half = childHalf;
            c.parent = idx;
            c.depth = depth + 1;
        }
        for (int oct = 0; oct < 8; ++oct) buildNode(first + oct, childAnc);
    }

    bool run(RecursiveBuildResult& res, std::string* errOut) {
        t0 = nowSeconds();
        if (dim < 2 || grid.size() != (size_t)dim * dim * dim) {
            if (errOut) *errOut = "invalid reference grid for recursive algorithm";
            return false;
        }
        nodes.clear();
        RecBuildNode root;
        root.center = (gridMin + gridMax) * 0.5f;
        root.half = (gridMax.x - gridMin.x) * 0.5f;
        root.parent = -1; root.depth = 0;
        nodes.push_back(root);
        projectedBytes = projectedAfterAddingNodes(0, 0, false);
        std::vector<int> anc;
        buildNode(0, anc);
        // Determine near-surface flags from lattice samples/reference around node.
        for (auto& n : nodes) {
            // Sample center/mini lattice: use minAbs at 5^3 corners is already stored; also check center.
            float vc = gridSample(n.center);
            n.nearSurf = (n.minAbsSample < 0.06f) || (std::fabs(vc) < 0.06f) || (n.depth == 0);
        }
        // Build tree nodes / bounds.
        OctreeData tree;
        tree.maxLods = maxLods;
        tree.lodDepth = lodDepth;
        tree.nodes.resize(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& n = nodes[i];
            OctreeNode o;
            o.center = n.center; o.half = n.half;
            o.parent = n.parent;
            o.firstChild = n.firstChild;
            o.depth = n.depth;
            o.flags = (n.leaf ? NodeLeaf : 0u) | (n.nearSurf ? NodeNearSurf : 0u) |
                      ((n.model.type != MtConstant || n.model.coeffCount() > 0) ? NodeHasResidual : 0u);
            o.residualIndex = -1;
            o.maxAvailableLod = maxLods - 1;
            o.primitiveCount = n.model.coeffCount();
            o.explanation = (int32_t)(ExplainRecursiveConstant + std::clamp(n.modelType, 0, 4));
            o.memoryBytes = (float)(52 + 6 * maxLods + kDescWords * 4 + n.model.packedBytes());
            o.evalCost = (float)(1 + n.model.coeffCount());
            o.gradientMagMax = n.totalLip;
            o.gradientMagMean = n.model.lip;
            o.curvatureMax = n.empError;
            o.curvatureMean = n.rmsError;
            o.waveletDetail = n.classified ? 1.0f : 0.0f;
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
        // Pack descriptors and coefficients into GPU words.
        int N = (int)nodes.size();
        int coeffBase = kAlgHeaderWords + kDescWords * N;
        std::vector<uint32_t> words(coeffBase, 0u);
        uint64_t coeffWordCursor = 0;
        for (int i = 0; i < N; ++i) {
            const auto& n = nodes[i];
            const Model& m = n.model;
            int wbase = kAlgHeaderWords + kDescWords * i;
            int coeffWordOff = coeffBase + (int)coeffWordCursor;
            uint32_t flagsWord = (uint32_t)(m.type & 0xFF) | ((m.flags & 0xFu) << 8);
            words[wbase + 0] = flagsWord;
            words[wbase + 1] = (uint32_t)coeffWordOff;
            words[wbase + 2] = (uint32_t)m.coeffCount();
            words[wbase + 3] = floatBits(m.step);
            words[wbase + 4] = floatBits(m.lip);
            words[wbase + 5] = m.modeMask;
            words[wbase + 6] = floatBits(n.certifiedBound);
            words[wbase + 7] = floatBits(n.empError);
            int cw = m.coeffWords();
            if (cw > 0) {
                size_t old = words.size();
                words.resize(old + cw, 0u);
                int c = m.coeffCount();
                if (quantBits == 32) {
                    for (int k = 0; k < c; ++k) words[old + k] = floatBits(m.coeff[k]);
                    // pad if cw>c (never)
                } else if (quantBits == 16) {
                    for (int k = 0; k < c; ++k) {
                        uint32_t q = (uint32_t)((uint16_t)(int16_t)m.q[k]);
                        if ((k & 1) == 0) words[old + (k >> 1)] |= q;
                        else words[old + (k >> 1)] |= (q << 16);
                    }
                } else {
                    for (int k = 0; k < c; ++k) {
                        uint32_t q = (uint32_t)((uint8_t)(int8_t)m.q[k]);
                        words[old + (k >> 2)] |= (q << ((k & 3) * 8));
                    }
                }
                coeffWordCursor += cw;
            }
        }
        // Header
        auto hdr = defaultAlgHeaderWords();
        hdr.assign(kAlgHeaderWords, 0u);
        hdr[0] = 5u;
        hdr[1] = (uint32_t)kAlgHeaderWords;
        hdr[2] = (uint32_t)coeffBase;
        hdr[3] = (uint32_t)N;
        hdr[4] = floatBits(blendDelta);
        hdr[5] = (uint32_t)quantBits;
        hdr[6] = 0u;
        hdr[7] = (uint32_t)maxDepth;
        hdr[8] = (uint32_t)totalCoeffCount;
        hdr[9] = (uint32_t)coeffWordCursor;
        hdr[10] = (uint32_t)maxLods;
        hdr[11] = usesExpression ? 1u : 0u;
        for (int i = 0; i < kAlgHeaderWords; ++i) words[i] = hdr[i];

        AlgorithmData alg;
        alg.algorithm = CompressionAlgorithm::Recursive;
        alg.evaluatorType = 5;
        alg.gpuWords = std::move(words);
        alg.storedFieldBytes = alg.gpuWords.size() * 4;
        alg.runtimeFieldBytes = alg.storedFieldBytes;

        res.tree = std::move(tree);
        res.alg = std::move(alg);
        res.usesExpression = usesExpression;
        res.coefficientCount = totalCoeffCount;
        res.modelDescriptorCount = nodes.size();
        res.coefficientBytes = totalCoeffWords * 4;
        res.certifiedLeaves = certifiedLeaves;
        res.classifiedLeaves = classifiedLeaves;
        res.budgetLimitedLeaves = budgetLimitedLeaves;
        for (int i = 0; i < 5; ++i) res.modelNodeCounts[i] = modelCounts[i];
        res.buildTimeSec = nowSeconds() - t0;
        res.log.push_back(fmt("Recursive algorithm: %d nodes (%d leaves, depth %d), %llu coefficients (%llu words), modelTypes const=%d linear=%d quad=%d spectral=%d expr=%d, classifiedLeaves=%d certifiedLeaves=%d certifiedWithinTarget=%d budgetLimited=%d, quantization=%d-bit, spectralBudget=%d, target=%.5f, blendDelta=%.3f, build %.3fs",
            (int)nodes.size(), res.tree.leafCount, maxDepth,
            (unsigned long long)totalCoeffCount, (unsigned long long)totalCoeffWords,
            modelCounts[0], modelCounts[1], modelCounts[2], modelCounts[3], modelCounts[4],
            classifiedLeaves, certifiedLeaves, certifiedTargetLeaves, budgetLimitedLeaves, quantBits, spectralBudgetEff, targetErr, blendDelta, res.buildTimeSec));
        return true;
    }
};

} // namespace

bool buildRecursiveAlgorithm(GpuReference& ref, const CompressionConfig& cfg, const Expression& expr,
                             const SpectralInfo& spectral, RecursiveBuildResult& out,
                             std::string* errOut) {
    Builder b(ref, cfg, expr, spectral, out);
    return b.run(out, errOut);
}

} // namespace sdfc
