#include "XdfBuilder.hpp"
#include "Algorithms.hpp"
#include "Serialization.hpp"
#include "Certification.hpp"
#include "../core/Util.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace sdfc {

namespace {

constexpr int kTrainN = 5;
constexpr int kTrainPts = 125;
constexpr int kValN = 4;
constexpr int kValPts = 64;
constexpr int kTerms = 10;

inline uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float ubits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

struct BasisTable {
    float trainU[kTrainPts][3]{};
    float trainB[kTrainPts][kTerms]{};
    float valU[kValPts][3]{};
    float valB[kValPts][kTerms]{};
    float maxAbsBasisTerm[kTerms]{};
    BasisTable() {
        int idx = 0;
        for (int iz = 0; iz < kTrainN; ++iz)
        for (int iy = 0; iy < kTrainN; ++iy)
        for (int ix = 0; ix < kTrainN; ++ix) {
            float x = -1.0f + 2.0f * (float)ix / (float)(kTrainN - 1);
            float y = -1.0f + 2.0f * (float)iy / (float)(kTrainN - 1);
            float z = -1.0f + 2.0f * (float)iz / (float)(kTrainN - 1);
            trainU[idx][0] = x; trainU[idx][1] = y; trainU[idx][2] = z;
            float b[kTerms] = {1.0f, x, y, z, x*x, x*y, x*z, y*y, y*z, z*z};
            for (int k = 0; k < kTerms; ++k) { trainB[idx][k] = b[k]; maxAbsBasisTerm[k] = std::max(maxAbsBasisTerm[k], std::fabs(b[k])); }
            ++idx;
        }
        idx = 0;
        for (int iz = 0; iz < kValN; ++iz)
        for (int iy = 0; iy < kValN; ++iy)
        for (int ix = 0; ix < kValN; ++ix) {
            float x = -0.75f + 0.5f * (float)ix;
            float y = -0.75f + 0.5f * (float)iy;
            float z = -0.75f + 0.5f * (float)iz;
            valU[idx][0] = x; valU[idx][1] = y; valU[idx][2] = z;
            float b[kTerms] = {1.0f, x, y, z, x*x, x*y, x*z, y*y, y*z, z*z};
            for (int k = 0; k < kTerms; ++k) { valB[idx][k] = b[k]; maxAbsBasisTerm[k] = std::max(maxAbsBasisTerm[k], std::fabs(b[k])); }
            ++idx;
        }
    }
};
const BasisTable& basisTable() { static BasisTable t; return t; }

inline void polyBasis(float x, float y, float z, double b[kTerms]) {
    b[0] = 1.0; b[1] = x; b[2] = y; b[3] = z;
    b[4] = (double)x * x; b[5] = (double)x * y; b[6] = (double)x * z;
    b[7] = (double)y * y; b[8] = (double)y * z; b[9] = (double)z * z;
}
inline double evalPolyLocal(const double c[kTerms], float x, float y, float z) {
    double b[kTerms]; polyBasis(x, y, z, b);
    double v = 0.0; for (int i = 0; i < kTerms; ++i) v += c[i] * b[i];
    return v;
}
inline double evalPolyWorld(const double q[kTerms], double x, double y, double z) {
    return q[0] + q[1]*x + q[2]*y + q[3]*z + q[4]*x*x + q[5]*x*y + q[6]*x*z
         + q[7]*y*y + q[8]*y*z + q[9]*z*z;
}
inline double evalPolyWorldF(const float q[kTerms], float x, float y, float z) {
    double X = x, Y = y, Z = z;
    return q[0] + q[1]*X + q[2]*Y + q[3]*Z + (double)q[4]*X*X + (double)q[5]*X*Y + (double)q[6]*X*Z
         + (double)q[7]*Y*Y + (double)q[8]*Y*Z + (double)q[9]*Z*Z;
}
// Compose local residual coefficients into a world-coordinate quadratic:
// Q_world <- Q_parent + R_local((p - center) / half).
inline void addLocalResidualToWorld(const double parent[kTerms], const double local[kTerms],
                                    const Vec3& center, float half, double out[kTerms]) {
    double s = 1.0 / std::max((double)half, 1e-12);
    double tx = -(double)center.x * s;
    double ty = -(double)center.y * s;
    double tz = -(double)center.z * s;
    double c0 = local[0], cx = local[1], cy = local[2], cz = local[3];
    double cxx = local[4], cxy = local[5], cxz = local[6];
    double cyy = local[7], cyz = local[8], czz = local[9];
    double d[kTerms]{};
    d[0] = c0 + cx*tx + cy*ty + cz*tz + cxx*tx*tx + cxy*tx*ty + cxz*tx*tz + cyy*ty*ty + cyz*ty*tz + czz*tz*tz;
    d[1] = cx*s + cxx*2.0*tx*s + cxy*s*ty + cxz*s*tz;
    d[2] = cy*s + cxy*tx*s + cyy*2.0*ty*s + cyz*s*tz;
    d[3] = cz*s + cxz*tx*s + cyz*ty*s + czz*2.0*tz*s;
    d[4] = cxx*s*s;
    d[5] = cxy*s*s;
    d[6] = cxz*s*s;
    d[7] = cyy*s*s;
    d[8] = cyz*s*s;
    d[9] = czz*s*s;
    for (int i = 0; i < kTerms; ++i) out[i] = parent[i] + d[i];
}

inline uint32_t interleave3(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t r = 0;
    for (int i = 0; i < 10; ++i) {
        r |= ((x >> i) & 1u) << (3 * i);
        r |= ((y >> i) & 1u) << (3 * i + 1);
        r |= ((z >> i) & 1u) << (3 * i + 2);
    }
    return r;
}
inline int popcount32(uint32_t v) { int c = 0; while (v) { v &= v - 1u; ++c; } return c; }

// Solve dense n x n linear system A x = b via Gauss-Jordan with partial pivoting.
bool solveSmall(std::vector<double>& A, std::vector<double>& b, int n, std::vector<double>& x) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r) if (std::fabs(A[r*n + col]) > std::fabs(A[piv*n + col])) piv = r;
        if (std::fabs(A[piv*n + col]) < 1e-14) return false;
        if (piv != col) {
            for (int c = 0; c < n; ++c) std::swap(A[piv*n + c], A[col*n + c]);
            std::swap(b[piv], b[col]);
        }
        double d = A[col*n + col];
        for (int c = col; c < n; ++c) A[col*n + c] /= d;
        b[col] /= d;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = A[r*n + col];
            if (f == 0.0) continue;
            for (int c = col; c < n; ++c) A[r*n + c] -= f * A[col*n + c];
            b[r] -= f * b[col];
        }
    }
    x = b;
    return true;
}

struct FitResult {
    bool ok = false;
    float maxErr = 1e30f;
    float rms = 1e30f;
    double coeff[kTerms]{};
};

FitResult fitMask(uint32_t mask, const double trainResidual[kTrainPts], const double valResidual[kValPts]) {
    FitResult fr;
    const auto& tab = basisTable();
    int activeIdx[kTerms]; int n = 0;
    for (int k = 0; k < kTerms; ++k) if (mask & (1u << k)) activeIdx[n++] = k;
    if (n == 0) {
        // Zero model: error is just target residual magnitude.
        fr.ok = true;
        for (int k = 0; k < kTerms; ++k) fr.coeff[k] = 0.0;
    } else {
        std::vector<double> A((size_t)n * n, 0.0), rhs((size_t)n, 0.0), x;
        for (int r = 0; r < kTrainPts; ++r) {
            double br[kTerms]; for (int i = 0; i < n; ++i) br[i] = tab.trainB[r][activeIdx[i]];
            for (int i = 0; i < n; ++i) {
                rhs[i] += br[i] * trainResidual[r];
                for (int j = 0; j < n; ++j) A[(size_t)i * n + j] += br[i] * br[j];
            }
        }
        double trace = 0.0; for (int i = 0; i < n; ++i) trace += A[(size_t)i * n + i];
        double ridge = 1e-12 + 1e-10 * std::max(trace / n, 1e-6);
        for (int i = 0; i < n; ++i) A[(size_t)i * n + i] += ridge;
        if (!solveSmall(A, rhs, n, x)) return fr;
        for (int k = 0; k < kTerms; ++k) fr.coeff[k] = 0.0;
        for (int i = 0; i < n; ++i) fr.coeff[activeIdx[i]] = x[i];
    }
    double maxErr = 0.0;
    for (int r = 0; r < kTrainPts; ++r) {
        double v = 0.0; for (int k = 0; k < kTerms; ++k) v += fr.coeff[k] * tab.trainB[r][k];
        maxErr = std::max(maxErr, std::fabs(v - trainResidual[r]));
    }
    double sq = 0.0;
    for (int r = 0; r < kValPts; ++r) {
        double v = 0.0; for (int k = 0; k < kTerms; ++k) v += fr.coeff[k] * tab.valB[r][k];
        double e = std::fabs(v - valResidual[r]);
        maxErr = std::max(maxErr, e);
        sq += e * e;
    }
    fr.maxErr = (float)maxErr;
    fr.rms = (float)std::sqrt(sq / (double)kValPts);
    fr.ok = true;
    return fr;
}

struct BuilderNode {
    int oldIndex = -1;
    int depth = 0;
    int parent = -1;
    int firstChild = -1;
    int oldChildren[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int child[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    Vec3 center{};
    float half = 0.0f;
    uint32_t code = 0;
    int ix = 0, iy = 0, iz = 0;
    uint32_t mask = 0;
    int coeffCount = 0;
    double rawLocal[kTerms]{};
    float localDecoded[kTerms]{};
    int q[10]{};
    int coeffRelWord = 0;
    int pageIndex = 0;
    float pageScale = 1.0f;
    double worldQ[kTerms]{};
    float certBound = 0.0f;
    float combinedLip = 0.0f;
    float empError = 0.0f;
    float rmsError = 0.0f;
    bool internal = false;
    bool leaf = true;
    bool nearSurf = false;
    bool budgetLimited = false;
    bool certOutside = false;
    bool certInside = false;
    bool depthLimited = false;
};

struct LevelInfo {
    int depth = 0;
    int pageIndexSpace = 0;
    int bitsetWords = 0;
    int prefixWords = 0;
    int bitOffset = 0;
    int prefixOffset = 0;
    int pageDirBase = 0;
    int pageCount = 0;
    int cellBase = 0;
    int cellCount = 0;
    std::vector<int> pageIndices; // sorted page ids
    std::vector<int> pageCellBase;
    std::vector<uint32_t> maskLo;
    std::vector<uint32_t> maskHi;
    std::vector<float> scales;
};

struct XdfPageBuild {
    int level = 0;
    int pageIndex = 0;
    uint32_t maskLo = 0, maskHi = 0;
    int cellBase = 0;
    int cellCount = 0;
    float scale = 1.0f;
};

struct Builder {
    CodecContext& ctx;
    const CompressionConfig& cfg;
    const BasisTable& tab;
    int dim;
    Vec3 gridMin, gridMax, invSpacing;
    float spacingX, spacingY, spacingZ;
    float targetErr;
    int maxDepth;
    int maxLods;
    int quantBits;
    float blendDelta;
    int maxNodes;
    bool sparseEnabled;
    std::vector<BuilderNode> nodes;
    std::vector<int> lodDepth;
    int actualMaxDepth = 0;
    int budgetLimitedCount = 0;
    CertProfile certProfile;
    double certTarget = 1e9;
    int certUnresolvedLeaves = 0;
    double buildStart = 0.0;
    double sampleTime = 0.0;

    Builder(CodecContext& c, const CompressionConfig& cfgIn)
        : ctx(c), cfg(cfgIn), tab(basisTable()) {
        dim = ctx.dim;
        gridMin = ctx.gridMin; gridMax = ctx.gridMax;
        spacingX = (gridMax.x - gridMin.x) / (float)std::max(dim - 1, 1);
        spacingY = (gridMax.y - gridMin.y) / (float)std::max(dim - 1, 1);
        spacingZ = (gridMax.z - gridMin.z) / (float)std::max(dim - 1, 1);
        invSpacing = Vec3{1.0f / std::max(spacingX, 1e-9f), 1.0f / std::max(spacingY, 1e-9f), 1.0f / std::max(spacingZ, 1e-9f)};
        targetErr = std::max(1e-5f, cfg.xdfErrorTarget);
        certProfile = certProfileForConfig(cfg.certificationProfile, cfg.certificationErrorTarget,
                                           cfg.certificationMaxUnresolved,
                                           cfg.certificationRequireError, cfg.certificationRequireRegularity,
                                           cfg.certificationRequireSign, cfg.certificationRequireBoundary,
                                           cfg.certificationRequireTopology, cfg.certificationRejectQuantization);
        certTarget = certProfile.customErrorTarget >= 0.0 ? certProfile.customErrorTarget
                   : (double)targetErr * certProfile.errorTargetScale;
        maxDepth = std::clamp(cfg.xdfMaxDepth, 1, kXdfMaxDepth);
        maxLods = std::clamp(cfg.xdfMaxLods, 1, kMaxLods);
        quantBits = cfg.xdfQuantBits;
        if (quantBits != 8 && quantBits != 16 && quantBits != 32) quantBits = 16;
        blendDelta = std::clamp(cfg.xdfBlendDelta, 1e-4f, kXdfMaxBlendDelta);
        maxNodes = std::max(9, cfg.xdfMaxNodes);
        sparseEnabled = cfg.xdfSparse;
    }

    inline float sampleRef(const Vec3& p) const {
        // Direct trilinear sample matching CodecContext::sampleGrid / evalDenseGridAlg.
        Vec3 rel{
            std::clamp((p.x - gridMin.x) / std::max(gridMax.x - gridMin.x, 1e-6f), 0.0f, 1.0f),
            std::clamp((p.y - gridMin.y) / std::max(gridMax.y - gridMin.y, 1e-6f), 0.0f, 1.0f),
            std::clamp((p.z - gridMin.z) / std::max(gridMax.z - gridMin.z, 1e-6f), 0.0f, 1.0f)};
        float fx = rel.x * (float)(dim - 1), fy = rel.y * (float)(dim - 1), fz = rel.z * (float)(dim - 1);
        int x0 = std::clamp((int)std::floor(fx), 0, dim - 2);
        int y0 = std::clamp((int)std::floor(fy), 0, dim - 2);
        int z0 = std::clamp((int)std::floor(fz), 0, dim - 2);
        float tx = std::clamp(fx - (float)x0, 0.0f, 1.0f);
        float ty = std::clamp(fy - (float)y0, 0.0f, 1.0f);
        float tz = std::clamp(fz - (float)z0, 0.0f, 1.0f);
        const auto& g = *ctx.grid;
        auto at = [&](int x, int y, int z) -> float { return g[((size_t)z * dim + y) * dim + x]; };
        float c000 = at(x0,y0,z0), c100 = at(x0+1,y0,z0), c010 = at(x0,y0+1,z0), c110 = at(x0+1,y0+1,z0);
        float c001 = at(x0,y0,z0+1), c101 = at(x0+1,y0,z0+1), c011 = at(x0,y0+1,z0+1), c111 = at(x0+1,y0+1,z0+1);
        float c00 = c000 + (c100 - c000) * tx;
        float c10 = c010 + (c110 - c010) * tx;
        float c01 = c001 + (c101 - c001) * tx;
        float c11 = c011 + (c111 - c011) * tx;
        float c0 = c00 + (c10 - c00) * ty;
        float c1 = c01 + (c11 - c01) * ty;
        return c0 + (c1 - c0) * tz;
    }

    const BuilderNode* findOld(int oldIdx) const { return &nodes[(size_t)oldIdx]; }

    // Fit residual samples for node using inherited world quadratic.
    void fitNode(BuilderNode& node, const double parentQ[kTerms]) {
        // Sample reference and parent approximation at fixed local training + independent validation sets.
        double trainRes[kTrainPts], valRes[kValPts];
        float minAbsSample = 1e9f;
        for (int i = 0; i < kTrainPts; ++i) {
            Vec3 p{node.center.x + tab.trainU[i][0] * node.half,
                   node.center.y + tab.trainU[i][1] * node.half,
                   node.center.z + tab.trainU[i][2] * node.half};
            float ref = sampleRef(p);
            double par = evalPolyWorld(parentQ, p.x, p.y, p.z);
            trainRes[i] = (double)ref - par;
            minAbsSample = std::min(minAbsSample, std::fabs(ref));
        }
        for (int i = 0; i < kValPts; ++i) {
            Vec3 p{node.center.x + tab.valU[i][0] * node.half,
                   node.center.y + tab.valU[i][1] * node.half,
                   node.center.z + tab.valU[i][2] * node.half};
            float ref = sampleRef(p);
            double par = evalPolyWorld(parentQ, p.x, p.y, p.z);
            valRes[i] = (double)ref - par;
            minAbsSample = std::min(minAbsSample, std::fabs(ref));
        }
        FitResult fc = fitMask(0x001u, trainRes, valRes);
        FitResult fl = fitMask(0x00Fu, trainRes, valRes);
        FitResult fq = fitMask(0x3FFu, trainRes, valRes);

        // Candidate selection: cheapest model meeting the empirical target on both training and validation samples.
        uint32_t chosenMask = 0;
        FitResult chosen{};
        bool meets = false;
        float tol = targetErr;
        if (!certProfile.empiricalOnly && certProfile.requireErrorCertificate) {
            // Leave headroom for quantization/expanded-cell certificate terms so
            // the post-quantization certificate can meet the profile target.
            double pt = certProfile.customErrorTarget >= 0.0 ? certProfile.customErrorTarget
                       : (double)targetErr * certProfile.errorTargetScale;
            tol = (float)std::max(1e-6, 0.5 * pt);
        }
        if (fc.ok && fc.maxErr <= tol) { chosen = fc; chosenMask = 0x001u; meets = true; }
        else if (fl.ok && fl.maxErr <= tol) { chosen = fl; chosenMask = 0x00Fu; meets = true; }
        else if (fq.ok && fq.maxErr <= tol) {
            chosen = fq; chosenMask = 0x3FFu; meets = true;
            if (sparseEnabled) {
                // Greedy backward elimination ordered by coefficient contribution. Refit every trial and
                // keep the original samples' max error (training + independent validation) under target.
                int order[kTerms];
                for (int k = 0; k < kTerms; ++k) order[k] = k;
                std::sort(order, order + kTerms, [&](int a, int b) {
                    double wa = std::fabs(chosen.coeff[a]) * tab.maxAbsBasisTerm[a];
                    double wb = std::fabs(chosen.coeff[b]) * tab.maxAbsBasisTerm[b];
                    if (wa != wb) return wa < wb;
                    return a < b;
                });
                uint32_t curMask = chosenMask;
                for (int oi = 0; oi < kTerms; ++oi) {
                    int k = order[oi];
                    uint32_t trialMask = curMask & ~(1u << k);
                    if (trialMask == 0u) continue;
                    FitResult ft = fitMask(trialMask, trainRes, valRes);
                    if (ft.ok && ft.maxErr <= tol) {
                        curMask = trialMask;
                        chosen = ft;
                    }
                }
                chosenMask = curMask;
            }
        }

        node.mask = chosenMask;
        node.coeffCount = popcount32(chosenMask);
        if (!meets) {
            // Internal node uses the full quadratic as the inherited prediction for its children.
            chosen = fq;
            chosenMask = 0x3FFu;
            node.mask = chosenMask;
            node.coeffCount = 10;
            for (int k = 0; k < kTerms; ++k) node.rawLocal[k] = chosen.coeff[k];
            node.empError = (float)chosen.maxErr;
            node.rmsError = (float)chosen.rms;
            node.half = node.half; // keep
            // decide subdivision / leaf depth/budget handling outside
            node.internal = true; node.leaf = false;
            node.nearSurf = minAbsSample < 0.06f || node.depth == 0;
            return;
        }
        for (int k = 0; k < kTerms; ++k) node.rawLocal[k] = chosen.coeff[k];
        node.empError = (float)chosen.maxErr;
        node.rmsError = (float)chosen.rms;
        node.internal = false; node.leaf = true;
        node.nearSurf = minAbsSample < 0.06f || node.depth == 0;
    }

    void processNode(int idx, const double parentQ[kTerms]) {
        fitNode(nodes[(size_t)idx], parentQ);
        BuilderNode nodeCopy = nodes[(size_t)idx];
        if (!nodeCopy.internal) return;
        if (nodeCopy.depth >= maxDepth) {
            nodes[(size_t)idx].internal = false; nodes[(size_t)idx].leaf = true;
            nodes[(size_t)idx].depthLimited = true;
            return;
        }
        if ((int)nodes.size() + 8 > maxNodes) {
            nodes[(size_t)idx].internal = false; nodes[(size_t)idx].leaf = true;
            nodes[(size_t)idx].budgetLimited = true;
            budgetLimitedCount++;
            return;
        }
        // Allocate all eight children first so a later subtree budget stop can never orphan siblings.
        int first = (int)nodes.size();
        double childQ[kTerms];
        double localFull[kTerms];
        for (int k = 0; k < kTerms; ++k) localFull[k] = nodeCopy.rawLocal[k];
        addLocalResidualToWorld(parentQ, localFull, nodeCopy.center, nodeCopy.half, childQ);
        nodes.resize((size_t)first + 8);
        float childHalf = nodeCopy.half * 0.5f;
        for (int oct = 0; oct < 8; ++oct) {
            BuilderNode& c = nodes[(size_t)(first + oct)];
            c = BuilderNode();
            c.oldIndex = first + oct;
            c.depth = nodeCopy.depth + 1;
            c.parent = idx;
            c.center = Vec3{nodeCopy.center.x + ((oct & 1) ? childHalf : -childHalf),
                            nodeCopy.center.y + ((oct & 2) ? childHalf : -childHalf),
                            nodeCopy.center.z + ((oct & 4) ? childHalf : -childHalf)};
            c.half = childHalf;
            c.code = (nodeCopy.code << 3) | (uint32_t)oct;
            c.ix = nodeCopy.ix * 2 + ((oct & 1) ? 1 : 0);
            c.iy = nodeCopy.iy * 2 + ((oct & 2) ? 1 : 0);
            c.iz = nodeCopy.iz * 2 + ((oct & 4) ? 1 : 0);
            actualMaxDepth = std::max(actualMaxDepth, c.depth);
        }
        nodes[(size_t)idx].internal = true;
        nodes[(size_t)idx].leaf = false;
        for (int oct = 0; oct < 8; ++oct) {
            nodes[(size_t)idx].oldChildren[oct] = first + oct;
            processNode(first + oct, childQ);
        }
    }

    int buildRecursive(int depth, const Vec3& center, float half, uint32_t code,
                       const double parentQ[kTerms], int ix, int iy, int iz) {
        int idx = (int)nodes.size();
        nodes.emplace_back();
        BuilderNode& node = nodes.back();
        node.oldIndex = idx;
        node.depth = depth;
        node.parent = -1;
        node.center = center;
        node.half = half;
        node.code = code;
        node.ix = ix; node.iy = iy; node.iz = iz;
        actualMaxDepth = std::max(actualMaxDepth, depth);
        processNode(idx, parentQ);
        return idx;
    }

    // Compute certified bound and combined Lipschitz/empirical statistics from decoded world quadratic.
    void computeCertificate(BuilderNode& node) {
        const double q[kTerms] = {node.worldQ[0], node.worldQ[1], node.worldQ[2], node.worldQ[3], node.worldQ[4],
                                  node.worldQ[5], node.worldQ[6], node.worldQ[7], node.worldQ[8], node.worldQ[9]};
        // The shader maps local coordinates outside [-1,1] through a C1 bounded extension
        // (|u_ext| <= 1+eps); certify and Lipschitz-bound that expanded cell cube.
        double extHalf = (double)node.half * (1.0 + (double)kXdfSmoothExtEps);
        double maxGrad = 0.0;
        for (int c = 0; c < 8; ++c) {
            double x = node.center.x + ((c & 1) ? extHalf : -extHalf);
            double y = node.center.y + ((c & 2) ? extHalf : -extHalf);
            double z = node.center.z + ((c & 4) ? extHalf : -extHalf);
            double gx = q[1] + 2.0*q[4]*x + q[5]*y + q[6]*z;
            double gy = q[2] + q[5]*x + 2.0*q[7]*y + q[8]*z;
            double gz = q[3] + q[6]*x + q[8]*y + 2.0*q[9]*z;
            maxGrad = std::max(maxGrad, std::sqrt(gx*gx + gy*gy + gz*gz));
        }
        node.combinedLip = (float)maxGrad + 1e-5f;

        // Certified bound over the expanded cell cube. For each reference-grid voxel
        // intersecting the cell, clip the voxel to the intersection sub-box. A point in
        // that sub-box lies in the convex hull of its corner reference values and the
        // quadratic model's trilinear interpolant differs from the quadratic by at most
        // (|q_xx| sx^2 + |q_yy| sy^2 + |q_zz| sz^2)/4 (mixed terms are trilinear exact).
        Vec3 cmin{node.center.x - (float)extHalf, node.center.y - (float)extHalf, node.center.z - (float)extHalf};
        Vec3 cmax{node.center.x + (float)extHalf, node.center.y + (float)extHalf, node.center.z + (float)extHalf};
        cmin.x = std::max(cmin.x, gridMin.x); cmin.y = std::max(cmin.y, gridMin.y); cmin.z = std::max(cmin.z, gridMin.z);
        cmax.x = std::min(cmax.x, gridMax.x); cmax.y = std::min(cmax.y, gridMax.y); cmax.z = std::min(cmax.z, gridMax.z);
        int x0 = std::clamp((int)std::floor((cmin.x - gridMin.x) * invSpacing.x), 0, dim - 2);
        int y0 = std::clamp((int)std::floor((cmin.y - gridMin.y) * invSpacing.y), 0, dim - 2);
        int z0 = std::clamp((int)std::floor((cmin.z - gridMin.z) * invSpacing.z), 0, dim - 2);
        int x1 = std::clamp((int)std::floor((cmax.x - gridMin.x) * invSpacing.x), 0, dim - 2);
        int y1 = std::clamp((int)std::floor((cmax.y - gridMin.y) * invSpacing.y), 0, dim - 2);
        int z1 = std::clamp((int)std::floor((cmax.z - gridMin.z) * invSpacing.z), 0, dim - 2);
        const auto& grid = *ctx.grid;
        double maxBound = 0.0;
        double maxErr = 0.0, sq = 0.0; uint64_t count = 0;
        float minAbsRef = 1e9f;
        double dx = (double)spacingX, dy = (double)spacingY, dz = (double)spacingZ;
        auto atGrid = [&](int ix, int iy, int iz) -> double {
            return (double)grid[((size_t)iz * dim + iy) * dim + ix];
        };
        for (int iz = z0; iz <= z1; ++iz) {
            double vz0 = (double)gridMin.z + iz * dz, vz1 = vz0 + dz;
            double sz0 = std::max(vz0, (double)cmin.z), sz1 = std::min(vz1, (double)cmax.z);
            if (sz1 <= sz0) continue;
            for (int iy = y0; iy <= y1; ++iy) {
                double vy0 = (double)gridMin.y + iy * dy, vy1 = vy0 + dy;
                double sy0 = std::max(vy0, (double)cmin.y), sy1 = std::min(vy1, (double)cmax.y);
                if (sy1 <= sy0) continue;
                for (int ix = x0; ix <= x1; ++ix) {
                    double vx0 = (double)gridMin.x + ix * dx, vx1 = vx0 + dx;
                    double sx0 = std::max(vx0, (double)cmin.x), sx1 = std::min(vx1, (double)cmax.x);
                    if (sx1 <= sx0) continue;
                    double g[8] = {
                        atGrid(ix,iy,iz), atGrid(ix+1,iy,iz), atGrid(ix,iy+1,iz), atGrid(ix+1,iy+1,iz),
                        atGrid(ix,iy,iz+1), atGrid(ix+1,iy,iz+1), atGrid(ix,iy+1,iz+1), atGrid(ix+1,iy+1,iz+1)};
                    double swx = sx1 - sx0, swy = sy1 - sy0, swz = sz1 - sz0;
                    double localMaxErr = 0.0;
                    for (int c = 0; c < 8; ++c) {
                        double px = (c & 1) ? sx1 : sx0;
                        double py = (c & 2) ? sy1 : sy0;
                        double pz = (c & 4) ? sz1 : sz0;
                        double fx = std::clamp((px - vx0) / dx, 0.0, 1.0);
                        double fy = std::clamp((py - vy0) / dy, 0.0, 1.0);
                        double fz = std::clamp((pz - vz0) / dz, 0.0, 1.0);
                        double c00 = g[0] + (g[1] - g[0]) * fx;
                        double c10 = g[2] + (g[3] - g[2]) * fx;
                        double c01 = g[4] + (g[5] - g[4]) * fx;
                        double c11 = g[6] + (g[7] - g[6]) * fx;
                        double c0 = c00 + (c10 - c00) * fy;
                        double c1 = c01 + (c11 - c01) * fy;
                        double ref = c0 + (c1 - c0) * fz;
                        double mv = evalPolyWorld(q, px, py, pz);
                        double err = std::fabs(ref - mv);
                        localMaxErr = std::max(localMaxErr, err);
                        maxErr = std::max(maxErr, err);
                        sq += err * err; ++count;
                        minAbsRef = (float)std::min<double>(minAbsRef, std::fabs(ref));
                    }
                    double quadRem = 0.25 * (std::fabs(q[4]) * swx * swx + std::fabs(q[7]) * swy * swy + std::fabs(q[9]) * swz * swz);
                    maxBound = std::max(maxBound, localMaxErr + quadRem);
                }
            }
        }
        double fpMargin = 1e-4 + 2e-5 * (double)node.depth;
        node.certBound = (float)(maxBound + fpMargin);
        node.empError = (float)maxErr;
        node.rmsError = count > 0 ? (float)std::sqrt(sq / (double)count) : 0.0f;
        if (minAbsRef < 0.06f) node.nearSurf = true;

        // Conservative interval sign classification over the owned cell cube:
        // |q(p) - q(center)| <= combinedLip * sqrt(3) * half.
        double q0 = evalPolyWorld(q, node.center.x, node.center.y, node.center.z);
        double diag = std::sqrt(3.0) * (double)node.half;
        double variation = (double)node.combinedLip * diag;
        node.certOutside = (q0 - variation > (double)node.certBound);
        node.certInside = (q0 + variation < -(double)node.certBound);
        if (node.certOutside && node.certInside) node.certInside = false;
    }

    bool run(CodecBuildOutput& out, std::string* errOut) {
        buildStart = nowSeconds();
        if (!ctx.grid || dim < 2 || ctx.grid->size() != (size_t)dim * dim * dim) {
            if (errOut) *errOut = "invalid reference grid for XDF algorithm";
            return false;
        }
        nodes.clear();
        double parentQ[kTerms]{};
        Vec3 rootCenter = (gridMin + gridMax) * 0.5f;
        float rootHalf = std::max((gridMax.x - gridMin.x) * 0.5f, 1e-6f);
        int rootIdx = buildRecursive(0, rootCenter, rootHalf, 0u, parentQ, 0, 0, 0);
        if (rootIdx != 0) { if (errOut) *errOut = "XDF root build failed"; return false; }
        // LOD schedule: the compact base is the active top levels ending at LOD0's cutoff
        // (rather than only the single root quadratic, whose error is intentionally coarse);
        // higher LODs progressively activate deeper residual levels up to the finest tree depth.
        int effMaxDepth = std::max(actualMaxDepth, 0);
        maxDepth = effMaxDepth;
        if (effMaxDepth == 0) {
            maxLods = 1;
            lodDepth.assign(1, 0);
        } else {
            int desired = std::clamp(maxLods, 1, kMaxLods);
            int span = std::min({desired, effMaxDepth + 1, 4});
            maxLods = std::max(span, 1);
            int baseDepth = effMaxDepth - (maxLods - 1);
            baseDepth = std::clamp(baseDepth, 0, effMaxDepth);
            lodDepth.resize(maxLods);
            if (maxLods == 1) lodDepth[0] = baseDepth;
            else {
                for (int l = 0; l < maxLods; ++l) {
                    int v = baseDepth + (int)std::lround((double)l * (effMaxDepth - baseDepth) / (double)(maxLods - 1));
                    lodDepth[l] = std::clamp(v, baseDepth, effMaxDepth);
                }
                lodDepth[0] = baseDepth; lodDepth.back() = effMaxDepth;
                for (int l = 1; l < maxLods; ++l) if (lodDepth[l] <= lodDepth[l - 1]) lodDepth[l] = std::min(effMaxDepth, lodDepth[l - 1] + 1);
                for (int l = maxLods - 2; l >= 0; --l) if (lodDepth[l] >= lodDepth[l + 1]) lodDepth[l] = std::max(baseDepth, lodDepth[l + 1] - 1);
            }
        }

        // Sort nodes by (depth, Morton code). Sibling codes are consecutive, retaining contiguous octant ordering.
        int N = (int)nodes.size();
        std::vector<int> order(N);
        for (int i = 0; i < N; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (nodes[(size_t)a].depth != nodes[(size_t)b].depth) return nodes[(size_t)a].depth < nodes[(size_t)b].depth;
            return nodes[(size_t)a].code < nodes[(size_t)b].code;
        });
        std::vector<int> oldToNew(N, -1);
        for (int n = 0; n < N; ++n) oldToNew[order[n]] = n;
        std::vector<BuilderNode> sorted(N);
        for (int n = 0; n < N; ++n) sorted[n] = nodes[(size_t)order[n]];
        for (int n = 0; n < N; ++n) {
            auto& sn = sorted[(size_t)n];
            if (sn.parent >= 0) sn.parent = oldToNew[sn.parent];
            sn.firstChild = sn.internal ? oldToNew[sn.oldChildren[0]] : -1;
            for (int oct = 0; oct < 8; ++oct) sn.child[oct] = sn.internal ? oldToNew[sn.oldChildren[oct]] : -1;
        }
        // Sanity check sibling contiguity (all 8 children in octant order).
        for (int n = 0; n < N; ++n) {
            auto& sn = sorted[(size_t)n];
            if (!sn.internal) continue;
            for (int oct = 0; oct < 8; ++oct) {
                if (sn.child[oct] != sn.firstChild + oct) {
                    if (errOut) *errOut = "XDF internal node child ordering inconsistent";
                    return false;
                }
            }
        }
        nodes.swap(sorted);

        // Group cells into Morton pages per level.
        std::vector<LevelInfo> levels(maxDepth + 1);
        std::vector<XdfPageBuild> pages;
        for (int d = 0; d <= maxDepth; ++d) {
            LevelInfo& li = levels[(size_t)d];
            li.depth = d;
            int cellsAtDepth = 1 << std::min(3 * d, 24);
            li.pageIndexSpace = std::max(1, cellsAtDepth / kXdfPageCells);
            li.bitsetWords = (li.pageIndexSpace + 31) / 32;
            li.prefixWords = li.bitsetWords;
            // Nodes are sorted by depth then code.
            int start = -1, end = -1;
            for (int i = 0; i < N; ++i) {
                if (nodes[(size_t)i].depth == d) { if (start < 0) start = i; end = i + 1; }
            }
            if (start < 0) continue;
            li.cellBase = start;
            li.cellCount = end - start;
            int i = start;
            while (i < end) {
                int pageIdx = (int)(nodes[(size_t)i].code >> 6);
                int j = i;
                XdfPageBuild pb;
                pb.level = d; pb.pageIndex = pageIdx; pb.cellBase = i;
                float maxAbs = 0.0f;
                while (j < end && (int)(nodes[(size_t)j].code >> 6) == pageIdx) {
                    auto& node = nodes[(size_t)j];
                    uint32_t inPage = node.code & 63u;
                    if (inPage < 32u) pb.maskLo |= (1u << inPage);
                    else pb.maskHi |= (1u << (inPage - 32u));
                    for (int k = 0; k < kTerms; ++k) if (node.mask & (1u << k)) {
                        maxAbs = std::max(maxAbs, (float)std::fabs((float)node.rawLocal[k]));
                    }
                    ++j;
                }
                pb.cellCount = j - i;
                pb.scale = (quantBits == 32) ? 1.0f : (maxAbs > 1e-9f ? maxAbs / (float)((1 << (quantBits - 1)) - 1) : 1.0f);
                li.pageIndices.push_back(pageIdx);
                li.pageCellBase.push_back(i);
                li.maskLo.push_back(pb.maskLo);
                li.maskHi.push_back(pb.maskHi);
                li.scales.push_back(pb.scale);
                pages.push_back(pb);
                for (int n = i; n < j; ++n) nodes[(size_t)n].pageIndex = pageIdx;
                i = j;
            }
            li.pageCount = (int)li.pageIndices.size();
        }

        // Quantize per page with shared page scale and pack coefficients into aligned cell-local word ranges.
        auto qmax = [&]() -> int { return (1 << (quantBits - 1)) - 1; };
        int perWord = 32 / quantBits;
        std::vector<uint32_t> coeffPool;
        uint64_t totalCoeffCount = 0;
        for (int d = 0; d <= maxDepth; ++d) {
            const LevelInfo& li = levels[(size_t)d];
            for (int p = 0; p < li.pageCount; ++p) {
                int start = li.pageCellBase[(size_t)p];
                int end = start;
                // page cells are contiguous in the sorted cell array
                int pageIdx = li.pageIndices[(size_t)p];
                while (end < N && nodes[(size_t)end].depth == d && (int)(nodes[(size_t)end].code >> 6) == pageIdx) ++end;
                float scale = li.scales[(size_t)p];
                for (int n = start; n < end; ++n) {
                    auto& node = nodes[(size_t)n];
                    node.pageScale = scale;
                    node.coeffRelWord = (int)coeffPool.size();
                    uint32_t mask = node.mask;
                    int k = 0;
                    // Gather active terms in ascending index order.
                    int activeIdx[10]; int ac = 0;
                    for (int t = 0; t < kTerms; ++t) if (mask & (1u << t)) activeIdx[ac++] = t;
                    node.coeffCount = ac;
                    totalCoeffCount += (uint64_t)ac;
                    for (int a = 0; a < ac; ++a) {
                        float raw = (float)node.rawLocal[activeIdx[a]];
                        int qi = 0;
                        if (quantBits == 32) qi = 0;
                        else qi = (int)std::lround(std::clamp((double)raw / (double)scale, -(double)qmax(), (double)qmax()));
                        node.q[a] = qi;
                    }
                    int words = (ac + perWord - 1) / perWord;
                    if (words > 0) coeffPool.resize(coeffPool.size() + (size_t)words, 0u);
                    for (int a = 0; a < ac; ++a) {
                        if (quantBits == 32) {
                            coeffPool[(size_t)node.coeffRelWord + (size_t)a] = fbits((float)node.rawLocal[activeIdx[a]]);
                        } else {
                            uint32_t u = (uint32_t)node.q[a] & (quantBits == 16 ? 0xFFFFu : 0xFFu);
                            coeffPool[(size_t)node.coeffRelWord + (size_t)(a / perWord)] |= u << ((a % perWord) * quantBits);
                        }
                    }
                    // Decode back to float local coefficients for exact certification/evaluation accounting.
                    for (int t = 0; t < kTerms; ++t) node.localDecoded[t] = 0.0f;
                    for (int a = 0; a < ac; ++a) {
                        int t = activeIdx[a];
                        float dec;
                        if (quantBits == 32) dec = (float)node.rawLocal[t];
                        else dec = (float)node.q[a] * scale;
                        node.localDecoded[t] = dec;
                    }
                    k = ac; (void)k;
                }
            }
        }

        // Recompute world quadratic, certified bounds, Lipschitz and interval classifications using decoded coefficients.
        for (int n = 0; n < N; ++n) {
            auto& node = nodes[(size_t)n];
            double parentQ[kTerms]{};
            if (node.parent >= 0) {
                for (int k = 0; k < kTerms; ++k) parentQ[k] = nodes[(size_t)node.parent].worldQ[k];
            }
            double local[kTerms]{};
            for (int k = 0; k < kTerms; ++k) local[k] = (double)node.localDecoded[k];
            double wq[kTerms]{};
            addLocalResidualToWorld(parentQ, local, node.center, node.half, wq);
            for (int k = 0; k < kTerms; ++k) node.worldQ[k] = wq[k];
            computeCertificate(node);
        }
        certUnresolvedLeaves = 0;
        int certLeaves = 0;
        if (!certProfile.empiricalOnly) {
            for (const auto& node : nodes) {
                if (node.internal) continue;
                certLeaves++;
                bool certOk = std::isfinite(node.certBound) && node.certBound >= 0.0f &&
                              (!certProfile.requireErrorCertificate || node.certBound <= certTarget + 1e-6);
                if (!certOk) certUnresolvedLeaves++;
            }
        }

        // Compute layout offsets.
        int numLevels = maxDepth + 1;
        int levelTableBase = 16;
        int cursor = levelTableBase + numLevels * kXdfLevelWords;
        int totalBitWords = 0, totalPrefixWords = 0;
        for (auto& li : levels) {
            li.bitOffset = cursor; li.bitOffset = cursor; cursor += li.bitsetWords; totalBitWords += li.bitsetWords;
        }
        for (auto& li : levels) { li.prefixOffset = cursor; cursor += li.prefixWords; totalPrefixWords += li.prefixWords; }
        int pageTableBase = cursor;
        for (auto& li : levels) { li.pageDirBase = cursor; cursor += li.pageCount * kXdfPageWords; }
        int cellTableBase = cursor;
        cursor += N * kXdfCellWords;
        int coeffPoolBase = cursor;
        int coeffPoolWords = (int)coeffPool.size();
        int totalWords = coeffPoolBase + coeffPoolWords;
        std::vector<uint32_t> words((size_t)totalWords, 0u);

        // Header.
        float maxCert = 0.0f, maxLip = 0.0f;
        for (const auto& n : nodes) { maxCert = std::max(maxCert, n.certBound); maxLip = std::max(maxLip, n.combinedLip); }
        words[XdfHdrType] = (uint32_t)kXdfEvalType;
        words[XdfHdrLayoutVersion] = (uint32_t)kXdfLayoutVersion;
        words[XdfHdrMaxDepth] = (uint32_t)maxDepth;
        words[XdfHdrMaxLods] = (uint32_t)maxLods;
        words[XdfHdrQuantBits] = (uint32_t)quantBits;
        words[XdfHdrBlendDelta] = fbits(blendDelta);
        words[XdfHdrCellCount] = (uint32_t)N;
        words[XdfHdrPageCount] = (uint32_t)pages.size();
        words[XdfHdrLevelTableBase] = (uint32_t)levelTableBase;
        words[XdfHdrPageTableBase] = (uint32_t)pageTableBase;
        words[XdfHdrCellTableBase] = (uint32_t)cellTableBase;
        words[XdfHdrCoeffPoolBase] = (uint32_t)coeffPoolBase;
        words[XdfHdrMaxCertBound] = fbits(maxCert);
        words[XdfHdrMaxLip] = fbits(maxLip);
        words[XdfHdrCoeffPoolWords] = (uint32_t)coeffPoolWords;
        words[XdfHdrRootCertBound] = fbits(nodes[0].certBound);

        // Level tables, bitsets and prefix ranks.
        for (int d = 0; d <= maxDepth; ++d) {
            const LevelInfo& li = levels[(size_t)d];
            int lbase = levelTableBase + d * kXdfLevelWords;
            words[(size_t)lbase + 0] = (uint32_t)li.bitOffset;
            words[(size_t)lbase + 1] = (uint32_t)li.prefixOffset;
            words[(size_t)lbase + 2] = (uint32_t)li.pageDirBase;
            words[(size_t)lbase + 3] = (uint32_t)li.pageCount;
            words[(size_t)lbase + 4] = (uint32_t)li.cellBase;
            words[(size_t)lbase + 5] = (uint32_t)li.cellCount;
            words[(size_t)lbase + 6] = (uint32_t)li.pageIndexSpace;
            words[(size_t)lbase + 7] = 0u;
            // Bitset.
            for (int p = 0; p < li.pageCount; ++p) {
                int pi = li.pageIndices[(size_t)p];
                int w = pi >> 5; int b = pi & 31;
                words[(size_t)li.bitOffset + (size_t)w] |= (1u << b);
            }
            // Prefix counts before each word.
            uint32_t acc = 0;
            for (int w = 0; w < li.bitsetWords; ++w) {
                words[(size_t)li.prefixOffset + (size_t)w] = acc;
                uint32_t bw = words[(size_t)li.bitOffset + (size_t)w];
                acc += (uint32_t)popcount32(bw);
            }
        }
        // Page table.
        int pageGlobal = 0;
        for (int d = 0; d <= maxDepth; ++d) {
            const LevelInfo& li = levels[(size_t)d];
            for (int p = 0; p < li.pageCount; ++p, ++pageGlobal) {
                const XdfPageBuild& pb = pages[(size_t)pageGlobal];
                int w = li.pageDirBase + p * kXdfPageWords;
                words[(size_t)w + 0] = pb.maskLo;
                words[(size_t)w + 1] = pb.maskHi;
                words[(size_t)w + 2] = (uint32_t)pb.cellBase;
                words[(size_t)w + 3] = fbits(pb.scale);
            }
        }
        // Cell table.
        int internalCells = 0, leafCells = 0, classifiedOutside = 0, classifiedInside = 0;
        uint64_t totalCellCoeffCount = 0;
        for (int n = 0; n < N; ++n) {
            const auto& node = nodes[(size_t)n];
            int w = cellTableBase + n * kXdfCellWords;
            uint32_t flags = 0;
            if (node.internal) { flags |= XdfFlagInternal; internalCells++; } else leafCells++;
            if (!node.internal && node.certOutside) { flags |= XdfFlagCertifiedOutside; classifiedOutside++; }
            if (!node.internal && node.certInside) { flags |= XdfFlagCertifiedInside; classifiedInside++; }
            if (node.budgetLimited) flags |= XdfFlagBudgetLimited;
            if (node.nearSurf) flags |= XdfFlagNearSurface;
            uint32_t meta = (uint32_t)(node.mask & 0x3FFu)
                          | ((uint32_t)(node.coeffCount & 0x0F) << 10)
                          | ((flags & 0x7u) << 14)
                          | ((uint32_t)(node.pageIndex & 0x7FFFu) << 17);
            words[(size_t)w + 0] = (uint32_t)(coeffPoolBase + node.coeffRelWord);
            words[(size_t)w + 1] = meta;
            words[(size_t)w + 2] = fbits(node.certBound);
            words[(size_t)w + 3] = fbits(node.combinedLip);
            words[(size_t)w + 4] = fbits(node.pageScale);
            words[(size_t)w + 5] = (node.internal && node.firstChild >= 0) ? (uint32_t)node.firstChild : 0xFFFFFFFFu;
            totalCellCoeffCount += (uint64_t)node.coeffCount;
        }
        // Coefficient pool.
        for (int i = 0; i < coeffPoolWords; ++i) words[(size_t)coeffPoolBase + (size_t)i] = coeffPool[(size_t)i];
        (void)totalBitWords; (void)totalPrefixWords;

        // Build octree metadata with matching cell indices (sorted level/Morton order).
        OctreeData tree;
        tree.maxLods = maxLods;
        tree.lodDepth = lodDepth;
        tree.nodes.resize(N);
        for (int n = 0; n < N; ++n) {
            const auto& bn = nodes[(size_t)n];
            OctreeNode o;
            o.center = bn.center; o.half = bn.half;
            o.parent = bn.parent;
            o.firstChild = bn.internal ? bn.firstChild : -1;
            o.depth = bn.depth;
            o.flags = (bn.leaf ? NodeLeaf : 0u) | (bn.nearSurf ? NodeNearSurf : 0u) | (bn.coeffCount > 0 ? NodeHasResidual : 0u);
            o.residualIndex = -1; // XDF uses page layout, not ResidualData records
            o.maxAvailableLod = maxLods - 1;
            o.primitiveCount = bn.coeffCount;
            if (bn.depth == 0 && bn.leaf) o.explanation = ExplainXdfBase;
            else if (bn.certOutside) o.explanation = ExplainXdfClassifiedOutside;
            else if (bn.certInside) o.explanation = ExplainXdfClassifiedInside;
            else if (bn.internal) o.explanation = (bn.budgetLimited ? ExplainXdfBudgetLimited : ExplainXdfSubdivided);
            else o.explanation = (bn.budgetLimited ? ExplainXdfBudgetLimited : ExplainXdfLeaf);
            int coeffWords = (bn.coeffCount + perWord - 1) / perWord;
            o.memoryBytes = (float)(24 + coeffWords * 4);
            o.evalCost = (float)(1 + bn.coeffCount);
            o.gradientMagMean = bn.combinedLip; o.gradientMagMax = bn.combinedLip;
            o.curvatureMean = bn.rmsError; o.curvatureMax = bn.empError;
            o.fitErrorBefore = bn.parent >= 0 ? nodes[(size_t)bn.parent].certBound : 0.0f;
            o.fitErrorAfter = bn.certBound;
            o.surfaceProximity = bn.nearSurf ? 0.0f : 1.0f;
            if (bn.leaf) tree.leafCount++;
            tree.nodes[(size_t)n] = o;
        }
        tree.allocateBounds();
        for (int n = 0; n < N; ++n) {
            for (int l = 0; l < maxLods; ++l) {
                int cutoff = lodDepth[std::min(l, (int)lodDepth.size() - 1)];
                int cur = n;
                while (cur >= 0 && nodes[(size_t)cur].depth > cutoff) cur = nodes[(size_t)cur].parent;
                if (cur < 0) cur = 0;
                float cert = nodes[(size_t)cur].certBound;
                float rms = nodes[(size_t)cur].rmsError;
                tree.errorBounds[(size_t)n * (size_t)maxLods + (size_t)l] = cert;
                tree.rmsErrors[(size_t)n * (size_t)maxLods + (size_t)l] = rms;
                tree.nodes[(size_t)n].errorBound[l] = cert;
                tree.nodes[(size_t)n].rmsError[l] = rms;
            }
        }
        // Ensure monotonic non-increasing bounds with finer LODs where possible; never understate a parent bound.
        for (int n = 0; n < N; ++n) {
            for (int l = 1; l < maxLods; ++l) {
                float prev = tree.nodes[(size_t)n].errorBound[l - 1];
                float cur = tree.nodes[(size_t)n].errorBound[l];
                if (cur > prev) {
                    // A child's certified bound can legitimately exceed a coarse parent's if the parent
                    // certificate is loose on large cells; keep the true value, never fabricate a tighter bound.
                }
            }
        }

        AlgorithmData alg;
        alg.algorithm = CompressionAlgorithm::Xdf;
        alg.evaluatorType = kXdfEvalType;
        alg.gpuWords = std::move(words);
        alg.storedFieldBytes = alg.gpuWords.size() * 4;
        alg.runtimeFieldBytes = alg.storedFieldBytes;
        alg.gridDim = dim; alg.gridMin = gridMin; alg.gridMax = gridMax;

        CodecMetadata cm;
        cm.present = true;
        cm.registryVersion = codecRegistryVersion();
        cm.evaluatorType = kXdfEvalType;
        cm.codecName = "xdf";
        cm.diskBytes = alg.storedFieldBytes;
        cm.runtimeBytes = alg.runtimeFieldBytes;
        cm.poolWords = (uint64_t)coeffPoolWords;
        cm.blockCount = (uint64_t)pages.size();
        cm.quantBits = quantBits;
        cm.blockSize = kXdfPageCells;
        cm.maxLods = maxLods;
        cm.layerCount = maxLods;
        cm.maxRank = 10;
        cm.transform = "sparse-quadratic-parent-predicted";
        cm.wavelet = "";
        cm.boundaryMode = "smoothstep-sibling-blend";
        cm.textureFormat = "";
        cm.runtimeMode = "direct-paged-state-carrying";
        cm.formatFallbackUsed = false;
        cm.descriptorBytes = (uint64_t)N * kXdfCellWords * 4 + (uint64_t)pages.size() * kXdfPageWords * 4
                           + (uint64_t)(numLevels * kXdfLevelWords + totalBitWords + totalPrefixWords) * 4;
        cm.payloadBytes = (uint64_t)coeffPoolWords * 4;
        cm.xdfPages = (uint64_t)pages.size();
        cm.xdfCells = (uint64_t)N;
        cm.xdfInternalCells = (uint64_t)internalCells;
        cm.xdfLeafCells = (uint64_t)leafCells;
        cm.xdfCoeffCount = totalCellCoeffCount;
        cm.xdfCoeffWords = (uint64_t)coeffPoolWords;
        cm.xdfQuantBits = quantBits;
        cm.xdfMaxDepth = maxDepth;
        cm.xdfMaxLods = maxLods;
        cm.xdfClassifiedOutside = classifiedOutside;
        cm.xdfClassifiedInside = classifiedInside;
        cm.xdfBudgetLimited = budgetLimitedCount;
        cm.xdfBlendDelta = blendDelta;
        cm.xdfMaxCertBound = maxCert;
        cm.xdfMaxLip = maxLip;
        float maxEmp = 0.0f; for (const auto& n : nodes) maxEmp = std::max(maxEmp, n.empError);
        cm.xdfEmpiricalMax = maxEmp;
        cm.xdfBuildTimeSec = nowSeconds() - buildStart;

        out.tree = std::move(tree);
        out.alg = std::move(alg);
        out.codec = std::move(cm);
        out.maxDepthReached = maxDepth;
        out.log.push_back(fmt("XDF builder: %d cells (%d internal, %d leaves), %d pages, %d levels (max depth %d), %llu active coeffs (%llu pool words), %d-bit page-shared quantization, blend delta %.3f, certified outside/inside leaves %d/%d, budget-limited %d, max cert bound %.5f, build %.3fs",
            N, internalCells, leafCells, (int)pages.size(), numLevels, maxDepth,
            (unsigned long long)totalCellCoeffCount, (unsigned long long)coeffPoolWords, quantBits, blendDelta,
            classifiedOutside, classifiedInside, budgetLimitedCount, maxCert, cm.xdfBuildTimeSec));
        out.log.push_back(fmt("XDF payload layout: %d words (%.1f KB): level tables %d, bitsets %d, prefix ranks %d, page dirs %d, cell records %d, coefficient pool %d words",
            totalWords, totalWords * 4.0 / 1024.0, numLevels * kXdfLevelWords, totalBitWords, totalPrefixWords,
            (int)pages.size() * kXdfPageWords, N * kXdfCellWords, coeffPoolWords));
        double unresolvedFrac = leafCells > 0 ? (double)certUnresolvedLeaves / (double)leafCells : 0.0;
        out.log.push_back(fmt("XDF certification [%s]: target=%.6f leaves=%d unresolved=%d (%.4f, max %.4f) status=%s",
            certProfileDescription(certProfile).c_str(), certTarget, leafCells, certUnresolvedLeaves,
            unresolvedFrac, certProfile.maxUnresolvedFraction,
            certUnresolvedLeaves == 0 ? "certified_candidates_complete" : "unresolved"));
        if (!certProfile.empiricalOnly && certProfile.requireErrorCertificate &&
            unresolvedFrac > certProfile.maxUnresolvedFraction + 1e-9) {
            if (errOut) *errOut = fmt("certification profile '%s' unresolved leaf fraction %.4f exceeds allowed %.4f (%d of %d leaves above cert target %.6f)",
                                      certProfile.name.c_str(), unresolvedFrac, certProfile.maxUnresolvedFraction,
                                      certUnresolvedLeaves, leafCells, certTarget);
            return false;
        }
        return true;
    }
};

} // namespace

bool validateXdfConfig(const CompressionConfig& cfg, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = "invalid XDF config: " + m; return false; };
    if (cfg.xdfErrorTarget <= 0.0f || !std::isfinite(cfg.xdfErrorTarget)) return fail("error target must be finite and positive");
    if (cfg.xdfMaxDepth < 1 || cfg.xdfMaxDepth > kXdfMaxDepth) return fail("max depth must be in 1..7");
    if (cfg.xdfMaxLods < 1 || cfg.xdfMaxLods > kMaxLods) return fail("LOD count must be in 1..8");
    if (cfg.xdfQuantBits != 8 && cfg.xdfQuantBits != 16 && cfg.xdfQuantBits != 32) return fail("quantization bits must be 8, 16 or 32");
    if (!std::isfinite(cfg.xdfBlendDelta) || cfg.xdfBlendDelta <= 0.0f || cfg.xdfBlendDelta > kXdfMaxBlendDelta)
        return fail(fmt("blend delta must be in (0, %.2f] for bounded single-level blending", kXdfMaxBlendDelta));
    if (cfg.xdfMaxNodes < 9 || cfg.xdfMaxNodes > 500000) return fail("max nodes must be in 9..500000");
    return true;
}

bool buildXdfAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err) {
    if (!ctx.cfg) { if (err) *err = "XDF builder missing config"; return false; }
    if (!validateXdfConfig(*ctx.cfg, err)) return false;
    out = CodecBuildOutput();
    Builder b(ctx, *ctx.cfg);
    return b.run(out, err);
}

bool validateXdfPayload(const CompressedAsset& asset, std::string* err) {
    const auto& w = asset.alg.diskWords.empty() ? asset.alg.gpuWords : asset.alg.diskWords;
    auto fail = [&](const std::string& m) { if (err) *err = "invalid XDF FLDD payload: " + m; return false; };
    if (w.size() < (size_t)kAlgHeaderWords) return fail("truncated header");
    if (w[0] != (uint32_t)kXdfEvalType) return fail("evaluator type mismatch");
    if (w[XdfHdrLayoutVersion] != (uint32_t)kXdfLayoutVersion) return fail("unsupported XDF layout version");
    int maxDepth = (int)w[XdfHdrMaxDepth];
    int maxLods = (int)w[XdfHdrMaxLods];
    int quantBits = (int)w[XdfHdrQuantBits];
    float blendDelta = ubits(w[XdfHdrBlendDelta]);
    int cellCount = (int)w[XdfHdrCellCount];
    int pageCount = (int)w[XdfHdrPageCount];
    int levelBase = (int)w[XdfHdrLevelTableBase];
    int pageTableBase = (int)w[XdfHdrPageTableBase];
    int cellTableBase = (int)w[XdfHdrCellTableBase];
    int coeffPoolBase = (int)w[XdfHdrCoeffPoolBase];
    int coeffPoolWords = (int)w[XdfHdrCoeffPoolWords];
    if (maxDepth < 0 || maxDepth > kXdfMaxDepth) return fail("invalid max depth");
    if (maxLods < 1 || maxLods > kMaxLods) return fail("invalid LOD count");
    if (quantBits != 8 && quantBits != 16 && quantBits != 32) return fail("invalid quantization bits");
    if (!(blendDelta > 0.0f) || !std::isfinite(blendDelta) || blendDelta > kXdfMaxBlendDelta) return fail("invalid blend delta");
    if (cellCount <= 0 || cellCount > 500000) return fail("invalid cell count");
    if (pageCount <= 0 || pageCount > cellCount) return fail("invalid page count");
    if (levelBase != kAlgHeaderWords) return fail("invalid level table base");
    if (!asset.octree.nodes.empty() && (int)asset.octree.nodes.size() != cellCount) return fail("cell count does not match OCTREE node count");
    int numLevels = maxDepth + 1;
    auto inWords = [&](long long off, long long n) { return off >= 0 && n >= 0 && (unsigned long long)(off + n) <= w.size(); };
    if (!inWords(levelBase, (long long)numLevels * kXdfLevelWords)) return fail("level table out of bounds");
    if (!inWords(pageTableBase, (long long)pageCount * kXdfPageWords)) return fail("page table out of bounds");
    if (!inWords(cellTableBase, (long long)cellCount * kXdfCellWords)) return fail("cell table out of bounds");
    if (coeffPoolWords < 0 || !inWords(coeffPoolBase, coeffPoolWords)) return fail("coefficient pool out of bounds");
    int totalPages = 0, totalCells = 0;
    for (int d = 0; d <= maxDepth; ++d) {
        int lb = levelBase + d * kXdfLevelWords;
        int bitOff = (int)w[(size_t)lb + 0], prefixOff = (int)w[(size_t)lb + 1];
        int pdir = (int)w[(size_t)lb + 2], pc = (int)w[(size_t)lb + 3];
        int cb = (int)w[(size_t)lb + 4], cc = (int)w[(size_t)lb + 5], space = (int)w[(size_t)lb + 6];
        if (space <= 0 || space > (1 << 24)) return fail("invalid page index space");
        int bw = (space + 31) / 32;
        if (!inWords(bitOff, bw) || !inWords(prefixOff, bw)) return fail("level bitset/prefix out of bounds");
        if (pdir != pageTableBase + totalPages * kXdfPageWords) return fail("non-contiguous page directory");
        if (!inWords(pdir, (long long)pc * kXdfPageWords)) return fail("level page directory out of bounds");
        if (cb != totalCells) return fail("non-contiguous cell table");
        if (cc < 0 || cb + cc > cellCount) return fail("cell range out of bounds");
        if (pc < 0 || totalPages + pc > pageCount) return fail("page count overflow");
        totalPages += pc; totalCells += cc;
        // Validate prefix rank monotonicity and bitset popcount consistency.
        uint32_t seen = 0;
        for (int wi = 0; wi < bw; ++wi) {
            uint32_t pref = w[(size_t)prefixOff + wi];
            if (pref != seen) return fail("page prefix rank mismatch");
            uint32_t bits = w[(size_t)bitOff + wi];
            seen += (uint32_t)popcount32(bits);
        }
        if ((int)seen != pc) return fail("page bitset popcount mismatch");
        for (int p = 0; p < pc; ++p) {
            int pw = pdir + p * kXdfPageWords;
            uint32_t lo = w[(size_t)pw + 0], hi = w[(size_t)pw + 1];
            int pcb = (int)w[(size_t)pw + 2];
            float scale = ubits(w[(size_t)pw + 3]);
            if (pcb < cb || pcb > cb + cc) return fail("page cell base out of range");
            if (!std::isfinite(scale) || scale <= 0.0f) return fail("invalid page scale");
            int pcells = popcount32(lo) + popcount32(hi);
            if (pcells <= 0 || pcb + pcells > cb + cc) return fail("page mask/cell range invalid");
        }
    }
    if (totalPages != pageCount) return fail("total page count mismatch");
    if (totalCells != cellCount) return fail("total cell count mismatch");
    int cellTableEnd = cellTableBase + cellCount * kXdfCellWords;
    if (coeffPoolBase < cellTableEnd) return fail("coefficient pool overlaps cell table");
    // Cell records and coefficient ranges.
    for (int i = 0; i < cellCount; ++i) {
        int cw = cellTableBase + i * kXdfCellWords;
        int coff = (int)w[(size_t)cw + 0];
        uint32_t meta = w[(size_t)cw + 1];
        int mask = (int)(meta & 0x3FFu);
        int count = (int)((meta >> 10) & 0x0Fu);
        uint32_t flags = (meta >> 14) & 0x7u;
        int pageId = (int)(meta >> 17);
        float cert = ubits(w[(size_t)cw + 2]);
        float lip = ubits(w[(size_t)cw + 3]);
        if (mask == 0u) return fail("empty term mask");
        if (popcount32((uint32_t)mask) != count) return fail("term mask/coefficient count mismatch");
        if ((flags & ~0x7u) != 0u) return fail("unknown cell flags");
        int cellDepth = asset.octree.nodes.empty() ? 0 : asset.octree.nodes[(size_t)i].depth;
        if (cellDepth >= 0 && cellDepth <= maxDepth) {
            int lvl = levelBase + cellDepth * kXdfLevelWords;
            int space = (int)w[(size_t)lvl + 6];
            if (pageId >= space) return fail("cell page index out of range");
        }
        if (!std::isfinite(cert) || cert < 0.0f || !std::isfinite(lip) || lip < 0.0f) return fail("invalid cell bounds");
        float cellScale = ubits(w[(size_t)cw + 4]);
        int childBase = (int)w[(size_t)cw + 5];
        if (!std::isfinite(cellScale) || cellScale <= 0.0f) return fail("invalid cell page scale");
        if ((flags & XdfFlagInternal) != 0u) {
            if (childBase < 0 || childBase + 7 >= cellCount) return fail("invalid child base");
        } else if (childBase != -1) {
            return fail("leaf cell has a child base");
        }
        int perWord = 32 / quantBits;
        int wordsNeeded = (count + perWord - 1) / perWord;
        if (coff < coeffPoolBase || coff + wordsNeeded > coeffPoolBase + coeffPoolWords) return fail("cell coefficient range out of bounds");
        if ((flags & XdfFlagInternal) != 0u && (flags & (XdfFlagCertifiedOutside | XdfFlagCertifiedInside)) != 0u)
            return fail("internal cell cannot be a certified leaf sign region");
        if ((flags & XdfFlagCertifiedOutside) && (flags & XdfFlagCertifiedInside)) return fail("contradictory sign classification");
        if (!asset.octree.nodes.empty()) {
            const auto& nd = asset.octree.nodes[(size_t)i];
            if (nd.depth < 0 || nd.depth > maxDepth) return fail("node depth out of range");
            if (i == 0) {
                if (nd.parent != -1) return fail("root has a parent");
            } else {
                if (nd.parent < 0 || nd.parent >= i) return fail("invalid or cyclic parent reference");
            }
            if (nd.firstChild >= 0) {
                if (nd.firstChild + 7 >= cellCount) return fail("child range out of bounds");
                if ((flags & XdfFlagInternal) == 0u) return fail("octree internal node without XDF internal flag");
                if (childBase != nd.firstChild) return fail("cell child base does not match octree firstChild");
                for (int oct = 0; oct < 8; ++oct) {
                    if (asset.octree.nodes[(size_t)(nd.firstChild + oct)].parent != i) return fail("child parent link mismatch");
                }
            } else if ((flags & XdfFlagInternal) != 0u) return fail("XDF internal flag on octree leaf");
        }
    }
    return true;
}

bool prepareXdfRuntime(CompressedAsset& asset, std::string* err) {
    AlgorithmData& alg = asset.alg;
    if (!alg.diskWords.empty()) {
        alg.gpuWords = alg.diskWords;
    } else if (alg.gpuWords.empty()) {
        if (err) *err = "XDF runtime preparation failed: missing payload";
        return false;
    }
    if (alg.gpuWords.size() < (size_t)kAlgHeaderWords || alg.gpuWords[0] != (uint32_t)kXdfEvalType) {
        if (err) *err = "XDF runtime preparation failed: invalid header";
        return false;
    }
    alg.evaluatorType = kXdfEvalType;
    alg.algorithm = CompressionAlgorithm::Xdf;
    alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;
    if (alg.storedFieldBytes == 0) alg.storedFieldBytes = alg.runtimeFieldBytes;
    return true;
}

bool decodeXdfCell(const CompressedAsset& asset, int cellIndex, XdfCellInfo& out) {
    out = XdfCellInfo();
    const auto& w = asset.alg.gpuWords.empty() ? asset.alg.diskWords : asset.alg.gpuWords;
    if (w.size() < (size_t)kAlgHeaderWords || w[0] != (uint32_t)kXdfEvalType) return false;
    int cellCount = (int)w[XdfHdrCellCount];
    int cellTableBase = (int)w[XdfHdrCellTableBase];
    int quantBits = (int)w[XdfHdrQuantBits];
    if (cellIndex < 0 || cellIndex >= cellCount) return false;
    int cw = cellTableBase + cellIndex * kXdfCellWords;
    if (cw + kXdfCellWords > (int)w.size()) return false;
    out.coeffWordOffset = (int)w[(size_t)cw + 0];
    uint32_t meta = w[(size_t)cw + 1];
    out.termMask = (int)(meta & 0x3FFu);
    out.coeffCount = (int)((meta >> 10) & 0x0Fu);
    out.flags = (meta >> 14) & 0x7u;
    out.pageIndex = (int)(meta >> 17);
    out.certBound = ubits(w[(size_t)cw + 2]);
    out.combinedLip = ubits(w[(size_t)cw + 3]);
    out.pageScale = ubits(w[(size_t)cw + 4]);
    out.childBase = (int)w[(size_t)cw + 5];
    out.coeffs.clear();
    int perWord = 32 / quantBits;
    for (int a = 0; a < out.coeffCount; ++a) {
        float v = 0.0f;
        if (quantBits == 32) {
            v = ubits(w[(size_t)out.coeffWordOffset + (size_t)a]);
        } else {
            uint32_t word = w[(size_t)out.coeffWordOffset + (size_t)(a / perWord)];
            uint32_t u = (word >> ((a % perWord) * quantBits)) & (quantBits == 16 ? 0xFFFFu : 0xFFu);
            int s = (int)u;
            if (quantBits == 16 && s >= 32768) s -= 65536;
            if (quantBits == 8 && s >= 128) s -= 256;
            v = (float)s; // scale filled by caller unless page scale recovered
        }
        out.coeffs.push_back(v);
    }
    out.depth = asset.octree.nodes.empty() ? 0 : asset.octree.nodes[(size_t)cellIndex].depth;
    if (quantBits != 32) for (float& v : out.coeffs) v *= out.pageScale;
    if (!asset.octree.nodes.empty()) out.code = 0;
    out.ok = true;
    return true;
}

bool xdfCostAtLod(const CompressedAsset& asset, int lod, uint64_t& hotBytesOut, uint64_t& coldBytesOut) {
    hotBytesOut = coldBytesOut = 0;
    const auto& w = asset.alg.gpuWords.empty() ? asset.alg.diskWords : asset.alg.gpuWords;
    if (w.size() < (size_t)kAlgHeaderWords || w[0] != (uint32_t)kXdfEvalType) return false;
    int maxDepth = (int)w[XdfHdrMaxDepth];
    int levelBase = (int)w[XdfHdrLevelTableBase];
    int cellTableBase = (int)w[XdfHdrCellTableBase];
    int coeffPoolBase = (int)w[XdfHdrCoeffPoolBase];
    int cutoff = asset.lodDepth.empty() ? maxDepth : asset.lodDepth[std::clamp(lod, 0, (int)asset.lodDepth.size() - 1)];
    cutoff = std::min(cutoff, maxDepth);
    int quantBits = (int)w[XdfHdrQuantBits];
    int perWord = 32 / quantBits;
    for (int d = 0; d <= cutoff; ++d) {
        int lb = levelBase + d * kXdfLevelWords;
        int pc = (int)w[(size_t)lb + 3];
        int cb = (int)w[(size_t)lb + 4], cc = (int)w[(size_t)lb + 5];
        hotBytesOut += (uint64_t)pc * kXdfPageWords * 4;
        int cellEnd = cb + cc;
        for (int i = cb; i < cellEnd; ++i) {
            int cw = cellTableBase + i * kXdfCellWords;
            uint32_t meta = w[(size_t)cw + 1];
            int cnt = (int)((meta >> 10) & 0x0Fu);
            hotBytesOut += (uint64_t)kXdfCellWords * 4 + (uint64_t)((cnt + perWord - 1) / perWord) * 4;
        }
    }
    (void)coeffPoolBase;
    coldBytesOut = (uint64_t)asset.octree.nodes.size() * 48 + asset.octree.errorBounds.size() * 4 + asset.octree.rmsErrors.size() * 2;
    return true;
}

} // namespace sdfc
