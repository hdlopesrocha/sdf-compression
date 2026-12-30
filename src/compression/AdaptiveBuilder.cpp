#include "AdaptiveBuilder.hpp"
#include "AdaptiveCalibration.hpp"
#include "Certification.hpp"
#include "BlockCodecs.hpp"
#include "RecursiveBuilder.hpp"
#include "Serialization.hpp"
#include "../core/Util.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <cctype>
#include <cstdlib>
#include <set>
#include <sstream>
#include <tuple>

namespace sdfc {

namespace {
static constexpr int kAN = 4;          // local sample lattice 4x4x4
static constexpr int kACount = 64;
static constexpr int kADescWords = 16;

static uint32_t afbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float aubits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

struct BasisData {
    double polyB[64][10];
    double polyPinv[10][64];
    double cosB[4][4];
    double cosInv[4][4];
    bool ready = false;
    BasisData() { init(); }
    void init() {
        // Node sample coordinates u = -1 + 2*i/3 for i=0..3.
        auto ucoord = [](int i) { return -1.0 + (2.0 * i) / 3.0; };
        int idx = 0;
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x, ++idx) {
            double ux = ucoord(x), uy = ucoord(y), uz = ucoord(z);
            double b[10] = {1.0, ux, uy, uz, ux*ux, ux*uy, ux*uz, uy*uy, uy*uz, uz*uz};
            for (int k = 0; k < 10; ++k) polyB[idx][k] = b[k];
        }
        // Normal matrix A = B^T B (10x10), inverse via Gauss-Jordan.
        double A[10][20];
        for (int i = 0; i < 10; ++i) {
            for (int j = 0; j < 10; ++j) {
                double s = 0; for (int r = 0; r < 64; ++r) s += polyB[r][i] * polyB[r][j];
                A[i][j] = s;
            }
            for (int j = 0; j < 10; ++j) A[i][10 + j] = (i == j) ? 1.0 : 0.0;
        }
        for (int col = 0; col < 10; ++col) {
            int piv = col;
            for (int r = col + 1; r < 10; ++r) if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
            if (piv != col) for (int c = 0; c < 20; ++c) std::swap(A[piv][c], A[col][c]);
            double d = A[col][col];
            if (std::fabs(d) < 1e-14) d = 1e-14;
            for (int c = 0; c < 20; ++c) A[col][c] /= d;
            for (int r = 0; r < 10; ++r) if (r != col) {
                double f = A[r][col];
                for (int c = 0; c < 20; ++c) A[r][c] -= f * A[col][c];
            }
        }
        // pinv = A^{-1} * B^T
        for (int k = 0; k < 10; ++k) for (int r = 0; r < 64; ++r) {
            double s = 0; for (int j = 0; j < 10; ++j) s += A[k][10 + j] * polyB[r][j];
            polyPinv[k][r] = s;
        }
        // Continuous cosine basis for block transform: cos(k*pi*(u+1)/2), k=0..3.
        const double pi = 3.14159265358979323846;
        for (int i = 0; i < 4; ++i) {
            double th = pi * (ucoord(i) + 1.0) * 0.5;
            for (int k = 0; k < 4; ++k) cosB[i][k] = std::cos(th * k);
        }
        // Invert 4x4 cosB.
        double C[4][8];
        for (int i = 0; i < 4; ++i) { for (int j = 0; j < 4; ++j) C[i][j] = cosB[i][j]; for (int j = 0; j < 4; ++j) C[i][4 + j] = (i == j) ? 1.0 : 0.0; }
        for (int col = 0; col < 4; ++col) {
            int piv = col;
            for (int r = col + 1; r < 4; ++r) if (std::fabs(C[r][col]) > std::fabs(C[piv][col])) piv = r;
            if (piv != col) for (int c = 0; c < 8; ++c) std::swap(C[piv][c], C[col][c]);
            double d = C[col][col]; if (std::fabs(d) < 1e-14) d = 1e-14;
            for (int c = 0; c < 8; ++c) C[col][c] /= d;
            for (int r = 0; r < 4; ++r) if (r != col) { double f = C[r][col]; for (int c = 0; c < 8; ++c) C[r][c] -= f * C[col][c]; }
        }
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) cosInv[i][j] = C[i][4 + j];
        ready = true;
    }
};
static const BasisData& basisData() { static BasisData b; return b; }

static inline int lcIndex(int x, int y, int z) { return x + 4 * (y + 4 * z); }
static inline float uCoord(int i) { return -1.0f + (2.0f * (float)i) / 3.0f; }
static inline float polyEval10(const float c[10], float x, float y, float z, int limit = 10) {
    float v = 0.0f;
    int n = std::clamp(limit, 1, 10);
    for (int k = 0; k < n; ++k) {
        float cv = c[k];
        switch (k) {
            case 0: v += cv; break;
            case 1: v += cv * x; break;
            case 2: v += cv * y; break;
            case 3: v += cv * z; break;
            case 4: v += cv * x * x; break;
            case 5: v += cv * x * y; break;
            case 6: v += cv * x * z; break;
            case 7: v += cv * y * y; break;
            case 8: v += cv * y * z; break;
            default: v += cv * z * z; break;
        }
    }
    return v;
}
static void polyFit(const float samples[64], float coeffOut[10]) {
    const BasisData& bd = basisData();
    for (int k = 0; k < 10; ++k) {
        double s = 0.0;
        for (int r = 0; r < 64; ++r) s += bd.polyPinv[k][r] * (double)samples[r];
        coeffOut[k] = (float)s;
    }
}
static void transformCosForward(const float in[64], float out[64]) {
    const BasisData& bd = basisData();
    double a[64], t[64];
    for (int i = 0; i < 64; ++i) a[i] = in[i];
    auto applyAxis = [&](int axis) {
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int base[4]; double v[4];
            for (int i = 0; i < 4; ++i) {
                int xx = x, yy = y, zz = z;
                if (axis == 0) xx = i; else if (axis == 1) yy = i; else zz = i;
                base[i] = lcIndex(xx, yy, zz);
                v[i] = a[base[i]];
            }
            double o[4] = {0,0,0,0};
            for (int k = 0; k < 4; ++k) for (int i = 0; i < 4; ++i) o[k] += bd.cosInv[k][i] * v[i];
            for (int i = 0; i < 4; ++i) t[base[i]] = o[i];
        }
        for (int i = 0; i < 64; ++i) a[i] = t[i];
    };
    applyAxis(0); applyAxis(1); applyAxis(2);
    for (int i = 0; i < 64; ++i) out[i] = (float)a[i];
}
static void transformCosInverse(const float coeff[64], float out[64]) {
    const BasisData& bd = basisData();
    double a[64], t[64];
    for (int i = 0; i < 64; ++i) a[i] = coeff[i];
    auto applyAxis = [&](int axis) {
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int base[4]; double v[4];
            for (int i = 0; i < 4; ++i) {
                int xx = x, yy = y, zz = z;
                if (axis == 0) xx = i; else if (axis == 1) yy = i; else zz = i;
                base[i] = lcIndex(xx, yy, zz);
                v[i] = a[base[i]];
            }
            double o[4] = {0,0,0,0};
            for (int i = 0; i < 4; ++i) for (int k = 0; k < 4; ++k) o[i] += bd.cosB[i][k] * v[k];
            for (int i = 0; i < 4; ++i) t[base[i]] = o[i];
        }
        for (int i = 0; i < 64; ++i) a[i] = t[i];
    };
    applyAxis(0); applyAxis(1); applyAxis(2);
    for (int i = 0; i < 64; ++i) out[i] = (float)a[i];
}
static void lift3DForward(const float in[64], float out[64], int waveletId, bool periodic) {
    std::vector<float> a(in, in + 64), line(4);
    auto applyAxis = [&](int axis) {
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int base[4];
            for (int i = 0; i < 4; ++i) {
                int xx = x, yy = y, zz = z;
                if (axis == 0) xx = i; else if (axis == 1) yy = i; else zz = i;
                base[i] = lcIndex(xx, yy, zz);
                line[(size_t)i] = a[base[i]];
            }
            if (waveletId == 0) liftingForward1D(line, 0, periodic);
            else if (waveletId == 1) liftingForward1D(line, 1, periodic);
            else liftingForward1D(line, 2, periodic);
            for (int i = 0; i < 4; ++i) a[base[i]] = line[(size_t)i];
        }
    };
    applyAxis(0); applyAxis(1); applyAxis(2);
    for (int i = 0; i < 64; ++i) out[i] = a[i];
}
static void lift3DInverse(const float in[64], float out[64], int waveletId, bool periodic) {
    std::vector<float> a(in, in + 64), line(4);
    auto applyAxis = [&](int axis) {
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int base[4];
            for (int i = 0; i < 4; ++i) {
                int xx = x, yy = y, zz = z;
                if (axis == 0) xx = i; else if (axis == 1) yy = i; else zz = i;
                base[i] = lcIndex(xx, yy, zz);
                line[(size_t)i] = a[base[i]];
            }
            if (waveletId == 0) liftingInverse1D(line, 0, periodic);
            else if (waveletId == 1) liftingInverse1D(line, 1, periodic);
            else liftingInverse1D(line, 2, periodic);
            for (int i = 0; i < 4; ++i) a[base[i]] = line[(size_t)i];
        }
    };
    applyAxis(2); applyAxis(1); applyAxis(0);
    for (int i = 0; i < 64; ++i) out[i] = a[i];
}

// Transform local coordinate and lattice index with signed axis permutation (48 transforms).
static Vec3 transformLocalVec(Vec3 u, int transformId) {
    int permId = std::clamp(transformId / 8, 0, 5);
    int signs = transformId % 8;
    Vec3 p;
    switch (permId) {
        case 0: p = {u.x, u.y, u.z}; break;
        case 1: p = {u.x, u.z, u.y}; break;
        case 2: p = {u.y, u.x, u.z}; break;
        case 3: p = {u.y, u.z, u.x}; break;
        case 4: p = {u.z, u.x, u.y}; break;
        default: p = {u.z, u.y, u.x}; break;
    }
    if (signs & 1) p.x = -p.x;
    if (signs & 2) p.y = -p.y;
    if (signs & 4) p.z = -p.z;
    return p;
}
static int transformLatticeIndex(int x, int y, int z, int transformId) {
    Vec3 u{uCoord(x), uCoord(y), uCoord(z)};
    Vec3 v = transformLocalVec(u, transformId);
    auto idxOf = [](float c) { return std::clamp((int)std::lround((c + 1.0f) * 1.5f), 0, 3); };
    return lcIndex(idxOf(v.x), idxOf(v.y), idxOf(v.z));
}

struct AdaptiveDictionary {
    int D = 0;
    std::vector<std::array<float, 64>> entries;
    // trans[d * 48 + t][sample] = entry[d][ transform mapping of sample ] (T applied to u)
    std::vector<std::array<float, 64>> trans;
};

static void trainAdaptiveDictionary(CodecContext& ctx, int maxDict, AdaptiveDictionary& dict, int& patchCount) {
    int maxPatches = 384;
    std::vector<std::array<float, 64>> patches;
    float halfRoot = (ctx.gridMax.x - ctx.gridMin.x) * 0.5f;
    Vec3 rootCenter = (ctx.gridMin + ctx.gridMax) * 0.5f;
    auto addPatch = [&](Vec3 center, float half) {
        if ((int)patches.size() >= maxPatches) return;
        std::array<float, 64> patch{};
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            Vec3 p = center + Vec3{uCoord(x), uCoord(y), uCoord(z)} * half;
            float s = ctx.sampleGrid(p);
            patch[(size_t)lcIndex(x, y, z)] = s / std::max(half, 1e-6f);
        }
        patches.push_back(patch);
    };
    // Deterministic multi-scale surface-aware patch extraction (matching local octree scales).
    for (int depth = 1; depth <= 4 && (int)patches.size() < maxPatches; ++depth) {
        int n = 1 << depth;
        float half = halfRoot / (float)n;
        int stride = std::max(1, n / 8);
        for (int cz = 0; cz < n && (int)patches.size() < maxPatches; cz += stride)
        for (int cy = 0; cy < n && (int)patches.size() < maxPatches; cy += stride)
        for (int cx = 0; cx < n && (int)patches.size() < maxPatches; cx += stride) {
            Vec3 center = rootCenter + Vec3{((cx + 0.5f) / (float)n - 0.5f) * 2.0f,
                                            ((cy + 0.5f) / (float)n - 0.5f) * 2.0f,
                                            ((cz + 0.5f) / (float)n - 0.5f) * 2.0f} * halfRoot;
            float centerVal = std::fabs(ctx.sampleGrid(center));
            if (centerVal > half * 2.2f) continue;
            addPatch(center, half);
        }
    }
    if (patches.empty()) {
        // Constant far-field patch fallback.
        std::array<float, 64> p{}; p.fill(ctx.sampleGrid(Vec3{0,0,0})); patches.push_back(p);
    }
    patchCount = (int)patches.size();
    int K = std::clamp(maxDict, 1, std::min((int)patches.size(), 64));
    dict.D = K; dict.entries.assign((size_t)K, {});
    // Farthest-first deterministic initialization.
    int first = 0; float bestNorm = -1.0f;
    for (int i = 0; i < (int)patches.size(); ++i) {
        double n = 0; for (float v : patches[(size_t)i]) n += v * v;
        if (n > bestNorm) { bestNorm = (float)n; first = i; }
    }
    std::vector<int> chosen; chosen.push_back(first);
    dict.entries[0] = patches[(size_t)first];
    std::vector<double> minDist((size_t)patches.size(), 1e30);
    auto dist2 = [](const std::array<float,64>& a, const std::array<float,64>& b) {
        double s = 0; for (int i = 0; i < 64; ++i) { double d = a[(size_t)i] - b[(size_t)i]; s += d * d; } return s;
    };
    for (int c = 1; c < K; ++c) {
        int best = 0; double bd = -1.0;
        for (int i = 0; i < (int)patches.size(); ++i) {
            double d = dist2(patches[(size_t)i], dict.entries[(size_t)(c - 1)]);
            if (d < minDist[(size_t)i]) minDist[(size_t)i] = d;
            if (minDist[(size_t)i] > bd) { bd = minDist[(size_t)i]; best = i; }
        }
        chosen.push_back(best);
        dict.entries[(size_t)c] = patches[(size_t)best];
    }
    // Lloyd iterations.
    for (int it = 0; it < 6; ++it) {
        std::vector<std::array<double,64>> sums((size_t)K);
        std::vector<int> counts((size_t)K, 0);
        for (const auto& p : patches) {
            int best = 0; double bd = 1e30;
            for (int k = 0; k < K; ++k) { double d = dist2(p, dict.entries[(size_t)k]); if (d < bd) { bd = d; best = k; } }
            counts[(size_t)best]++;
            for (int j = 0; j < 64; ++j) sums[(size_t)best][(size_t)j] += p[(size_t)j];
        }
        for (int k = 0; k < K; ++k) if (counts[(size_t)k] > 0) {
            for (int j = 0; j < 64; ++j) dict.entries[(size_t)k][(size_t)j] = (float)(sums[(size_t)k][(size_t)j] / counts[(size_t)k]);
        }
    }
    dict.trans.assign((size_t)K * 48, {});
    for (int d = 0; d < K; ++d) for (int t = 0; t < 48; ++t) {
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int src = transformLatticeIndex(x, y, z, t);
            dict.trans[(size_t)(d * 48 + t)][(size_t)lcIndex(x,y,z)] = dict.entries[(size_t)d][(size_t)src];
        }
    }
}

// Quantized model payload helpers.
static int qBytesToWords(int count, int qbits) { return (count * qbits + 31) / 32; }
static void packQuantWords(const std::vector<int32_t>& q, int qbits, std::vector<uint32_t>& wordsOut) {
    wordsOut.clear();
    BitWriter bw;
    int maskBits = qbits >= 32 ? 0 : qbits;
    for (int32_t v : q) {
        if (qbits >= 32) bw.writeBits((uint32_t)v, 32);
        else bw.writeBits((uint32_t)v & ((1u << maskBits) - 1u), maskBits);
    }
    appendBytesAsWords(wordsOut, bw.bytes);
}
static bool unpackQuantWords(const std::vector<uint32_t>& words, int wordOffset, int wordCount, int count, int qbits, std::vector<int32_t>& qOut) {
    qOut.assign((size_t)count, 0);
    if (wordCount <= 0) return count == 0;
    if (wordOffset < 0 || wordOffset + wordCount > (int)words.size()) return false;
    BitReader br;
    br.data = reinterpret_cast<const uint8_t*>(words.data() + wordOffset);
    br.sizeBytes = (size_t)wordCount * 4;
    for (int i = 0; i < count && br.ok; ++i) {
        uint32_t u = br.readBits(qbits);
        if (qbits < 32 && (u & (1u << (qbits - 1)))) u |= ~((1u << qbits) - 1u);
        qOut[(size_t)i] = (int32_t)u;
    }
    return br.ok;
}

// Local predictive block (4x4x4 normalized lattice) encoded into compact residual bytes.
struct LocalPredictiveEncoded {
    int predictor = 0;
    int8_t wx = 0, wy = 0, wz = 0;
    float anchor = 0.0f, step = 1.0f, bias = 0.0f;
    int bits = 8;
    float grid[64];
    std::vector<uint32_t> payload;
    float maxErr = 0.0f, rmsErr = 0.0f;
};
static bool encodeAdaptivePredictive(const float norm[64], int predictorForced, LocalPredictiveEncoded& best) {
    int maxQ = 127; // fixed 8-bit local residual stream
    bool any = false;
    for (int p = 0; p < 4; ++p) {
        if (predictorForced >= 0 && p != predictorForced) continue;
        LocalPredictiveEncoded cand;
        cand.predictor = p; cand.bits = 8;
        cand.anchor = norm[0];
        if (p == 1) fitLinearPredictorWeights(norm, 4, cand.wx, cand.wy, cand.wz);
        // planning pass with original norm as proxy predictor grid
        double sumT = 0.0; std::vector<float> proxy(norm, norm + 64);
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int idx = lcIndex(x, y, z);
            float pred = predictivePredict(proxy.data(), 4, x, y, z, p, cand.wx, cand.wy, cand.wz, cand.anchor);
            sumT += (double)norm[idx] - pred;
        }
        cand.bias = (float)(sumT / 64.0);
        double maxAbs = 0.0;
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int idx = lcIndex(x, y, z);
            float pred = predictivePredict(proxy.data(), 4, x, y, z, p, cand.wx, cand.wy, cand.wz, cand.anchor);
            maxAbs = std::max(maxAbs, std::fabs((double)norm[idx] - pred - cand.bias));
        }
        cand.step = (float)std::max(maxAbs * 1.06 / (double)maxQ, 1e-6);
        std::vector<int32_t> q(64, 0);
        for (int attempt = 0; attempt < 3; ++attempt) {
            std::vector<float> grid(64, 0.0f);
            bool clipped = false; double maxE = 0.0, sumSq = 0.0;
            for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
                int idx = lcIndex(x, y, z);
                float pred = predictivePredict(grid.data(), 4, x, y, z, p, cand.wx, cand.wy, cand.wz, cand.anchor);
                double target = (double)norm[idx] - pred - cand.bias;
                double qf = target / cand.step;
                if (qf > maxQ || qf < -maxQ - 1) clipped = true;
                int32_t qi = (int32_t)std::clamp((long long)std::llround(qf), -(long long)maxQ - 1, (long long)maxQ);
                q[(size_t)idx] = qi;
                grid[(size_t)idx] = (float)((double)pred + cand.bias + (double)qi * cand.step);
                double e = (double)grid[(size_t)idx] - norm[idx];
                maxE = std::max(maxE, std::fabs(e)); sumSq += e * e;
            }
            if (clipped && attempt < 2) { cand.step *= 1.6f; continue; }
            for (int i = 0; i < 64; ++i) cand.grid[i] = grid[(size_t)i];
            cand.maxErr = (float)maxE; cand.rmsErr = (float)std::sqrt(sumSq / 64.0);
            break;
        }
        // Pack 8-bit signed residuals.
        BitWriter bw;
        for (int32_t v : q) bw.writeBits((uint32_t)v & 0xFFu, 8);
        appendBytesAsWords(cand.payload, bw.bytes);
        float score = cand.rmsErr + 0.2f * cand.maxErr;
        if (!any || score < best.rmsErr + 0.2f * best.maxErr) { best = cand; any = true; }
    }
    return any;
}
static bool decodeAdaptivePredictive(const std::vector<uint32_t>& words, int wordOffset, int wordCount, int anchor, int step, int bias,
                                     int predictor, int weights, float outGrid[64]) {
    if (wordCount < 0 || wordOffset < 0 || wordOffset + wordCount > (int)words.size()) return false;
    BitReader br;
    br.data = reinterpret_cast<const uint8_t*>(words.data() + wordOffset);
    br.sizeBytes = (size_t)wordCount * 4;
    std::vector<int32_t> q(64, 0);
    for (int i = 0; i < 64 && br.ok; ++i) {
        uint32_t u = br.readBits(8);
        if (u & 0x80u) u |= 0xFFFFFF00u;
        q[(size_t)i] = (int32_t)u;
    }
    if (!br.ok) return false;
    float anchorF = aubits((uint32_t)anchor), stepF = aubits((uint32_t)step), biasF = aubits((uint32_t)bias);
    int8_t wx = (int8_t)(weights & 0xFFu), wy = (int8_t)((weights >> 8) & 0xFFu), wz = (int8_t)((weights >> 16) & 0xFFu);
    for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        int idx = lcIndex(x, y, z);
        float pred = predictivePredict(outGrid, 4, x, y, z, predictor, wx, wy, wz, anchorF);
        outGrid[idx] = pred + biasF + (float)q[(size_t)idx] * stepF;
    }
    return true;
}

// Measurable regional feature descriptor driving the bounded diverse
// candidate portfolio and cost-weighted multi-objective optimization.
struct RegionalFeatures {
    float curvature = 0.0f;            // normalized lattice Laplacian energy
    float gradientVariation = 0.0f;    // gradient magnitude/orientation variation
    float surfaceProximity = 0.0f;     // [0,1] proximity to zero isosurface
    float complexity = 0.0f;           // combined roughness/high-frequency measure
    float thinFeature = 0.0f;          // sign crossing / narrow feature risk
    float topologyRisk = 0.0f;         // sign-edge crossing disagreement risk
    float signInsideFraction = 0.0f;   // fraction of negative samples
    float difficulty = 0.0f;           // normalized local fitting difficulty
    float repetition = 0.0f;           // dictionary/pattern repetition score
    float symmetry = 0.0f;             // local mirror/axis symmetry score
    float parentPredictionQuality = 0.0f;
    float neighbourMean = 0.0f;        // normalized neighbour field difference
    float neighbourVariance = 0.0f;    // face-neighbour variation
    float expectedEvaluationFrequency = 0.5f;
};

struct AdaptiveModeFlags {
    int stage = 6; // A=0 .. G=6
    bool calibratedCosts = false;
    bool localPareto = false;
    bool globalPareto = false;
    bool grouping = false;
    bool safety = false;
    bool complete = false;
};

static AdaptiveModeFlags parseAdaptiveModeFlags(const std::string& mode, int version) {
    AdaptiveModeFlags f;
    char c = mode.empty() ? 'G' : (char)std::toupper((unsigned char)mode[0]);
    if (version == 1) c = 'A';
    if (c < 'A' || c > 'G') c = 'G';
    f.stage = (int)c - (int)'A';
    f.calibratedCosts = f.stage >= 1;
    f.localPareto = f.stage >= 2;
    f.globalPareto = f.stage >= 3;
    f.grouping = f.stage >= 4;
    f.safety = f.stage >= 5;
    f.complete = f.stage >= 6;
    return f;
}

// Adaptive model record.
struct AdaptiveModel {
    int codec = AdaptiveDirectFallback;
    bool valid = false, hardValid = false, parentPred = false;
    bool paretoRetained = false;
    uint32_t flags = 0;
    uint32_t descW3 = 0, descW4 = 0, descW5 = 0, descW12 = 0, descW14 = 0, descW15 = 0;
    std::vector<uint32_t> payload; // compact disk payload words
    int coeffCount = 0;
    int activeTerms = 10;
    int variantId = 0;
    std::string variantName;
    // CPU evaluation data (also used for parent prediction/classification/metrics).
    float poly[10] = {0};
    float lattice[64] = {0}; // normalized local field for cache/direct/BC4
    std::vector<int> sparseIdx;
    std::vector<float> sparseVals; // normalized coeffs
    int symIndex = -1, transformId = 0;
    float amp = 1.0f, bias = 0.0f;
    int r1 = 0, r2 = 0;
    std::vector<float> cores;
    std::vector<uint32_t> bc4Blocks;
    float bc4Offset = 0.0f, bc4Scale = 1.0f;
    // Metrics / objective
    float empMax = 0.0f, rms = 0.0f, weightedRms = 0.0f, weightedMax = 0.0f, boundaryError = 0.0f, normalErrDeg = 0.0f;
    float localLip = 0.0f, certBound = 0.0f;
    float evalCost = 0.0f;
    uint64_t payloadDiskBytes = 0, payloadRuntimeBytes = 0;
    float dictShareBytes = 0.0f;
    int paretoCount = 0;
    int candidateCount = 0;
    double objective = 1e30;
    // Adaptive 2.0 metrics
    int signMismatchCount = 0;
    float topologyRisk = 0.0f;
    float boundaryGradientError = 0.0f;
    float quantizationRisk = 0.0f;
    float predictedGpuNs = 0.0f;
    float predictedCostNs = 0.0f;
    float expectedEvalWeight = 1.0f;
    double measuredBuildMs = 0.0;
    double deterministicBuildMs = 0.0;
    double lodRefinementCost = 0.0;
    // Prompt 05 shared certification evidence (not serialized; sidecar/audit).
    uint8_t certStatus = 0;
    float certQuantError = 0.0f;
    std::array<double, 10> objectives{};
};

static int runtimePayloadWordsForModel(const AdaptiveModel& m) {
    switch (m.codec) {
        case AdaptiveHybrid:
        case AdaptiveRecursive: return qBytesToWords(10, 32) > 0 ? 10 : 10;
        case AdaptivePredictive: return 32;
        case AdaptiveBlockTransform: {
            int K = m.coeffCount;
            return (K + 1) / 2 + K;
        }
        case AdaptiveGpuTexture: return 8;
        case AdaptiveLiftingWavelet: return 32;
        case AdaptiveSymbol: {
            int K = m.coeffCount;
            return K > 0 ? (K + 1) / 2 + K : 0;
        }
        case AdaptiveTensorTrain: return (int)m.cores.size();
        case AdaptiveDirectFallback: return 32;
        default: return 0;
    }
}

struct NodeBuild {
    Vec3 center{};
    float half = 0.0f;
    int depth = 0, parent = -1, firstChild = -1;
    bool expanded = false;
    bool leaf = true;
    bool budgetLimited = false, depthLimited = false;
    std::vector<AdaptiveModel> candidates;
    int bestIdx = -1;
    float world[64] = {0};
    float norm[64] = {0};
    float refGrad[64][3] = {{0}};
    float weights[64] = {0};
    float minWorld = 1e30f, maxWorld = -1e30f;
    float minAbs = 1e30f, maxAbs = 0.0f;
    int candidateEvals = 0;
    RegionalFeatures features;
    int frontierCount = 0;
    // DP state
    int dpModelIdx = -1;
    bool dpSplit = false;
    struct DPState {
        double rms = 0, maxErr = 0, storageDisk = 0, storageRuntime = 0, evalCost = 0, boundary = 0, objective = 1e30;
    } dp;
};

} // namespace

// Stub definitions for interface functions; full implementation follows below.
bool validateAdaptiveConfig(const CompressionConfig& cfg, std::string* err) {
    if (cfg.adaptiveVersion != 1 && cfg.adaptiveVersion != 2) {
        if (err) *err = "adaptive version must be 1 or 2";
        return false;
    }
    if (cfg.adaptiveMode.empty() || cfg.adaptiveMode.size() > 2) {
        if (err) *err = "adaptive mode must be one of A..G";
        return false;
    }
    char mc = (char)std::toupper((unsigned char)cfg.adaptiveMode[0]);
    if (mc < 'A' || mc > 'G') { if (err) *err = "adaptive mode must be one of A..G"; return false; }
    if (cfg.adaptiveBeamWidth < 1 || cfg.adaptiveBeamWidth > 64) { if (err) *err = "adaptive beam width must be in [1,64]"; return false; }
    if (cfg.adaptiveFrontierCap < 1 || cfg.adaptiveFrontierCap > 64) { if (err) *err = "adaptive frontier cap must be in [1,64]"; return false; }
    if (cfg.adaptivePortfolioLimit < 1 || cfg.adaptivePortfolioLimit > 32) { if (err) *err = "adaptive portfolio limit must be in [1,32]"; return false; }
    if (cfg.adaptiveQuantBits != 8 && cfg.adaptiveQuantBits != 16 && cfg.adaptiveQuantBits != 32) {
        if (err) *err = "adaptive quantization bits must be 8, 16 or 32";
        return false;
    }
    if (cfg.adaptiveMaxDepth < 0 || cfg.adaptiveMaxDepth > 8) { if (err) *err = "adaptive max depth must be in [0,8]"; return false; }
    if (cfg.adaptiveMaxNodes < 1 || cfg.adaptiveMaxNodes > 200000) { if (err) *err = "adaptive max nodes must be in [1,200000]"; return false; }
    if (cfg.adaptiveLods < 1 || cfg.adaptiveLods > kMaxLods) { if (err) *err = "adaptive LODs must be in [1,8]"; return false; }
    if (cfg.adaptiveTensorRank < 1 || cfg.adaptiveTensorRank > 4) { if (err) *err = "adaptive tensor rank must be in [1,4] for 4^3 local regions"; return false; }
    if (cfg.adaptiveDictionarySize < 0 || cfg.adaptiveDictionarySize > 64) { if (err) *err = "adaptive dictionary size must be in [0,64]"; return false; }
    if (cfg.adaptiveWeightError < 0 || cfg.adaptiveWeightStorage < 0 || cfg.adaptiveWeightEval < 0 || cfg.adaptiveWeightMemory < 0 || cfg.adaptiveWeightBoundary < 0) {
        if (err) *err = "adaptive objective weights must be non-negative"; return false;
    }
    std::string ce;
    (void)parseAdaptiveCodecMask(cfg.adaptiveCodecs, &ce);
    if (!ce.empty()) { if (err) *err = ce; return false; }
    return true;
}

uint32_t parseAdaptiveCodecMask(const std::string& list, std::string* err) {
    uint32_t mask = 0;
    size_t start = 0;
    auto trim = [](std::string s) {
        size_t a = 0, b = s.size();
        while (a < b && std::isspace((unsigned char)s[a])) a++;
        while (b > a && std::isspace((unsigned char)s[b-1])) b--;
        return s.substr(a, b - a);
    };
    auto lower = [](std::string s) {
        std::string o; o.reserve(s.size());
        for (char c : s) {
            if (c == '-' || c == ' ' || c == '/') o.push_back('_');
            else o.push_back((char)std::tolower((unsigned char)c));
        }
        return o;
    };
    if (list.empty() || lower(trim(list)) == "all") return (1u << AdaptiveCodecCount) - 1u;
    while (start <= list.size()) {
        size_t comma = list.find(',', start);
        std::string item = lower(trim(list.substr(start, comma == std::string::npos ? std::string::npos : comma - start)));
        if (!item.empty()) {
            int id = -1;
            if (item == "analytical" || item == "analytical_expression" || item == "expression") id = AdaptiveAnalytical;
            else if (item == "hybrid" || item == "hybrid_residual") id = AdaptiveHybrid;
            else if (item == "recursive" || item == "parent_predicted") id = AdaptiveRecursive;
            else if (item == "predictive") id = AdaptivePredictive;
            else if (item == "block_transform" || item == "blocktransform" || item == "transform" || item == "dct") id = AdaptiveBlockTransform;
            else if (item == "gpu_texture" || item == "texture" || item == "bc4") id = AdaptiveGpuTexture;
            else if (item == "lifting_wavelet" || item == "lifting" || item == "wavelet" || item == "cdf53") id = AdaptiveLiftingWavelet;
            else if (item == "symbol" || item == "symbols" || item == "dictionary") id = AdaptiveSymbol;
            else if (item == "tensor_train" || item == "tensor" || item == "tt" || item == "lowrank") id = AdaptiveTensorTrain;
            else if (item == "direct" || item == "direct_fallback" || item == "fallback" || item == "local") id = AdaptiveDirectFallback;
            else { if (err) *err = "unknown adaptive codec '" + item + "'"; return 0; }
            mask |= (1u << id);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (mask == 0) { if (err) *err = "adaptive codec list is empty"; return 0; }
    return mask;
}

bool adaptiveCodecEnabled(const CompressionConfig& cfg, AdaptiveCodecId id) {
    std::string e;
    uint32_t mask = parseAdaptiveCodecMask(cfg.adaptiveCodecs, &e);
    return (mask & (1u << id)) != 0u;
}

const char* adaptiveCodecDisplayName(int codecId) {
    switch (codecId) {
        case AdaptiveAnalytical: return "analytical";
        case AdaptiveHybrid: return "hybrid";
        case AdaptiveRecursive: return "recursive";
        case AdaptivePredictive: return "predictive";
        case AdaptiveBlockTransform: return "block_transform";
        case AdaptiveGpuTexture: return "gpu_texture";
        case AdaptiveLiftingWavelet: return "lifting_wavelet";
        case AdaptiveSymbol: return "symbol";
        case AdaptiveTensorTrain: return "tensor_train";
        case AdaptiveDirectFallback: return "direct_fallback";
        default: return "unknown";
    }
}


namespace {

struct BuildContext {
    CodecContext* cc = nullptr;
    const CompressionConfig* cfg = nullptr;
    const Expression* expr = nullptr;
    const AdaptiveDictionary* dict = nullptr;
    float Lref = 1.0f;
    float dictEntryBytes = 128.0f;
    int qbits = 16;
    const std::vector<NodeBuild>* nodes = nullptr;
    const AdaptiveCalibration* calib = nullptr;
    AdaptiveModeFlags modeFlags;
};

static float latticeLipNorm(const float lat[64]) {
    float maxD[3] = {0,0,0};
    for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        int i = lcIndex(x,y,z);
        if (x < 3) maxD[0] = std::max(maxD[0], std::fabs(lat[lcIndex(x+1,y,z)] - lat[i]));
        if (y < 3) maxD[1] = std::max(maxD[1], std::fabs(lat[lcIndex(x,y+1,z)] - lat[i]));
        if (z < 3) maxD[2] = std::max(maxD[2], std::fabs(lat[lcIndex(x,y,z+1)] - lat[i]));
    }
    return 1.5f * (maxD[0] + maxD[1] + maxD[2]);
}

static float trilinearLattice(const float lat[64], Vec3 u) {
    float gx = clampf((u.x + 1.0f) * 1.5f, 0.0f, 3.0f);
    float gy = clampf((u.y + 1.0f) * 1.5f, 0.0f, 3.0f);
    float gz = clampf((u.z + 1.0f) * 1.5f, 0.0f, 3.0f);
    int x0 = std::min((int)std::floor(gx), 2), y0 = std::min((int)std::floor(gy), 2), z0 = std::min((int)std::floor(gz), 2);
    float fx = gx - x0, fy = gy - y0, fz = gz - z0;
    float c000 = lat[lcIndex(x0,y0,z0)], c100 = lat[lcIndex(x0+1,y0,z0)];
    float c010 = lat[lcIndex(x0,y0+1,z0)], c110 = lat[lcIndex(x0+1,y0+1,z0)];
    float c001 = lat[lcIndex(x0,y0,z0+1)], c101 = lat[lcIndex(x0+1,y0,z0+1)];
    float c011 = lat[lcIndex(x0,y0+1,z0+1)], c111 = lat[lcIndex(x0+1,y0+1,z0+1)];
    float c00 = c000 + (c100-c000)*fx, c10 = c010 + (c110-c010)*fx;
    float c01 = c001 + (c101-c001)*fx, c11 = c011 + (c111-c011)*fx;
    return (c00 + (c10-c00)*fy) * (1.0f - fz) + (c01 + (c11-c01)*fy) * fz;
}

static float evalLatticeNormalized(const float lat[64], Vec3 p, Vec3 center, float half) {
    Vec3 u = (p - center) / std::max(half, 1e-8f);
    return trilinearLattice(lat, u);
}

static void computeRefWorld(const CodecContext& cc, Vec3 center, float half, float world[64]) {
    for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        Vec3 p = center + Vec3{uCoord(x), uCoord(y), uCoord(z)} * half;
        world[lcIndex(x,y,z)] = cc.sampleGrid(p);
    }
}

static void computeLatticeGradients(const float vals[64], float half, float grads[64][3]) {
    float hstep = std::max(half * (2.0f / 3.0f), 1e-8f);
    for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        int i = lcIndex(x,y,z);
        auto diff = [&](int axis) -> float {
            int c[3] = {x,y,z};
            int a[3] = {x,y,z}, b[3] = {x,y,z};
            if (c[axis] > 0 && c[axis] < 3) {
                a[axis]--; b[axis]++;
                return (vals[lcIndex(b[0],b[1],b[2])] - vals[lcIndex(a[0],a[1],a[2])]) / (2.0f * hstep);
            } else if (c[axis] == 0) {
                b[axis] = 1;
                return (vals[lcIndex(b[0],b[1],b[2])] - vals[i]) / hstep;
            } else {
                a[axis] = 2;
                return (vals[i] - vals[lcIndex(a[0],a[1],a[2])]) / hstep;
            }
        };
        grads[i][0] = diff(0); grads[i][1] = diff(1); grads[i][2] = diff(2);
    }
}

static void prepareNodeSamples(const CodecContext& cc, const CompressionConfig& cfg, Vec3 center, float half, NodeBuild& node) {
    node.center = center; node.half = half;
    computeRefWorld(cc, center, half, node.world);
    float grads[64][3];
    computeLatticeGradients(node.world, half, grads);
    node.minWorld = 1e30f; node.maxWorld = -1e30f; node.minAbs = 1e30f; node.maxAbs = 0.0f;
    for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        int i = lcIndex(x,y,z);
        node.norm[i] = node.world[i] / std::max(half, 1e-8f);
        node.minWorld = std::min(node.minWorld, node.world[i]);
        node.maxWorld = std::max(node.maxWorld, node.world[i]);
        node.minAbs = std::min(node.minAbs, std::fabs(node.world[i]));
        node.maxAbs = std::max(node.maxAbs, std::fabs(node.world[i]));
        for (int k = 0; k < 3; ++k) node.refGrad[i][k] = grads[i][k];
        float surfW = 1.0f + 2.0f * std::exp(-std::fabs(node.world[i]) / 0.04f);
        // Curvature proxy from lattice Laplacian (normalized by cell spacing).
        float lap = 0.0f; int cnt = 0;
        for (int dz = -1; dz <= 1; dz += 2) { int zz = z + dz; if (zz >= 0 && zz < 4) { lap += node.world[lcIndex(x,y,zz)]; cnt++; } }
        for (int dy = -1; dy <= 1; dy += 2) { int yy = y + dy; if (yy >= 0 && yy < 4) { lap += node.world[lcIndex(x,yy,z)]; cnt++; } }
        for (int dx = -1; dx <= 1; dx += 2) { int xx = x + dx; if (xx >= 0 && xx < 4) { lap += node.world[lcIndex(xx,y,z)]; cnt++; } }
        lap -= (float)cnt * node.world[i];
        float hstep = std::max(half * (2.0f / 3.0f), 1e-6f);
        float curv = std::fabs(lap) / (hstep * hstep);
        surfW += 0.45f * std::clamp(curv * 0.15f, 0.0f, 1.0f);
        node.weights[i] = std::min(surfW, 4.0f);
    }
    // Store reference gradients in node.refGrad (already assigned per sample).
    (void)cfg;
}

static float polyLipBound(const float coeff[10]) {
    static const float deriv[10] = {0,1,1,1,2,1,1,2,1,2};
    float s = 0.0f;
    for (int k = 0; k < 10; ++k) s += std::fabs(coeff[k]) * deriv[k];
    return s;
}
static float blockTransformLipBound(const std::vector<int>& idx, const std::vector<float>& vals) {
    const float halfPi = 1.57079632679f;
    float s = 0.0f;
    for (size_t j = 0; j < idx.size() && j < vals.size(); ++j) {
        int ci = idx[j];
        int kx = ci & 3, ky = (ci >> 2) & 3, kz = (ci >> 4) & 3;
        s += std::fabs(vals[j]) * halfPi * (float)(kx + ky + kz);
    }
    return s;
}

static void updateModelObjective(AdaptiveModel& m, const CompressionConfig& cfg, float dictShare) {
    m.dictShareBytes = dictShare;
    double E = (double)m.weightedRms + 0.9 * (double)m.weightedMax + 0.15 * (double)m.rms + 0.15 * (double)m.empMax
             + 0.20 * ((double)m.normalErrDeg / 90.0);
    double diskBytes = 64.0 + (double)m.payloadDiskBytes + (double)dictShare;
    double runtimeBytes = 64.0 + (double)m.payloadRuntimeBytes + (double)dictShare;
    double J = cfg.adaptiveWeightError * E
             + cfg.adaptiveWeightStorage * (diskBytes / 65536.0)
             + cfg.adaptiveWeightMemory * (runtimeBytes / 65536.0)
             + cfg.adaptiveWeightEval * ((double)m.evalCost / 100.0)
             + cfg.adaptiveWeightBoundary * (double)m.boundaryError;
    m.objective = std::isfinite(J) ? J : 1e30;
}

static float evalNodePathCpu(const std::vector<NodeBuild>& nodes, int idx, Vec3 p, BuildContext& bc, int terms);

static float evalModelFormula(const AdaptiveModel& m, const NodeBuild& node, Vec3 p, BuildContext& bc) {
    float half = std::max(node.half, 1e-8f);
    Vec3 u = (p - node.center) / half;
    switch (m.codec) {
        case AdaptiveAnalytical:
            return (bc.expr && !bc.expr->empty()) ? evalExpressionCpu(*bc.expr, p) : 0.0f;
        case AdaptiveHybrid: {
            float ev = (bc.expr && !bc.expr->empty()) ? evalExpressionCpu(*bc.expr, p) : 0.0f;
            return ev + half * polyEval10(m.poly, u.x, u.y, u.z, 10);
        }
        case AdaptiveRecursive: {
            float base = 0.0f;
            if (m.parentPred && node.parent >= 0 && bc.nodes)
                base = evalNodePathCpu(*bc.nodes, node.parent, p, bc, 2);
            return base + half * polyEval10(m.poly, u.x, u.y, u.z, 10);
        }
        case AdaptiveBlockTransform: {
            float cx[4], cy[4], cz[4];
            const float halfPi = 1.57079632679f;
            for (int k = 0; k < 4; ++k) {
                cx[k] = std::cos(k * halfPi * (u.x + 1.0f));
                cy[k] = std::cos(k * halfPi * (u.y + 1.0f));
                cz[k] = std::cos(k * halfPi * (u.z + 1.0f));
            }
            float v = 0.0f;
            for (size_t j = 0; j < m.sparseIdx.size() && j < m.sparseVals.size(); ++j) {
                int ci = m.sparseIdx[j];
                v += m.sparseVals[j] * cx[ci & 3] * cy[(ci >> 2) & 3] * cz[(ci >> 4) & 3];
            }
            return half * v;
        }
        case AdaptiveSymbol: {
            float patVal = 0.0f;
            if (bc.dict && m.symIndex >= 0 && m.symIndex < bc.dict->D) {
                const auto& pat = bc.dict->trans[(size_t)(m.symIndex * 48 + std::clamp(m.transformId, 0, 47))];
                patVal = m.amp * trilinearLattice(pat.data(), u) + m.bias;
            }
            if (!m.sparseIdx.empty()) {
                float cx[4], cy[4], cz[4];
                const float halfPi = 1.57079632679f;
                for (int k = 0; k < 4; ++k) {
                    cx[k] = std::cos(k * halfPi * (u.x + 1.0f));
                    cy[k] = std::cos(k * halfPi * (u.y + 1.0f));
                    cz[k] = std::cos(k * halfPi * (u.z + 1.0f));
                }
                for (size_t j = 0; j < m.sparseIdx.size() && j < m.sparseVals.size(); ++j) {
                    int ci = m.sparseIdx[j];
                    patVal += m.sparseVals[j] * cx[ci & 3] * cy[(ci >> 2) & 3] * cz[(ci >> 4) & 3];
                }
            }
            return half * patVal;
        }
        default:
            return half * trilinearLattice(m.lattice, u);
    }
}

static void finalizeModelMetrics(AdaptiveModel& m, const float modelWorld[64], const NodeBuild& node, BuildContext& bc, bool keepGivenLip = false) {
    double sumSq = 0, wSq = 0, wSum = 0;
    float emax = 0.0f, wmax = 0.0f, bmax = 0.0f;
    int metricCount = 0;
    for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        int i = lcIndex(x,y,z);
        float e = modelWorld[i] - node.world[i];
        float ae = std::fabs(e);
        emax = std::max(emax, ae);
        sumSq += (double)e * e;
        float w = node.weights[i];
        wSq += (double)w * (double)e * (double)e; wSum += w;
        wmax = std::max(wmax, w * ae);
        if (x == 0 || x == 3 || y == 0 || y == 3 || z == 0 || z == 3) bmax = std::max(bmax, ae);
        metricCount++;
    }
    // Additional cell-center samples detect interpolation/aliasing error between the 4^3 fit
    // points (critical for local lattice models and conservative subdivision decisions).
    static const float uc[4] = {-0.75f, -0.25f, 0.25f, 0.75f};
    if (bc.cc) {
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            Vec3 u{uc[x], uc[y], uc[z]};
            Vec3 p = node.center + u * node.half;
            float ref = bc.cc->sampleGrid(p);
            float mv = evalModelFormula(m, node, p, bc);
            float e = mv - ref;
            float ae = std::fabs(e);
            emax = std::max(emax, ae);
            sumSq += (double)e * e;
            float w = std::max(1.0f, trilinearLattice(node.weights, u));
            wSq += (double)w * (double)e * (double)e; wSum += w;
            wmax = std::max(wmax, w * ae);
            metricCount++;
        }
    }
    m.empMax = emax;
    m.rms = (float)std::sqrt(sumSq / std::max(1, metricCount));
    m.weightedRms = (float)std::sqrt(wSq / std::max(wSum, 1e-9));
    m.weightedMax = wmax;
    m.boundaryError = bmax;
    // Approximate normal error from lattice gradients.
    float mgrad[64][3];
    computeLatticeGradients(modelWorld, node.half, mgrad);
    double angSum = 0.0; int cnt = 0;
    for (int i = 0; i < 64; ++i) {
        float rl = std::sqrt(node.refGrad[i][0]*node.refGrad[i][0] + node.refGrad[i][1]*node.refGrad[i][1] + node.refGrad[i][2]*node.refGrad[i][2]);
        float ml = std::sqrt(mgrad[i][0]*mgrad[i][0] + mgrad[i][1]*mgrad[i][1] + mgrad[i][2]*mgrad[i][2]);
        if (rl > 0.35f && ml > 1e-6f) {
            float d = (node.refGrad[i][0]*mgrad[i][0] + node.refGrad[i][1]*mgrad[i][1] + node.refGrad[i][2]*mgrad[i][2]) / (rl * ml);
            d = clampf(d, -1.0f, 1.0f);
            angSum += std::acos((double)d) * 57.29577951308232; cnt++;
        }
    }
    m.normalErrDeg = cnt > 0 ? (float)(angSum / cnt) : 0.0f;
    // Adaptive 2.0 topology/sign and gradient-boundary safety metrics.
    if (bc.modeFlags.stage >= 1) {
        int signMismatch = 0;
        int crossingMismatch = 0, crossingTotal = 0;
        for (int i = 0; i < 64; ++i) {
            bool mr = modelWorld[i] < 0.0f, rr = node.world[i] < 0.0f;
            if (mr != rr) signMismatch++;
            int x = i & 3, y = (i >> 2) & 3, z = (i >> 4) & 3;
            if (x < 3) {
                int j = lcIndex(x + 1, y, z);
                bool me = (modelWorld[i] < 0.0f) != (modelWorld[j] < 0.0f);
                bool re = (node.world[i] < 0.0f) != (node.world[j] < 0.0f);
                if (me != re) crossingMismatch++; crossingTotal++;
            }
            if (y < 3) {
                int j = lcIndex(x, y + 1, z);
                bool me = (modelWorld[i] < 0.0f) != (modelWorld[j] < 0.0f);
                bool re = (node.world[i] < 0.0f) != (node.world[j] < 0.0f);
                if (me != re) crossingMismatch++; crossingTotal++;
            }
            if (z < 3) {
                int j = lcIndex(x, y, z + 1);
                bool me = (modelWorld[i] < 0.0f) != (modelWorld[j] < 0.0f);
                bool re = (node.world[i] < 0.0f) != (node.world[j] < 0.0f);
                if (me != re) crossingMismatch++; crossingTotal++;
            }
        }
        m.signMismatchCount = signMismatch;
        m.topologyRisk = (float)signMismatch / 64.0f + (float)crossingMismatch / (float)std::max(1, crossingTotal);
        double bgradSum = 0.0; int bgradCnt = 0;
        for (int i = 0; i < 64; ++i) {
            int x = i & 3, y = (i >> 2) & 3, z = (i >> 4) & 3;
            if (!(x == 0 || x == 3 || y == 0 || y == 3 || z == 0 || z == 3)) continue;
            float rl = std::sqrt(node.refGrad[i][0]*node.refGrad[i][0] + node.refGrad[i][1]*node.refGrad[i][1] + node.refGrad[i][2]*node.refGrad[i][2]);
            float ml = std::sqrt(mgrad[i][0]*mgrad[i][0] + mgrad[i][1]*mgrad[i][1] + mgrad[i][2]*mgrad[i][2]);
            if (rl > 0.25f && ml > 1e-6f) {
                float d = (node.refGrad[i][0]*mgrad[i][0] + node.refGrad[i][1]*mgrad[i][1] + node.refGrad[i][2]*mgrad[i][2]) / (rl * ml);
                d = clampf(d, -1.0f, 1.0f);
                float ang = (float)std::acos((double)d) / 3.14159265358979323846f;
                float magDiff = std::fabs(ml - rl) / std::max(rl, ml);
                bgradSum += 0.5 * ang + 0.5 * std::min(1.0f, magDiff);
                bgradCnt++;
            }
        }
        m.boundaryGradientError = bgradCnt > 0 ? (float)(bgradSum / bgradCnt) : 0.0f;
    }
    if (!keepGivenLip) {
        float lip = 0.0f;
        switch (m.codec) {
            case AdaptiveAnalytical: lip = bc.Lref; break;
            case AdaptiveHybrid: lip = bc.Lref + polyLipBound(m.poly); break;
            case AdaptiveRecursive: lip = (m.parentPred ? bc.Lref : 0.0f) + polyLipBound(m.poly); break;
            case AdaptiveBlockTransform: lip = blockTransformLipBound(m.sparseIdx, m.sparseVals); break;
            case AdaptivePredictive:
            case AdaptiveLiftingWavelet:
            case AdaptiveGpuTexture:
            case AdaptiveTensorTrain:
            case AdaptiveDirectFallback: lip = latticeLipNorm(m.lattice); break;
            case AdaptiveSymbol: lip = latticeLipNorm(m.lattice); break;
            default: lip = bc.Lref; break;
        }
        m.localLip = std::max(lip, 0.0f);
    }
    float rCov = node.half * 0.57735026919f;
    float qfloor = node.half * 0.002f + 1e-5f;
    m.certBound = m.empMax + (bc.Lref + m.localLip) * rCov + qfloor;
    if (!std::isfinite(m.certBound) || m.certBound < m.empMax) m.certBound = m.empMax;
    m.valid = std::isfinite(m.empMax) && std::isfinite(m.certBound) && std::isfinite(m.objective);
    m.hardValid = m.valid;
    m.payloadDiskBytes = (uint64_t)m.payload.size() * 4;
    m.payloadRuntimeBytes = (uint64_t)runtimePayloadWordsForModel(m) * 4;
}

// ---- Individual candidate builders ----
static bool fitAnalyticalModel(BuildContext& bc, const NodeBuild& node, const float pts[64][3], AdaptiveModel& m) {
    if (!bc.expr || bc.expr->empty()) return false;
    m = AdaptiveModel();
    m.codec = AdaptiveAnalytical; m.evalCost = std::min(80.0f, std::max(4.0f, bc.expr->estimatedEvalCost()));
    float vals[64];
    for (int i = 0; i < 64; ++i) vals[i] = evalExpressionCpu(*bc.expr, Vec3{pts[i][0], pts[i][1], pts[i][2]});
    m.coeffCount = 0;
    m.localLip = bc.Lref;
    finalizeModelMetrics(m, vals, node, bc, true);
    return m.valid;
}

static void polyFitLimited(const float samples[64], float coeffOut[10], int termLimit) {
    for (int k = 0; k < 10; ++k) coeffOut[k] = 0.0f;
    int n = std::clamp(termLimit, 1, 10);
    if (n == 10) { polyFit(samples, coeffOut); return; }
    if (n == 1) {
        double s = 0.0; for (int i = 0; i < 64; ++i) s += samples[i];
        coeffOut[0] = (float)(s / 64.0);
        return;
    }
    // Least-squares normal equations on the active monomial prefix [1,x,y,z,...].
    const BasisData& bd = basisData();
    double A[10][10] = {};
    double b[10] = {};
    for (int i = 0; i < 64; ++i) {
        for (int r = 0; r < n; ++r) {
            b[r] += bd.polyB[i][r] * (double)samples[i];
            for (int c = 0; c < n; ++c) A[r][c] += bd.polyB[i][r] * bd.polyB[i][c];
        }
    }
    double aug[10][11] = {};
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) aug[r][c] = A[r][c];
        aug[r][n] = b[r];
        aug[r][r] += 1e-9;
    }
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r) if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
        if (piv != col) for (int c = 0; c <= n; ++c) std::swap(aug[piv][c], aug[col][c]);
        double d = aug[col][col];
        if (std::fabs(d) < 1e-14) d = 1e-14;
        for (int c = col; c <= n; ++c) aug[col][c] /= d;
        for (int r = 0; r < n; ++r) if (r != col) {
            double f = aug[r][col];
            for (int c = col; c <= n; ++c) aug[r][c] -= f * aug[col][c];
        }
    }
    for (int r = 0; r < n; ++r) coeffOut[r] = (float)aug[r][n];
}

static bool makePolyCandidate(BuildContext& bc, const NodeBuild& node, int codec, bool parentPred,
                              const float* parentWorld, AdaptiveModel& m, int termLimit = 10) {
    const CompressionConfig& cfg = *bc.cfg;
    int qbits = bc.qbits;
    int activeTerms = std::clamp(termLimit, 1, 10);
    float targetNorm[64];
    float baseWorld[64] = {0};
    for (int i = 0; i < 64; ++i) {
        if (codec == AdaptiveHybrid) {
            Vec3 p{node.center + Vec3{uCoord(i % 4), uCoord((i / 4) % 4), uCoord(i / 16)} * node.half};
            float ev = evalExpressionCpu(*bc.expr, p);
            baseWorld[i] = ev;
            targetNorm[i] = (node.world[i] - ev) / std::max(node.half, 1e-8f);
        } else if (parentPred && parentWorld) {
            baseWorld[i] = parentWorld[i];
            targetNorm[i] = (node.world[i] - parentWorld[i]) / std::max(node.half, 1e-8f);
        } else {
            targetNorm[i] = node.norm[i];
        }
    }
    float coeff[10]; polyFitLimited(targetNorm, coeff, activeTerms);
    float maxAbs = 0.0f; for (float c : coeff) maxAbs = std::max(maxAbs, std::fabs(c));
    int maxQ = qbits >= 32 ? 0 : ((1 << (qbits - 1)) - 1);
    float step = 1.0f;
    std::vector<int32_t> q(10, 0);
    float deq[10];
    std::vector<uint32_t> payload;
    if (qbits >= 32) {
        for (int k = 0; k < 10; ++k) { deq[k] = coeff[k]; payload.push_back(afbits(coeff[k])); }
        step = 1.0f;
    } else {
        step = std::max(maxAbs * 1.001f / (float)maxQ, 1e-7f);
        for (int k = 0; k < 10; ++k) {
            long long qi = std::llround((double)coeff[k] / (double)step);
            qi = std::clamp(qi, -(long long)maxQ - 1, (long long)maxQ);
            q[k] = (int32_t)qi;
            deq[k] = (float)((double)qi * (double)step);
        }
        packQuantWords(q, qbits, payload);
    }
    float modelWorld[64];
    for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        int i = lcIndex(x,y,z);
        float pv = polyEval10(deq, uCoord(x), uCoord(y), uCoord(z), activeTerms);
        modelWorld[i] = baseWorld[i] + node.half * pv;
        m.lattice[i] = modelWorld[i] / std::max(node.half, 1e-8f);
    }
    m.codec = codec; m.parentPred = parentPred;
    m.payload = std::move(payload);
    for (int k = 0; k < 10; ++k) m.poly[k] = deq[k];
    m.descW4 = afbits(step);
    m.coeffCount = activeTerms;
    m.activeTerms = activeTerms;
    const char* pfx = codec == AdaptiveHybrid ? "hybrid" : (parentPred ? "xdf_cell" : "recursive");
    const char* suf = activeTerms <= 1 ? "const" : (activeTerms <= 4 ? "linear" : "quadratic");
    m.variantName = std::string(pfx) + "_" + suf;
    m.variantId = (codec == AdaptiveHybrid ? 100 : (parentPred ? 200 : 300)) + activeTerms;
    m.evalCost = (codec == AdaptiveHybrid ? 8.0f : (parentPred ? 10.0f : 6.0f)) * ((float)activeTerms / 10.0f);
    float activeLip[10]; for (int k = 0; k < 10; ++k) activeLip[k] = k < activeTerms ? deq[k] : 0.0f;
    if (codec == AdaptiveHybrid) m.localLip = bc.Lref + polyLipBound(activeLip);
    else if (parentPred) m.localLip = bc.Lref + polyLipBound(activeLip);
    else m.localLip = polyLipBound(activeLip);
    finalizeModelMetrics(m, modelWorld, node, bc, true);
    return m.valid;
}

static bool makePredictiveCandidate(BuildContext& bc, NodeBuild& node, AdaptiveModel& m) {
    LocalPredictiveEncoded best;
    if (!encodeAdaptivePredictive(node.norm, -1, best)) return false;
    m = AdaptiveModel();
    m.codec = AdaptivePredictive;
    m.payload = best.payload;
    m.coeffCount = 64;
    m.descW3 = afbits(best.anchor);
    m.descW4 = afbits(best.step);
    m.descW5 = afbits(best.bias);
    m.descW12 = (uint32_t)(best.predictor & 0xFF) | (8u << 8);
    m.descW14 = (uint32_t)(uint8_t)best.wx | ((uint32_t)(uint8_t)best.wy << 8) | ((uint32_t)(uint8_t)best.wz << 16);
    for (int i = 0; i < 64; ++i) m.lattice[i] = best.grid[i];
    float modelWorld[64];
    for (int i = 0; i < 64; ++i) modelWorld[i] = node.half * m.lattice[i];
    m.evalCost = 12.0f;
    finalizeModelMetrics(m, modelWorld, node, bc);
    return m.valid;
}

static bool makeBlockTransformCandidate(BuildContext& bc, NodeBuild& node, AdaptiveModel& m) {
    const CompressionConfig& cfg = *bc.cfg;
    int qbits = bc.qbits;
    float coeffs[64];
    transformCosForward(node.norm, coeffs);
    std::vector<int> order(64);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (std::fabs(coeffs[a]) != std::fabs(coeffs[b])) return std::fabs(coeffs[a]) > std::fabs(coeffs[b]);
        return a < b;
    });
    int maxQ = qbits >= 32 ? 1 : ((1 << (qbits - 1)) - 1);
    int bestK = 4; float bestScore = 1e30f; float bestStep = 1.0f;
    std::vector<int> bestIdx; std::vector<float> bestVals; float bestNorm[64] = {0};
    std::vector<int> kList;
    for (int k : {4, 8, 16, 32, 64}) kList.push_back(std::min(k, 64));
    for (int K : kList) {
        float maxAbs = 0.0f;
        for (int j = 0; j < K; ++j) maxAbs = std::max(maxAbs, std::fabs(coeffs[(size_t)order[(size_t)j]]));
        float step = qbits >= 32 ? 1.0f : std::max(maxAbs * 1.001f / (float)maxQ, 1e-7f);
        float sparse[64] = {0};
        std::vector<int> idx; std::vector<float> vals; idx.reserve(K); vals.reserve(K);
        for (int j = 0; j < K; ++j) {
            int ci = order[(size_t)j];
            float deq;
            if (qbits >= 32) deq = coeffs[(size_t)ci];
            else {
                long long qi = std::llround((double)coeffs[(size_t)ci] / (double)step);
                qi = std::clamp(qi, -(long long)maxQ - 1, (long long)maxQ);
                deq = (float)((double)qi * (double)step);
            }
            sparse[ci] = deq; idx.push_back(ci); vals.push_back(deq);
        }
        float normRec[64]; transformCosInverse(sparse, normRec);
        double sumSq = 0, wSq = 0, wSum = 0; float uMax = 0, wMax = 0;
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int i = lcIndex(x,y,z);
            float e = normRec[i] - node.norm[i];
            sumSq += (double)e * e; uMax = std::max(uMax, std::fabs(e));
            float w = node.weights[i]; wSq += w * (double)e * (double)e; wSum += w; wMax = std::max(wMax, w * std::fabs(e));
        }
        float wrms = (float)std::sqrt(wSq / std::max(wSum, 1e-9));
        float urms = (float)std::sqrt(sumSq / 64.0);
        float bytes = (float)(((K + 1) / 2) * 4 + qBytesToWords(K, qbits) * 4);
        float score = wrms + 0.9f * wMax + 0.15f * urms + 0.15f * uMax + 0.00002f * bytes;
        if (score < bestScore) {
            bestScore = score; bestK = K; bestStep = step;
            bestIdx = idx; bestVals = vals;
            for (int i = 0; i < 64; ++i) bestNorm[i] = normRec[i];
        }
    }
    m = AdaptiveModel();
    m.codec = AdaptiveBlockTransform;
    m.coeffCount = bestK;
    m.sparseIdx = bestIdx; m.sparseVals = bestVals;
    for (int i = 0; i < 64; ++i) m.lattice[i] = bestNorm[i];
    // Pack disk payload: indices (uint16) + quantized coeffs (bit-packed or raw float for 32-bit).
    std::vector<uint32_t> idxWords((size_t)(bestK + 1) / 2, 0u);
    for (int j = 0; j < bestK; ++j) {
        uint32_t ci = (uint32_t)bestIdx[(size_t)j] & 0xFFFFu;
        if ((j & 1) == 0) idxWords[(size_t)(j >> 1)] = ci; else idxWords[(size_t)(j >> 1)] |= (ci << 16);
    }
    appendWords(m.payload, idxWords);
    if (qbits >= 32) {
        for (float v : bestVals) m.payload.push_back(afbits(v));
        bestStep = 1.0f;
    } else {
        BitWriter bw;
        for (float v : bestVals) {
            long long qi = std::clamp((long long)std::llround((double)v / (double)bestStep), -(long long)maxQ - 1, (long long)maxQ);
            bw.writeBits((uint32_t)qi & ((1u << qbits) - 1u), qbits);
        }
        appendBytesAsWords(m.payload, bw.bytes);
    }
    m.descW4 = afbits(bestStep);
    m.descW12 = (uint32_t)bestK;
    float modelWorld[64];
    for (int i = 0; i < 64; ++i) modelWorld[i] = node.half * m.lattice[i];
    m.evalCost = 8.0f + 0.9f * (float)bestK;
    finalizeModelMetrics(m, modelWorld, node, bc);
    (void)cfg;
    return m.valid;
}

static bool makeLiftingCandidate(BuildContext& bc, NodeBuild& node, AdaptiveModel& m) {
    int qbits = bc.qbits;
    float coeffs[64];
    lift3DForward(node.norm, coeffs, 0, false);
    std::vector<int> order(64);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (std::fabs(coeffs[a]) != std::fabs(coeffs[b])) return std::fabs(coeffs[a]) > std::fabs(coeffs[b]);
        return a < b;
    });
    int maxQ = qbits >= 32 ? 1 : ((1 << (qbits - 1)) - 1);
    int bestK = 4; float bestScore = 1e30f, bestStep = 1.0f;
    std::vector<int> bestIdx; std::vector<float> bestVals; float bestNorm[64] = {0};
    for (int K : {4, 8, 16, 32, 64}) {
        float maxAbs = 0.0f;
        for (int j = 0; j < K; ++j) maxAbs = std::max(maxAbs, std::fabs(coeffs[(size_t)order[(size_t)j]]));
        float step = qbits >= 32 ? 1.0f : std::max(maxAbs * 1.001f / (float)maxQ, 1e-7f);
        float sparse[64] = {0};
        std::vector<int> idx; std::vector<float> vals;
        for (int j = 0; j < K; ++j) {
            int ci = order[(size_t)j]; float deq;
            if (qbits >= 32) deq = coeffs[(size_t)ci];
            else {
                long long qi = std::llround((double)coeffs[(size_t)ci] / (double)step);
                qi = std::clamp(qi, -(long long)maxQ - 1, (long long)maxQ);
                deq = (float)((double)qi * (double)step);
            }
            sparse[ci] = deq; idx.push_back(ci); vals.push_back(deq);
        }
        float normRec[64]; lift3DInverse(sparse, normRec, 0, false);
        double sumSq = 0, wSq = 0, wSum = 0; float uMax = 0, wMax = 0;
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int i = lcIndex(x,y,z);
            float e = normRec[i] - node.norm[i];
            sumSq += (double)e * e; uMax = std::max(uMax, std::fabs(e));
            float w = node.weights[i]; wSq += w * (double)e * (double)e; wSum += w; wMax = std::max(wMax, w * std::fabs(e));
        }
        float wrms = (float)std::sqrt(wSq / std::max(wSum, 1e-9));
        float urms = (float)std::sqrt(sumSq / 64.0);
        float bytes = (float)(((K + 1) / 2) * 4 + qBytesToWords(K, qbits) * 4 + 128);
        float score = wrms + 0.9f * wMax + 0.15f * urms + 0.15f * uMax + 0.00002f * bytes;
        if (score < bestScore) {
            bestScore = score; bestK = K; bestStep = step; bestIdx = idx; bestVals = vals;
            for (int i = 0; i < 64; ++i) bestNorm[i] = normRec[i];
        }
    }
    m = AdaptiveModel();
    m.codec = AdaptiveLiftingWavelet; m.coeffCount = bestK;
    for (int i = 0; i < 64; ++i) m.lattice[i] = bestNorm[i];
    std::vector<uint32_t> idxWords((size_t)(bestK + 1) / 2, 0u);
    for (int j = 0; j < bestK; ++j) {
        uint32_t ci = (uint32_t)bestIdx[(size_t)j] & 0xFFFFu;
        if ((j & 1) == 0) idxWords[(size_t)(j >> 1)] = ci; else idxWords[(size_t)(j >> 1)] |= (ci << 16);
    }
    appendWords(m.payload, idxWords);
    if (qbits >= 32) { for (float v : bestVals) m.payload.push_back(afbits(v)); bestStep = 1.0f; }
    else {
        BitWriter bw;
        for (float v : bestVals) {
            long long qi = std::clamp((long long)std::llround((double)v / (double)bestStep), -(long long)maxQ - 1, (long long)maxQ);
            bw.writeBits((uint32_t)qi & ((1u << qbits) - 1u), qbits);
        }
        appendBytesAsWords(m.payload, bw.bytes);
    }
    m.descW4 = afbits(bestStep);
    m.descW12 = (uint32_t)bestK;
    float modelWorld[64]; for (int i = 0; i < 64; ++i) modelWorld[i] = node.half * m.lattice[i];
    m.evalCost = 12.0f;
    finalizeModelMetrics(m, modelWorld, node, bc);
    return m.valid;
}

static bool makeBC4Candidate(BuildContext& bc, NodeBuild& node, AdaptiveModel& m) {
    float minV = 1e30f, maxV = -1e30f;
    for (int i = 0; i < 64; ++i) { minV = std::min(minV, node.norm[i]); maxV = std::max(maxV, node.norm[i]); }
    float offset = minV, range = maxV - minV;
    if (range < 1e-8f) range = 1e-8f;
    m = AdaptiveModel();
    m.codec = AdaptiveGpuTexture; m.coeffCount = 64;
    m.payload.assign(8, 0u);
    for (int z = 0; z < 4; ++z) {
        float texels[16];
        for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int i = lcIndex(x,y,z);
            texels[x + 4*y] = clampf((node.norm[i] - offset) / range, 0.0f, 1.0f);
        }
        uint8_t block[8]; float be = 0.0f;
        bc4EncodeBlock(texels, 0, block, be);
        m.payload[(size_t)(z * 2)] = (uint32_t)block[0] | ((uint32_t)block[1] << 8) | ((uint32_t)block[2] << 16) | ((uint32_t)block[3] << 24);
        m.payload[(size_t)(z * 2 + 1)] = (uint32_t)block[4] | ((uint32_t)block[5] << 8) | ((uint32_t)block[6] << 16) | ((uint32_t)block[7] << 24);
        float dec[16]; bc4DecodeBlock(block, 0, dec);
        for (int y2 = 0; y2 < 4; ++y2) for (int x2 = 0; x2 < 4; ++x2) {
            int i = lcIndex(x2,y2,z);
            m.lattice[i] = offset + range * dec[x2 + 4*y2];
        }
    }
    m.descW4 = afbits(offset); m.descW5 = afbits(range);
    float modelWorld[64]; for (int i = 0; i < 64; ++i) modelWorld[i] = node.half * m.lattice[i];
    m.evalCost = 8.0f;
    finalizeModelMetrics(m, modelWorld, node, bc);
    return m.valid;
}

static bool makeSymbolCandidate(BuildContext& bc, NodeBuild& node, AdaptiveModel& m) {
    if (!bc.dict || bc.dict->D <= 0) return false;
    const AdaptiveDictionary& dict = *bc.dict;
    int bestD = -1, bestT = 0; float bestAmp = 0.0f, bestBias = 0.0f; double bestSSE = 1e30;
    double sumY = 0, meanY = 0.0;
    for (int i = 0; i < 64; ++i) sumY += node.norm[i];
    meanY = sumY / 64.0;
    for (int d = 0; d < dict.D; ++d) {
        for (int t = 0; t < 48; ++t) {
            const auto& vec = dict.trans[(size_t)(d * 48 + t)];
            double sumX = 0; for (int i = 0; i < 64; ++i) sumX += vec[(size_t)i];
            double meanX = sumX / 64.0;
            double cov = 0, var = 0;
            for (int i = 0; i < 64; ++i) {
                double x = vec[(size_t)i] - meanX, y = node.norm[i] - meanY;
                cov += x * y; var += x * x;
            }
            float amp, bias;
            if (var > 1e-12) {
                amp = (float)(cov / var);
                if (amp < 0.0f) amp = 0.0f;
                amp = std::clamp(amp, 0.0f, 8.0f);
                bias = (float)(meanY - amp * meanX);
            } else { amp = 0.0f; bias = (float)meanY; }
            amp = std::round(amp * 2048.0f) / 2048.0f;
            bias = std::round(bias * 2048.0f) / 2048.0f;
            double sse = 0;
            for (int i = 0; i < 64; ++i) { double e = amp * vec[(size_t)i] + bias - node.norm[i]; sse += e * e; }
            if (sse < bestSSE) { bestSSE = sse; bestD = d; bestT = t; bestAmp = amp; bestBias = bias; }
        }
    }
    if (bestD < 0) return false;
    const auto& patVec = dict.trans[(size_t)(bestD * 48 + bestT)];
    float patRec[64], residual[64];
    for (int i = 0; i < 64; ++i) {
        patRec[i] = bestAmp * patVec[(size_t)i] + bestBias;
        residual[i] = node.norm[i] - patRec[i];
    }
    // Optional sparse continuous-cosine residual corrects the dictionary pattern without
    // giving up shared dictionary amortization.
    float allCoeffs[64];
    transformCosForward(residual, allCoeffs);
    std::vector<int> order(64);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (std::fabs(allCoeffs[a]) != std::fabs(allCoeffs[b])) return std::fabs(allCoeffs[a]) > std::fabs(allCoeffs[b]);
        return a < b;
    });
    int qbits = bc.qbits;
    int maxQ = qbits >= 32 ? 1 : ((1 << (qbits - 1)) - 1);
    int bestK = 0; float bestStep = 1.0f; double bestScore = 1e30;
    std::vector<int> bestIdx; std::vector<float> bestVals; float bestRec[64];
    for (int i = 0; i < 64; ++i) bestRec[i] = patRec[i];
    for (int K : {0, 4, 8, 16, 32, 64}) {
        float maxAbs = 0.0f;
        for (int j = 0; j < K; ++j) maxAbs = std::max(maxAbs, std::fabs(allCoeffs[(size_t)order[(size_t)j]]));
        float step = qbits >= 32 ? 1.0f : std::max(maxAbs * 1.001f / (float)maxQ, 1e-7f);
        float sparse[64] = {0};
        std::vector<int> idx; std::vector<float> vals; idx.reserve((size_t)K); vals.reserve((size_t)K);
        for (int j = 0; j < K; ++j) {
            int ci = order[(size_t)j];
            float deq;
            if (qbits >= 32) deq = allCoeffs[(size_t)ci];
            else {
                long long qi = std::clamp((long long)std::llround((double)allCoeffs[(size_t)ci] / (double)step), -(long long)maxQ - 1, (long long)maxQ);
                deq = (float)((double)qi * (double)step);
            }
            sparse[ci] = deq; idx.push_back(ci); vals.push_back(deq);
        }
        float normRec[64];
        if (K > 0) transformCosInverse(sparse, normRec);
        else for (int i = 0; i < 64; ++i) normRec[i] = 0.0f;
        double sumSq = 0, wSq = 0, wSum = 0; float uMax = 0, wMax = 0;
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int i = lcIndex(x, y, z);
            float total = patRec[i] + normRec[i];
            float e = total - node.norm[i];
            sumSq += (double)e * e; uMax = std::max(uMax, std::fabs(e));
            float w = node.weights[i]; wSq += w * (double)e * (double)e; wSum += w; wMax = std::max(wMax, w * std::fabs(e));
        }
        float wrms = (float)std::sqrt(wSq / std::max(wSum, 1e-9));
        float urms = (float)std::sqrt(sumSq / 64.0);
        float bytes = K == 0 ? 0.0f : (float)(((K + 1) / 2) * 4 + qBytesToWords(K, qbits) * 4);
        float score = wrms + 0.9f * wMax + 0.15f * urms + 0.15f * uMax + 0.00002f * bytes;
        if (score < bestScore) {
            bestScore = score; bestK = K; bestStep = step; bestIdx = idx; bestVals = vals;
            for (int i = 0; i < 64; ++i) bestRec[i] = patRec[i] + normRec[i];
        }
    }
    m = AdaptiveModel();
    m.codec = AdaptiveSymbol;
    m.coeffCount = bestK;
    m.symIndex = bestD; m.transformId = bestT; m.amp = bestAmp; m.bias = bestBias;
    m.descW3 = (uint32_t)bestD | ((uint32_t)bestT << 16);
    m.descW4 = afbits(bestAmp); m.descW5 = afbits(bestBias);
    m.descW12 = (uint32_t)bestK;
    m.descW14 = afbits(bestK > 0 ? bestStep : 1.0f);
    m.sparseIdx = bestIdx; m.sparseVals = bestVals;
    for (int i = 0; i < 64; ++i) m.lattice[i] = bestRec[i];
    if (bestK > 0) {
        std::vector<uint32_t> idxWords((size_t)(bestK + 1) / 2, 0u);
        for (int j = 0; j < bestK; ++j) {
            uint32_t ci = (uint32_t)bestIdx[(size_t)j] & 0xFFFFu;
            if ((j & 1) == 0) idxWords[(size_t)(j >> 1)] = ci; else idxWords[(size_t)(j >> 1)] |= (ci << 16);
        }
        appendWords(m.payload, idxWords);
        if (qbits >= 32) {
            for (float v : bestVals) m.payload.push_back(afbits(v));
        } else {
            BitWriter bw;
            for (float v : bestVals) {
                long long qi = (long long)std::llround((double)v / (double)bestStep);
                qi = std::clamp(qi, -(long long)maxQ - 1, (long long)maxQ);
                bw.writeBits((uint32_t)qi & ((1u << qbits) - 1u), qbits);
            }
            appendBytesAsWords(m.payload, bw.bytes);
        }
    }
    float modelWorld[64];
    for (int i = 0; i < 64; ++i) modelWorld[i] = node.half * m.lattice[i];
    m.evalCost = 12.0f + 0.5f * (float)bestK;
    finalizeModelMetrics(m, modelWorld, node, bc);
    return m.valid;
}

static bool makeTTCandidate(BuildContext& bc, NodeBuild& node, AdaptiveModel& m) {
    const CompressionConfig& cfg = *bc.cfg;
    int qbits = bc.qbits;
    int maxRank = std::clamp(cfg.adaptiveTensorRank, 1, 4);
    std::vector<float> g1, g2, g3; int r1 = 1, r2 = 1;
    if (!ttDecompose3D(std::vector<float>(node.norm, node.norm + 64), 4, maxRank, cfg.tensorRankTolerance, g1, g2, g3, r1, r2)) return false;
    std::vector<float> all;
    all.reserve(g1.size() + g2.size() + g3.size());
    all.insert(all.end(), g1.begin(), g1.end());
    all.insert(all.end(), g2.begin(), g2.end());
    all.insert(all.end(), g3.begin(), g3.end());
    float maxAbs = 0.0f; for (float v : all) maxAbs = std::max(maxAbs, std::fabs(v));
    int maxQ = qbits >= 32 ? 1 : ((1 << (qbits - 1)) - 1);
    float step = qbits >= 32 ? 1.0f : std::max(maxAbs * 1.001f / (float)maxQ, 1e-7f);
    std::vector<uint32_t> payload;
    std::vector<float> deq((size_t)all.size(), 0.0f);
    if (qbits >= 32) {
        for (size_t i = 0; i < all.size(); ++i) { deq[i] = all[i]; payload.push_back(afbits(all[i])); }
        step = 1.0f;
    } else {
        std::vector<int32_t> q(all.size());
        for (size_t i = 0; i < all.size(); ++i) {
            long long qi = std::clamp((long long)std::llround((double)all[i] / (double)step), -(long long)maxQ - 1, (long long)maxQ);
            q[i] = (int32_t)qi; deq[i] = (float)((double)qi * (double)step);
        }
        packQuantWords(q, qbits, payload);
    }
    m = AdaptiveModel();
    m.codec = AdaptiveTensorTrain;
    m.payload = payload; m.cores = deq; m.r1 = r1; m.r2 = r2; m.coeffCount = (int)all.size();
    m.descW4 = afbits(step); m.descW12 = (uint32_t)r1 | ((uint32_t)r2 << 8);
    // Slice dequantized cores for local lattice evaluation.
    std::vector<float> dg1(deq.begin(), deq.begin() + g1.size());
    std::vector<float> dg2(deq.begin() + g1.size(), deq.begin() + g1.size() + g2.size());
    std::vector<float> dg3(deq.begin() + g1.size() + g2.size(), deq.end());
    float modelWorld[64];
    for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        float v = ttEvalSample(dg1, dg2, dg3, 4, r1, r2, r1, r2, x, y, z);
        int i = lcIndex(x,y,z);
        m.lattice[i] = v; modelWorld[i] = node.half * v;
    }
    m.evalCost = 10.0f + 2.0f * (float)(r1 * r2);
    finalizeModelMetrics(m, modelWorld, node, bc);
    return m.valid;
}

static bool makeDirectCandidate(BuildContext& bc, NodeBuild& node, AdaptiveModel& m) {
    float maxAbs = 0.0f; for (float v : node.norm) maxAbs = std::max(maxAbs, std::fabs(v));
    float step = std::max(maxAbs * 1.001f / 127.0f, 1e-7f);
    m = AdaptiveModel();
    m.codec = AdaptiveDirectFallback; m.coeffCount = 64;
    m.payload.assign(16, 0u);
    int32_t q[64];
    for (int i = 0; i < 64; ++i) {
        q[i] = (int32_t)std::clamp((long long)std::llround((double)node.norm[i] / (double)step), -127LL, 127LL);
        m.payload[(size_t)(i >> 2)] |= (((uint32_t)q[i] & 0xFFu) << ((i & 3) * 8));
        m.lattice[i] = (float)q[i] * step;
    }
    m.descW4 = afbits(step); m.descW12 = 0;
    float modelWorld[64]; for (int i = 0; i < 64; ++i) modelWorld[i] = node.half * m.lattice[i];
    m.evalCost = 8.0f;
    finalizeModelMetrics(m, modelWorld, node, bc);
    return m.valid;
}

} // namespace

namespace {

static float evalModelAbsoluteCpu(const AdaptiveModel& m, const NodeBuild& node, Vec3 p, BuildContext& bc, int terms) {
    float h = std::max(node.half, 1e-8f);
    Vec3 u = (p - node.center) / h;
    switch (m.codec) {
        case AdaptiveAnalytical:
            return (bc.expr && !bc.expr->empty()) ? evalExpressionCpu(*bc.expr, p) : 0.0f;
        case AdaptiveHybrid: {
            float ev = (bc.expr && !bc.expr->empty()) ? evalExpressionCpu(*bc.expr, p) : 0.0f;
            int lim = terms <= 0 ? 1 : (terms == 1 ? 4 : 10);
            return ev + h * polyEval10(m.poly, u.x, u.y, u.z, lim);
        }
        case AdaptiveRecursive: {
            if (m.parentPred) return 0.0f;
            int lim = terms <= 0 ? 1 : (terms == 1 ? 4 : 10);
            return h * polyEval10(m.poly, u.x, u.y, u.z, lim);
        }
        case AdaptiveBlockTransform: {
            float cx[4], cy[4], cz[4];
            const float halfPi = 1.57079632679f;
            for (int k = 0; k < 4; ++k) {
                cx[k] = std::cos(k * halfPi * (u.x + 1.0f));
                cy[k] = std::cos(k * halfPi * (u.y + 1.0f));
                cz[k] = std::cos(k * halfPi * (u.z + 1.0f));
            }
            int active = (int)m.sparseIdx.size();
            int lim = terms <= 0 ? std::max(1, active / 4) : (terms == 1 ? std::max(1, (3 * active) / 4) : active);
            float v = 0.0f;
            for (int j = 0; j < active && j < lim; ++j) {
                int ci = m.sparseIdx[(size_t)j];
                v += m.sparseVals[(size_t)j] * cx[ci & 3] * cy[(ci >> 2) & 3] * cz[(ci >> 4) & 3];
            }
            return h * v;
        }
        default:
            return h * trilinearLattice(m.lattice, u);
    }
}

static float evalNodePathCpu(const std::vector<NodeBuild>& nodes, int idx, Vec3 p, BuildContext& bc, int terms = 2) {
    int path[10]; int n = 0;
    for (int cur = idx; cur >= 0 && n < 10; cur = nodes[(size_t)cur].parent) path[n++] = cur;
    float val = 0.0f;
    for (int k = n - 1; k >= 0; --k) {
        int a = path[k];
        const NodeBuild& nd = nodes[(size_t)a];
        if (nd.bestIdx < 0 || nd.bestIdx >= (int)nd.candidates.size()) continue;
        const AdaptiveModel& m = nd.candidates[(size_t)nd.bestIdx];
        if (m.codec == AdaptiveRecursive && m.parentPred) {
            Vec3 u = (p - nd.center) / std::max(nd.half, 1e-8f);
            int lim = terms <= 0 ? 1 : (terms == 1 ? 4 : 10);
            val += nd.half * polyEval10(m.poly, u.x, u.y, u.z, lim);
        } else {
            val = evalModelAbsoluteCpu(m, nd, p, bc, terms);
        }
    }
    return val;
}

static void computeNodePareto(NodeBuild& node) {
    int n = (int)node.candidates.size();
    if (n <= 0) return;
    int count = 0;
    for (int i = 0; i < n; ++i) {
        const AdaptiveModel& a = node.candidates[(size_t)i];
        if (!a.valid || !a.hardValid) continue;
        bool dominated = false;
        for (int j = 0; j < n && !dominated; ++j) {
            if (i == j) continue;
            const AdaptiveModel& b = node.candidates[(size_t)j];
            if (!b.valid || !b.hardValid) continue;
            double aM[5] = {(double)a.empMax, (double)(a.payloadDiskBytes + 64), (double)a.evalCost, (double)(a.payloadRuntimeBytes + 64), (double)a.boundaryError};
            double bM[5] = {(double)b.empMax, (double)(b.payloadDiskBytes + 64), (double)b.evalCost, (double)(b.payloadRuntimeBytes + 64), (double)b.boundaryError};
            bool allLE = true, anyLT = false;
            for (int k = 0; k < 5; ++k) {
                if (bM[k] > aM[k] + 1e-9) allLE = false;
                if (bM[k] < aM[k] - 1e-9) anyLT = true;
            }
            if (allLE && anyLT) dominated = true;
        }
        if (!dominated) count++;
    }
    for (auto& m : node.candidates) m.paretoCount = count;
}

static void computeReferenceLipschitz(CodecContext& cc, float& LrefOut) {
    // Conservative grid-difference Lipschitz estimate (shared by adaptive candidate bounds).
    if (!cc.grid || cc.dim < 2) { LrefOut = 1.0f; return; }
    int dim = cc.dim;
    float cell = (cc.gridMax.x - cc.gridMin.x) / (float)(dim - 1);
    if (cell <= 1e-8f) { LrefOut = 1.0f; return; }
    double maxG = 0.0;
    size_t total = (size_t)dim * dim * dim;
    // Subsample grid for speed but include all adjacent edges of sampled grid points; deterministic.
    int step = std::max(1, dim / 32);
    for (int z = 0; z < dim; z += step) for (int y = 0; y < dim; y += step) for (int x = 0; x < dim; x += step) {
        size_t idx = ((size_t)z * dim + y) * dim + x;
        double gx = x + 1 < dim ? ((*cc.grid)[idx + 1] - (*cc.grid)[idx]) / cell : 0.0;
        double gy = y + 1 < dim ? ((*cc.grid)[idx + dim] - (*cc.grid)[idx]) / cell : 0.0;
        double gz = z + 1 < dim ? ((*cc.grid)[idx + (size_t)dim * dim] - (*cc.grid)[idx]) / cell : 0.0;
        maxG = std::max(maxG, std::sqrt(gx*gx + gy*gy + gz*gz));
    }
    LrefOut = (float)std::max(maxG * 1.25, 1.0);
    (void)total;
}

} // namespace

namespace {

static double computeModelObjectiveValue(const AdaptiveModel& m, const CompressionConfig& cfg, float share) {
    double E = (double)m.weightedRms + 0.9 * (double)m.weightedMax + 0.15 * (double)m.rms + 0.15 * (double)m.empMax
             + 0.20 * ((double)m.normalErrDeg / 90.0);
    double diskBytes = 64.0 + (double)m.payloadDiskBytes + (double)share;
    double runtimeBytes = 64.0 + (double)m.payloadRuntimeBytes + (double)share;
    return cfg.adaptiveWeightError * E
         + cfg.adaptiveWeightStorage * (diskBytes / 65536.0)
         + cfg.adaptiveWeightMemory * (runtimeBytes / 65536.0)
         + cfg.adaptiveWeightEval * ((double)m.evalCost / 100.0)
         + cfg.adaptiveWeightBoundary * (double)m.boundaryError;
}

static NodeBuild::DPState stateFromModel(const AdaptiveModel& m, const CompressionConfig& cfg, float share) {
    NodeBuild::DPState s;
    s.rms = m.rms; s.maxErr = m.empMax; s.storageDisk = 64.0 + (double)m.payloadDiskBytes + share;
    s.storageRuntime = 64.0 + (double)m.payloadRuntimeBytes + share; s.evalCost = m.evalCost; s.boundary = m.boundaryError;
    s.objective = computeModelObjectiveValue(m, cfg, share);
    return s;
}
static double stateObjective(double rms, double maxErr, double normalErrDeg, double storageDisk, double runtimeBytes,
                             double evalCost, double boundary, const CompressionConfig& cfg) {
    double E = rms + 0.9 * maxErr + 0.15 * rms + 0.15 * maxErr + 0.20 * (normalErrDeg / 90.0);
    return cfg.adaptiveWeightError * E
         + cfg.adaptiveWeightStorage * (storageDisk / 65536.0)
         + cfg.adaptiveWeightMemory * (runtimeBytes / 65536.0)
         + cfg.adaptiveWeightEval * (evalCost / 100.0)
         + cfg.adaptiveWeightBoundary * boundary;
}

struct FinalRegion {
    Vec3 center{};
    float half = 0.0f;
    int depth = 0, parent = -1, firstChild = -1;
    bool leaf = true;
    float minWorld = 0, maxWorld = 0;
    AdaptiveModel model;
    int decisionCode = AdaptiveDecisionLeaf;
    uint32_t flags = 0;
    int boundType = 0;
    float certBound = 0.0f;
    int srcNode = -1;
    double predictedCostNanos = 0.0;
};

} // namespace

static bool buildAdaptiveInternal(CodecContext& ctx, CodecBuildOutput& out, std::string* err) {
    if (!ctx.grid || !ctx.cfg) { if (err) *err = "adaptive codec missing context"; return false; }
    const CompressionConfig& cfg = *ctx.cfg;
    double tStart = nowSeconds();
    double tFitStart = tStart;
    BuildContext bc;
    bc.cc = &ctx; bc.cfg = &cfg; bc.expr = ctx.expression; bc.qbits = cfg.adaptiveQuantBits;
    bc.modeFlags = parseAdaptiveModeFlags("A", 1);
    computeReferenceLipschitz(ctx, bc.Lref);
    AdaptiveDictionary dict;
    int patchCount = 0;
    if (cfg.adaptiveDictionarySize > 0 && adaptiveCodecEnabled(cfg, AdaptiveSymbol)) {
        trainAdaptiveDictionary(ctx, cfg.adaptiveDictionarySize, dict, patchCount);
    }
    bc.dict = &dict;
    uint32_t codecMask = parseAdaptiveCodecMask(cfg.adaptiveCodecs, nullptr);
    float dictTotalBytes = (float)dict.D * 128.0f;
    float initialSymbolShare = dict.D > 0 ? dictTotalBytes / std::max(4.0f, std::min(16.0f, (float)dict.D)) : 0.0f;

    std::vector<NodeBuild> nodes;
    nodes.reserve(std::min(cfg.adaptiveMaxNodes + 8, 4096));
    bc.nodes = &nodes;
    float rootHalf = (ctx.gridMax.x - ctx.gridMin.x) * 0.5f;
    Vec3 rootCenter = (ctx.gridMin + ctx.gridMax) * 0.5f;
    int maxDepth = std::clamp(cfg.adaptiveMaxDepth, 0, 8);
    int candidateBudget = std::max(1, cfg.adaptiveCandidateBudget);
    int candidateEvals = 0;
    bool budgetStopped = false, timeStopped = false;
    bool memoryBudgetStopped = false;
    uint64_t estimatedRuntimeBytes = 0;
    int maxLodsRequested = std::clamp(cfg.adaptiveLods, 1, kMaxLods);
    float stopThreshold = std::max(cfg.adaptiveErrorTarget, 0.0005f);

    auto fitNodeCandidates = [&](int idx) -> bool {
        NodeBuild& nd = nodes[(size_t)idx];
        prepareNodeSamples(ctx, cfg, nd.center, nd.half, nd);
        float pts[64][3];
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int i = lcIndex(x,y,z);
            Vec3 p = nd.center + Vec3{uCoord(x), uCoord(y), uCoord(z)} * nd.half;
            pts[i][0] = p.x; pts[i][1] = p.y; pts[i][2] = p.z;
        }
        std::vector<AdaptiveModel> models;
        auto tryFit = [&](AdaptiveCodecId codecId, bool isEmergency = false) {
            if (!isEmergency) {
                if (candidateEvals >= candidateBudget) { budgetStopped = true; return; }
                if ((double)(nowSeconds() - tStart) > (double)cfg.adaptiveTimeSec) { timeStopped = true; return; }
            }
            candidateEvals++;
            AdaptiveModel m;
            bool ok = false;
            switch (codecId) {
                case AdaptiveAnalytical: ok = fitAnalyticalModel(bc, nd, pts, m); break;
                case AdaptiveHybrid: if (bc.expr && !bc.expr->empty()) ok = makePolyCandidate(bc, nd, AdaptiveHybrid, false, nullptr, m); break;
                case AdaptiveRecursive: {
                    if (idx == 0 || nd.parent < 0) ok = makePolyCandidate(bc, nd, AdaptiveRecursive, false, nullptr, m);
                    else {
                        float parentWorld[64];
                        for (int i = 0; i < 64; ++i) parentWorld[i] = evalNodePathCpu(nodes, nd.parent, Vec3{pts[i][0], pts[i][1], pts[i][2]}, bc, 2);
                        ok = makePolyCandidate(bc, nd, AdaptiveRecursive, true, parentWorld, m);
                    }
                    break;
                }
                case AdaptivePredictive: ok = makePredictiveCandidate(bc, nd, m); break;
                case AdaptiveBlockTransform: ok = makeBlockTransformCandidate(bc, nd, m); break;
                case AdaptiveGpuTexture: ok = makeBC4Candidate(bc, nd, m); break;
                case AdaptiveLiftingWavelet: ok = makeLiftingCandidate(bc, nd, m); break;
                case AdaptiveSymbol: ok = makeSymbolCandidate(bc, nd, m); break;
                case AdaptiveTensorTrain: ok = makeTTCandidate(bc, nd, m); break;
                case AdaptiveDirectFallback: ok = makeDirectCandidate(bc, nd, m); break;
                default: break;
            }
            if (ok && m.valid) {
                float share = (m.codec == AdaptiveSymbol) ? initialSymbolShare : 0.0f;
                m.dictShareBytes = share;
                m.objective = computeModelObjectiveValue(m, cfg, share);
                models.push_back(std::move(m));
            }
        };
        const AdaptiveCodecId order[10] = {AdaptiveAnalytical, AdaptiveHybrid, AdaptiveRecursive, AdaptivePredictive,
                                           AdaptiveBlockTransform, AdaptiveGpuTexture, AdaptiveLiftingWavelet,
                                           AdaptiveSymbol, AdaptiveTensorTrain, AdaptiveDirectFallback};
        int evaluatedCandidates = 0;
        int maxCandidates = std::max(1, std::min(cfg.adaptiveMaxCandidates, 10));
        for (AdaptiveCodecId id : order) {
            if ((codecMask & (1u << id)) == 0u) continue;
            if (id == AdaptiveSymbol && (dict.D <= 0 || !bc.dict)) continue;
            if (evaluatedCandidates >= maxCandidates) break;
            tryFit(id, false);
            evaluatedCandidates++;
        }
        // Emergency fallback if the candidate list/budget produced no valid model.
        if (models.empty()) tryFit(AdaptiveDirectFallback, true);
        if (models.empty()) { if (err) *err = "adaptive failed to fit any candidate"; return false; }
        // Choose best leaf option by objective.
        int bestIdx = -1; double bestJ = 1e30;
        for (int i = 0; i < (int)models.size(); ++i) {
            if (!models[(size_t)i].valid || !models[(size_t)i].hardValid) continue;
            if (models[(size_t)i].objective < bestJ) { bestJ = models[(size_t)i].objective; bestIdx = i; }
        }
        if (bestIdx < 0) bestIdx = 0;
        // Pareto count.
        NodeBuild tmp; tmp.candidates = models;
        computeNodePareto(tmp);
        models.swap(tmp.candidates);
        nd.candidates = std::move(models);
        for (auto& mm : nd.candidates) mm.candidateCount = (int)nd.candidates.size();
        nd.bestIdx = bestIdx;
        if (bestIdx >= 0 && bestIdx < (int)nd.candidates.size()) {
            estimatedRuntimeBytes += 64ull + nd.candidates[(size_t)bestIdx].payloadRuntimeBytes;
            if (cfg.adaptiveMemoryBudgetBytes > 0 && estimatedRuntimeBytes > (uint64_t)cfg.adaptiveMemoryBudgetBytes) {
                memoryBudgetStopped = true;
                nd.budgetLimited = true;
            }
        }
        return true;
    };

    // Root node.
    {
        NodeBuild root;
        root.center = rootCenter; root.half = rootHalf; root.depth = 0; root.parent = -1;
        nodes.push_back(std::move(root));
    }
    bool nodeFitFailed = false;
    std::function<void(int)> buildNodeSafe = [&](int idx) {
        if (!fitNodeCandidates(idx)) { nodeFitFailed = true; return; }
        NodeBuild& nd = nodes[(size_t)idx];
        const AdaptiveModel& best = nd.candidates[(size_t)nd.bestIdx];
        float targetNow = stopThreshold;
        bool canExpand = nd.depth < maxDepth && ((int)nodes.size() + 8 <= cfg.adaptiveMaxNodes) && !budgetStopped && !timeStopped && !memoryBudgetStopped;
        bool wantExpand = best.empMax > targetNow;
        if (nd.depth == 0 && maxLodsRequested > 1 && maxDepth > 0 && ((int)nodes.size() + 8 <= cfg.adaptiveMaxNodes) && !budgetStopped && !timeStopped)
            wantExpand = true;
        if (!canExpand) {
            nd.leaf = true;
            if (nd.depth >= maxDepth) nd.depthLimited = true;
            if (best.empMax > targetNow && (int)nodes.size() + 8 > cfg.adaptiveMaxNodes) { nd.budgetLimited = true; budgetStopped = true; }
            if (memoryBudgetStopped) { nd.budgetLimited = true; budgetStopped = true; }
            return;
        }
        if (!wantExpand) { nd.leaf = true; return; }
        Vec3 center = nd.center; float half = nd.half; int depth = nd.depth;
        nd.expanded = true; nd.leaf = false;
        int first = (int)nodes.size();
        nodes.resize((size_t)first + 8);
        nodes[(size_t)idx].firstChild = first;
        for (int o = 0; o < 8; ++o) {
            NodeBuild& ch = nodes[(size_t)first + o];
            ch = NodeBuild();
            ch.center = Vec3{center.x + ((o & 1) ? half * 0.5f : -half * 0.5f),
                             center.y + ((o & 2) ? half * 0.5f : -half * 0.5f),
                             center.z + ((o & 4) ? half * 0.5f : -half * 0.5f)};
            ch.half = half * 0.5f; ch.parent = idx; ch.depth = depth + 1;
        }
        for (int o = 0; o < 8; ++o) {
            if (nodeFitFailed) return;
            if (budgetStopped || timeStopped || memoryBudgetStopped) {
                nodes[(size_t)first + o].leaf = true;
                nodes[(size_t)first + o].budgetLimited = true;
                fitNodeCandidates(first + o);
                continue;
            }
            buildNodeSafe(first + o);
        }
    };
    buildNodeSafe(0);
    if (nodeFitFailed) {
        if (err) *err = "adaptive node model fitting failed";
        return false;
    }
    bool treeBuilt = nodes[0].bestIdx >= 0;
    if (!treeBuilt) { if (err) *err = "adaptive root fitting failed"; return false; }
    double tFitEnd = nowSeconds();

    // Downward-closed DP with locked internal coarse models and shared dictionary accounting.
    std::vector<int> usage(dict.D, 0);
    std::vector<int> dpModel(nodes.size(), 0);
    std::vector<uint8_t> dpSplit(nodes.size(), 0);
    auto collectSelected = [&](const std::vector<uint8_t>& splitFlags, const std::vector<int>& selectedModels, std::vector<int>& sel) {
        sel.clear();
        std::function<void(int)> walk = [&](int idx) {
            if (idx < 0 || idx >= (int)nodes.size()) return;
            sel.push_back(idx);
            if (nodes[(size_t)idx].expanded && splitFlags[(size_t)idx]) {
                int fc = nodes[(size_t)idx].firstChild;
                for (int o = 0; o < 8; ++o) walk(fc + o);
            }
        };
        walk(0);
        (void)selectedModels;
    };
    auto runDP = [&](const std::vector<int>& shareUsage, std::vector<int>& modelOut, std::vector<uint8_t>& splitOut) {
        std::function<NodeBuild::DPState(int)> solve = [&](int idx) -> NodeBuild::DPState {
            NodeBuild& nd = nodes[(size_t)idx];
            // Best leaf option (locked internal nodes keep their initial best model for parent consistency).
            int bestLeafIdx = -1; double bestLeafJ = 1e30; float bestLeafShare = 0.0f;
            for (int ci = 0; ci < (int)nd.candidates.size(); ++ci) {
                if (nd.expanded && ci != nd.bestIdx) continue;
                const AdaptiveModel& m = nd.candidates[(size_t)ci];
                if (!m.valid || !m.hardValid) continue;
                float share = 0.0f;
                if (m.codec == AdaptiveSymbol) {
                    if (m.symIndex < 0 || m.symIndex >= (int)shareUsage.size()) continue;
                    if (shareUsage[(size_t)m.symIndex] <= 0) continue;
                    share = (float)dict.D * 128.0f / (float)std::max(1, shareUsage[(size_t)m.symIndex]);
                }
                double J = computeModelObjectiveValue(m, cfg, share);
                if (J < bestLeafJ) { bestLeafJ = J; bestLeafIdx = ci; bestLeafShare = share; }
            }
            NodeBuild::DPState leafState;
            if (bestLeafIdx >= 0) leafState = stateFromModel(nd.candidates[(size_t)bestLeafIdx], cfg, bestLeafShare);
            bool canSplit = nd.expanded;
            NodeBuild::DPState chosen = leafState;
            int chosenModel = bestLeafIdx;
            bool useSplit = false;
            if (canSplit) {
                int fc = nd.firstChild;
                NodeBuild::DPState children[8];
                for (int o = 0; o < 8; ++o) children[o] = solve(fc + o);
                // Internal coarse model is locked to nd.bestIdx.
                int coarseIdx = nd.bestIdx >= 0 && nd.bestIdx < (int)nd.candidates.size() ? nd.bestIdx : 0;
                const AdaptiveModel& coarse = nd.candidates[(size_t)coarseIdx];
                float cshare = 0.0f;
                if (coarse.codec == AdaptiveSymbol) {
                    int si = std::clamp(coarse.symIndex, 0, std::max(0, (int)shareUsage.size() - 1));
                    if (si < (int)shareUsage.size() && shareUsage[(size_t)si] > 0) cshare = (float)dict.D * 128.0f / (float)std::max(1, shareUsage[(size_t)si]);
                }
                double rmsAvg = 0.0, maxErr = 0.0, boundaryMax = 0.0, sumDisk = 0.0, sumRt = 0.0, evalSum = 0.0;
                for (int o = 0; o < 8; ++o) {
                    rmsAvg += children[o].rms * children[o].rms;
                    maxErr = std::max(maxErr, children[o].maxErr);
                    boundaryMax = std::max(boundaryMax, children[o].boundary);
                    sumDisk += children[o].storageDisk;
                    sumRt += children[o].storageRuntime;
                    evalSum += children[o].evalCost;
                }
                rmsAvg = std::sqrt(rmsAvg / 8.0);
                double splitDisk = 64.0 + (double)coarse.payloadDiskBytes + cshare + sumDisk;
                double splitRt = 64.0 + (double)coarse.payloadRuntimeBytes + cshare + sumRt;
                double splitEval = 0.25 * coarse.evalCost + evalSum / 8.0 + 0.6;
                // normal error proxy: weighted average of children is not stored in DPState; use leaf's normalErr for both? Keep 0 extra.
                double splitJ = stateObjective(rmsAvg, maxErr, 0.0, splitDisk, splitRt, splitEval, boundaryMax, cfg);
                bool forceRootSplit = (idx == 0 && maxLodsRequested > 1);
                double errTarget = std::max((double)cfg.adaptiveErrorTarget, 1e-6) * 1.02;
                bool leafOverTarget = leafState.maxErr > errTarget || bestLeafIdx < 0;
                bool splitImproves = maxErr < leafState.maxErr * 0.97 + 1e-9;
                bool forceQualitySplit = leafOverTarget && splitImproves && cfg.adaptiveGlobalOptimization;
                bool forceDisabledSplit = !cfg.adaptiveGlobalOptimization;
                if (splitJ < leafState.objective + 1e-12 || forceRootSplit || forceQualitySplit || forceDisabledSplit) {
                    useSplit = true;
                    chosen = NodeBuild::DPState();
                    chosen.rms = rmsAvg; chosen.maxErr = maxErr; chosen.storageDisk = splitDisk; chosen.storageRuntime = splitRt;
                    chosen.evalCost = splitEval; chosen.boundary = boundaryMax; chosen.objective = splitJ;
                    chosenModel = coarseIdx;
                }
            }
            nd.dp = chosen;
            modelOut[(size_t)idx] = chosenModel;
            splitOut[(size_t)idx] = useSplit ? 1 : 0;
            return chosen;
        };
        solve(0);
    };

    // Initial DP to estimate dictionary usage, then prune/remap and re-optimize with actual shares.
    auto pruneDictionaryByUsage = [&](const std::vector<int>& use, bool keepInternalBest) {
        std::vector<int> keep((size_t)dict.D, 0);
        for (int d = 0; d < dict.D && d < (int)use.size(); ++d) if (use[(size_t)d] > 0) keep[(size_t)d] = 1;
        if (keepInternalBest) {
            for (const auto& nd : nodes) {
                if (nd.expanded && nd.bestIdx >= 0 && nd.bestIdx < (int)nd.candidates.size()) {
                    const AdaptiveModel& bm = nd.candidates[(size_t)nd.bestIdx];
                    if (bm.codec == AdaptiveSymbol && bm.symIndex >= 0 && bm.symIndex < dict.D) keep[(size_t)bm.symIndex] = 1;
                }
            }
        }
        std::vector<int> remap(dict.D, -1);
        std::vector<std::array<float,64>> kept;
        for (int d = 0; d < dict.D; ++d) {
            if (keep[(size_t)d]) {
                remap[(size_t)d] = (int)kept.size();
                kept.push_back(dict.entries[(size_t)d]);
            }
        }
        int removed = dict.D - (int)kept.size();
        if (removed > 0) {
            for (auto& nd : nodes) {
                for (auto& m : nd.candidates) {
                    if (m.codec == AdaptiveSymbol) {
                        int old = m.symIndex;
                        if (old >= 0 && old < (int)remap.size() && remap[(size_t)old] >= 0) m.symIndex = remap[(size_t)old];
                        else { m.valid = false; m.hardValid = false; }
                    }
                }
            }
            dict.D = (int)kept.size();
            dict.entries = std::move(kept);
        }
        return removed;
    };
    int prunedSymbols = 0;
    std::vector<int> selected;
    {
        std::vector<int> fakeUsage((size_t)dict.D, std::max(1, dict.D));
        runDP(fakeUsage, dpModel, dpSplit);
        collectSelected(dpSplit, dpModel, selected);
        std::fill(usage.begin(), usage.end(), 0);
        for (int idx : selected) {
            const NodeBuild& nd = nodes[(size_t)idx];
            int mi = dpModel[(size_t)idx];
            if (mi >= 0 && mi < (int)nd.candidates.size()) {
                const AdaptiveModel& m = nd.candidates[(size_t)mi];
                if (m.codec == AdaptiveSymbol && m.symIndex >= 0 && m.symIndex < dict.D) usage[(size_t)m.symIndex]++;
            }
        }
        prunedSymbols += pruneDictionaryByUsage(usage, true);
    }
    std::vector<int> finalSelected;
    for (int iter = 0; iter < 3; ++iter) {
        std::vector<int> shareUsage(dict.D, 0);
        for (int idx : selected) {
            const NodeBuild& nd = nodes[(size_t)idx];
            int mi = dpModel[(size_t)idx];
            if (mi >= 0 && mi < (int)nd.candidates.size()) {
                const AdaptiveModel& m = nd.candidates[(size_t)mi];
                if (m.codec == AdaptiveSymbol && m.symIndex >= 0 && m.symIndex < dict.D) shareUsage[(size_t)m.symIndex]++;
            }
        }
        for (int& u : shareUsage) if (u <= 0) u = 1;
        runDP(shareUsage, dpModel, dpSplit);
        collectSelected(dpSplit, dpModel, finalSelected);
        std::vector<int> newUsage(dict.D, 0);
        for (int idx : finalSelected) {
            const NodeBuild& nd = nodes[(size_t)idx];
            int mi = dpModel[(size_t)idx];
            if (mi >= 0 && mi < (int)nd.candidates.size()) {
                const AdaptiveModel& m = nd.candidates[(size_t)mi];
                if (m.codec == AdaptiveSymbol && m.symIndex >= 0 && m.symIndex < dict.D) newUsage[(size_t)m.symIndex]++;
            }
        }
        int removed = pruneDictionaryByUsage(newUsage, true);
        prunedSymbols += removed;
        if (removed == 0) {
            usage = newUsage;
            break;
        }
        selected = finalSelected;
    }
    selected = finalSelected;
    // Final prune to exactly the entries used by the selected tree, then remap selected models.
    {
        std::vector<int> used((size_t)dict.D, 0);
        for (int idx : selected) {
            const NodeBuild& nd = nodes[(size_t)idx];
            int mi = dpModel[(size_t)idx];
            if (mi >= 0 && mi < (int)nd.candidates.size()) {
                const AdaptiveModel& m = nd.candidates[(size_t)mi];
                if (m.codec == AdaptiveSymbol && m.symIndex >= 0 && m.symIndex < dict.D) used[(size_t)m.symIndex]++;
            }
        }
        prunedSymbols += pruneDictionaryByUsage(used, false);
    }
    selected = finalSelected;
    // Final usage count from selected nodes (needed for amortized dictionary share in storage metadata).
    usage.assign((size_t)std::max(dict.D, 1), 0);
    for (int idx : selected) {
        const NodeBuild& nd = nodes[(size_t)idx];
        int mi = dpModel[(size_t)idx];
        if (mi >= 0 && mi < (int)nd.candidates.size()) {
            const AdaptiveModel& m = nd.candidates[(size_t)mi];
            if (m.codec == AdaptiveSymbol && m.symIndex >= 0 && m.symIndex < dict.D) usage[(size_t)m.symIndex]++;
        }
    }
    double tOptEnd = nowSeconds();

    // Flatten selected subtree into final regions (contiguous 8 children per internal node).
    std::vector<FinalRegion> finalNodes;
    finalNodes.reserve(selected.size());
    std::function<void(int, int, int)> fillSlot = [&](int oldIdx, int ni, int depth) {
        const NodeBuild& ond = nodes[(size_t)oldIdx];
        int dm = dpModel[(size_t)oldIdx];
        if (dm < 0 || dm >= (int)ond.candidates.size()) dm = ond.bestIdx;
        bool sp = ond.expanded && dpSplit[(size_t)oldIdx];
        int ofc = ond.firstChild;
        {
            FinalRegion& nr = finalNodes[(size_t)ni];
            nr.center = ond.center; nr.half = ond.half; nr.depth = depth; nr.parent = nr.parent;
            nr.minWorld = ond.minWorld; nr.maxWorld = ond.maxWorld;
            nr.model = ond.candidates[(size_t)dm];
            nr.leaf = !sp;
            if (sp) nr.decisionCode = AdaptiveDecisionSubdivided;
        }
        if (sp) {
            int nfc = (int)finalNodes.size();
            finalNodes.resize((size_t)nfc + 8);
            finalNodes[(size_t)ni].firstChild = nfc;
            finalNodes[(size_t)ni].leaf = false;
            for (int o = 0; o < 8; ++o) {
                finalNodes[(size_t)(nfc + o)] = FinalRegion();
                finalNodes[(size_t)(nfc + o)].parent = ni;
                fillSlot(ofc + o, nfc + o, depth + 1);
            }
        }
    };
    finalNodes.emplace_back();
    finalNodes[0].parent = -1;
    fillSlot(0, 0, 0);

    int N = (int)finalNodes.size();
    int actualDepth = 0;
    for (const auto& fr : finalNodes) actualDepth = std::max(actualDepth, fr.depth);
    int maxLods = std::clamp(maxLodsRequested, 1, std::min(kMaxLods, actualDepth + 1));
    if (maxLods < 1) maxLods = 1;
    std::vector<int> lodDepth;
    if (maxLods == 1) lodDepth = {0};
    else if (maxLods == 2) lodDepth = {0, actualDepth};
    else {
        lodDepth.push_back(0);
        for (int l = 1; l < maxLods; ++l) lodDepth.push_back(std::max(0, actualDepth - (maxLods - 1 - l)));
    }
    // Classification, decision codes, bounds; dictionary usage counts.
    std::vector<int> finalUsage((size_t)std::max(dict.D, 1), 0);
    for (const auto& fr : finalNodes) {
        if (fr.model.codec == AdaptiveSymbol && fr.model.symIndex >= 0 && fr.model.symIndex < dict.D) finalUsage[(size_t)fr.model.symIndex]++;
    }
    float dictBytesTotal = (float)dict.D * 128.0f;
    for (auto& fr : finalNodes) {
        AdaptiveModel& m = fr.model;
        m.localLip = std::max(m.localLip, 0.0f);
        m.certBound = m.empMax + (bc.Lref + m.localLip) * (fr.half * 0.57735026919f) + fr.half * 0.002f + 1e-5f;
        if (!std::isfinite(m.certBound) || m.certBound < m.empMax) m.certBound = m.empMax;
        fr.certBound = m.certBound;
        fr.boundType = std::isfinite(m.certBound) ? 1 : 0;
        if (fr.boundType == 1) fr.flags |= AdaptiveFlagCertifiedError;
        // Conservative sample-extrema classification.
        float margin = m.certBound + 1e-4f;
        if (fr.minWorld > margin) { fr.flags |= AdaptiveFlagCertifiedClass | AdaptiveFlagClassOutside; }
        else if (fr.maxWorld < -margin) { fr.flags |= AdaptiveFlagCertifiedClass | AdaptiveFlagClassInside; }
        if (m.codec == AdaptiveRecursive && m.parentPred) {
            fr.flags |= AdaptiveFlagParentPredicted;
            if (fr.decisionCode == AdaptiveDecisionLeaf) fr.decisionCode = AdaptiveDecisionParentPredicted;
        }
        if (m.codec == AdaptiveDirectFallback) fr.flags |= AdaptiveFlagFallback;
        // Budget/depth flags from old node state are not copied; derive from final leaf error.
        if (!fr.leaf) fr.decisionCode = AdaptiveDecisionSubdivided;
        else if (fr.decisionCode != AdaptiveDecisionLeaf && fr.decisionCode != AdaptiveDecisionParentPredicted)
            fr.decisionCode = (m.codec == AdaptiveDirectFallback) ? AdaptiveDecisionFallback : fr.decisionCode;
        if (fr.leaf && m.empMax > stopThreshold) {
            if (fr.depth >= maxDepth) { fr.decisionCode = AdaptiveDecisionDepthLimited; fr.flags |= AdaptiveFlagDepthLimited; }
            else if (budgetStopped || timeStopped) { fr.decisionCode = AdaptiveDecisionBudgetLimited; fr.flags |= AdaptiveFlagBudgetLimited; }
        }
        if (fr.leaf && m.codec == AdaptiveDirectFallback) fr.decisionCode = AdaptiveDecisionFallback;
    }

    // OctreeData.
    OctreeData tree;
    tree.maxLods = maxLods; tree.lodDepth = lodDepth;
    tree.nodes.resize((size_t)N);
    for (int i = 0; i < N; ++i) {
        const FinalRegion& fr = finalNodes[(size_t)i];
        OctreeNode o;
        o.center = fr.center; o.half = fr.half; o.depth = fr.depth;
        o.parent = fr.parent; o.firstChild = fr.leaf ? -1 : fr.firstChild;
        o.flags = (fr.leaf ? NodeLeaf : 0u) | ((fr.minWorld <= 0.0f && fr.maxWorld >= 0.0f) || fr.depth == 0 ? NodeNearSurf : 0u);
        o.residualIndex = -1;
        o.maxAvailableLod = maxLods - 1;
        o.primitiveCount = fr.model.coeffCount;
        switch (fr.model.codec) {
            case AdaptiveAnalytical: o.explanation = ExplainAnalyticalSufficient; break;
            case AdaptiveHybrid: o.explanation = ExplainResidualPolynomial; break;
            case AdaptiveRecursive: o.explanation = ExplainRecursiveQuadratic; break;
            case AdaptivePredictive: o.explanation = ExplainSelfLinear; break;
            case AdaptiveBlockTransform: o.explanation = ExplainSelfSpectral; break;
            case AdaptiveGpuTexture: o.explanation = ExplainSymbolBlock; break;
            case AdaptiveLiftingWavelet: o.explanation = ExplainSelfWavelet; break;
            case AdaptiveSymbol: o.explanation = ExplainSymbolBlock; break;
            case AdaptiveTensorTrain: o.explanation = ExplainSelfComposed; break;
            default: o.explanation = ExplainSelfBudgetLimited; break;
        }
        float share = 0.0f;
        if (fr.model.codec == AdaptiveSymbol && fr.model.symIndex >= 0 && fr.model.symIndex < dict.D && finalUsage[(size_t)fr.model.symIndex] > 0)
            share = dictBytesTotal / (float)finalUsage[(size_t)fr.model.symIndex];
        o.memoryBytes = 64.0f + (float)fr.model.payloadDiskBytes + share;
        o.evalCost = fr.model.evalCost;
        o.gradientMagMax = fr.model.localLip;
        o.curvatureMax = fr.model.empMax;
        o.curvatureMean = fr.model.rms;
        o.surfaceProximity = std::min(std::fabs(fr.minWorld), std::fabs(fr.maxWorld));
        o.fitErrorAfter = fr.model.empMax;
        o.fitErrorBefore = fr.model.rms;
        if (fr.leaf) tree.leafCount++;
        tree.nodes[(size_t)i] = o;
    }
    tree.allocateBounds();
    for (int i = 0; i < N; ++i) {
        for (int l = 0; l < maxLods; ++l) {
            int cutoff = lodDepth[std::min(l, (int)lodDepth.size() - 1)];
            int cur = i;
            while (cur >= 0 && finalNodes[(size_t)cur].depth > cutoff) cur = finalNodes[(size_t)cur].parent;
            if (cur < 0) cur = 0;
            float eb = finalNodes[(size_t)cur].model.empMax;
            float rm = finalNodes[(size_t)cur].model.rms;
            tree.errorBounds[(size_t)i * maxLods + l] = eb;
            tree.rmsErrors[(size_t)i * maxLods + l] = rm;
            tree.nodes[(size_t)i].errorBound[(size_t)l] = eb;
            tree.nodes[(size_t)i].rmsError[(size_t)l] = rm;
        }
    }

    // Pack dictionary (64 half values = 32 words per entry).
    std::vector<uint32_t> dictWords;
    for (int d = 0; d < dict.D; ++d) {
        for (int k = 0; k < 32; ++k) {
            uint16_t h0 = encodeHalfBits(dict.entries[(size_t)d][(size_t)(2*k)]);
            uint16_t h1 = encodeHalfBits(dict.entries[(size_t)d][(size_t)(2*k+1)]);
            dictWords.push_back((uint32_t)h0 | ((uint32_t)h1 << 16));
        }
    }
    int descBase = 16, descWords = 16;
    int dictBase = descBase + descWords * N;
    int poolBase = dictBase + (int)dictWords.size();
    std::vector<uint32_t> diskWords((size_t)poolBase, 0u);
    std::vector<uint32_t> diskPool;
    int maxDecision = 0;
    int codecCounts[10] = {0};
    int leaves = 0, subdivided = 0, budgetLim = 0, depthLim = 0, fallbackRegions = 0;
    uint64_t paretoTotal = 0;
    for (int i = 0; i < N; ++i) {
        FinalRegion& fr = finalNodes[(size_t)i];
        AdaptiveModel& m = fr.model;
        int relOff = 0;
        if (!m.payload.empty()) {
            relOff = (int)diskPool.size();
            appendWords(diskPool, m.payload);
        }
        float share = 0.0f;
        if (m.codec == AdaptiveSymbol && m.symIndex >= 0 && m.symIndex < dict.D && finalUsage[(size_t)m.symIndex] > 0)
            share = dictBytesTotal / (float)finalUsage[(size_t)m.symIndex];
        double storageBytes = 64.0 + (double)m.payloadDiskBytes + (double)share;
        if (m.codec == AdaptiveSymbol) m.descW3 = (uint32_t)(m.symIndex >= 0 ? m.symIndex : 0) | ((uint32_t)(m.transformId & 0xFF) << 16);
        // Candidate/Pareto count stored in w13; for final model use node's original candidate count if available.
        // We retain the final model's own fields; compute candidate count from model metadata below.
        uint32_t candCount = (uint32_t)std::min(std::max(1, m.candidateCount), 255);
        uint32_t paretoCount = (uint32_t)std::min(std::max(1, m.paretoCount), 255);
        uint32_t w0 = (uint32_t)(m.codec & 0xFF) | (((uint32_t)fr.decisionCode & 0xF) << 8) |
                      (((uint32_t)fr.boundType & 1) << 12) | ((fr.flags & 0xFFFFu) << 16);
        int wb = descBase + i * descWords;
        diskWords[(size_t)wb + 0] = w0;
        diskWords[(size_t)wb + 1] = (uint32_t)relOff;
        diskWords[(size_t)wb + 2] = (uint32_t)m.payload.size();
        diskWords[(size_t)wb + 3] = m.descW3;
        diskWords[(size_t)wb + 4] = m.descW4;
        diskWords[(size_t)wb + 5] = m.descW5;
        diskWords[(size_t)wb + 6] = afbits(m.localLip);
        diskWords[(size_t)wb + 7] = afbits(fr.certBound);
        diskWords[(size_t)wb + 8] = afbits(m.empMax);
        diskWords[(size_t)wb + 9] = afbits(m.evalCost);
        diskWords[(size_t)wb + 10] = afbits((float)storageBytes);
        diskWords[(size_t)wb + 11] = afbits(m.rms);
        diskWords[(size_t)wb + 12] = m.descW12;
        diskWords[(size_t)wb + 13] = ((uint32_t)m.coeffCount & 0xFFFFu) | ((candCount & 0xFFu) << 16) | ((paretoCount & 0xFFu) << 24);
        diskWords[(size_t)wb + 14] = m.descW14;
        diskWords[(size_t)wb + 15] = m.descW15;
        maxDecision = std::max(maxDecision, fr.decisionCode);
        if (m.codec >= 0 && m.codec < 10) codecCounts[m.codec]++;
        if (fr.leaf) leaves++; else subdivided++;
        if (fr.flags & AdaptiveFlagBudgetLimited) budgetLim++;
        if (fr.flags & AdaptiveFlagDepthLimited) depthLim++;
        if (m.codec == AdaptiveDirectFallback) fallbackRegions++;
        paretoTotal += (uint64_t)std::max(1, m.paretoCount);
    }
    // Copy dictionary words.
    for (size_t i = 0; i < dictWords.size(); ++i) diskWords[(size_t)dictBase + i] = dictWords[i];
    // Append pool words.
    {
        size_t base = diskWords.size();
        diskWords.resize(base + diskPool.size());
        for (size_t i = 0; i < diskPool.size(); ++i) diskWords[base + i] = diskPool[i];
    }
    // Header.
    diskWords[0] = 13u; diskWords[1] = (uint32_t)descBase; diskWords[2] = (uint32_t)dictBase;
    diskWords[3] = (uint32_t)N; diskWords[4] = afbits(cfg.adaptiveBlendDelta); diskWords[5] = (uint32_t)cfg.adaptiveQuantBits;
    diskWords[6] = 0u; diskWords[7] = (uint32_t)actualDepth; diskWords[8] = (uint32_t)dict.D;
    diskWords[9] = (uint32_t)poolBase; diskWords[10] = (uint32_t)maxLods; diskWords[11] = (uint32_t)diskPool.size();
    diskWords[12] = 0u; diskWords[13] = 1u; diskWords[14] = 0u; diskWords[15] = 0u;

    AlgorithmData diskAlg;
    diskAlg.algorithm = CompressionAlgorithm::Adaptive;
    diskAlg.evaluatorType = 13;
    diskAlg.gridDim = ctx.dim; diskAlg.gridMin = ctx.gridMin; diskAlg.gridMax = ctx.gridMax;
    diskAlg.diskWords = diskWords;
    diskAlg.storedFieldBytes = (uint64_t)diskWords.size() * 4;
    CompressedAsset tmp;
    tmp.alg = diskAlg;
    tmp.alg.diskWords = diskWords;
    tmp.alg.gridDim = ctx.dim; tmp.alg.gridMin = ctx.gridMin; tmp.alg.gridMax = ctx.gridMax;
    tmp.meta.algorithmId = (int)CompressionAlgorithm::Adaptive;
    std::string perr;
    if (!prepareAdaptiveRuntime(tmp, &perr)) { if (err) *err = "adaptive runtime preparation failed: " + perr; return false; }
    AlgorithmData alg = tmp.alg;
    alg.algorithm = CompressionAlgorithm::Adaptive; alg.evaluatorType = 13;
    alg.gridDim = ctx.dim; alg.gridMin = ctx.gridMin; alg.gridMax = ctx.gridMax;
    alg.diskWords = diskWords; alg.storedFieldBytes = (uint64_t)diskWords.size() * 4;
    alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;

    CodecMetadata cm;
    cm.present = true; cm.registryVersion = codecRegistryVersion();
    cm.evaluatorType = 13; cm.codecName = "adaptive";
    cm.diskBytes = alg.storedFieldBytes; cm.runtimeBytes = alg.runtimeFieldBytes;
    cm.descriptorBytes = (uint64_t)N * descWords * 4;
    cm.payloadBytes = (uint64_t)diskPool.size() * 4;
    cm.poolWords = diskPool.size(); cm.blockCount = N;
    cm.quantBits = cfg.adaptiveQuantBits; cm.blockSize = 4; cm.maxLods = maxLods; cm.layerCount = maxLods;
    cm.adaptiveRegionsAnalyzed = N;
    cm.adaptiveLeaves = leaves; cm.adaptiveSubdivided = subdivided;
    cm.adaptiveBudgetLimited = budgetLim; cm.adaptiveDepthLimited = depthLim;
    cm.adaptiveFallbackRegions = fallbackRegions;
    cm.adaptiveCandidateCount = candidateEvals;
    cm.adaptiveCandidateEvals = (uint64_t)candidateEvals;
    cm.adaptiveParetoTotal = paretoTotal;
    for (int i = 0; i < 10; ++i) cm.adaptiveCodecCounts[i] = codecCounts[i];
    cm.adaptiveDictionaryEntries = dict.D;
    cm.adaptiveDictionaryBytes = (uint64_t)dict.D * 128u;
    cm.adaptiveDescriptorBytes = cm.descriptorBytes;
    cm.adaptivePoolBytes = cm.payloadBytes;
    cm.adaptiveRuntimeBytes = alg.runtimeFieldBytes;
    cm.adaptiveAssignedAfterOptimization = 0;
    cm.adaptiveSearchTimeSec = (float)(tFitEnd - tStart);
    cm.adaptiveOptimizeTimeSec = (float)(tOptEnd - tFitEnd);
    float bestErr = 0.0f;
    for (const auto& fr : finalNodes) bestErr = std::max(bestErr, fr.model.empMax);
    cm.adaptiveBestError = bestErr;
    cm.adaptiveStatus = !cfg.adaptiveGlobalOptimization ? "disabled" : ((budgetStopped || timeStopped || memoryBudgetStopped) ? "budget_limited" : "bounded_dp");
    cm.runtimeMode = "mixed-per-region-direct-and-local-cache";
    cm.transform = "dct/cos-lifting-bc4-tt-symbol-train";
    (void)patchCount; (void)maxDecision; (void)prunedSymbols;

    out.tree = std::move(tree); out.alg = std::move(alg); out.codec = cm;
    out.maxDepthReached = actualDepth;
    std::string countsStr;
    for (int c = 0; c < 10; ++c) if (codecCounts[c] > 0) countsStr += fmt("%s=%d ", adaptiveCodecDisplayName(c), codecCounts[c]);
    out.log.push_back(fmt("Adaptive multi-codec: %d regions (%d leaves, %d subdivided), candidates evaluated %d, Pareto total %llu, dictionary %d entries (%llu B), fallback regions %d; codecs: %s| disk %.1f KB, runtime %.1f KB, search %.3fs, optimize %.3fs, status %s",
        N, leaves, subdivided, candidateEvals, (unsigned long long)paretoTotal, dict.D, (unsigned long long)cm.adaptiveDictionaryBytes, fallbackRegions,
        countsStr.c_str(), alg.storedFieldBytes / 1024.0, alg.runtimeFieldBytes / 1024.0,
        cm.adaptiveSearchTimeSec, cm.adaptiveOptimizeTimeSec, cm.adaptiveStatus.c_str()));
    return true;
}


// ============================================================================
// Adaptive 2.0: regional features, calibrated cost model, 10-objective Pareto
// frontiers, global hierarchical optimization, execution grouping, safety.
// ============================================================================

namespace {

static float zeroClamp01(double v) {
    if (!std::isfinite(v)) return 0.0f;
    return (float)std::clamp(v, 0.0, 1.0);
}

static RegionalFeatures computeRegionalFeatures(BuildContext& bc, int idx, std::vector<NodeBuild>& nodes, NodeBuild& nd) {
    RegionalFeatures rf;
    float h = std::max(nd.half, 1e-8f);
    // Curvature / roughness from lattice Laplacian.
    double lapSum = 0.0; int lapCnt = 0;
    int crossEdges = 0, totalEdges = 0;
    float maxVal = 0.0f, minAbs = 1e30f;
    int insideCnt = 0;
    for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        int i = lcIndex(x, y, z);
        float v = nd.world[i];
        maxVal = std::max(maxVal, std::fabs(v));
        minAbs = std::min(minAbs, std::fabs(v));
        if (v < 0.0f) insideCnt++;
        float lap = 0.0f; int cnt = 0;
        if (x > 0) { lap += nd.world[lcIndex(x - 1, y, z)]; cnt++; }
        if (x < 3) { lap += nd.world[lcIndex(x + 1, y, z)]; cnt++; }
        if (y > 0) { lap += nd.world[lcIndex(x, y - 1, z)]; cnt++; }
        if (y < 3) { lap += nd.world[lcIndex(x, y + 1, z)]; cnt++; }
        if (z > 0) { lap += nd.world[lcIndex(x, y, z - 1)]; cnt++; }
        if (z < 3) { lap += nd.world[lcIndex(x, y, z + 1)]; cnt++; }
        if (cnt > 0) { lap = lap / (float)cnt - v; lapSum += std::fabs(lap); lapCnt++; }
        if (x < 3) {
            int j = lcIndex(x + 1, y, z); totalEdges++;
            if ((nd.world[i] < 0.0f) != (nd.world[j] < 0.0f)) crossEdges++;
        }
        if (y < 3) {
            int j = lcIndex(x, y + 1, z); totalEdges++;
            if ((nd.world[i] < 0.0f) != (nd.world[j] < 0.0f)) crossEdges++;
        }
        if (z < 3) {
            int j = lcIndex(x, y, z + 1); totalEdges++;
            if ((nd.world[i] < 0.0f) != (nd.world[j] < 0.0f)) crossEdges++;
        }
    }
    double step = std::max((2.0 / 3.0) * h, 1e-6);
    double curvProxy = (lapCnt > 0 ? lapSum / lapCnt : 0.0) / (step * step);
    rf.curvature = zeroClamp01(curvProxy * 0.12);
    // Gradient variation.
    double meanMag = 0.0, varMag = 0.0;
    float mags[64];
    for (int i = 0; i < 64; ++i) {
        mags[i] = std::sqrt(nd.refGrad[i][0]*nd.refGrad[i][0] + nd.refGrad[i][1]*nd.refGrad[i][1] + nd.refGrad[i][2]*nd.refGrad[i][2]);
        meanMag += mags[i];
    }
    meanMag /= 64.0;
    for (int i = 0; i < 64; ++i) varMag += (mags[i] - meanMag) * (mags[i] - meanMag);
    double gradVar = (meanMag > 1e-6) ? std::sqrt(varMag / 64.0) / meanMag : 0.0;
    rf.gradientVariation = zeroClamp01(gradVar);
    rf.surfaceProximity = zeroClamp01(1.0 / (1.0 + (double)minAbs / std::max(0.35 * (double)h, 1e-6)));
    rf.complexity = zeroClamp01(0.6 * rf.curvature + 0.4 * rf.gradientVariation);
    double crossing = totalEdges > 0 ? (double)crossEdges / (double)totalEdges : 0.0;
    rf.thinFeature = zeroClamp01(1.4 * crossing + 0.25 * std::exp(-(double)minAbs / std::max(0.05 * (double)h, 1e-6)));
    rf.topologyRisk = zeroClamp01(crossing * 1.25 + 0.15 * rf.curvature);
    rf.signInsideFraction = (float)(insideCnt / 64.0);
    rf.difficulty = zeroClamp01(0.45 * rf.complexity + 0.35 * rf.thinFeature + 0.20 * (double)(maxVal / std::max(h, 1e-6f)));
    // Neighbour field properties from six face-neighbour samples.
    Vec3 c = nd.center;
    double nb[6] = {0,0,0,0,0,0};
    nb[0] = bc.cc->sampleGrid(c + Vec3{ h * 1.25f, 0, 0});
    nb[1] = bc.cc->sampleGrid(c + Vec3{-h * 1.25f, 0, 0});
    nb[2] = bc.cc->sampleGrid(c + Vec3{0,  h * 1.25f, 0});
    nb[3] = bc.cc->sampleGrid(c + Vec3{0, -h * 1.25f, 0});
    nb[4] = bc.cc->sampleGrid(c + Vec3{0, 0,  h * 1.25f});
    nb[5] = bc.cc->sampleGrid(c + Vec3{0, 0, -h * 1.25f});
    double nbMean = 0.0, nbVar = 0.0;
    for (double v : nb) nbMean += v;
    nbMean /= 6.0;
    for (double v : nb) nbVar += (v - nbMean) * (v - nbMean);
    rf.neighbourMean = (float)std::clamp((nbMean - nd.world[0]) / (double)h, -4.0, 4.0);
    rf.neighbourVariance = (float)std::clamp(std::sqrt(nbVar / 6.0) / (double)h, 0.0, 8.0);
    // Parent prediction quality (normalized RMS of parent best model vs node samples).
    if (nd.parent >= 0 && nd.parent < (int)nodes.size() && nodes[(size_t)nd.parent].bestIdx >= 0) {
        double sumSq = 0.0;
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int i = lcIndex(x, y, z);
            Vec3 p = nd.center + Vec3{uCoord(x), uCoord(y), uCoord(z)} * nd.half;
            float pred = evalNodePathCpu(nodes, nd.parent, p, bc, 2);
            double e = (double)pred - (double)nd.world[i];
            sumSq += e * e;
        }
        double rms = std::sqrt(sumSq / 64.0);
        rf.parentPredictionQuality = zeroClamp01(1.0 - (rms / std::max((double)h, 1e-6)) * 0.75);
    } else {
        rf.parentPredictionQuality = 0.5f;
    }
    // Repetition: best absolute correlation with learned dictionary symbols.
    rf.repetition = 0.25f;
    if (bc.dict && bc.dict->D > 0) {
        double bestCorr = 0.0;
        for (int d = 0; d < bc.dict->D; ++d) {
            const auto& ent = bc.dict->entries[(size_t)d];
            double dot = 0, na = 0, nbNorm = 0;
            for (int i = 0; i < 64; ++i) {
                dot += (double)nd.norm[i] * (double)ent[(size_t)i];
                na += (double)nd.norm[i] * (double)nd.norm[i];
                nbNorm += (double)ent[(size_t)i] * (double)ent[(size_t)i];
            }
            if (na > 1e-12 && nbNorm > 1e-12) bestCorr = std::max(bestCorr, std::fabs(dot) / std::sqrt(na * nbNorm));
        }
        rf.repetition = zeroClamp01(bestCorr);
    }
    // Local mirror symmetry score along x/y/z axes.
    double meanSqVal = 0.0;
    for (int i = 0; i < 64; ++i) meanSqVal += (double)nd.world[i] * (double)nd.world[i];
    double valScale = std::sqrt(meanSqVal / 64.0) + 1e-6;
    double bestSym = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
        double diffSq = 0.0;
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int mx = axis == 0 ? 3 - x : x;
            int my = axis == 1 ? 3 - y : y;
            int mz = axis == 2 ? 3 - z : z;
            double e = (double)nd.world[lcIndex(x, y, z)] - (double)nd.world[lcIndex(mx, my, mz)];
            diffSq += e * e;
        }
        double rel = std::sqrt(diffSq / 64.0) / valScale;
        bestSym = std::max(bestSym, std::exp(-2.0 * rel));
    }
    rf.symmetry = zeroClamp01(bestSym);
    rf.expectedEvaluationFrequency = (float)std::clamp((0.10 + 0.90 * (double)rf.surfaceProximity) * std::exp(-0.18 * (double)nd.depth), 0.01, 1.0);
    return rf;
}

static double deterministicBuildCostMs(const AdaptiveModel& m, int depth) {
    double base = 0.02;
    double perCoeff = 0.0015;
    double factor = 1.0;
    switch (m.codec) {
        case AdaptiveAnalytical: factor = 0.6; break;
        case AdaptiveHybrid: factor = 1.2; break;
        case AdaptiveRecursive: factor = 1.4; break;
        case AdaptivePredictive: factor = 1.8; break;
        case AdaptiveBlockTransform: factor = 2.4; break;
        case AdaptiveGpuTexture: factor = 1.2; break;
        case AdaptiveLiftingWavelet: factor = 2.0; break;
        case AdaptiveSymbol: factor = 4.5; break;
        case AdaptiveTensorTrain: factor = 3.5; break;
        default: factor = 0.8; break;
    }
    return base + factor * perCoeff * (double)std::max(1, m.coeffCount) + 0.002 * (double)depth;
}

static void finalizeV2Candidate(BuildContext& bc, NodeBuild& nd, AdaptiveModel& m, double measuredMs, const RegionalFeatures& rf) {
    if (nd.candidates.size() > 0) {} // no-op; keep signature consistent
    int terms = std::max(1, m.activeTerms);
    std::array<double, CalibFeatureCount> f{};
    f[CalibConstBase] = 1.0;
    double arith = 6.0, loads = 4.0, meta = 1.0, div = 0.0, grad = 1.0, resid = 0.0, trav = (double)(nd.depth + 1);
    double page = 0.0, blend = 1.0;
    double wsKB = std::max(1.0, (double)m.payloadRuntimeBytes / 1024.0);
    double localityFactor = 0.45;
    switch (m.codec) {
        case AdaptiveAnalytical:
            arith = 8.0; loads = 1.0; meta = 0.0; trav = (double)(nd.depth + 1); grad = 0.5; blend = 0.0; localityFactor = 0.15;
            break;
        case AdaptiveHybrid:
            // The portable v1-compatible evaluator decodes all ten polynomial
            // coefficients; term-limited candidates still pay the full load/ALU cost.
            arith = 4.0 + 12.5; loads = 11.0; meta = 1.0; trav = (double)(nd.depth + 1); blend = 1.0;
            break;
        case AdaptiveRecursive:
            arith = 12.5; loads = 10.0; meta = m.parentPred ? 2.0 : 1.0;
            resid = m.parentPred ? (double)nd.depth : 0.0; trav = (double)(nd.depth + 1); blend = 1.0;
            break;
        case AdaptivePredictive:
            arith = 10.0; loads = 8.0; meta = 1.0; trav = (double)(nd.depth + 1); blend = 1.0;
            break;
        case AdaptiveBlockTransform: {
            int K = std::max(1, m.coeffCount);
            arith = 8.0 + 1.4 * K; loads = (double)K; meta = 1.0; trav = (double)(nd.depth + 1); blend = 1.0;
            break;
        }
        case AdaptiveGpuTexture:
            arith = 12.0; loads = 8.0; meta = 1.0; trav = (double)(nd.depth + 1); blend = 1.0;
            break;
        case AdaptiveLiftingWavelet:
            arith = 10.0; loads = 8.0; meta = 1.0; trav = (double)(nd.depth + 1); blend = 1.0;
            break;
        case AdaptiveSymbol: {
            int K = std::max(0, m.coeffCount);
            arith = 8.0 + 0.6 * K; loads = 8.0 + 2.0 * K; meta = 2.0; trav = (double)(nd.depth + 1); blend = 1.0;
            break;
        }
        case AdaptiveTensorTrain: {
            int r1 = std::max(1, m.r1), r2 = std::max(1, m.r2);
            arith = 3.0 * r1 * r2; loads = 4.0 * r1 + 4.0 * r1 * r2 + 4.0 * r2; meta = 1.0;
            trav = (double)(nd.depth + 1); blend = 1.0;
            break;
        }
        default:
            arith = 10.0; loads = 8.0; meta = 1.0; trav = (double)(nd.depth + 1); blend = 1.0;
            break;
    }
    div = std::clamp((double)rf.topologyRisk + 0.2 * (double)rf.complexity, 0.0, 1.0);
    page = (bc.modeFlags.grouping && m.payloadRuntimeBytes > 0) ? 1.0 : 0.0;
    f[CalibArith] = arith;
    f[CalibCoeffLoad] = loads;
    f[CalibMetadataLoad] = meta;
    f[CalibLocality] = std::log2(std::max(wsKB, 1.0) / 4.0) * localityFactor;
    f[CalibDivergence] = div;
    f[CalibGradient] = grad;
    f[CalibResidual] = resid;
    f[CalibTraversal] = trav;
    f[CalibPageAccess] = page;
    f[CalibBlending] = blend;
    f[CalibWorkingSetKB] = wsKB;
    const AdaptiveCalibration& cal = bc.calib ? *bc.calib : builtinPortableCalibration();
    double ns = std::max(0.001, cal.predictNs(f));
    if (!std::isfinite(ns)) ns = std::max(0.05, (double)m.evalCost);
    m.predictedGpuNs = (float)ns;
    m.expectedEvalWeight = rf.expectedEvaluationFrequency;
    m.predictedCostNs = (float)(ns * (double)rf.expectedEvaluationFrequency);
    m.measuredBuildMs = std::max(0.0, measuredMs);
    m.deterministicBuildMs = deterministicBuildCostMs(m, nd.depth);
    // Conservative quantization risk proxy (polynomial step error in world units
    // normalized by cell half-extent; lattice models already carry empirical max).
    double qerr = 0.0;
    if (m.codec == AdaptiveHybrid || m.codec == AdaptiveRecursive) {
        float step = aubits(m.descW4);
        qerr = (double)nd.half * (double)step * std::sqrt((double)terms) * 0.5;
    } else {
        qerr = (double)m.empMax * (bc.qbits == 8 ? 0.06 : (bc.qbits == 16 ? 0.015 : 0.001));
    }
    m.quantizationRisk = (float)std::clamp(qerr / std::max((double)nd.half, 1e-8), 0.0, 10.0);
    double diskBytes = 64.0 + (double)m.payloadDiskBytes;
    double runtimeBytes = 132.0 + (double)m.payloadRuntimeBytes; // descriptor + cold octree/bounds + payload
    m.lodRefinementCost = (double)m.empMax * (double)(64.0 + (double)m.payloadRuntimeBytes) / 1024.0;
    m.objectives[0] = (double)m.weightedRms;
    m.objectives[1] = (double)m.empMax;
    m.objectives[2] = (double)m.normalErrDeg;
    m.objectives[3] = (double)m.topologyRisk;
    m.objectives[4] = diskBytes;
    m.objectives[5] = runtimeBytes;
    m.objectives[6] = (double)m.predictedCostNs;
    m.objectives[7] = (double)m.boundaryError + 0.5 * (double)m.boundaryGradientError;
    m.objectives[8] = m.lodRefinementCost;
    m.objectives[9] = m.deterministicBuildMs;
    const CompressionConfig& cfg = *bc.cfg;
    double E = (double)m.weightedRms + 0.9 * (double)m.weightedMax + 0.15 * (double)m.rms + 0.15 * (double)m.empMax
             + 0.20 * ((double)m.normalErrDeg / 90.0) + 0.20 * (double)m.topologyRisk
             + 0.10 * (double)m.boundaryGradientError;
    m.objective = cfg.adaptiveWeightError * E
                + cfg.adaptiveWeightStorage * (diskBytes / 65536.0)
                + cfg.adaptiveWeightMemory * (runtimeBytes / 65536.0)
                + cfg.adaptiveWeightEval * ((double)m.predictedCostNs / 20.0)
                + cfg.adaptiveWeightBoundary * m.objectives[7];
}

static int computeLocalParetoV2(NodeBuild& nd) {
    int n = (int)nd.candidates.size();
    for (auto& m : nd.candidates) m.paretoRetained = false;
    if (n <= 0) { nd.frontierCount = 0; return 0; }
    int count = 0;
    for (int i = 0; i < n; ++i) {
        const AdaptiveModel& a = nd.candidates[(size_t)i];
        if (!a.valid || !a.hardValid) continue;
        bool dominated = false;
        for (int j = 0; j < n && !dominated; ++j) {
            if (i == j) continue;
            const AdaptiveModel& b = nd.candidates[(size_t)j];
            if (!b.valid || !b.hardValid) continue;
            bool allLE = true, anyLT = false;
            for (int k = 0; k < 10; ++k) {
                double av = a.objectives[(size_t)k], bv = b.objectives[(size_t)k];
                double tol = 2e-7 * std::max(1.0, std::max(std::fabs(av), std::fabs(bv)));
                if (bv > av + tol) { allLE = false; break; }
                if (bv < av - tol) anyLT = true;
            }
            if (allLE) {
                if (anyLT) dominated = true;
                else if (j < i) dominated = true; // deterministic duplicate tie-break
            }
        }
        if (!dominated) { nd.candidates[(size_t)i].paretoRetained = true; count++; }
    }
    for (auto& m : nd.candidates) m.paretoCount = count;
    nd.frontierCount = count;
    return count;
}

static const char* kAdaptiveModeNames[7] = {"A", "B", "C", "D", "E", "F", "G"};

struct MOState {
    std::array<double, 10> obj{};
    int modelIdx = -1;
    bool split = false;
    std::array<int, 8> childStates{};
    uint64_t dictMask = 0;
    int regionCount = 1;
    MOState() { childStates.fill(-1); }
};

static double stateScalarScore(const std::array<double, 10>& o, int scalarKey) {
    // Deterministic scalarizations used only for bounded beam pruning and final
    // selection; all Pareto states remain retained in the frontier.
    double err = o[0] + 0.9 * o[1] + 0.15 * o[2] / 90.0 + 0.15 * o[3] + 0.15 * o[7];
    switch (scalarKey) {
        case 0: return err;
        case 1: return o[4] + 1e-3 * o[5];
        case 2: return o[5];
        case 3: return o[6];
        case 4: return o[0] + o[1];
        case 5: return o[2];
        case 6: return o[3] + o[7];
        case 7: return o[8];
        case 8: return o[9];
        case 9: return err + o[4] / 65536.0 + o[5] / 65536.0 + o[6] / 20.0 + o[7] + 0.05 * o[8];
        case 10: return o[4];
        case 11: return 0.5 * o[1] + 0.5 * o[5] / 1000000.0 + 0.5 * o[6];
        default: return err;
    }
}

static bool dominatesObj(const std::array<double, 10>& a, const std::array<double, 10>& b) {
    bool allLE = true, anyLT = false;
    for (int k = 0; k < 10; ++k) {
        double av = a[(size_t)k], bv = b[(size_t)k];
        double tol = 2e-7 * std::max(1.0, std::max(std::fabs(av), std::fabs(bv)));
        if (av > bv + tol) { allLE = false; break; }
        if (av < bv - tol) anyLT = true;
    }
    return allLE && anyLT;
}

static void pruneStates(std::vector<MOState>& states, int cap, double constrainErrTarget = 0.0) {
    if (states.empty()) return;
    // Deterministic deduplication and dominance filtering.
    std::sort(states.begin(), states.end(), [](const MOState& a, const MOState& b) {
        for (int k = 0; k < 10; ++k) {
            if (a.obj[(size_t)k] != b.obj[(size_t)k]) return a.obj[(size_t)k] < b.obj[(size_t)k];
        }
        if (a.modelIdx != b.modelIdx) return a.modelIdx < b.modelIdx;
        if (a.split != b.split) return a.split < b.split;
        return a.childStates < b.childStates;
    });
    states.erase(std::unique(states.begin(), states.end(), [](const MOState& a, const MOState& b) {
        if (a.modelIdx != b.modelIdx || a.split != b.split || a.childStates != b.childStates) return false;
        for (int k = 0; k < 10; ++k) if (std::fabs(a.obj[(size_t)k] - b.obj[(size_t)k]) > 1e-9) return false;
        return true;
    }), states.end());
    std::vector<MOState> nd;
    for (size_t i = 0; i < states.size(); ++i) {
        bool dom = false;
        for (size_t j = 0; j < states.size() && !dom; ++j) {
            if (i == j) continue;
            if (dominatesObj(states[j].obj, states[i].obj)) dom = true;
            else if (j < i && states[j].modelIdx == states[i].modelIdx && states[j].split == states[i].split &&
                     states[j].childStates == states[i].childStates) {
                bool equal = true;
                for (int k = 0; k < 10; ++k) if (std::fabs(states[j].obj[(size_t)k] - states[i].obj[(size_t)k]) > 1e-9) equal = false;
                if (equal) dom = true;
            }
        }
        if (!dom) nd.push_back(states[i]);
    }
    states.swap(nd);
    if ((int)states.size() <= cap) return;
    // Bounded beam: retain the best state for each scalarization then fill by
    // deterministic normalized max-min diversity.
    std::vector<double> lo(10, 1e300), hi(10, -1e300);
    for (const auto& s : states) for (int k = 0; k < 10; ++k) { lo[(size_t)k] = std::min(lo[(size_t)k], s.obj[(size_t)k]); hi[(size_t)k] = std::max(hi[(size_t)k], s.obj[(size_t)k]); }
    auto normDist = [&](const MOState& a, const MOState& b) {
        double d = 0.0;
        for (int k = 0; k < 10; ++k) {
            double span = hi[(size_t)k] - lo[(size_t)k];
            double x = span > 1e-12 ? (a.obj[(size_t)k] - b.obj[(size_t)k]) / span : 0.0;
            d += x * x;
        }
        return std::sqrt(d);
    };
    std::vector<int> chosenIdx;
    auto addIdx = [&](int idx) {
        if (idx < 0 || (int)idx >= (int)states.size()) return;
        if (std::find(chosenIdx.begin(), chosenIdx.end(), idx) == chosenIdx.end()) chosenIdx.push_back(idx);
    };
    for (int key = 0; key < 12 && (int)chosenIdx.size() < cap; ++key) {
        int best = 0; double bestV = 1e300;
        for (size_t i = 0; i < states.size(); ++i) {
            double v = stateScalarScore(states[i].obj, key);
            if (v < bestV - 1e-12) { bestV = v; best = (int)i; }
        }
        addIdx(best);
    }
    if (constrainErrTarget > 0.0) {
        // Cheapest state satisfying the empirical error constraint (and one
        // with a 2x relaxed threshold) are preserved during bounded beam steps.
        for (double factor : {1.0, 2.0}) {
            if ((int)chosenIdx.size() >= cap) break;
            double lim = constrainErrTarget * factor;
            int best = -1; double bestV = 1e300;
            for (size_t i = 0; i < states.size(); ++i) {
                const auto& o = states[i].obj;
                double v;
                if (o[1] <= lim) {
                    v = 2.0 * o[4] / 65536.0 + 1.0 * o[5] / 65536.0 + 1.0 * o[6] / 20.0
                      + 0.08 * o[7] + 0.004 * o[2] + 0.02 * o[0];
                } else {
                    v = 1e6 + (o[1] - lim) * 1e6 + o[4] / 1e9;
                }
                if (v < bestV - 1e-12) { bestV = v; best = (int)i; }
            }
            addIdx(best);
        }
    }
    // Per-objective extremes.
    for (int k = 0; k < 10 && (int)chosenIdx.size() < cap; ++k) {
        int best = 0; double bestV = 1e300;
        for (size_t i = 0; i < states.size(); ++i) if (states[i].obj[(size_t)k] < bestV) { bestV = states[i].obj[(size_t)k]; best = (int)i; }
        addIdx(best);
    }
    while ((int)chosenIdx.size() < cap) {
        int best = -1; double bestD = -1.0;
        for (size_t i = 0; i < states.size(); ++i) {
            if (std::find(chosenIdx.begin(), chosenIdx.end(), (int)i) != chosenIdx.end()) continue;
            double minD = 1e300;
            for (int ci : chosenIdx) minD = std::min(minD, normDist(states[i], states[(size_t)ci]));
            if (minD > bestD + 1e-12) { bestD = minD; best = (int)i; }
        }
        if (best < 0) break;
        addIdx(best);
    }
    std::vector<MOState> kept;
    kept.reserve(chosenIdx.size());
    for (int idx : chosenIdx) kept.push_back(states[(size_t)idx]);
    // Keep deterministic order.
    std::sort(kept.begin(), kept.end(), [](const MOState& a, const MOState& b) {
        for (int k = 0; k < 10; ++k) if (a.obj[(size_t)k] != b.obj[(size_t)k]) return a.obj[(size_t)k] < b.obj[(size_t)k];
        return a.modelIdx < b.modelIdx;
    });
    states.swap(kept);
}

static MOState combineChildStates(const MOState& a, const MOState& b) {
    MOState r;
    r.regionCount = a.regionCount + b.regionCount;
    double rms = std::sqrt(((double)a.regionCount * a.obj[0] * a.obj[0] + (double)b.regionCount * b.obj[0] * b.obj[0]) / (double)std::max(1, r.regionCount));
    r.obj[0] = rms;
    r.obj[1] = std::max(a.obj[1], b.obj[1]);
    r.obj[2] = ((double)a.regionCount * a.obj[2] + (double)b.regionCount * b.obj[2]) / (double)std::max(1, r.regionCount);
    r.obj[3] = std::max(a.obj[3], b.obj[3]);
    for (int k = 4; k < 10; ++k) r.obj[(size_t)k] = a.obj[(size_t)k] + b.obj[(size_t)k];
    r.dictMask = a.dictMask | b.dictMask;
    return r;
}

static double v2ConfigScore(const std::array<double, 10>& o, const CompressionConfig& cfg) {
    double E = o[0] + 0.9 * o[1] + 0.15 * o[2] / 90.0 + 0.35 * o[3] + 0.20 * o[7];
    return cfg.adaptiveWeightError * E
         + cfg.adaptiveWeightStorage * (o[4] / 65536.0)
         + cfg.adaptiveWeightMemory * (o[5] / 65536.0)
         + cfg.adaptiveWeightEval * (o[6] / 20.0)
         + cfg.adaptiveWeightBoundary * o[7];
}

static bool solveSingleParetoDP(const std::vector<NodeBuild>& nodes, int idx, const CompressionConfig& cfg,
                                bool useFrontier, std::vector<MOState>& chosenStates,
                                std::vector<int>& dpModel, std::vector<uint8_t>& dpSplit) {
    const NodeBuild& nd = nodes[(size_t)idx];
    std::vector<int> candidateIds;
    for (int i = 0; i < (int)nd.candidates.size(); ++i) {
        if (!nd.candidates[(size_t)i].valid || !nd.candidates[(size_t)i].hardValid) continue;
        if (useFrontier && !nd.candidates[(size_t)i].paretoRetained) continue;
        candidateIds.push_back(i);
    }
    if (candidateIds.empty()) {
        for (int i = 0; i < (int)nd.candidates.size(); ++i)
            if (nd.candidates[(size_t)i].valid) candidateIds.push_back(i);
    }
    MOState leaf;
    bool haveLeaf = false;
    for (int ci : candidateIds) {
        const AdaptiveModel& m = nd.candidates[(size_t)ci];
        MOState st;
        for (int k = 0; k < 10; ++k) st.obj[(size_t)k] = m.objectives[(size_t)k];
        st.modelIdx = ci; st.split = false; st.regionCount = 1;
        if (m.codec == AdaptiveSymbol && m.symIndex >= 0 && m.symIndex < 64) st.dictMask = 1ull << m.symIndex;
        if (!haveLeaf || v2ConfigScore(st.obj, cfg) < v2ConfigScore(leaf.obj, cfg) - 1e-12) { leaf = st; haveLeaf = true; }
    }
    MOState chosen = leaf;
    bool useSplit = false;
    if (nd.expanded) {
        MOState children;
        bool firstChild = true;
        for (int o = 0; o < 8; ++o) {
            int cidx = nd.firstChild + o;
            if (!solveSingleParetoDP(nodes, cidx, cfg, useFrontier, chosenStates, dpModel, dpSplit)) return false;
            int cstate = chosenStates[(size_t)cidx].modelIdx;
            (void)cstate;
            // Re-read child's selected state score; chosenStates stores the selected MOState per node.
            MOState cs = chosenStates[(size_t)cidx];
            if (firstChild) { children = cs; children.childStates.fill(-1); firstChild = false; }
            else children = combineChildStates(children, cs);
        }
        double bestSplitScore = 1e300;
        MOState bestSplit;
        bool haveSplit = false;
        for (int ci : candidateIds) {
            const AdaptiveModel& cm = nd.candidates[(size_t)ci];
            MOState st = children;
            st.obj[4] += cm.objectives[4];
            st.obj[5] += cm.objectives[5];
            st.obj[6] += cm.objectives[6];
            st.obj[8] += cm.objectives[8];
            st.obj[9] += cm.objectives[9];
            st.obj[7] = std::max(st.obj[7], cm.objectives[7]);
            st.obj[3] = std::max(st.obj[3], cm.objectives[3]);
            st.modelIdx = ci; st.split = true;
            if (cm.codec == AdaptiveSymbol && cm.symIndex >= 0 && cm.symIndex < 64) st.dictMask |= (1ull << cm.symIndex);
            double score = v2ConfigScore(st.obj, cfg);
            if (!haveSplit || score < bestSplitScore - 1e-12) { bestSplitScore = score; bestSplit = st; haveSplit = true; }
        }
        double leafScore = haveLeaf ? v2ConfigScore(leaf.obj, cfg) : 1e300;
        double errTarget = std::max((double)cfg.adaptiveErrorTarget, 1e-6) * 1.02;
        bool leafOver = !haveLeaf || leaf.obj[1] > errTarget;
        bool splitImproves = haveSplit && bestSplit.obj[1] < leaf.obj[1] * 0.985 + 1e-9;
        bool forceRootSplit = (idx == 0 && cfg.adaptiveLods > 1 && haveSplit);
        bool forceQuality = cfg.adaptiveGlobalOptimization && leafOver && splitImproves && haveSplit;
        bool forceDisabled = !cfg.adaptiveGlobalOptimization && haveSplit;
        if (haveSplit && (bestSplitScore < leafScore + 1e-12 || forceRootSplit || forceQuality || forceDisabled)) {
            chosen = bestSplit; useSplit = true;
        }
    }
    dpModel[(size_t)idx] = chosen.modelIdx;
    dpSplit[(size_t)idx] = useSplit ? 1 : 0;
    chosenStates[(size_t)idx] = chosen;
    return true;
}

static bool solveGlobalParetoDP(const std::vector<NodeBuild>& nodes, const CompressionConfig& cfg,
                                int beamWidth, int frontierCap, int dictEntryBytes,
                                std::vector<MOState>& rootFrontier, std::vector<int>& dpModel,
                                std::vector<uint8_t>& dpSplit, int& totalStates, int& rootSplits, int& rootLeaves) {
    int N = (int)nodes.size();
    beamWidth = std::clamp(beamWidth, 1, 64);
    frontierCap = std::clamp(frontierCap, 1, 64);
    std::vector<std::vector<MOState>> frontiers((size_t)N);
    totalStates = 0;
    std::vector<int> localIds;
    for (int idx = N - 1; idx >= 0; --idx) {
        const NodeBuild& nd = nodes[(size_t)idx];
        localIds.clear();
        for (int i = 0; i < (int)nd.candidates.size(); ++i) {
            const AdaptiveModel& m = nd.candidates[(size_t)i];
            if (!m.valid || !m.hardValid) continue;
            if (m.paretoRetained) localIds.push_back(i);
        }
        if (localIds.empty()) {
            for (int i = 0; i < (int)nd.candidates.size(); ++i) {
                const AdaptiveModel& m = nd.candidates[(size_t)i];
                if (m.valid && m.hardValid) localIds.push_back(i);
            }
        }
        if (localIds.empty()) return false;
        std::vector<MOState> states;
        for (int ci : localIds) {
            const AdaptiveModel& m = nd.candidates[(size_t)ci];
            MOState st;
            for (int k = 0; k < 10; ++k) st.obj[(size_t)k] = m.objectives[(size_t)k];
            st.modelIdx = ci;
            st.split = false;
            st.regionCount = 1;
            if (m.codec == AdaptiveSymbol && m.symIndex >= 0 && m.symIndex < 64) st.dictMask = 1ull << m.symIndex;
            states.push_back(st);
        }
        if (nd.expanded && nd.firstChild >= 0) {
            std::vector<MOState> partial;
            for (int o = 0; o < 8; ++o) {
                int cidx = nd.firstChild + o;
                if (cidx < 0 || cidx >= N || frontiers[(size_t)cidx].empty()) { partial.clear(); break; }
                std::vector<MOState> next;
                const auto& cf = frontiers[(size_t)cidx];
                if (o == 0) {
                    for (int ci = 0; ci < (int)cf.size(); ++ci) {
                        MOState st = cf[(size_t)ci];
                        st.childStates.fill(-1);
                        st.childStates[0] = ci;
                        st.modelIdx = -1;
                        st.split = true;
                        next.push_back(st);
                    }
                } else {
                    for (const auto& p : partial) {
                        for (int ci = 0; ci < (int)cf.size(); ++ci) {
                            MOState st = combineChildStates(p, cf[(size_t)ci]);
                            st.childStates = p.childStates;
                            st.childStates[(size_t)o] = ci;
                            st.modelIdx = -1;
                            st.split = true;
                            next.push_back(st);
                        }
                    }
                }
                pruneStates(next, beamWidth, cfg.adaptiveErrorTarget * 1.5);
                partial.swap(next);
                if (partial.empty()) break;
            }
            // Combine optimized children with every local internal model choice;
            // internal choices are not locked before descendants are optimized.
            for (const auto& p : partial) {
                for (int ci : localIds) {
                    const AdaptiveModel& cm = nd.candidates[(size_t)ci];
                    MOState st = p;
                    st.obj[4] += cm.objectives[4];
                    st.obj[5] += cm.objectives[5];
                    st.obj[6] += cm.objectives[6];
                    st.obj[8] += cm.objectives[8];
                    st.obj[9] += cm.objectives[9];
                    st.obj[7] = std::max(st.obj[7], cm.objectives[7]);
                    st.obj[3] = std::max(st.obj[3], cm.objectives[3]);
                    st.modelIdx = ci;
                    st.split = true;
                    if (cm.codec == AdaptiveSymbol && cm.symIndex >= 0 && cm.symIndex < 64) st.dictMask |= (1ull << cm.symIndex);
                    states.push_back(st);
                }
            }
        }
        pruneStates(states, frontierCap, cfg.adaptiveErrorTarget * 1.5);
        totalStates += (int)states.size();
        frontiers[(size_t)idx] = std::move(states);
    }
    if (frontiers[0].empty()) return false;
    // Add exact shared dictionary storage at the root and expose the complete
    // root Pareto frontier (with root dictionary accounting) for selection.
    rootFrontier = frontiers[0];
    for (auto& st : rootFrontier) {
        int usedEntries = __builtin_popcountll(st.dictMask);
        st.obj[4] += (double)usedEntries * (double)dictEntryBytes;
        st.obj[5] += (double)usedEntries * (double)dictEntryBytes;
        st.obj[6] += (double)usedEntries * 0.5; // dictionary lookup/load term (ns)
    }
    // Deterministic root selection policy among retained Pareto states.
    // First restrict to near-best-error states relative to the refinement
    // target, then apply the requested preference / normalized knee selection.
    std::vector<int> eligible;
    double minErr = 1e300;
    for (const auto& st : rootFrontier) minErr = std::min(minErr, st.obj[1]);
    double limit = std::max((double)cfg.adaptiveErrorTarget * 1.5, minErr * 1.08) + 1e-6;
    for (int i = 0; i < (int)rootFrontier.size(); ++i)
        if (rootFrontier[(size_t)i].obj[1] <= limit) eligible.push_back(i);
    if (eligible.empty()) {
        double bestE = 1e300;
        for (int i = 0; i < (int)rootFrontier.size(); ++i) bestE = std::min(bestE, rootFrontier[(size_t)i].obj[1]);
        for (int i = 0; i < (int)rootFrontier.size(); ++i)
            if (rootFrontier[(size_t)i].obj[1] <= bestE * 1.10 + 1e-9) eligible.push_back(i);
    }
    if (eligible.empty()) eligible.push_back(0);
    int bestIdx = eligible[0];
    std::string pol = cfg.adaptiveParetoSelection;
    if (pol == "accuracy") {
        double bv = 1e300;
        for (int i : eligible) if (rootFrontier[(size_t)i].obj[1] < bv - 1e-12) { bv = rootFrontier[(size_t)i].obj[1]; bestIdx = i; }
    } else if (pol == "size") {
        double bv = 1e300;
        for (int i : eligible) if (rootFrontier[(size_t)i].obj[4] < bv - 1e-12) { bv = rootFrontier[(size_t)i].obj[4]; bestIdx = i; }
    } else if (pol == "speed") {
        double bv = 1e300;
        for (int i : eligible) if (rootFrontier[(size_t)i].obj[6] < bv - 1e-12) { bv = rootFrontier[(size_t)i].obj[6]; bestIdx = i; }
    } else if (pol == "memory") {
        double bv = 1e300;
        for (int i : eligible) if (rootFrontier[(size_t)i].obj[5] < bv - 1e-12) { bv = rootFrontier[(size_t)i].obj[5]; bestIdx = i; }
    } else {
        // Normalize objectives across the eligible root frontier and select the
        // knee closest to the ideal vector (weighted L2, not a single raw sum).
        double lo[10], hi[10];
        for (int k = 0; k < 10; ++k) { lo[k] = 1e300; hi[k] = -1e300; }
        for (int i : eligible) for (int k = 0; k < 10; ++k) { lo[k] = std::min(lo[k], rootFrontier[(size_t)i].obj[(size_t)k]); hi[k] = std::max(hi[k], rootFrontier[(size_t)i].obj[(size_t)k]); }
        double bestScore = 1e300;
        for (int i : eligible) {
            double s = 0.0;
            for (int k = 0; k < 10; ++k) {
                double span = hi[k] - lo[k];
                double x = span > 1e-12 ? (rootFrontier[(size_t)i].obj[(size_t)k] - lo[k]) / span : 0.0;
                double w = 1.0;
                if (k == 0 || k == 1) w = cfg.adaptiveWeightError * 0.12;
                else if (k == 2) w = 0.35;
                else if (k == 3) w = 0.5;
                else if (k == 4) w = cfg.adaptiveWeightStorage * 1.3;
                else if (k == 5) w = cfg.adaptiveWeightMemory * 1.5;
                else if (k == 6) w = cfg.adaptiveWeightEval * 1.5;
                else if (k == 7) w = cfg.adaptiveWeightBoundary * 0.5;
                else if (k == 9) w = 0.1;
                s += w * x * x;
            }
            if (s < bestScore - 1e-12) { bestScore = s; bestIdx = i; }
        }
    }
    dpModel.assign((size_t)N, -1);
    dpSplit.assign((size_t)N, 0);
    rootSplits = 0; rootLeaves = 0;
    std::function<void(int, int)> walk = [&](int idx, int stateIdx) {
        if (idx < 0 || idx >= N || stateIdx < 0 || stateIdx >= (int)frontiers[(size_t)idx].size()) return;
        const MOState& st = frontiers[(size_t)idx][(size_t)stateIdx];
        dpModel[(size_t)idx] = st.modelIdx;
        dpSplit[(size_t)idx] = st.split ? 1 : 0;
        if (st.split) {
            dpSplit[(size_t)idx] = 1;
            int fc = nodes[(size_t)idx].firstChild;
            for (int o = 0; o < 8; ++o) walk(fc + o, st.childStates[(size_t)o]);
        } else {
            if (idx == 0) rootLeaves = 1;
        }
    };
    walk(0, bestIdx);
    // Count selected leaves/splits over the chosen subtree.
    std::function<void(int)> countWalk = [&](int idx) {
        if (idx < 0 || idx >= N) return;
        if (dpSplit[(size_t)idx]) {
            rootSplits++;
            for (int o = 0; o < 8; ++o) countWalk(nodes[(size_t)idx].firstChild + o);
        } else {
            rootLeaves++;
        }
    };
    countWalk(0);
    return true;
}

static bool buildAdaptiveV2(CodecContext& ctx, CodecBuildOutput& out, std::string* err) {
    if (!ctx.grid || !ctx.cfg) { if (err) *err = "adaptive codec missing context"; return false; }
    const CompressionConfig& cfg = *ctx.cfg;
    AdaptiveModeFlags mf = parseAdaptiveModeFlags(cfg.adaptiveMode, cfg.adaptiveVersion);
    CertProfile certProfile = certProfileForConfig(cfg.certificationProfile, cfg.certificationErrorTarget,
                                                    cfg.certificationMaxUnresolved,
                                                    cfg.certificationRequireError,
                                                    cfg.certificationRequireRegularity,
                                                    cfg.certificationRequireSign,
                                                    cfg.certificationRequireBoundary,
                                                    cfg.certificationRequireTopology,
                                                    cfg.certificationRejectQuantization);
    int certRejectedCandidates = 0, certAcceptedCandidates = 0;
    double tStart = nowSeconds();
    double tFitStart = tStart;

    BuildContext bc;
    bc.cc = &ctx; bc.cfg = &cfg; bc.expr = ctx.expression; bc.qbits = cfg.adaptiveQuantBits;
    bc.modeFlags = mf;
    computeReferenceLipschitz(ctx, bc.Lref);

    AdaptiveCalibration calib;
    bool calibLoaded = false;
    if (cfg.adaptiveCalibrationEnabled && !cfg.adaptiveCalibrationPath.empty()) {
        std::string cerr;
        if (loadAdaptiveCalibration(cfg.adaptiveCalibrationPath, calib, &cerr)) {
            calibLoaded = true;
        } else {
            calib = builtinPortableCalibration();
            calib.usedFallback = true;
            calib.error = cerr;
            if (!mf.calibratedCosts) calibLoaded = false;
        }
    } else {
        calib = builtinPortableCalibration();
        calib.usedFallback = true;
        calib.source = cfg.adaptiveCalibrationEnabled ? "builtin-portable-fallback" : "disabled-portable-fallback";
    }
    if (!calib.valid) calib = builtinPortableCalibration();
    bc.calib = &calib;
    if (calib.usedFallback) {
        out.log.push_back(fmt("Adaptive 2.0 calibration fallback: %s (%s)", calib.source.c_str(), calib.error.empty() ? "disabled or missing file" : calib.error.c_str()));
    }

    AdaptiveDictionary dict;
    int patchCount = 0;
    if (cfg.adaptiveDictionarySize > 0 && adaptiveCodecEnabled(cfg, AdaptiveSymbol)) {
        trainAdaptiveDictionary(ctx, cfg.adaptiveDictionarySize, dict, patchCount);
    }
    bc.dict = &dict;
    uint32_t codecMask = parseAdaptiveCodecMask(cfg.adaptiveCodecs, nullptr);
    float dictTotalBytes = (float)dict.D * 128.0f;

    std::vector<NodeBuild> nodes;
    nodes.reserve(std::min(cfg.adaptiveMaxNodes + 8, 4096));
    bc.nodes = &nodes;
    float rootHalf = (ctx.gridMax.x - ctx.gridMin.x) * 0.5f;
    Vec3 rootCenter = (ctx.gridMin + ctx.gridMax) * 0.5f;
    int maxDepth = std::clamp(cfg.adaptiveMaxDepth, 0, 8);
    int candidateBudget = std::max(1, cfg.adaptiveCandidateBudget);
    int candidateEvals = 0;
    int portfolioEvaluated = 0;
    bool budgetStopped = false, timeStopped = false, memoryBudgetStopped = false;
    uint64_t estimatedRuntimeBytes = 0;
    int maxLodsRequested = std::clamp(cfg.adaptiveLods, 1, kMaxLods);
    float stopThreshold = std::max(cfg.adaptiveErrorTarget, 0.0005f);
    uint64_t localFrontierTotal = 0;

    struct V2PlanItem {
        int kind = 9;        // 0 analytical,1 hybrid,2 recursive,3 predictive,4 block,5 bc4,6 lifting,7 symbol,8 tt,9 direct
        int codec = AdaptiveDirectFallback;
        int parentPred = 0;  // for recursive/xdf cell candidates
        int termLimit = 10;
        float priority = 0.0f;
        int family = 9;
        std::string name;
    };

    auto buildPlan = [&](int idx, const NodeBuild& nd) {
        std::vector<V2PlanItem> pool;
        auto add = [&](int kind, int codec, int parentPred, int termLimit, float prio, const std::string& nm) {
            if ((codecMask & (1u << codec)) == 0u) return;
            if (codec == AdaptiveSymbol && (dict.D <= 0 || !bc.dict)) return;
            if (codec == AdaptiveAnalytical && (!bc.expr || bc.expr->empty())) return;
            V2PlanItem it; it.kind = kind; it.codec = codec; it.parentPred = parentPred; it.termLimit = termLimit;
            it.priority = prio; it.family = kind; it.name = nm;
            pool.push_back(it);
        };
        if (!mf.localPareto) {
            // Ablation B: same base candidate set as legacy adaptive, only the
            // calibrated cost/objective layer changes.
            add(0, AdaptiveAnalytical, 0, 0, 1.0f, "analytical");
            add(1, AdaptiveHybrid, 0, 10, 1.0f, "hybrid_quadratic");
            { int pp = (idx == 0 || nd.parent < 0) ? 0 : 1; add(2, AdaptiveRecursive, pp, 10, 1.0f, pp ? "xdf_cell_quadratic" : "recursive_quadratic"); }
            add(3, AdaptivePredictive, 0, 16, 1.0f, "predictive");
            add(4, AdaptiveBlockTransform, 0, 10, 1.0f, "block_transform");
            add(5, AdaptiveGpuTexture, 0, 8, 1.0f, "gpu_texture");
            add(6, AdaptiveLiftingWavelet, 0, 10, 1.0f, "lifting_wavelet");
            add(7, AdaptiveSymbol, 0, 10, 1.0f, "symbol");
            add(8, AdaptiveTensorTrain, 0, 16, 1.0f, "tensor_train");
            add(9, AdaptiveDirectFallback, 0, 8, 1.0f, "direct_fallback");
            int lim = std::max(1, std::min(cfg.adaptiveMaxCandidates, (int)pool.size()));
            if ((int)pool.size() > lim) pool.resize((size_t)lim);
            return pool;
        }
        const RegionalFeatures& rf = nd.features;
        float acc = zeroClamp01(0.55 * rf.surfaceProximity + 0.35 * rf.complexity + 0.30 * rf.thinFeature + 0.15 * rf.topologyRisk);
        float cheap = 1.0f - acc;
        float ctxBonus = (cfg.adaptiveSearchStrategy == 1) ? (0.12f * rf.difficulty + 0.08f * rf.topologyRisk) : 0.0f;
        float multiFid = (cfg.adaptiveSearchStrategy == 2) ? 1.0f : 0.0f;
        add(0, AdaptiveAnalytical, 0, 0, 0.32f + 0.24f * cheap, "analytical");
        add(1, AdaptiveHybrid, 0, 10, 0.72f + 0.45f * acc + ctxBonus, "hybrid_quadratic");
        add(1, AdaptiveHybrid, 0, 4, 0.55f + 0.22f * cheap, "hybrid_linear");
        add(2, AdaptiveRecursive, 1, 10, 0.84f + 0.56f * acc + ctxBonus, "xdf_cell_quadratic");
        add(2, AdaptiveRecursive, 1, 4, 0.64f + 0.28f * cheap, "xdf_cell_linear");
        add(2, AdaptiveRecursive, 1, 1, 0.42f + 0.52f * cheap * cheap, "xdf_cell_constant");
        add(2, AdaptiveRecursive, 0, 10, 0.54f + 0.35f * acc, "recursive_quadratic");
        add(2, AdaptiveRecursive, 0, 4, 0.38f + 0.40f * cheap, "recursive_linear");
        add(3, AdaptivePredictive, 0, 16, 0.44f + 0.24f * acc + 0.12f * cheap - 0.10f * multiFid * acc, "predictive");
        add(4, AdaptiveBlockTransform, 0, 10, 0.48f + 0.34f * acc + (rf.repetition > 0.5f ? 0.08f : 0.0f), "block_transform");
        add(5, AdaptiveGpuTexture, 0, 8, 0.52f + 0.16f * acc + 0.10f * rf.thinFeature, "gpu_texture");
        add(6, AdaptiveLiftingWavelet, 0, 10, 0.44f + 0.24f * acc, "lifting_wavelet");
        add(7, AdaptiveSymbol, 0, 10, 0.46f + 0.24f * acc + 0.45f * rf.repetition - 0.12f * multiFid * cheap, "symbol");
        add(8, AdaptiveTensorTrain, 0, 16, 0.43f + 0.38f * acc * (0.5f + rf.complexity) - 0.10f * multiFid * cheap, "tensor_train");
        add(9, AdaptiveDirectFallback, 0, 8, 0.30f + 0.24f * cheap + 0.18f * rf.thinFeature + 0.12f * rf.topologyRisk, "direct_fallback");
        int lim = std::max(1, cfg.adaptivePortfolioLimit);
        std::vector<V2PlanItem> chosen;
        std::vector<uint8_t> familyChosen(10, 0);
        // First guarantee one feature-selected representative per enabled family.
        std::vector<V2PlanItem> sorted = pool;
        std::sort(sorted.begin(), sorted.end(), [](const V2PlanItem& a, const V2PlanItem& b) {
            if (a.priority != b.priority) return a.priority > b.priority;
            if (a.family != b.family) return a.family < b.family;
            if (a.termLimit != b.termLimit) return a.termLimit > b.termLimit;
            return a.name < b.name;
        });
        for (const auto& it : sorted) {
            if ((int)chosen.size() >= lim) break;
            if (!familyChosen[(size_t)it.family]) { chosen.push_back(it); familyChosen[(size_t)it.family] = 1; }
        }
        // Fill remaining bounded slots with top feature-prioritized variants.
        for (const auto& it : sorted) {
            if ((int)chosen.size() >= lim) break;
            bool dup = false;
            for (const auto& c : chosen) if (c.name == it.name && c.parentPred == it.parentPred && c.termLimit == it.termLimit) { dup = true; break; }
            if (!dup) chosen.push_back(it);
        }
        return chosen;
    };

    auto evaluateAdaptiveCertificate = [&](const AdaptiveModel& m, const NodeBuild& nd,
                                           bool finalRegion, float finalCert, float finalEmp,
                                           float fieldMin, float fieldMax, uint32_t regionFlags,
                                           CertRecord& rec) -> bool {
        RegionCertEvidence ev;
        ev.hasEmpiricalEvidence = std::isfinite(finalEmp);
        ev.hasErrorCertificate = std::isfinite(finalCert) && finalCert + 1e-5f >= finalEmp;
        ev.hasSignCertificate = (regionFlags & AdaptiveFlagCertifiedClass) != 0;
        ev.hasRegularityCertificate = std::isfinite(m.localLip) && m.localLip >= 0.0f;
        ev.hasBoundaryCertificate = false; // sampled boundary gradients are not a mathematical proof
        ev.hasConditionalTopologyCertificate =
            (regionFlags & AdaptiveFlagCertifiedError) != 0 &&
            (regionFlags & AdaptiveFlagTopologySafe) != 0 && m.signMismatchCount == 0 &&
            m.topologyRisk <= certProfile.maxTopologyRisk;
        ev.hasTopologyCertificate = false; // production adaptive cannot prove global isotopy
        ev.quantizationSafe = std::isfinite(m.quantizationRisk) &&
                              m.quantizationRisk <= std::max(certProfile.maxQuantizationRisk, 1e6) &&
                              (!certProfile.rejectQuantizationUnsafe ||
                               m.quantizationRisk <= certProfile.maxQuantizationRisk ||
                               finalEmp <= (float)std::max(1e-12, (double)certProfile.customErrorTarget) * 2.0f);
        ev.finite = std::isfinite(finalEmp) && std::isfinite(finalCert);
        ev.empiricalError = finalEmp;
        ev.certifiedError = finalCert;
        ev.quantizationError = std::max(0.0, (double)nd.half * (double)m.quantizationRisk);
        ev.localLip = std::max(0.0, (double)m.localLip);
        ev.gradientError = 0.0;
        ev.fieldMin = fieldMin;
        ev.fieldMax = fieldMax;
        ev.halfExtent = nd.half;
        ev.targetError = std::max(cfg.adaptiveErrorTarget, 0.0005f);
        ev.topologyRisk = m.topologyRisk;
        ev.signMismatchCount = m.signMismatchCount;
        ev.method = ev.hasErrorCertificate ? CertMethod::LipschitzCovering : CertMethod::Empirical;
        int qb = cfg.adaptiveQuantBits;
        ev.precision = qb == 32 ? CertQuantFormat::Fp32 : (qb == 8 ? CertQuantFormat::Int8 : CertQuantFormat::Int16);
        (void)finalRegion;
        return certClassifyRegion(ev, certProfile, rec);
    };
    double certStopTarget = certProfile.customErrorTarget >= 0.0 ? certProfile.customErrorTarget
                          : std::max(cfg.adaptiveErrorTarget, 0.0005f) * certProfile.errorTargetScale;

    auto fitNodeV2 = [&](int idx) -> bool {
        NodeBuild& nd = nodes[(size_t)idx];
        prepareNodeSamples(ctx, cfg, nd.center, nd.half, nd);
        nd.features = computeRegionalFeatures(bc, idx, nodes, nd);
        float pts[64][3];
        for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int i = lcIndex(x, y, z);
            Vec3 p = nd.center + Vec3{uCoord(x), uCoord(y), uCoord(z)} * nd.half;
            pts[i][0] = p.x; pts[i][1] = p.y; pts[i][2] = p.z;
        }
        auto plan = buildPlan(idx, nd);
        std::vector<AdaptiveModel> models;
        for (const auto& item : plan) {
            if (candidateEvals >= candidateBudget) { budgetStopped = true; break; }
            if ((double)(nowSeconds() - tStart) > (double)cfg.adaptiveTimeSec) { timeStopped = true; break; }
            candidateEvals++;
            portfolioEvaluated++;
            double t0 = nowSeconds();
            AdaptiveModel m;
            bool ok = false;
            switch (item.kind) {
                case 0: ok = fitAnalyticalModel(bc, nd, pts, m); break;
                case 1: if (bc.expr && !bc.expr->empty()) ok = makePolyCandidate(bc, nd, AdaptiveHybrid, false, nullptr, m, item.termLimit); break;
                case 2: {
                    if (item.parentPred && idx != 0 && nd.parent >= 0) {
                        float parentWorld[64];
                        for (int i = 0; i < 64; ++i) parentWorld[i] = evalNodePathCpu(nodes, nd.parent, Vec3{pts[i][0], pts[i][1], pts[i][2]}, bc, 2);
                        ok = makePolyCandidate(bc, nd, AdaptiveRecursive, true, parentWorld, m, item.termLimit);
                    } else {
                        ok = makePolyCandidate(bc, nd, AdaptiveRecursive, false, nullptr, m, item.termLimit);
                    }
                    break;
                }
                case 3: ok = makePredictiveCandidate(bc, nd, m); if (ok) { m.variantName = "predictive"; m.variantId = 400; m.activeTerms = 16; } break;
                case 4: ok = makeBlockTransformCandidate(bc, nd, m); if (ok) { m.variantName = "block_transform_K" + std::to_string(m.coeffCount); m.variantId = 500 + m.coeffCount; m.activeTerms = m.coeffCount; } break;
                case 5: ok = makeBC4Candidate(bc, nd, m); if (ok) { m.variantName = "gpu_texture_bc4"; m.variantId = 600; m.activeTerms = 8; } break;
                case 6: ok = makeLiftingCandidate(bc, nd, m); if (ok) { m.variantName = "lifting_wavelet_K" + std::to_string(m.coeffCount); m.variantId = 700 + m.coeffCount; m.activeTerms = m.coeffCount; } break;
                case 7: ok = makeSymbolCandidate(bc, nd, m); if (ok) { m.variantName = "symbol"; m.variantId = 800; m.activeTerms = std::max(1, m.coeffCount); } break;
                case 8: ok = makeTTCandidate(bc, nd, m); if (ok) { m.variantName = "tensor_train_r" + std::to_string(m.r1) + "_" + std::to_string(m.r2); m.variantId = 900 + m.r1 * 10 + m.r2; m.activeTerms = m.coeffCount; } break;
                default: ok = makeDirectCandidate(bc, nd, m); if (ok) { m.variantName = "direct_fallback"; m.variantId = 1000; m.activeTerms = 8; } break;
            }
            double buildMs = (nowSeconds() - t0) * 1000.0;
            if (ok && m.valid) {
                finalizeV2Candidate(bc, nd, m, buildMs, nd.features);
                if (m.variantName.empty()) m.variantName = item.name;
                CertRecord rec;
                bool accepted = evaluateAdaptiveCertificate(m, nd, false, m.certBound, m.empMax,
                                                            nd.minWorld, nd.maxWorld, m.flags, rec);
                if (!certProfile.empiricalOnly && !accepted) {
                    certRejectedCandidates++;
                    continue;
                }
                if (accepted) certAcceptedCandidates++;
                m.certStatus = rec.status;
                m.certQuantError = rec.quantEps;
                models.push_back(std::move(m));
            }
        }
        if (models.empty()) {
            AdaptiveModel m;
            double t0 = nowSeconds();
            if (makeDirectCandidate(bc, nd, m)) {
                m.variantName = "direct_fallback";
                finalizeV2Candidate(bc, nd, m, (nowSeconds() - t0) * 1000.0, nd.features);
                CertRecord rec;
                bool accepted = evaluateAdaptiveCertificate(m, nd, false, m.certBound, m.empMax,
                                                            nd.minWorld, nd.maxWorld, m.flags, rec);
                // Preserve the safe fallback asset, but mark it rejected/unresolved
                // when a strict profile could not certify it (never silently accepted).
                m.certStatus = accepted ? rec.status : (uint8_t)CertStatus::Rejected;
                m.certQuantError = rec.quantEps;
                models.push_back(std::move(m));
            }
        }
        if (models.empty()) { if (err) *err = "adaptive 2.0 failed to fit any candidate"; return false; }
        nd.candidates = std::move(models);
        int frontier = computeLocalParetoV2(nd);
        int candCount = (int)nd.candidates.size();
        for (auto& mm : nd.candidates) mm.candidateCount = candCount;
        localFrontierTotal += (uint64_t)std::max(0, frontier);
        int bestIdx = 0;
        double bestObj = 1e300;
        for (int i = 0; i < candCount; ++i) {
            const AdaptiveModel& m = nd.candidates[(size_t)i];
            if (!m.valid || !m.hardValid) continue;
            double sc = v2ConfigScore(m.objectives, cfg);
            if (sc < bestObj - 1e-15) { bestObj = sc; bestIdx = i; }
        }
        nd.bestIdx = bestIdx;
        estimatedRuntimeBytes += 64ull + nd.candidates[(size_t)bestIdx].payloadRuntimeBytes;
        if (cfg.adaptiveMemoryBudgetBytes > 0 && estimatedRuntimeBytes > (uint64_t)cfg.adaptiveMemoryBudgetBytes) {
            memoryBudgetStopped = true;
            nd.budgetLimited = true;
        }
        return true;
    };

    {
        NodeBuild root;
        root.center = rootCenter; root.half = rootHalf; root.depth = 0; root.parent = -1;
        nodes.push_back(std::move(root));
    }
    bool nodeFitFailed = false;
    std::function<void(int)> buildNodeSafe = [&](int idx) {
        if (!fitNodeV2(idx)) { nodeFitFailed = true; return; }
        NodeBuild& nd = nodes[(size_t)idx];
        // Cost-aware refinement: require an affordable compact candidate (not an
        // expensive lifting/block/symbol option) to satisfy the profile target
        // before stopping subdivision; otherwise global selection is forced onto
        // expensive models to meet the refinement target.
        float refErr = 1e30f;
        for (const auto& m : nd.candidates) {
            if (!m.valid || !m.hardValid) continue;
            if (m.payloadDiskBytes <= 128) refErr = std::min(refErr, certProfile.empiricalOnly ? m.empMax : m.certBound);
        }
        if (refErr == 1e30f) {
            float minAll = 1e30f;
            for (const auto& m : nd.candidates) if (m.valid) minAll = std::min(minAll, certProfile.empiricalOnly ? m.empMax : m.certBound);
            refErr = minAll;
        }
        float refineTarget = certProfile.empiricalOnly ? stopThreshold : (float)std::max(certStopTarget, 1e-6);
        bool canExpand = nd.depth < maxDepth && ((int)nodes.size() + 8 <= cfg.adaptiveMaxNodes) && !budgetStopped && !timeStopped && !memoryBudgetStopped;
        bool wantExpand = refErr > refineTarget;
        if (nd.depth == 0 && maxLodsRequested > 1 && maxDepth > 0 && ((int)nodes.size() + 8 <= cfg.adaptiveMaxNodes) && !budgetStopped && !timeStopped)
            wantExpand = true;
        if (mf.localPareto && mf.safety && nd.features.topologyRisk > 0.30f && nd.depth < maxDepth && !budgetStopped && !timeStopped && !memoryBudgetStopped)
            wantExpand = true;
        if (!canExpand) {
            nd.leaf = true;
            if (nd.depth >= maxDepth) nd.depthLimited = true;
            if (refErr > stopThreshold && (int)nodes.size() + 8 > cfg.adaptiveMaxNodes) { nd.budgetLimited = true; budgetStopped = true; }
            if (memoryBudgetStopped) { nd.budgetLimited = true; budgetStopped = true; }
            return;
        }
        if (!wantExpand) { nd.leaf = true; return; }
        Vec3 center = nd.center; float half = nd.half; int depth = nd.depth;
        nd.expanded = true; nd.leaf = false;
        int first = (int)nodes.size();
        nodes.resize((size_t)first + 8);
        nodes[(size_t)idx].firstChild = first;
        for (int o = 0; o < 8; ++o) {
            NodeBuild& ch = nodes[(size_t)first + o];
            ch = NodeBuild();
            ch.center = Vec3{center.x + ((o & 1) ? half * 0.5f : -half * 0.5f),
                             center.y + ((o & 2) ? half * 0.5f : -half * 0.5f),
                             center.z + ((o & 4) ? half * 0.5f : -half * 0.5f)};
            ch.half = half * 0.5f; ch.parent = idx; ch.depth = depth + 1;
        }
        for (int o = 0; o < 8; ++o) {
            if (nodeFitFailed) return;
            if (budgetStopped || timeStopped || memoryBudgetStopped) {
                nodes[(size_t)first + o].leaf = true;
                nodes[(size_t)first + o].budgetLimited = true;
                fitNodeV2(first + o);
                continue;
            }
            buildNodeSafe(first + o);
        }
    };
    buildNodeSafe(0);
    if (nodeFitFailed) { if (err) *err = "adaptive 2.0 node model fitting failed"; return false; }
    if (nodes[0].bestIdx < 0) { if (err) *err = "adaptive 2.0 root fitting failed"; return false; }
    double tFitEnd = nowSeconds();

    std::vector<int> dpModel(nodes.size(), -1);
    std::vector<uint8_t> dpSplit(nodes.size(), 0);
    std::vector<MOState> rootFrontier;
    int globalStates = 0, globalSplits = 0, globalLeaves = 0;
    bool usedGlobalDP = false;
    if (mf.globalPareto && cfg.adaptiveGlobalOptimization) {
        if (solveGlobalParetoDP(nodes, cfg, cfg.adaptiveBeamWidth, cfg.adaptiveFrontierCap, 128,
                                rootFrontier, dpModel, dpSplit, globalStates, globalSplits, globalLeaves)) {
            usedGlobalDP = true;
        } else {
            rootFrontier.clear();
        }
    }
    if (!usedGlobalDP) {
        std::vector<MOState> chosenStates(nodes.size());
        if (!solveSingleParetoDP(nodes, 0, cfg, mf.localPareto, chosenStates, dpModel, dpSplit)) {
            if (err) *err = "adaptive 2.0 global/local optimization failed"; return false;
        }
        rootFrontier.push_back(chosenStates[0]);
        globalStates = (int)nodes.size();
    }

    // Flatten selected subtree.
    std::vector<FinalRegion> finalNodes;
    finalNodes.reserve(nodes.size());
    std::function<void(int, int, int)> fillSlot = [&](int oldIdx, int ni, int parentIdx) {
        const NodeBuild& ond = nodes[(size_t)oldIdx];
        int dm = dpModel[(size_t)oldIdx];
        if (dm < 0 || dm >= (int)ond.candidates.size()) dm = ond.bestIdx;
        bool sp = ond.expanded && dpSplit[(size_t)oldIdx];
        int ofc = ond.firstChild;
        {
            FinalRegion& nr = finalNodes[(size_t)ni];
            nr.center = ond.center; nr.half = ond.half; nr.depth = ond.depth; nr.parent = parentIdx;
            nr.minWorld = ond.minWorld; nr.maxWorld = ond.maxWorld;
            nr.model = ond.candidates[(size_t)dm];
            nr.leaf = !sp;
            nr.srcNode = oldIdx;
            if (sp) nr.decisionCode = AdaptiveDecisionSubdivided;
        }
        if (sp) {
            int nfc = (int)finalNodes.size();
            finalNodes.resize((size_t)nfc + 8);
            finalNodes[(size_t)ni].firstChild = nfc;
            finalNodes[(size_t)ni].leaf = false;
            for (int o = 0; o < 8; ++o) {
                finalNodes[(size_t)nfc + o] = FinalRegion();
                finalNodes[(size_t)nfc + o].parent = ni;
                fillSlot(ofc + o, nfc + o, ni);
            }
        }
    };
    finalNodes.emplace_back();
    fillSlot(0, 0, -1);
    int N = (int)finalNodes.size();
    int actualDepth = 0;
    for (const auto& fr : finalNodes) actualDepth = std::max(actualDepth, fr.depth);

    // Count selected leaves/splits for metadata.
    int selectedSplits = 0, selectedLeaves = 0;
    for (const auto& fr : finalNodes) { if (fr.leaf) selectedLeaves++; else selectedSplits++; }
    if (usedGlobalDP) { globalSplits = selectedSplits; globalLeaves = selectedLeaves; }

    // Prune, frequency-sort and remap the shared symbol dictionary.
    std::vector<int> oldUsage((size_t)std::max(0, dict.D), 0);
    for (const auto& fr : finalNodes) {
        if (fr.model.codec == AdaptiveSymbol && fr.model.symIndex >= 0 && fr.model.symIndex < dict.D)
            oldUsage[(size_t)fr.model.symIndex]++;
    }
    std::vector<int> keptIdx;
    for (int d = 0; d < dict.D; ++d) if (oldUsage[(size_t)d] > 0) keptIdx.push_back(d);
    std::stable_sort(keptIdx.begin(), keptIdx.end(), [&](int a, int b) {
        if (oldUsage[(size_t)a] != oldUsage[(size_t)b]) return oldUsage[(size_t)a] > oldUsage[(size_t)b];
        return a < b;
    });
    std::vector<int> remap((size_t)std::max(1, dict.D), -1);
    std::vector<std::array<float, 64>> newEntries;
    for (int d : keptIdx) { remap[(size_t)d] = (int)newEntries.size(); newEntries.push_back(dict.entries[(size_t)d]); }
    dict.D = (int)newEntries.size();
    dict.entries = std::move(newEntries);
    dict.trans.clear();
    std::vector<int> finalUsage((size_t)std::max(1, dict.D), 0);
    for (auto& fr : finalNodes) {
        if (fr.model.codec == AdaptiveSymbol) {
            int old = fr.model.symIndex;
            int nd = (old >= 0 && old < (int)remap.size()) ? remap[(size_t)old] : -1;
            if (nd >= 0) {
                fr.model.symIndex = nd;
                fr.model.descW3 = (uint32_t)nd | ((uint32_t)(fr.model.transformId & 0xFF) << 16);
                finalUsage[(size_t)nd]++;
            } else { fr.model.symIndex = -1; fr.model.descW3 = 0; }
        }
    }
    double dictBytesTotal = (double)dict.D * 128.0;

    // Safety bounds, classification and per-region metadata.
    uint32_t layoutFlags = 0x2u; // Morton/ordered hierarchy marker
    if (mf.grouping) layoutFlags |= 0x1u;
    if (mf.safety) layoutFlags |= 0x4u;
    if (mf.complete) layoutFlags |= 0x8u;
    if (mf.grouping) layoutFlags |= 0x10u;
    float maxBlendDerivative = 0.0f, maxCert = 0.0f, maxPredNs = 0.0f;
    double totalPredNs = 0.0;
    int c1Leaves = 0, gradSafeLeaves = 0, topoSafeLeaves = 0, quantSafeLeaves = 0, consFallbacks = 0;
    int certStatusCounts[9] = {0,0,0,0,0,0,0,0,0};
    int certUnresolvedRegions = 0, certCertifiedRegions = 0, certConditionalRegions = 0;
    double blendDelta = std::max((double)cfg.adaptiveBlendDelta, 1e-4);
    for (auto& fr : finalNodes) {
        AdaptiveModel& m = fr.model;
        float baseLip = std::max(m.localLip, 0.0f);
        float effLip = baseLip;
        if (mf.safety) {
            float blendDeriv = (float)(0.75 / blendDelta); // max d(smoothstep)/du in local coords
            maxBlendDerivative = std::max(maxBlendDerivative, blendDeriv);
            // Blending gradient bound: d(weight)/dp * approximation error. The
            // r_cov multiplication below cancels the cell half-extent factor.
            float blendLipForCert = m.empMax * blendDeriv / std::max(fr.half, 1e-8f);
            effLip = baseLip + blendLipForCert + 1e-5f;
        }
        // Keep the descriptor local Lipschitz value unmodified for sphere-tracing
        // step sizing; the blending-gradient term is part of the conservative
        // certified error bound below (not a looser stepping constant).
        m.localLip = baseLip;
        float quantWorldErr = fr.half * m.quantizationRisk;
        float cert = m.empMax + (bc.Lref + effLip) * (fr.half * 0.577350269f) + fr.half * 0.002f + 1e-5f + quantWorldErr;
        if (mf.safety) cert += fr.half * 0.001f;
        if (!std::isfinite(cert) || cert < m.empMax) cert = m.empMax;
        m.certBound = cert;
        fr.certBound = cert;
        fr.boundType = 1;
        fr.flags |= AdaptiveFlagCertifiedError;
        maxCert = std::max(maxCert, cert);
        float margin = cert + 1e-4f;
        if (fr.minWorld > margin) { fr.flags |= AdaptiveFlagCertifiedClass | AdaptiveFlagClassOutside; }
        else if (fr.maxWorld < -margin) { fr.flags |= AdaptiveFlagCertifiedClass | AdaptiveFlagClassInside; }
        if (m.codec == AdaptiveRecursive && m.parentPred) {
            fr.flags |= AdaptiveFlagParentPredicted;
            if (fr.decisionCode == AdaptiveDecisionLeaf) fr.decisionCode = AdaptiveDecisionParentPredicted;
        }
        if (m.codec == AdaptiveDirectFallback) fr.flags |= AdaptiveFlagFallback;
        if (!fr.leaf) fr.decisionCode = AdaptiveDecisionSubdivided;
        if (fr.leaf && m.empMax > stopThreshold) {
            if (fr.depth >= maxDepth) { fr.decisionCode = AdaptiveDecisionDepthLimited; fr.flags |= AdaptiveFlagDepthLimited; }
            else if (budgetStopped || timeStopped || memoryBudgetStopped) { fr.decisionCode = AdaptiveDecisionBudgetLimited; fr.flags |= AdaptiveFlagBudgetLimited; }
        }
        if (fr.leaf && m.codec == AdaptiveDirectFallback && fr.flags & AdaptiveFlagFallback) fr.decisionCode = AdaptiveDecisionFallback;
        if (mf.safety) {
            fr.flags |= AdaptiveFlagC1Blended;
            c1Leaves++;
            if (m.boundaryGradientError < 0.45f) { fr.flags |= AdaptiveFlagGradientSafe; gradSafeLeaves++; }
            if (m.signMismatchCount == 0 && m.topologyRisk < 0.22f) { fr.flags |= AdaptiveFlagTopologySafe; topoSafeLeaves++; }
            if (m.quantizationRisk < 0.5f || m.empMax <= cfg.adaptiveErrorTarget * 2.0f) { fr.flags |= AdaptiveFlagQuantSafe; quantSafeLeaves++; }
            if (m.topologyRisk > 0.25f || (fr.depth >= maxDepth && m.empMax > stopThreshold && m.signMismatchCount > 0)) {
                fr.flags |= AdaptiveFlagConservativeFallback;
                consFallbacks++;
            }
            if (fr.leaf) fr.flags |= AdaptiveFlagLodAware;
        }
        {
            CertRecord rec;
            bool accepted = evaluateAdaptiveCertificate(m, nodes[(size_t)std::max(0, fr.srcNode)], true,
                                                        fr.certBound, m.empMax, fr.minWorld, fr.maxWorld,
                                                        fr.flags, rec);
            if (!accepted) {
                rec.status = (uint8_t)CertStatus::Rejected;
                rec.flags |= CertFlagRejected | CertFlagUnresolved;
            }
            m.certStatus = rec.status;
            m.certQuantError = rec.quantEps;
            int st = std::clamp((int)rec.status, 0, 8);
            certStatusCounts[st]++;
            if (st == (int)CertStatus::Rejected || st == (int)CertStatus::Uncertified) certUnresolvedRegions++;
            else if (st == (int)CertStatus::ConditionalTopologyCertified) { certConditionalRegions++; certCertifiedRegions++; }
            else if (st >= (int)CertStatus::Empirical && st <= (int)CertStatus::TopologyCertified) {
                if (st >= (int)CertStatus::ErrorCertified) certCertifiedRegions++;
            }
        }
        totalPredNs += (double)m.predictedGpuNs * (double)std::max(0.01f, m.expectedEvalWeight);
        maxPredNs = std::max(maxPredNs, m.predictedGpuNs);
    }
    double certUnresolvedFraction = (double)certUnresolvedRegions / (double)std::max(1, N);

    // LOD schedule: standard backward schedule or LOD-aware cost/error schedule (G).
    int maxLods = std::clamp(maxLodsRequested, 1, std::min(kMaxLods, actualDepth + 1));
    if (maxLods < 1) maxLods = 1;
    std::vector<int> lodDepth;
    std::vector<double> maxErrAtCutoff((size_t)(actualDepth + 1), 0.0);
    std::vector<double> activeFracAtCutoff((size_t)(actualDepth + 1), 0.0);
    for (int c = 0; c <= actualDepth; ++c) {
        double maxE = 0.0; std::vector<uint8_t> seen((size_t)N, 0); int active = 0;
        for (int i = 0; i < N; ++i) {
            if (!finalNodes[(size_t)i].leaf) continue;
            int cur = i;
            while (cur >= 0 && finalNodes[(size_t)cur].depth > c) cur = finalNodes[(size_t)cur].parent;
            if (cur < 0) cur = 0;
            maxE = std::max(maxE, (double)finalNodes[(size_t)cur].model.empMax);
            if (!seen[(size_t)cur]) { seen[(size_t)cur] = 1; active++; }
        }
        maxErrAtCutoff[(size_t)c] = maxE;
        activeFracAtCutoff[(size_t)c] = (double)active / (double)std::max(1, N);
    }
    if (maxLods == 1) {
        lodDepth = {0};
    } else if (!mf.complete) {
        lodDepth.push_back(0);
        for (int l = 1; l < maxLods; ++l) lodDepth.push_back(std::max(0, actualDepth - (maxLods - 1 - l)));
    } else {
        std::vector<int> combo((size_t)(maxLods - 1), 0), bestCombo;
        double bestScore = 1e300;
        std::function<void(int, int)> rec = [&](int pos, int start) {
            if (pos == maxLods - 1) {
                // Finest LOD always uses the deepest cutoff.
                std::vector<int> full = combo;
                full.push_back(actualDepth);
                double score = 0.0;
                for (int l = 0; l < maxLods; ++l) {
                    int c = full[(size_t)l];
                    double w = (l == maxLods - 1) ? 1.6 : (1.0 + 0.1 * l);
                    score += w * (maxErrAtCutoff[(size_t)c] / std::max((double)cfg.adaptiveErrorTarget, 1e-6))
                           + 0.04 * activeFracAtCutoff[(size_t)c];
                }
                if (score < bestScore - 1e-12) { bestScore = score; bestCombo = full; }
                return;
            }
            int remaining = (maxLods - 1) - pos;
            for (int d = start; d <= actualDepth - remaining; ++d) {
                combo[(size_t)pos] = d;
                rec(pos + 1, d + 1);
            }
        };
        if (maxLods - 1 <= actualDepth) rec(0, 0);
        if (!bestCombo.empty()) lodDepth = bestCombo;
        else {
            lodDepth.push_back(0);
            for (int l = 1; l < maxLods; ++l) lodDepth.push_back(std::max(0, actualDepth - (maxLods - 1 - l)));
        }
    }
    std::string lodScheduleStr;
    double meanLodErr = 0.0;
    for (size_t l = 0; l < lodDepth.size(); ++l) {
        if (l) lodScheduleStr += ",";
        lodScheduleStr += std::to_string(lodDepth[l]);
        meanLodErr += maxErrAtCutoff[(size_t)std::clamp(lodDepth[l], 0, actualDepth)];
    }
    if (!lodDepth.empty()) meanLodErr /= (double)lodDepth.size();

    // Build octree metadata and per-LOD error bounds from the final selected nodes.
    OctreeData tree;
    tree.maxLods = maxLods; tree.lodDepth = lodDepth;
    tree.nodes.resize((size_t)N);
    for (int i = 0; i < N; ++i) {
        FinalRegion& fr = finalNodes[(size_t)i];
        OctreeNode o;
        o.center = fr.center; o.half = fr.half; o.depth = fr.depth;
        o.parent = fr.parent; o.firstChild = fr.leaf ? -1 : fr.firstChild;
        o.flags = (fr.leaf ? NodeLeaf : 0u) | ((fr.minWorld <= 0.0f && fr.maxWorld >= 0.0f) || fr.depth == 0 ? NodeNearSurf : 0u);
        o.residualIndex = -1;
        o.maxAvailableLod = maxLods - 1;
        o.primitiveCount = fr.model.coeffCount;
        switch (fr.model.codec) {
            case AdaptiveAnalytical: o.explanation = ExplainAnalyticalSufficient; break;
            case AdaptiveHybrid: o.explanation = ExplainResidualPolynomial; break;
            case AdaptiveRecursive: o.explanation = ExplainRecursiveQuadratic; break;
            case AdaptivePredictive: o.explanation = ExplainSelfLinear; break;
            case AdaptiveBlockTransform: o.explanation = ExplainSelfSpectral; break;
            case AdaptiveGpuTexture: o.explanation = ExplainSymbolBlock; break;
            case AdaptiveLiftingWavelet: o.explanation = ExplainSelfWavelet; break;
            case AdaptiveSymbol: o.explanation = ExplainSymbolBlock; break;
            case AdaptiveTensorTrain: o.explanation = ExplainSelfComposed; break;
            default: o.explanation = ExplainSelfBudgetLimited; break;
        }
        float share = 0.0f;
        if (fr.model.codec == AdaptiveSymbol && fr.model.symIndex >= 0 && fr.model.symIndex < dict.D && finalUsage[(size_t)fr.model.symIndex] > 0)
            share = (float)(dictBytesTotal / (double)finalUsage[(size_t)fr.model.symIndex]);
        fr.predictedCostNanos = (double)fr.model.predictedGpuNs * (double)std::max(0.01f, fr.model.expectedEvalWeight);
        o.memoryBytes = 64.0f + (float)fr.model.payloadDiskBytes + share;
        o.evalCost = fr.model.predictedGpuNs;
        o.gradientMagMax = fr.model.localLip;
        o.curvatureMax = fr.model.empMax;
        o.curvatureMean = fr.model.rms;
        o.surfaceProximity = std::min(std::fabs(fr.minWorld), std::fabs(fr.maxWorld));
        o.fitErrorAfter = fr.model.empMax;
        o.fitErrorBefore = fr.model.rms;
        if (fr.leaf) tree.leafCount++;
        tree.nodes[(size_t)i] = o;
    }
    tree.allocateBounds();
    for (int i = 0; i < N; ++i) {
        for (int l = 0; l < maxLods; ++l) {
            int cutoff = lodDepth[(size_t)std::min(l, (int)lodDepth.size() - 1)];
            int cur = i;
            while (cur >= 0 && finalNodes[(size_t)cur].depth > cutoff) cur = finalNodes[(size_t)cur].parent;
            if (cur < 0) cur = 0;
            float eb = finalNodes[(size_t)cur].model.empMax;
            float rm = finalNodes[(size_t)cur].model.rms;
            tree.errorBounds[(size_t)i * (size_t)maxLods + (size_t)l] = eb;
            tree.rmsErrors[(size_t)i * (size_t)maxLods + (size_t)l] = rm;
            tree.nodes[(size_t)i].errorBound[(size_t)l] = eb;
            tree.nodes[(size_t)i].rmsError[(size_t)l] = rm;
        }
    }

    // Serialize descriptors and payloads, optionally with execution grouping.
    std::vector<uint32_t> dictWords;
    for (int d = 0; d < dict.D; ++d) {
        for (int k = 0; k < 32; ++k) {
            uint16_t h0 = encodeHalfBits(dict.entries[(size_t)d][(size_t)(2 * k)]);
            uint16_t h1 = encodeHalfBits(dict.entries[(size_t)d][(size_t)(2 * k + 1)]);
            dictWords.push_back((uint32_t)h0 | ((uint32_t)h1 << 16));
        }
    }
    int descBase = 16, descWords = 16;
    int dictBase = descBase + descWords * N;
    int poolBase = dictBase + (int)dictWords.size();
    std::vector<uint32_t> payloadOff((size_t)N, 0u);
    std::vector<uint32_t> payloadWordCount((size_t)N, 0u);
    std::vector<uint32_t> diskPool;
    std::vector<uint32_t> layoutMeta;
    int groupingPages = 0, groupingFamilies = 0, groupingHomogeneous = 0, groupingPadding = 0;
    if (mf.grouping) {
        struct PayloadItem { int node; int codec; uint32_t words; uint32_t scaleBits; };
        std::vector<PayloadItem> items;
        for (int i = 0; i < N; ++i) {
            const AdaptiveModel& m = finalNodes[(size_t)i].model;
            if (!m.payload.empty()) {
                PayloadItem it; it.node = i; it.codec = m.codec; it.words = (uint32_t)m.payload.size(); it.scaleBits = m.descW4;
                items.push_back(it);
            }
            payloadWordCount[(size_t)i] = (uint32_t)m.payload.size();
        }
        std::sort(items.begin(), items.end(), [](const PayloadItem& a, const PayloadItem& b) {
            if (a.codec != b.codec) return a.codec < b.codec;
            if (a.words != b.words) return a.words < b.words;
            return a.node < b.node;
        });
        struct PageRec { uint32_t codec, start, payloadWords, spanWords, nodeCount, uniqueScales; };
        std::vector<PageRec> pages;
        const uint32_t kPageWords = 256; // 1 KB aligned execution pages
        bool pageOpen = false;
        uint32_t pageStart = 0, pageCodec = 0, pagePayloadWords = 0, pageNodeCount = 0;
        std::set<uint32_t> pageScales;
        auto padToPageBoundary = [&]() {
            while ((diskPool.size() % kPageWords) != 0) { diskPool.push_back(0u); groupingPadding++; }
        };
        auto closePage = [&]() {
            if (!pageOpen) return;
            uint32_t span = (uint32_t)diskPool.size() - pageStart;
            pages.push_back(PageRec{pageCodec, pageStart, pagePayloadWords, span, pageNodeCount, (uint32_t)pageScales.size()});
            pageOpen = false;
        };
        for (const auto& it : items) {
            if (pageOpen && (pageCodec != (uint32_t)it.codec || pagePayloadWords + it.words > kPageWords)) {
                padToPageBoundary();
                closePage();
            }
            if (!pageOpen) {
                padToPageBoundary();
                pageStart = (uint32_t)diskPool.size();
                pageCodec = (uint32_t)it.codec;
                pagePayloadWords = 0; pageNodeCount = 0; pageScales.clear();
                pageOpen = true;
            }
            payloadOff[(size_t)it.node] = (uint32_t)diskPool.size();
            appendWords(diskPool, finalNodes[(size_t)it.node].model.payload);
            pagePayloadWords += it.words;
            pageNodeCount++;
            pageScales.insert(it.scaleBits);
        }
        closePage();
        groupingPages = (int)pages.size();
        std::set<uint32_t> codecs;
        for (const auto& p : pages) codecs.insert(p.codec);
        groupingFamilies = (int)codecs.size();
        groupingHomogeneous = groupingPages; // pages never mix codec families
        layoutMeta.reserve(12 + pages.size() * 6);
        layoutMeta.push_back(0x41445032u); // ADP2
        layoutMeta.push_back(2u);
        layoutMeta.push_back(layoutFlags);
        layoutMeta.push_back(kPageWords);
        layoutMeta.push_back((uint32_t)pages.size());
        layoutMeta.push_back((uint32_t)groupingFamilies);
        layoutMeta.push_back((uint32_t)groupingHomogeneous);
        layoutMeta.push_back((uint32_t)groupingPadding);
        layoutMeta.push_back((uint32_t)diskPool.size() * 4u);
        layoutMeta.push_back((uint32_t)N * 64u);
        layoutMeta.push_back((uint32_t)dictWords.size() * 4u);
        layoutMeta.push_back(0u);
        for (const auto& p : pages) {
            layoutMeta.push_back(p.codec);
            layoutMeta.push_back(p.start);
            layoutMeta.push_back(p.payloadWords);
            layoutMeta.push_back(p.spanWords);
            layoutMeta.push_back(p.nodeCount);
            layoutMeta.push_back(p.uniqueScales);
        }
    } else {
        for (int i = 0; i < N; ++i) {
            const AdaptiveModel& m = finalNodes[(size_t)i].model;
            payloadWordCount[(size_t)i] = (uint32_t)m.payload.size();
            if (!m.payload.empty()) {
                payloadOff[(size_t)i] = (uint32_t)diskPool.size();
                appendWords(diskPool, m.payload);
            }
        }
    }
    int poolWords = (int)diskPool.size();
    int metaOffset = poolBase + poolWords;
    int metaWords = (int)layoutMeta.size();
    std::vector<uint32_t> diskWords((size_t)(poolBase + poolWords + metaWords), 0u);
    int codecCounts[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    int leaves = 0, subdivided = 0, budgetLim = 0, depthLim = 0, fallbackRegions = 0;
    uint64_t paretoTotal = 0;
    for (int i = 0; i < N; ++i) {
        FinalRegion& fr = finalNodes[(size_t)i];
        AdaptiveModel& m = fr.model;
        float share = 0.0f;
        if (m.codec == AdaptiveSymbol && m.symIndex >= 0 && m.symIndex < dict.D && finalUsage[(size_t)m.symIndex] > 0)
            share = (float)(dictBytesTotal / (double)finalUsage[(size_t)m.symIndex]);
        double storageBytes = 64.0 + (double)m.payloadDiskBytes + (double)share;
        uint32_t wb = (uint32_t)(descBase + i * descWords);
        if (m.codec == AdaptiveSymbol) {
            if (m.symIndex < 0) m.symIndex = 0;
            m.descW3 = (uint32_t)m.symIndex | ((uint32_t)(m.transformId & 0xFF) << 16);
        }
        int candCount = std::max(1, m.candidateCount);
        int paretoCount = std::max(1, m.paretoCount);
        uint32_t w0 = (uint32_t)(m.codec & 0xFF) | (((uint32_t)fr.decisionCode & 0xFu) << 8)
                    | (((uint32_t)fr.boundType & 1u) << 12) | ((fr.flags & 0xFFFFu) << 16);
        diskWords[wb + 0] = w0;
        diskWords[wb + 1] = payloadOff[(size_t)i];
        diskWords[wb + 2] = payloadWordCount[(size_t)i];
        diskWords[wb + 3] = m.descW3;
        diskWords[wb + 4] = m.descW4;
        diskWords[wb + 5] = m.descW5;
        diskWords[wb + 6] = afbits(m.localLip);
        diskWords[wb + 7] = afbits(fr.certBound);
        diskWords[wb + 8] = afbits(m.empMax);
        diskWords[wb + 9] = afbits(m.predictedGpuNs);
        diskWords[wb + 10] = afbits((float)storageBytes);
        diskWords[wb + 11] = afbits(m.rms);
        diskWords[wb + 12] = m.descW12;
        int coeffCountOut = m.coeffCount;
        if (m.codec == AdaptiveHybrid || m.codec == AdaptiveRecursive) coeffCountOut = std::clamp(m.activeTerms, 1, 10);
        uint32_t w13 = ((uint32_t)coeffCountOut & 0xFFFFu) | (((uint32_t)std::min(candCount, 255)) << 16) | (((uint32_t)std::min(paretoCount, 255)) << 24);
        diskWords[wb + 13] = w13;
        diskWords[wb + 14] = m.descW14;
        diskWords[wb + 15] = m.descW15;
        if (m.codec >= 0 && m.codec < 10) codecCounts[m.codec]++;
        if (fr.leaf) leaves++; else subdivided++;
        if (fr.flags & AdaptiveFlagBudgetLimited) budgetLim++;
        if (fr.flags & AdaptiveFlagDepthLimited) depthLim++;
        if (m.codec == AdaptiveDirectFallback) fallbackRegions++;
        paretoTotal += (uint64_t)std::max(1, paretoCount);
    }
    for (size_t i = 0; i < dictWords.size(); ++i) diskWords[(size_t)dictBase + i] = dictWords[i];
    for (size_t i = 0; i < diskPool.size(); ++i) diskWords[(size_t)poolBase + i] = diskPool[i];
    if (metaWords > 0) for (int i = 0; i < metaWords; ++i) diskWords[(size_t)metaOffset + i] = layoutMeta[(size_t)i];
    diskWords[0] = 13u; diskWords[1] = (uint32_t)descBase; diskWords[2] = (uint32_t)dictBase;
    diskWords[3] = (uint32_t)N; diskWords[4] = afbits(cfg.adaptiveBlendDelta); diskWords[5] = (uint32_t)cfg.adaptiveQuantBits;
    diskWords[6] = 0u; diskWords[7] = (uint32_t)actualDepth; diskWords[8] = (uint32_t)dict.D;
    diskWords[9] = (uint32_t)poolBase; diskWords[10] = (uint32_t)maxLods; diskWords[11] = (uint32_t)poolWords;
    diskWords[12] = metaWords > 0 ? (uint32_t)metaOffset : 0u; diskWords[13] = (uint32_t)metaWords;
    diskWords[14] = layoutFlags; diskWords[15] = 2u; // Adaptive 2.0 payload version

    AlgorithmData diskAlg;
    diskAlg.algorithm = CompressionAlgorithm::Adaptive;
    diskAlg.evaluatorType = 13;
    diskAlg.gridDim = ctx.dim; diskAlg.gridMin = ctx.gridMin; diskAlg.gridMax = ctx.gridMax;
    diskAlg.diskWords = diskWords;
    diskAlg.storedFieldBytes = (uint64_t)diskWords.size() * 4;
    CompressedAsset tmp;
    tmp.alg = diskAlg;
    tmp.alg.diskWords = diskWords;
    tmp.alg.gridDim = ctx.dim; tmp.alg.gridMin = ctx.gridMin; tmp.alg.gridMax = ctx.gridMax;
    tmp.meta.algorithmId = (int)CompressionAlgorithm::Adaptive;
    std::string perr;
    if (!prepareAdaptiveRuntime(tmp, &perr)) { if (err) *err = "adaptive 2.0 runtime preparation failed: " + perr; return false; }
    AlgorithmData alg = tmp.alg;
    alg.algorithm = CompressionAlgorithm::Adaptive; alg.evaluatorType = 13;
    alg.gridDim = ctx.dim; alg.gridMin = ctx.gridMin; alg.gridMax = ctx.gridMax;
    alg.diskWords = diskWords; alg.storedFieldBytes = (uint64_t)diskWords.size() * 4;
    alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;
    double tOptEnd = nowSeconds();

    // Codec metadata.
    CodecMetadata cm;
    cm.present = true; cm.registryVersion = codecRegistryVersion();
    cm.evaluatorType = 13; cm.codecName = "adaptive";
    cm.diskBytes = alg.storedFieldBytes; cm.runtimeBytes = alg.runtimeFieldBytes;
    cm.descriptorBytes = (uint64_t)N * descWords * 4;
    cm.payloadBytes = (uint64_t)poolWords * 4;
    cm.poolWords = (uint64_t)poolWords; cm.blockCount = N;
    cm.quantBits = cfg.adaptiveQuantBits; cm.blockSize = 4; cm.maxLods = maxLods; cm.layerCount = maxLods;
    cm.adaptiveRegionsAnalyzed = N; cm.adaptiveLeaves = leaves; cm.adaptiveSubdivided = subdivided;
    cm.adaptiveBudgetLimited = budgetLim; cm.adaptiveDepthLimited = depthLim;
    cm.adaptiveFallbackRegions = fallbackRegions;
    cm.adaptiveCandidateCount = candidateEvals;
    cm.adaptiveCandidateEvals = (uint64_t)candidateEvals;
    cm.adaptiveParetoTotal = paretoTotal;
    for (int i = 0; i < 10; ++i) cm.adaptiveCodecCounts[i] = codecCounts[i];
    cm.adaptiveDictionaryEntries = (uint64_t)dict.D;
    cm.adaptiveDictionaryBytes = (uint64_t)dict.D * 128u;
    cm.adaptiveDescriptorBytes = cm.descriptorBytes;
    cm.adaptivePoolBytes = cm.payloadBytes;
    cm.adaptiveRuntimeBytes = alg.runtimeFieldBytes;
    cm.adaptiveSearchTimeSec = (float)(tFitEnd - tStart);
    cm.adaptiveOptimizeTimeSec = (float)(tOptEnd - tFitEnd);
    float bestErr = 0.0f;
    for (const auto& fr : finalNodes) if (fr.leaf) bestErr = std::max(bestErr, fr.model.empMax);
    cm.adaptiveBestError = bestErr;
    bool budgetHit = budgetStopped || timeStopped || memoryBudgetStopped;
    cm.adaptiveStatus = !cfg.adaptiveGlobalOptimization ? "disabled" : (budgetHit ? "budget_limited" : "bounded_dp");
    cm.adaptiveOptimizationStatus = !cfg.adaptiveGlobalOptimization ? "disabled" : (!usedGlobalDP ? "local_pareto_dp" : (budgetHit ? "global_pareto_beam_budget" : "global_pareto_beam"));
    cm.runtimeMode = mf.grouping ? "grouped-morton-paged-v2" : "mixed-per-region-v2";
    cm.transform = mf.localPareto ? "feature-portfolio-local-pareto-global-dp-v2" : "calibrated-base-portfolio-v2";
    cm.adaptiveVersion = 2;
    cm.adaptiveMode = kAdaptiveModeNames[std::clamp(mf.stage, 0, 6)];
    cm.adaptiveCalibrationSource = calib.source;
    cm.adaptiveCalibrationPath = cfg.adaptiveCalibrationPath;
    cm.adaptiveCalibrationValid = calibLoaded || calib.valid;
    cm.adaptiveCalibrationFallback = calib.usedFallback;
    cm.adaptiveCalibrationR2 = calib.r2Validation;
    cm.adaptiveCalibrationMAE = calib.maeValidationNs;
    cm.adaptiveCalibrationRows = calib.validationRows;
    cm.adaptivePortfolioEvaluated = portfolioEvaluated;
    cm.adaptiveLocalFrontierTotal = localFrontierTotal;
    cm.adaptiveObjectiveCount = 10;
    cm.adaptiveGlobalStates = globalStates;
    cm.adaptiveGlobalBeamWidth = cfg.adaptiveBeamWidth;
    cm.adaptiveGlobalFrontierRoot = (int)rootFrontier.size();
    cm.adaptiveGlobalSplits = globalSplits;
    cm.adaptiveGlobalLeaves = globalLeaves;
    cm.adaptiveGroupingPages = groupingPages;
    cm.adaptiveGroupingFamilies = groupingFamilies;
    cm.adaptiveGroupingHomogeneousPages = groupingHomogeneous;
    cm.adaptiveGroupingPaddingWords = groupingPadding;
    cm.adaptiveHotRuntimeBytes = (uint64_t)(16 + descWords * N + dictWords.size() + poolWords) * 4;
    cm.adaptiveColdRuntimeBytes = (uint64_t)N * (48 + maxLods * 8);
    cm.adaptiveDictionaryPackBytes = (uint64_t)dictWords.size() * 4;
    cm.adaptiveTotalPredictedNs = (uint64_t)std::max(0.0, totalPredNs);
    cm.adaptiveMaxPredictedNs = maxPredNs;
    cm.adaptiveMaxBlendDerivative = maxBlendDerivative;
    cm.adaptiveC1Leaves = c1Leaves; cm.adaptiveGradientSafeLeaves = gradSafeLeaves;
    cm.adaptiveTopologySafeLeaves = topoSafeLeaves; cm.adaptiveQuantSafeLeaves = quantSafeLeaves;
    cm.adaptiveConservativeFallbacks = consFallbacks;
    cm.adaptiveSearchStrategy = cfg.adaptiveSearchStrategy;
    cm.adaptiveLodScheduleDepths = (int)lodDepth.size();
    cm.adaptiveLodSchedule = lodScheduleStr;
    cm.adaptiveMeanLodError = (float)meanLodErr;
    // Regional feature aggregates over final selected regions.
    double sumCurv = 0, sumGrad = 0, sumSurf = 0, sumComp = 0, sumThin = 0, sumTopo = 0, sumDiff = 0, sumRep = 0, sumSym = 0, sumPar = 0, sumFreq = 0;
    int featCnt = 0;
    for (const auto& fr : finalNodes) {
        if (fr.srcNode < 0 || fr.srcNode >= (int)nodes.size()) continue;
        const RegionalFeatures& rf = nodes[(size_t)fr.srcNode].features;
        sumCurv += rf.curvature; sumGrad += rf.gradientVariation; sumSurf += rf.surfaceProximity;
        sumComp += rf.complexity; sumThin += rf.thinFeature; sumTopo += rf.topologyRisk; sumDiff += rf.difficulty;
        sumRep += rf.repetition; sumSym += rf.symmetry; sumPar += rf.parentPredictionQuality; sumFreq += rf.expectedEvaluationFrequency;
        featCnt++;
    }
    cm.adaptiveFeatureRegions = featCnt;
    if (featCnt > 0) {
        double inv = 1.0 / (double)featCnt;
        cm.adaptiveMeanCurvature = (float)(sumCurv * inv); cm.adaptiveMeanGradientVariation = (float)(sumGrad * inv);
        cm.adaptiveMeanSurfaceProximity = (float)(sumSurf * inv); cm.adaptiveMeanComplexity = (float)(sumComp * inv);
        cm.adaptiveMeanThinRisk = (float)(sumThin * inv); cm.adaptiveMeanTopologyRisk = (float)(sumTopo * inv);
        cm.adaptiveMeanDifficulty = (float)(sumDiff * inv); cm.adaptiveMeanRepetition = (float)(sumRep * inv);
        cm.adaptiveMeanSymmetry = (float)(sumSym * inv); cm.adaptiveMeanParentQuality = (float)(sumPar * inv);
        cm.adaptiveMeanExpectedFrequency = (float)(sumFreq * inv);
    }
    cm.adaptiveAssignedAfterOptimization = 0;
    cm.adaptiveEstEvalCost = maxPredNs;

    // Raw per-region Pareto record dump for prototype search-strategy studies.
    auto writeDump = [&](const std::string& path, bool includeCandidates) -> bool {
        if (path.empty()) return true;
        std::ofstream f(path);
        if (!f) return false;
        f << std::fixed << std::setprecision(7);
        f << "{\n  \"schema\": \"adaptive2-pareto-records-v1\",\n";
        f << "  \"mode\": \"" << cm.adaptiveMode << "\",\n";
        f << "  \"calibration\": {\"source\": \"" << cm.adaptiveCalibrationSource << "\", \"fallback\": " << (cm.adaptiveCalibrationFallback ? "true" : "false")
          << ", \"r2Validation\": " << cm.adaptiveCalibrationR2 << ", \"maeValidationNs\": " << cm.adaptiveCalibrationMAE
          << ", \"coefficientsNs\": [";
        for (int k = 0; k < CalibFeatureCount; ++k) f << (k ? ", " : "") << calib.coefficientsNs[(size_t)k];
        f << "]},\n";
        f << "  \"objectiveNames\": [\"error_rms\", \"surface_max\", \"normal_error\", \"topology_risk\", \"disk_bytes\", \"runtime_bytes\", \"predicted_gpu_ns\", \"boundary_act\", \"lod_refinement_cost\", \"build_cost\"],\n";
        f << "  \"global\": {\"beamWidth\": " << cm.adaptiveGlobalBeamWidth << ", \"frontierCap\": " << cfg.adaptiveFrontierCap
          << ", \"states\": " << cm.adaptiveGlobalStates << ", \"rootFrontier\": " << cm.adaptiveGlobalFrontierRoot
          << ", \"splits\": " << cm.adaptiveGlobalSplits << ", \"leaves\": " << cm.adaptiveGlobalLeaves << ", \"rootStates\": [";
        for (size_t i = 0; i < rootFrontier.size(); ++i) {
            const MOState& st = rootFrontier[i];
            if (i) f << ", ";
            f << "{\"model\": " << st.modelIdx << ", \"split\": " << (st.split ? "true" : "false") << ", \"dictEntries\": " << __builtin_popcountll(st.dictMask) << ", \"objectives\": [";
            for (int k = 0; k < 10; ++k) f << (k ? ", " : "") << st.obj[(size_t)k];
            f << "]}";
        }
        f << "]},\n";
        f << "  \"metadata\": {\"regions\": " << N << ", \"leaves\": " << leaves << ", \"subdivided\": " << subdivided
          << ", \"candidateEvals\": " << candidateEvals << ", \"localFrontierTotal\": " << localFrontierTotal
          << ", \"dictionaryEntries\": " << dict.D << ", \"dictionaryBytes\": " << cm.adaptiveDictionaryBytes
          << ", \"poolBytes\": " << cm.adaptivePoolBytes << ", \"descriptorBytes\": " << cm.adaptiveDescriptorBytes
          << ", \"runtimeFieldBytes\": " << cm.adaptiveRuntimeBytes
          << ", \"groupingPages\": " << cm.adaptiveGroupingPages << ", \"groupingFamilies\": " << cm.adaptiveGroupingFamilies
          << ", \"groupingPaddingWords\": " << cm.adaptiveGroupingPaddingWords
          << ", \"c1Leaves\": " << cm.adaptiveC1Leaves << ", \"gradientSafeLeaves\": " << cm.adaptiveGradientSafeLeaves
          << ", \"topologySafeLeaves\": " << cm.adaptiveTopologySafeLeaves << ", \"quantSafeLeaves\": " << cm.adaptiveQuantSafeLeaves
          << ", \"conservativeFallbacks\": " << cm.adaptiveConservativeFallbacks
          << ", \"lodSchedule\": \"" << cm.adaptiveLodSchedule << "\", \"meanLodError\": " << cm.adaptiveMeanLodError << "},\n";
        f << "  \"featuresAggregate\": {\"curvature\": " << cm.adaptiveMeanCurvature << ", \"gradientVariation\": " << cm.adaptiveMeanGradientVariation
          << ", \"surfaceProximity\": " << cm.adaptiveMeanSurfaceProximity << ", \"complexity\": " << cm.adaptiveMeanComplexity
          << ", \"thinFeature\": " << cm.adaptiveMeanThinRisk << ", \"topologyRisk\": " << cm.adaptiveMeanTopologyRisk
          << ", \"difficulty\": " << cm.adaptiveMeanDifficulty << ", \"repetition\": " << cm.adaptiveMeanRepetition
          << ", \"symmetry\": " << cm.adaptiveMeanSymmetry << ", \"parentPredictionQuality\": " << cm.adaptiveMeanParentQuality
          << ", \"expectedEvaluationFrequency\": " << cm.adaptiveMeanExpectedFrequency << "},\n";
        f << "  \"regions\": [\n";
        for (int i = 0; i < N; ++i) {
            const FinalRegion& fr = finalNodes[(size_t)i];
            if (fr.srcNode < 0) continue;
            const NodeBuild& src = nodes[(size_t)fr.srcNode];
            const RegionalFeatures& rf = src.features;
            if (i) f << ",\n";
            f << "    {\"region\": " << i << ", \"sourceNode\": " << fr.srcNode << ", \"depth\": " << fr.depth
              << ", \"leaf\": " << (fr.leaf ? "true" : "false") << ", \"center\": [" << fr.center.x << ", " << fr.center.y << ", " << fr.center.z
              << "], \"half\": " << fr.half << ", \"selectedVariant\": \"" << fr.model.variantName << "\", \"selectedCodec\": " << fr.model.codec
              << ", \"features\": {\"curvature\": " << rf.curvature << ", \"gradientVariation\": " << rf.gradientVariation
              << ", \"surfaceProximity\": " << rf.surfaceProximity << ", \"complexity\": " << rf.complexity
              << ", \"thinFeature\": " << rf.thinFeature << ", \"topologyRisk\": " << rf.topologyRisk
              << ", \"signInsideFraction\": " << rf.signInsideFraction << ", \"difficulty\": " << rf.difficulty
              << ", \"repetition\": " << rf.repetition << ", \"symmetry\": " << rf.symmetry
              << ", \"parentPredictionQuality\": " << rf.parentPredictionQuality << ", \"neighbourMean\": " << rf.neighbourMean
              << ", \"neighbourVariance\": " << rf.neighbourVariance << ", \"expectedEvaluationFrequency\": " << rf.expectedEvaluationFrequency << "}"
              << ", \"candidateCount\": " << src.candidates.size() << ", \"frontierCount\": " << src.frontierCount << ", \"pareto\": [";
            bool first = true;
            for (const auto& cand : src.candidates) {
                if (!cand.valid || !cand.hardValid) continue;
                if (includeCandidates ? false : !cand.paretoRetained) continue;
                if (includeCandidates && !cand.paretoRetained) continue;
                if (!first) f << ", ";
                first = false;
                f << "{\"variant\": \"" << cand.variantName << "\", \"codec\": " << cand.codec
                  << ", \"activeTerms\": " << cand.activeTerms << ", \"paretoRetained\": " << (cand.paretoRetained ? "true" : "false")
                  << ", \"objectives\": [";
                for (int k = 0; k < 10; ++k) f << (k ? ", " : "") << cand.objectives[(size_t)k];
                f << "], \"predictedGpuNs\": " << cand.predictedGpuNs << ", \"predictedCostNs\": " << cand.predictedCostNs
                  << ", \"buildMs\": " << cand.measuredBuildMs << ", \"boundaryGradientError\": " << cand.boundaryGradientError
                  << ", \"quantizationRisk\": " << cand.quantizationRisk << "}";
            }
            f << "]}";
        }
        f << "\n  ]\n}\n";
        return true;
    };
    if (!cfg.adaptiveDumpParetoPath.empty()) {
        writeDump(cfg.adaptiveDumpParetoPath, true);
        out.log.push_back(fmt("Adaptive 2.0 wrote Pareto records %s", cfg.adaptiveDumpParetoPath.c_str()));
    }
    if (!cfg.adaptiveFeatureStatsPath.empty()) {
        writeDump(cfg.adaptiveFeatureStatsPath, false);
        out.log.push_back(fmt("Adaptive 2.0 wrote regional feature records %s", cfg.adaptiveFeatureStatsPath.c_str()));
    }

    out.tree = std::move(tree); out.alg = std::move(alg); out.codec = cm;
    out.maxDepthReached = actualDepth;
    out.log.push_back(fmt("Adaptive 2.0 certification [%s]: mode=%s accepted=%d rejectedCandidates=%d final statuses empirical=%d error=%d sign=%d regularity=%d boundary=%d conditionalTopology=%d topology=%d rejected=%d unresolvedFraction=%.4f (max %.4f)",
        certProfileDescription(certProfile).c_str(), cm.adaptiveMode.c_str(), certAcceptedCandidates, certRejectedCandidates,
        certStatusCounts[(int)CertStatus::Empirical], certStatusCounts[(int)CertStatus::ErrorCertified],
        certStatusCounts[(int)CertStatus::SignCertified], certStatusCounts[(int)CertStatus::RegularityCertified],
        certStatusCounts[(int)CertStatus::BoundaryCertified], certStatusCounts[(int)CertStatus::ConditionalTopologyCertified],
        certStatusCounts[(int)CertStatus::TopologyCertified], certStatusCounts[(int)CertStatus::Rejected],
        certUnresolvedFraction, certProfile.maxUnresolvedFraction));
    if (!certProfile.empiricalOnly && certUnresolvedFraction > certProfile.maxUnresolvedFraction + 1e-9) {
        if (err) *err = fmt("certification profile '%s' unresolved region fraction %.4f exceeds allowed %.4f (%d of %d regions unresolved)",
                            certProfile.name.c_str(), certUnresolvedFraction, certProfile.maxUnresolvedFraction,
                            certUnresolvedRegions, N);
        return false;
    }
    std::string countsStr;
    for (int c = 0; c < 10; ++c) if (codecCounts[c] > 0) countsStr += fmt("%s=%d ", adaptiveCodecDisplayName(c), codecCounts[c]);
    out.log.push_back(fmt("Adaptive 2.0 [%s]: %d regions (%d leaves, %d subdivided), candidates %d, local Pareto %llu, global states %d/root frontier %d (beam %d), dictionary %d entries (%llu B), fallback %d; calibration=%s valR2=%.4f; grouping %d pages/%d families; safety C1=%d grad=%d topo=%d quant=%d fallback=%d; LODs=%s; codecs: %s| disk %.1f KB, runtime %.1f KB, search %.3fs, optimize %.3fs, status %s",
        cm.adaptiveMode.c_str(), N, leaves, subdivided, candidateEvals, (unsigned long long)paretoTotal,
        cm.adaptiveGlobalStates, cm.adaptiveGlobalFrontierRoot, cm.adaptiveGlobalBeamWidth,
        dict.D, (unsigned long long)cm.adaptiveDictionaryBytes, fallbackRegions,
        cm.adaptiveCalibrationSource.c_str(), cm.adaptiveCalibrationR2,
        cm.adaptiveGroupingPages, cm.adaptiveGroupingFamilies,
        cm.adaptiveC1Leaves, cm.adaptiveGradientSafeLeaves, cm.adaptiveTopologySafeLeaves, cm.adaptiveQuantSafeLeaves, cm.adaptiveConservativeFallbacks,
        cm.adaptiveLodSchedule.c_str(), countsStr.c_str(), alg.storedFieldBytes / 1024.0, alg.runtimeFieldBytes / 1024.0,
        cm.adaptiveSearchTimeSec, cm.adaptiveOptimizeTimeSec, cm.adaptiveStatus.c_str()));
    (void)patchCount;
    return true;
}

} // namespace

bool buildAdaptiveAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err) {
    const CompressionConfig& cfg = *ctx.cfg;
    AdaptiveModeFlags mf = parseAdaptiveModeFlags(cfg.adaptiveMode, cfg.adaptiveVersion);
    if (mf.stage == 0 || cfg.adaptiveVersion == 1) return buildAdaptiveInternal(ctx, out, err);
    return buildAdaptiveV2(ctx, out, err);
}

bool prepareAdaptiveRuntime(CompressedAsset& asset, std::string* err) {
    AlgorithmData& alg = asset.alg;
    if (alg.diskWords.empty()) {
        if (!alg.gpuWords.empty()) {
            // Already runtime-prepared if it has the same header structure and runtime pool bounds.
            alg.evaluatorType = 13;
            alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;
            if (alg.storedFieldBytes == 0) alg.storedFieldBytes = alg.runtimeFieldBytes;
            return true;
        }
        if (err) *err = "adaptive asset has no payload"; return false;
    }
    const std::vector<uint32_t>& dw = alg.diskWords;
    auto fail = [&](const std::string& m) { if (err) *err = "adaptive runtime preparation failed: " + m; return false; };
    if (dw.size() < 16) return fail("truncated header");
    if (dw[0] != 13u) return fail("evaluator type mismatch");
    int descBase = (int)dw[1], dictBase = (int)dw[2], N = (int)dw[3];
    int dictCount = (int)dw[8], diskPoolBase = (int)dw[9], qbits = (int)dw[5];
    if (descBase != 16 || N <= 0 || descBase + 16 * N > (int)dw.size()) return fail("invalid descriptor range");
    if (dictCount < 0 || dictCount > 10000 || dictBase < descBase + 16 * N || dictBase + dictCount * 32 > (int)dw.size())
        return fail("invalid dictionary range");
    int expectPoolBase = dictBase + dictCount * 32;
    if (diskPoolBase != expectPoolBase || diskPoolBase > (int)dw.size()) return fail("invalid disk pool base");
    int diskPoolWords = (int)dw[11];
    if (diskPoolWords < 0 || (size_t)diskPoolBase + (size_t)diskPoolWords > dw.size()) return fail("invalid disk pool words");
    int poolBase = expectPoolBase;
    std::vector<uint32_t> rtHeader(16, 0u);
    for (int i = 0; i < 16; ++i) rtHeader[(size_t)i] = dw[(size_t)i];
    rtHeader[1] = 16u; rtHeader[2] = (uint32_t)dictBase; rtHeader[3] = (uint32_t)N;
    rtHeader[8] = (uint32_t)dictCount; rtHeader[9] = (uint32_t)poolBase;
    std::vector<uint32_t> runtime(16 + (size_t)16 * N + (size_t)dictCount * 32, 0u);
    for (int i = 0; i < 16; ++i) runtime[(size_t)i] = rtHeader[(size_t)i];
    for (int i = 0; i < dictCount * 32; ++i) runtime[(size_t)dictBase + i] = dw[(size_t)dictBase + i];
    int version = (int)(dw[15] & 0x7FFFFFFFu);
    uint32_t layoutFlags = dw[14];
    std::vector<std::vector<uint32_t>> runtimePayloads((size_t)N);
    for (int i = 0; i < N; ++i) {
        size_t base = (size_t)descBase + (size_t)i * 16;
        uint32_t d0[16];
        for (int k = 0; k < 16; ++k) d0[k] = dw[base + k];
        int codec = (int)(d0[0] & 0xFFu);
        int relOff = (int)d0[1], pWords = (int)d0[2];
        if (pWords < 0 || relOff < 0 || (relOff > 0 && relOff >= diskPoolWords) || (size_t)relOff + (size_t)pWords > (size_t)diskPoolWords)
            return fail(fmt("node %d payload out of bounds", i));
        int diskAbs = diskPoolBase + relOff;
        std::vector<uint32_t> rp;
        int outAbs = 0;
        switch (codec) {
            case AdaptiveAnalytical:
                break;
            case AdaptiveHybrid:
            case AdaptiveRecursive: {
                float step = aubits(d0[4]);
                std::vector<float> coeff(10, 0.0f);
                if (qbits >= 32) {
                    if (pWords < 10) return fail("truncated polynomial payload");
                    for (int k = 0; k < 10; ++k) coeff[(size_t)k] = aubits(dw[(size_t)diskAbs + k]);
                } else {
                    std::vector<int32_t> q;
                    if (!unpackQuantWords(dw, diskAbs, pWords, 10, qbits, q)) return fail("cannot decode polynomial payload");
                    for (int k = 0; k < 10; ++k) coeff[(size_t)k] = (float)q[(size_t)k] * step;
                }
                for (float c : coeff) rp.push_back(afbits(c));
                break;
            }
            case AdaptivePredictive: {
                float grid[64];
                if (!decodeAdaptivePredictive(dw, diskAbs, pWords, (int)d0[3], (int)d0[4], (int)d0[5],
                                             (int)(d0[12] & 0xFFu), (int)d0[14], grid))
                    return fail("cannot decode predictive payload");
                for (int k = 0; k < 32; ++k) {
                    uint16_t h0 = encodeHalfBits(grid[2*k]), h1 = encodeHalfBits(grid[2*k+1]);
                    rp.push_back((uint32_t)h0 | ((uint32_t)h1 << 16));
                }
                break;
            }
            case AdaptiveBlockTransform: {
                int K = (int)d0[12];
                if (K < 1 || K > 64) return fail("invalid block_transform coefficient count");
                int idxWords = (K + 1) / 2;
                if (pWords < idxWords) return fail("truncated block_transform indices");
                std::vector<uint32_t> idxList(dw.begin() + diskAbs, dw.begin() + diskAbs + idxWords);
                std::vector<float> vals((size_t)K, 0.0f);
                if (qbits >= 32) {
                    if (pWords < idxWords + K) return fail("truncated block_transform float coefficients");
                    for (int j = 0; j < K; ++j) vals[(size_t)j] = aubits(dw[(size_t)diskAbs + idxWords + j]);
                } else {
                    float step = aubits(d0[4]);
                    std::vector<int32_t> q;
                    if (!unpackQuantWords(dw, diskAbs + idxWords, pWords - idxWords, K, qbits, q)) return fail("cannot decode block_transform coefficients");
                    for (int j = 0; j < K; ++j) vals[(size_t)j] = (float)q[(size_t)j] * step;
                }
                appendWords(rp, idxList);
                for (float v : vals) rp.push_back(afbits(v));
                break;
            }
            case AdaptiveGpuTexture:
                if (pWords != 8) return fail("BC4 local payload must be 8 words");
                rp.assign(dw.begin() + diskAbs, dw.begin() + diskAbs + 8);
                break;
            case AdaptiveLiftingWavelet: {
                int K = (int)d0[12];
                if (K < 1 || K > 64) return fail("invalid lifting coefficient count");
                int idxWords = (K + 1) / 2;
                if (pWords < idxWords) return fail("truncated lifting indices");
                std::vector<int> selIdx((size_t)K, 0);
                for (int j = 0; j < K; ++j) {
                    uint32_t wd = dw[(size_t)diskAbs + (size_t)(j >> 1)];
                    selIdx[(size_t)j] = (int)((j & 1) ? (wd >> 16u) : (wd & 0xFFFFu));
                    if (selIdx[(size_t)j] < 0 || selIdx[(size_t)j] >= 64) return fail("lifting coefficient index out of range");
                }
                float coeff[64] = {0};
                if (qbits >= 32) {
                    if (pWords < idxWords + K) return fail("truncated lifting float coefficients");
                    for (int j = 0; j < K; ++j) coeff[selIdx[(size_t)j]] = aubits(dw[(size_t)diskAbs + idxWords + j]);
                } else {
                    float step = aubits(d0[4]);
                    std::vector<int32_t> q;
                    if (!unpackQuantWords(dw, diskAbs + idxWords, pWords - idxWords, K, qbits, q)) return fail("cannot decode lifting coefficients");
                    for (int j = 0; j < K; ++j) coeff[selIdx[(size_t)j]] = (float)q[(size_t)j] * step;
                }
                float norm[64];
                lift3DInverse(coeff, norm, 0, false);
                for (int k = 0; k < 32; ++k) {
                    uint16_t h0 = encodeHalfBits(norm[2*k]), h1 = encodeHalfBits(norm[2*k+1]);
                    rp.push_back((uint32_t)h0 | ((uint32_t)h1 << 16));
                }
                break;
            }
            case AdaptiveSymbol: {
                if ((int)(d0[3] & 0xFFFFu) >= dictCount) return fail("symbol index out of range");
                if (pWords > 0) {
                    int K = (int)(d0[12] & 0xFFFFu);
                    if (K < 1 || K > 64) return fail("invalid symbol residual coefficient count");
                    int idxWords = (K + 1) / 2;
                    if (pWords < idxWords) return fail("truncated symbol residual indices");
                    std::vector<uint32_t> idxList(dw.begin() + diskAbs, dw.begin() + diskAbs + idxWords);
                    std::vector<float> vals((size_t)K, 0.0f);
                    if (qbits >= 32) {
                        if (pWords < idxWords + K) return fail("truncated symbol residual float coefficients");
                        for (int j = 0; j < K; ++j) vals[(size_t)j] = aubits(dw[(size_t)diskAbs + idxWords + j]);
                    } else {
                        float step = aubits(d0[14]);
                        if (!std::isfinite(step) || step <= 0.0f) return fail("invalid symbol residual step");
                        std::vector<int32_t> q;
                        if (!unpackQuantWords(dw, diskAbs + idxWords, pWords - idxWords, K, qbits, q)) return fail("cannot decode symbol residual coefficients");
                        for (int j = 0; j < K; ++j) vals[(size_t)j] = (float)q[(size_t)j] * step;
                    }
                    appendWords(rp, idxList);
                    for (float v : vals) rp.push_back(afbits(v));
                }
                break;
            }
            case AdaptiveTensorTrain: {
                int r1 = (int)(d0[12] & 0xFFu), r2 = (int)((d0[12] >> 8) & 0xFFu);
                if (r1 < 1 || r1 > 4 || r2 < 1 || r2 > 4) return fail("invalid TT ranks for local region");
                int coreCount = 4 * r1 + r1 * 4 * r2 + r2 * 4;
                if (qbits >= 32) {
                    if (pWords < coreCount) return fail("truncated tensor-train float cores");
                    for (int j = 0; j < coreCount; ++j) rp.push_back(dw[(size_t)diskAbs + j]);
                } else {
                    float step = aubits(d0[4]);
                    std::vector<int32_t> q;
                    if (!unpackQuantWords(dw, diskAbs, pWords, coreCount, qbits, q)) return fail("cannot decode tensor-train cores");
                    for (int j = 0; j < coreCount; ++j) rp.push_back(afbits((float)q[(size_t)j] * step));
                }
                break;
            }
            case AdaptiveDirectFallback: {
                if (pWords < 16) return fail("truncated direct fallback payload");
                float step = aubits(d0[4]);
                float norm[64];
                for (int j = 0; j < 64; ++j) {
                    uint32_t wd = dw[(size_t)diskAbs + (size_t)(j >> 2)];
                    uint32_t u = (wd >> ((j & 3) * 8)) & 0xFFu;
                    int s = (int)u; if (s >= 128) s -= 256;
                    norm[j] = (float)s * step;
                }
                for (int k = 0; k < 32; ++k) {
                    uint16_t h0 = encodeHalfBits(norm[2*k]), h1 = encodeHalfBits(norm[2*k+1]);
                    rp.push_back((uint32_t)h0 | ((uint32_t)h1 << 16));
                }
                break;
            }
            default:
                return fail(fmt("unknown codec id %d", codec));
        }
        (void)outAbs;
        runtimePayloads[(size_t)i] = std::move(rp);
        size_t wb = (size_t)16 + (size_t)i * 16;
        for (int k = 0; k < 16; ++k) runtime[wb + (size_t)k] = d0[k];
    }
    std::vector<uint32_t> rpool;
    std::vector<uint32_t> runtimeOff((size_t)N, 0u);
    std::vector<uint32_t> runtimeMeta;
    bool groupRuntime = (version >= 2) && ((layoutFlags & 0x1u) != 0u);
    if (groupRuntime) {
        struct RItem { int node; int codec; uint32_t words; uint32_t scaleBits; };
        std::vector<RItem> items;
        for (int i = 0; i < N; ++i) {
            if (!runtimePayloads[(size_t)i].empty()) {
                size_t wb = (size_t)16 + (size_t)i * 16;
                items.push_back(RItem{i, (int)(runtime[wb] & 0xFFu), (uint32_t)runtimePayloads[(size_t)i].size(), runtime[wb + 4]});
            }
        }
        std::sort(items.begin(), items.end(), [](const RItem& a, const RItem& b) {
            if (a.codec != b.codec) return a.codec < b.codec;
            if (a.words != b.words) return a.words < b.words;
            return a.node < b.node;
        });
        struct RPage { uint32_t codec, start, payloadWords, spanWords, nodeCount, uniqueScales; };
        std::vector<RPage> pages;
        const uint32_t kPageWords = 256;
        bool pageOpen = false;
        uint32_t pageStart = 0, pageCodec = 0, pagePayloadWords = 0, pageNodeCount = 0;
        std::set<uint32_t> scales;
        auto padPage = [&]() { while ((rpool.size() % kPageWords) != 0) rpool.push_back(0u); };
        auto closePage = [&]() {
            if (!pageOpen) return;
            pages.push_back(RPage{pageCodec, pageStart, pagePayloadWords, (uint32_t)rpool.size() - pageStart, pageNodeCount, (uint32_t)scales.size()});
            pageOpen = false;
        };
        for (const auto& it : items) {
            if (pageOpen && (pageCodec != (uint32_t)it.codec || pagePayloadWords + it.words > kPageWords)) { padPage(); closePage(); }
            if (!pageOpen) {
                padPage();
                pageStart = (uint32_t)rpool.size(); pageCodec = (uint32_t)it.codec;
                pagePayloadWords = 0; pageNodeCount = 0; scales.clear(); pageOpen = true;
            }
            runtimeOff[(size_t)it.node] = (uint32_t)(poolBase + rpool.size());
            appendWords(rpool, runtimePayloads[(size_t)it.node]);
            pagePayloadWords += it.words; pageNodeCount++; scales.insert(it.scaleBits);
        }
        closePage();
        std::set<uint32_t> codecs;
        for (const auto& p : pages) codecs.insert(p.codec);
        uint32_t padWords = 0;
        for (const auto& p : pages) padWords += p.spanWords - p.payloadWords;
        runtimeMeta.reserve(12 + pages.size() * 6);
        runtimeMeta.push_back(0x41445032u);
        runtimeMeta.push_back(2u);
        runtimeMeta.push_back(layoutFlags);
        runtimeMeta.push_back(kPageWords);
        runtimeMeta.push_back((uint32_t)pages.size());
        runtimeMeta.push_back((uint32_t)codecs.size());
        runtimeMeta.push_back((uint32_t)pages.size());
        runtimeMeta.push_back(padWords);
        runtimeMeta.push_back((uint32_t)rpool.size() * 4u);
        runtimeMeta.push_back((uint32_t)N * 64u);
        runtimeMeta.push_back((uint32_t)dictCount * 128u);
        runtimeMeta.push_back(0u);
        for (const auto& p : pages) {
            runtimeMeta.push_back(p.codec); runtimeMeta.push_back(p.start); runtimeMeta.push_back(p.payloadWords);
            runtimeMeta.push_back(p.spanWords); runtimeMeta.push_back(p.nodeCount); runtimeMeta.push_back(p.uniqueScales);
        }
    } else {
        for (int i = 0; i < N; ++i) {
            if (runtimePayloads[(size_t)i].empty()) { runtimeOff[(size_t)i] = 0; continue; }
            runtimeOff[(size_t)i] = (uint32_t)(poolBase + rpool.size());
            appendWords(rpool, runtimePayloads[(size_t)i]);
        }
    }
    int runtimePoolWords = (int)rpool.size();
    if ((int)runtime.size() != poolBase) return fail("internal runtime header size mismatch");
    for (int i = 0; i < N; ++i) {
        size_t wb = (size_t)16 + (size_t)i * 16;
        runtime[wb + 1] = runtimeOff[(size_t)i];
        runtime[wb + 2] = (uint32_t)runtimePayloads[(size_t)i].size();
    }
    appendWords(runtime, rpool);
    int runtimeMetaOffset = poolBase + runtimePoolWords;
    if (!runtimeMeta.empty()) appendWords(runtime, runtimeMeta);
    runtime[11] = (uint32_t)runtimePoolWords;
    runtime[12] = runtimeMeta.empty() ? 0u : (uint32_t)runtimeMetaOffset;
    runtime[13] = (uint32_t)runtimeMeta.size();
    runtime[14] = layoutFlags;
    runtime[15] = 0x80000000u | (uint32_t)(version >= 2 ? version : 0);
    alg.gpuWords = std::move(runtime);
    alg.evaluatorType = 13;
    alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;
    if (alg.storedFieldBytes == 0) alg.storedFieldBytes = (uint64_t)dw.size() * 4;
    return true;
}

bool validateAdaptivePayload(const CompressedAsset& asset, std::string* err) {
    const auto& w = asset.alg.diskWords.empty() ? asset.alg.gpuWords : asset.alg.diskWords;
    auto fail = [&](const std::string& m) { if (err) *err = "invalid adaptive FLDD payload: " + m; return false; };
    if (w.size() < 16) return fail("truncated header");
    if (w[0] != 13u) return fail("evaluator type mismatch");
    int descBase = (int)w[1], dictBase = (int)w[2], N = (int)w[3], maxDepth = (int)w[7];
    int dictCount = (int)w[8], poolBase = (int)w[9], maxLods = (int)w[10], poolWords = (int)w[11], qbits = (int)w[5];
    if (descBase != 16 || N <= 0 || N > 200000) return fail("invalid descriptor base/node count");
    if (!asset.octree.nodes.empty() && (int)asset.octree.nodes.size() != N) return fail("node count does not match octree");
    if (maxDepth < 0 || maxDepth > 8) return fail("invalid max depth");
    if (!asset.octree.nodes.empty()) {
        for (int i = 0; i < N; ++i) {
            const auto& nd = asset.octree.nodes[(size_t)i];
            if (i == 0) { if (nd.parent != -1) return fail("root has a parent"); }
            else if (nd.parent < 0 || nd.parent >= i) return fail("invalid/cyclic parent reference");
            if (nd.depth < 0 || nd.depth > maxDepth) return fail("node depth exceeds header max depth");
            if (nd.firstChild >= 0) {
                if (nd.firstChild + 7 >= N) return fail("child range exceeds node array");
            }
        }
    }
    if (maxLods < 1 || maxLods > kMaxLods) return fail("invalid max LODs");
    if (qbits != 8 && qbits != 16 && qbits != 32) return fail("invalid quantization bits");
    if (dictCount < 0 || dictCount > 10000) return fail("invalid dictionary count");
    if (dictBase != descBase + 16 * N || (size_t)dictBase + (size_t)dictCount * 32 > w.size()) return fail("dictionary range out of bounds");
    int expectPool = dictBase + dictCount * 32;
    if (poolBase != expectPool) return fail("pool base does not follow descriptors/dictionary");
    // Detect runtime payload: bit 31 marker or absolute root payload offsets.
    bool runtimeLayout = (w[15] & 0x80000000u) != 0u;
    int headerVersion = (int)(w[15] & 0x7FFFFFFFu);
    if (headerVersion != 0 && headerVersion != 2) return fail("unsupported adaptive payload version");
    if (!runtimeLayout && N > 0) {
        size_t b0 = descBase;
        if ((int)w[b0 + 1] >= poolBase && (int)w[b0 + 1] > 0) runtimeLayout = true;
    }
    if (runtimeLayout) {
        if ((size_t)poolBase + (size_t)std::max(poolWords, 0) > w.size()) return fail("runtime pool words out of bounds");
    } else {
        if (poolWords < 0 || (size_t)poolBase + (size_t)poolWords > w.size()) return fail("disk pool words out of bounds");
    }
    // Adaptive 2.0 optional compact grouping metadata after the payload pool.
    int metaOffset = (int)w[12], metaWords = (int)w[13];
    if (headerVersion >= 2) {
        if (metaWords < 0) return fail("negative layout metadata words");
        if (metaWords > 0) {
            if (metaOffset < poolBase + poolWords || (size_t)metaOffset + (size_t)metaWords > w.size())
                return fail("layout metadata out of bounds");
            if (metaWords < 12) return fail("truncated layout metadata header");
            if (w[(size_t)metaOffset + 0] != 0x41445032u) return fail("layout metadata magic mismatch");
            if (w[(size_t)metaOffset + 1] != 2u) return fail("layout metadata version mismatch");
            int pageWords = (int)w[(size_t)metaOffset + 3];
            int pageCount = (int)w[(size_t)metaOffset + 4];
            if (pageWords <= 0 || pageWords > 65536 || pageCount < 0 || pageCount > 100000) return fail("invalid layout page table");
            if (metaWords < 12 + pageCount * 6) return fail("layout metadata page table truncated");
            for (int p = 0; p < pageCount; ++p) {
                int b = metaOffset + 12 + p * 6;
                int codecId = (int)w[(size_t)b + 0];
                int start = (int)w[(size_t)b + 1], payloadWordsPage = (int)w[(size_t)b + 2];
                int span = (int)w[(size_t)b + 3], pageNodes = (int)w[(size_t)b + 4];
                if (codecId < 0 || codecId >= AdaptiveCodecCount) return fail("invalid layout page codec");
                if (start < 0 || payloadWordsPage < 0 || span < payloadWordsPage || pageNodes < 0)
                    return fail("invalid layout page record");
                if ((int64_t)start + (int64_t)span > (int64_t)std::max(poolWords, 0))
                    return fail("layout page range out of bounds");
            }
        } else if (metaOffset != 0) {
            return fail("layout metadata offset without metadata");
        }
    }
    // Dictionary half values finite.
    for (int d = 0; d < dictCount; ++d) for (int k = 0; k < 32; ++k) {
        uint32_t wd = w[(size_t)dictBase + (size_t)d * 32 + k];
        float a = decodeHalfBits((uint16_t)(wd & 0xFFFFu)), b = decodeHalfBits((uint16_t)(wd >> 16));
        if (!std::isfinite(a) || !std::isfinite(b)) return fail("non-finite dictionary sample");
    }
    for (int i = 0; i < N; ++i) {
        size_t base = (size_t)descBase + (size_t)i * 16;
        if (base + 16 > w.size()) return fail("truncated node descriptor");
        uint32_t w0 = w[base + 0];
        int codec = (int)(w0 & 0xFFu);
        if (codec < 0 || codec >= AdaptiveCodecCount) return fail("invalid adaptive codec identifier");
        int boundType = (int)((w0 >> 12) & 1u);
        uint32_t flags = (w0 >> 16) & 0xFFFFu;
        int pOff = (int)w[base + 1], pWords = (int)w[base + 2];
        int symIdx = (int)(w[base + 3] & 0xFFFFu), transform = (int)((w[base + 3] >> 16) & 0xFFFFu);
        float pA = aubits(w[base + 4]), pB = aubits(w[base + 5]);
        float lip = aubits(w[base + 6]), cert = aubits(w[base + 7]), emp = aubits(w[base + 8]);
        float evalCost = aubits(w[base + 9]), storage = aubits(w[base + 10]), rms = aubits(w[base + 11]);
        if (!std::isfinite(lip) || lip < -1e-4f) return fail("invalid local Lipschitz bound");
        if (!std::isfinite(cert) || !std::isfinite(emp) || !std::isfinite(evalCost) || !std::isfinite(storage) || !std::isfinite(rms))
            return fail("non-finite node metadata");
        if (cert < -1e-6f || emp < -1e-6f || evalCost < -1e-6f || storage < 0.0f) return fail("negative node metadata");
        if ((flags & AdaptiveFlagCertifiedError) && cert + 1e-4f < emp) return fail("certified bound below empirical error");
        if (pWords < 0) return fail("negative payload word count");
        if (pOff < 0) return fail("negative payload offset");
        if (pWords > 0) {
            size_t start = runtimeLayout ? (size_t)pOff : (size_t)poolBase + (size_t)pOff;
            if (runtimeLayout ? (start + (size_t)pWords > w.size()) : (pOff + pWords > poolWords)) return fail("node payload range out of bounds");
            if (!runtimeLayout && start + (size_t)pWords > w.size()) return fail("node payload range out of bounds");
        } else if (!runtimeLayout && pOff != 0) {
            // zero-length payload may carry offset 0 only
            if (pOff != 0) return fail("unexpected payload offset for empty payload");
        }
        switch (codec) {
            case AdaptiveAnalytical: break;
            case AdaptiveHybrid:
            case AdaptiveRecursive: {
                int minWords = qbits >= 32 ? 10 : qBytesToWords(10, qbits);
                if (pWords < minWords) return fail("truncated polynomial payload");
                if (!std::isfinite(pA) || pA <= 0.0f) return fail("invalid polynomial step");
                break;
            }
            case AdaptivePredictive:
                if (!std::isfinite(pA) || pA <= 0.0f || !std::isfinite(pB)) return fail("invalid predictive parameters");
                if (pWords < 16) return fail("truncated predictive payload");
                break;
            case AdaptiveBlockTransform:
            case AdaptiveLiftingWavelet: {
                int K = (int)(w[base + 12] & 0xFFFFu);
                if (K < 1 || K > 64) return fail("invalid sparse coefficient count");
                if (!std::isfinite(pA) || pA <= 0.0f) return fail("invalid sparse coefficient step");
                int minWords = (K + 1) / 2 + (qbits >= 32 ? K : qBytesToWords(K, qbits));
                if (pWords < minWords) return fail("truncated sparse payload");
                break;
            }
            case AdaptiveGpuTexture:
                if (pWords != 8) return fail("invalid BC4 payload size");
                if (!std::isfinite(pA) || !std::isfinite(pB) || pB <= 0.0f) return fail("invalid BC4 affine parameters");
                break;
            case AdaptiveSymbol: {
                if (symIdx < 0 || symIdx >= dictCount) return fail("symbol index out of range");
                if (transform < 0 || transform > 47) return fail("symbol transform out of range");
                if (!std::isfinite(pA) || !std::isfinite(pB)) return fail("invalid symbol amplitude/bias");
                int K = (int)(w[base + 12] & 0xFFFFu);
                if (K == 0) {
                    if (pWords != 0) return fail("symbol codec without residual must not carry payload");
                    break;
                }
                if (K > 64) return fail("invalid symbol residual coefficient count");
                int idxWords = (K + 1) / 2;
                int minWords = idxWords + (qbits >= 32 ? K : qBytesToWords(K, qbits));
                if (pWords < minWords) return fail("truncated symbol residual payload");
                size_t pStart = runtimeLayout ? (size_t)w[base + 1] : (size_t)poolBase + (size_t)w[base + 1];
                if (pStart + (size_t)pWords > w.size()) return fail("symbol residual range out of bounds");
                for (int j = 0; j < K; ++j) {
                    uint32_t wd = w[pStart + (size_t)(j >> 1)];
                    int ci = (int)((j & 1) ? ((wd >> 16u) & 0xFFFFu) : (wd & 0xFFFFu));
                    if (ci < 0 || ci >= 64) return fail("symbol residual coefficient index out of range");
                }
                if (qbits >= 32) {
                    for (int j = 0; j < K; ++j) {
                        float v = aubits(w[pStart + (size_t)idxWords + j]);
                        if (!std::isfinite(v)) return fail("non-finite symbol residual coefficient");
                    }
                } else {
                    float step = aubits(w[base + 14]);
                    if (!std::isfinite(step) || step <= 0.0f) return fail("invalid symbol residual step");
                    std::vector<int32_t> q;
                    if (!unpackQuantWords(w, (int)(pStart + (size_t)idxWords), pWords - idxWords, K, qbits, q)) return fail("cannot decode symbol residual coefficients");
                }
                break;
            }
            case AdaptiveTensorTrain: {
                int r1 = (int)(w[base + 12] & 0xFFu), r2 = (int)((w[base + 12] >> 8) & 0xFFu);
                if (r1 < 1 || r1 > 4 || r2 < 1 || r2 > 4) return fail("invalid tensor-train ranks");
                if (!std::isfinite(pA) || pA <= 0.0f) return fail("invalid tensor-train scale");
                int coreCount = 4 * r1 + r1 * 4 * r2 + r2 * 4;
                int minWords = qbits >= 32 ? coreCount : qBytesToWords(coreCount, qbits);
                if (pWords < minWords) return fail("truncated tensor-train payload");
                break;
            }
            case AdaptiveDirectFallback:
                if (pWords < 16) return fail("truncated direct fallback payload");
                if (!std::isfinite(pA) || pA <= 0.0f) return fail("invalid direct fallback scale");
                break;
            default: return fail("unhandled adaptive codec");
        }
    }
    return true;
}

bool decodeAdaptiveNode(const AlgorithmData& alg, int nodeIndex, AdaptiveNodeInfo& out) {
    out = AdaptiveNodeInfo();
    const auto& w = alg.gpuWords.empty() ? alg.diskWords : alg.gpuWords;
    if (w.size() < 16 || w[0] != 13u) return false;
    int descBase = (int)w[1], N = (int)w[3];
    if (nodeIndex < 0 || nodeIndex >= N) return false;
    size_t base = (size_t)descBase + (size_t)nodeIndex * 16;
    if (base + 16 > w.size()) return false;
    uint32_t w0 = w[base + 0];
    out.codecId = (int)(w0 & 0xFFu);
    out.decisionCode = (int)((w0 >> 8) & 0xFu);
    out.boundType = (int)((w0 >> 12) & 1u);
    out.flags = (w0 >> 16) & 0xFFFFu;
    out.payloadOffset = (int)w[base + 1];
    out.payloadCount = (int)w[base + 2];
    out.paramA = aubits(w[base + 4]); out.paramB = aubits(w[base + 5]);
    out.localLip = aubits(w[base + 6]);
    out.certifiedBound = aubits(w[base + 7]);
    out.empiricalError = aubits(w[base + 8]);
    out.rmsError = aubits(w[base + 11]);
    out.evalCost = aubits(w[base + 9]);
    out.storageBytes = aubits(w[base + 10]);
    uint32_t w12 = w[base + 12];
    out.coeffCount = (int)(w[base + 13] & 0xFFFFu);
    out.candidateCount = (int)((w[base + 13] >> 16) & 0xFFu);
    out.paretoCount = (int)((w[base + 13] >> 24) & 0xFFu);
    if (out.codecId == AdaptiveSymbol) {
        out.symbolIndex = (int)(w[base + 3] & 0xFFFFu);
        out.transformId = (int)((w[base + 3] >> 16) & 0xFFFFu);
    }
    if (out.codecId == AdaptiveTensorTrain) {
        out.rank1 = (int)(w12 & 0xFFu); out.rank2 = (int)((w12 >> 8) & 0xFFu);
    }
    out.lodLayers = (int)w[10];
    out.hasValidDescriptor = true;
    return true;
}

const char* adaptiveCodecName(int codecId) {
    switch (codecId) {
        case AdaptiveAnalytical: return "analytical";
        case AdaptiveHybrid: return "hybrid";
        case AdaptiveRecursive: return "recursive";
        case AdaptivePredictive: return "predictive";
        case AdaptiveBlockTransform: return "block_transform";
        case AdaptiveGpuTexture: return "gpu_texture";
        case AdaptiveLiftingWavelet: return "lifting_wavelet";
        case AdaptiveSymbol: return "symbol";
        case AdaptiveTensorTrain: return "tensor_train";
        case AdaptiveDirectFallback: return "direct_fallback";
        default: return "unknown";
    }
}

const char* adaptiveDecisionName(int code) {
    switch (code) {
        case AdaptiveDecisionLeaf: return "leaf";
        case AdaptiveDecisionSubdivided: return "subdivided";
        case AdaptiveDecisionParentPredicted: return "parent-predicted leaf";
        case AdaptiveDecisionFallback: return "direct fallback";
        case AdaptiveDecisionBudgetLimited: return "budget-limited leaf";
        case AdaptiveDecisionDepthLimited: return "depth-limited leaf";
        case AdaptiveDecisionPruned: return "pruned";
        default: return "unknown";
    }
}

} // namespace sdfc
