#include <cstdio>
#include "SymbolBuilder.hpp"
#include "Serialization.hpp"
#include "Algorithms.hpp"
#include "../core/Util.hpp"
#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
#include <string>
#include <unordered_map>
#include <limits>
#include <bit>

namespace sdfc {

namespace {

constexpr int kDescWords = 12;
constexpr int kDictWords = 8;
constexpr int kPatchN = 4;
constexpr int kPatchPts = kPatchN * kPatchN * kPatchN;
constexpr int kLatticeN = kPatchN; // node sampling uses the same normalized lattice + interior probes
constexpr int kSamples = kPatchPts;
constexpr int kProbes = 7;
constexpr int kPolyTerms = 10;
constexpr int kCosModes = 27;
constexpr int kResidualMax = 64;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kCoverRatio = 0.5773502691896258f; // sqrt(3)/(kLatticeN-1): true covering radius / half-size

constexpr int kPerm[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};

inline uint32_t fbits(float f) { return std::bit_cast<uint32_t>(f); }
inline float bitsf(uint32_t u) { return std::bit_cast<float>(u); }
inline int8_t qOff(int v) { return (int8_t)std::clamp(v, -127, 127); }
inline float offFloat(int8_t v) { return (float)v / 64.0f; }

inline int coeffWordsFor(int count, int quantBits) {
    if (count <= 0) return 0;
    if (quantBits == 32) return count;
    int per = quantBits == 16 ? 2 : 4;
    return (count + per - 1) / per;
}

bool solveLinear(std::vector<std::vector<double>> A, std::vector<double> b, std::vector<double>& x) {
    int n = (int)b.size();
    if (n <= 0 || (int)A.size() != n) return false;
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = std::fabs(A[col][col]);
        for (int r = col + 1; r < n; ++r) {
            double v = std::fabs(A[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-14 || !std::isfinite(best)) return false;
        if (piv != col) { std::swap(A[piv], A[col]); std::swap(b[piv], b[col]); }
        double inv = 1.0 / A[col][col];
        for (int r = col + 1; r < n; ++r) {
            double f = A[r][col] * inv;
            if (f == 0.0) continue;
            for (int c = col; c < n; ++c) A[r][c] -= f * A[col][c];
            b[r] -= f * b[col];
        }
    }
    x.assign(n, 0.0);
    for (int r = n - 1; r >= 0; --r) {
        double s = b[r];
        for (int c = r + 1; c < n; ++c) s -= A[r][c] * x[c];
        if (std::fabs(A[r][r]) < 1e-14) return false;
        x[r] = s / A[r][r];
        if (!std::isfinite(x[r])) return false;
    }
    return true;
}

inline float dist2(const Vec3& a, const Vec3& b) {
    float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}
inline Vec3 addv(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 subv(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 mulv(const Vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }

inline void latticeU(int s, Vec3& u) {
    int ix = s % kLatticeN;
    int iy = (s / kLatticeN) % kLatticeN;
    int iz = s / (kLatticeN * kLatticeN);
    u = Vec3{-1.0f + 2.0f * (float)ix / (float)(kLatticeN - 1),
             -1.0f + 2.0f * (float)iy / (float)(kLatticeN - 1),
             -1.0f + 2.0f * (float)iz / (float)(kLatticeN - 1)};
}

inline Vec3 signedPermVec(const Vec3& g, int transformId) {
    int perm = std::clamp(transformId, 0, 47) / 8;
    int signs = std::clamp(transformId, 0, 47) % 8;
    float in[3] = {g.x, g.y, g.z};
    Vec3 out;
    out.x = in[kPerm[perm][0]] * ((signs & 1) ? -1.0f : 1.0f);
    out.y = in[kPerm[perm][1]] * ((signs & 2) ? -1.0f : 1.0f);
    out.z = in[kPerm[perm][2]] * ((signs & 4) ? -1.0f : 1.0f);
    return out;
}

inline Vec3 inverseSignedPermVec(const Vec3& y, int transformId) {
    int perm = std::clamp(transformId, 0, 47) / 8;
    int signs = std::clamp(transformId, 0, 47) % 8;
    float in[3] = {y.x, y.y, y.z};
    Vec3 x{};
    auto setComp = [&](int j, float val) { if (j == 0) x.x = val; else if (j == 1) x.y = val; else x.z = val; };
    for (int a = 0; a < 3; ++a) {
        float val = in[a] * ((signs & (1 << a)) ? -1.0f : 1.0f);
        setComp(kPerm[perm][a], val);
    }
    return x;
}

inline Vec3 rotateQuat(const Vec3& b, int qx, int qy, int qz, int qw) {
    float x = (float)(int8_t)qx / 127.0f, y = (float)(int8_t)qy / 127.0f;
    float z = (float)(int8_t)qz / 127.0f, w = (float)(int8_t)qw / 127.0f;
    float len = std::sqrt(x * x + y * y + z * z + w * w);
    if (len < 1e-5f) return b;
    x /= len; y /= len; z /= len; w /= len;
    // t = 2 * cross(q.xyz, b); v = b + w*t + cross(q.xyz, t)
    float tx = 2.0f * (y * b.z - z * b.y);
    float ty = 2.0f * (z * b.x - x * b.z);
    float tz = 2.0f * (x * b.y - y * b.x);
    Vec3 v;
    v.x = b.x + w * tx + (y * tz - z * ty);
    v.y = b.y + w * ty + (z * tx - x * tz);
    v.z = b.z + w * tz + (x * ty - y * tx);
    return v;
}

inline Vec3 applyTransform(const Vec3& u, int transformId, int ox, int oy, int oz,
                           int qx = 0, int qy = 0, int qz = 0, int qw = 127) {
    Vec3 a{u.x + offFloat((int8_t)ox), u.y + offFloat((int8_t)oy), u.z + offFloat((int8_t)oz)};
    Vec3 b = signedPermVec(a, transformId);
    return rotateQuat(b, qx, qy, qz, qw);
}

inline void quatAlign(const Vec3& a, const Vec3& b, int& qx, int& qy, int& qz, int& qw) {
    float la = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    float lb = std::sqrt(b.x * b.x + b.y * b.y + b.z * b.z);
    qx = 0; qy = 0; qz = 0; qw = 127;
    if (la < 1e-5f || lb < 1e-5f) return;
    float ax = a.x / la, ay = a.y / la, az = a.z / la;
    float bx = b.x / lb, by = b.y / lb, bz = b.z / lb;
    float cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
    float dotv = ax * bx + ay * by + az * bz;
    float w = 1.0f + dotv;
    if (w < 1e-5f) {
        // 180-degree rotation around any axis perpendicular to a
        Vec3 axis = std::fabs(ax) < 0.9f ? Vec3{0, -az, ay} : Vec3{-az, 0, ax};
        float l = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
        if (l < 1e-5f) return;
        cx = axis.x / l; cy = axis.y / l; cz = axis.z / l; w = 0.0f;
    }
    float len = std::sqrt(cx * cx + cy * cy + cz * cz + w * w);
    if (len < 1e-5f) return;
    float fx = cx / len, fy = cy / len, fz = cz / len, fw = w / len;
    if (fw < 0.0f) { fx = -fx; fy = -fy; fz = -fz; fw = -fw; }
    qx = (int)std::clamp((int)std::lround(fx * 127.0f), -127, 127);
    qy = (int)std::clamp((int)std::lround(fy * 127.0f), -127, 127);
    qz = (int)std::clamp((int)std::lround(fz * 127.0f), -127, 127);
    qw = (int)std::clamp((int)std::lround(fw * 127.0f), 1, 127);
}

float blockEvalN(const std::vector<float>& c, int N, const Vec3& v) {
    if (N < 2 || c.size() < (size_t)(N * N * N)) return 0.0f;
    float gx = std::clamp((v.x + 1.0f) * 0.5f * (float)(N - 1), 0.0f, (float)(N - 1));
    float gy = std::clamp((v.y + 1.0f) * 0.5f * (float)(N - 1), 0.0f, (float)(N - 1));
    float gz = std::clamp((v.z + 1.0f) * 0.5f * (float)(N - 1), 0.0f, (float)(N - 1));
    int x0 = std::min((int)std::floor(gx), N - 2);
    int y0 = std::min((int)std::floor(gy), N - 2);
    int z0 = std::min((int)std::floor(gz), N - 2);
    float fx = clampf(gx - (float)x0, 0.0f, 1.0f);
    float fy = clampf(gy - (float)y0, 0.0f, 1.0f);
    float fz = clampf(gz - (float)z0, 0.0f, 1.0f);
    auto at = [&](int x, int y, int z) { return c[(size_t)(x + N * (y + N * z))]; };
    float c00 = at(x0, y0, z0) * (1 - fx) + at(x0 + 1, y0, z0) * fx;
    float c10 = at(x0, y0 + 1, z0) * (1 - fx) + at(x0 + 1, y0 + 1, z0) * fx;
    float c01 = at(x0, y0, z0 + 1) * (1 - fx) + at(x0 + 1, y0, z0 + 1) * fx;
    float c11 = at(x0, y0 + 1, z0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1, z0 + 1) * fx;
    float c0 = c00 * (1 - fy) + c10 * fy;
    float c1 = c01 * (1 - fy) + c11 * fy;
    return c0 * (1 - fz) + c1 * fz;
}
float blockEval(const std::vector<float>& c, const Vec3& v) { return blockEvalN(c, kPatchN, v); }

void cosTables(const Vec3& v, float bx[3], float by[3], float bz[3]) {
    float cx = std::cos((kPi * 0.5f) * (v.x + 1.0f));
    float cy = std::cos((kPi * 0.5f) * (v.y + 1.0f));
    float cz = std::cos((kPi * 0.5f) * (v.z + 1.0f));
    bx[0] = 1.0f; bx[1] = cx; bx[2] = 2.0f * cx * cx - 1.0f;
    by[0] = 1.0f; by[1] = cy; by[2] = 2.0f * cy * cy - 1.0f;
    bz[0] = 1.0f; bz[1] = cz; bz[2] = 2.0f * cz * cz - 1.0f;
}

float cosModeBasis(int mode, const Vec3& v) {
    int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
    return std::cos((kPi * 0.5f) * (float)i * (v.x + 1.0f)) *
           std::cos((kPi * 0.5f) * (float)j * (v.y + 1.0f)) *
           std::cos((kPi * 0.5f) * (float)k * (v.z + 1.0f));
}

float cosEvalSparse(const std::vector<float>& coeff, uint32_t mask, const Vec3& v) {
    float bx[3], by[3], bz[3];
    cosTables(v, bx, by, bz);
    float val = 0.0f;
    int ci = 0;
    for (int mode = 0; mode < kCosModes; ++mode) {
        if (((mask >> mode) & 1u) == 0u) continue;
        if (ci >= (int)coeff.size()) break;
        int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
        val += coeff[ci++] * bx[i] * by[j] * bz[k];
    }
    return val;
}

int residualActiveTerms(int count, int layers, int terms) {
    (void)layers;
    if (count <= 0) return 0;
    int tier = std::clamp(terms, 0, 2);
    if (tier <= 0) return std::max(1, (count + 2) / 3);
    if (tier == 1) return std::max(1, (2 * count + 2) / 3);
    return count;
}

// Continuous orthonormal 4-point DCT-II basis on u in [-1,1] (grid t = (u+1)*1.5 in [0,3]).
inline void dctBasis(const Vec3& u, float bx[4], float by[4], float bz[4]) {
    auto fill = [](float coord, float out[4]) {
        float t = (coord + 1.0f) * 1.5f;
        float c = std::cos(0.7853981633974483f * (t + 0.5f));
        const float a0 = 0.5f, a = 0.7071067811865476f;
        out[0] = a0;
        out[1] = a * c;
        out[2] = a * (2.0f * c * c - 1.0f);
        out[3] = a * (4.0f * c * c * c - 3.0f * c);
    };
    fill(u.x, bx); fill(u.y, by); fill(u.z, bz);
}

void dctForward4x4x4(const std::array<float, kPatchPts>& f, std::array<double, kPatchPts>& outCoef) {
    static double C[4][4];
    static bool init = false;
    if (!init) {
        const double alpha[4] = {0.5, 0.7071067811865476, 0.7071067811865476, 0.7071067811865476};
        for (int k = 0; k < 4; ++k)
            for (int i = 0; i < 4; ++i)
                C[k][i] = alpha[k] * std::cos(3.14159265358979323846 / 4.0 * ((double)i + 0.5) * (double)k);
        init = true;
    }
    double a[4][4][4], b[4][4][4];
    for (int z = 0; z < 4; ++z) for (int y = 0; y < 4; ++y) for (int kx = 0; kx < 4; ++kx) {
        double s = 0;
        for (int x = 0; x < 4; ++x) s += C[kx][x] * f[(size_t)(x + 4 * (y + 4 * z))];
        a[kx][y][z] = s;
    }
    for (int z = 0; z < 4; ++z) for (int ky = 0; ky < 4; ++ky) for (int kx = 0; kx < 4; ++kx) {
        double s = 0;
        for (int y = 0; y < 4; ++y) s += C[ky][y] * a[kx][y][z];
        b[kx][ky][z] = s;
    }
    for (int kz = 0; kz < 4; ++kz) for (int ky = 0; ky < 4; ++ky) for (int kx = 0; kx < 4; ++kx) {
        double s = 0;
        for (int z = 0; z < 4; ++z) s += C[kz][z] * b[kx][ky][z];
        outCoef[(size_t)(kx + 4 * (ky + 4 * kz))] = s;
    }
}

float residualEval(const std::vector<float>& coeff, uint64_t mask, int count, int layers, int terms, const Vec3& v) {
    int active = std::min(residualActiveTerms(count, layers, terms), (int)coeff.size());
    if (active <= 0 || mask == 0) return 0.0f;
    float bx[4], by[4], bz[4];
    dctBasis(v, bx, by, bz);
    float val = 0.0f;
    int ci = 0;
    for (int mode = 0; mode < 64; ++mode) {
        if (((mask >> mode) & 1ull) == 0ull) continue;
        if (ci >= active) break;
        int kx = mode & 3, ky = (mode >> 2) & 3, kz = (mode >> 4) & 3;
        val += coeff[(size_t)ci] * bx[kx] * by[ky] * bz[kz];
        ci++;
    }
    return val;
}

void polyBasis(const Vec3& u, double* b) {
    b[0] = 1.0; b[1] = u.x; b[2] = u.y; b[3] = u.z;
    b[4] = u.x * u.x; b[5] = u.x * u.y; b[6] = u.x * u.z;
    b[7] = u.y * u.y; b[8] = u.y * u.z; b[9] = u.z * u.z;
}

float polyEval(const std::vector<float>& c, const Vec3& u) {
    double b[kPolyTerms];
    polyBasis(u, b);
    double v = 0.0;
    int n = std::min((int)c.size(), kPolyTerms);
    for (int k = 0; k < n; ++k) v += (double)c[(size_t)k] * b[k];
    return (float)v;
}

struct Patch {
    std::array<float, kPatchPts> v{};
    std::array<float, kPatchPts> w{};
    float surfaceScore = 0.0f;
};

struct Descriptor {
    std::array<float, 8> d{};
};

Descriptor computeDescriptor(const float* g) {
    Descriptor r;
    double mean = 0, s2 = 0, maxabs = 0, meanabs = 0;
    for (int i = 0; i < kPatchPts; ++i) {
        mean += g[i];
        maxabs = std::max<double>(maxabs, std::fabs(g[i]));
        meanabs += std::fabs(g[i]);
    }
    mean /= kPatchPts; meanabs /= kPatchPts;
    for (int i = 0; i < kPatchPts; ++i) { double d = g[i] - mean; s2 += d * d; }
    double rms = std::sqrt(s2 / kPatchPts);
    double scale = rms > 1e-4 ? rms : 1e-4;
    // Rotation-invariant descriptors (function of gradient magnitude, curvature energy,
    // amplitude ratios and zero-crossing occupancy) for orientation-agnostic shortlisting.
    auto at = [&](int x, int y, int z) -> double {
        x = std::clamp(x, 0, kPatchN - 1); y = std::clamp(y, 0, kPatchN - 1); z = std::clamp(z, 0, kPatchN - 1);
        return g[(size_t)(x + kPatchN * (y + kPatchN * z))];
    };
    double gmagSum = 0, gmagMax = 0, lapSum = 0, lapMax = 0;
    int count = 0;
    for (int z = 0; z < kPatchN; ++z) for (int y = 0; y < kPatchN; ++y) for (int x = 0; x < kPatchN; ++x) {
        double dx = (at(x + 1, y, z) - at(x - 1, y, z)) * 0.75;
        double dy = (at(x, y + 1, z) - at(x, y - 1, z)) * 0.75;
        double dz = (at(x, y, z + 1) - at(x, y, z - 1)) * 0.75;
        double gm = std::sqrt(dx * dx + dy * dy + dz * dz);
        double lap = std::fabs(at(x + 1, y, z) + at(x - 1, y, z) + at(x, y + 1, z) + at(x, y - 1, z) +
                               at(x, y, z + 1) + at(x, y, z - 1) - 6.0 * at(x, y, z));
        gmagSum += gm; gmagMax = std::max(gmagMax, gm);
        lapSum += lap; lapMax = std::max(lapMax, lap);
        count++;
    }
    gmagSum /= std::max(1, count); lapSum /= std::max(1, count);
    bool pos = false, neg = false;
    for (int i = 0; i < kPatchPts; ++i) { if (g[i] > 1e-5f) pos = true; if (g[i] < -1e-5f) neg = true; }
    r.d[0] = (float)(mean / scale);
    r.d[1] = (float)rms;
    r.d[2] = (float)(maxabs / scale);
    r.d[3] = (float)(meanabs / scale);
    r.d[4] = (float)(gmagSum / scale);
    r.d[5] = (float)(gmagMax / scale);
    r.d[6] = (float)(lapSum / scale);
    r.d[7] = (pos && neg) ? 1.0f : 0.0f;
    return r;
}

float descDistance(const Descriptor& a, const Descriptor& b) {
    static const float wt[8] = {0.6f, 0.35f, 0.7f, 0.7f, 1.0f, 0.8f, 0.7f, 0.6f};
    float s = 0;
    for (int i = 0; i < 8; ++i) s += wt[i] * std::fabs(a.d[i] - b.d[i]);
    return s;
}

struct DictSymbol {
    int family = SymbolFamilyBlock;
    std::vector<int32_t> q;
    std::vector<float> coeff;
    std::vector<float> matchGrid; // 64 samples used for fast transform matching
    uint32_t mask = 0;
    float step = 1.0f;
    float lip = 0.0f;
    float error = 0.0f;
    int trainingCount = 0;
    int usage = 0;
    int originalIndex = 0;
    Descriptor desc;
    Vec3 grad{};
    float mean = 0.0f;
    Vec3 zeroOffset{};
    bool alive = true;
};

struct Sample {
    Vec3 u{};
    float ref = 0.0f;
    float parent = 0.0f;
    float residual = 0.0f;
    float weight = 1.0f;
    bool boundary = false;
    bool probe = false;
};

struct Probe {
    Vec3 u{};
    Vec3 world{};
    Vec3 refGrad{};
    Vec3 parentGrad{};
    float weight = 1.0f;
};

struct NodeSamples {
    Vec3 center{};
    float half = 1.0f;
    int depth = 0;
    std::vector<Sample> samples; // 64 lattice + 7 probes
    std::vector<Probe> probes;
    std::array<float, kPatchPts> targetNorm{};
    std::array<float, kPatchPts> latticeWeight{};
    Descriptor desc;
    float minV = 1e9f, maxV = -1e9f, minAbs = 1e9f;
    float weightedNormRms = 0.0f;
    Vec3 targetGrad{};
    float targetMean = 0.0f;
    Vec3 targetZeroOffset{};
};

struct Model {
    int kind = SymbolModelPoly;
    int symIndex = -1;
    int transformId = 0;
    int offX = 0, offY = 0, offZ = 0;
    int qx = 0, qy = 0, qz = 0, qw = 127;
    int ampByte = 64;
    int residualKind = SymbolResidualNone;
    int residualLayers = 0;
    uint64_t residualMask = 0;
    int coeffCount = 0;
    std::vector<int32_t> q;
    std::vector<float> coeff; // decoded residual/fallback coefficients (normalized units)
    float step = 1.0f;
    float lip = 0.0f;
    float empError = 0.0f, rmsError = 0.0f, boundaryError = 0.0f;
    float normalMeanDeg = 0.0f, gradDev = 0.0f;
    float evalCost = 0.0f;
    float fieldLip = 1.0f;
    uint32_t flags = 0;
    int decisionCode = SymbolDecisionLeaf;
    int candidateCount = 0, shortlistCount = 0;
    float bytes = 0.0f;
    float objective = 0.0f;
    bool hardValid = false, validLeaf = false;
};

struct BuildNode {
    Vec3 center{};
    float half = 0.0f;
    int parent = -1;
    int firstChild = -1;
    int depth = 0;
    bool leaf = true;
    bool depthLimited = false, budgetLimited = false;
    Model model;
    float empError = 0.0f, rmsError = 0.0f, certifiedBound = 0.0f;
    float parentEmpError = 0.0f, parentCertBound = 0.0f;
    float totalLip = 0.0f;
    float evalCost = 0.0f, fieldLip = 1.0f;
    float boundaryError = 0.0f;
    float minAbsSample = 0.0f;
    uint32_t flags = 0;
    int boundType = 1;
    int candidateCount = 0, shortlistCount = 0;
    int decisionCode = SymbolDecisionLeaf;
};

struct Builder {
    GpuReference& ref;
    const CompressionConfig& cfg;
    const SymmetryInfo& sym;
    const SpectralInfo& spectral;
    SymbolBuildResult& out;

    int maxDepth = 6, maxLods = 5;
    std::vector<int> lodDepth;
    float targetErr = 0.004f;
    float normalTargetDeg = 25.0f;
    int quantBits = 16;
    int64_t memoryBudget = 6 * 1024 * 1024;
    int nodeLimit = 60000;
    float blendDelta = 0.04f;
    double Lref = 1.0;
    bool timeAborted = false;
    bool budgetExhausted = false;
    bool optimizeTimeExceeded = false;
    std::string globalStatus = "bounded_greedy";
    uint64_t candidateEvals = 0;
    uint64_t patchCount = 0;
    double tStart = 0.0, tFit = 0.0, tOptimize = 0.0;
    double spectralScale = 1.0;

    double wE = 1.0, wS = 0.6, wC = 0.2, wB = 0.2; // wS includes memory weight

    std::vector<BuildNode> nodes;
    std::vector<DictSymbol> dicts;
    int splitCount = 0, mergedCount = 0, prunedCount = 0, reassignCount = 0;
    int64_t projectedFixedBytes = 0;
    uint64_t projectedCoeffWords = 0;
    int64_t projectedDictBytes = 0;
    int totalCandidatesCap = 0;

    Builder(GpuReference& r, const CompressionConfig& c, const SymmetryInfo& s,
            const SpectralInfo& sp, SymbolBuildResult& o)
        : ref(r), cfg(c), sym(s), spectral(sp), out(o) {
        maxDepth = std::clamp(cfg.symbolMaxDepth > 0 ? cfg.symbolMaxDepth : cfg.maxOctreeDepth, 1, 8);
        maxLods = std::clamp(cfg.maxLods, 1, maxDepth + 1);
        if (maxLods <= 1) lodDepth = {maxDepth};
        else {
            // The coarse root model is a dense coarse block; keep LOD0 at the root and put
            // intermediate LOD cutoffs progressively near the finer depths so error is
            // non-increasing across LODs (e.g. depths 0,3,4,5,6 for maxDepth=6,maxLods=5).
            lodDepth.resize(maxLods);
            lodDepth[0] = 0;
            for (int k = 1; k < maxLods; ++k)
                lodDepth[k] = std::max(1, maxDepth - (maxLods - 1 - k));
            for (int k = 1; k < maxLods; ++k)
                lodDepth[k] = std::clamp(std::max(lodDepth[k], lodDepth[k - 1] + 1), 0, std::max(maxDepth, maxLods - 1));
            if (lodDepth.back() > maxDepth) lodDepth.back() = maxDepth;
        }
        targetErr = std::max(1e-5f, cfg.symbolErrorTarget);
        normalTargetDeg = std::max(1.0f, cfg.symbolNormalErrorTarget);
        quantBits = cfg.symbolQuantBits;
        if (quantBits != 8 && quantBits != 16 && quantBits != 32) quantBits = 16;
        memoryBudget = cfg.symbolMemoryBudgetBytes > 0 ? cfg.symbolMemoryBudgetBytes : (int64_t)1 << 60;
        nodeLimit = std::max(1, cfg.symbolMaxNodes);
        blendDelta = cfg.symbolBlendDelta;
        wE = cfg.symbolWeightError; wS = cfg.symbolWeightStorage; wB = cfg.symbolWeightBoundary;
        wS += cfg.symbolWeightMemory; wC = cfg.symbolWeightEval;
        if (cfg.symbolParetoSelection == "accuracy") { wE *= 3.0; wS *= 0.4; wC *= 0.5; wB *= 0.7; }
        else if (cfg.symbolParetoSelection == "size") { wS *= 3.0; wE *= 0.5; wC *= 0.5; wB *= 0.5; }
        else if (cfg.symbolParetoSelection == "speed") { wC *= 3.0; wE *= 0.5; wS *= 0.5; }
        else if (cfg.symbolParetoSelection == "memory") { wS *= 2.5; wC *= 0.5; wE *= 0.5; }
        if (spectral.enabled && spectral.fftComputed) {
            spectralScale = std::clamp(1.0 - 0.35 * (spectral.spectralCentroid + spectral.highFreqRatio), 0.45, 1.0);
        }
        computeLref();
    }

    void computeLref() {
        const auto& grid = ref.gridHostCache;
        int dim = ref.gridDim;
        if (dim < 2 || grid.size() != (size_t)dim * dim * dim) return;
        float h = (ref.gridMax.x - ref.gridMin.x) / (float)(dim - 1);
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

    int64_t fixedBytesPerNode() const { return 52 + 6 * maxLods + kDescWords * 4; }
    int modelCoeffWords(const Model& m) const {
        int w = coeffWordsFor(m.coeffCount, quantBits);
        if ((m.kind == SymbolModelDictBlock || m.kind == SymbolModelDictCosine) &&
            m.residualKind == SymbolResidualCosine && m.coeffCount > 0) w += 2; // 64-bit residual mode mask header
        return w;
    }
    int64_t dictEntryBytes(const DictSymbol& s) const {
        return kDictWords * 4 + (int64_t)coeffWordsFor((int)s.coeff.size(), quantBits) * 4;
    }
    int64_t projectedTotalBytes(uint64_t addFixedNodes = 0, uint64_t addCoeffWords = 0, bool addDict = false) const {
        int64_t dictB = projectedDictBytes;
        if (addDict) {
            for (const auto& d : dicts) if (d.alive) dictB += dictEntryBytes(d);
        }
        return 1024 + projectedFixedBytes + (int64_t)addFixedNodes * fixedBytesPerNode() + dictB +
               (int64_t)(projectedCoeffWords + addCoeffWords) * 4 + 64;
    }

    // ---------------- CPU evaluator (must match symbol_field.glsl) ----------------
    float evalModelNorm(const Model& m, const Vec3& u, const std::vector<DictSymbol>& dictRef) const {
        Vec3 v = applyTransform(u, m.transformId, m.offX, m.offY, m.offZ, m.qx, m.qy, m.qz, m.qw);
        float amp = (float)m.ampByte / 64.0f;
        float val = 0.0f;
        if (m.kind == SymbolModelDictBlock || m.kind == SymbolModelDictCosine) {
            if (m.symIndex >= 0 && m.symIndex < (int)dictRef.size()) {
                const auto& d = dictRef[(size_t)m.symIndex];
                float f = d.family == SymbolFamilyBlock ? blockEval(d.coeff, v) : cosEvalSparse(d.coeff, d.mask, v);
                val += amp * f;
            }
        } else if (m.kind == SymbolModelLocalBlock) {
            val += blockEval(m.coeff, v);
        } else if (m.kind == SymbolModelRootBlock) {
            int N = m.coeff.size() >= 4096 ? 16 : 8;
            val += blockEvalN(m.coeff, N, v);
        } else if (m.kind == SymbolModelPoly) {
            val += polyEval(m.coeff, v);
        }
        if (m.residualKind == SymbolResidualCosine && m.residualLayers > 0 && m.coeffCount > 0) {
            // Residual coefficients live in m.coeff after symbol/fallback terms; for dictionary
            // models m.coeff holds only residual coefficients.
            if (m.kind == SymbolModelDictBlock || m.kind == SymbolModelDictCosine) {
                val += residualEval(m.coeff, m.residualMask, m.coeffCount, m.residualLayers, 2, u);
            }
        }
        return val;
    }

    float modelEvalWorld(const Model& m, const Vec3& center, float half, const Vec3& p,
                         const std::vector<DictSymbol>& dictRef) const {
        Vec3 u{(p.x - center.x) / std::max(half, 1e-8f),
               (p.y - center.y) / std::max(half, 1e-8f),
               (p.z - center.z) / std::max(half, 1e-8f)};
        return half * evalModelNorm(m, u, dictRef);
    }

    // ---------------- Patch extraction and dictionary training ----------------
    std::vector<Patch> extractPatches() {
        std::vector<Patch> patches;
        Vec3 gridMin = ref.gridMin, gridMax = ref.gridMax;
        if (ref.gridHostCache.empty()) return patches;
        int maxPatches = std::max(0, cfg.symbolMaxPatches);
        if (maxPatches == 0) return patches;
        int minD = std::clamp(cfg.symbolPatchMinDepth, 1, 6);
        int maxD = std::clamp(cfg.symbolPatchMaxDepth, minD, std::min(6, std::max(minD, maxDepth)));
        size_t hardCap = (size_t)maxPatches * 6;
        for (int d = minD; d <= maxD; ++d) {
            int n = 1 << d;
            Vec3 side = subv(gridMax, gridMin);
            Vec3 cell{side.x / n, side.y / n, side.z / n};
            float half = cell.x * 0.5f;
            if (half < 1e-6f) continue;
            for (int iz = 0; iz < n; ++iz) {
                for (int iy = 0; iy < n; ++iy) {
                    for (int ix = 0; ix < n; ++ix) {
                        if (patches.size() >= hardCap) break;
                        Vec3 center{gridMin.x + ((float)ix + 0.5f) * cell.x,
                                    gridMin.y + ((float)iy + 0.5f) * cell.y,
                                    gridMin.z + ((float)iz + 0.5f) * cell.z};
                        float cv = ref.sampleGridCPU(center);
                        if (std::fabs(cv) > 2.15f * half) continue;
                        Patch p;
                        bool hasNear = false;
                        for (int s = 0; s < kPatchPts; ++s) {
                            Vec3 u; latticeU(s, u);
                            Vec3 pw{center.x + u.x * half, center.y + u.y * half, center.z + u.z * half};
                            float val = ref.sampleGridCPU(pw);
                            float norm = std::clamp(val / half, -2.5f, 2.5f);
                            p.v[(size_t)s] = norm;
                            p.w[(size_t)s] = 1.0f + 4.0f * std::exp(-3.0f * std::fabs(norm));
                            if (std::fabs(val) <= 1.2f * half) hasNear = true;
                        }
                        if (!hasNear) continue;
                        // Translation-normalize the training patch: estimate the local zero-plane
                        // offset from mean/gradient and resample with the patch centered on it.
                        double mean = 0, gx = 0, gy = 0, gz = 0;
                        int ng = 0;
                        for (int sz = 0; sz < kPatchN; ++sz) for (int sy = 0; sy < kPatchN; ++sy) for (int sx = 0; sx < kPatchN; ++sx) {
                            int id = sx + kPatchN * (sy + kPatchN * sz);
                            mean += p.v[(size_t)id];
                            if (sx + 1 < kPatchN) gx += p.v[(size_t)(id + 1)] - p.v[(size_t)id];
                            if (sy + 1 < kPatchN) gy += p.v[(size_t)(id + kPatchN)] - p.v[(size_t)id];
                            if (sz + 1 < kPatchN) gz += p.v[(size_t)(id + kPatchN * kPatchN)] - p.v[(size_t)id];
                            ng++;
                        }
                        mean /= ng; gx /= ng; gy /= ng; gz /= ng;
                        // gradient from forward differences: multiply by (N-1)/2 * 1? spacing du=2/3;
                        double du = 2.0 / (double)(kPatchN - 1);
                        gx /= du; gy /= du; gz /= du;
                        double gl2 = gx * gx + gy * gy + gz * gz;
                        Vec3 shift{0, 0, 0};
                        if (gl2 > 1e-6) {
                            shift = Vec3{(float)(-mean * gx / gl2), (float)(-mean * gy / gl2), (float)(-mean * gz / gl2)};
                            float sl = std::sqrt(shift.x * shift.x + shift.y * shift.y + shift.z * shift.z);
                            if (sl > 1.0f) shift = mulv(shift, 1.0f / sl);
                        }
                        Vec3 scenter{center.x + shift.x * half, center.y + shift.y * half, center.z + shift.z * half};
                        double sumNear = 0.0;
                        for (int s = 0; s < kPatchPts; ++s) {
                            Vec3 u; latticeU(s, u);
                            Vec3 pw{scenter.x + u.x * half, scenter.y + u.y * half, scenter.z + u.z * half};
                            float val = ref.sampleGridCPU(pw);
                            float norm = std::clamp(val / half, -2.5f, 2.5f);
                            p.v[(size_t)s] = norm;
                            p.w[(size_t)s] = 1.0f + 4.0f * std::exp(-3.0f * std::fabs(norm));
                            sumNear += p.w[(size_t)s] * std::exp(-std::fabs(norm));
                        }
                        p.surfaceScore = (float)sumNear;
                        patches.push_back(std::move(p));
                    }
                    if (patches.size() >= hardCap) break;
                }
                if (patches.size() >= hardCap) break;
            }
            if (patches.size() >= hardCap) break;
        }
        if (patches.empty()) {
            Patch p;
            Vec3 center = mulv(addv(gridMin, gridMax), 0.5f);
            float half = std::max((gridMax.x - gridMin.x) * 0.5f, 1e-3f);
            for (int s = 0; s < kPatchPts; ++s) {
                Vec3 u; latticeU(s, u);
                float val = ref.sampleGridCPU(addv(center, mulv(u, half)));
                float norm = std::clamp(val / half, -2.5f, 2.5f);
                p.v[(size_t)s] = norm;
                p.w[(size_t)s] = 1.0f + 4.0f * std::exp(-3.0f * std::fabs(norm));
            }
            p.surfaceScore = 1.0f;
            patches.push_back(p);
        }
        if ((int)patches.size() > maxPatches) {
            std::vector<Patch> sampled;
            sampled.reserve((size_t)maxPatches);
            for (int i = 0; i < maxPatches; ++i) {
                size_t idx = (size_t)((double)i * (double)patches.size() / (double)maxPatches);
                if (idx >= patches.size()) idx = patches.size() - 1;
                sampled.push_back(patches[idx]);
            }
            patches.swap(sampled);
        }
        return patches;
    }

    float patchDistance(const Patch& p, const std::array<float, kPatchPts>& c) const {
        double s = 0;
        for (int i = 0; i < kPatchPts; ++i) {
            double d = (double)p.v[(size_t)i] - (double)c[(size_t)i];
            s += (double)p.w[(size_t)i] * d * d;
        }
        return (float)s;
    }

    void quantizeValues(const std::vector<float>& vals, float step, std::vector<int32_t>& q,
                        std::vector<float>& dec) const {
        q.clear(); dec.clear();
        q.reserve(vals.size()); dec.reserve(vals.size());
        if (quantBits == 32) {
            for (float v : vals) dec.push_back(v);
            return;
        }
        int maxQ = quantBits == 16 ? 32767 : 127;
        for (float v : vals) {
            long long qi = std::llround((double)v / (double)step);
            qi = std::clamp<long long>(qi, -maxQ, maxQ);
            q.push_back((int32_t)qi);
            dec.push_back((float)qi * step);
        }
    }

    float chooseStep(const std::vector<float>& vals) const {
        if (quantBits == 32) return 1.0f;
        float m = 0.0f;
        for (float v : vals) m = std::max(m, std::fabs(v));
        int maxQ = quantBits == 16 ? 32767 : 127;
        return std::max(m / (float)maxQ, 1e-7f);
    }

    void finalizeDictSymbol(DictSymbol& s) {
        Descriptor desc = computeDescriptor(s.matchGrid.data());
        s.desc = desc;
        // average gradient of the normalized symbol grid (central differences over the 4^3 grid)
        double gx = 0, gy = 0, gz = 0;
        int n = 0;
        for (int z = 1; z < kPatchN - 1; ++z) for (int y = 1; y < kPatchN - 1; ++y) for (int x = 1; x < kPatchN - 1; ++x) {
            auto at = [&](int xx, int yy, int zz) { return s.matchGrid[(size_t)(xx + kPatchN * (yy + kPatchN * zz))]; };
            gx += at(x + 1, y, z) - at(x - 1, y, z);
            gy += at(x, y + 1, z) - at(x, y - 1, z);
            gz += at(x, y, z + 1) - at(x, y, z - 1);
            n++;
        }
        if (n > 0) {
            float inv = 0.75f / (float)n; // grid spacing du = 2/3; central diff (f+ - f-) / (2*du) = *0.75
            s.grad = Vec3{(float)(gx * inv), (float)(gy * inv), (float)(gz * inv)};
        }
        double mm = 0;
        for (float v : s.matchGrid) mm += v;
        s.mean = (float)(mm / (double)std::max<size_t>(1, s.matchGrid.size()));
        if (s.grad.x * s.grad.x + s.grad.y * s.grad.y + s.grad.z * s.grad.z < 1e-10f) s.grad = Vec3{1, 0, 0};
        float gl2 = s.grad.x * s.grad.x + s.grad.y * s.grad.y + s.grad.z * s.grad.z;
        s.zeroOffset = Vec3{-s.mean * s.grad.x / gl2, -s.mean * s.grad.y / gl2, -s.mean * s.grad.z / gl2};
    }

    void addBlockSymbol(const std::array<float, kPatchPts>& centroid, int trainCount) {
        DictSymbol s;
        s.family = SymbolFamilyBlock;
        s.trainingCount = trainCount;
        std::vector<float> vals(centroid.begin(), centroid.end());
        float step = chooseStep(vals);
        s.step = step;
        quantizeValues(vals, step, s.q, s.coeff);
        s.mask = 0;
        s.matchGrid = s.coeff;
        float maxDiff = 0.0f;
        float maxSlope[3] = {0, 0, 0};
        for (int z = 0; z < kPatchN; ++z) for (int y = 0; y < kPatchN; ++y) for (int x = 0; x < kPatchN; ++x) {
            int idx = x + kPatchN * (y + kPatchN * z);
            float v = s.coeff[(size_t)idx];
            if (x + 1 < kPatchN) maxSlope[0] = std::max(maxSlope[0], std::fabs(s.coeff[(size_t)(idx + 1)] - v) * 1.5f);
            if (y + 1 < kPatchN) maxSlope[1] = std::max(maxSlope[1], std::fabs(s.coeff[(size_t)(idx + kPatchN)] - v) * 1.5f);
            if (z + 1 < kPatchN) maxSlope[2] = std::max(maxSlope[2], std::fabs(s.coeff[(size_t)(idx + kPatchN * kPatchN)] - v) * 1.5f);
            maxDiff = std::max(maxDiff, std::fabs(s.coeff[(size_t)idx] - centroid[(size_t)idx]));
        }
        s.lip = std::sqrt(maxSlope[0] * maxSlope[0] + maxSlope[1] * maxSlope[1] + maxSlope[2] * maxSlope[2]) * 1.05f + 1e-4f;
        s.error = maxDiff;
        finalizeDictSymbol(s);
        dicts.push_back(std::move(s));
    }

    void addCosineSymbol(const std::array<float, kPatchPts>& centroid, int trainCount) {
        int K = std::clamp(cfg.symbolMaxCoeffs, 1, kCosModes);
        K = std::max(1, (int)std::lround((double)K * spectralScale));
        std::vector<int> modeIdx(kCosModes);
        for (int m = 0; m < kCosModes; ++m) modeIdx[(size_t)m] = m;
        // initial full 27-mode weighted LS in cosine basis
        std::vector<std::vector<double>> A(kCosModes, std::vector<double>(kCosModes, 0.0));
        std::vector<double> rhs(kCosModes, 0.0);
        std::vector<double> phi(kCosModes);
        std::array<double, kPatchPts> w{};
        double wsum = 0;
        for (int i = 0; i < kPatchPts; ++i) {
            double wi = 1.0 + 4.0 * std::exp(-3.0 * std::fabs((double)centroid[(size_t)i]));
            w[(size_t)i] = wi;
            wsum += wi;
        }
        for (int i = 0; i < kPatchPts; ++i) {
            Vec3 u; latticeU(i, u);
            for (int m = 0; m < kCosModes; ++m) phi[(size_t)m] = cosModeBasis(modeIdx[(size_t)m], u);
            double wi = w[(size_t)i];
            double y = centroid[(size_t)i];
            for (int a = 0; a < kCosModes; ++a) {
                rhs[(size_t)a] += wi * phi[(size_t)a] * y;
                for (int b = a; b < kCosModes; ++b) A[(size_t)a][(size_t)b] += wi * phi[(size_t)a] * phi[(size_t)b];
            }
        }
        for (int a = 0; a < kCosModes; ++a) {
            for (int b = 0; b < a; ++b) A[(size_t)a][(size_t)b] = A[(size_t)b][(size_t)a];
            A[(size_t)a][(size_t)a] += 1e-7 * wsum;
        }
        std::vector<double> full;
        if (!solveLinear(A, rhs, full)) {
            full.assign(kCosModes, 0.0);
            full[0] = 0.0;
            for (int i = 0; i < kPatchPts; ++i) full[0] += centroid[(size_t)i] / kPatchPts;
        }
        // rank modes by weighted coefficient energy and select K
        std::vector<std::pair<double, int>> rank;
        for (int m = 0; m < kCosModes; ++m) {
            double e = 0;
            for (int i = 0; i < kPatchPts; ++i) {
                Vec3 u; latticeU(i, u);
                double b = cosModeBasis(modeIdx[(size_t)m], u);
                e += w[(size_t)i] * b * b;
            }
            rank.push_back({std::fabs(full[(size_t)m]) * std::sqrt(std::max(e, 1e-12)), m});
        }
        std::sort(rank.begin(), rank.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::vector<int> chosen;
        for (int i = 0; i < K && i < (int)rank.size(); ++i) chosen.push_back(rank[(size_t)i].second);
        std::sort(chosen.begin(), chosen.end());
        // refit on selected modes only
        int kk = (int)chosen.size();
        std::vector<std::vector<double>> B(kk, std::vector<double>(kk, 0.0));
        std::vector<double> br(kk, 0.0);
        for (int i = 0; i < kPatchPts; ++i) {
            Vec3 u; latticeU(i, u);
            for (int a = 0; a < kk; ++a) phi[(size_t)a] = cosModeBasis(chosen[(size_t)a], u);
            double wi = w[(size_t)i], y = centroid[(size_t)i];
            for (int a = 0; a < kk; ++a) {
                br[(size_t)a] += wi * phi[(size_t)a] * y;
                for (int b = a; b < kk; ++b) B[(size_t)a][(size_t)b] += wi * phi[(size_t)a] * phi[(size_t)b];
            }
        }
        for (int a = 0; a < kk; ++a) {
            for (int b = 0; b < a; ++b) B[(size_t)a][(size_t)b] = B[(size_t)b][(size_t)a];
            B[(size_t)a][(size_t)a] += 1e-7 * wsum;
        }
        std::vector<double> sel;
        if (!solveLinear(B, br, sel)) {
            sel.clear();
            for (int m : chosen) sel.push_back(full[(size_t)m]);
        }
        DictSymbol s;
        s.family = SymbolFamilyCosine;
        s.trainingCount = trainCount;
        s.mask = 0;
        for (int m : chosen) s.mask |= (1u << m);
        std::vector<float> vals;
        for (double v : sel) vals.push_back((float)v);
        s.step = chooseStep(vals);
        quantizeValues(vals, s.step, s.q, s.coeff);
        s.matchGrid.resize(kPatchPts);
        for (int i = 0; i < kPatchPts; ++i) {
            Vec3 u; latticeU(i, u);
            s.matchGrid[(size_t)i] = cosEvalSparse(s.coeff, s.mask, u);
        }
        double lipSum = 0;
        for (int a = 0; a < kk; ++a) {
            int mode = chosen[(size_t)a];
            int i = mode % 3, j = (mode / 3) % 3, k = (mode / 9) % 3;
            double freq = std::sqrt((double)i * i + (double)j * j + (double)k * k);
            lipSum += std::fabs((double)s.coeff[(size_t)a]) * (kPi * 0.5) * freq;
        }
        s.lip = (float)lipSum * 1.03f + 1e-4f;
        float mx = 0.0f;
        for (int i = 0; i < kPatchPts; ++i) mx = std::max(mx, std::fabs(s.matchGrid[(size_t)i] - centroid[(size_t)i]));
        s.error = mx;
        finalizeDictSymbol(s);
        dicts.push_back(std::move(s));
    }

    void trainDictionary(std::vector<Patch>& patches) {
        out.patchCount = (uint64_t)patches.size();
        patchCount = (uint64_t)patches.size();
        dicts.clear();
        int maxSymbols = std::max(0, cfg.symbolMaxSymbols);
        if (maxSymbols == 0 || patches.empty()) return;
        std::vector<int> fams;
        if (cfg.symbolEnableBlockFamily) fams.push_back(SymbolFamilyBlock);
        if (cfg.symbolEnableCosineFamily) fams.push_back(SymbolFamilyCosine);
        if (fams.empty()) return;
        if ((int)fams.size() > maxSymbols) fams.resize((size_t)maxSymbols);
        int Ktarget = std::max(1, maxSymbols / (int)fams.size());
        Ktarget = std::min(Ktarget, (int)patches.size());
        int K = Ktarget <= 2 ? Ktarget : std::max(1, (Ktarget + 1) / 2);
        std::vector<std::array<float, kPatchPts>> centers;
        // deterministic farthest-first initialization from the most surface-centered patch
        int first = 0;
        double bestScore = -1.0;
        for (int i = 0; i < (int)patches.size(); ++i) {
            if (patches[(size_t)i].surfaceScore > bestScore) { bestScore = patches[(size_t)i].surfaceScore; first = i; }
        }
        centers.push_back(patches[(size_t)first].v);
        std::vector<float> minDist(patches.size(), 1e30f);
        for (int i = 0; i < (int)patches.size(); ++i) minDist[(size_t)i] = patchDistance(patches[(size_t)i], centers.back());
        while ((int)centers.size() < K) {
            int best = -1; float bd = -1.0f;
            for (int i = 0; i < (int)patches.size(); ++i) {
                if (minDist[(size_t)i] > bd) { bd = minDist[(size_t)i]; best = i; }
            }
            if (best < 0) break;
            centers.push_back(patches[(size_t)best].v);
            for (int i = 0; i < (int)patches.size(); ++i)
                minDist[(size_t)i] = std::min(minDist[(size_t)i], patchDistance(patches[(size_t)i], centers.back()));
        }
        auto runKMeans = [&](int iters) {
            int KK = (int)centers.size();
            std::vector<int> assign(patches.size(), -1);
            for (int it = 0; it < iters; ++it) {
                bool changed = false;
                std::vector<std::array<double, kPatchPts>> acc(KK), wacc(KK);
                for (auto& a : acc) a.fill(0.0);
                for (auto& a : wacc) a.fill(0.0);
                std::vector<int> load(KK, 0);
                for (int i = 0; i < (int)patches.size(); ++i) {
                    int best = 0; float bd = 1e30f;
                    for (int c = 0; c < KK; ++c) {
                        float d = patchDistance(patches[(size_t)i], centers[(size_t)c]);
                        if (d < bd - 1e-9f || (std::fabs(d - bd) <= 1e-9f && load[(size_t)c] < load[(size_t)best])) {
                            bd = d; best = c;
                        }
                    }
                    load[(size_t)best]++;
                    if (assign[(size_t)i] != best) { assign[(size_t)i] = best; changed = true; }
                    for (int s = 0; s < kPatchPts; ++s) {
                        // Plain cluster mean per lattice coordinate (weighting by value-dependent
                        // surface weights here would bias centroids toward zero and blur patterns).
                        acc[(size_t)best][(size_t)s] += patches[(size_t)i].v[(size_t)s];
                        wacc[(size_t)best][(size_t)s] += 1.0;
                    }
                }
                for (int c = 0; c < KK; ++c) {
                    for (int s = 0; s < kPatchPts; ++s) {
                        double ws = wacc[(size_t)c][(size_t)s];
                        if (ws > 1e-12) centers[(size_t)c][(size_t)s] = (float)(acc[(size_t)c][(size_t)s] / ws);
                    }
                }
                if (!changed) break;
            }
        };
        runKMeans(std::max(1, cfg.symbolDiscoveryIters));
        // Adaptive growth: split highest-SSE cluster until target capacity or budget.
        while ((int)centers.size() < Ktarget && !patches.empty()) {
            int KK = (int)centers.size();
            std::vector<int> assign(patches.size(), 0);
            std::vector<double> sse(KK, 0.0);
            std::vector<std::vector<int>> members(KK);
            for (int i = 0; i < (int)patches.size(); ++i) {
                int best = 0; float bd = 1e30f;
                for (int c = 0; c < KK; ++c) {
                    float d = patchDistance(patches[(size_t)i], centers[(size_t)c]);
                    if (d < bd) { bd = d; best = c; }
                }
                assign[(size_t)i] = best;
                sse[(size_t)best] += bd;
                members[(size_t)best].push_back(i);
            }
            int splitIdx = -1; double bestSSE = -1.0;
            for (int c = 0; c < KK; ++c) {
                if (members[(size_t)c].size() >= 2 && sse[(size_t)c] > bestSSE) { bestSSE = sse[(size_t)c]; splitIdx = c; }
            }
            if (splitIdx < 0) break;
            // choose two deterministic seeds: farthest from centroid, then farthest from it
            const auto& mem = members[(size_t)splitIdx];
            int seedA = mem[0]; float bestD = -1.0f;
            for (int idx : mem) {
                float d = patchDistance(patches[(size_t)idx], centers[(size_t)splitIdx]);
                if (d > bestD) { bestD = d; seedA = idx; }
            }
            int seedB = mem[0]; bestD = -1.0f;
            for (int idx : mem) {
                float d = patchDistance(patches[(size_t)idx], patches[(size_t)seedA].v);
                if (d > bestD) { bestD = d; seedB = idx; }
            }
            if (seedA == seedB) break;
            centers[(size_t)splitIdx] = patches[(size_t)seedA].v;
            centers.push_back(patches[(size_t)seedB].v);
            splitCount++;
            runKMeans(std::max(1, cfg.symbolDiscoveryIters / 2));
        }
        // final global refinement
        runKMeans(std::max(1, cfg.symbolDiscoveryIters));
        // collect final assignments and counts
        int KK = (int)centers.size();
        std::vector<int> counts(KK, 0);
        for (int i = 0; i < (int)patches.size(); ++i) {
            int best = 0; float bd = 1e30f;
            for (int c = 0; c < KK; ++c) {
                float d = patchDistance(patches[(size_t)i], centers[(size_t)c]);
                if (d < bd - 1e-9f || (std::fabs(d - bd) <= 1e-9f && counts[(size_t)c] < counts[(size_t)best])) {
                    bd = d; best = c;
                }
            }
            counts[(size_t)best]++;
        }
        for (int c = 0; c < KK; ++c) {
            if (counts[(size_t)c] <= 0) continue;
            for (int fam : fams) {
                if (fam == SymbolFamilyBlock) addBlockSymbol(centers[(size_t)c], counts[(size_t)c]);
                else addCosineSymbol(centers[(size_t)c], counts[(size_t)c]);
            }
        }
        // duplicate quantized entries can be merged immediately (count recorded now.)
        int before = (int)dicts.size();
        for (int i = 0; i < (int)dicts.size(); ++i) {
            if (!dicts[(size_t)i].alive) continue;
            for (int j = i + 1; j < (int)dicts.size(); ++j) {
                if (!dicts[(size_t)j].alive) continue;
                const auto& a = dicts[(size_t)i];
                const auto& b = dicts[(size_t)j];
                if (a.family != b.family || a.mask != b.mask || a.q.size() != b.q.size()) continue;
                if (fbits(a.step) != fbits(b.step)) continue;
                bool same = true;
                if (quantBits == 32) {
                    for (size_t k = 0; k < a.coeff.size(); ++k) if (fbits(a.coeff[k]) != fbits(b.coeff[k])) { same = false; break; }
                } else {
                    same = (a.q == b.q);
                }
                if (same) {
                    dicts[(size_t)i].trainingCount += dicts[(size_t)j].trainingCount;
                    dicts[(size_t)j].alive = false;
                    mergedCount++;
                }
            }
        }
        (void)before;
    }

    // ---------------- Node sampling and candidate evaluation ----------------
    NodeSamples sampleNode(int idx, const std::vector<int>& ancestors, bool withProbes = true) {
        NodeSamples ns;
        const auto& node = nodes[(size_t)idx];
        Vec3 center = node.center;
        float half = node.half;
        ns.center = center; ns.half = half; ns.depth = node.depth;
        ns.samples.reserve(kSamples + kProbes);
        float wscale = std::max(half * 0.6f, 1e-4f);
        for (int s = 0; s < kPatchPts; ++s) {
            Vec3 u; latticeU(s, u);
            Vec3 world{center.x + u.x * half, center.y + u.y * half, center.z + u.z * half};
            Sample sm;
            sm.u = u; sm.ref = ref.sampleGridCPU(world);
            // Absolute regional symbol representation: every node approximates the reference
            // field directly in its cell; LOD replaces coarse regions by finer absolute nodes.
            sm.parent = 0.0f;
            sm.residual = sm.ref;
            sm.weight = 1.0f + 3.0f * std::exp(-std::fabs(sm.ref) / wscale);
            int ix = s % kLatticeN, iy = (s / kLatticeN) % kLatticeN, iz = s / (kLatticeN * kLatticeN);
            sm.boundary = (ix == 0 || ix == kLatticeN - 1 || iy == 0 || iy == kLatticeN - 1 || iz == 0 || iz == kLatticeN - 1);
            if (sm.boundary) sm.weight += 0.25f;
            ns.samples.push_back(sm);
            ns.targetNorm[(size_t)s] = sm.residual / std::max(half, 1e-8f);
            ns.latticeWeight[(size_t)s] = sm.weight;
            ns.minV = std::min(ns.minV, sm.ref); ns.maxV = std::max(ns.maxV, sm.ref);
            ns.minAbs = std::min(ns.minAbs, std::fabs(sm.ref));
        }
        // Additional interior 3^3 evaluation points catch sub-lattice features (thin slabs,
        // narrow gaps, high curvature) that could hide between the 4^3 patch samples.
        for (int iz = 0; iz < 3; ++iz) for (int iy = 0; iy < 3; ++iy) for (int ix = 0; ix < 3; ++ix) {
            Vec3 u{-0.5f + 0.5f * (float)ix, -0.5f + 0.5f * (float)iy, -0.5f + 0.5f * (float)iz};
            Vec3 world{center.x + u.x * half, center.y + u.y * half, center.z + u.z * half};
            Sample sm;
            sm.u = u; sm.ref = ref.sampleGridCPU(world);
            sm.parent = 0.0f; sm.residual = sm.ref;
            sm.weight = 1.0f + 3.0f * std::exp(-std::fabs(sm.ref) / wscale);
            ns.samples.push_back(sm);
            ns.minV = std::min(ns.minV, sm.ref); ns.maxV = std::max(ns.maxV, sm.ref);
            ns.minAbs = std::min(ns.minAbs, std::fabs(sm.ref));
        }
        if (withProbes) {
            static const Vec3 probeU[kProbes] = {
                {0,0,0}, {0.5f,0,0}, {-0.5f,0,0}, {0,0.5f,0}, {0,-0.5f,0}, {0,0,0.5f}, {0,0,-0.5f}
            };
            float epsW = std::max(1e-4f, half * 0.04f);
            for (int pi = 0; pi < kProbes; ++pi) {
                Vec3 u = probeU[pi];
                Vec3 world{center.x + u.x * half, center.y + u.y * half, center.z + u.z * half};
                Sample sm;
                sm.u = u; sm.probe = true;
                sm.ref = ref.sampleGridCPU(world);
                sm.parent = 0.0f;
                sm.residual = sm.ref;
                sm.weight = 1.0f + 3.0f * std::exp(-std::fabs(sm.ref) / wscale);
                ns.samples.push_back(sm);
                ns.minV = std::min(ns.minV, sm.ref); ns.maxV = std::max(ns.maxV, sm.ref);
                ns.minAbs = std::min(ns.minAbs, std::fabs(sm.ref));
                Probe pr;
                pr.u = u; pr.world = world; pr.weight = sm.weight;
                auto refAt = [&](const Vec3& q) { return ref.sampleGridCPU(q); };
                pr.refGrad = Vec3{
                    (refAt({world.x + epsW, world.y, world.z}) - refAt({world.x - epsW, world.y, world.z})) / (2.0f * epsW),
                    (refAt({world.x, world.y + epsW, world.z}) - refAt({world.x, world.y - epsW, world.z})) / (2.0f * epsW),
                    (refAt({world.x, world.y, world.z + epsW}) - refAt({world.x, world.y, world.z - epsW})) / (2.0f * epsW)};
                pr.parentGrad = Vec3{0, 0, 0};
                ns.probes.push_back(pr);
            }
        }
        ns.desc = computeDescriptor(ns.targetNorm.data());
        {
            double gx = 0, gy = 0, gz = 0, gw = 0;
            for (int z = 1; z < kPatchN - 1; ++z) for (int y = 1; y < kPatchN - 1; ++y) for (int x = 1; x < kPatchN - 1; ++x) {
                int idx = x + kPatchN * (y + kPatchN * z);
                double w = ns.latticeWeight[(size_t)idx];
                gx += w * (ns.targetNorm[(size_t)(idx + 1)] - ns.targetNorm[(size_t)(idx - 1)]);
                gy += w * (ns.targetNorm[(size_t)(idx + kPatchN)] - ns.targetNorm[(size_t)(idx - kPatchN)]);
                gz += w * (ns.targetNorm[(size_t)(idx + kPatchN * kPatchN)] - ns.targetNorm[(size_t)(idx - kPatchN * kPatchN)]);
                gw += w;
            }
            double scale = gw > 1e-9 ? 0.75 / gw : 0.0;
            ns.targetGrad = Vec3{(float)(gx * scale), (float)(gy * scale), (float)(gz * scale)};
            if (ns.targetGrad.x * ns.targetGrad.x + ns.targetGrad.y * ns.targetGrad.y + ns.targetGrad.z * ns.targetGrad.z < 1e-10f)
                ns.targetGrad = Vec3{1, 0, 0};
            double tm = 0;
            for (int k = 0; k < kPatchPts; ++k) tm += ns.targetNorm[(size_t)k];
            ns.targetMean = (float)(tm / kPatchPts);
            float gl2 = ns.targetGrad.x * ns.targetGrad.x + ns.targetGrad.y * ns.targetGrad.y + ns.targetGrad.z * ns.targetGrad.z;
            ns.targetZeroOffset = Vec3{-ns.targetMean * ns.targetGrad.x / gl2, -ns.targetMean * ns.targetGrad.y / gl2, -ns.targetMean * ns.targetGrad.z / gl2};
        }
        double wr = 0, wsum = 0;
        for (int i = 0; i < kPatchPts; ++i) {
            double w = ns.latticeWeight[(size_t)i];
            wr += w * ns.targetNorm[(size_t)i] * ns.targetNorm[(size_t)i];
            wsum += w;
        }
        ns.weightedNormRms = wsum > 1e-9 ? (float)std::sqrt(wr / wsum) : 0.0f;
        return ns;
    }

    void evalCandidateOnNode(Model& m, const NodeSamples& ns, float parentLip, float ancestorEvalCost,
                             bool reassignPhase) {
        (void)ancestorEvalCost; (void)parentLip;
        float maxErr = 0.0f, boundaryErr = 0.0f;
        double wrms = 0.0, wsum = 0.0;
        float half = ns.half;
        for (const auto& s : ns.samples) {
            float modelWorld = half * evalModelNorm(m, s.u, dicts);
            float total = modelWorld;
            float err = s.ref - total;
            maxErr = std::max(maxErr, std::fabs(err));
            if (s.boundary) boundaryErr = std::max(boundaryErr, std::fabs(err));
            double w = s.weight;
            wrms += w * (double)err * err;
            wsum += w;
        }
        float rms = wsum > 1e-12 ? (float)std::sqrt(wrms / wsum) : 0.0f;
        float normalMean = 0.0f, gradDev = 0.0f;
        if (!ns.probes.empty()) {
            const float du = 0.04f;
            double nsum = 0.0, gsum = 0.0, pw = 0.0;
            for (const auto& pr : ns.probes) {
                auto modelGradAt = [&](const Vec3& u) {
                    float fxp = evalModelNorm(m, Vec3{u.x + du, u.y, u.z}, dicts);
                    float fxm = evalModelNorm(m, Vec3{u.x - du, u.y, u.z}, dicts);
                    float fyp = evalModelNorm(m, Vec3{u.x, u.y + du, u.z}, dicts);
                    float fym = evalModelNorm(m, Vec3{u.x, u.y - du, u.z}, dicts);
                    float fzp = evalModelNorm(m, Vec3{u.x, u.y, u.z + du}, dicts);
                    float fzm = evalModelNorm(m, Vec3{u.x, u.y, u.z - du}, dicts);
                    return Vec3{(fxp - fxm) / (2.0f * du), (fyp - fym) / (2.0f * du), (fzp - fzm) / (2.0f * du)};
                };
                Vec3 mg = modelGradAt(pr.u);
                Vec3 tg = addv(pr.parentGrad, mg);
                float lr = std::sqrt(pr.refGrad.x * pr.refGrad.x + pr.refGrad.y * pr.refGrad.y + pr.refGrad.z * pr.refGrad.z);
                float lt = std::sqrt(tg.x * tg.x + tg.y * tg.y + tg.z * tg.z);
                float ang = 0.0f;
                if (lr > 1e-5f && lt > 1e-5f) {
                    float dotv = (pr.refGrad.x * tg.x + pr.refGrad.y * tg.y + pr.refGrad.z * tg.z) / (lr * lt);
                    ang = std::acos(std::clamp(dotv, -1.0f, 1.0f)) * 180.0f / kPi;
                }
                float gd = std::fabs(lt - lr);
                nsum += pr.weight * ang; gsum += pr.weight * gd; pw += pr.weight;
            }
            if (pw > 1e-9) { normalMean = (float)(nsum / pw); gradDev = (float)(gsum / pw); }
        }
        m.empError = maxErr;
        m.rmsError = rms;
        m.boundaryError = boundaryErr;
        m.normalMeanDeg = normalMean;
        m.gradDev = gradDev;
        if (!(m.kind == SymbolModelDictBlock || m.kind == SymbolModelDictCosine)) {
            if (m.residualKind == SymbolResidualCosine) {
                // only dict symbols carry residual layers
                m.residualKind = SymbolResidualNone; m.residualLayers = 0;
            }
        }
        int nodeCoeffCount = m.coeffCount;
        int fixed = (int)fixedBytesPerNode();
        float bytes = (float)fixed + (float)coeffWordsFor(nodeCoeffCount, quantBits) * 4.0f;
        if (m.kind == SymbolModelDictBlock || m.kind == SymbolModelDictCosine) {
            if (m.symIndex >= 0 && m.symIndex < (int)dicts.size()) {
                const auto& d = dicts[(size_t)m.symIndex];
                int denom = reassignPhase ? std::max(1, d.usage) : std::max(1, d.trainingCount);
                bytes += (float)dictEntryBytes(d) / (float)denom;
            }
        }
        m.bytes = bytes;
        float cost = 0.0f;
        if (m.kind == SymbolModelDictBlock) cost += 4.0f;
        else if (m.kind == SymbolModelDictCosine) {
            cost += 4.0f;
            if (m.symIndex >= 0 && m.symIndex < (int)dicts.size())
                cost += 0.30f * (float)dicts[(size_t)m.symIndex].coeff.size();
        } else if (m.kind == SymbolModelLocalBlock) cost += 4.2f;
        else if (m.kind == SymbolModelRootBlock) cost += 4.6f;
        else if (m.kind == SymbolModelPoly) cost += 1.8f + 0.10f * (float)m.coeff.size();
        if (m.residualKind == SymbolResidualCosine && m.residualLayers > 0)
            cost += 0.6f + 0.07f * (float)m.coeffCount;
        m.evalCost = cost;
        bool finite = std::isfinite(m.empError) && std::isfinite(m.rmsError) && std::isfinite(m.normalMeanDeg) &&
                      std::isfinite(m.gradDev) && std::isfinite(m.boundaryError) && std::isfinite(m.lip) &&
                      std::isfinite(m.evalCost);
        m.hardValid = finite && m.empError < 5.0f && m.normalMeanDeg <= 85.0f;
        m.validLeaf = m.hardValid && m.empError <= targetErr &&
                      m.normalMeanDeg <= std::max(35.0f, normalTargetDeg * 1.4f);
        double E = 0.60 * ((double)m.empError / targetErr) + 0.20 * ((double)m.rmsError / targetErr) +
                   0.20 * ((double)m.normalMeanDeg / normalTargetDeg);
        double S = (double)m.bytes / 256.0;
        double C = (double)m.evalCost / 16.0;
        double B = (double)m.boundaryError / targetErr;
        m.objective = (float)(wE * E + wS * S + wC * C + wB * B);
        if (!m.hardValid) m.objective += 1e6f;
    }

    std::vector<int> shortlistSymbols(const Descriptor& desc) const {
        std::vector<std::pair<float, int>> scored;
        for (int i = 0; i < (int)dicts.size(); ++i) {
            if (!dicts[(size_t)i].alive) continue;
            scored.push_back({descDistance(desc, dicts[(size_t)i].desc), i});
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        int L = std::clamp(cfg.symbolShortlist, 1, 63);
        std::vector<int> outIdx;
        for (int i = 0; i < (int)scored.size() && (int)outIdx.size() < L; ++i) outIdx.push_back(scored[(size_t)i].second);
        if (outIdx.size() >= 2) {
            bool hasBlock = false, hasCos = false;
            for (int idx : outIdx) {
                if (dicts[(size_t)idx].family == SymbolFamilyBlock) hasBlock = true;
                if (dicts[(size_t)idx].family == SymbolFamilyCosine) hasCos = true;
            }
            auto addBestFamily = [&](int fam, bool already) {
                if (already) return;
                for (const auto& sc : scored) {
                    if (dicts[(size_t)sc.second].family != fam) continue;
                    int pos = -1;
                    for (int k = 0; k < (int)outIdx.size(); ++k) if (dicts[(size_t)outIdx[(size_t)k]].family == fam) { pos = k; break; }
                    if (pos < 0) outIdx.back() = sc.second;
                    break;
                }
            };
            addBestFamily(SymbolFamilyBlock, hasBlock);
            addBestFamily(SymbolFamilyCosine, hasCos);
        }
        std::sort(outIdx.begin(), outIdx.end());
        return outIdx;
    }

    Model matchBestSymbol(int symIdx, const NodeSamples& ns, float& outScore, int& transformsTried) const {
        static const int subset[8] = {0, 3, 12, 15, 48, 51, 60, 63};
        const auto& d = dicts[(size_t)symIdx];
        int bestT = 0, bestAmpByte = 64;
        int bestQx = 0, bestQy = 0, bestQz = 0, bestQw = 127;
        int bestOx = 0, bestOy = 0, bestOz = 0;
        float bestSubsetErr = 1e30f;
        transformsTried = 0;
        Vec3 gradT = ns.targetGrad;
        // Analytic translation alignment: center the symbol's zero plane on the target's zero plane.
        Vec3 v0s = d.zeroOffset;
        Vec3 u0t = ns.targetZeroOffset;
        for (int t = 0; t < 48; ++t) {
            Vec3 pg = signedPermVec(gradT, t);
            int qx = 0, qy = 0, qz = 0, qw = 127;
            quatAlign(pg, d.grad, qx, qy, qz, qw);
            Vec3 vRot = rotateQuat(v0s, qx, qy, qz, qw);
            // o = P^T Q^T v0s - u0t ; rotateQuat with conjugate == Q^T
            Vec3 qt = rotateQuat(v0s, -qx, -qy, -qz, qw);
            Vec3 pt = inverseSignedPermVec(qt, t);
            Vec3 off{pt.x - u0t.x, pt.y - u0t.y, pt.z - u0t.z};
            (void)vRot;
            int ox = std::clamp((int)std::lround(off.x * 64.0f), -127, 127);
            int oy = std::clamp((int)std::lround(off.y * 64.0f), -127, 127);
            int oz = std::clamp((int)std::lround(off.z * 64.0f), -127, 127);
            double ss = 0, sy = 0;
            for (int si = 0; si < 8; ++si) {
                int idx = subset[si];
                Vec3 u; latticeU(idx, u);
                Vec3 v = applyTransform(u, t, ox, oy, oz, qx, qy, qz, qw);
                float sv = blockEval(d.matchGrid, v);
                double w = ns.latticeWeight[(size_t)idx];
                ss += w * sv * sv; sy += w * sv * ns.targetNorm[(size_t)idx];
            }
            float alpha = ss > 1e-9 ? (float)(sy / ss) : 1.0f;
            alpha = std::clamp(alpha, 0.03125f, 1.95f);
            int ampByte = std::clamp((int)std::lround(alpha * 64.0f), 2, 125);
            float a = (float)ampByte / 64.0f;
            double err = 0;
            for (int si = 0; si < 8; ++si) {
                int idx = subset[si];
                Vec3 u; latticeU(idx, u);
                Vec3 v = applyTransform(u, t, ox, oy, oz, qx, qy, qz, qw);
                float sv = blockEval(d.matchGrid, v) * a;
                double de = (double)sv - (double)ns.targetNorm[(size_t)idx];
                err += ns.latticeWeight[(size_t)idx] * de * de;
            }
            if (err < bestSubsetErr - 1e-12f || (std::fabs(err - bestSubsetErr) <= 1e-12f && t < bestT)) {
                bestSubsetErr = (float)err; bestT = t; bestAmpByte = ampByte;
                bestQx = qx; bestQy = qy; bestQz = qz; bestQw = qw;
                bestOx = ox; bestOy = oy; bestOz = oz;
            }
            transformsTried++;
        }
        // Refine local offset/amplitude on all samples (lattice + probes) around the analytic offset.
        float finalErr = bestSubsetErr;
        {
            int baseOx = bestOx, baseOy = bestOy, baseOz = bestOz;
            float bestErr = 1e30f;
            struct Off { int x, y, z; };
            static const Off offs[7] = {{0,0,0},{16,0,0},{-16,0,0},{0,16,0},{0,-16,0},{0,0,16},{0,0,-16}};
            for (int oi = 0; oi < 7; ++oi) {
                int ox = std::clamp(baseOx + offs[oi].x, -127, 127);
                int oy = std::clamp(baseOy + offs[oi].y, -127, 127);
                int oz = std::clamp(baseOz + offs[oi].z, -127, 127);
                double ss = 0, sy = 0;
                for (const auto& s : ns.samples) {
                    Vec3 v = applyTransform(s.u, bestT, ox, oy, oz, bestQx, bestQy, bestQz, bestQw);
                    float sv = blockEval(d.matchGrid, v);
                    double w = s.weight;
                    double y = (double)s.residual / std::max(ns.half, 1e-8f);
                    ss += w * sv * sv; sy += w * sv * y;
                }
                float alpha = ss > 1e-9 ? (float)(sy / ss) : 1.0f;
                alpha = std::clamp(alpha, 0.03125f, 1.95f);
                int ampByte = std::clamp((int)std::lround(alpha * 64.0f), 2, 125);
                float a = (float)ampByte / 64.0f;
                double err = 0;
                for (const auto& s : ns.samples) {
                    Vec3 v = applyTransform(s.u, bestT, ox, oy, oz, bestQx, bestQy, bestQz, bestQw);
                    double sv = (double)blockEval(d.matchGrid, v) * a;
                    double y = (double)s.residual / std::max(ns.half, 1e-8f);
                    double de = sv - y;
                    err += s.weight * de * de;
                }
                if (err < bestErr) {
                    bestErr = (float)err;
                    bestOx = ox; bestOy = oy; bestOz = oz; bestAmpByte = ampByte;
                }
            }
            finalErr = bestErr;
        }
        Model m;
        m.kind = d.family == SymbolFamilyBlock ? SymbolModelDictBlock : SymbolModelDictCosine;
        m.symIndex = symIdx;
        m.transformId = bestT;
        m.offX = bestOx; m.offY = bestOy; m.offZ = bestOz;
        m.qx = bestQx; m.qy = bestQy; m.qz = bestQz; m.qw = bestQw;
        m.ampByte = bestAmpByte;
        m.residualKind = SymbolResidualNone; m.residualLayers = 0; m.coeffCount = 0;
        m.step = 1.0f;
        m.lip = ((float)bestAmpByte / 64.0f) * d.lip;
        m.flags = ((bestT != 0 || bestOx != 0 || bestOy != 0 || bestOz != 0 || bestQx != 0 || bestQy != 0 || bestQz != 0) ? SymbolFlagTransform : 0u);
        m.decisionCode = SymbolDecisionLeaf;
        outScore = finalErr;
        return m;
    }

    void addPolyFallback(const NodeSamples& ns, std::vector<Model>& models, float parentLip, float ancestorEvalCost) {
        std::vector<std::vector<double>> A(kPolyTerms, std::vector<double>(kPolyTerms, 0.0));
        std::vector<double> rhs(kPolyTerms, 0.0);
        double b[kPolyTerms];
        double wsum = 0;
        for (const auto& s : ns.samples) {
            polyBasis(s.u, b);
            double w = s.weight;
            double y = (double)s.residual / std::max(ns.half, 1e-8f);
            wsum += w;
            for (int a = 0; a < kPolyTerms; ++a) {
                rhs[(size_t)a] += w * b[a] * y;
                for (int c = a; c < kPolyTerms; ++c) A[(size_t)a][(size_t)c] += w * b[a] * b[c];
            }
        }
        for (int a = 0; a < kPolyTerms; ++a) {
            for (int c = 0; c < a; ++c) A[(size_t)a][(size_t)c] = A[(size_t)c][(size_t)a];
            A[(size_t)a][(size_t)a] += 1e-6 * std::max(wsum, 1.0);
        }
        std::vector<double> sol;
        if (!solveLinear(A, rhs, sol)) {
            sol.assign(kPolyTerms, 0.0);
            double mean = 0;
            for (const auto& s : ns.samples) mean += (double)s.residual / std::max(ns.half, 1e-8f);
            sol[0] = mean / std::max<size_t>(1, ns.samples.size());
        }
        std::vector<float> vals(kPolyTerms);
        for (int k = 0; k < kPolyTerms; ++k) vals[(size_t)k] = (float)sol[(size_t)k];
        Model m;
        m.kind = SymbolModelPoly;
        m.transformId = 0; m.offX = m.offY = m.offZ = 0; m.ampByte = 64;
        m.residualKind = SymbolResidualNone; m.residualLayers = 0;
        m.coeffCount = kPolyTerms;
        m.step = chooseStep(vals);
        quantizeValues(vals, m.step, m.q, m.coeff);
        float c0 = m.coeff.size() > 0 ? m.coeff[0] : 0, cx = m.coeff.size() > 1 ? m.coeff[1] : 0, cy = m.coeff.size() > 2 ? m.coeff[2] : 0,
              cz = m.coeff.size() > 3 ? m.coeff[3] : 0, cxx = m.coeff.size() > 4 ? m.coeff[4] : 0, cxy = m.coeff.size() > 5 ? m.coeff[5] : 0,
              cxz = m.coeff.size() > 6 ? m.coeff[6] : 0, cyy = m.coeff.size() > 7 ? m.coeff[7] : 0, cyz = m.coeff.size() > 8 ? m.coeff[8] : 0,
              czz = m.coeff.size() > 9 ? m.coeff[9] : 0;
        (void)c0;
        float lx = std::fabs(cx) + 2.0f * std::fabs(cxx) + std::fabs(cxy) + std::fabs(cxz);
        float ly = std::fabs(cy) + std::fabs(cxy) + 2.0f * std::fabs(cyy) + std::fabs(cyz);
        float lz = std::fabs(cz) + std::fabs(cxz) + std::fabs(cyz) + 2.0f * std::fabs(czz);
        m.lip = std::sqrt(lx * lx + ly * ly + lz * lz) * 1.02f + 1e-4f;
        m.flags = SymbolFlagFallback | SymbolFlagCertifiedError;
        m.decisionCode = SymbolDecisionPolyFallback;
        evalCandidateOnNode(m, ns, parentLip, ancestorEvalCost, false);
        models.push_back(std::move(m));
    }

    void addRootBlockFallback(const NodeSamples& ns, const Vec3& center, float half, std::vector<Model>& models,
                              float parentLip, float ancestorEvalCost) {
        int N = memoryBudget >= 256 * 1024 ? 16 : 8;
        std::vector<float> vals((size_t)(N * N * N));
        for (int z = 0; z < N; ++z) for (int y = 0; y < N; ++y) for (int x = 0; x < N; ++x) {
            Vec3 u{-1.0f + 2.0f * (float)x / (float)(N - 1), -1.0f + 2.0f * (float)y / (float)(N - 1), -1.0f + 2.0f * (float)z / (float)(N - 1)};
            Vec3 world{center.x + u.x * half, center.y + u.y * half, center.z + u.z * half};
            vals[(size_t)(x + N * (y + N * z))] = std::clamp(ref.sampleGridCPU(world) / std::max(half, 1e-8f), -4.0f, 4.0f);
        }
        Model m;
        m.kind = SymbolModelRootBlock;
        m.transformId = 0; m.offX = m.offY = m.offZ = 0; m.ampByte = 64;
        m.residualKind = SymbolResidualNone; m.residualLayers = 0;
        m.coeffCount = N * N * N;
        m.step = chooseStep(vals);
        quantizeValues(vals, m.step, m.q, m.coeff);
        float maxSlope[3] = {0, 0, 0};
        for (int z = 0; z < N; ++z) for (int y = 0; y < N; ++y) for (int x = 0; x < N; ++x) {
            int id = x + N * (y + N * z);
            float v = m.coeff[(size_t)id];
            if (x + 1 < N) maxSlope[0] = std::max(maxSlope[0], std::fabs(m.coeff[(size_t)(id + 1)] - v) * 0.5f * (N - 1));
            if (y + 1 < N) maxSlope[1] = std::max(maxSlope[1], std::fabs(m.coeff[(size_t)(id + N)] - v) * 0.5f * (N - 1));
            if (z + 1 < N) maxSlope[2] = std::max(maxSlope[2], std::fabs(m.coeff[(size_t)(id + N * N)] - v) * 0.5f * (N - 1));
        }
        m.lip = std::sqrt(maxSlope[0] * maxSlope[0] + maxSlope[1] * maxSlope[1] + maxSlope[2] * maxSlope[2]) * 1.05f + 1e-4f;
        m.flags = SymbolFlagFallback | SymbolFlagCertifiedError;
        m.decisionCode = SymbolDecisionLocalBlock;
        evalCandidateOnNode(m, ns, parentLip, ancestorEvalCost, false);
        models.push_back(std::move(m));
    }

    void addLocalBlockFallback(const NodeSamples& ns, std::vector<Model>& models, float parentLip, float ancestorEvalCost) {
        std::vector<float> vals(ns.targetNorm.begin(), ns.targetNorm.end());
        Model m;
        m.kind = SymbolModelLocalBlock;
        m.transformId = 0; m.offX = m.offY = m.offZ = 0; m.ampByte = 64;
        m.residualKind = SymbolResidualNone; m.residualLayers = 0;
        m.coeffCount = kPatchPts;
        m.step = chooseStep(vals);
        quantizeValues(vals, m.step, m.q, m.coeff);
        float maxSlope[3] = {0, 0, 0};
        for (int z = 0; z < kPatchN; ++z) for (int y = 0; y < kPatchN; ++y) for (int x = 0; x < kPatchN; ++x) {
            int idx = x + kPatchN * (y + kPatchN * z);
            float v = m.coeff[(size_t)idx];
            if (x + 1 < kPatchN) maxSlope[0] = std::max(maxSlope[0], std::fabs(m.coeff[(size_t)(idx + 1)] - v) * 1.5f);
            if (y + 1 < kPatchN) maxSlope[1] = std::max(maxSlope[1], std::fabs(m.coeff[(size_t)(idx + kPatchN)] - v) * 1.5f);
            if (z + 1 < kPatchN) maxSlope[2] = std::max(maxSlope[2], std::fabs(m.coeff[(size_t)(idx + kPatchN * kPatchN)] - v) * 1.5f);
        }
        m.lip = std::sqrt(maxSlope[0] * maxSlope[0] + maxSlope[1] * maxSlope[1] + maxSlope[2] * maxSlope[2]) * 1.05f + 1e-4f;
        m.flags = SymbolFlagFallback | SymbolFlagCertifiedError;
        m.decisionCode = SymbolDecisionLocalBlock;
        evalCandidateOnNode(m, ns, parentLip, ancestorEvalCost, false);
        models.push_back(std::move(m));
    }

    std::vector<Model> generateCandidates(const NodeSamples& ns, int depth, float parentLip,
                                          float ancestorEvalCost, bool reassignPhase, int& shortlistSize) {
        (void)depth;
        std::vector<Model> models;
        shortlistSize = 0;
        std::vector<Model> baseEval;
        if (!dicts.empty()) {
            auto shortlist = shortlistSymbols(ns.desc);
            shortlistSize = (int)shortlist.size();
            for (int symIdx : shortlist) {
                float score = 0.0f; int tried = 0;
                Model m = matchBestSymbol(symIdx, ns, score, tried);
                evalCandidateOnNode(m, ns, parentLip, ancestorEvalCost, reassignPhase);
                candidateEvals++;
                baseEval.push_back(m);
                models.push_back(m);
            }
            if (cfg.symbolEnableResiduals && cfg.symbolMaxResidualTerms > 0 && cfg.symbolMaxResidualLayers > 0 && !baseEval.empty()) {
                int bestBase = 0;
                for (int i = 1; i < (int)baseEval.size(); ++i)
                    if (baseEval[(size_t)i].objective < baseEval[(size_t)bestBase].objective) bestBase = i;
                const Model& bm = baseEval[(size_t)bestBase];
                int N = std::clamp(cfg.symbolMaxResidualTerms, 1, 64);
                std::array<float, kPatchPts> resLat{};
                for (int s = 0; s < kPatchPts; ++s) {
                    // target normalized field minus base symbol / fallback model on the 4^3 lattice
                    resLat[(size_t)s] = ns.targetNorm[(size_t)s] - evalModelNorm(bm, ns.samples[(size_t)s].u, dicts);
                }
                std::array<double, kPatchPts> coef{};
                dctForward4x4x4(resLat, coef);
                std::vector<int> order(64);
                for (int m = 0; m < 64; ++m) order[(size_t)m] = m;
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    double aa = std::fabs(coef[(size_t)a]), bb = std::fabs(coef[(size_t)b]);
                    if (aa != bb) return aa > bb;
                    return a < b;
                });
                int maxLayers = std::clamp(cfg.symbolMaxResidualLayers, 1, 3);
                static const double kDctDerivMax[4] = {0.0, 0.83304055, 1.6660811, 2.49912165};
                static const double kDctBasisMax[4] = {0.5, 0.70710678, 0.70710678, 0.70710678};
                for (int L = 1; L <= maxLayers; ++L) {
                    int Ktier = maxLayers <= 1 ? N : std::max(1, (N * L + maxLayers - 1) / maxLayers);
                    Ktier = std::min(Ktier, 64);
                    std::vector<int> chosen(order.begin(), order.begin() + Ktier);
                    std::sort(chosen.begin(), chosen.end());
                    uint64_t mask = 0;
                    std::vector<float> vals;
                    vals.reserve((size_t)Ktier);
                    for (int m : chosen) {
                        mask |= (1ull << m);
                        vals.push_back((float)coef[(size_t)m]);
                    }
                    float step = chooseStep(vals);
                    std::vector<int32_t> q;
                    std::vector<float> coeff;
                    quantizeValues(vals, step, q, coeff);
                    double lx = 0, ly = 0, lz = 0;
                    for (int ci = 0; ci < Ktier; ++ci) {
                        int mode = chosen[(size_t)ci];
                        int kx = mode & 3, ky = (mode >> 2) & 3, kz = (mode >> 4) & 3;
                        double cv = std::fabs((double)coeff[(size_t)ci]);
                        lx += cv * kDctDerivMax[kx] * kDctBasisMax[ky] * kDctBasisMax[kz];
                        ly += cv * kDctBasisMax[kx] * kDctDerivMax[ky] * kDctBasisMax[kz];
                        lz += cv * kDctBasisMax[kx] * kDctBasisMax[ky] * kDctDerivMax[kz];
                    }
                    double resLip = std::sqrt(lx * lx + ly * ly + lz * lz) * 1.04;
                    Model rm = bm;
                    rm.residualKind = SymbolResidualCosine;
                    rm.residualLayers = L;
                    rm.residualMask = mask;
                    rm.coeffCount = Ktier;
                    rm.step = step;
                    rm.q = q;
                    rm.coeff = coeff;
                    rm.lip = bm.lip + (float)resLip + 1e-4f;
                    rm.flags = bm.flags | SymbolFlagCertifiedError;
                    rm.decisionCode = SymbolDecisionResidualLeaf;
                    evalCandidateOnNode(rm, ns, parentLip, ancestorEvalCost, reassignPhase);
                    candidateEvals++;
                    models.push_back(std::move(rm));
                }
            }
        }
        if (cfg.symbolEnableFallbackPoly) {
            addPolyFallback(ns, models, parentLip, ancestorEvalCost);
            candidateEvals++;
        }
        if (cfg.symbolEnableFallbackBlock) {
            addLocalBlockFallback(ns, models, parentLip, ancestorEvalCost);
            candidateEvals++;
            if (depth == 0) {
                addRootBlockFallback(ns, ns.center, ns.half, models, parentLip, ancestorEvalCost);
                candidateEvals++;
            }
        }
        if (models.empty()) {
            Model m;
            m.kind = SymbolModelPoly;
            m.coeffCount = 1;
            m.q = {0};
            m.coeff = {0.0f};
            m.step = 1.0f;
            m.lip = 0.0f;
            m.flags = SymbolFlagFallback | SymbolFlagCertifiedError;
            m.decisionCode = SymbolDecisionPolyFallback;
            evalCandidateOnNode(m, ns, parentLip, ancestorEvalCost, reassignPhase);
            candidateEvals++;
            models.push_back(std::move(m));
            shortlistSize = 0;
        }
        for (auto& m : models) { m.candidateCount = (int)std::min<size_t>(models.size(), 63); m.shortlistCount = std::min(shortlistSize, 63); }
        return models;
    }

    void ancestorStats(const std::vector<int>& ancestors, float& lip, float& emp, float& cert, float& evalCost) const {
        // Absolute regional models replace rather than add to ancestors: coarse/fine LOD
        // bounds are per-node, not accumulated along the path. Ancestor cost is tracked only
        // for the GPU evaluation budget estimate during transitions.
        lip = 0; emp = 0; cert = 0; evalCost = 0;
        for (int ai : ancestors) evalCost += nodes[(size_t)ai].evalCost;
    }

    bool fitsCandidate(const Model& m, float ancestorEvalCost) const {
        uint64_t cw = (uint64_t)modelCoeffWords(m);
        if (projectedTotalBytes(0, cw, false) > memoryBudget) return false;
        if (cfg.symbolEvalCostBudget > 0.0f && ancestorEvalCost + m.evalCost > cfg.symbolEvalCostBudget) return false;
        return true;
    }

    void commitModel(int idx, Model m, const NodeSamples* ns, const std::vector<int>& ancestors, int decision) {
        float lipPar, empPar, certPar, evalPar;
        ancestorStats(ancestors, lipPar, empPar, certPar, evalPar);
        (void)evalPar;
        auto& node = nodes[(size_t)idx];
        m.decisionCode = decision;
        node.model = std::move(m);
        node.empError = node.model.empError;
        node.rmsError = node.model.rmsError;
        node.boundaryError = node.model.boundaryError;
        node.evalCost = node.model.evalCost;
        node.totalLip = lipPar + node.model.lip;
        node.fieldLip = std::max(1.0f, node.totalLip);
        node.parentEmpError = empPar;
        node.parentCertBound = certPar;
        node.candidateCount = node.model.candidateCount;
        node.shortlistCount = node.model.shortlistCount;
        node.decisionCode = decision;
        uint32_t flags = node.model.flags & ~(SymbolFlagClassOutside | SymbolFlagClassInside | SymbolFlagCertifiedClass);
        float rLat = kCoverRatio * node.half;
        float margin = (float)Lref * rLat + 1e-4f;
        if (cfg.symbolEnableClassification && ns) {
            bool outside = ns->minV > margin;
            bool inside = ns->maxV < -margin;
            if (outside || inside) {
                flags |= SymbolFlagCertifiedClass;
                if (outside) flags |= SymbolFlagClassOutside;
                if (inside) flags |= SymbolFlagClassInside;
            }
        }
        bool certOk = std::isfinite(node.model.lip) && std::isfinite(node.model.empError);
        if (certOk) {
            flags |= SymbolFlagCertifiedError;
            node.boundType = 1;
            float cb = node.empError + ((float)Lref + node.totalLip) * rLat + 1e-4f;
            node.certifiedBound = std::isfinite(cb) ? cb : node.empError;
        } else {
            flags &= ~SymbolFlagCertifiedError;
            flags |= SymbolFlagEmpiricalOnly;
            node.boundType = 0;
            node.certifiedBound = node.empError;
        }
        node.flags = flags;
        node.model.flags = flags;
        projectedCoeffWords += (uint64_t)modelCoeffWords(node.model);
    }

    void commitZeroLeaf(int idx, const std::vector<int>& ancestors, int decision, bool markBudget, bool markDepth) {
        float lipPar, empPar, certPar, evalPar;
        ancestorStats(ancestors, lipPar, empPar, certPar, evalPar);
        auto& node = nodes[(size_t)idx];
        Model m;
        m.kind = SymbolModelPoly;
        m.coeffCount = 1;
        m.q = {0}; m.coeff = {0.0f};
        m.step = 1.0f; m.lip = 0.0f;
        m.empError = empPar; m.rmsError = 0.0f; m.boundaryError = 0.0f;
        m.evalCost = 0.0f;
        m.flags = SymbolFlagFallback | SymbolFlagCertifiedError;
        m.decisionCode = decision;
        node.model = std::move(m);
        node.leaf = true;
        node.firstChild = -1;
        node.empError = empPar;
        node.rmsError = 0.0f;
        node.boundaryError = 0.0f;
        node.evalCost = 0.0f;
        node.totalLip = lipPar;
        node.fieldLip = std::max(1.0f, lipPar);
        node.boundaryError = 0.0f;
        node.parentEmpError = empPar;
        node.parentCertBound = certPar;
        node.certifiedBound = certPar;
        node.boundType = 1;
        node.flags = SymbolFlagFallback | SymbolFlagCertifiedError;
        node.decisionCode = decision;
        node.budgetLimited = markBudget;
        node.depthLimited = markDepth;
        node.minAbsSample = 1.0f;
        projectedCoeffWords += (uint64_t)modelCoeffWords(node.model);
    }

    int pickBestValidLeaf(const std::vector<Model>& ms) const {
        int best = -1; float bj = 1e30f;
        for (int i = 0; i < (int)ms.size(); ++i) if (ms[(size_t)i].validLeaf && ms[(size_t)i].objective < bj) { bj = ms[(size_t)i].objective; best = i; }
        return best;
    }
    int pickBestHard(const std::vector<Model>& ms) const {
        int best = -1; float bj = 1e30f;
        for (int i = 0; i < (int)ms.size(); ++i) if (ms[(size_t)i].hardValid && ms[(size_t)i].objective < bj) { bj = ms[(size_t)i].objective; best = i; }
        return best;
    }
    int pickBestError(const std::vector<Model>& ms) const {
        int best = -1; float be = 1e30f;
        for (int i = 0; i < (int)ms.size(); ++i) {
            if (!ms[(size_t)i].hardValid) continue;
            if (ms[(size_t)i].empError < be) { be = ms[(size_t)i].empError; best = i; }
        }
        if (best < 0) for (int i = 0; i < (int)ms.size(); ++i) if (ms[(size_t)i].empError < be) { be = ms[(size_t)i].empError; best = i; }
        return best;
    }
    int pickFitting(const std::vector<Model>& ms, int desired, float ancestorEvalCost, bool& budgetBlocked) const {
        budgetBlocked = false;
        if (desired >= 0 && desired < (int)ms.size() && fitsCandidate(ms[(size_t)desired], ancestorEvalCost)) return desired;
        int best = -1; float bj = 1e30f;
        for (int i = 0; i < (int)ms.size(); ++i) {
            if (!ms[(size_t)i].hardValid) continue;
            if (!fitsCandidate(ms[(size_t)i], ancestorEvalCost)) continue;
            if (ms[(size_t)i].objective < bj) { bj = ms[(size_t)i].objective; best = i; }
        }
        if (best >= 0) { budgetBlocked = true; return best; }
        int cheap = -1; float cbest = 1e30f;
        for (int i = 0; i < (int)ms.size(); ++i) {
            if (!ms[(size_t)i].hardValid) continue;
            if (!fitsCandidate(ms[(size_t)i], ancestorEvalCost)) continue;
            float c = ms[(size_t)i].evalCost + ms[(size_t)i].bytes * 1e-4f;
            if (c < cbest) { cbest = c; cheap = i; }
        }
        budgetBlocked = true;
        return cheap;
    }

    void runBuildNode(int idx, std::vector<int> ancestors) {
        if (timeAborted) {
            commitZeroLeaf(idx, ancestors, SymbolDecisionBudgetLimited, true, false);
            return;
        }
        double tNode0 = nowSeconds();
        if ((double)(nowSeconds() - tStart) > cfg.symbolFitTimeSec) {
            timeAborted = true; budgetExhausted = true;
            commitZeroLeaf(idx, ancestors, SymbolDecisionBudgetLimited, true, false);
            return;
        }
        const Vec3 center = nodes[(size_t)idx].center;
        const float half = nodes[(size_t)idx].half;
        const int depth = nodes[(size_t)idx].depth;
        NodeSamples ns = sampleNode(idx, ancestors, true);
        nodes[(size_t)idx].minAbsSample = ns.minAbs;
        float parentLip, parentEmp, parentCert, ancestorEvalCost;
        ancestorStats(ancestors, parentLip, parentEmp, parentCert, ancestorEvalCost);
        int shortlistSize = 0;
        std::vector<Model> models = generateCandidates(ns, depth, parentLip, ancestorEvalCost, false, shortlistSize);
        int leafIdx = pickBestValidLeaf(models);
        int hardIdx = pickBestHard(models);
        int errIdx = pickBestError(models);
        if (hardIdx < 0) hardIdx = errIdx;
        if (errIdx < 0) errIdx = 0;

        bool canExpand = depth < maxDepth && (int)nodes.size() + 8 <= nodeLimit && !timeAborted;
        if (canExpand) {
            int64_t projectedChildren = projectedTotalBytes(8, 8, false);
            if (projectedChildren > memoryBudget) {
                canExpand = false;
                budgetExhausted = true;
            }
        }
        if (leafIdx >= 0 && !(depth == 0 && maxLods > 1)) {
            bool blocked = false;
            int chosen = pickFitting(models, leafIdx, ancestorEvalCost, blocked);
            if (chosen < 0) {
                // no candidate fits memory/eval; use zero correction leaf and mark budget
                commitZeroLeaf(idx, ancestors, SymbolDecisionBudgetLimited, true, false);
                nodes[(size_t)idx].minAbsSample = ns.minAbs;
                llog_budget_mark();
                return;
            }
            Model m = models[(size_t)chosen];
            m.candidateCount = (int)std::min<size_t>(models.size(), 63);
            m.shortlistCount = std::min(shortlistSize, 63);
            bool validLeaf = m.validLeaf;
            int dec = validLeaf ? m.decisionCode : SymbolDecisionBudgetLimited;
            if (!validLeaf) blocked = true;
            commitModel(idx, std::move(m), &ns, ancestors, dec);
            nodes[(size_t)idx].leaf = true;
            nodes[(size_t)idx].firstChild = -1;
            if (blocked || !validLeaf) {
                nodes[(size_t)idx].budgetLimited = true;
                budgetExhausted = true;
                llog_budget_mark();
            }
            tFit += nowSeconds() - tNode0;
            return;
        }
        if (canExpand) {
            bool blocked = false;
            int desiredInternal = (depth == 0) ? pickBestError(models) : hardIdx;
            int internalIdx = pickFitting(models, desiredInternal, ancestorEvalCost, blocked);
            if (internalIdx < 0) {
                commitZeroLeaf(idx, ancestors, SymbolDecisionBudgetLimited, true, false);
                nodes[(size_t)idx].minAbsSample = ns.minAbs;
                llog_budget_mark();
                return;
            }
            Model parentModel = models[(size_t)internalIdx];
            parentModel.candidateCount = (int)std::min<size_t>(models.size(), 63);
            parentModel.shortlistCount = std::min(shortlistSize, 63);
            nodes[(size_t)idx].leaf = false;
            nodes[(size_t)idx].firstChild = (int)nodes.size();
            nodes[(size_t)idx].decisionCode = SymbolDecisionSubdivided;
            commitModel(idx, std::move(parentModel), &ns, ancestors, SymbolDecisionSubdivided);
            if (blocked) { nodes[(size_t)idx].budgetLimited = true; budgetExhausted = true; }
            int first = (int)nodes.size();
            nodes[(size_t)idx].leaf = false;
            nodes[(size_t)idx].firstChild = first;
            nodes.resize((size_t)first + 8);
            for (int o = 0; o < 8; ++o) {
                auto& c = nodes[(size_t)first + o];
                c = BuildNode();
                c.center = Vec3{center.x + ((o & 1) ? half * 0.5f : -half * 0.5f),
                                center.y + ((o & 2) ? half * 0.5f : -half * 0.5f),
                                center.z + ((o & 4) ? half * 0.5f : -half * 0.5f)};
                c.half = half * 0.5f; c.parent = idx; c.depth = depth + 1;
                projectedFixedBytes += fixedBytesPerNode();
            }
            std::vector<int> childAnc = ancestors;
            childAnc.push_back(idx);
            for (int o = 0; o < 8; ++o) runBuildNode(first + o, childAnc);
            tFit += nowSeconds() - tNode0;
            return;
        }
        // Cannot subdivide: commit best available candidate as a limited leaf.
        bool blocked = false;
        int chosen = pickFitting(models, hardIdx, ancestorEvalCost, blocked);
        if (chosen < 0) chosen = hardIdx >= 0 ? hardIdx : errIdx;
        Model m = models[(size_t)chosen];
        m.candidateCount = (int)std::min<size_t>(models.size(), 63);
        m.shortlistCount = std::min(shortlistSize, 63);
        bool dl = depth >= maxDepth;
        bool bl = !dl || blocked || (projectedTotalBytes(0, 0, false) > memoryBudget);
        int dec = bl ? SymbolDecisionBudgetLimited : (dl ? SymbolDecisionDepthLimited : SymbolDecisionErrorLimited);
        bool validLeaf = m.validLeaf;
        if (!validLeaf && !dl && !bl) dec = SymbolDecisionErrorLimited;
        commitModel(idx, std::move(m), &ns, ancestors, dec);
        nodes[(size_t)idx].leaf = true;
        nodes[(size_t)idx].firstChild = -1;
        nodes[(size_t)idx].depthLimited = dl;
        nodes[(size_t)idx].budgetLimited = bl;
        if (dl) llog_depth_mark();
        if (bl) { budgetExhausted = true; llog_budget_mark(); }
        tFit += nowSeconds() - tNode0;
    }

    // Simple counters used only for log clarity during packing.
    void llog_budget_mark() {}
    void llog_depth_mark() {}

    // ---------------- Global dictionary optimization and reassignment ----------------
    void recountUsage() {
        for (auto& d : dicts) d.usage = 0;
        for (const auto& n : nodes) {
            if (n.model.kind == SymbolModelDictBlock || n.model.kind == SymbolModelDictCosine) {
                if (n.model.symIndex >= 0 && n.model.symIndex < (int)dicts.size())
                    dicts[(size_t)n.model.symIndex].usage++;
            }
        }
    }

    void mergeDuplicateDictEntries() {
        int D = (int)dicts.size();
        for (int i = 0; i < D; ++i) {
            if (!dicts[(size_t)i].alive) continue;
            for (int j = i + 1; j < D; ++j) {
                if (!dicts[(size_t)j].alive) continue;
                const auto& a = dicts[(size_t)i];
                const auto& b = dicts[(size_t)j];
                if (a.family != b.family || a.mask != b.mask) continue;
                if (a.coeff.size() != b.coeff.size()) continue;
                bool same = true;
                if (quantBits == 32) {
                    for (size_t k = 0; k < a.coeff.size(); ++k) if (fbits(a.coeff[k]) != fbits(b.coeff[k])) { same = false; break; }
                } else {
                    same = (a.q == b.q && fbits(a.step) == fbits(b.step));
                }
                if (!same) {
                    // Merge near-identical quantized templates (repeated/symmetric patterns)
                    // when their decoded normalized fields differ by less than a small tolerance.
                    float tol = cfg.symbolMergeTolerance;
                    if (quantBits != 32) tol += 2.0f * std::max(a.step, b.step);
                    same = true;
                    for (size_t k = 0; k < a.coeff.size(); ++k) {
                        if (std::fabs(a.coeff[k] - b.coeff[k]) > tol) { same = false; break; }
                    }
                }
                if (!same) continue;
                dicts[(size_t)i].trainingCount += dicts[(size_t)j].trainingCount;
                dicts[(size_t)j].alive = false;
                for (auto& n : nodes) {
                    if ((n.model.kind == SymbolModelDictBlock || n.model.kind == SymbolModelDictCosine) && n.model.symIndex == j)
                        n.model.symIndex = i;
                }
                mergedCount++;
            }
        }
    }

    void pruneUnusedDictEntries() {
        for (auto& d : dicts) if (d.alive && d.usage <= 0) { d.alive = false; prunedCount++; }
    }

    void rebuildCompactDictionary() {
        // Keep alive entries sorted by usage descending (frequency-aware ordering), then family/index.
        std::vector<int> aliveIdx;
        for (int i = 0; i < (int)dicts.size(); ++i) if (dicts[(size_t)i].alive) aliveIdx.push_back(i);
        std::sort(aliveIdx.begin(), aliveIdx.end(), [&](int a, int b) {
            if (dicts[(size_t)a].usage != dicts[(size_t)b].usage) return dicts[(size_t)a].usage > dicts[(size_t)b].usage;
            if (dicts[(size_t)a].family != dicts[(size_t)b].family) return dicts[(size_t)a].family < dicts[(size_t)b].family;
            return a < b;
        });
        std::vector<int> remap(dicts.size(), -1);
        std::vector<DictSymbol> compact;
        compact.reserve(aliveIdx.size());
        for (int oldIdx : aliveIdx) {
            remap[(size_t)oldIdx] = (int)compact.size();
            compact.push_back(dicts[(size_t)oldIdx]);
        }
        for (auto& n : nodes) {
            if (n.model.kind == SymbolModelDictBlock || n.model.kind == SymbolModelDictCosine) {
                if (n.model.symIndex >= 0 && n.model.symIndex < (int)remap.size() && remap[(size_t)n.model.symIndex] >= 0)
                    n.model.symIndex = remap[(size_t)n.model.symIndex];
            }
        }
        dicts.swap(compact);
    }

    void tryReassignLeaves() {
        if (!cfg.symbolGlobalOptimization) return;
        recountUsage();
        if (dicts.empty()) return;
        std::vector<int> candidates;
        int D = (int)dicts.size();
        int rareThreshold = std::max(1, D / 12);
        for (int i = 0; i < (int)nodes.size(); ++i) {
            const auto& n = nodes[(size_t)i];
            if (!n.leaf) continue;
            if (n.model.kind != SymbolModelDictBlock && n.model.kind != SymbolModelDictCosine) continue;
            if (n.model.symIndex < 0 || n.model.symIndex >= D) continue;
            if (dicts[(size_t)n.model.symIndex].usage <= rareThreshold) candidates.push_back(i);
        }
        if (candidates.empty()) return;
        // deterministic stride if many leaves
        int cap = std::min<int>(96, (int)candidates.size());
        std::vector<int> chosen;
        for (int i = 0; i < cap; ++i) chosen.push_back(candidates[(size_t)((double)i * candidates.size() / cap)]);
        int processed = 0;
        for (int idx : chosen) {
            if ((double)(nowSeconds() - tStart - tFit) > std::min((double)cfg.symbolOptimizationTimeSec, 4.0)) {
                optimizeTimeExceeded = true;
                break;
            }
            std::vector<int> ancestors;
            for (int cur = nodes[(size_t)idx].parent; cur >= 0; cur = nodes[(size_t)cur].parent) ancestors.push_back(cur);
            std::reverse(ancestors.begin(), ancestors.end());
            NodeSamples ns = sampleNode(idx, ancestors, true);
            float parentLip, parentEmp, parentCert, ancEval;
            ancestorStats(ancestors, parentLip, parentEmp, parentCert, ancEval);
            int shortlistSize = 0;
            std::vector<Model> models = generateCandidates(ns, nodes[(size_t)idx].depth, parentLip, ancEval, true, shortlistSize);
            // Evaluate current model on the same samples for a fair objective comparison.
            Model cur = nodes[(size_t)idx].model;
            cur.coeffCount = oldCoeffCountOf(nodes[(size_t)idx].model);
            evalCandidateOnNode(cur, ns, parentLip, ancEval, true);
            float curJ = cur.objective;
            int best = -1; float bj = 1e30f;
            for (int i = 0; i < (int)models.size(); ++i) {
                if (!models[(size_t)i].validLeaf) continue;
                if (models[(size_t)i].objective < bj) { bj = models[(size_t)i].objective; best = i; }
            }
            if (best >= 0 && bj < curJ - 1e-4f) {
                const Model& nm = models[(size_t)best];
                bool sameChoice = (nm.kind == cur.kind && nm.symIndex == cur.symIndex && nm.transformId == cur.transformId &&
                                   nm.offX == cur.offX && nm.offY == cur.offY && nm.offZ == cur.offZ &&
                                   nm.ampByte == cur.ampByte && nm.residualLayers == cur.residualLayers);
                if (!sameChoice) {
                    Model newM = nm;
                    newM.candidateCount = (int)std::min<size_t>(models.size(), 63);
                    newM.shortlistCount = std::min(shortlistSize, 63);
                    // remove old projection accounting and apply new model
                    projectedCoeffWords -= (uint64_t)modelCoeffWords(nodes[(size_t)idx].model);
                    int oldSym = nodes[(size_t)idx].model.symIndex;
                    if (oldSym >= 0 && oldSym < (int)dicts.size()) dicts[(size_t)oldSym].usage = std::max(0, dicts[(size_t)oldSym].usage - 1);
                    commitModel(idx, std::move(newM), &ns, ancestors, newM.decisionCode);
                    nodes[(size_t)idx].leaf = true;
                    if (nodes[(size_t)idx].model.symIndex >= 0 && nodes[(size_t)idx].model.symIndex < (int)dicts.size())
                        dicts[(size_t)nodes[(size_t)idx].model.symIndex].usage++;
                    reassignCount++;
                }
            }
            processed++;
        }
        (void)processed;
        recountUsage();
    }

    int oldCoeffCountOf(const Model& m) const {
        if (m.coeffCount > 0) return m.coeffCount;
        return (int)m.coeff.size();
    }

    // ---------------- Final packing ----------------
    void packAndFinalize() {
        int N = (int)nodes.size();
        // Recount usage and prune any unused entries after all optimization.
        recountUsage();
        if (cfg.symbolGlobalOptimization) pruneUnusedDictEntries();
        // Recompute alive list; preserve usage/frequency ordering.
        std::vector<int> aliveIdx;
        for (int i = 0; i < (int)dicts.size(); ++i) if (dicts[(size_t)i].alive) aliveIdx.push_back(i);
        if (cfg.symbolGlobalOptimization) {
            std::sort(aliveIdx.begin(), aliveIdx.end(), [&](int a, int b) {
                if (dicts[(size_t)a].usage != dicts[(size_t)b].usage) return dicts[(size_t)a].usage > dicts[(size_t)b].usage;
                if (dicts[(size_t)a].family != dicts[(size_t)b].family) return dicts[(size_t)a].family < dicts[(size_t)b].family;
                return a < b;
            });
        }
        std::vector<int> remap(dicts.size(), -1);
        std::vector<DictSymbol> dictsFinal;
        for (int oldIdx : aliveIdx) {
            remap[(size_t)oldIdx] = (int)dictsFinal.size();
            dictsFinal.push_back(dicts[(size_t)oldIdx]);
        }
        // Any node referencing a removed entry (should not happen) falls back to polynomial kind
        // with a zero coefficient; keep descriptors valid rather than leaving dangling indices.
        for (auto& n : nodes) {
            if (n.model.kind == SymbolModelDictBlock || n.model.kind == SymbolModelDictCosine) {
                int old = n.model.symIndex;
                if (old >= 0 && old < (int)remap.size() && remap[(size_t)old] >= 0) n.model.symIndex = remap[(size_t)old];
                else {
                    n.model = Model();
                    n.model.kind = SymbolModelPoly;
                    n.model.coeffCount = 1;
                    n.model.q = {0}; n.model.coeff = {0};
                    n.model.step = 1.0f; n.model.lip = 0.0f;
                    n.model.empError = n.empError; n.model.rmsError = n.rmsError;
                    n.model.decisionCode = SymbolDecisionPolyFallback;
                    n.model.flags = SymbolFlagFallback | SymbolFlagCertifiedError;
                    n.decisionCode = SymbolDecisionPolyFallback;
                }
            }
        }
        dicts.swap(dictsFinal);
        int D = (int)dicts.size();

        // Build octree node data and per-LOD bounds.
        OctreeData tree;
        tree.maxLods = maxLods; tree.lodDepth = lodDepth;
        tree.nodes.resize((size_t)N);
        for (int i = 0; i < N; ++i) {
            const auto& n = nodes[(size_t)i];
            OctreeNode o;
            o.center = n.center; o.half = n.half; o.parent = n.parent; o.firstChild = n.firstChild;
            o.depth = n.depth;
            o.flags = (n.leaf ? NodeLeaf : 0u) | ((n.minAbsSample < 0.08f || n.depth == 0) ? NodeNearSurf : 0u);
            o.residualIndex = -1;
            o.maxAvailableLod = maxLods - 1;
            int coeffCount = n.model.coeffCount;
            o.primitiveCount = coeffCount;
            if (!n.leaf) o.explanation = ExplainSymbolSubdivided;
            else if (n.model.decisionCode == SymbolDecisionBudgetLimited) o.explanation = ExplainSymbolBudgetLimited;
            else if (n.model.decisionCode == SymbolDecisionDepthLimited) o.explanation = ExplainSymbolDepthLimited;
            else if (n.model.kind == SymbolModelDictBlock) o.explanation = ExplainSymbolBlock;
            else if (n.model.kind == SymbolModelDictCosine) o.explanation = ExplainSymbolCosine;
            else if (n.model.kind == SymbolModelLocalBlock || n.model.kind == SymbolModelRootBlock) o.explanation = ExplainSymbolLocalBlock;
            else o.explanation = ExplainSymbolPoly;
            if (n.model.residualKind == SymbolResidualCosine && n.model.residualLayers > 0) o.explanation = ExplainSymbolResidual;
            int dictShare = 0;
            if (n.model.kind == SymbolModelDictBlock || n.model.kind == SymbolModelDictCosine) {
                if (n.model.symIndex >= 0 && n.model.symIndex < D) {
                    int denom = std::max(1, dicts[(size_t)n.model.symIndex].usage);
                    dictShare = (int)(dictEntryBytes(dicts[(size_t)n.model.symIndex]) / denom);
                }
            }
            o.memoryBytes = (float)(kDescWords * 4 + modelCoeffWords(n.model) * 4 + dictShare);
            o.evalCost = n.evalCost;
            o.gradientMagMax = n.totalLip;
            o.gradientMagMean = n.model.lip;
            o.curvatureMax = n.empError;
            o.curvatureMean = n.rmsError;
            o.waveletDetail = (n.model.kind == SymbolModelDictCosine) ? (float)__builtin_popcount(n.model.residualKind ? 0u : 0u) : 0.0f;
            o.surfaceProximity = n.minAbsSample;
            o.fitErrorBefore = n.boundaryError;
            o.fitErrorAfter = n.empError;
            if (n.leaf) tree.leafCount++;
            tree.nodes[(size_t)i] = o;
        }
        tree.allocateBounds();
        for (int i = 0; i < N; ++i) {
            for (int l = 0; l < maxLods; ++l) {
                int cutoff = lodDepth[std::min(l, (int)lodDepth.size() - 1)];
                int cur = i;
                while (cur >= 0 && nodes[(size_t)cur].depth > cutoff) cur = nodes[(size_t)cur].parent;
                if (cur < 0) cur = 0;
                tree.errorBounds[(size_t)i * maxLods + l] = nodes[(size_t)cur].empError;
                tree.rmsErrors[(size_t)i * maxLods + l] = nodes[(size_t)cur].rmsError;
                tree.nodes[(size_t)i].errorBound[(size_t)l] = nodes[(size_t)cur].empError;
                tree.nodes[(size_t)i].rmsError[(size_t)l] = nodes[(size_t)cur].rmsError;
            }
        }

        // Layout: header | node descriptors | dict headers | coefficient pool.
        int descBase = kAlgHeaderWords;
        int dictBase = descBase + kDescWords * N;
        int coeffBase = dictBase + kDictWords * D;
        std::vector<int> dictWordOffset((size_t)D, 0);
        std::vector<int> dictPoolWords((size_t)D, 0);
        int poolWords = 0;
        for (int d = 0; d < D; ++d) {
            int cw = coeffWordsFor((int)dicts[(size_t)d].coeff.size(), quantBits);
            dictWordOffset[(size_t)d] = coeffBase + poolWords;
            dictPoolWords[(size_t)d] = cw;
            poolWords += cw;
        }
        int dictPoolTotal = poolWords;
        std::vector<int> nodeWordOffset((size_t)N, 0);
        int nodePoolWords = 0;
        for (int i = 0; i < N; ++i) {
            int c = nodes[(size_t)i].model.coeffCount;
            int cw = modelCoeffWords(nodes[(size_t)i].model);
            nodeWordOffset[(size_t)i] = c > 0 ? coeffBase + poolWords : 0;
            poolWords += cw;
            nodePoolWords += cw;
        }
        std::vector<uint32_t> words((size_t)coeffBase + (size_t)poolWords, 0u);
        auto packCoeffs = [&](int wordOff, const std::vector<int32_t>& q, const std::vector<float>& dec, int count) {
            if (count <= 0) return;
            if (quantBits == 32) {
                for (int k = 0; k < count; ++k) {
                    float v = (k < (int)dec.size()) ? dec[(size_t)k] : 0.0f;
                    words[(size_t)wordOff + (size_t)k] = fbits(v);
                }
            } else if (quantBits == 16) {
                for (int k = 0; k < count; ++k) {
                    int32_t qi = k < (int)q.size() ? q[(size_t)k] : (int32_t)std::lround((double)(k < (int)dec.size() ? dec[(size_t)k] : 0.0f));
                    uint32_t u = (uint32_t)(uint16_t)(int16_t)qi;
                    size_t wi = (size_t)wordOff + (size_t)(k >> 1);
                    words[wi] |= (k & 1) ? (u << 16) : u;
                }
            } else {
                for (int k = 0; k < count; ++k) {
                    int32_t qi = k < (int)q.size() ? q[(size_t)k] : (int32_t)std::lround((double)(k < (int)dec.size() ? dec[(size_t)k] : 0.0f));
                    uint32_t u = (uint32_t)(uint8_t)(int8_t)qi;
                    words[(size_t)wordOff + (size_t)(k >> 2)] |= (u << ((k & 3) * 8));
                }
            }
        };
        for (int d = 0; d < D; ++d) {
            const auto& s = dicts[(size_t)d];
            packCoeffs(dictWordOffset[(size_t)d], s.q, s.coeff, (int)s.coeff.size());
            int wb = dictBase + kDictWords * d;
            words[(size_t)wb + 0] = (uint32_t)(s.family & 0xFF) | (0u << 8);
            words[(size_t)wb + 1] = (uint32_t)dictWordOffset[(size_t)d];
            words[(size_t)wb + 2] = (uint32_t)s.coeff.size();
            words[(size_t)wb + 3] = fbits(s.step);
            words[(size_t)wb + 4] = fbits(s.lip);
            words[(size_t)wb + 5] = s.mask;
            words[(size_t)wb + 6] = fbits(s.error);
            words[(size_t)wb + 7] = (uint32_t)std::max(0, s.usage);
        }
        uint64_t totalLogicalCoeffs = 0;
        for (int i = 0; i < N; ++i) {
            const auto& n = nodes[(size_t)i];
            const auto& m = n.model;
            int wb = descBase + kDescWords * i;
            uint32_t flags = n.flags & 0xFFu;
            uint32_t w0 = (uint32_t)(m.kind & 0xFF) | (flags << 8) |
                          ((uint32_t)(m.transformId & 0xFF) << 16) |
                          ((uint32_t)(m.residualLayers & 0xF) << 24) |
                          ((uint32_t)(m.residualKind & 0xF) << 28);
            uint32_t w1 = ((uint32_t)(m.symIndex >= 0 ? (m.symIndex & 0xFFFF) : 0xFFFFu)) |
                          ((uint32_t)(uint8_t)qOff(m.offX) << 16) | ((uint32_t)(uint8_t)qOff(m.offY) << 24);
            uint32_t w2 = (uint32_t)(uint8_t)qOff(m.offZ) | ((uint32_t)(uint8_t)std::clamp(m.ampByte, 1, 127) << 8);
            int cc = m.coeffCount;
            int off = cc > 0 ? nodeWordOffset[(size_t)i] : 0;
            float fieldLip = std::max(1.0f, n.fieldLip);
            uint32_t meta = ((uint32_t)std::min(n.candidateCount, 63) & 63u) |
                            (((uint32_t)std::min(n.shortlistCount, 63) & 63u) << 6) |
                            (((uint32_t)(n.decisionCode & 7)) << 12) |
                            (((uint32_t)(n.boundType & 1)) << 15) |
                            ((uint32_t)encodeHalfBits(fieldLip) << 16);
            words[(size_t)wb + 0] = w0;
            words[(size_t)wb + 1] = w1;
            words[(size_t)wb + 2] = w2;
            words[(size_t)wb + 3] = (uint32_t)off;
            words[(size_t)wb + 4] = (uint32_t)cc;
            words[(size_t)wb + 5] = fbits(cc > 0 ? m.step : 1.0f);
            words[(size_t)wb + 6] = fbits(m.lip);
            words[(size_t)wb + 7] = fbits(n.certifiedBound);
            words[(size_t)wb + 8] = fbits(n.empError);
            words[(size_t)wb + 9] = fbits(n.evalCost);
            words[(size_t)wb + 10] = meta;
            words[(size_t)wb + 11] = (uint32_t)(uint8_t)qOff(m.qx) | ((uint32_t)(uint8_t)qOff(m.qy) << 8) |
                                     ((uint32_t)(uint8_t)qOff(m.qz) << 16) | ((uint32_t)(uint8_t)qOff(m.qw) << 24);
            totalLogicalCoeffs += (uint64_t)cc;
            if (cc > 0) {
                bool resHeader = (m.kind == SymbolModelDictBlock || m.kind == SymbolModelDictCosine) &&
                                 m.residualKind == SymbolResidualCosine;
                if (resHeader) {
                    words[(size_t)off] = (uint32_t)(m.residualMask & 0xFFFFFFFFull);
                    words[(size_t)off + 1] = (uint32_t)((m.residualMask >> 32) & 0xFFFFFFFFull);
                    packCoeffs(off + 2, m.q, m.coeff, cc);
                } else {
                    packCoeffs(off, m.q, m.coeff, cc);
                }
            }
        }
        auto hdr = defaultAlgHeaderWords();
        hdr.assign(kAlgHeaderWords, 0u);
        hdr[0] = 7u;
        hdr[1] = (uint32_t)descBase;
        hdr[2] = (uint32_t)dictBase;
        hdr[3] = (uint32_t)N;
        hdr[4] = fbits(blendDelta);
        hdr[5] = (uint32_t)quantBits;
        hdr[6] = 0u;
        hdr[7] = (uint32_t)maxDepth;
        hdr[8] = (uint32_t)coeffBase;
        hdr[9] = (uint32_t)D;
        hdr[10] = (uint32_t)maxLods;
        hdr[11] = (uint32_t)poolWords;
        hdr[12] = 0u;
        hdr[13] = 1u; // Lipschitz-bounded approximate scalar field
        hdr[14] = 0u; hdr[15] = 0u;
        for (int i = 0; i < kAlgHeaderWords; ++i) words[(size_t)i] = hdr[i];

        AlgorithmData alg;
        alg.algorithm = CompressionAlgorithm::Symbol;
        alg.evaluatorType = 7;
        alg.gpuWords = std::move(words);
        alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;
        bool useZlib = (cfg.symbolEntropyMode == "zlib" || cfg.symbolEntropyMode == "deflate");
        bool zlibOk = false;
        if (useZlib && alg.gpuWords.size() > (size_t)kAlgHeaderWords) {
            size_t payloadBytes = (alg.gpuWords.size() - kAlgHeaderWords) * 4;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(alg.gpuWords.data() + kAlgHeaderWords);
            if (zlibCompressBytes(src, payloadBytes, alg.compressedBlob) && !alg.compressedBlob.empty()) {
                if (kAlgHeaderWords * 4 + alg.compressedBlob.size() < payloadBytes + kAlgHeaderWords * 4) {
                    alg.zlibStored = true;
                    alg.storedFieldBytes = (uint64_t)kAlgHeaderWords * 4 + alg.compressedBlob.size();
                    zlibOk = true;
                }
            }
        }
        if (!zlibOk) {
            alg.zlibStored = false;
            alg.compressedBlob.clear();
            alg.storedFieldBytes = alg.runtimeFieldBytes;
        }

        // Result statistics.
        out.tree = std::move(tree);
        out.alg = std::move(alg);
        out.descriptorCount = (uint64_t)N;
        out.dictBytes = (uint64_t)D * (uint64_t)(kDictWords * 4) + (uint64_t)dictPoolTotal * 4;
        out.coeffBytes = (uint64_t)nodePoolWords * 4;
        out.blockSymbols = 0; out.cosineSymbols = 0;
        for (const auto& d : dicts) {
            if (d.family == SymbolFamilyBlock) out.blockSymbols++;
            else out.cosineSymbols++;
        }
        int leafN = 0, subdivN = 0, depthLim = 0, budgetLim = 0, classL = 0, certN = 0, empN = 0;
        int blockN = 0, cosN = 0, resN = 0, fbB = 0, fbP = 0;
        int rl1 = 0, rl2 = 0, rl3 = 0;
        for (const auto& n : nodes) {
            if (n.leaf) leafN++; else subdivN++;
            if (n.depthLimited) depthLim++;
            if (n.budgetLimited) budgetLim++;
            if (n.leaf && (n.flags & SymbolFlagCertifiedClass)) classL++;
            if (n.boundType == 1) certN++; else empN++;
            if (n.model.kind == SymbolModelDictBlock) blockN++;
            else if (n.model.kind == SymbolModelDictCosine) cosN++;
            else if (n.model.kind == SymbolModelLocalBlock || n.model.kind == SymbolModelRootBlock) fbB++;
            else if (n.model.kind == SymbolModelPoly) fbP++;
            if (n.model.residualKind == SymbolResidualCosine && n.model.residualLayers > 0) {
                resN++;
                if (n.model.residualLayers == 1) rl1++;
                else if (n.model.residualLayers == 2) rl2++;
                else rl3++;
            }
        }
        out.blockNodes = blockN; out.cosineNodes = cosN; out.residualNodes = resN;
        out.fallbackBlockNodes = fbB; out.fallbackPolyNodes = fbP;
        out.leafNodes = leafN; out.subdividedNodes = subdivN;
        out.depthLimited = depthLim; out.budgetLimited = budgetLim;
        out.classifiedLeaves = classL; out.boundCertifiedNodes = certN; out.boundEmpiricalNodes = empN;
        out.residualLayer1 = rl1; out.residualLayer2 = rl2; out.residualLayer3 = rl3;
        out.prunedSymbols = prunedCount; out.mergedSymbols = mergedCount; out.reassignedNodes = reassignCount;
        out.splitSymbols = splitCount;
        out.candidateEvals = candidateEvals;
        out.blendDelta = blendDelta; out.quantBits = quantBits;
        // entropy of final node symbol/model choices (bits/node)
        double entropy = 0.0;
        {
            int fallbackTotal = fbB + fbP + subdivN;
            std::vector<int> freq;
            for (const auto& d : dicts) freq.push_back(d.usage);
            if (fallbackTotal > 0) freq.push_back(fallbackTotal);
            double tot = 0;
            for (int f : freq) tot += f;
            if (tot > 0) {
                for (int f : freq) if (f > 0) { double p = (double)f / tot; entropy -= p * std::log2(p); }
            }
        }
        out.entropyBits = (float)entropy;
        out.globalStatus = globalStatus;
        out.globalOptimized = (globalStatus == "bounded_greedy");
        out.budgetExhausted = budgetExhausted;
    }

    bool run(SymbolBuildResult& res, std::string* errOut) {
        tStart = nowSeconds();
        if (ref.gridDim < 2 || ref.gridHostCache.size() != (size_t)ref.gridDim * ref.gridDim * ref.gridDim) {
            if (errOut) *errOut = "invalid reference grid for symbol algorithm";
            return false;
        }
        nodes.clear(); dicts.clear();
        out.patchCount = 0; candidateEvals = 0; splitCount = mergedCount = prunedCount = reassignCount = 0;
        // Train dictionary within memory budget allowance.
        std::vector<Patch> patches = extractPatches();
        // coarse guard: if dictionary would consume most of a tight memory budget, reduce symbol capacity.
        {
            int savedMax = cfg.symbolMaxSymbols;
            (void)savedMax;
            int fams = (cfg.symbolEnableBlockFamily ? 1 : 0) + (cfg.symbolEnableCosineFamily ? 1 : 0);
            if (fams > 0 && cfg.symbolMaxSymbols > 0 && memoryBudget < 1LL * 1024 * 1024) {
                int Kmax = std::max(1, cfg.symbolMaxSymbols / fams);
                int blockWords = coeffWordsFor(kPatchPts, quantBits);
                int cosWords = coeffWordsFor(std::clamp(cfg.symbolMaxCoeffs, 1, kCosModes), quantBits);
                int64_t perCluster = (int64_t)kDictWords * 4 * fams + ((cfg.symbolEnableBlockFamily ? blockWords : 0) + (cfg.symbolEnableCosineFamily ? cosWords : 0)) * 4LL;
                int64_t allowed = std::max<int64_t>(0, (int64_t)((double)memoryBudget * 0.35) - 2048);
                int maxK = perCluster > 0 ? (int)(allowed / perCluster) : Kmax;
                maxK = std::clamp(maxK, 1, Kmax);
                if (maxK < Kmax) {
                    // Temporarily limit patches and maxSymbols through a local shadow not allowed
                    // by const cfg; instead truncate dictionary entries after training below.
                }
            }
        }
        trainDictionary(patches);
        // Memory guard: drop lowest-frequency/lowest-training duplicate entries if dict alone is excessive.
        if (memoryBudget < 1LL * 1024 * 1024 && !dicts.empty()) {
            int64_t rootFixed = fixedBytesPerNode();
            while (!dicts.empty()) {
                int64_t db = 0;
                for (const auto& d : dicts) if (d.alive) db += dictEntryBytes(d);
                if (db + rootFixed + 2048 <= memoryBudget) break;
                int drop = -1;
                for (int i = 0; i < (int)dicts.size(); ++i) if (dicts[(size_t)i].alive && (drop < 0 || dicts[(size_t)i].trainingCount < dicts[(size_t)drop].trainingCount)) drop = i;
                if (drop < 0) break;
                dicts[(size_t)drop].alive = false;
                prunedCount++;
            }
        }
        projectedDictBytes = 0;
        for (const auto& d : dicts) if (d.alive) projectedDictBytes += dictEntryBytes(d);
        for (auto& d : dicts) d.usage = 0;

        BuildNode root;
        root.center = Vec3{(ref.gridMin.x + ref.gridMax.x) * 0.5f,
                           (ref.gridMin.y + ref.gridMax.y) * 0.5f,
                           (ref.gridMin.z + ref.gridMax.z) * 0.5f};
        root.half = (ref.gridMax.x - ref.gridMin.x) * 0.5f;
        root.parent = -1; root.depth = 0;
        nodes.push_back(root);
        projectedFixedBytes = fixedBytesPerNode();
        projectedCoeffWords = 0;
        std::vector<int> anc;
        runBuildNode(0, anc);

        // Global dictionary optimization pass (prune/merge/reassign/sort), bounded by time.
        double tOpt0 = nowSeconds();
        int beforeD = 0;
        for (const auto& d : dicts) if (d.alive) beforeD++;
        recountUsage();
        if (cfg.symbolGlobalOptimization) {
            mergeDuplicateDictEntries();
            tryReassignLeaves();
            recountUsage();
            pruneUnusedDictEntries();
        }
        tOptimize = nowSeconds() - tOpt0;
        if (timeAborted || budgetExhausted) globalStatus = "bounded_heuristic";
        else if (!cfg.symbolGlobalOptimization) globalStatus = "disabled";
        else if (optimizeTimeExceeded) globalStatus = "budget_limited";
        else globalStatus = "bounded_greedy";
        (void)beforeD;
        packAndFinalize();
        out.fitTimeSec = (float)tFit;
        out.optimizeTimeSec = (float)tOptimize;
        out.globalStatus = globalStatus;
        out.globalOptimized = globalStatus == "bounded_greedy";
        out.budgetExhausted = budgetExhausted;
        out.log.push_back(fmt("Symbol dictionary algorithm: %d nodes (%d leaves, depth %d), dictionary %d entries [block=%d cosine=%d] (%.1f KB headers+coeffs), %llu node coefficient words (%.1f KB), %llu patches, candidates=%llu, nodes block=%d cosine=%d residual=%d fallbackBlock=%d fallbackPoly=%d, decisions subdiv=%d depthLim=%d budgetLim=%d, pruned=%d merged=%d split=%d reassigned=%d, bound certified=%d empirical=%d classified=%d, entropy=%.2f bits/node, status=%s, quant=%d-bit, blend=%.3f, fit=%.3fs optimize=%.3fs total=%.3fs",
            (int)nodes.size(), out.leafNodes, maxDepth,
            out.blockSymbols + out.cosineSymbols, out.blockSymbols, out.cosineSymbols,
            (double)out.dictBytes / 1024.0, (unsigned long long)(out.coeffBytes / 4), (double)out.coeffBytes / 1024.0,
            (unsigned long long)out.patchCount, (unsigned long long)out.candidateEvals,
            out.blockNodes, out.cosineNodes, out.residualNodes, out.fallbackBlockNodes, out.fallbackPolyNodes,
            out.subdividedNodes, out.depthLimited, out.budgetLimited,
            out.prunedSymbols, out.mergedSymbols, out.splitSymbols, out.reassignedNodes,
            out.boundCertifiedNodes, out.boundEmpiricalNodes, out.classifiedLeaves, out.entropyBits,
            out.globalStatus.c_str(), quantBits, blendDelta, out.fitTimeSec, out.optimizeTimeSec, out.fitTimeSec + out.optimizeTimeSec));
        return true;
    }
};

} // namespace

bool buildSymbolAlgorithm(GpuReference& ref, const CompressionConfig& cfg,
                          const SymmetryInfo& sym, const SpectralInfo& spectral,
                          SymbolBuildResult& out, std::string* errOut) {
    Builder b(ref, cfg, sym, spectral, out);
    return b.run(out, errOut);
}

} // namespace sdfc
