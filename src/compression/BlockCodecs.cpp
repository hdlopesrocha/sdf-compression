#include "BlockCodecs.hpp"
#include "Algorithms.hpp"
#include "Serialization.hpp"
#include "../core/Util.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace sdfc {

// ---------------------------------------------------------------------------
// Bit / varint / word-pool helpers
// ---------------------------------------------------------------------------
void BitWriter::writeBits(uint32_t value, int bits) {
    if (bits <= 0) return;
    uint64_t mask = (bits >= 32) ? 0xFFFFFFFFull : ((1ull << bits) - 1ull);
    value &= (uint32_t)mask;
    for (int i = 0; i < bits; ++i) {
        if ((bitPos & 7u) == 0u) bytes.push_back(0);
        if ((value >> i) & 1u) bytes.back() |= (uint8_t)(1u << (bitPos & 7u));
        bitPos++;
    }
}
void BitWriter::alignByte() { while (bitPos & 7u) { if ((bitPos & 7u) == 0u) break; bitPos++; if (((bitPos - 1) & 7u) == 7u) {} } }
void BitWriter::varU32(uint32_t v) {
    alignByte();
    while (v >= 0x80u) { bytes.push_back((uint8_t)((v & 0x7Fu) | 0x80u)); v >>= 7u; }
    bytes.push_back((uint8_t)v);
}
void BitWriter::varS32(int32_t v) { uint32_t z = ((uint32_t)v << 1) ^ (uint32_t)(v >> 31); varU32(z); }

uint32_t BitReader::readBits(int bits) {
    if (bits <= 0) return 0;
    uint32_t out = 0;
    for (int i = 0; i < bits; ++i) {
        size_t bi = bitPos >> 3u;
        if (bi >= sizeBytes) { ok = false; return out; }
        if ((data[bi] >> (bitPos & 7u)) & 1u) out |= (1u << i);
        bitPos++;
    }
    return out;
}
void BitReader::alignByte() { if (bitPos & 7u) bitPos = (bitPos + 7u) & ~7u; }
uint32_t BitReader::varU32() {
    alignByte();
    uint32_t v = 0; int shift = 0;
    while (true) {
        size_t bi = bitPos >> 3u;
        if (bi >= sizeBytes) { ok = false; return 0; }
        uint8_t b = data[bi]; bitPos += 8;
        v |= (uint32_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) break;
        shift += 7; if (shift > 28) { ok = false; return 0; }
    }
    return v;
}
int32_t BitReader::varS32() { uint32_t z = varU32(); return (int32_t)((z >> 1) ^ (uint32_t)(-(int32_t)(z & 1u))); }

void appendBytesAsWords(std::vector<uint32_t>& words, const std::vector<uint8_t>& bytes) {
    size_t nw = (bytes.size() + 3) / 4;
    size_t base = words.size();
    words.resize(base + nw, 0u);
    for (size_t i = 0; i < bytes.size(); ++i) words[base + (i >> 2)] |= ((uint32_t)bytes[i] << ((i & 3) * 8));
}
std::vector<uint8_t> wordsToBytes(const std::vector<uint32_t>& words, size_t wordOffset) {
    std::vector<uint8_t> out;
    if (wordOffset >= words.size()) return out;
    out.resize((words.size() - wordOffset) * 4);
    for (size_t i = 0; i < out.size() / 4; ++i) {
        uint32_t w = words[wordOffset + i];
        out[i*4+0] = (uint8_t)(w & 255u); out[i*4+1] = (uint8_t)((w >> 8) & 255u);
        out[i*4+2] = (uint8_t)((w >> 16) & 255u); out[i*4+3] = (uint8_t)((w >> 24) & 255u);
    }
    return out;
}
void appendWords(std::vector<uint32_t>& dst, const std::vector<uint32_t>& src) { dst.insert(dst.end(), src.begin(), src.end()); }
static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float ubits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static uint32_t zigzag(int32_t v) { return ((uint32_t)v << 1) ^ (uint32_t)(v >> 31); }
static constexpr uint32_t kRuntimeCacheFlag = 0x80000000u;

static void writeCodecHeader(std::vector<uint32_t>& w, int type, int dim, const Vec3& mn, const Vec3& mx,
                             uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
                             uint32_t w12, uint32_t w13, uint32_t w14, uint32_t w15) {
    w.assign(16, 0u);
    w[0] = (uint32_t)type; w[1] = (uint32_t)dim; w[2] = w2; w[3] = w3; w[4] = w4; w[5] = w5;
    w[6] = fbits(mn.x); w[7] = fbits(mn.y); w[8] = fbits(mn.z);
    w[9] = fbits(mx.x); w[10] = fbits(mx.y); w[11] = fbits(mx.z);
    w[12] = w12; w[13] = w13; w[14] = w14; w[15] = w15;
}

void finalizeDiskPayload(std::vector<uint32_t>& words, int descBase, int descWords, int poolStart,
                         const std::vector<uint32_t>& pool, bool useZlib, int& headerFlagsWord) {
    int flagsIndex = 15;
    uint32_t flags = words.size() > (size_t)flagsIndex ? words[flagsIndex] : 0u;
    words.resize((size_t)poolStart);
    bool compressed = false;
    std::vector<uint8_t> blob;
    if (useZlib && !pool.empty()) {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(pool.data());
        size_t nbytes = pool.size() * 4;
        if (zlibCompressBytes(bytes, nbytes, blob) && !blob.empty() && blob.size() + 8 < nbytes) compressed = true;
    }
    if (compressed) {
        words.push_back((uint32_t)pool.size());
        words.push_back((uint32_t)blob.size());
        size_t base = words.size();
        size_t nw = (blob.size() + 3) / 4;
        words.resize(base + nw, 0u);
        for (size_t i = 0; i < blob.size(); ++i) words[base + (i >> 2)] |= ((uint32_t)blob[i] << ((i & 3) * 8));
        flags |= 0x100u;
    } else {
        appendWords(words, pool);
        flags &= ~0x100u;
    }
    words[13] = (uint32_t)poolStart;
    words[14] = words[14]; // descWords set by caller
    words[15] = flags;
    headerFlagsWord = (int)flags;
    (void)descBase; (void)descWords;
}

bool extractDiskPool(const std::vector<uint32_t>& diskWords, std::vector<uint32_t>& poolOut, std::string* err) {
    poolOut.clear();
    if (diskWords.size() < 16) { if (err) *err = "truncated codec header"; return false; }
    uint32_t flags = diskWords[15];
    if ((flags & 0x100u) == 0u) {
        if ((size_t)diskWords[13] > diskWords.size()) { if (err) *err = "pool base out of bounds"; return false; }
        poolOut.assign(diskWords.begin() + diskWords[13], diskWords.end());
        return true;
    }
    if ((size_t)diskWords[13] + 2 > diskWords.size()) { if (err) *err = "truncated compressed pool header"; return false; }
    uint32_t poolWords = diskWords[diskWords[13]];
    uint32_t blobBytes = diskWords[diskWords[13] + 1];
    if (poolWords > 64u * 1024u * 1024u) { if (err) *err = "compressed pool word count out of supported range"; return false; }
    size_t blobStart = (size_t)diskWords[13] + 2;
    if (blobBytes > diskWords.size() * 4 || (size_t)blobStart * 4 + blobBytes > diskWords.size() * 4) { if (err) *err = "truncated compressed pool"; return false; }
    // unpack blob bytes
    std::vector<uint8_t> blob(blobBytes, 0u);
    for (uint32_t i = 0; i < blobBytes; ++i) {
        size_t wi = blobStart + (i >> 2);
        if (wi < diskWords.size()) blob[i] = (uint8_t)((diskWords[wi] >> ((i & 3) * 8)) & 255u);
    }
    std::vector<uint8_t> raw;
    if (!zlibDecompressBytes(blob.data(), blob.size(), (size_t)poolWords * 4, raw)) {
        if (err) *err = "failed to inflate codec payload pool"; return false;
    }
    poolOut.resize(poolWords);
    for (size_t i = 0; i < poolWords; ++i) {
        uint32_t v = 0;
        v |= (uint32_t)raw[i*4+0] | ((uint32_t)raw[i*4+1] << 8) | ((uint32_t)raw[i*4+2] << 16) | ((uint32_t)raw[i*4+3] << 24);
        poolOut[i] = v;
    }
    return true;
}

std::vector<uint32_t> buildCacheRuntimeWords(int evaluatorType, int dim, const Vec3& mn, const Vec3& mx,
                                             const std::vector<std::vector<float>>& grids, int w2, int w3,
                                             int quantBits, uint32_t extraFlags) {
    std::vector<uint32_t> words(16, 0u);
    int numLods = std::max(1, (int)grids.size());
    words[0] = (uint32_t)evaluatorType; words[1] = (uint32_t)dim; words[2] = (uint32_t)w2; words[3] = (uint32_t)w3;
    words[4] = (uint32_t)numLods; words[5] = (uint32_t)quantBits;
    words[6] = fbits(mn.x); words[7] = fbits(mn.y); words[8] = fbits(mn.z);
    words[9] = fbits(mx.x); words[10] = fbits(mx.y); words[11] = fbits(mx.z);
    words[12] = 0; words[13] = 0; words[14] = 0; words[15] = kRuntimeCacheFlag | extraFlags; // bit31 = runtime cache marker
    size_t samples = (size_t)dim * dim * dim;
    size_t halfWords = (samples + 1) / 2;
    for (int l = 0; l < numLods; ++l) {
        size_t base = words.size();
        words.resize(base + halfWords, 0u);
        const std::vector<float>& g = grids[(size_t)l];
        for (size_t i = 0; i < samples; ++i) {
            float v = i < g.size() ? g[i] : 0.0f;
            uint16_t h = encodeHalfBits(v);
            if ((i & 1u) == 0u) words[base + (i >> 1)] = (uint32_t)h;
            else words[base + (i >> 1)] |= ((uint32_t)h << 16);
        }
    }
    return words;
}

bool validateCacheRuntimeWords(const std::vector<uint32_t>& w, int expectedType, int dim, std::string* err) {
    if (w.size() < 16) { if (err) *err = "truncated runtime cache header"; return false; }
    if ((int)w[0] != expectedType) { if (err) *err = "runtime evaluator type mismatch"; return false; }
    if ((int)w[1] != dim) { if (err) *err = "runtime cache dimension mismatch"; return false; }
    if ((w[15] & kRuntimeCacheFlag) == 0u) { if (err) *err = "missing runtime cache marker"; return false; }
    int lods = (int)w[4];
    if (lods < 1 || lods > kMaxLods) { if (err) *err = "invalid runtime cache LOD count"; return false; }
    size_t samples = (size_t)dim * dim * dim;
    size_t halfWords = (samples + 1) / 2;
    if (w.size() < 16 + (size_t)lods * halfWords) { if (err) *err = "truncated runtime cache grids"; return false; }
    return true;
}

static int chooseBlockSize(int dim, int requested) {
    int candidates[6] = {requested, 16, 8, 4, 2, 1};
    for (int c : candidates) {
        if (c >= 2 && c <= 32 && (dim % c) == 0) return c;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Predictive codec
// ---------------------------------------------------------------------------
int predictiveLayerBits(int quantBits, int layers, int layer) {
    if (layers <= 1) return quantBits;
    if (layers == 2) return layer == 0 ? std::max(4, quantBits / 2) : quantBits;
    // layers >= 3
    if (layer == 0) return std::max(4, quantBits / 3);
    if (layer == 1) return std::max(4, (2 * quantBits) / 3);
    return quantBits;
}

static std::string lowerStr(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c){ return (char)std::tolower(c); });
    return s;
}

bool validatePredictiveConfig(const CompressionConfig& cfg, std::string* err) {
    int qb = cfg.predictiveQuantBits;
    if (!(qb == 8 || qb == 10 || qb == 12 || qb == 16 || qb == 24)) {
        if (err) *err = "predictive quantization bits must be 8, 10, 12, 16 or 24";
        return false;
    }
    if (cfg.predictiveBlockSize < 2 || cfg.predictiveBlockSize > 32) {
        if (err) *err = "predictive block size must be in [2,32]";
        return false;
    }
    std::string p = lowerStr(cfg.predictivePredictor);
    if (!(p == "auto" || p == "adaptive" || p == "first" || p == "linear" || p == "gradient" || p == "second" || p == "second_order")) {
        if (err) *err = "unknown predictive predictor '" + cfg.predictivePredictor + "'";
        return false;
    }
    std::string e = lowerStr(cfg.predictiveEntropy);
    if (!(e == "raw" || e == "zlib" || e == "deflate")) {
        if (err) *err = "unknown predictive entropy mode '" + cfg.predictiveEntropy + "'";
        return false;
    }
    if (cfg.predictiveLods < 1 || cfg.predictiveLods > 3) {
        if (err) *err = "predictive progressive layers must be in [1,3]";
        return false;
    }
    return true;
}

float predictivePredict(float* grid, int B, int x, int y, int z, int predictor, int8_t wxB, int8_t wyB, int8_t wzB, float anchor) {
    auto at = [&](int xx, int yy, int zz) -> float { return grid[(size_t)xx + (size_t)B * ((size_t)yy + (size_t)B * (size_t)zz)]; };
    bool hx = x > 0, hy = y > 0, hz = z > 0;
    auto causalFallback = [&]() -> float {
        if (hx) return at(x-1,y,z);
        if (hy) return at(x,y-1,z);
        if (hz) return at(x,y,z-1);
        return anchor;
    };
    if (predictor == 0) return causalFallback();
    if (predictor == 1) {
        float wx = wxB / 64.0f, wy = wyB / 64.0f, wz = wzB / 64.0f;
        float sumW = 0.0f, sumV = 0.0f;
        if (hx) { sumW += std::fabs(wx); sumV += wx * at(x-1,y,z); }
        if (hy) { sumW += std::fabs(wy); sumV += wy * at(x,y-1,z); }
        if (hz) { sumW += std::fabs(wz); sumV += wz * at(x,y,z-1); }
        if (sumW < 1e-4f) return causalFallback();
        return sumV / sumW;
    }
    if (predictor == 2) {
        if (hx && hy) return at(x-1,y,z) + at(x,y-1,z) - at(x-1,y-1,z);
        if (hx && hz) return at(x-1,y,z) + at(x,y,z-1) - at(x-1,y,z-1);
        if (hy && hz) return at(x,y-1,z) + at(x,y,z-1) - at(x,y-1,z-1);
        return causalFallback();
    }
    // predictor == 3 second-order directional extrapolation
    float sum = 0.0f; int cnt = 0;
    if (x >= 2) { sum += 2.0f * at(x-1,y,z) - at(x-2,y,z); cnt++; }
    if (y >= 2) { sum += 2.0f * at(x,y-1,z) - at(x,y-2,z); cnt++; }
    if (z >= 2) { sum += 2.0f * at(x,y,z-1) - at(x,y,z-2); cnt++; }
    if (cnt == 0) return causalFallback();
    return sum / (float)cnt;
}

void fitLinearPredictorWeights(const float* samples, int B, int8_t& wxB, int8_t& wyB, int8_t& wzB) {
    // Fit a,b,c for S(x,y,z) ~ a*S(x-1,y,z)+b*S(x,y-1,z)+c*S(x,y,z-1) using normal equations on
    // original samples; quantized weights are used identically by encoder and decoder.
    double A[3][3] = {{0,0,0},{0,0,0},{0,0,0}}; double b[3] = {0,0,0};
    bool haveAny = false;
    for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
        if (x == 0 || y == 0 || z == 0) continue;
        auto S = [&](int xx, int yy, int zz) { return (double)samples[(size_t)xx + (size_t)B*((size_t)yy + (size_t)B*(size_t)zz)]; };
        double v[3] = {S(x-1,y,z), S(x,y-1,z), S(x,y,z-1)};
        double t = S(x,y,z);
        for (int i = 0; i < 3; ++i) { b[i] += v[i] * t; for (int j = 0; j < 3; ++j) A[i][j] += v[i] * v[j]; }
        haveAny = true;
    }
    double w[3] = {0.5, 0.3, 0.2};
    if (haveAny) {
        // Ridge regularization to avoid instability in constant blocks.
        for (int i = 0; i < 3; ++i) A[i][i] += 1e-6;
        // Gaussian elimination 3x3
        double M[3][4];
        for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) M[i][j] = A[i][j]; M[i][3] = b[i]; }
        bool singular = false;
        for (int col = 0; col < 3; ++col) {
            int piv = col;
            for (int r = col + 1; r < 3; ++r) if (std::fabs(M[r][col]) > std::fabs(M[piv][col])) piv = r;
            if (std::fabs(M[piv][col]) < 1e-12) { singular = true; break; }
            if (piv != col) for (int c = col; c < 4; ++c) std::swap(M[piv][c], M[col][c]);
            for (int r = 0; r < 3; ++r) if (r != col) {
                double f = M[r][col] / M[col][col];
                for (int c = col; c < 4; ++c) M[r][c] -= f * M[col][c];
            }
        }
        if (!singular) {
            for (int i = 0; i < 3; ++i) {
                double v = M[i][3] / M[i][i];
                if (!std::isfinite(v)) v = (i == 0 ? 0.5 : (i == 1 ? 0.3 : 0.2));
                w[i] = std::clamp(v, -1.5, 1.5);
            }
        }
    }
    double sum = std::fabs(w[0]) + std::fabs(w[1]) + std::fabs(w[2]);
    if (sum < 1e-5) { w[0] = 0.5; w[1] = 0.3; w[2] = 0.2; sum = 1.0; }
    // Store signed int8 weights scaled /64; clamp to [-127,127].
    auto q = [](double v) -> int8_t {
        double s = v * 64.0;
        if (s > 127.0) s = 127.0; if (s < -127.0) s = -127.0;
        int r = (int)std::lround(s);
        return (int8_t)std::clamp(r, -127, 127);
    };
    wxB = q(w[0]); wyB = q(w[1]); wzB = q(w[2]);
}

namespace {

struct PredictiveEncodedBlock {
    uint32_t desc[12] = {0};
    std::vector<uint32_t> pool;
    std::vector<std::vector<int32_t>> q; // layers x B^3
    int predictorUsed = 0;
    double score = 1e30;
    float maxErr = 0.0f, rmsErr = 0.0f;
    int rawBytes = 0;
};

void encodeQStream(const std::vector<int32_t>& q, int bits, bool useRle, std::vector<uint32_t>& outWords, bool& usedRle, bool& empty) {
    size_t n = q.size();
    empty = true;
    for (int32_t v : q) if (v != 0) { empty = false; break; }
    outWords.clear(); usedRle = false;
    if (empty) return;
    // Raw bitstream.
    BitWriter bw;
    for (int32_t v : q) bw.writeBits((uint32_t)v & ((bits >= 32) ? 0xFFFFFFFFu : ((1u << bits) - 1u)), bits);
    std::vector<uint32_t> raw; appendBytesAsWords(raw, bw.bytes);
    std::vector<uint32_t> best = raw;
    if (useRle) {
        BitWriter rw;
        for (size_t i = 0; i < n; ) {
            size_t j = i + 1;
            while (j < n && q[j] == q[i] && (j - i) < 0x3FFFFFFFu) ++j;
            rw.varU32((uint32_t)(j - i));
            rw.varS32(q[i]);
            i = j;
        }
        std::vector<uint32_t> rle; appendBytesAsWords(rle, rw.bytes);
        if (rle.size() < best.size()) { best = rle; usedRle = true; }
    }
    outWords = std::move(best);
}

bool decodeQStream(const uint32_t* pool, int poolWords, int offsetPlus1, int count, int bits, bool rle, std::vector<int32_t>& qOut) {
    qOut.assign((size_t)count, 0);
    if (offsetPlus1 <= 0) return true;
    int off = offsetPlus1 - 1;
    if (off < 0 || off >= poolWords) return false;
    BitReader br;
    br.data = reinterpret_cast<const uint8_t*>(pool + off);
    br.sizeBytes = (size_t)(poolWords - off) * 4;
    if (!rle) {
        int maskBits = bits;
        for (int i = 0; i < count && br.ok; ++i) {
            uint32_t u = br.readBits(maskBits);
            if (maskBits < 32 && (u & (1u << (maskBits - 1)))) u |= ~((1u << maskBits) - 1u);
            qOut[(size_t)i] = (int32_t)u;
        }
        return br.ok;
    }
    int idx = 0;
    while (idx < count && br.ok) {
        uint32_t run = br.varU32();
        int32_t v = br.varS32();
        if (!br.ok || run == 0u || run > (uint32_t)(count - idx)) { br.ok = false; break; }
        for (uint32_t k = 0; k < run; ++k) qOut[(size_t)idx++] = v;
    }
    return br.ok && idx == count;
}

// Encode one block with a fixed predictor and layer count. The step/bias planning and the
// actual causal reconstruction use only reconstructed causal neighbours (encoder == decoder).
PredictiveEncodedBlock encodePredictiveOne(const std::vector<float>& samples, int B, int quantBits, int layers,
                                           int predictor, bool useRle) {
    PredictiveEncodedBlock res;
    res.predictorUsed = predictor;
    int N = B * B * B;
    res.q.assign((size_t)layers, std::vector<int32_t>((size_t)N, 0));
    float anchor = samples.empty() ? 0.0f : samples[0];
    int8_t wx = 0, wy = 0, wz = 0;
    if (predictor == 1) fitLinearPredictorWeights(samples.data(), B, wx, wy, wz);
    auto at = [&](const std::vector<float>& g, int x, int y, int z) { return g[(size_t)x + (size_t)B * ((size_t)y + (size_t)B * (size_t)z)]; };
    auto aidx = [&](int x, int y, int z) { return (size_t)x + (size_t)B * ((size_t)y + (size_t)B * (size_t)z); };
    std::vector<float> biasArr(1, 0.0f);
    std::vector<float> step((size_t)layers, 1.0f);
    std::vector<std::vector<float>> reconLayers((size_t)layers, std::vector<float>((size_t)N, 0.0f));
    std::vector<float> biasList((size_t)layers, 0.0f);
    float bias = 0.0f;
    for (int l = 0; l < layers; ++l) {
        int bits = predictiveLayerBits(quantBits, layers, l);
        int maxQ = (1 << std::min(bits - 1, 30)) - 1;
        if (maxQ < 1) maxQ = 1;
        // Planning pass: use original sample grid as a proxy for causal predictions to estimate scale.
        double sumTarget = 0.0; int count = 0;
        std::vector<double> planTarget((size_t)N, 0.0);
        std::vector<float> planGrid = samples; // original values; prediction is causal on this proxy grid
        for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
            size_t idx = aidx(x,y,z);
            // predictor operates on planGrid; note planGrid[x,y,z] is original at current sample not used by causal lookup
            float pred = predictivePredict(planGrid.data(), B, x, y, z, predictor, wx, wy, wz, anchor);
            double lower = 0.0;
            for (int pl = 0; pl < l; ++pl) lower += (double)res.q[(size_t)pl][idx] * (double)step[(size_t)pl];
            double target = (double)samples[idx] - pred - lower - (l == 0 ? 0.0 : (double)bias);
            planTarget[idx] = target;
            if (l == 0) { sumTarget += target; count++; }
        }
        if (l == 0) {
            bias = count > 0 ? (float)(sumTarget / count) : 0.0f;
            biasArr[0] = bias;
        }
        biasList[(size_t)l] = (l == 0 ? bias : 0.0f);
        double maxAbs = 0.0;
        for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
            size_t idx = aidx(x,y,z);
            double target = planTarget[idx] - (l == 0 ? (double)bias : 0.0);
            maxAbs = std::max(maxAbs, std::fabs(target));
        }
        double st = std::max(maxAbs * 1.08, 1e-7) / (double)maxQ;
        float stepF = (float)std::max(st, 1e-7);
        // Causal encoding pass (up to two scale adjustments if clipping occurs).
        for (int attempt = 0; attempt < 3; ++attempt) {
            std::vector<int32_t> qcur((size_t)N, 0);
            std::vector<float> grid((size_t)N, 0.0f);
            bool clipped = false;
            double maxErrLocal = 0.0, sumSq = 0.0;
            float storedBias = bias;
            for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
                size_t idx = aidx(x,y,z);
                float pred = predictivePredict(grid.data(), B, x, y, z, predictor, wx, wy, wz, anchor);
                double lower = storedBias;
                for (int pl = 0; pl < l; ++pl) lower += (double)res.q[(size_t)pl][idx] * (double)step[(size_t)pl];
                double target = (double)samples[idx] - pred - lower;
                double qf = target / (double)stepF;
                if (qf > (double)maxQ || qf < -(double)maxQ - 1.0) clipped = true;
                long long qi = (long long)std::llround(qf);
                if (qi > maxQ) qi = maxQ;
                if (qi < -(long long)maxQ - 1) qi = -(long long)maxQ - 1;
                qcur[idx] = (int32_t)qi;
                double rec = (double)pred + lower + (double)qi * (double)stepF;
                grid[idx] = (float)rec;
                double err = rec - (double)samples[idx];
                maxErrLocal = std::max(maxErrLocal, std::fabs(err));
                sumSq += err * err;
            }
            if (clipped && attempt < 2) {
                // Increase step based on worst actual target ratio and redo.
                double worstRatio = 0.0;
                // recompute using previous grid plan is costly; simply scale by 1.6 and retry.
                stepF = (float)((double)stepF * 1.6);
                continue;
            }
            res.q[(size_t)l] = std::move(qcur);
            reconLayers[(size_t)l] = std::move(grid);
            step[(size_t)l] = stepF;
            if (l == layers - 1) { res.maxErr = (float)maxErrLocal; res.rmsErr = (float)std::sqrt(sumSq / (double)N); }
            break;
        }
    }
    // Encode streams for each layer.
    std::vector<std::vector<uint32_t>> streams((size_t)layers);
    std::vector<uint8_t> rleFlags((size_t)layers, 0), emptyFlags((size_t)layers, 1);
    for (int l = 0; l < layers; ++l) {
        int bits = predictiveLayerBits(quantBits, layers, l);
        bool rleTmp = false, emptyTmp = false;
        encodeQStream(res.q[(size_t)l], bits, useRle && bits <= 24, streams[(size_t)l], rleTmp, emptyTmp);
        rleFlags[(size_t)l] = rleTmp ? 1 : 0; emptyFlags[(size_t)l] = emptyTmp ? 1 : 0;
    }
    // Fill descriptor (offsets will be assigned by caller after appending to global pool).
    uint32_t w0 = (uint32_t)(predictor & 0xFF);
    int8_t w1 = wx, w2 = wy, w3 = wz;
    // Flags: layer RLE bits at 8..10 (filled here); zero streams handled by offset=0.
    uint32_t rleMask = 0;
    for (int l = 0; l < layers; ++l) if (rleFlags[(size_t)l]) rleMask |= (1u << (8 + l));
    res.desc[0] = w0 | rleMask;
    res.desc[1] = (uint32_t)layers;
    res.desc[2] = 0; res.desc[3] = 0; res.desc[4] = 0;
    res.desc[5] = fbits(step[0]);
    res.desc[6] = fbits(layers > 1 ? step[1] : 1.0f);
    res.desc[7] = fbits(layers > 2 ? step[2] : 1.0f);
    res.desc[8] = fbits(bias);
    res.desc[9] = fbits(anchor);
    res.desc[10] = (uint32_t)(uint8_t)wx | ((uint32_t)(uint8_t)wy << 8) | ((uint32_t)(uint8_t)wz << 16);
    res.desc[11] = fbits(res.maxErr);
    // Build temporary pool and remember offsets to assign desc[2..4] after global append.
    // Store streams sequentially in res.pool; record relative offsets.
    std::vector<uint32_t> offsets((size_t)layers, 0);
    for (int l = 0; l < layers; ++l) {
        if (emptyFlags[(size_t)l]) { offsets[(size_t)l] = 0; continue; }
        size_t off = res.pool.size();
        appendWords(res.pool, streams[(size_t)l]);
        offsets[(size_t)l] = (uint32_t)(off + 1); // +1 so 0 means empty
    }
    for (int l = 0; l < 3; ++l) res.desc[2 + l] = l < layers ? offsets[(size_t)l] : 0;
    int rawBytes = 0; for (auto& s : streams) rawBytes += (int)s.size() * 4;
    res.rawBytes = rawBytes;
    res.score = (double)res.rmsErr + 0.25 * (double)res.maxErr + 0.00002 * (double)rawBytes;
    return res;
}

} // namespace

bool buildPredictiveAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err) {
    if (!ctx.grid || !ctx.cfg) { if (err) *err = "predictive codec missing reference grid/config"; return false; }
    const CompressionConfig& cfg = *ctx.cfg;
    int dim = ctx.dim;
    int B = chooseBlockSize(dim, cfg.predictiveBlockSize);
    if (B < 2) { if (err) *err = "predictive requires a grid dimension divisible by a block size >= 2"; return false; }
    int blocksAxis = dim / B;
    int blockCount = blocksAxis * blocksAxis * blocksAxis;
    int layers = std::clamp(cfg.predictiveLods, 1, 3);
    std::string predSpec = lowerStr(cfg.predictivePredictor);
    int forced = -1;
    if (predSpec == "first") forced = 0;
    else if (predSpec == "linear") forced = 1;
    else if (predSpec == "gradient") forced = 2;
    else if (predSpec == "second" || predSpec == "second_order") forced = 3;
    bool autoPred = (forced < 0);
    bool rle = cfg.predictiveRle && cfg.predictiveSparse;
    bool useZlib = lowerStr(cfg.predictiveEntropy) == "zlib" || lowerStr(cfg.predictiveEntropy) == "deflate";
    int descBase = 16, descWords = 12;
    int poolStart = descBase + descWords * blockCount;
    std::vector<uint32_t> header;
    writeCodecHeader(header, 8, dim, ctx.gridMin, ctx.gridMax, (uint32_t)B, (uint32_t)blocksAxis,
                     (uint32_t)layers, (uint32_t)cfg.predictiveQuantBits, (uint32_t)descBase, 0, (uint32_t)descWords,
                     (cfg.predictiveSparse ? 1u : 0u) | (rle ? 2u : 0u) | (autoPred ? 4u : 0u));
    std::vector<uint32_t> words = header;
    words.resize((size_t)descBase + (size_t)descWords * blockCount, 0u);
    std::vector<uint32_t> pool;
    std::vector<float> samples((size_t)B * B * B);
    int predictorUses[5] = {0,0,0,0,0};
    int rleBlocks = 0, sparseBlocks = 0, zeroBlocks = 0;
    for (int bz = 0; bz < blocksAxis; ++bz) for (int by = 0; by < blocksAxis; ++by) for (int bx = 0; bx < blocksAxis; ++bx) {
        for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
            int gx = bx * B + x, gy = by * B + y, gz = bz * B + z;
            samples[(size_t)x + (size_t)B * ((size_t)y + (size_t)B * (size_t)z)] = (*ctx.grid)[((size_t)gz * dim + gy) * dim + gx];
        }
        PredictiveEncodedBlock best;
        if (autoPred) {
            for (int p = 0; p < 4; ++p) {
                auto trial = encodePredictiveOne(samples, B, cfg.predictiveQuantBits, layers, p, rle);
                if (p == 0 || trial.score < best.score) best = std::move(trial);
            }
            predictorUses[4]++;
        } else {
            best = encodePredictiveOne(samples, B, cfg.predictiveQuantBits, layers, forced, rle);
        }
        predictorUses[std::clamp(best.predictorUsed, 0, 3)]++;
        // Append chosen streams to global pool and offset descriptor fields.
        std::vector<uint32_t> offsets((size_t)layers, 0);
        // Reconstruct streams from res.pool? encodeQStream pools are concatenated without boundaries;
        // desc[2..4] currently hold offsets relative to res.pool (+1). We simply append the entire
        // res.pool and add base offset to nonzero descriptors.
        uint32_t baseOff = (uint32_t)pool.size();
        appendWords(pool, best.pool);
        for (int l = 0; l < 3; ++l) {
            if (best.desc[2 + l] != 0) best.desc[2 + l] += baseOff;
        }
        if ((best.desc[0] & (0x7u << 8)) != 0) rleBlocks++;
        if (best.pool.empty()) zeroBlocks++;
        else sparseBlocks++;
        int blockIdx = bx + blocksAxis * (by + blocksAxis * bz);
        int wb = descBase + blockIdx * descWords;
        for (int k = 0; k < descWords; ++k) words[(size_t)wb + k] = best.desc[k];
    }
    int flagsOut = 0;
    finalizeDiskPayload(words, descBase, descWords, poolStart, pool, useZlib, flagsOut);
    AlgorithmData diskAlg;
    diskAlg.algorithm = CompressionAlgorithm::Predictive;
    diskAlg.evaluatorType = 8;
    diskAlg.gridDim = dim; diskAlg.gridMin = ctx.gridMin; diskAlg.gridMax = ctx.gridMax;
    diskAlg.diskWords = words;
    diskAlg.storedFieldBytes = (uint64_t)words.size() * 4;
    diskAlg.runtimeFieldBytes = 0;

    // Decode compact payload into LOD cache grids (this is also the loader path).
    CompressedAsset tmp;
    tmp.alg = diskAlg;
    tmp.alg.diskWords = words;
    std::string derr;
    // Temporarily set meta algorithm id for runtime preparation.
    tmp.meta.algorithmId = (int)CompressionAlgorithm::Predictive;
    if (!preparePredictiveRuntime(tmp, &derr)) {
        if (err) *err = "predictive decode/runtime preparation failed: " + derr;
        return false;
    }
    AlgorithmData alg = tmp.alg;
    alg.algorithm = CompressionAlgorithm::Predictive;
    alg.evaluatorType = 8;
    alg.gridDim = dim; alg.gridMin = ctx.gridMin; alg.gridMax = ctx.gridMax;
    alg.diskWords = words;
    alg.storedFieldBytes = (uint64_t)words.size() * 4;
    alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;

    OctreeData tree;
    tree.maxLods = layers;
    tree.lodDepth.clear();
    for (int l = 0; l < layers; ++l) tree.lodDepth.push_back(l);
    OctreeNode root;
    root.center = (ctx.gridMin + ctx.gridMax) * 0.5f;
    root.half = (ctx.gridMax.x - ctx.gridMin.x) * 0.5f;
    root.parent = -1; root.firstChild = -1; root.depth = 0; root.flags = NodeLeaf | NodeNearSurf;
    root.residualIndex = -1; root.maxAvailableLod = layers - 1;
    root.primitiveCount = blockCount; root.explanation = ExplainResidualPolynomial;
    tree.nodes.push_back(root); tree.leafCount = 1; tree.allocateBounds();

    CodecMetadata cm;
    cm.present = true; cm.registryVersion = codecRegistryVersion();
    cm.evaluatorType = 8; cm.codecName = "predictive";
    cm.diskBytes = alg.storedFieldBytes; cm.runtimeBytes = alg.runtimeFieldBytes;
    cm.descriptorBytes = (uint64_t)blockCount * descWords * 4;
    cm.payloadBytes = (uint64_t)pool.size() * 4;
    cm.poolWords = pool.size(); cm.blockCount = blockCount;
    cm.quantBits = cfg.predictiveQuantBits; cm.blockSize = B; cm.maxLods = layers; cm.layerCount = layers;
    for (int i = 0; i < 5; ++i) cm.predictorUses[i] = predictorUses[i];
    cm.rleBlocks = rleBlocks; cm.sparseBlocks = sparseBlocks; cm.runtimeMode = "cache";
    cm.formatFallbackUsed = false;

    out.tree = std::move(tree); out.alg = std::move(alg); out.codec = cm;
    out.maxDepthReached = layers - 1;
    out.log.push_back(fmt("Predictive codec: %d blocks of %d^3 (%d/%d blocks RLE, %d zero streams), %d quant bits, %d progressive layers, disk %.1f KB, runtime cache %.1f KB, predictor uses first=%d linear=%d gradient=%d second=%d auto=%d",
        blockCount, B, rleBlocks, blockCount, zeroBlocks, cfg.predictiveQuantBits, layers,
        out.alg.storedFieldBytes / 1024.0, out.alg.runtimeFieldBytes / 1024.0,
        predictorUses[0], predictorUses[1], predictorUses[2], predictorUses[3], predictorUses[4]));
    return true;
}

bool validatePredictivePayload(const CompressedAsset& asset, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = "invalid predictive FLDD payload: " + m; return false; };
    const auto& w = asset.alg.diskWords.empty() ? asset.alg.gpuWords : asset.alg.diskWords;
    // On-disk payload must be the compact predictive layout (not the runtime cache marker).
    if (w.size() < 16) return fail("truncated header");
    if (w[0] != 8u) return fail("evaluator type mismatch");
    if ((w[15] & kRuntimeCacheFlag) != 0u) {
        // Loader may validate already-prepared runtime payload in special cases; accept valid cache.
        std::string ce;
        if (!validateCacheRuntimeWords(w, 8, (int)w[1], &ce)) return fail(ce);
        return true;
    }
    int dim = (int)w[1]; int B = (int)w[2]; int blocksAxis = (int)w[3]; int layers = (int)w[4]; int qb = (int)w[5];
    if (dim < 2 || dim > 4096 || B < 2 || B > 32 || dim % B != 0) return fail("invalid dimensions/block size");
    if (blocksAxis != dim / B) return fail("blocks-per-axis mismatch");
    if ((long long)blocksAxis * blocksAxis * blocksAxis > 10000000LL) return fail("block count out of supported range");
    if (layers < 1 || layers > 3) return fail("invalid progressive layer count");
    if (!(qb == 8 || qb == 10 || qb == 12 || qb == 16 || qb == 24)) return fail("invalid quantization bits");
    int descBase = (int)w[12]; int descWords = (int)w[14];
    if (descBase != 16 || descWords != 12) return fail("invalid descriptor layout");
    int blockCount = blocksAxis * blocksAxis * blocksAxis;
    if (blockCount <= 0 || (size_t)descBase + (size_t)descWords * blockCount > w.size()) return fail("descriptor range out of bounds");
    std::vector<uint32_t> pool;
    if (!extractDiskPool(w, pool, err)) return false;
    for (int bi = 0; bi < blockCount; ++bi) {
        size_t base = (size_t)descBase + (size_t)bi * descWords;
        const uint32_t* d = &w[base];
        int pred = (int)(d[0] & 0xFFu);
        if (pred > 3) return fail("invalid predictor identifier");
        int bl = (int)(d[1] & 0xFu);
        if (bl < 1 || bl > 3) return fail("invalid block layer count");
        for (int l = 0; l < 3; ++l) {
            float step = ubits(d[5 + l]);
            if (!std::isfinite(step) || step <= 0.0f) return fail("invalid layer quantization step");
            uint32_t off1 = d[2 + l];
            if (off1 > 0 && (size_t)(off1 - 1) >= pool.size()) return fail("layer stream offset out of bounds");
        }
        for (int l = 0; l < bl; ++l) {
            int bits = predictiveLayerBits(qb, layers, l);
            bool rle = (((d[0] >> 8u) >> l) & 1u) != 0u;
            std::vector<int32_t> qchk;
            if (!decodeQStream(pool.empty() ? nullptr : pool.data(), (int)pool.size(), (int)d[2 + l], B * B * B, bits, rle, qchk))
                return fail("truncated or malformed residual stream");
        }
        float bias = ubits(d[8]); float anchor = ubits(d[9]);
        if (!std::isfinite(bias) || !std::isfinite(anchor)) return fail("non-finite block bias/anchor");
    }
    return true;
}

static bool decodePredictiveGrids(const AlgorithmData& diskAlg, int dim, std::vector<std::vector<float>>& grids, std::string* err) {
    const auto& w = diskAlg.diskWords;
    if (w.size() < 16 || w[0] != 8u) { if (err) *err = "predictive payload header invalid"; return false; }
    int B = (int)w[2]; int blocksAxis = (int)w[3]; int layers = (int)w[4]; int qb = (int)w[5];
    int descBase = (int)w[12]; int descWords = (int)w[14];
    if (dim < 2 || dim > 4096 || B < 2 || B > 32 || dim % B != 0 || blocksAxis != dim / B) { if (err) *err = "predictive dimensions invalid"; return false; }
    if (layers < 1 || layers > 3 || descBase != 16 || descWords != 12) { if (err) *err = "predictive layout invalid"; return false; }
    if ((long long)blocksAxis * blocksAxis * blocksAxis > 10000000LL) { if (err) *err = "predictive block count out of range"; return false; }
    std::vector<uint32_t> pool;
    if (!extractDiskPool(w, pool, err)) return false;
    int blockCount = blocksAxis * blocksAxis * blocksAxis;
    size_t samples = (size_t)dim * dim * dim;
    grids.assign((size_t)layers, std::vector<float>(samples, 0.0f));
    int N = B * B * B;
    auto blockAt = [&](int x, int y, int z) { return (size_t)x + (size_t)B * ((size_t)y + (size_t)B * (size_t)z); };
    for (int bi = 0; bi < blockCount; ++bi) {
        size_t base = (size_t)descBase + (size_t)bi * descWords;
        if (base + descWords > w.size()) { if (err) *err = "truncated predictive descriptor"; return false; }
        const uint32_t* d = &w[base];
        int predictor = (int)(d[0] & 0xFFu);
        uint32_t rleMask = (d[0] >> 8u) & 0xFFu;
        int blockLayers = (int)(d[1] & 0xFu);
        int8_t wx = (int8_t)((d[10] >> 0) & 0xFFu), wy = (int8_t)((d[10] >> 8) & 0xFFu), wz = (int8_t)((d[10] >> 16) & 0xFFu);
        float anchor = ubits(d[9]);
        float bias = ubits(d[8]);
        std::vector<float> step((size_t)layers, 1.0f);
        for (int l = 0; l < 3; ++l) step[(size_t)l] = ubits(d[5 + l]);
        std::vector<std::vector<int32_t>> q((size_t)layers);
        for (int l = 0; l < layers; ++l) {
            int bits = predictiveLayerBits(qb, layers, l);
            bool rle = ((rleMask >> l) & 1u) != 0u;
            if (!decodeQStream(pool.empty() ? nullptr : pool.data(), (int)pool.size(), (int)d[2 + l], N, bits, rle, q[(size_t)l]) || q[(size_t)l].size() != (size_t)N) {
                if (err) *err = "predictive residual decode failed"; return false;
            }
        }
        int bx = bi % blocksAxis; int by = (bi / blocksAxis) % blocksAxis; int bz = bi / (blocksAxis * blocksAxis);
        for (int tl = 0; tl < layers; ++tl) {
            std::vector<float> grid((size_t)N, 0.0f);
            for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
                size_t idx = blockAt(x, y, z);
                float pred = predictivePredict(grid.data(), B, x, y, z, predictor, wx, wy, wz, anchor);
                double lower = bias;
                for (int l = 0; l <= tl; ++l) lower += (double)q[(size_t)l][idx] * (double)step[(size_t)l];
                grid[idx] = (float)((double)pred + lower);
                int gx = bx * B + x, gy = by * B + y, gz = bz * B + z;
                grids[(size_t)tl][((size_t)gz * dim + gy) * dim + gx] = grid[idx];
            }
        }
        (void)blockLayers;
    }
    return true;
}

bool preparePredictiveRuntime(CompressedAsset& asset, std::string* err) {
    AlgorithmData& alg = asset.alg;
    if (alg.diskWords.empty()) {
        if (!alg.gpuWords.empty() && (alg.gpuWords[15] & kRuntimeCacheFlag) != 0u) {
            return validateCacheRuntimeWords(alg.gpuWords, 8, alg.gridDim, err);
        }
        if (!alg.gpuWords.empty()) alg.diskWords = alg.gpuWords;
        else { if (err) *err = "predictive asset has no payload"; return false; }
    }
    int dim = (int)alg.diskWords[1];
    std::vector<std::vector<float>> grids;
    if (!decodePredictiveGrids(alg, dim, grids, err)) return false;
    std::vector<uint32_t> runtime = buildCacheRuntimeWords(8, dim, alg.gridMin, alg.gridMax, grids,
        (int)alg.diskWords[2], (int)alg.diskWords[3], (int)alg.diskWords[5]);
    alg.gpuWords = std::move(runtime);
    alg.evaluatorType = 8;
    alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;
    if (alg.storedFieldBytes == 0) alg.storedFieldBytes = (uint64_t)alg.diskWords.size() * 4;
    return true;
}

// ---------------------------------------------------------------------------
// Lifting wavelets (CDF 5/3, CDF 9/7, normalized Haar lifting)
// ---------------------------------------------------------------------------
static inline int liftIdx(int i, int n, bool periodic) {
    if (periodic) { i %= n; if (i < 0) i += n; return i; }
    // symmetric extension with boundary sample repeated
    if (i < 0) return std::clamp(-i - 1, 0, n - 1);
    if (i >= n) return std::clamp(2 * n - i - 1, 0, n - 1);
    return i;
}

static void liftForwardSegment(std::vector<float>& v, int len, int waveletId, bool periodic) {
    if (len < 2 || (len & 1)) return;
    int m = len / 2;
    std::vector<float> even((size_t)m), odd((size_t)m);
    for (int i = 0; i < m; ++i) { even[(size_t)i] = v[(size_t)2*i]; odd[(size_t)i] = v[(size_t)2*i+1]; }
    if (waveletId == 2) {
        // Normalized Haar lifting: predict odd = odd - even; update even += 0.5*d; scale by 1/sqrt(2).
        for (int i = 0; i < m; ++i) odd[(size_t)i] -= even[(size_t)i];
        for (int i = 0; i < m; ++i) even[(size_t)i] += 0.5f * odd[(size_t)i];
        const float invSqrt2 = 0.7071067811865475f;
        for (int i = 0; i < m; ++i) { even[(size_t)i] *= invSqrt2; odd[(size_t)i] *= invSqrt2; }
    } else if (waveletId == 0) {
        // CDF 5/3
        for (int i = 0; i < m; ++i) {
            float e1 = even[(size_t)liftIdx(i + 1, m, periodic)];
            odd[(size_t)i] -= 0.5f * (even[(size_t)i] + e1);
        }
        for (int i = 0; i < m; ++i) {
            float d0 = odd[(size_t)i];
            float d1 = odd[(size_t)liftIdx(i - 1, m, periodic)];
            even[(size_t)i] += 0.25f * (d0 + d1);
        }
    } else {
        // CDF 9/7
        const float alpha = -1.586134342059924f, beta = -0.052980118572961f;
        const float gamma = 0.882911075530934f, delta = 0.443506852043971f;
        const float K = 1.230174104914001f;
        for (int i = 0; i < m; ++i) odd[(size_t)i] += alpha * (even[(size_t)i] + even[(size_t)liftIdx(i + 1, m, periodic)]);
        for (int i = 0; i < m; ++i) even[(size_t)i] += beta * (odd[(size_t)liftIdx(i - 1, m, periodic)] + odd[(size_t)i]);
        for (int i = 0; i < m; ++i) odd[(size_t)i] += gamma * (even[(size_t)i] + even[(size_t)liftIdx(i + 1, m, periodic)]);
        for (int i = 0; i < m; ++i) even[(size_t)i] += delta * (odd[(size_t)liftIdx(i - 1, m, periodic)] + odd[(size_t)i]);
        for (int i = 0; i < m; ++i) { even[(size_t)i] *= K; odd[(size_t)i] /= K; }
    }
    for (int i = 0; i < m; ++i) { v[(size_t)i] = even[(size_t)i]; v[(size_t)m + i] = odd[(size_t)i]; }
}
static void liftInverseSegment(std::vector<float>& v, int len, int waveletId, bool periodic) {
    if (len < 2 || (len & 1)) return;
    int m = len / 2;
    std::vector<float> even((size_t)m), odd((size_t)m);
    for (int i = 0; i < m; ++i) { even[(size_t)i] = v[(size_t)i]; odd[(size_t)i] = v[(size_t)m + i]; }
    if (waveletId == 2) {
        const float sqrt2 = 1.4142135623730951f;
        for (int i = 0; i < m; ++i) { even[(size_t)i] *= sqrt2; odd[(size_t)i] *= sqrt2; }
        for (int i = 0; i < m; ++i) even[(size_t)i] -= 0.5f * odd[(size_t)i];
        for (int i = 0; i < m; ++i) odd[(size_t)i] += even[(size_t)i];
    } else if (waveletId == 0) {
        for (int i = 0; i < m; ++i) {
            float d0 = odd[(size_t)i];
            float d1 = odd[(size_t)liftIdx(i - 1, m, periodic)];
            even[(size_t)i] -= 0.25f * (d0 + d1);
        }
        for (int i = 0; i < m; ++i) {
            float e1 = even[(size_t)liftIdx(i + 1, m, periodic)];
            odd[(size_t)i] += 0.5f * (even[(size_t)i] + e1);
        }
    } else {
        const float alpha = -1.586134342059924f, beta = -0.052980118572961f;
        const float gamma = 0.882911075530934f, delta = 0.443506852043971f;
        const float K = 1.230174104914001f;
        for (int i = 0; i < m; ++i) { even[(size_t)i] /= K; odd[(size_t)i] *= K; }
        for (int i = 0; i < m; ++i) even[(size_t)i] -= delta * (odd[(size_t)liftIdx(i - 1, m, periodic)] + odd[(size_t)i]);
        for (int i = 0; i < m; ++i) odd[(size_t)i] -= gamma * (even[(size_t)i] + even[(size_t)liftIdx(i + 1, m, periodic)]);
        for (int i = 0; i < m; ++i) even[(size_t)i] -= beta * (odd[(size_t)liftIdx(i - 1, m, periodic)] + odd[(size_t)i]);
        for (int i = 0; i < m; ++i) odd[(size_t)i] -= alpha * (even[(size_t)i] + even[(size_t)liftIdx(i + 1, m, periodic)]);
    }
    for (int i = 0; i < m; ++i) { v[(size_t)2*i] = even[(size_t)i]; v[(size_t)2*i+1] = odd[(size_t)i]; }
}

static void liftForwardFull(std::vector<float>& v, int waveletId, bool periodic, int maxLevels) {
    int n = (int)v.size();
    int levels = 0; int t = n; while (t >= 2 && (t & 1) == 0) { levels++; t /= 2; }
    if (maxLevels > 0) levels = std::min(levels, maxLevels);
    for (int l = 0; l < levels; ++l) {
        int len = n >> l;
        std::vector<float> seg(v.begin(), v.begin() + len);
        liftForwardSegment(seg, len, waveletId, periodic);
        for (int i = 0; i < len; ++i) v[(size_t)i] = seg[(size_t)i];
    }
}
static void liftInverseFull(std::vector<float>& v, int waveletId, bool periodic, int maxLevels) {
    int n = (int)v.size();
    int levels = 0; int t = n; while (t >= 2 && (t & 1) == 0) { levels++; t /= 2; }
    if (maxLevels > 0) levels = std::min(levels, maxLevels);
    for (int l = levels - 1; l >= 0; --l) {
        int len = n >> l;
        std::vector<float> seg(v.begin(), v.begin() + len);
        liftInverseSegment(seg, len, waveletId, periodic);
        for (int i = 0; i < len; ++i) v[(size_t)i] = seg[(size_t)i];
    }
}
void liftingForward1D(std::vector<float>& v, int waveletId, bool periodic) { liftForwardFull(v, waveletId, periodic, 0); }
void liftingInverse1D(std::vector<float>& v, int waveletId, bool periodic) { liftInverseFull(v, waveletId, periodic, 0); }

// Generic separable 1D transform helpers (DCT-II, normalized Haar, lifting).
static const std::vector<float>& transformMatrix1D(int B, int mode, bool inverse) {
    static std::unordered_map<int, std::vector<float>> cacheF, cacheI;
    int key = B * 8 + mode;
    auto& cache = inverse ? cacheI : cacheF;
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    std::vector<float> M((size_t)B * B, 0.0f);
    if (mode == 0) {
        const double pi = 3.14159265358979323846;
        for (int k = 0; k < B; ++k) {
            double alpha = (k == 0) ? std::sqrt(1.0 / B) : std::sqrt(2.0 / B);
            for (int i = 0; i < B; ++i)
                M[(size_t)k * B + i] = (float)(alpha * std::cos(pi * (2.0 * i + 1.0) * k / (2.0 * B)));
        }
        if (inverse) {
            // Orthonormal DCT-II inverse is transpose.
            std::vector<float> T((size_t)B * B);
            for (int i = 0; i < B; ++i) for (int k = 0; k < B; ++k) T[(size_t)i * B + k] = M[(size_t)k * B + i];
            M.swap(T);
        }
    } else if (mode == 1) {
        // Orthonormal Haar matrix rows: row 0 = constant; standard dyadic levels ordered coarse->fine.
        int row = 0;
        float c0 = 1.0f / std::sqrt((float)B);
        for (int i = 0; i < B; ++i) M[(size_t)row * B + i] = c0;
        row++;
        int len = B;
        while (len >= 2) {
            int half = len / 2;
            float amp = 1.0f / std::sqrt((float)len);
            for (int start = 0; start < B; start += len) {
                if (row >= B) break;
                for (int i = 0; i < half; ++i) M[(size_t)row * B + start + i] = amp;
                for (int i = 0; i < half; ++i) M[(size_t)row * B + start + half + i] = -amp;
                row++;
            }
            len = half;
        }
        // fill remaining rows if any (not expected for power-of-two B)
        for (; row < B; ++row) M[(size_t)row * B + (row % B)] = 1.0f;
        if (inverse) {
            std::vector<float> T((size_t)B * B);
            for (int i = 0; i < B; ++i) for (int k = 0; k < B; ++k) T[(size_t)i * B + k] = M[(size_t)k * B + i];
            M.swap(T);
        }
    }
    auto res = cache.emplace(key, std::move(M));
    return res.first->second;
}

struct Transform1DSpec {
    int mode = 0;       // 0 dct, 1 haar, 2 lifting
    int waveletId = 0;  // 0 cdf53, 1 cdf97, 2 haar lifting
    bool periodic = false;
    int maxLevels = 0;
};

static void apply1DVec(std::vector<float>& v, const Transform1DSpec& spec, bool inverse, int B) {
    if (spec.mode == 2) {
        if (inverse) liftInverseFull(v, spec.waveletId, spec.periodic, spec.maxLevels);
        else liftForwardFull(v, spec.waveletId, spec.periodic, spec.maxLevels);
    } else {
        const std::vector<float>& M = transformMatrix1D(B, spec.mode, inverse);
        std::vector<float> out((size_t)B, 0.0f);
        for (int k = 0; k < B; ++k) {
            double s = 0.0;
            const float* row = &M[(size_t)k * B];
            for (int i = 0; i < B; ++i) s += (double)row[i] * v[(size_t)i];
            out[(size_t)k] = (float)s;
        }
        v.swap(out);
    }
}

static void transform3DBlock(const float* samples, float* coeffs, int B, const Transform1DSpec& spec, bool inverse) {
    size_t N = (size_t)B * B * B;
    std::vector<float> a(samples, samples + N);
    std::vector<float> line((size_t)B);
    auto idx = [B](int x, int y, int z) { return (size_t)x + (size_t)B * ((size_t)y + (size_t)B * (size_t)z); };
    // Along x
    for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) {
        for (int x = 0; x < B; ++x) line[(size_t)x] = a[idx(x,y,z)];
        apply1DVec(line, spec, inverse, B);
        for (int x = 0; x < B; ++x) a[idx(x,y,z)] = line[(size_t)x];
    }
    // Along y
    for (int z = 0; z < B; ++z) for (int x = 0; x < B; ++x) {
        for (int y = 0; y < B; ++y) line[(size_t)y] = a[idx(x,y,z)];
        apply1DVec(line, spec, inverse, B);
        for (int y = 0; y < B; ++y) a[idx(x,y,z)] = line[(size_t)y];
    }
    // Along z
    for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
        for (int z = 0; z < B; ++z) line[(size_t)z] = a[idx(x,y,z)];
        apply1DVec(line, spec, inverse, B);
        for (int z = 0; z < B; ++z) a[idx(x,y,z)] = line[(size_t)z];
    }
    std::copy(a.begin(), a.end(), coeffs);
}

static void computeFreqWeights(int B, const Transform1DSpec& spec, float strength, std::vector<float>& weights) {
    // Compute per-axis synthesis basis variation (column k of inverse transform) to build a
    // configurable JPEG-style frequency quantization matrix weight in [1, 1+strength].
    int N = B * B * B;
    weights.assign((size_t)N, 1.0f);
    if (strength <= 1e-5f) return;
    std::vector<float> score((size_t)B, 0.0f);
    float maxScore = 0.0f;
    for (int k = 0; k < B; ++k) {
        std::vector<float> e((size_t)B, 0.0f); e[(size_t)k] = 1.0f;
        apply1DVec(e, spec, true, B);
        float var = 0.0f;
        for (int i = 1; i < B; ++i) var += std::fabs(e[(size_t)i] - e[(size_t)i-1]);
        score[(size_t)k] = var;
        maxScore = std::max(maxScore, var);
    }
    if (maxScore < 1e-6f) maxScore = 1.0f;
    for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
        float f = (score[(size_t)x] + score[(size_t)y] + score[(size_t)z]) / (3.0f * maxScore);
        weights[(size_t)x + (size_t)B * ((size_t)y + (size_t)B * (size_t)z)] = 1.0f + std::max(strength, 0.0f) * f;
    }
}

struct SparseTransformDesc {
    uint32_t w[12] = {};
};
static void writeSparseTransformDesc(std::vector<uint32_t>& words, int base, const SparseTransformDesc& d) {
    for (int i = 0; i < 12; ++i) words[(size_t)base + i] = d.w[i];
}
static SparseTransformDesc readSparseTransformDesc(const uint32_t* p) {
    SparseTransformDesc d; for (int i = 0; i < 12; ++i) d.w[i] = p[i]; return d;
}

static int layerCumCount(int total, int layers, int l) {
    if (layers <= 1) return total;
    if (layers == 2) return l == 0 ? std::max(1, total / 3) : total;
    if (l == 0) return std::max(1, total / 4);
    if (l == 1) return std::max(2, (3 * total) / 4);
    return total;
}

// Build a sparse block-transform codec (used for block_transform and lifting_wavelet).
static bool buildSparseTransformCodec(CodecContext& ctx, CompressionAlgorithm alg, int evaluatorType,
                                      int transformType, int waveletId, bool periodicBoundary, int maxLevels,
                                      float quantMatrixStrength, int layers, float threshold, CodecBuildOutput& out,
                                      std::string* err) {
    if (!ctx.grid || !ctx.cfg) { if (err) *err = "transform codec missing context"; return false; }
    const CompressionConfig& cfg = *ctx.cfg;
    int dim = ctx.dim;
    int reqB = (alg == CompressionAlgorithm::LiftingWavelet) ? cfg.liftingBlockSize : cfg.blockTransformBlockSize;
    int B = chooseBlockSize(dim, reqB);
    if (B < 2 || (B & (B - 1)) != 0) { if (err) *err = "transform block requires a power-of-two block size dividing the grid"; return false; }
    if (B > 16) { if (err) *err = "transform block size > 16 not supported"; return false; }
    int blocksAxis = dim / B;
    int blockCount = blocksAxis * blocksAxis * blocksAxis;
    int quantBits = std::clamp((alg == CompressionAlgorithm::LiftingWavelet) ? cfg.liftingQuantBits : cfg.blockTransformQuantBits, 6, 24);
    layers = std::clamp(layers, 1, 3);
    Transform1DSpec spec;
    spec.mode = transformType;
    spec.waveletId = waveletId;
    spec.periodic = periodicBoundary;
    spec.maxLevels = maxLevels;
    int N = B * B * B;
    std::vector<float> weightTable;
    computeFreqWeights(B, spec, quantMatrixStrength, weightTable);
    int tableWords = N;
    int descBase = 16, descWords = 12;
    int poolStart = descBase + descWords * blockCount;
    uint32_t flags = 0u;
    if (alg == CompressionAlgorithm::LiftingWavelet) {
        flags = (((uint32_t)layers & 0xF) << 4) | (((uint32_t)waveletId & 0x7) << 12) | (periodicBoundary ? (1u << 11) : 0u);
    } else {
        flags = ((uint32_t)transformType & 0xF) | (((uint32_t)layers & 0xF) << 4);
    }
    uint32_t w4 = (alg == CompressionAlgorithm::LiftingWavelet) ? (uint32_t)std::max(1, maxLevels <= 0 ? (int)std::log2((double)B) : maxLevels) : 0u;
    std::vector<uint32_t> header;
    writeCodecHeader(header, evaluatorType, dim, ctx.gridMin, ctx.gridMax, (uint32_t)B, (uint32_t)blocksAxis,
                     w4, (uint32_t)quantBits, (uint32_t)descBase, 0, (uint32_t)descWords, flags);
    std::vector<uint32_t> words = header;
    words.resize((size_t)descBase + (size_t)descWords * blockCount, 0u);
    std::vector<uint32_t> pool;
    for (float fw : weightTable) pool.push_back(fbits(fw));
    int maxQ = (1 << std::min(quantBits - 1, 30)) - 1;
    if (maxQ < 1) maxQ = 1;
    std::vector<float> samples((size_t)N), origCoeffs((size_t)N), trialCoeffs((size_t)N), recon((size_t)N);
    std::vector<int32_t> qvals((size_t)N);
    std::vector<uint8_t> used((size_t)N);
    int totalSelected = 0;
    int sparseBlocks = 0;
    for (int bz = 0; bz < blocksAxis; ++bz) for (int by = 0; by < blocksAxis; ++by) for (int bx = 0; bx < blocksAxis; ++bx) {
        auto bAt = [B](int x, int y, int z) { return (size_t)x + (size_t)B * ((size_t)y + (size_t)B * (size_t)z); };
        for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
            int gx = bx * B + x, gy = by * B + y, gz = bz * B + z;
            samples[bAt(x,y,z)] = (*ctx.grid)[((size_t)gz * dim + gy) * dim + gx];
        }
        transform3DBlock(samples.data(), origCoeffs.data(), B, spec, false);
        // Surface-aware sample weights (bounded so far-field remains represented in unweighted error).
        std::vector<float> sw((size_t)N, 1.0f);
        for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
            size_t i = bAt(x,y,z);
            float s = samples[i];
            float w = 1.0f + 2.0f * std::exp(-std::fabs(s) / 0.04f);
            int gx = bx * B + x, gy = by * B + y, gz = bz * B + z;
            auto gAt = [&](int X, int Y, int Z) {
                X = std::clamp(X, 0, dim - 1); Y = std::clamp(Y, 0, dim - 1); Z = std::clamp(Z, 0, dim - 1);
                return (*ctx.grid)[((size_t)Z * dim + Y) * dim + X];
            };
            float lap = gAt(gx+1,gy,gz) + gAt(gx-1,gy,gz) + gAt(gx,gy+1,gz) + gAt(gx,gy-1,gz) + gAt(gx,gy,gz+1) + gAt(gx,gy,gz-1) - 6.0f * s;
            w += 0.6f * std::clamp(std::fabs(lap) * 6.0f, 0.0f, 1.0f);
            sw[i] = std::min(w, 4.0f);
        }
        std::vector<int> order((size_t)N);
        std::iota(order.begin(), order.end(), 0);
        std::vector<float> importance((size_t)N);
        for (int i = 0; i < N; ++i) importance[(size_t)i] = std::fabs(origCoeffs[(size_t)i]) / std::max(weightTable[(size_t)i], 0.05f);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (importance[(size_t)a] != importance[(size_t)b]) return importance[(size_t)a] > importance[(size_t)b];
            return a < b;
        });
        if (threshold > 0.0f) {
            std::vector<int> filtered;
            for (int idx : order) {
                // Keep coefficients whose absolute contribution exceeds threshold; ensure at least one.
                if (std::fabs(origCoeffs[(size_t)idx]) >= threshold || filtered.empty()) filtered.push_back(idx);
            }
            if (!filtered.empty()) order.swap(filtered);
        }
        int maxK = (int)order.size();
        std::vector<int> counts;
        for (int k : {1,2,4,8,16,24,32,48,64,96,128,192,256,384,512}) if (k < maxK) counts.push_back(k);
        counts.push_back(maxK);
        std::vector<int> kList;
        for (int k : counts) { int kk = std::min(k, maxK); if (kList.empty() || kk > kList.back()) kList.push_back(kk); }
        if (kList.empty()) kList.push_back(1);
        double bestJ = 1e30;
        int bestK = kList.front();
        float bestStep = 1.0f;
        float bestMaxErr = 0.0f, bestRms = 0.0f;
        std::vector<int32_t> bestQ((size_t)N, 0);
        for (int K : kList) {
            std::fill(qvals.begin(), qvals.end(), 0);
            std::fill(used.begin(), used.end(), 0);
            std::fill(trialCoeffs.begin(), trialCoeffs.end(), 0.0f);
            double maxRatio = 0.0;
            for (int j = 0; j < K; ++j) {
                int ci = order[(size_t)j];
                maxRatio = std::max(maxRatio, std::fabs((double)origCoeffs[(size_t)ci]) / (double)weightTable[(size_t)ci]);
            }
            float step = (float)std::max(maxRatio * 1.02 / (double)maxQ, 1e-7);
            for (int j = 0; j < K; ++j) {
                int ci = order[(size_t)j];
                used[(size_t)ci] = 1;
                float stepK = step * weightTable[(size_t)ci];
                long long q = std::llround((double)origCoeffs[(size_t)ci] / (double)stepK);
                q = std::clamp(q, -(long long)maxQ - 1, (long long)maxQ);
                qvals[(size_t)ci] = (int32_t)q;
                trialCoeffs[(size_t)ci] = (float)((double)q * (double)stepK);
            }
            transform3DBlock(trialCoeffs.data(), recon.data(), B, spec, true);
            double wSq = 0.0, uSq = 0.0, wMax = 0.0, uMax = 0.0, wSum = 0.0;
            for (int i = 0; i < N; ++i) {
                double e = (double)recon[(size_t)i] - (double)samples[(size_t)i];
                uSq += e * e; uMax = std::max(uMax, std::fabs(e));
                double w = sw[(size_t)i];
                wSq += w * e * e; wMax = std::max(wMax, w * std::fabs(e)); wSum += w;
            }
            double wrms = std::sqrt(wSq / std::max(wSum, 1e-9));
            double urms = std::sqrt(uSq / (double)N);
            double bytes = (double)K * 2.0 + (double)((K * quantBits + 7) / 8);
            double J = wrms + 0.45 * wMax + 0.12 * urms + 0.12 * uMax + 0.00002 * bytes;
            if (J < bestJ) {
                bestJ = J; bestK = K; bestStep = step;
                bestMaxErr = (float)uMax; bestRms = (float)urms; bestQ = qvals;
            }
        }
        int cum[3] = {bestK, bestK, bestK};
        for (int l = 0; l < 3; ++l) cum[l] = layerCumCount(bestK, layers, l);
        SparseTransformDesc d;
        d.w[0] = (uint32_t)bestK;
        if (bestK <= 1023)
            d.w[1] = (uint32_t)(cum[0] & 0x3FF) | ((uint32_t)(cum[1] & 0x3FF) << 10) | ((uint32_t)(cum[2] & 0x3FF) << 20);
        else
            d.w[1] = 0xFFFFFFFFu; // derived layer counts for dense 16^3 blocks
        d.w[4] = fbits(bestStep);
        d.w[5] = fbits(bestMaxErr);
        d.w[6] = fbits(bestRms);
        // Pack indices (uint16) for selected coefficients in importance order.
        size_t idxOff = pool.size();
        std::vector<uint32_t> idxWords((size_t)(bestK + 1) / 2, 0u);
        for (int j = 0; j < bestK; ++j) {
            uint16_t v = (uint16_t)order[(size_t)j];
            if ((j & 1) == 0) idxWords[(size_t)(j >> 1)] = (uint32_t)v;
            else idxWords[(size_t)(j >> 1)] |= ((uint32_t)v << 16);
        }
        appendWords(pool, idxWords);
        size_t coeffOff = pool.size();
        BitWriter bw;
        for (int j = 0; j < bestK; ++j) {
            int ci = order[(size_t)j];
            bw.writeBits((uint32_t)bestQ[(size_t)ci] & ((quantBits >= 32) ? 0xFFFFFFFFu : ((1u << quantBits) - 1u)), quantBits);
        }
        appendBytesAsWords(pool, bw.bytes);
        d.w[2] = (uint32_t)idxOff;
        d.w[3] = (uint32_t)coeffOff;
        int blockIdx = bx + blocksAxis * (by + blocksAxis * bz);
        writeSparseTransformDesc(words, descBase + blockIdx * descWords, d);
        totalSelected += bestK;
        sparseBlocks++;
    }
    int flagsOut = 0;
    bool useZlib = false;
    finalizeDiskPayload(words, descBase, descWords, poolStart, pool, useZlib, flagsOut);
    AlgorithmData diskAlg;
    diskAlg.algorithm = alg;
    diskAlg.evaluatorType = evaluatorType;
    diskAlg.gridDim = dim; diskAlg.gridMin = ctx.gridMin; diskAlg.gridMax = ctx.gridMax;
    diskAlg.diskWords = words;
    diskAlg.storedFieldBytes = (uint64_t)words.size() * 4;
    CompressedAsset tmp; tmp.alg = diskAlg; tmp.alg.diskWords = words; tmp.meta.algorithmId = (int)alg;
    std::string derr;
    bool prepOk = (alg == CompressionAlgorithm::LiftingWavelet) ? prepareLiftingWaveletRuntime(tmp, &derr)
                                                                 : prepareBlockTransformRuntime(tmp, &derr);
    if (!prepOk) { if (err) *err = "transform runtime preparation failed: " + derr; return false; }
    AlgorithmData algOut = tmp.alg;
    algOut.algorithm = alg; algOut.evaluatorType = evaluatorType;
    algOut.gridDim = dim; algOut.gridMin = ctx.gridMin; algOut.gridMax = ctx.gridMax;
    algOut.diskWords = words; algOut.storedFieldBytes = (uint64_t)words.size() * 4;
    algOut.runtimeFieldBytes = (uint64_t)algOut.gpuWords.size() * 4;

    OctreeData tree; tree.maxLods = layers; tree.lodDepth.clear();
    for (int l = 0; l < layers; ++l) tree.lodDepth.push_back(l);
    OctreeNode root;
    root.center = (ctx.gridMin + ctx.gridMax) * 0.5f;
    root.half = (ctx.gridMax.x - ctx.gridMin.x) * 0.5f;
    root.parent = -1; root.firstChild = -1; root.depth = 0; root.flags = NodeLeaf | NodeNearSurf;
    root.residualIndex = -1; root.maxAvailableLod = layers - 1;
    root.primitiveCount = blockCount; root.explanation = ExplainResidualPolynomial;
    tree.nodes.push_back(root); tree.leafCount = 1; tree.allocateBounds();

    CodecMetadata cm;
    cm.present = true; cm.registryVersion = codecRegistryVersion();
    cm.evaluatorType = evaluatorType; cm.codecName = codecName(alg);
    cm.diskBytes = algOut.storedFieldBytes; cm.runtimeBytes = algOut.runtimeFieldBytes;
    cm.descriptorBytes = (uint64_t)blockCount * descWords * 4;
    cm.payloadBytes = (uint64_t)pool.size() * 4;
    cm.poolWords = pool.size(); cm.blockCount = blockCount;
    cm.quantBits = quantBits; cm.blockSize = B; cm.maxLods = layers; cm.layerCount = layers;
    cm.transform = (transformType == 0 ? "dct" : (transformType == 1 ? "haar" : "lifting"));
    if (alg == CompressionAlgorithm::LiftingWavelet) {
        cm.wavelet = (waveletId == 0 ? "cdf53" : (waveletId == 1 ? "cdf97" : "haar_lifting"));
        cm.boundaryMode = periodicBoundary ? "periodic" : "symmetric";
        cm.transform = cm.wavelet;
    }
    cm.runtimeMode = "cache"; cm.sparseBlocks = sparseBlocks;
    out.tree = std::move(tree); out.alg = std::move(algOut); out.codec = cm;
    out.maxDepthReached = layers - 1;
    out.log.push_back(fmt("%s codec: %d blocks of %d^3, transform %s%s, %d/%d quant bits, avg %.1f sparse coeffs/block, %d progressive layers, disk %.1f KB, runtime cache %.1f KB",
        codecName(alg), blockCount, B, cm.transform.c_str(),
        alg == CompressionAlgorithm::LiftingWavelet ? (periodicBoundary ? "/periodic" : "/symmetric") : "",
        quantBits, 24, (double)totalSelected / std::max(1, blockCount), layers,
        algOut.storedFieldBytes / 1024.0, algOut.runtimeFieldBytes / 1024.0));
    return true;
}

bool validateBlockTransformConfig(const CompressionConfig& cfg, std::string* err) {
    std::string t = lowerStr(cfg.blockTransformType);
    if (!(t == "dct" || t == "haar" || t == "lifting" || t == "cdf53")) {
        if (err) *err = "unknown block transform type '" + cfg.blockTransformType + "' (expected dct|haar|lifting)";
        return false;
    }
    int B = cfg.blockTransformBlockSize;
    if (!(B == 2 || B == 4 || B == 8 || B == 16)) { if (err) *err = "block transform block size must be 2, 4, 8 or 16"; return false; }
    if (cfg.blockTransformQuantBits < 6 || cfg.blockTransformQuantBits > 24) { if (err) *err = "block transform quant bits must be in [6,24]"; return false; }
    if (cfg.blockTransformLayers < 1 || cfg.blockTransformLayers > 3) { if (err) *err = "block transform layers must be in [1,3]"; return false; }
    if (cfg.blockTransformQuantMatrix < 0.0f || cfg.blockTransformQuantMatrix > 4.0f) { if (err) *err = "quantization matrix strength must be in [0,4]"; return false; }
    return true;
}

bool buildBlockTransformAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err) {
    const CompressionConfig& cfg = *ctx.cfg;
    std::string t = lowerStr(cfg.blockTransformType);
    int transformType = (t == "dct") ? 0 : (t == "haar" ? 1 : 2);
    int waveletId = (transformType == 2) ? 0 : 0;
    return buildSparseTransformCodec(ctx, CompressionAlgorithm::BlockTransform, 9, transformType, waveletId,
                                     false, 0, cfg.blockTransformQuantMatrix, cfg.blockTransformLayers,
                                     cfg.blockTransformThreshold, out, err);
}

bool validateLiftingWaveletConfig(const CompressionConfig& cfg, std::string* err) {
    std::string w = lowerStr(cfg.liftingWavelet);
    if (!(w == "cdf53" || w == "cdf97" || w == "haar_lifting" || w == "haar")) {
        if (err) *err = "unknown lifting wavelet '" + cfg.liftingWavelet + "' (expected cdf53|cdf97|haar_lifting)";
        return false;
    }
    int B = cfg.liftingBlockSize;
    if (!(B == 2 || B == 4 || B == 8 || B == 16)) { if (err) *err = "lifting block size must be 2, 4, 8 or 16"; return false; }
    if (cfg.liftingQuantBits < 6 || cfg.liftingQuantBits > 24) { if (err) *err = "lifting quant bits must be in [6,24]"; return false; }
    if (cfg.liftingLayers < 1 || cfg.liftingLayers > 3) { if (err) *err = "lifting layers must be in [1,3]"; return false; }
    std::string bm = lowerStr(cfg.liftingBoundaryMode);
    if (!(bm == "symmetric" || bm == "periodic")) { if (err) *err = "lifting boundary mode must be symmetric|periodic"; return false; }
    if (cfg.liftingMaxLevels < 0 || cfg.liftingMaxLevels > 4) { if (err) *err = "lifting max levels must be in [0,4]"; return false; }
    return true;
}

bool buildLiftingWaveletAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err) {
    const CompressionConfig& cfg = *ctx.cfg;
    std::string w = lowerStr(cfg.liftingWavelet);
    int waveId = (w == "cdf53") ? 0 : ((w == "cdf97") ? 1 : 2);
    bool periodic = lowerStr(cfg.liftingBoundaryMode) == "periodic";
    int maxLevels = cfg.liftingMaxLevels;
    if (maxLevels <= 0) maxLevels = (int)std::log2((double)std::clamp(cfg.liftingBlockSize, 2, 16));
    return buildSparseTransformCodec(ctx, CompressionAlgorithm::LiftingWavelet, 11, 2, waveId,
                                     periodic, maxLevels, cfg.blockTransformQuantMatrix, cfg.liftingLayers,
                                     cfg.liftingThreshold, out, err);
}

static bool decodeSparseTransformGrids(const AlgorithmData& diskAlg, int expectedEvaluatorType,
                                       std::vector<std::vector<float>>& grids, std::string* err) {
    const auto& w = diskAlg.diskWords;
    if (w.size() < 16) { if (err) *err = "truncated transform payload header"; return false; }
    int type = (int)w[0];
    if (type != expectedEvaluatorType) { if (err) *err = "transform evaluator type mismatch"; return false; }
    int dim = (int)w[1], B = (int)w[2], blocksAxis = (int)w[3], w4 = (int)w[4], quantBits = (int)w[5];
    uint32_t flags = w[15];
    int descBase = (int)w[12], descWords = (int)w[14];
    if (descBase != 16 || descWords != 12 || B < 2 || B > 16 || (B & (B - 1)) != 0 || dim < 2 || dim > 4096 || dim % B != 0) {
        if (err) *err = "invalid transform header layout"; return false;
    }
    if (blocksAxis != dim / B) { if (err) *err = "transform blocks-axis mismatch"; return false; }
    if ((long long)blocksAxis * blocksAxis * blocksAxis > 10000000LL) { if (err) *err = "transform block count out of range"; return false; }
    if (quantBits < 6 || quantBits > 24) { if (err) *err = "invalid transform quant bits"; return false; }
    std::vector<uint32_t> pool;
    if (!extractDiskPool(w, pool, err)) return false;
    int N = B * B * B;
    if ((int)pool.size() < N) { if (err) *err = "truncated weight table"; return false; }
    std::vector<float> weightTable((size_t)N);
    for (int i = 0; i < N; ++i) {
        float fw = ubits(pool[(size_t)i]);
        if (!std::isfinite(fw) || fw <= 0.0f) { if (err) *err = "invalid quantization matrix entry"; return false; }
        weightTable[(size_t)i] = fw;
    }
    Transform1DSpec spec;
    int layers = std::max(1, ((int)((flags >> 4) & 0xFu)));
    if (type == 9) {
        int ttype = (int)(flags & 0xFu);
        spec.mode = (ttype == 0) ? 0 : (ttype == 1 ? 1 : 2);
        spec.waveletId = 0;
        spec.periodic = false;
        spec.maxLevels = 0;
    } else {
        spec.mode = 2;
        int wid = (int)((flags >> 12) & 0x7u);
        spec.waveletId = (wid == 1) ? 1 : (wid == 2 ? 2 : 0);
        spec.periodic = ((flags >> 11) & 1u) != 0u;
        spec.maxLevels = w4;
    }
    layers = std::clamp(layers, 1, 3);
    int blockCount = blocksAxis * blocksAxis * blocksAxis;
    size_t samples = (size_t)dim * dim * dim;
    grids.assign((size_t)layers, std::vector<float>(samples, 0.0f));
    int maxQ = (1 << std::min(quantBits - 1, 30)) - 1;
    auto bAt = [B](int x, int y, int z) { return (size_t)x + (size_t)B * ((size_t)y + (size_t)B * (size_t)z); };
    for (int bi = 0; bi < blockCount; ++bi) {
        size_t base = (size_t)descBase + (size_t)bi * descWords;
        if (base + descWords > w.size()) { if (err) *err = "truncated transform descriptor"; return false; }
        SparseTransformDesc d = readSparseTransformDesc(&w[base]);
        int K = (int)d.w[0];
        if (K < 1 || K > N) { if (err) *err = "invalid transform coefficient count"; return false; }
        int cum[3];
        if (d.w[1] == 0xFFFFFFFFu) { cum[0] = layerCumCount(K, layers, 0); cum[1] = layerCumCount(K, layers, 1); cum[2] = layerCumCount(K, layers, 2); }
        else { cum[0] = (int)(d.w[1] & 0x3FFu); cum[1] = (int)((d.w[1] >> 10) & 0x3FFu); cum[2] = (int)((d.w[1] >> 20) & 0x3FFu); }
        float step = ubits(d.w[4]);
        if (!std::isfinite(step) || step <= 0.0f) { if (err) *err = "invalid transform step"; return false; }
        int idxOff = (int)d.w[2], coeffOff = (int)d.w[3];
        if (idxOff < N || coeffOff < N || (size_t)idxOff + (size_t)((K + 1) / 2) > pool.size() || (size_t)coeffOff >= pool.size()) {
            if (err) *err = "transform sparse stream offset out of bounds"; return false;
        }
        std::vector<int> selIdx((size_t)K, 0);
        for (int j = 0; j < K; ++j) {
            uint32_t wd = pool[(size_t)idxOff + (size_t)(j >> 1)];
            selIdx[(size_t)j] = (int)((j & 1) ? (wd >> 16u) : (wd & 0xFFFFu));
            if (selIdx[(size_t)j] < 0 || selIdx[(size_t)j] >= N) { if (err) *err = "transform coefficient index out of range"; return false; }
        }
        BitReader br;
        br.data = reinterpret_cast<const uint8_t*>(pool.data() + coeffOff);
        br.sizeBytes = (size_t)(pool.size() - (size_t)coeffOff) * 4;
        std::vector<int32_t> q((size_t)K, 0);
        for (int j = 0; j < K && br.ok; ++j) {
            uint32_t u = br.readBits(quantBits);
            if (quantBits < 32 && (u & (1u << (quantBits - 1)))) u |= ~((1u << quantBits) - 1u);
            q[(size_t)j] = (int32_t)u;
        }
        if (!br.ok) { if (err) *err = "truncated transform coefficient stream"; return false; }
        (void)maxQ;
        int bx = bi % blocksAxis, by = (bi / blocksAxis) % blocksAxis, bz = bi / (blocksAxis * blocksAxis);
        for (int tl = 0; tl < layers; ++tl) {
            int active = std::clamp(cum[tl], 1, K);
            std::vector<float> coeff((size_t)N, 0.0f);
            for (int j = 0; j < active; ++j) {
                int ci = selIdx[(size_t)j];
                coeff[(size_t)ci] = (float)((double)q[(size_t)j] * (double)step * (double)weightTable[(size_t)ci]);
            }
            std::vector<float> block((size_t)N, 0.0f);
            transform3DBlock(coeff.data(), block.data(), B, spec, true);
            for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
                int gx = bx * B + x, gy = by * B + y, gz = bz * B + z;
                grids[(size_t)tl][((size_t)gz * dim + gy) * dim + gx] = block[bAt(x,y,z)];
            }
        }
    }
    return true;
}

bool validateBlockTransformPayload(const CompressedAsset& asset, std::string* err) {
    const auto& w = asset.alg.diskWords.empty() ? asset.alg.gpuWords : asset.alg.diskWords;
    if (w.size() >= 16 && w[0] == 9u && (w[15] & kRuntimeCacheFlag) != 0u) {
        std::string ce; if (!validateCacheRuntimeWords(w, 9, (int)w[1], &ce)) { if (err) *err = "invalid transform FLDD payload: " + ce; return false; }
        return true;
    }
    // Structural validation via full decode (also verifies all streams).
    std::vector<uint32_t> pool;
    std::string le;
    if (!extractDiskPool(w, pool, &le)) { if (err) *err = "invalid transform FLDD payload: " + le; return false; }
    if (w.size() < 16 || w[0] != 9u) { if (err) *err = "invalid transform FLDD payload: evaluator type mismatch"; return false; }
    int dim = (int)w[1], B = (int)w[2], blocksAxis = (int)w[3], qb = (int)w[5];
    uint32_t flags = w[15];
    int layers = (int)((flags >> 4) & 0xFu);
    if (dim < 2 || dim > 4096 || B < 2 || B > 16 || (B & (B - 1)) != 0 || dim % B != 0 || blocksAxis != dim / B)
        { if (err) *err = "invalid transform FLDD payload: invalid dimensions"; return false; }
    if ((long long)blocksAxis * blocksAxis * blocksAxis > 10000000LL) { if (err) *err = "invalid transform FLDD payload: block count out of range"; return false; }
    if (qb < 6 || qb > 24) { if (err) *err = "invalid transform FLDD payload: invalid quant bits"; return false; }
    if (layers < 1 || layers > 3) { if (err) *err = "invalid transform FLDD payload: invalid layer count"; return false; }
    int N = B * B * B;
    if ((int)pool.size() < N) { if (err) *err = "invalid transform FLDD payload: truncated weight table"; return false; }
    for (int i = 0; i < N; ++i) { float v = ubits(pool[(size_t)i]); if (!std::isfinite(v) || v <= 0.0f) { if (err) *err = "invalid transform FLDD payload: invalid weight table"; return false; } }
    int descBase = (int)w[12], descWords = (int)w[14];
    int blockCount = blocksAxis * blocksAxis * blocksAxis;
    if (descBase != 16 || descWords != 12 || (size_t)descBase + (size_t)descWords * blockCount > w.size())
        { if (err) *err = "invalid transform FLDD payload: descriptor range"; return false; }
    for (int bi = 0; bi < blockCount; ++bi) {
        const uint32_t* p = &w[(size_t)descBase + (size_t)bi * descWords];
        int K = (int)p[0];
        int c0, c1, c2;
        if (p[1] == 0xFFFFFFFFu) { c0 = layerCumCount(K, layers, 0); c1 = layerCumCount(K, layers, 1); c2 = layerCumCount(K, layers, 2); }
        else { c0 = (int)(p[1] & 0x3FFu); c1 = (int)((p[1] >> 10) & 0x3FFu); c2 = (int)((p[1] >> 20) & 0x3FFu); }
        float st = ubits(p[4]);
        if (K < 1 || K > N) { if (err) *err = "invalid transform FLDD payload: block coefficient count"; return false; }
        if (c0 < 1 || c0 > c1 || c1 > c2 || c2 > K) { if (err) *err = "invalid transform FLDD payload: layer counts"; return false; }
        if (!std::isfinite(st) || st <= 0.0f) { if (err) *err = "invalid transform FLDD payload: step"; return false; }
        uint32_t idxOff = p[2], coeffOff = p[3];
        if (idxOff < (uint32_t)N || coeffOff < (uint32_t)N || (size_t)idxOff + (size_t)((K + 1) / 2) > pool.size()
            || (size_t)coeffOff * 4 + (size_t)((K * qb + 31) / 32) * 4 > pool.size() * 4) {
            if (err) *err = "invalid transform FLDD payload: stream bounds"; return false;
        }
        for (int j = 0; j < K; ++j) {
            uint32_t wd = pool[idxOff + (uint32_t)(j >> 1)];
            int ci = (int)((j & 1) ? (wd >> 16u) : (wd & 0xFFFFu));
            if (ci < 0 || ci >= N) { if (err) *err = "invalid transform FLDD payload: coefficient index"; return false; }
        }
    }
    return true;
}

static bool prepareSparseTransformRuntime(CompressedAsset& asset, int expectedType, std::string* err) {
    AlgorithmData& alg = asset.alg;
    if (alg.diskWords.empty()) {
        if (!alg.gpuWords.empty() && (alg.gpuWords[15] & kRuntimeCacheFlag) != 0u) return validateCacheRuntimeWords(alg.gpuWords, expectedType, alg.gridDim, err);
        if (!alg.gpuWords.empty()) alg.diskWords = alg.gpuWords;
        else { if (err) *err = "transform asset has no payload"; return false; }
    }
    int dim = (int)alg.diskWords[1];
    std::vector<std::vector<float>> grids;
    if (!decodeSparseTransformGrids(alg, expectedType, grids, err)) return false;
    int B = (int)alg.diskWords[2], blocksAxis = (int)alg.diskWords[3], qb = (int)alg.diskWords[5];
    alg.gpuWords = buildCacheRuntimeWords(expectedType, dim, alg.gridMin, alg.gridMax, grids, B, blocksAxis, qb);
    alg.evaluatorType = expectedType;
    alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;
    if (alg.storedFieldBytes == 0) alg.storedFieldBytes = (uint64_t)alg.diskWords.size() * 4;
    return true;
}

bool prepareBlockTransformRuntime(CompressedAsset& asset, std::string* err) { return prepareSparseTransformRuntime(asset, 9, err); }
bool prepareLiftingWaveletRuntime(CompressedAsset& asset, std::string* err) { return prepareSparseTransformRuntime(asset, 11, err); }

bool validateLiftingWaveletPayload(const CompressedAsset& asset, std::string* err) {
    const auto& w = asset.alg.diskWords.empty() ? asset.alg.gpuWords : asset.alg.diskWords;
    if (w.size() >= 16 && w[0] == 11u && (w[15] & kRuntimeCacheFlag) != 0u) {
        std::string ce; if (!validateCacheRuntimeWords(w, 11, (int)w[1], &ce)) { if (err) *err = "invalid lifting wavelet FLDD payload: " + ce; return false; }
        return true;
    }
    if (w.size() < 16 || w[0] != 11u) { if (err) *err = "invalid lifting wavelet FLDD payload: evaluator type mismatch"; return false; }
    int dim = (int)w[1], B = (int)w[2], blocksAxis = (int)w[3], maxLevels = (int)w[4], qb = (int)w[5];
    uint32_t flags = w[15];
    int layers = (int)((flags >> 4) & 0xFu);
    int wid = (int)((flags >> 12) & 0x7u);
    if (dim < 2 || dim > 4096 || B < 2 || B > 16 || (B & (B - 1)) != 0 || dim % B != 0 || blocksAxis != dim / B)
        { if (err) *err = "invalid lifting wavelet FLDD payload: invalid dimensions"; return false; }
    if ((long long)blocksAxis * blocksAxis * blocksAxis > 10000000LL) { if (err) *err = "invalid lifting wavelet FLDD payload: block count out of range"; return false; }
    if (qb < 6 || qb > 24) { if (err) *err = "invalid lifting wavelet FLDD payload: invalid quant bits"; return false; }
    if (layers < 1 || layers > 3) { if (err) *err = "invalid lifting wavelet FLDD payload: invalid layer count"; return false; }
    if (maxLevels < 1 || maxLevels > 8 || wid > 2) { if (err) *err = "invalid lifting wavelet FLDD payload: wavelet/levels metadata"; return false; }
    std::vector<uint32_t> pool; std::string le;
    if (!extractDiskPool(w, pool, &le)) { if (err) *err = "invalid lifting wavelet FLDD payload: " + le; return false; }
    int N = B * B * B;
    if ((int)pool.size() < N) { if (err) *err = "invalid lifting wavelet FLDD payload: truncated weight table"; return false; }
    for (int i = 0; i < N; ++i) { float v = ubits(pool[(size_t)i]); if (!std::isfinite(v) || v <= 0.0f) { if (err) *err = "invalid lifting wavelet FLDD payload: weight table"; return false; } }
    int descBase = (int)w[12], descWords = (int)w[14];
    int blockCount = blocksAxis * blocksAxis * blocksAxis;
    if (descBase != 16 || descWords != 12 || (size_t)descBase + (size_t)descWords * blockCount > w.size())
        { if (err) *err = "invalid lifting wavelet FLDD payload: descriptor range"; return false; }
    for (int bi = 0; bi < blockCount; ++bi) {
        const uint32_t* p = &w[(size_t)descBase + (size_t)bi * descWords];
        int K = (int)p[0];
        int c0, c1, c2;
        if (p[1] == 0xFFFFFFFFu) { c0 = layerCumCount(K, layers, 0); c1 = layerCumCount(K, layers, 1); c2 = layerCumCount(K, layers, 2); }
        else { c0 = (int)(p[1] & 0x3FFu); c1 = (int)((p[1] >> 10) & 0x3FFu); c2 = (int)((p[1] >> 20) & 0x3FFu); }
        float st = ubits(p[4]);
        if (K < 1 || K > N || c0 < 1 || c0 > c1 || c1 > c2 || c2 > K || !std::isfinite(st) || st <= 0.0f)
            { if (err) *err = "invalid lifting wavelet FLDD payload: descriptor"; return false; }
        uint32_t idxOff = p[2], coeffOff = p[3];
        if (idxOff < (uint32_t)N || coeffOff < (uint32_t)N || (size_t)idxOff + (size_t)((K + 1) / 2) > pool.size()
            || (size_t)coeffOff * 4 + (size_t)((K * qb + 31) / 32) * 4 > pool.size() * 4) {
            if (err) *err = "invalid lifting wavelet FLDD payload: stream bounds"; return false;
        }
        for (int j = 0; j < K; ++j) {
            uint32_t wd = pool[idxOff + (uint32_t)(j >> 1)];
            int ci = (int)((j & 1) ? (wd >> 16u) : (wd & 0xFFFFu));
            if (ci < 0 || ci >= N) { if (err) *err = "invalid lifting wavelet FLDD payload: coefficient index"; return false; }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// BC4 hardware-style texture codec (evaluator type 10)
// ---------------------------------------------------------------------------
static void bc4Palette(uint32_t r0Byte, uint32_t r1Byte, int formatMode, float pal[8]) {
    bool snorm = (formatMode & 3) == 1;
    float f0, f1;
    bool eight;
    if (snorm) {
        int s0 = (int)(int8_t)(r0Byte & 0xFFu), s1 = (int)(int8_t)(r1Byte & 0xFFu);
        f0 = std::clamp((float)s0 / 127.0f, -1.0f, 1.0f);
        f1 = std::clamp((float)s1 / 127.0f, -1.0f, 1.0f);
        eight = s0 > s1;
    } else {
        f0 = (float)(r0Byte & 0xFFu) / 255.0f;
        f1 = (float)(r1Byte & 0xFFu) / 255.0f;
        eight = (r0Byte & 0xFFu) > (r1Byte & 0xFFu);
    }
    pal[0] = f0; pal[1] = f1;
    if (eight) {
        for (int i = 1; i <= 6; ++i) {
            float t = (float)i / 7.0f;
            pal[1 + i] = (1.0f - t) * f0 + t * f1;
        }
    } else {
        for (int i = 1; i <= 4; ++i) {
            float t = (float)i / 5.0f;
            pal[1 + i] = (1.0f - t) * f0 + t * f1;
        }
        pal[6] = snorm ? -1.0f : 0.0f;
        pal[7] = 1.0f;
    }
}

void bc4EncodeBlock(const float texels[16], int formatMode, uint8_t block[8], float& maxErrOut) {
    bool snorm = (formatMode & 3) == 1;
    int rawScale = snorm ? 127 : 255;
    auto toRaw = [&](float v) -> int {
        if (snorm) return std::clamp((int)std::lround(std::clamp(v, -1.0f, 1.0f) * 127.0f), -127, 127);
        return std::clamp((int)std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f), 0, 255);
    };
    int raws[16];
    int lo = 100000, hi = -100000;
    for (int i = 0; i < 16; ++i) { raws[i] = toRaw(texels[i]); lo = std::min(lo, raws[i]); hi = std::max(hi, raws[i]); }
    int loMin = snorm ? -127 : 0, hiMax = snorm ? 127 : 255;
    struct Cand { int r0, r1; };
    std::vector<Cand> cands;
    if (hi == lo) {
        cands.push_back({lo, lo});
    } else {
        for (int dh = -1; dh <= 1; ++dh) for (int dl = -1; dl <= 1; ++dl) {
            int r0 = std::clamp(hi + dh, loMin, hiMax);
            int r1 = std::clamp(lo + dl, loMin, hiMax);
            if (r0 <= r1) { if (r0 == r1) r0 = std::min(hiMax, r1 + 1); }
            if (r0 <= r1) continue;
            cands.push_back({r0, r1});
        }
        if (cands.empty()) cands.push_back({std::min(hiMax, lo + 1), lo});
    }
    double bestErr = 1e30; int bestR0 = 0, bestR1 = 0; uint64_t bestIdx = 0; float bestMax = 0.0f;
    for (const auto& cd : cands) {
        uint32_t b0 = snorm ? (uint32_t)(uint8_t)(int8_t)cd.r0 : (uint32_t)cd.r0;
        uint32_t b1 = snorm ? (uint32_t)(uint8_t)(int8_t)cd.r1 : (uint32_t)cd.r1;
        float pal[8]; bc4Palette(b0, b1, formatMode, pal);
        double sse = 0.0; uint64_t bits = 0; float mx = 0.0f;
        for (int t = 0; t < 16; ++t) {
            int bestI = 0; float bestD = 1e30f;
            for (int p = 0; p < 8; ++p) { float d = std::fabs(texels[t] - pal[p]); if (d < bestD) { bestD = d; bestI = p; } }
            bits |= ((uint64_t)bestI << (3 * t));
            sse += (double)bestD * (double)bestD;
            mx = std::max(mx, bestD);
        }
        if (sse < bestErr || (sse == bestErr && mx < bestMax)) {
            bestErr = sse; bestR0 = (int)b0; bestR1 = (int)b1; bestIdx = bits; bestMax = mx;
        }
    }
    block[0] = (uint8_t)(bestR0 & 255); block[1] = (uint8_t)(bestR1 & 255);
    for (int i = 0; i < 6; ++i) block[2 + i] = (uint8_t)((bestIdx >> (8 * i)) & 255u);
    maxErrOut = bestMax;
    (void)rawScale;
}

void bc4DecodeBlock(const uint8_t block[8], int formatMode, float texels[16]) {
    float pal[8]; bc4Palette(block[0], block[1], formatMode, pal);
    uint64_t bits = 0;
    for (int i = 0; i < 6; ++i) bits |= ((uint64_t)block[2 + i] << (8 * i));
    for (int t = 0; t < 16; ++t) {
        int idx = (int)((bits >> (3 * t)) & 7ull);
        texels[t] = pal[idx];
    }
}

bool validateGpuTextureConfig(const CompressionConfig& cfg, std::string* err) {
    std::string f = lowerStr(cfg.gpuTextureFormat);
    if (!(f == "auto" || f == "bc4_snorm" || f == "bc4_unorm" || f == "snorm" || f == "unorm")) {
        if (err) *err = "unknown texture format '" + cfg.gpuTextureFormat + "' (expected auto|bc4_snorm|bc4_unorm)";
        return false;
    }
    return true;
}

bool buildGpuTextureAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err) {
    if (!ctx.grid || !ctx.cfg) { if (err) *err = "gpu_texture codec missing context"; return false; }
    const CompressionConfig& cfg = *ctx.cfg;
    int dim = ctx.dim;
    if (dim < 4) { if (err) *err = "gpu_texture requires grid dimension >= 4"; return false; }
    std::string req = lowerStr(cfg.gpuTextureFormat);
    bool wantSnorm = (req == "bc4_snorm" || req == "snorm");
    bool wantUnorm = (req == "bc4_unorm" || req == "unorm");
    int formatMode = 0; // 0 UNORM, 1 SNORM
    bool fallbackUsed = false;
    bool unormOk = ctx.bc4UnormSupported || ctx.bc4UnormSampled;
    bool snormOk = ctx.bc4SnormSupported || ctx.bc4SnormSampled;
    if (wantSnorm) {
        if (snormOk) formatMode = 1;
        else if (unormOk && cfg.gpuTextureFallback) { formatMode = 0; fallbackUsed = true; }
        else if (cfg.gpuTextureFallback) { formatMode = 0; fallbackUsed = true; }
        else { if (err) *err = "requested BC4_SNORM is not supported by this Vulkan device"; return false; }
    } else if (wantUnorm) {
        if (unormOk) formatMode = 0;
        else if (cfg.gpuTextureFallback) { formatMode = 0; fallbackUsed = true; }
        else { if (err) *err = "requested BC4_UNORM is not supported by this Vulkan device"; return false; }
    } else {
        if (snormOk) formatMode = 1;
        else formatMode = 0;
        if (!snormOk && !unormOk) fallbackUsed = true;
    }
    float gmin = 1e30f, gmax = -1e30f, maxAbs = 0.0f;
    for (float v : *ctx.grid) { gmin = std::min(gmin, v); gmax = std::max(gmax, v); maxAbs = std::max(maxAbs, std::fabs(v)); }
    float offset = 0.0f, scale = 1.0f;
    if (formatMode == 1) { offset = 0.0f; scale = std::max(maxAbs, 1e-6f); }
    else { offset = gmin; scale = std::max(gmax - gmin, 1e-6f); }
    auto normalize = [&](float v) -> float { return (v - offset) / scale; };
    int blocksAxis = (dim + 3) / 4;
    size_t blocksPerSlice = (size_t)blocksAxis * blocksAxis;
    size_t blockCount = blocksPerSlice * (size_t)dim;
    std::vector<uint32_t> words(16 + blockCount * 2, 0u);
    words[0] = 10u; words[1] = (uint32_t)dim; words[2] = (uint32_t)formatMode; words[3] = (uint32_t)blocksAxis;
    words[4] = 0; words[5] = 0;
    words[6] = fbits(ctx.gridMin.x); words[7] = fbits(ctx.gridMin.y); words[8] = fbits(ctx.gridMin.z);
    words[9] = fbits(ctx.gridMax.x); words[10] = fbits(ctx.gridMax.y); words[11] = fbits(ctx.gridMax.z);
    words[12] = fbits(offset); words[13] = fbits(scale); words[14] = 0;
    words[15] = (fallbackUsed ? 4u : 0u) | ((formatMode == 1) ? 1u : 0u) | 2u;
    float maxEncErr = 0.0f;
    for (int z = 0; z < dim; ++z) for (int by = 0; by < blocksAxis; ++by) for (int bx = 0; bx < blocksAxis; ++bx) {
        float texels[16];
        for (int ly = 0; ly < 4; ++ly) for (int lx = 0; lx < 4; ++lx) {
            int gx = std::min(bx * 4 + lx, dim - 1), gy = std::min(by * 4 + ly, dim - 1);
            float raw = (*ctx.grid)[((size_t)z * dim + gy) * dim + gx];
            texels[lx + 4 * ly] = normalize(raw);
        }
        uint8_t block[8]; float be = 0.0f;
        bc4EncodeBlock(texels, formatMode, block, be);
        // max error in world units
        maxEncErr = std::max(maxEncErr, be * scale);
        size_t blockIdx = ((size_t)z * blocksAxis + by) * blocksAxis + bx;
        size_t wb = 16 + blockIdx * 2;
        words[wb + 0] = (uint32_t)block[0] | ((uint32_t)block[1] << 8) | ((uint32_t)block[2] << 16) | ((uint32_t)block[3] << 24);
        words[wb + 1] = (uint32_t)block[4] | ((uint32_t)block[5] << 8) | ((uint32_t)block[6] << 16) | ((uint32_t)block[7] << 24);
    }
    AlgorithmData alg;
    alg.algorithm = CompressionAlgorithm::GpuTexture;
    alg.evaluatorType = 10;
    alg.gridDim = dim; alg.gridMin = ctx.gridMin; alg.gridMax = ctx.gridMax;
    alg.gpuWords = words; alg.diskWords = words;
    alg.storedFieldBytes = (uint64_t)words.size() * 4;
    alg.runtimeFieldBytes = alg.storedFieldBytes;
    OctreeData tree; tree.maxLods = 1; tree.lodDepth = {0};
    OctreeNode root;
    root.center = (ctx.gridMin + ctx.gridMax) * 0.5f; root.half = (ctx.gridMax.x - ctx.gridMin.x) * 0.5f;
    root.parent = -1; root.firstChild = -1; root.depth = 0; root.flags = NodeLeaf | NodeNearSurf;
    root.residualIndex = -1; root.maxAvailableLod = 0; root.primitiveCount = (int)blockCount;
    root.explanation = ExplainResidualPolynomial;
    tree.nodes.push_back(root); tree.leafCount = 1; tree.allocateBounds();
    CodecMetadata cm; cm.present = true; cm.registryVersion = codecRegistryVersion();
    cm.evaluatorType = 10; cm.codecName = "gpu_texture";
    cm.diskBytes = alg.storedFieldBytes; cm.runtimeBytes = alg.runtimeFieldBytes;
    cm.payloadBytes = (uint64_t)(blockCount * 8); cm.descriptorBytes = 16 * 4;
    cm.poolWords = blockCount * 2; cm.blockCount = blockCount; cm.blockSize = 4; cm.maxLods = 1;
    cm.textureFormat = formatMode == 1 ? "bc4_snorm" : "bc4_unorm";
    cm.runtimeMode = "direct-buffer-bc4";
    cm.bc4UnormSupported = unormOk; cm.bc4SnormSupported = snormOk; cm.formatFallbackUsed = fallbackUsed;
    out.tree = std::move(tree); out.alg = std::move(alg); out.codec = cm;
    out.log.push_back(fmt("GPU texture BC4 codec: format %s%s (device unorm=%d snorm=%d), %dx%d 4x4 slice blocks (%zu blocks, %zu bytes direct runtime), affine offset %.5f scale %.5f, max endpoint error %.5f",
        cm.textureFormat.c_str(), fallbackUsed ? " (fallback)" : "", (int)unormOk, (int)snormOk, blocksAxis, dim, blockCount,
        words.size() * 4, offset, scale, maxEncErr));
    return true;
}

bool validateGpuTexturePayload(const CompressedAsset& asset, std::string* err) {
    const auto& w = asset.alg.gpuWords.empty() ? asset.alg.diskWords : asset.alg.gpuWords;
    auto fail = [&](const std::string& m) { if (err) *err = "invalid BC4 texture FLDD payload: " + m; return false; };
    if (w.size() < 16) return fail("truncated header");
    if (w[0] != 10u) return fail("evaluator type mismatch");
    int dim = (int)w[1], fmt = (int)w[2], blocksAxis = (int)w[3];
    if (dim < 4 || dim > 4096) return fail("invalid dimension");
    if ((fmt & 3) != 0 && (fmt & 3) != 1) return fail("invalid BC4 format mode");
    if (blocksAxis != (dim + 3) / 4) return fail("block axis mismatch");
    float offset = ubits(w[12]), scale = ubits(w[13]);
    if (!std::isfinite(offset) || !std::isfinite(scale) || scale <= 0.0f) return fail("invalid affine transform");
    size_t blocks = (size_t)dim * blocksAxis * blocksAxis;
    if (w.size() < 16 + blocks * 2) return fail("truncated BC4 block payload");
    return true;
}

bool prepareGpuTextureRuntime(CompressedAsset& asset, std::string* err) {
    AlgorithmData& alg = asset.alg;
    if (alg.gpuWords.empty() && !alg.diskWords.empty()) alg.gpuWords = alg.diskWords;
    if (alg.gpuWords.empty()) { if (err) *err = "gpu_texture asset has no payload"; return false; }
    alg.evaluatorType = 10;
    if (alg.diskWords.empty()) alg.diskWords = alg.gpuWords;
    alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;
    if (alg.storedFieldBytes == 0) alg.storedFieldBytes = (uint64_t)alg.diskWords.size() * 4;
    return true;
}

// ---------------------------------------------------------------------------
// Tensor-train / low-rank codec (evaluator type 12)
// ---------------------------------------------------------------------------
static void jacobiEigenSymmetric(const std::vector<double>& A, int n, std::vector<double>& eigVals, std::vector<double>& eigVecs) {
    std::vector<double> a = A;
    std::vector<double> v((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) v[(size_t)i * n + i] = 1.0;
    for (int sweep = 0; sweep < 80; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p) for (int q = p + 1; q < n; ++q) off += a[(size_t)p * n + q] * a[(size_t)p * n + q];
        if (off < 1e-22) break;
        for (int p = 0; p < n; ++p) for (int q = p + 1; q < n; ++q) {
            double apq = a[(size_t)p * n + q];
            if (std::fabs(apq) < 1e-18) continue;
            double app = a[(size_t)p * n + p], aqq = a[(size_t)q * n + q];
            double tau = (aqq - app) / (2.0 * apq);
            double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
            double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
            for (int k = 0; k < n; ++k) {
                double akp = a[(size_t)k * n + p], akq = a[(size_t)k * n + q];
                a[(size_t)k * n + p] = c * akp - s * akq;
                a[(size_t)k * n + q] = s * akp + c * akq;
            }
            for (int k = 0; k < n; ++k) {
                double apk = a[(size_t)p * n + k], aqk = a[(size_t)q * n + k];
                a[(size_t)p * n + k] = c * apk - s * aqk;
                a[(size_t)q * n + k] = s * apk + c * aqk;
            }
            for (int k = 0; k < n; ++k) {
                double vkp = v[(size_t)k * n + p], vkq = v[(size_t)k * n + q];
                v[(size_t)k * n + p] = c * vkp - s * vkq;
                v[(size_t)k * n + q] = s * vkp + c * vkq;
            }
        }
    }
    std::vector<int> ord((size_t)n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int i, int j) { return a[(size_t)i * n + i] > a[(size_t)j * n + j]; });
    eigVals.resize((size_t)n); eigVecs.assign((size_t)n * n, 0.0);
    for (int col = 0; col < n; ++col) {
        int src = ord[(size_t)col];
        eigVals[(size_t)col] = a[(size_t)src * n + src];
        for (int row = 0; row < n; ++row) eigVecs[(size_t)row * n + col] = v[(size_t)row * n + src];
    }
}

bool ttDecompose3D(const std::vector<float>& tensor, int B, int maxRank, float rankTol,
                   std::vector<float>& g1, std::vector<float>& g2, std::vector<float>& g3, int& r1, int& r2) {
    if (B < 2 || tensor.size() != (size_t)B * B * B) return false;
    int maxR = std::clamp(maxRank, 1, B);
    double tol = std::max((double)rankTol, 1e-6);
    auto T = [&](int i, int j, int k) -> double { return tensor[(size_t)i + (size_t)B * ((size_t)j + (size_t)B * (size_t)k)]; };
    // Left unfolding M0: B x B^2
    int n0 = B, m0 = B * B;
    std::vector<double> G0((size_t)n0 * n0, 0.0);
    // M0 rows i, cols j+B*k
    std::vector<double> M0((size_t)n0 * m0, 0.0);
    for (int i = 0; i < n0; ++i) for (int j = 0; j < B; ++j) for (int k = 0; k < B; ++k)
        M0[(size_t)i * m0 + (size_t)(j + B * k)] = T(i, j, k);
    for (int a = 0; a < n0; ++a) for (int b = 0; b < n0; ++b) {
        double s = 0.0;
        for (int c = 0; c < m0; ++c) s += M0[(size_t)a * m0 + c] * M0[(size_t)b * m0 + c];
        G0[(size_t)a * n0 + b] = s;
    }
    std::vector<double> evals, evecs;
    jacobiEigenSymmetric(G0, n0, evals, evecs);
    std::vector<double> sigma0((size_t)n0);
    double smax0 = 0.0;
    for (int i = 0; i < n0; ++i) { sigma0[(size_t)i] = std::sqrt(std::max(evals[(size_t)i], 0.0)); smax0 = std::max(smax0, sigma0[(size_t)i]); }
    r1 = 0;
    for (int i = 0; i < n0 && r1 < maxR; ++i) {
        if (smax0 > 1e-12 && sigma0[(size_t)i] < tol * smax0) break;
        r1++;
    }
    if (r1 < 1) r1 = 1;
    // U1 = eigenvector columns of left Gram (n0 x r1)
    std::vector<double> U1((size_t)n0 * r1, 0.0);
    for (int i = 0; i < n0; ++i) for (int a = 0; a < r1; ++a) U1[(size_t)i * r1 + a] = evecs[(size_t)i * n0 + a];
    // R[a][j + B*k] = sum_i U1[i,a] * T(i,j,k)
    std::vector<double> R((size_t)r1 * B * B, 0.0);
    for (int a = 0; a < r1; ++a) for (int j = 0; j < B; ++j) for (int k = 0; k < B; ++k) {
        double s = 0.0;
        for (int i = 0; i < n0; ++i) s += U1[(size_t)i * r1 + a] * T(i, j, k);
        R[((size_t)a * B + j) * B + k] = s;
    }
    // Second unfolding M1: (r1*B) x B
    int n1 = r1 * B, m1 = B;
    std::vector<double> G1((size_t)m1 * m1, 0.0);
    for (int a = 0; a < m1; ++a) for (int b = 0; b < m1; ++b) {
        double s = 0.0;
        for (int row = 0; row < n1; ++row) {
            double va = R[(size_t)row * m1 + a];
            double vb = R[(size_t)row * m1 + b];
            s += va * vb;
        }
        G1[(size_t)a * m1 + b] = s;
    }
    std::vector<double> ev1, evec1;
    jacobiEigenSymmetric(G1, m1, ev1, evec1);
    std::vector<double> sigma1((size_t)m1);
    double smax1 = 0.0;
    for (int i = 0; i < m1; ++i) { sigma1[(size_t)i] = std::sqrt(std::max(ev1[(size_t)i], 0.0)); smax1 = std::max(smax1, sigma1[(size_t)i]); }
    int maxR2 = std::min(maxR, std::min(n1, m1));
    r2 = 0;
    for (int i = 0; i < m1 && r2 < maxR2; ++i) {
        if (smax1 > 1e-12 && sigma1[(size_t)i] < tol * smax1) break;
        r2++;
    }
    if (r2 < 1) r2 = 1;
    // V2 = right eigenvectors columns (B x r2)
    std::vector<double> V2((size_t)B * r2, 0.0);
    for (int k = 0; k < B; ++k) for (int b = 0; b < r2; ++b) V2[(size_t)k * r2 + b] = evec1[(size_t)k * B + b];
    // U2 = M1 * V2 / sigma (n1 x r2)
    std::vector<double> U2((size_t)n1 * r2, 0.0);
    for (int row = 0; row < n1; ++row) for (int b = 0; b < r2; ++b) {
        double s = 0.0;
        for (int k = 0; k < B; ++k) s += R[(size_t)row * B + k] * V2[(size_t)k * r2 + b];
        double sig = sigma1[(size_t)b];
        U2[(size_t)row * r2 + b] = sig > 1e-14 ? s / sig : 0.0;
    }
    // G3 = U2^T * M1 (r2 x B)
    std::vector<double> G3((size_t)r2 * B, 0.0);
    for (int b = 0; b < r2; ++b) for (int k = 0; k < B; ++k) {
        double s = 0.0;
        for (int row = 0; row < n1; ++row) s += U2[(size_t)row * r2 + b] * R[(size_t)row * B + k];
        G3[(size_t)b * B + k] = s;
    }
    g1.assign((size_t)B * r1, 0.0f);
    g2.assign((size_t)r1 * B * r2, 0.0f);
    g3.assign((size_t)r2 * B, 0.0f);
    for (int i = 0; i < B; ++i) for (int a = 0; a < r1; ++a) g1[(size_t)i * r1 + a] = (float)U1[(size_t)i * r1 + a];
    for (int a = 0; a < r1; ++a) for (int j = 0; j < B; ++j) for (int b = 0; b < r2; ++b)
        g2[((size_t)a * B + j) * r2 + b] = (float)U2[(size_t)(a * B + j) * r2 + b];
    for (int b = 0; b < r2; ++b) for (int k = 0; k < B; ++k) g3[(size_t)b * B + k] = (float)G3[(size_t)b * B + k];
    return true;
}

float ttEvalSample(const std::vector<float>& g1, const std::vector<float>& g2, const std::vector<float>& g3,
                   int B, int r1, int r2, int activeR1, int activeR2, int i, int j, int k) {
    int ar1 = std::clamp(activeR1, 1, r1), ar2 = std::clamp(activeR2, 1, r2);
    double s = 0.0;
    for (int a = 0; a < ar1; ++a) {
        double v1 = g1[(size_t)i * r1 + a];
        if (v1 == 0.0) continue;
        for (int b = 0; b < ar2; ++b) {
            double v2 = g2[((size_t)a * B + j) * r2 + b];
            double v3 = g3[(size_t)b * B + k];
            s += v1 * v2 * v3;
        }
    }
    return (float)s;
}

static int ttActiveRank(int rmax, int numLods, int lod) {
    if (numLods <= 1) return rmax;
    int l = std::clamp(lod, 0, numLods - 1);
    int v = (rmax * (l + 1) + numLods - 1) / numLods;
    return std::clamp(v, 1, rmax);
}

bool validateTensorTrainConfig(const CompressionConfig& cfg, std::string* err) {
    int B = cfg.tensorBlockSize;
    if (!(B == 2 || B == 4 || B == 8 || B == 16)) { if (err) *err = "tensor_train block size must be 2, 4, 8 or 16"; return false; }
    if (cfg.tensorRank < 1 || cfg.tensorRank > 16) { if (err) *err = "tensor_train rank must be in [1,16]"; return false; }
    if (cfg.tensorQuantBits != 8 && cfg.tensorQuantBits != 16 && cfg.tensorQuantBits != 32) {
        if (err) *err = "tensor_train quantization bits must be 8, 16 or 32"; return false;
    }
    if (cfg.tensorLods < 1 || cfg.tensorLods > 3) { if (err) *err = "tensor_train LODs must be in [1,3]"; return false; }
    std::string rm = lowerStr(cfg.tensorRuntimeMode);
    if (!(rm == "cache" || rm == "direct")) { if (err) *err = "tensor runtime mode must be cache|direct"; return false; }
    if (cfg.tensorRankTolerance < 0.0f || cfg.tensorRankTolerance > 1.0f) { if (err) *err = "tensor rank tolerance must be in [0,1]"; return false; }
    return true;
}

static uint32_t ttPackQ(int32_t q, int bits) { return (bits >= 32) ? (uint32_t)q : ((uint32_t)q & ((1u << bits) - 1u)); }
static int32_t ttUnpackQ(uint32_t u, int bits) {
    if (bits >= 32) return (int32_t)u;
    if (u & (1u << (bits - 1))) u |= ~((1u << bits) - 1u);
    return (int32_t)u;
}

struct TTBlockData {
    int r1 = 1, r2 = 1;
    float scale = 1.0f;
    std::vector<float> g1, g2, g3; // quantized-dequantized cores (used for both disk encoder and runtime decode)
    float maxErr = 0.0f, rmsErr = 0.0f;
    uint32_t coreOffset = 0;
};

static void ttQuantizeCores(const std::vector<float>& g1, const std::vector<float>& g2, const std::vector<float>& g3,
                            int quantBits, std::vector<int32_t>& qAll, float& scaleOut) {
    size_t n = g1.size() + g2.size() + g3.size();
    qAll.resize(n);
    float maxAbs = 0.0f;
    for (float v : g1) maxAbs = std::max(maxAbs, std::fabs(v));
    for (float v : g2) maxAbs = std::max(maxAbs, std::fabs(v));
    for (float v : g3) maxAbs = std::max(maxAbs, std::fabs(v));
    if (quantBits >= 32) { scaleOut = 1.0f; size_t i = 0; for (float v : g1) qAll[i++] = (int32_t)fbits(v); for (float v : g2) qAll[i++] = (int32_t)fbits(v); for (float v : g3) qAll[i++] = (int32_t)fbits(v); return; }
    int maxQ = (1 << (quantBits - 1)) - 1; if (maxQ < 1) maxQ = 1;
    scaleOut = std::max(maxAbs * 1.001f / (float)maxQ, 1e-9f);
    size_t i = 0;
    auto put = [&](float v) { long long q = std::llround((double)v / (double)scaleOut); q = std::clamp(q, -(long long)maxQ - 1, (long long)maxQ); qAll[i++] = (int32_t)q; };
    for (float v : g1) put(v); for (float v : g2) put(v); for (float v : g3) put(v);
}
static void ttDequantizeCores(const std::vector<int32_t>& qAll, int quantBits, float scale,
                              int B, int r1, int r2, std::vector<float>& g1, std::vector<float>& g2, std::vector<float>& g3) {
    size_t n1 = (size_t)B * r1, n2 = (size_t)r1 * B * r2, n3 = (size_t)r2 * B;
    g1.resize(n1); g2.resize(n2); g3.resize(n3);
    size_t i = 0;
    if (quantBits >= 32) {
        for (auto& v : g1) v = ubits((uint32_t)qAll[i++]);
        for (auto& v : g2) v = ubits((uint32_t)qAll[i++]);
        for (auto& v : g3) v = ubits((uint32_t)qAll[i++]);
    } else {
        for (auto& v : g1) v = (float)qAll[i++] * scale;
        for (auto& v : g2) v = (float)qAll[i++] * scale;
        for (auto& v : g3) v = (float)qAll[i++] * scale;
    }
}

static float ttReconstructGridValue(const TTBlockData& b, int B, int activeR1, int activeR2, int i, int j, int k) {
    return ttEvalSample(b.g1, b.g2, b.g3, B, b.r1, b.r2, activeR1, activeR2, i, j, k);
}

bool buildTensorTrainAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err) {
    if (!ctx.grid || !ctx.cfg) { if (err) *err = "tensor_train codec missing context"; return false; }
    const CompressionConfig& cfg = *ctx.cfg;
    int dim = ctx.dim;
    int B = chooseBlockSize(dim, cfg.tensorBlockSize);
    if (B < 2 || (B & (B - 1)) != 0) { if (err) *err = "tensor_train block requires a power-of-two block size dividing the grid"; return false; }
    if (B > 16) { if (err) *err = "tensor_train block size > 16 not supported"; return false; }
    int blocksAxis = dim / B;
    int blockCount = blocksAxis * blocksAxis * blocksAxis;
    int numLods = std::clamp(cfg.tensorLods, 1, 3);
    int qb = cfg.tensorQuantBits;
    bool cacheRequested = lowerStr(cfg.tensorRuntimeMode) != "direct";
    int descBase = 16, descWords = 12;
    int poolStart = descBase + descWords * blockCount;
    std::vector<uint32_t> words(16, 0u);
    words[0] = 12u; words[1] = (uint32_t)dim; words[2] = (uint32_t)B; words[3] = (uint32_t)blocksAxis;
    words[4] = (uint32_t)numLods; words[5] = (uint32_t)qb;
    words[6] = fbits(ctx.gridMin.x); words[7] = fbits(ctx.gridMin.y); words[8] = fbits(ctx.gridMin.z);
    words[9] = fbits(ctx.gridMax.x); words[10] = fbits(ctx.gridMax.y); words[11] = fbits(ctx.gridMax.z);
    words[12] = (uint32_t)descBase; words[13] = 0; words[14] = (uint32_t)descWords; words[15] = cacheRequested ? 1u : 0u;
    words.resize((size_t)descBase + (size_t)descWords * blockCount, 0u);
    std::vector<uint32_t> pool;
    int maxRankUsed = 0;
    std::vector<float> tensor((size_t)B * B * B);
    int maxQ = (1 << std::min(qb - 1, 30)) - 1;
    for (int bz = 0; bz < blocksAxis; ++bz) for (int by = 0; by < blocksAxis; ++by) for (int bx = 0; bx < blocksAxis; ++bx) {
        for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
            int gx = bx * B + x, gy = by * B + y, gz = bz * B + z;
            tensor[(size_t)x + (size_t)B * ((size_t)y + (size_t)B * (size_t)z)] = (*ctx.grid)[((size_t)gz * dim + gy) * dim + gx];
        }
        std::vector<float> g1, g2, g3; int r1 = 1, r2 = 1;
        if (!ttDecompose3D(tensor, B, cfg.tensorRank, cfg.tensorRankTolerance, g1, g2, g3, r1, r2)) {
            if (err) *err = "TT-SVD decomposition failed"; return false;
        }
        maxRankUsed = std::max(maxRankUsed, std::max(r1, r2));
        std::vector<int32_t> qAll; float scale = 1.0f;
        ttQuantizeCores(g1, g2, g3, qb, qAll, scale);
        // Decode quantized cores to evaluate exact reconstruction error.
        std::vector<float> dg1, dg2, dg3;
        ttDequantizeCores(qAll, qb, scale, B, r1, r2, dg1, dg2, dg3);
        double sumSq = 0.0; float maxE = 0.0f;
        for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
            float rec = ttEvalSample(dg1, dg2, dg3, B, r1, r2, r1, r2, x, y, z);
            float e = rec - tensor[(size_t)x + (size_t)B * ((size_t)y + (size_t)B * (size_t)z)];
            sumSq += (double)e * e; maxE = std::max(maxE, std::fabs(e));
        }
        // Pack cores in pool (word-aligned per block).
        size_t coreOff = pool.size();
        BitWriter bw;
        for (int32_t q : qAll) bw.writeBits(qb >= 32 ? (uint32_t)q : ttPackQ(q, qb), qb);
        appendBytesAsWords(pool, bw.bytes);
        int blockIdx = bx + blocksAxis * (by + blocksAxis * bz);
        size_t wb = (size_t)descBase + (size_t)blockIdx * descWords;
        words[wb + 0] = (uint32_t)(r1 & 0xFF) | ((uint32_t)(r2 & 0xFF) << 8);
        words[wb + 1] = (uint32_t)coreOff;
        words[wb + 2] = fbits(scale);
        words[wb + 3] = fbits(maxE);
        words[wb + 4] = fbits((float)std::sqrt(sumSq / (double)(B * B * B)));
    }
    int flagsOut = 0;
    finalizeDiskPayload(words, descBase, descWords, poolStart, pool, false, flagsOut);
    AlgorithmData diskAlg;
    diskAlg.algorithm = CompressionAlgorithm::TensorTrain;
    diskAlg.evaluatorType = 12;
    diskAlg.gridDim = dim; diskAlg.gridMin = ctx.gridMin; diskAlg.gridMax = ctx.gridMax;
    diskAlg.diskWords = words; diskAlg.storedFieldBytes = (uint64_t)words.size() * 4;
    CompressedAsset tmp; tmp.alg = diskAlg; tmp.alg.diskWords = words; tmp.meta.algorithmId = (int)CompressionAlgorithm::TensorTrain;
    std::string derr;
    if (!prepareTensorTrainRuntime(tmp, &derr)) { if (err) *err = "tensor_train runtime preparation failed: " + derr; return false; }
    AlgorithmData alg = tmp.alg;
    alg.algorithm = CompressionAlgorithm::TensorTrain; alg.evaluatorType = 12;
    alg.gridDim = dim; alg.gridMin = ctx.gridMin; alg.gridMax = ctx.gridMax;
    alg.diskWords = words; alg.storedFieldBytes = (uint64_t)words.size() * 4;
    alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;

    OctreeData tree; tree.maxLods = numLods; tree.lodDepth.clear();
    for (int l = 0; l < numLods; ++l) tree.lodDepth.push_back(l);
    OctreeNode root;
    root.center = (ctx.gridMin + ctx.gridMax) * 0.5f; root.half = (ctx.gridMax.x - ctx.gridMin.x) * 0.5f;
    root.parent = -1; root.firstChild = -1; root.depth = 0; root.flags = NodeLeaf | NodeNearSurf;
    root.residualIndex = -1; root.maxAvailableLod = numLods - 1; root.primitiveCount = blockCount;
    root.explanation = ExplainResidualPolynomial;
    tree.nodes.push_back(root); tree.leafCount = 1; tree.allocateBounds();

    CodecMetadata cm; cm.present = true; cm.registryVersion = codecRegistryVersion();
    cm.evaluatorType = 12; cm.codecName = "tensor_train";
    cm.diskBytes = alg.storedFieldBytes; cm.runtimeBytes = alg.runtimeFieldBytes;
    cm.descriptorBytes = (uint64_t)blockCount * descWords * 4;
    cm.payloadBytes = (uint64_t)pool.size() * 4; cm.poolWords = pool.size(); cm.blockCount = blockCount;
    cm.quantBits = qb; cm.blockSize = B; cm.maxLods = numLods; cm.layerCount = numLods; cm.maxRank = maxRankUsed;
    cm.runtimeMode = cacheRequested ? "cache" : "direct";
    out.tree = std::move(tree); out.alg = std::move(alg); out.codec = cm;
    out.maxDepthReached = numLods - 1;
    out.log.push_back(fmt("Tensor-train codec: %d blocks of %d^3, max rank %d/%d, %d-bit quant cores, %d progressive LODs, runtime %s, disk %.1f KB, runtime %.1f KB",
        blockCount, B, maxRankUsed, cfg.tensorRank, qb, numLods, cm.runtimeMode.c_str(),
        alg.storedFieldBytes / 1024.0, alg.runtimeFieldBytes / 1024.0));
    return true;
}

static bool decodeTensorTrainDisk(const std::vector<uint32_t>& w, int expectedType,
                                  std::vector<TTBlockData>& blocksOut,
                                  int& dimOut, int& BOut, int& blocksAxisOut, int& numLodsOut, int& qbOut,
                                  uint32_t& flagsOut, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = "invalid tensor_train payload: " + m; return false; };
    if (w.size() < 16) return fail("truncated header");
    if ((int)w[0] != expectedType) return fail("evaluator type mismatch");
    int dim = (int)w[1], B = (int)w[2], blocksAxis = (int)w[3], numLods = (int)w[4], qb = (int)w[5];
    if (dim < 2 || dim > 4096 || B < 2 || B > 16 || (B & (B - 1)) != 0 || dim % B != 0 || blocksAxis != dim / B) return fail("invalid dimensions");
    if ((long long)blocksAxis * blocksAxis * blocksAxis > 10000000LL) return fail("block count out of range");
    if (numLods < 1 || numLods > 3) return fail("invalid LOD count");
    if (!(qb == 8 || qb == 16 || qb == 32)) return fail("invalid quantization bits");
    int descBase = (int)w[12], descWords = (int)w[14];
    if (descBase != 16 || descWords != 12) return fail("invalid descriptor layout");
    uint32_t flags = w[15];
    std::vector<uint32_t> pool;
    if ((flags & 0x100u) != 0u) {
        std::string le;
        if (!extractDiskPool(w, pool, &le)) return fail(le);
    } else {
        int poolStart = (int)w[13];
        if (poolStart < 0 || (size_t)poolStart > w.size()) return fail("pool base out of bounds");
        pool.assign(w.begin() + poolStart, w.end());
    }
    int blockCount = blocksAxis * blocksAxis * blocksAxis;
    if ((size_t)descBase + (size_t)descWords * blockCount > w.size()) return fail("descriptor range");
    blocksOut.assign((size_t)blockCount, TTBlockData());
    for (int bi = 0; bi < blockCount; ++bi) {
        const uint32_t* d = &w[(size_t)descBase + (size_t)bi * descWords];
        int r1 = (int)(d[0] & 0xFFu), r2 = (int)((d[0] >> 8) & 0xFFu);
        if (r1 < 1 || r1 > B || r2 < 1 || r2 > B) return fail("ranks out of range");
        float scale = ubits(d[2]);
        if (!std::isfinite(scale) || scale <= 0.0f) return fail("invalid core scale");
        uint32_t off = d[1];
        size_t nVals = (size_t)B * r1 + (size_t)r1 * B * r2 + (size_t)r2 * B;
        size_t wordsNeed = (nVals * qb + 31) / 32;
        if (off >= pool.size() || (size_t)off + wordsNeed > pool.size()) return fail("core stream out of bounds");
        BitReader br;
        br.data = reinterpret_cast<const uint8_t*>(pool.data() + off);
        br.sizeBytes = (size_t)(pool.size() - off) * 4;
        std::vector<int32_t> qAll(nVals);
        for (size_t i = 0; i < nVals && br.ok; ++i) {
            uint32_t u = br.readBits(qb);
            if (qb < 32) u = (uint32_t)ttUnpackQ(u, qb);
            qAll[i] = (int32_t)u;
        }
        if (!br.ok) return fail("truncated core stream");
        TTBlockData b;
        b.r1 = r1; b.r2 = r2; b.scale = scale; b.coreOffset = off;
        b.maxErr = ubits(d[3]); b.rmsErr = ubits(d[4]);
        ttDequantizeCores(qAll, qb, scale, B, r1, r2, b.g1, b.g2, b.g3);
        blocksOut[(size_t)bi] = std::move(b);
    }
    dimOut = dim; BOut = B; blocksAxisOut = blocksAxis; numLodsOut = numLods; qbOut = qb; flagsOut = flags;
    return true;
}

static bool prepareTensorTrainRuntimeFromDisk(const std::vector<uint32_t>& diskWords, CompressedAsset& asset, std::string* err) {
    int dim = 0, B = 0, blocksAxis = 0, numLods = 0, qb = 0; uint32_t flags = 0;
    std::vector<TTBlockData> blocks;
    if (!decodeTensorTrainDisk(diskWords, 12, blocks, dim, B, blocksAxis, numLods, qb, flags, err)) return false;
    int blockCount = blocksAxis * blocksAxis * blocksAxis;
    bool cacheMode = (flags & 1u) != 0u;
    Vec3 mn{ubits(diskWords[6]), ubits(diskWords[7]), ubits(diskWords[8])};
    Vec3 mx{ubits(diskWords[9]), ubits(diskWords[10]), ubits(diskWords[11])};
    AlgorithmData& alg = asset.alg;
    alg.gridDim = dim; alg.gridMin = mn; alg.gridMax = mx; alg.evaluatorType = 12;
    if (cacheMode) {
        size_t samples = (size_t)dim * dim * dim;
        std::vector<std::vector<float>> grids((size_t)numLods, std::vector<float>(samples, 0.0f));
        auto idx3 = [dim](int x, int y, int z) { return ((size_t)z * dim + y) * dim + x; };
        for (int l = 0; l < numLods; ++l) {
            for (int bz = 0; bz < blocksAxis; ++bz) for (int by = 0; by < blocksAxis; ++by) for (int bx = 0; bx < blocksAxis; ++bx) {
                int bi = bx + blocksAxis * (by + blocksAxis * bz);
                const TTBlockData& b = blocks[(size_t)bi];
                int ar1 = ttActiveRank(b.r1, numLods, l), ar2 = ttActiveRank(b.r2, numLods, l);
                for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
                    float v = ttEvalSample(b.g1, b.g2, b.g3, B, b.r1, b.r2, ar1, ar2, x, y, z);
                    grids[(size_t)l][idx3(bx * B + x, by * B + y, bz * B + z)] = v;
                }
            }
        }
        alg.gpuWords = buildCacheRuntimeWords(12, dim, mn, mx, grids, B, blocksAxis, qb, 2u);
    } else {
        int descBase = 16, descWords = 12, poolStart = descBase + descWords * blockCount;
        std::vector<uint32_t> rt(16, 0u);
        rt[0] = 12u; rt[1] = (uint32_t)dim; rt[2] = (uint32_t)B; rt[3] = (uint32_t)blocksAxis;
        rt[4] = (uint32_t)numLods; rt[5] = 32u;
        rt[6] = fbits(mn.x); rt[7] = fbits(mn.y); rt[8] = fbits(mn.z);
        rt[9] = fbits(mx.x); rt[10] = fbits(mx.y); rt[11] = fbits(mx.z);
        rt[12] = (uint32_t)descBase; rt[13] = (uint32_t)poolStart; rt[14] = (uint32_t)descWords; rt[15] = 2u; // direct runtime marker
        rt.resize((size_t)poolStart, 0u);
        std::vector<uint32_t> rpool;
        for (int bi = 0; bi < blockCount; ++bi) {
            const TTBlockData& b = blocks[(size_t)bi];
            uint32_t coreOff = (uint32_t)poolStart + (uint32_t)rpool.size();
            size_t wb = (size_t)descBase + (size_t)bi * descWords;
            rt[wb + 0] = (uint32_t)(b.r1 & 0xFF) | ((uint32_t)(b.r2 & 0xFF) << 8);
            rt[wb + 1] = coreOff;
            rt[wb + 2] = fbits(1.0f);
            rt[wb + 3] = fbits(b.maxErr);
            rt[wb + 4] = fbits(b.rmsErr);
            for (float v : b.g1) rpool.push_back(fbits(v));
            for (float v : b.g2) rpool.push_back(fbits(v));
            for (float v : b.g3) rpool.push_back(fbits(v));
        }
        appendWords(rt, rpool);
        alg.gpuWords = std::move(rt);
    }
    alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;
    if (alg.storedFieldBytes == 0) alg.storedFieldBytes = (uint64_t)diskWords.size() * 4;
    return true;
}

bool validateTensorTrainPayload(const CompressedAsset& asset, std::string* err) {
    const auto& w = asset.alg.diskWords.empty() ? asset.alg.gpuWords : asset.alg.diskWords;
    if (w.size() < 16) { if (err) *err = "invalid tensor_train FLDD payload: truncated header"; return false; }
    if ((w[15] & 2u) != 0u) {
        // Already-prepared runtime payload: direct (bit1) or cache (bit31+bit1).
        if ((w[15] & kRuntimeCacheFlag) != 0u) {
            std::string ce; if (!validateCacheRuntimeWords(w, 12, (int)w[1], &ce)) { if (err) *err = "invalid tensor_train runtime payload: " + ce; return false; }
        }
        return true;
    }
    int dim = 0, B = 0, blocksAxis = 0, numLods = 0, qb = 0; uint32_t flags = 0;
    std::vector<TTBlockData> blocks;
    if (!decodeTensorTrainDisk(w, 12, blocks, dim, B, blocksAxis, numLods, qb, flags, err)) return false;
    (void)blocks;
    return true;
}

bool prepareTensorTrainRuntime(CompressedAsset& asset, std::string* err) {
    AlgorithmData& alg = asset.alg;
    if (!alg.diskWords.empty()) {
        return prepareTensorTrainRuntimeFromDisk(alg.diskWords, asset, err);
    }
    if (alg.gpuWords.empty()) { if (err) *err = "tensor_train asset has no payload"; return false; }
    if ((alg.gpuWords[15] & 2u) != 0u) {
        // already runtime-prepared
        alg.runtimeFieldBytes = (uint64_t)alg.gpuWords.size() * 4;
        return true;
    }
    // gpuWords currently holds the compact disk payload.
    alg.diskWords = alg.gpuWords;
    return prepareTensorTrainRuntimeFromDisk(alg.diskWords, asset, err);
}

} // namespace sdfc
