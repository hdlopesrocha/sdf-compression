#include "Algorithms.hpp"
#include "Serialization.hpp"
#include "../core/Util.hpp"
#include <zlib.h>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <unordered_map>

namespace sdfc {

const char* algorithmName(CompressionAlgorithm a) {
    switch (a) {
        case CompressionAlgorithm::Hybrid: return "hybrid";
        case CompressionAlgorithm::Analytical: return "analytical";
        case CompressionAlgorithm::NoCompression: return "none";
        case CompressionAlgorithm::Uniform16: return "uniform16";
        case CompressionAlgorithm::NarrowBand: return "narrowband";
        case CompressionAlgorithm::Wavelet: return "wavelet";
        case CompressionAlgorithm::Deflate16: return "deflate16";
        case CompressionAlgorithm::Recursive: return "recursive";
        case CompressionAlgorithm::SelfOptimizing: return "self_optimizing";
        case CompressionAlgorithm::Symbol: return "symbol";
        default: return "unknown";
    }
}

const char* algorithmDescription(CompressionAlgorithm a) {
    switch (a) {
        case CompressionAlgorithm::Hybrid:
            return "Analytical primitive expression graph (LOD 0) + adaptive octree with progressive shared-vertex trilinear residuals (higher LODs)";
        case CompressionAlgorithm::Analytical:
            return "Procedural analytical SDF: shared primitive dictionary + postfix CSG expression graph, no residual storage";
        case CompressionAlgorithm::NoCompression:
            return "Uncompressed dense FP32 SDF grid (trilinear interpolation) — no-compression baseline";
        case CompressionAlgorithm::Uniform16:
            return "Dense FP16 uniform SDF grid with trilinear interpolation";
        case CompressionAlgorithm::NarrowBand:
            return "Sparse narrow-band level set: 8^3-cell bricks around the zero isosurface stored as FP16 + brick sign bits";
        case CompressionAlgorithm::Wavelet:
            return "Sparse 3D Haar/Walsh-Hadamard wavelet transform with 26-neighbour detail-cell dilation: per-level presence bitsets + popcount prefix ranks + per-level int8 quantized coefficients; progressive reconstruction LODs";
        case CompressionAlgorithm::Deflate16:
            return "Dense FP16 grid entropy-coded with zlib/deflate on disk and inflated into a GPU grid at load time";
        case CompressionAlgorithm::Recursive:
            return "Recursive parent-predicted hierarchical SDF: per-region compact local polynomial/spectral/classification approximations, children store quantized corrections relative to parent, smooth hierarchical blending, certified conservative classification and explicit empirical/certified error bounds";
        case CompressionAlgorithm::SelfOptimizing:
            return "Self-optimizing hierarchical SDF: automatic per-region mathematical function discovery (analytic primitives, composed analytical functions, linear/quadratic, local spectral, wavelet/trilinear cells, parent-predicted residuals), rate-distortion/Pareto selection, bounded global hierarchy optimization, shared/symmetry reuse, certified vs empirical bounds and GPU compact type-tagged evaluation";
        case CompressionAlgorithm::Symbol:
            return "JPEG-inspired learned SDF symbol dictionary: automatically discovers reusable normalized local SDF patterns (reconstructed 4^3 blocks and sparse 3D cosine coefficients), encodes octree regions as symbol references with signed-axis-permutation rotations/reflections, offsets, amplitude scaling and optional progressive residual layers, with local block/polynomial fallbacks and global dictionary pruning/merging/reassignment";
        default: return "";
    }
}

bool parseAlgorithm(const std::string& name, CompressionAlgorithm& out) {
    std::string n = name;
    std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    if (n == "hybrid" || n == "octree" || n == "residual") { out = CompressionAlgorithm::Hybrid; return true; }
    if (n == "analytical" || n == "primitives" || n == "csg") { out = CompressionAlgorithm::Analytical; return true; }
    if (n == "none" || n == "uncompressed" || n == "grid32" || n == "raw") { out = CompressionAlgorithm::NoCompression; return true; }
    if (n == "uniform16" || n == "grid16" || n == "fp16") { out = CompressionAlgorithm::Uniform16; return true; }
    if (n == "narrowband" || n == "narrow" || n == "nb") { out = CompressionAlgorithm::NarrowBand; return true; }
    if (n == "wavelet" || n == "haar" || n == "dwt") { out = CompressionAlgorithm::Wavelet; return true; }
    if (n == "deflate16" || n == "deflate" || n == "zlib" || n == "zlib16") { out = CompressionAlgorithm::Deflate16; return true; }
    if (n == "recursive" || n == "parent_predicted" || n == "parent-predicted" || n == "rec") { out = CompressionAlgorithm::Recursive; return true; }
    if (n == "self_optimizing" || n == "self-optimizing" || n == "selfopt" || n == "self_opt" || n == "self") { out = CompressionAlgorithm::SelfOptimizing; return true; }
    if (n == "symbol" || n == "symbols" || n == "dictionary" || n == "codebook" || n == "sym") { out = CompressionAlgorithm::Symbol; return true; }
    return false;
}

int algorithmEvaluatorType(CompressionAlgorithm a) {
    switch (a) {
        case CompressionAlgorithm::NoCompression: return 1;
        case CompressionAlgorithm::Uniform16: return 2;
        case CompressionAlgorithm::Deflate16: return 2;
        case CompressionAlgorithm::NarrowBand: return 3;
        case CompressionAlgorithm::Wavelet: return 4;
        case CompressionAlgorithm::Recursive: return 5;
        case CompressionAlgorithm::SelfOptimizing: return 6;
        case CompressionAlgorithm::Symbol: return 7;
        default: return 0;
    }
}

static void fillHeader(std::vector<uint32_t>& w, int type, int dim, const Vec3& mn, const Vec3& mx,
                       int bandBlock, int bricksAxis, int maxLevels, float rootValue, float bandWidth) {
    w.assign(kAlgHeaderWords, 0u);
    w[0] = (uint32_t)type;
    w[1] = (uint32_t)dim;
    w[2] = (uint32_t)bandBlock;
    w[3] = (uint32_t)bricksAxis;
    w[4] = (uint32_t)maxLevels;
    w[5] = floatBits(rootValue);
    w[6] = floatBits(mn.x); w[7] = floatBits(mn.y); w[8] = floatBits(mn.z);
    w[9] = floatBits(mx.x); w[10] = floatBits(mx.y); w[11] = floatBits(mx.z);
    w[12] = 0; w[13] = 0;
    w[14] = floatBits(bandWidth);
    w[15] = 0;
}

std::vector<uint32_t> defaultAlgHeaderWords() {
    std::vector<uint32_t> w(kAlgHeaderWords, 0u);
    w[0] = 0u; // expression/octree evaluator
    return w;
}

std::vector<uint32_t> packAlgWordsForAsset(const CompressedAsset& asset) {
    if (!asset.alg.gpuWords.empty()) return asset.alg.gpuWords;
    return defaultAlgHeaderWords();
}

bool zlibCompressBytes(const uint8_t* data, size_t n, std::vector<uint8_t>& out) {
    uLongf bound = compressBound((uLong)n);
    out.resize(bound);
    int r = compress2(out.data(), &bound, data, (uLong)n, Z_BEST_COMPRESSION);
    if (r != Z_OK) { out.clear(); return false; }
    out.resize(bound);
    return true;
}

bool zlibDecompressBytes(const uint8_t* data, size_t n, size_t expectedSize, std::vector<uint8_t>& out) {
    out.resize(expectedSize);
    uLongf dstLen = (uLongf)expectedSize;
    int r = uncompress(out.data(), &dstLen, data, (uLong)n);
    if (r != Z_OK || dstLen != expectedSize) { out.clear(); return false; }
    return true;
}

bool buildDenseGridAlgorithm(const std::vector<float>& grid, int dim, const Vec3& gridMin, const Vec3& gridMax,
                             CompressionAlgorithm alg, AlgorithmData& out, std::string* errOut) {
    out = AlgorithmData();
    out.algorithm = alg;
    out.gridDim = dim; out.gridMin = gridMin; out.gridMax = gridMax;
    if (dim < 2 || grid.size() != (size_t)dim * dim * dim) {
        if (errOut) *errOut = "invalid grid dimensions for dense algorithm";
        return false;
    }
    if (alg == CompressionAlgorithm::NoCompression || alg == CompressionAlgorithm::Uniform16 || alg == CompressionAlgorithm::Deflate16) {
        bool half = alg != CompressionAlgorithm::NoCompression;
        out.evaluatorType = half ? 2 : 1;
        std::vector<uint32_t> words;
        fillHeader(words, out.evaluatorType, dim, gridMin, gridMax, 0, 0, 0, 0.0f, 0.0f);
        if (!half) {
            words.reserve(kAlgHeaderWords + grid.size());
            for (float f : grid) words.push_back(floatBits(f));
            out.storedFieldBytes = words.size() * 4;
            out.zlibStored = false;
        } else {
            size_t n = grid.size();
            size_t payloadWords = (n + 1) / 2;
            std::vector<uint32_t> payload(payloadWords, 0u);
            for (size_t i = 0; i < n; ++i) {
                uint16_t h = encodeHalfBits(grid[i]);
                if ((i & 1u) == 0) payload[i >> 1] = (uint32_t)h;
                else payload[i >> 1] |= ((uint32_t)h << 16);
            }
            if (alg == CompressionAlgorithm::Deflate16) {
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(payload.data());
                size_t byteCount = payload.size() * 4;
                out.compressedBlob.clear();
                if (!zlibCompressBytes(bytes, byteCount, out.compressedBlob)) {
                    if (errOut) *errOut = "zlib compression failed";
                    return false;
                }
                out.zlibStored = true;
                out.storedFieldBytes = kAlgHeaderWords * 4 + out.compressedBlob.size();
            } else {
                out.zlibStored = false;
                for (uint32_t w : payload) words.push_back(w);
                out.storedFieldBytes = words.size() * 4;
            }
            if (out.zlibStored) {
                // gpuWords still contains the inflated payload for GPU upload
                for (uint32_t w : payload) words.push_back(w);
            }
        }
        out.runtimeFieldBytes = words.size() * 4;
        out.gpuWords = std::move(words);
        return true;
    }
    if (errOut) *errOut = "buildDenseGridAlgorithm called with non-grid algorithm";
    return false;
}

static float sampleDenseGridTrilinear(const std::vector<float>& grid, int dim, float fx, float fy, float fz) {
    int x0 = std::clamp((int)std::floor(fx), 0, dim - 2);
    int y0 = std::clamp((int)std::floor(fy), 0, dim - 2);
    int z0 = std::clamp((int)std::floor(fz), 0, dim - 2);
    float tx = std::clamp(fx - (float)x0, 0.0f, 1.0f);
    float ty = std::clamp(fy - (float)y0, 0.0f, 1.0f);
    float tz = std::clamp(fz - (float)z0, 0.0f, 1.0f);
    auto at = [&](int x, int y, int z) { return grid[((size_t)z * dim + y) * dim + x]; };
    float c00 = at(x0, y0, z0) * (1 - tx) + at(x0 + 1, y0, z0) * tx;
    float c10 = at(x0, y0 + 1, z0) * (1 - tx) + at(x0 + 1, y0 + 1, z0) * tx;
    float c01 = at(x0, y0, z0 + 1) * (1 - tx) + at(x0 + 1, y0, z0 + 1) * tx;
    float c11 = at(x0, y0 + 1, z0 + 1) * (1 - tx) + at(x0 + 1, y0 + 1, z0 + 1) * tx;
    return (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz;
}

bool buildNarrowBandAlgorithm(const std::vector<float>& grid, int dim, const Vec3& gridMin, const Vec3& gridMax,
                              float bandWidth, int brickSize, AlgorithmData& out, std::string* errOut) {
    out = AlgorithmData();
    out.algorithm = CompressionAlgorithm::NarrowBand;
    out.evaluatorType = 3;
    out.gridDim = dim; out.gridMin = gridMin; out.gridMax = gridMax;
    if (dim < 2 || grid.size() != (size_t)dim * dim * dim) {
        if (errOut) *errOut = "invalid grid dimensions for narrow-band algorithm";
        return false;
    }
    int B = std::max(2, brickSize);
    int cells = dim - 1;
    int bricksAxis = (cells + B - 1) / B;
    int totalBricks = bricksAxis * bricksAxis * bricksAxis;
    size_t lookupBase = kAlgHeaderWords;
    size_t signBase = lookupBase + totalBricks;
    size_t signWords = (totalBricks + 31) / 32;
    size_t dataBase = signBase + signWords;
    std::vector<uint32_t> lookup(totalBricks, 0u);
    std::vector<uint32_t> signs(signWords, 0u);
    std::vector<uint32_t> data;
    uint64_t keptBricks = 0;
    const int L = B + 1; // 9 samples per axis per brick
    const int L3 = L * L * L;
    for (int bz = 0; bz < bricksAxis; ++bz) {
        for (int by = 0; by < bricksAxis; ++by) {
            for (int bx = 0; bx < bricksAxis; ++bx) {
                int brickIdx = bx + bricksAxis * (by + bricksAxis * bz);
                std::vector<float> vals(L3, 0.0f);
                bool anyBelow = false, hasPos = false, hasNeg = false;
                for (int lz = 0; lz < L; ++lz) {
                    int gz = std::min(bz * B + lz, dim - 1);
                    for (int ly = 0; ly < L; ++ly) {
                        int gy = std::min(by * B + ly, dim - 1);
                        for (int lx = 0; lx < L; ++lx) {
                            int gx = std::min(bx * B + lx, dim - 1);
                            float v = grid[((size_t)gz * dim + gy) * dim + gx];
                            vals[(lz * L + ly) * L + lx] = v;
                            if (std::fabs(v) < bandWidth) anyBelow = true;
                            if (v < 0.0f) hasNeg = true; else hasPos = true;
                        }
                    }
                }
                bool keep = anyBelow || (hasPos && hasNeg);
                if (keep) {
                    size_t wordOff = dataBase + data.size();
                    lookup[brickIdx] = (uint32_t)(wordOff + 1); // 0 reserved for absent
                    size_t before = data.size();
                    data.resize(before + (size_t)kAlgBrickWords, 0u);
                    for (int k = 0; k < kAlgBrickWords; ++k) {
                        int i0 = 2 * k, i1 = 2 * k + 1;
                        float v0 = std::clamp(vals[std::min(i0, L3 - 1)], -bandWidth, bandWidth);
                        float v1 = (i1 < L3) ? std::clamp(vals[i1], -bandWidth, bandWidth) : 0.0f;
                        uint16_t h0 = encodeHalfBits(v0), h1 = encodeHalfBits(v1);
                        data[before + k] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    }
                    keptBricks++;
                } else {
                    int c = B / 2;
                    float vc = vals[(c * L + c) * L + c];
                    if (vc < 0.0f) signs[brickIdx >> 5] |= (1u << (brickIdx & 31));
                }
            }
        }
    }
    std::vector<uint32_t> words;
    fillHeader(words, out.evaluatorType, dim, gridMin, gridMax, B, bricksAxis, 0, 0.0f, bandWidth);
    words.insert(words.end(), lookup.begin(), lookup.end());
    words.insert(words.end(), signs.begin(), signs.end());
    words.insert(words.end(), data.begin(), data.end());
    // Coarse far-field distance proxy: a 32^3 FP16 grid sampled from the reference grid over the
    // same domain. Absent bricks evaluate this proxy (scaled conservatively) instead of returning
    // a constant +/-band, reducing far-field error and ray-march step counts at ~64 KB extra cost.
    int coarseDim = std::min(32, dim);
    if (coarseDim < 2) coarseDim = 0;
    if (coarseDim >= 2) {
        const int C = coarseDim;
        size_t coarseBase = words.size();
        size_t coarseSamples = (size_t)C * C * C;
        size_t coarseWords = (coarseSamples + 1) / 2;
        words.resize(coarseBase + coarseWords, 0u);
        size_t k = 0;
        for (int cz = 0; cz < C; ++cz) {
            float fz = (C > 1) ? (float)cz * (dim - 1) / (float)(C - 1) : 0.0f;
            for (int cy = 0; cy < C; ++cy) {
                float fy = (C > 1) ? (float)cy * (dim - 1) / (float)(C - 1) : 0.0f;
                for (int cx = 0; cx < C; ++cx) {
                    float fx = (C > 1) ? (float)cx * (dim - 1) / (float)(C - 1) : 0.0f;
                    float v = sampleDenseGridTrilinear(grid, dim, fx, fy, fz);
                    uint16_t h = encodeHalfBits(v);
                    if ((k & 1u) == 0) words[coarseBase + (k >> 1)] = (uint32_t)h;
                    else words[coarseBase + (k >> 1)] |= ((uint32_t)h << 16);
                    ++k;
                }
            }
        }
        words[12] = (uint32_t)C;            // coarse proxy resolution
        words[15] = (uint32_t)coarseBase;   // coarse proxy word offset
    }
    out.bandBlock = B;
    out.bandBricksAxis = bricksAxis;
    out.bandWidth = bandWidth;
    out.keptBricks = keptBricks;
    out.storedFieldBytes = words.size() * 4;
    out.runtimeFieldBytes = words.size() * 4;
    out.zlibStored = false;
    out.gpuWords = std::move(words);
    return true;
}

std::vector<int> waveletLodCutoffs(int maxLevel, int maxLods) {
    maxLods = std::clamp(maxLods, 1, std::max(1, maxLevel));
    std::vector<int> cutoffs;
    int first = maxLevel - maxLods + 1;
    if (first < 1) first = 1;
    for (int k = 0; k < maxLods; ++k) cutoffs.push_back(first + k);
    return cutoffs;
}

bool buildWaveletAlgorithm(const std::vector<float>& grid, int dim, const Vec3& gridMin, const Vec3& gridMax,
                           float threshold, int maxLods, AlgorithmData& out, std::string* errOut) {
    out = AlgorithmData();
    out.algorithm = CompressionAlgorithm::Wavelet;
    out.evaluatorType = 4;
    out.gridDim = dim; out.gridMin = gridMin; out.gridMax = gridMax;
    if (dim < 2 || (dim & (dim - 1)) != 0 || grid.size() != (size_t)dim * dim * dim) {
        if (errOut) *errOut = "wavelet algorithm requires a power-of-two cubic grid";
        return false;
    }
    int maxLevel = 0;
    while ((1 << maxLevel) < dim) maxLevel++;
    if (maxLevel < 1 || maxLevel > 8) {
        if (errOut) *errOut = "wavelet grid level out of supported range (max 8)";
        return false;
    }
    struct Level {
        std::vector<uint32_t> bits;
        std::vector<uint32_t> prefix;
        std::vector<uint8_t> coeffBytes;
        float scale = 1.0f;
        uint64_t kept = 0;
    };
    std::vector<Level> levels(maxLevel);
    std::vector<float> cur = grid;
    int side = dim;
    uint64_t totalKept = 0;
    for (int l = maxLevel; l >= 1; --l) {
        int n = side / 2; // parents per axis
        int cells = n * n * n;
        auto& lv = levels[l - 1];
        lv.bits.assign((cells + 31) / 32, 0u);
        std::vector<float> detAll((size_t)cells * 7, 0.0f);
        std::vector<float> next((size_t)n * n * n, 0.0f);
        float maxAbsAll = 0.0f;
        for (int pz = 0; pz < n; ++pz) {
            for (int py = 0; py < n; ++py) {
                for (int px = 0; px < n; ++px) {
                    int pid = px + n * (py + n * pz);
                    float v[8];
                    for (int c = 0; c < 8; ++c) {
                        int bx = c & 1, by = (c >> 1) & 1, bz = (c >> 2) & 1;
                        int x = 2 * px + bx, y = 2 * py + by, z = 2 * pz + bz;
                        v[c] = cur[((size_t)z * side + y) * side + x];
                    }
                    float mean = 0.0f;
                    for (int c = 0; c < 8; ++c) mean += v[c];
                    mean *= 0.125f;
                    next[(size_t)pid] = mean;
                    for (int m = 1; m <= 7; ++m) {
                        float s = 0.0f;
                        for (int c = 0; c < 8; ++c) {
                            int parity = __builtin_popcount((unsigned)(m & c)) & 1;
                            s += (parity ? -v[c] : v[c]);
                        }
                        float cm = s * 0.125f;
                        detAll[(size_t)pid * 7 + (m - 1)] = cm;
                        maxAbsAll = std::max(maxAbsAll, std::fabs(cm));
                    }
                }
            }
        }
        float scale = maxAbsAll > 1e-8f ? maxAbsAll : 1.0f;
        lv.scale = scale;
        float invScale = 127.0f / scale;
        // Significant cells (largest detail above threshold) plus one 26-neighbour dilation pass.
        // Dilation keeps the neighbouring cells' details so thresholding does not create sharp
        // gradient jumps at cell boundaries (fixes wavelet normal/crack artifacts at modest cost).
        std::vector<uint8_t> keep(cells, 0);
        for (int pid = 0; pid < cells; ++pid) {
            const float* d = &detAll[(size_t)pid * 7];
            float maxAbs = 0.0f;
            for (int m = 0; m < 7; ++m) maxAbs = std::max(maxAbs, std::fabs(d[m]));
            if (maxAbs > threshold) keep[pid] = 1;
        }
        std::vector<uint8_t> dilated = keep;
        for (int pz = 0; pz < n; ++pz) {
            for (int py = 0; py < n; ++py) {
                for (int px = 0; px < n; ++px) {
                    int pid = px + n * (py + n * pz);
                    if (!keep[pid]) continue;
                    for (int dz = -1; dz <= 1; ++dz) {
                        int nz = pz + dz; if (nz < 0 || nz >= n) continue;
                        for (int dy = -1; dy <= 1; ++dy) {
                            int ny = py + dy; if (ny < 0 || ny >= n) continue;
                            for (int dx = -1; dx <= 1; ++dx) {
                                int nx = px + dx; if (nx < 0 || nx >= n) continue;
                                dilated[nx + n * (ny + n * nz)] = 1;
                            }
                        }
                    }
                }
            }
        }
        for (int pid = 0; pid < cells; ++pid) {
            if (!dilated[pid]) continue;
            const float* d = &detAll[(size_t)pid * 7];
            lv.bits[pid >> 5] |= (1u << (pid & 31));
            for (int m = 0; m < 7; ++m) {
                int q = (int)std::lround(std::clamp(d[m] * invScale, -127.0f, 127.0f));
                lv.coeffBytes.push_back((uint8_t)(int8_t)q);
            }
            lv.kept++;
            totalKept++;
        }
        cur.swap(next);
        side = n;
    }
    float rootValue = cur.empty() ? 0.0f : cur[0];
    for (int l = 0; l < maxLevel; ++l) {
        auto& lv = levels[l];
        lv.prefix.resize(lv.bits.size(), 0u);
        uint32_t running = 0;
        for (size_t w = 0; w < lv.bits.size(); ++w) {
            lv.prefix[w] = running;
            running += (uint32_t)__builtin_popcount(lv.bits[w]);
        }
    }
    std::vector<uint32_t> words;
    fillHeader(words, out.evaluatorType, dim, gridMin, gridMax, 0, 0, maxLevel, rootValue, 0.0f);
    words.resize(kAlgHeaderWords + kAlgWaveletTableWords, 0u);
    for (int l = 1; l <= maxLevel; ++l) {
        auto& lv = levels[l - 1];
        size_t bitOff = words.size();
        words.insert(words.end(), lv.bits.begin(), lv.bits.end());
        size_t prefOff = words.size();
        words.insert(words.end(), lv.prefix.begin(), lv.prefix.end());
        size_t coeffByteBase = words.size() * 4;
        size_t byteCount = lv.coeffBytes.size();
        size_t wordCount = (byteCount + 3) / 4;
        size_t baseWord = words.size();
        words.resize(baseWord + wordCount, 0u);
        for (size_t i = 0; i < byteCount; ++i) {
            words[baseWord + (i >> 2)] |= ((uint32_t)lv.coeffBytes[i] << ((i & 3) * 8));
        }
        size_t tableBase = kAlgWaveletTableBase + (size_t)(l - 1) * 4;
        words[tableBase + 0] = (uint32_t)bitOff;
        words[tableBase + 1] = (uint32_t)prefOff;
        words[tableBase + 2] = (uint32_t)coeffByteBase;
        words[tableBase + 3] = floatBits(lv.scale);
    }
    // Two zero guard words allow the vectorized coefficient decoder (which fetches up to
    // three 32-bit words from an arbitrary byte offset) to read past the final coefficient.
    words.resize(words.size() + 2, 0u);
    out.waveletLevels = maxLevel;
    out.waveletThreshold = threshold;
    out.keptDetailCells = totalKept;
    out.storedFieldBytes = words.size() * 4;
    out.runtimeFieldBytes = words.size() * 4;
    out.zlibStored = false;
    out.gpuWords = std::move(words);
    return true;
}

bool extractGridFromAsset(const CompressedAsset& asset, std::vector<float>& gridOut, int& dimOut) {
    gridOut.clear(); dimOut = 0;
    const auto& w = asset.alg.gpuWords;
    if (w.size() < (size_t)kAlgHeaderWords) return false;
    if (w[0] != 1u) return false; // only uncompressed FP32 grid
    int dim = (int)w[1];
    size_t n = (size_t)dim * dim * dim;
    if (dim < 2 || w.size() < kAlgHeaderWords + n) return false;
    gridOut.resize(n);
    for (size_t i = 0; i < n; ++i) gridOut[i] = bitsFloat(w[kAlgHeaderWords + i]);
    dimOut = dim;
    return true;
}

} // namespace sdfc
