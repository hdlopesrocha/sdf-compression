#pragma once
#include "Codec.hpp"
#include <string>
#include <vector>

namespace sdfc {

// Shared bitstream / quantization helpers (used by standalone codecs and adaptive local models).
struct BitWriter {
    std::vector<uint8_t> bytes;
    uint32_t bitPos = 0;
    void writeBits(uint32_t value, int bits);
    void alignByte();
    void varU32(uint32_t v);
    void varS32(int32_t v);
};
struct BitReader {
    const uint8_t* data = nullptr;
    size_t sizeBytes = 0;
    uint32_t bitPos = 0;
    bool ok = true;
    uint32_t readBits(int bits);
    void alignByte();
    uint32_t varU32();
    int32_t varS32();
};
void appendBytesAsWords(std::vector<uint32_t>& words, const std::vector<uint8_t>& bytes);
std::vector<uint8_t> wordsToBytes(const std::vector<uint32_t>& words, size_t wordOffset = 0);
void appendWords(std::vector<uint32_t>& dst, const std::vector<uint32_t>& src);

// Block-codec disk payload helpers.
// Common layout: 16-word header | descriptors | pool.  Pool may be zlib-compressed in the
// disk words when entropy coding is requested; descriptors store pool-relative word offsets.
void finalizeDiskPayload(std::vector<uint32_t>& words, int descBase, int descWords, int poolStart,
                         const std::vector<uint32_t>& pool, bool useZlib, int& headerFlagsWord);
bool extractDiskPool(const std::vector<uint32_t>& diskWords, std::vector<uint32_t>& poolOut, std::string* err);

// Runtime cache words for evaluator types 8,9,11,12(cache): header + per-LOD packed FP16 grids.
std::vector<uint32_t> buildCacheRuntimeWords(int evaluatorType, int dim, const Vec3& mn, const Vec3& mx,
                                             const std::vector<std::vector<float>>& grids, int w2 = 0, int w3 = 0,
                                             int quantBits = 0, uint32_t extraFlags = 0);
bool validateCacheRuntimeWords(const std::vector<uint32_t>& w, int expectedType, int dim, std::string* err);

// ---------------- Predictive codec (evaluator type 8) ----------------
bool validatePredictiveConfig(const CompressionConfig& cfg, std::string* err);
bool buildPredictiveAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err);
bool validatePredictivePayload(const CompressedAsset& asset, std::string* err);
bool preparePredictiveRuntime(CompressedAsset& asset, std::string* err);

// Exposed local-block predictor helpers for adaptive codec.
int predictiveLayerBits(int quantBits, int layers, int layer);
float predictivePredict(float* grid, int B, int x, int y, int z, int predictor, int8_t wx, int8_t wy, int8_t wz, float anchor);
void fitLinearPredictorWeights(const float* samples, int B, int8_t& wx, int8_t& wy, int8_t& wz);

// ---------------- Block transform codec (evaluator type 9) ----------------
bool validateBlockTransformConfig(const CompressionConfig& cfg, std::string* err);
bool buildBlockTransformAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err);
bool validateBlockTransformPayload(const CompressedAsset& asset, std::string* err);
bool prepareBlockTransformRuntime(CompressedAsset& asset, std::string* err);

// ---------------- GPU texture / BC4 codec (evaluator type 10) ----------------
bool validateGpuTextureConfig(const CompressionConfig& cfg, std::string* err);
bool buildGpuTextureAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err);
bool validateGpuTexturePayload(const CompressedAsset& asset, std::string* err);
bool prepareGpuTextureRuntime(CompressedAsset& asset, std::string* err);
void bc4EncodeBlock(const float texels[16], int formatMode, uint8_t block[8], float& maxErrOut);
void bc4DecodeBlock(const uint8_t block[8], int formatMode, float texels[16]);

// ---------------- Lifting wavelet codec (evaluator type 11) ----------------
bool validateLiftingWaveletConfig(const CompressionConfig& cfg, std::string* err);
bool buildLiftingWaveletAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err);
bool validateLiftingWaveletPayload(const CompressedAsset& asset, std::string* err);
bool prepareLiftingWaveletRuntime(CompressedAsset& asset, std::string* err);
void liftingForward1D(std::vector<float>& v, int waveletId, bool periodic);
void liftingInverse1D(std::vector<float>& v, int waveletId, bool periodic);

// ---------------- Tensor train codec (evaluator type 12) ----------------
bool validateTensorTrainConfig(const CompressionConfig& cfg, std::string* err);
bool buildTensorTrainAlgorithm(CodecContext& ctx, CodecBuildOutput& out, std::string* err);
bool validateTensorTrainPayload(const CompressedAsset& asset, std::string* err);
bool prepareTensorTrainRuntime(CompressedAsset& asset, std::string* err);
bool ttDecompose3D(const std::vector<float>& tensor, int B, int maxRank, float rankTol,
                   std::vector<float>& g1, std::vector<float>& g2, std::vector<float>& g3, int& r1, int& r2);
float ttEvalSample(const std::vector<float>& g1, const std::vector<float>& g2, const std::vector<float>& g3,
                   int B, int r1, int r2, int activeR1, int activeR2, int i, int j, int k);

} // namespace sdfc
