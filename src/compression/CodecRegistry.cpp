#include "Codec.hpp"
#include "Algorithms.hpp"
#include "BlockCodecs.hpp"
#include "AdaptiveBuilder.hpp"
#include "NeuralEvolutionaryBuilder.hpp"
#include "XdfBuilder.hpp"
#include "../core/Util.hpp"
#include <algorithm>
#include <cctype>

namespace sdfc {

float CodecContext::sampleGrid(const Vec3& p) const {
    if (!grid || dim < 2) return 0.0f;
    Vec3 rel = vmin(vmax((p - gridMin) * Vec3{1.0f / std::max(gridMax.x - gridMin.x, 1e-6f),
                                               1.0f / std::max(gridMax.y - gridMin.y, 1e-6f),
                                               1.0f / std::max(gridMax.z - gridMin.z, 1e-6f)}, Vec3{0,0,0}), Vec3{1,1,1});
    Vec3 fc = rel * (float)(dim - 1);
    int x0 = std::clamp((int)std::floor(fc.x), 0, dim - 2);
    int y0 = std::clamp((int)std::floor(fc.y), 0, dim - 2);
    int z0 = std::clamp((int)std::floor(fc.z), 0, dim - 2);
    float tx = std::clamp(fc.x - x0, 0.0f, 1.0f), ty = std::clamp(fc.y - y0, 0.0f, 1.0f), tz = std::clamp(fc.z - z0, 0.0f, 1.0f);
    auto at = [&](int x, int y, int z) { return (*grid)[((size_t)z * dim + y) * dim + x]; };
    float c00 = at(x0,y0,z0) * (1-tx) + at(x0+1,y0,z0) * tx;
    float c10 = at(x0,y0+1,z0) * (1-tx) + at(x0+1,y0+1,z0) * tx;
    float c01 = at(x0,y0,z0+1) * (1-tx) + at(x0+1,y0,z0+1) * tx;
    float c11 = at(x0,y0+1,z0+1) * (1-tx) + at(x0+1,y0+1,z0+1) * tx;
    return (c00*(1-ty) + c10*ty)*(1-tz) + (c01*(1-ty) + c11*ty)*tz;
}

float CodecContext::sampleGridAt(int x, int y, int z) const {
    if (!grid || dim < 2) return 0.0f;
    x = std::clamp(x, 0, dim - 1); y = std::clamp(y, 0, dim - 1); z = std::clamp(z, 0, dim - 1);
    return (*grid)[((size_t)z * dim + y) * dim + x];
}

namespace {

// Adapter that exposes each new codec's builder through ICodec.
class NewCodecAdapter : public ICodec {
public:
    explicit NewCodecAdapter(CompressionAlgorithm a) : a_(a) {}
    CompressionAlgorithm id() const override { return a_; }
    const char* name() const override { return codecName(a_); }
    const char* description() const override { return codecDescription(a_); }
    CodecCapabilities capabilities() const override {
        CodecCapabilities c;
        c.evaluatorType = codecEvaluatorType(a_);
        c.progressiveLods = isProgressiveGridEvaluator(c.evaluatorType) || a_ == CompressionAlgorithm::Xdf;
        c.usesRuntimeCache = isCachedRuntimeEvaluator(c.evaluatorType);
        c.directGpuDecode = c.evaluatorType == 10 || c.evaluatorType == 7 || a_ == CompressionAlgorithm::Adaptive;
        c.requiresExpression = a_ == CompressionAlgorithm::Adaptive;
        c.supportsEntropyCoding = a_ == CompressionAlgorithm::Predictive || a_ == CompressionAlgorithm::BlockTransform ||
                                  a_ == CompressionAlgorithm::LiftingWavelet || a_ == CompressionAlgorithm::TensorTrain ||
                                  a_ == CompressionAlgorithm::Adaptive;
        c.supportsAdaptiveMix = a_ == CompressionAlgorithm::Adaptive;
        c.directGpuDecode = c.directGpuDecode || a_ == CompressionAlgorithm::NeuralEvolutionary || a_ == CompressionAlgorithm::NeuralLodMimic || a_ == CompressionAlgorithm::NeuralLodMimicNormal || a_ == CompressionAlgorithm::NeuralLodMimicLipschitz || a_ == CompressionAlgorithm::NeuralLodMimicLipschitzInterp || a_ == CompressionAlgorithm::NeuralEvolutionaryLodMimic || a_ == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic || a_ == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic;
        c.supportsEntropyCoding = c.supportsEntropyCoding || a_ == CompressionAlgorithm::NeuralEvolutionary || a_ == CompressionAlgorithm::NeuralLodMimic || a_ == CompressionAlgorithm::NeuralLodMimicNormal || a_ == CompressionAlgorithm::NeuralLodMimicLipschitz || a_ == CompressionAlgorithm::NeuralLodMimicLipschitzInterp || a_ == CompressionAlgorithm::NeuralEvolutionaryLodMimic || a_ == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic || a_ == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic;
        c.requiresExpression = c.requiresExpression || a_ == CompressionAlgorithm::NeuralEvolutionary || a_ == CompressionAlgorithm::NeuralLodMimic || a_ == CompressionAlgorithm::NeuralLodMimicNormal || a_ == CompressionAlgorithm::NeuralLodMimicLipschitz || a_ == CompressionAlgorithm::NeuralLodMimicLipschitzInterp || a_ == CompressionAlgorithm::NeuralEvolutionaryLodMimic || a_ == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic || a_ == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic;
        if (a_ == CompressionAlgorithm::Adaptive || a_ == CompressionAlgorithm::Xdf || a_ == CompressionAlgorithm::NeuralEvolutionary || a_ == CompressionAlgorithm::NeuralLodMimic || a_ == CompressionAlgorithm::NeuralLodMimicNormal || a_ == CompressionAlgorithm::NeuralLodMimicLipschitz || a_ == CompressionAlgorithm::NeuralLodMimicLipschitzInterp || a_ == CompressionAlgorithm::NeuralEvolutionaryLodMimic || a_ == CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic || a_ == CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic) c.boundClass = "lipschitz+covering";
        else if (a_ == CompressionAlgorithm::Predictive || a_ == CompressionAlgorithm::BlockTransform ||
                 a_ == CompressionAlgorithm::GpuTexture || a_ == CompressionAlgorithm::LiftingWavelet ||
                 a_ == CompressionAlgorithm::TensorTrain) c.boundClass = "empirical";
        return c;
    }
    bool validateConfig(const CompressionConfig& cfg, std::string* err) const override {
        switch (a_) {
            case CompressionAlgorithm::Predictive: return validatePredictiveConfig(cfg, err);
            case CompressionAlgorithm::BlockTransform: return validateBlockTransformConfig(cfg, err);
            case CompressionAlgorithm::GpuTexture: return validateGpuTextureConfig(cfg, err);
            case CompressionAlgorithm::LiftingWavelet: return validateLiftingWaveletConfig(cfg, err);
            case CompressionAlgorithm::TensorTrain: return validateTensorTrainConfig(cfg, err);
            case CompressionAlgorithm::Adaptive: return validateAdaptiveConfig(cfg, err);
            case CompressionAlgorithm::Xdf: return validateXdfConfig(cfg, err);
            case CompressionAlgorithm::NeuralEvolutionary:
            case CompressionAlgorithm::NeuralLodMimic:
            case CompressionAlgorithm::NeuralLodMimicNormal:
            case CompressionAlgorithm::NeuralLodMimicLipschitz:
            case CompressionAlgorithm::NeuralLodMimicLipschitzInterp:
            case CompressionAlgorithm::NeuralEvolutionaryLodMimic: return validateNeuralEvolutionaryConfig(cfg, err);
            case CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic:
            case CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic: return validateNeuralEvolutionaryConfig(cfg, err);
            default: return true;
        }
    }
    bool compress(CodecContext& ctx, CodecBuildOutput& out, std::string* err) override {
        switch (a_) {
            case CompressionAlgorithm::Predictive: return buildPredictiveAlgorithm(ctx, out, err);
            case CompressionAlgorithm::BlockTransform: return buildBlockTransformAlgorithm(ctx, out, err);
            case CompressionAlgorithm::GpuTexture: return buildGpuTextureAlgorithm(ctx, out, err);
            case CompressionAlgorithm::LiftingWavelet: return buildLiftingWaveletAlgorithm(ctx, out, err);
            case CompressionAlgorithm::TensorTrain: return buildTensorTrainAlgorithm(ctx, out, err);
            case CompressionAlgorithm::Adaptive: return buildAdaptiveAlgorithm(ctx, out, err);
            case CompressionAlgorithm::Xdf: return buildXdfAlgorithm(ctx, out, err);
            case CompressionAlgorithm::NeuralEvolutionary:
            case CompressionAlgorithm::NeuralLodMimic:
            case CompressionAlgorithm::NeuralLodMimicNormal:
            case CompressionAlgorithm::NeuralLodMimicLipschitz:
            case CompressionAlgorithm::NeuralLodMimicLipschitzInterp:
            case CompressionAlgorithm::NeuralEvolutionaryLodMimic: return buildNeuralEvolutionaryAlgorithm(ctx, out, err);
            case CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic:
            case CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic: return buildNeuralEvolutionaryAlgorithm(ctx, out, err);
            default: if (err) *err = "not a new codec"; return false;
        }
    }
    bool validateDiskPayload(const CompressedAsset& asset, std::string* err) const override {
        switch (a_) {
            case CompressionAlgorithm::Predictive: return validatePredictivePayload(asset, err);
            case CompressionAlgorithm::BlockTransform: return validateBlockTransformPayload(asset, err);
            case CompressionAlgorithm::GpuTexture: return validateGpuTexturePayload(asset, err);
            case CompressionAlgorithm::LiftingWavelet: return validateLiftingWaveletPayload(asset, err);
            case CompressionAlgorithm::TensorTrain: return validateTensorTrainPayload(asset, err);
            case CompressionAlgorithm::Adaptive: return validateAdaptivePayload(asset, err);
            case CompressionAlgorithm::Xdf: return validateXdfPayload(asset, err);
            case CompressionAlgorithm::NeuralEvolutionary:
            case CompressionAlgorithm::NeuralLodMimic:
            case CompressionAlgorithm::NeuralLodMimicNormal:
            case CompressionAlgorithm::NeuralLodMimicLipschitz:
            case CompressionAlgorithm::NeuralLodMimicLipschitzInterp:
            case CompressionAlgorithm::NeuralEvolutionaryLodMimic: return validateNeuralEvolutionaryPayload(asset, err);
            case CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic:
            case CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic: return validateNeuralEvolutionaryPayload(asset, err);
            default: return true;
        }
    }
    bool prepareRuntime(CompressedAsset& asset, std::string* err) const override {
        switch (a_) {
            case CompressionAlgorithm::Predictive: return preparePredictiveRuntime(asset, err);
            case CompressionAlgorithm::BlockTransform: return prepareBlockTransformRuntime(asset, err);
            case CompressionAlgorithm::GpuTexture: return prepareGpuTextureRuntime(asset, err);
            case CompressionAlgorithm::LiftingWavelet: return prepareLiftingWaveletRuntime(asset, err);
            case CompressionAlgorithm::TensorTrain: return prepareTensorTrainRuntime(asset, err);
            case CompressionAlgorithm::Adaptive: return prepareAdaptiveRuntime(asset, err);
            case CompressionAlgorithm::Xdf: return prepareXdfRuntime(asset, err);
            case CompressionAlgorithm::NeuralEvolutionary:
            case CompressionAlgorithm::NeuralLodMimic:
            case CompressionAlgorithm::NeuralLodMimicNormal:
            case CompressionAlgorithm::NeuralLodMimicLipschitz:
            case CompressionAlgorithm::NeuralLodMimicLipschitzInterp:
            case CompressionAlgorithm::NeuralEvolutionaryLodMimic: return prepareNeuralEvolutionaryRuntime(asset, err);
            case CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic:
            case CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic: return prepareNeuralEvolutionaryRuntime(asset, err);
            default: return true;
        }
    }
private:
    CompressionAlgorithm a_;
};

std::vector<CodecInfo> buildRegistry() {
    std::vector<CodecInfo> v;
    auto addLegacy = [&](CompressionAlgorithm a, int type, bool progressive, const char* bound) {
        CodecInfo c;
        c.algorithm = a; c.id = (int)a; c.name = codecName(a); c.description = codecDescription(a);
        c.evaluatorType = type; c.legacy = true; c.progressiveLods = progressive; c.boundClass = bound;
        v.push_back(std::move(c));
    };
    auto addNew = [&](CompressionAlgorithm a, int type, bool progressive, bool cache, const char* bound) {
        CodecInfo c;
        c.algorithm = a; c.id = (int)a; c.name = codecName(a); c.description = codecDescription(a);
        c.evaluatorType = type; c.newCodec = true; c.adaptive = (a == CompressionAlgorithm::Adaptive);
        c.progressiveLods = progressive; c.usesRuntimeCache = cache; c.boundClass = bound;
        c.factory = [a]() -> ICodec* { return new NewCodecAdapter(a); };
        v.push_back(std::move(c));
    };
    addLegacy(CompressionAlgorithm::Hybrid, 0, true, "empirical");
    addLegacy(CompressionAlgorithm::Analytical, 0, false, "empirical");
    addLegacy(CompressionAlgorithm::NoCompression, 1, false, "empirical");
    addLegacy(CompressionAlgorithm::Uniform16, 2, false, "empirical");
    addLegacy(CompressionAlgorithm::NarrowBand, 3, false, "empirical");
    addLegacy(CompressionAlgorithm::Wavelet, 4, true, "empirical");
    addLegacy(CompressionAlgorithm::Deflate16, 2, false, "empirical");
    addLegacy(CompressionAlgorithm::Recursive, 5, true, "lipschitz+covering");
    addLegacy(CompressionAlgorithm::SelfOptimizing, 6, true, "lipschitz+covering");
    addLegacy(CompressionAlgorithm::Symbol, 7, true, "lipschitz+covering");
    addNew(CompressionAlgorithm::Predictive, 8, true, true, "empirical");
    addNew(CompressionAlgorithm::BlockTransform, 9, true, true, "empirical");
    addNew(CompressionAlgorithm::GpuTexture, 10, false, false, "empirical");
    addNew(CompressionAlgorithm::LiftingWavelet, 11, true, true, "empirical");
    addNew(CompressionAlgorithm::TensorTrain, 12, true, false, "empirical");
    addNew(CompressionAlgorithm::Adaptive, 13, true, true, "lipschitz+covering");
    addNew(CompressionAlgorithm::NeuralEvolutionary, 14, true, false, "lipschitz+covering");
    addNew(CompressionAlgorithm::Xdf, 15, true, false, "lipschitz+covering");
    addNew(CompressionAlgorithm::NeuralLodMimic, 14, true, false, "lipschitz+covering");
    addNew(CompressionAlgorithm::NeuralLodMimicNormal, 14, true, false, "lipschitz+covering");
    addNew(CompressionAlgorithm::NeuralLodMimicLipschitz, 14, true, false, "lipschitz+covering");
    addNew(CompressionAlgorithm::NeuralLodMimicLipschitzInterp, 14, true, false, "lipschitz+covering");
    addNew(CompressionAlgorithm::NeuralEvolutionaryLodMimic, 14, true, false, "lipschitz+covering");
    addNew(CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic, 14, true, false, "lipschitz+covering");
    addNew(CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic, 14, true, false, "lipschitz+covering");
    return v;
}

} // namespace

const char* codecRegistryVersion() { return "multi-codec-2"; }

const std::vector<CodecInfo>& codecRegistry() {
    static std::vector<CodecInfo> reg = buildRegistry();
    return reg;
}

const CodecInfo* findCodecInfo(CompressionAlgorithm a) {
    for (const auto& e : codecRegistry()) if (e.algorithm == a) return &e;
    return nullptr;
}

static std::string normCodecName(const std::string& in) {
    std::string n; n.reserve(in.size());
    for (char c : in) {
        if (c == '-' || c == ' ' || c == '/') n.push_back('_');
        else n.push_back((char)std::tolower((unsigned char)c));
    }
    return n;
}

bool parseCodecName(const std::string& name, CompressionAlgorithm& out) {
    std::string n = normCodecName(name);
    if (n == "hybrid" || n == "octree" || n == "residual") { out = CompressionAlgorithm::Hybrid; return true; }
    if (n == "analytical" || n == "primitives" || n == "csg") { out = CompressionAlgorithm::Analytical; return true; }
    if (n == "none" || n == "uncompressed" || n == "grid32" || n == "raw") { out = CompressionAlgorithm::NoCompression; return true; }
    if (n == "uniform16" || n == "grid16" || n == "fp16") { out = CompressionAlgorithm::Uniform16; return true; }
    if (n == "narrowband" || n == "narrow" || n == "nb") { out = CompressionAlgorithm::NarrowBand; return true; }
    if (n == "wavelet" || n == "dwt") { out = CompressionAlgorithm::Wavelet; return true; }
    if (n == "deflate16" || n == "deflate" || n == "zlib" || n == "zlib16") { out = CompressionAlgorithm::Deflate16; return true; }
    if (n == "recursive" || n == "parent_predicted" || n == "parent-predicted" || n == "rec") { out = CompressionAlgorithm::Recursive; return true; }
    if (n == "self_optimizing" || n == "self-optimizing" || n == "selfopt" || n == "self_opt" || n == "self") { out = CompressionAlgorithm::SelfOptimizing; return true; }
    if (n == "symbol" || n == "symbols" || n == "dictionary" || n == "codebook" || n == "sym" || n == "symbol_dictionary") { out = CompressionAlgorithm::Symbol; return true; }
    if (n == "predictive" || n == "predict" || n == "pred" || n == "predictor") { out = CompressionAlgorithm::Predictive; return true; }
    if (n == "block_transform" || n == "blocktransform" || n == "block" || n == "transform" || n == "dct") { out = CompressionAlgorithm::BlockTransform; return true; }
    if (n == "gpu_texture" || n == "gputexture" || n == "texture" || n == "bc4" || n == "gpu") { out = CompressionAlgorithm::GpuTexture; return true; }
    if (n == "lifting_wavelet" || n == "liftingwavelet" || n == "lifting" || n == "cdf53" || n == "cdf97") { out = CompressionAlgorithm::LiftingWavelet; return true; }
    if (n == "tensor_train" || n == "tensortrain" || n == "tensor" || n == "tt" || n == "lowrank") { out = CompressionAlgorithm::TensorTrain; return true; }
    if (n == "adaptive" || n == "multi_codec" || n == "multicodec" || n == "auto_multi") { out = CompressionAlgorithm::Adaptive; return true; }
    if (n == "neural_lod_mimic" || n == "neurallodmimic" || n == "neural_lod" || n == "lod_mimic" || n == "lod_mimicry" || n == "neural_mimic" || n == "neural_lod_distill" || n == "nlm") { out = CompressionAlgorithm::NeuralLodMimic; return true; }
    if (n == "neural_lod_mimic_normal" || n == "neurallodmimicnormal" || n == "neural_lod_normal" || n == "lod_mimic_normal" || n == "neural_mimic_normal" || n == "neural_lod_distill_normal" || n == "nlm_normal" || n == "nmn") { out = CompressionAlgorithm::NeuralLodMimicNormal; return true; }
    if (n == "neural_lod_mimic_lipschitz" || n == "neurallodmimiclipschitz" || n == "neural_lod_lipschitz" || n == "lod_mimic_lipschitz" || n == "neural_mimic_lipschitz" || n == "neural_lod_distill_lipschitz" || n == "nlm_lipschitz" || n == "nlml") { out = CompressionAlgorithm::NeuralLodMimicLipschitz; return true; }
    if (n == "neural_lod_mimic_lipschitz_interp" || n == "neurallodmimiclipschitzinterp" || n == "neural_lod_lipschitz_interp" || n == "lod_mimic_lipschitz_interp" || n == "neural_mimic_lipschitz_interp" || n == "neural_lod_distill_lipschitz_interp" || n == "nlm_lipschitz_interp" || n == "nlml_interp" || n == "nlmli" || n == "neural_lod_mimic_interp" || n == "lod_mimic_interp") { out = CompressionAlgorithm::NeuralLodMimicLipschitzInterp; return true; }
    if (n == "neural_evolutionary_lod_mimic" || n == "neuralevolutionarylodmimic" || n == "neural_evolutionary_nlm" || n == "evolved_lod_mimic" || n == "evolved_nlm" || n == "nevo_lod_mimic" || n == "nevo_nlm" || n == "nelm") { out = CompressionAlgorithm::NeuralEvolutionaryLodMimic; return true; }
    if (n == "neural_evolutionary_mixed_lod_mimic" || n == "neuralevolutionarymixedlodmimic" || n == "neural_evolutionary_mixed_nlm" || n == "evolved_mixed_lod_mimic" || n == "evolved_mixed_nlm" || n == "nevo_mixed_lod_mimic" || n == "nevo_mixed_nlm" || n == "mixed_shape_nlm" || n == "mixed_nlm" || n == "nevo_mixed_shapes" || n == "nemm") { out = CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic; return true; }
    if (n == "neural_evolutionary_skeleton_lod_mimic" || n == "neuralevolutionaryskeletonlodmimic" || n == "neural_evolutionary_skeleton_nlm" || n == "evolved_skeleton_lod_mimic" || n == "evolved_skeleton_nlm" || n == "nevo_skeleton_lod_mimic" || n == "nevo_skeleton_nlm" || n == "skeleton_shape_nlm" || n == "rabbit_skeleton_nlm" || n == "skeleton_nlm" || n == "nesm" || n == "nevo_skeleton") { out = CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic; return true; }
    if (n == "neural_evolutionary" || n == "neuralevolutionary" || n == "neural_evolution" || n == "neural" || n == "neuroevolution" || n == "evoneural" || n == "neural_evo" || n == "ehsc" || n == "evolved_hierarchical" || n == "evolved_hierarchical_sdf" || n == "evolved") { out = CompressionAlgorithm::NeuralEvolutionary; return true; }
    if (n == "xdf" || n == "execution_aware_predictive" || n == "execution_aware" || n == "paged_xdf") { out = CompressionAlgorithm::Xdf; return true; }
    return false;
}

const char* codecName(CompressionAlgorithm a) {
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
        case CompressionAlgorithm::Predictive: return "predictive";
        case CompressionAlgorithm::BlockTransform: return "block_transform";
        case CompressionAlgorithm::GpuTexture: return "gpu_texture";
        case CompressionAlgorithm::LiftingWavelet: return "lifting_wavelet";
        case CompressionAlgorithm::TensorTrain: return "tensor_train";
        case CompressionAlgorithm::Adaptive: return "adaptive";
        case CompressionAlgorithm::NeuralEvolutionary: return "neural_evolutionary";
        case CompressionAlgorithm::NeuralLodMimic: return "neural_lod_mimic";
        case CompressionAlgorithm::NeuralLodMimicNormal: return "neural_lod_mimic_normal";
        case CompressionAlgorithm::NeuralLodMimicLipschitz: return "neural_lod_mimic_lipschitz";
        case CompressionAlgorithm::NeuralLodMimicLipschitzInterp: return "neural_lod_mimic_lipschitz_interp";
        case CompressionAlgorithm::NeuralEvolutionaryLodMimic: return "neural_evolutionary_lod_mimic";
        case CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic: return "neural_evolutionary_mixed_lod_mimic";
        case CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic: return "neural_evolutionary_skeleton_lod_mimic";
        case CompressionAlgorithm::Xdf: return "xdf";
        default: return "unknown";
    }
}

const char* codecDescription(CompressionAlgorithm a) {
    switch (a) {
        case CompressionAlgorithm::Hybrid: return "Analytical primitive expression graph (LOD 0) + adaptive octree with progressive shared-vertex trilinear residuals (higher LODs)";
        case CompressionAlgorithm::Analytical: return "Procedural analytical SDF: shared primitive dictionary + postfix CSG expression graph, no residual storage";
        case CompressionAlgorithm::NoCompression: return "Uncompressed dense FP32 SDF grid (trilinear interpolation) - no-compression baseline";
        case CompressionAlgorithm::Uniform16: return "Dense FP16 uniform SDF grid with trilinear interpolation";
        case CompressionAlgorithm::NarrowBand: return "Sparse narrow-band level set: 8^3-cell bricks around the zero isosurface stored as FP16 + brick sign bits";
        case CompressionAlgorithm::Wavelet: return "Sparse 3D Haar/Walsh-Hadamard wavelet transform with 26-neighbour detail-cell dilation: per-level presence bitsets + popcount prefix ranks + per-level int8 quantized coefficients; progressive reconstruction LODs";
        case CompressionAlgorithm::Deflate16: return "Dense FP16 grid entropy-coded with zlib/deflate on disk and inflated into a GPU grid at load time";
        case CompressionAlgorithm::Recursive: return "Recursive parent-predicted hierarchical SDF: per-region compact local polynomial/spectral/classification approximations, children store quantized corrections relative to parent, smooth hierarchical blending, certified conservative classification and explicit empirical/certified error bounds";
        case CompressionAlgorithm::SelfOptimizing: return "Self-optimizing hierarchical SDF: automatic per-region mathematical function discovery (analytic primitives, composed analytical functions, linear/quadratic, local spectral, wavelet/trilinear cells, parent-predicted residuals), rate-distortion/Pareto selection, bounded global hierarchy optimization, shared/symmetry reuse, certified vs empirical bounds and GPU compact type-tagged evaluation";
        case CompressionAlgorithm::Symbol: return "JPEG-inspired learned SDF symbol dictionary: automatically discovers reusable normalized local SDF patterns (reconstructed 4^3 blocks and sparse 3D cosine coefficients), encodes octree regions as symbol references with signed-axis-permutation rotations/reflections, offsets, amplitude scaling and optional progressive residual layers, with local block/polynomial fallbacks and global dictionary pruning/merging/reassignment";
        case CompressionAlgorithm::Predictive: return "Vector transform predictor codec for spatially correlated SDF fields: independently decodable blocks with first-order, fitted linear, gradient, second-order and adaptive causal predictors, signed per-block adaptive quantization/bias, variable 8/10/12/16/24-bit packing, zero-run sparse residuals, optional zlib and progressive residual layers; GPU runtime uses decoded per-LOD FP16 cache";
        case CompressionAlgorithm::BlockTransform: return "Block-adaptive 3D transform codec: per-block JPEG-style 3D DCT, normalized Haar or lifting transform with configurable quantization matrix, surface-aware coefficient selection, sparse index/value coding and progressive coefficient layers; GPU runtime uses per-LOD reconstructed cache";
        case CompressionAlgorithm::GpuTexture: return "Hardware-style BC4 (BC4_SNORM / BC4_UNORM with affine range mapping) 4x4 slice block compression with exact shader-side BC4 decoding, device format capability query, per-asset scale/offset and error validation; direct buffer-backed GPU evaluator";
        case CompressionAlgorithm::LiftingWavelet: return "Multilevel separable CDF 5/3 or CDF 9/7 lifting wavelet blocks with symmetric/periodic boundary handling, surface-aware sparse coefficient selection, adaptive scale thresholds, quantization and progressive layers; GPU runtime uses per-LOD reconstructed cache";
        case CompressionAlgorithm::TensorTrain: return "Low-rank tensor-train SDF codec: per-block TT-SVD with adaptive ranks, quantized tensor cores, rank-refinement progressive LODs and selectable direct GPU tensor contraction or per-LOD cache runtime";
        case CompressionAlgorithm::Adaptive: return "Adaptive 2.0 multi-codec hierarchical SDF: hardware-calibrated GPU cost model, measurable regional feature descriptors and bounded diverse portfolio over analytical, hybrid residual, parent-predicted recursive/XDF-style cell, predictive, block-transform, BC4 texture, lifting-wavelet, shared symbol-dictionary, tensor-train or fallback models; complete 10-objective local/root Pareto records, deterministic bounded-beam global hierarchical optimization, homogeneous 256-word execution pages, dictionary pruning/lookup locality, LOD-aware schedules, gradient/blending/topology/quantization safety and legacy FLDD type-13 v1 compatibility";
        case CompressionAlgorithm::NeuralEvolutionary: return "Neural-guided evolutionary hierarchical analytical SDF: evolved spatial octree regions store bounded postfix expression trees over analytical primitives, CSG/smooth operators, reusable shape-dictionary references and local polynomial residuals; intersection of neural proposal training, NSGA-II structural evolution, adaptive error-driven refinement and progressive LOD, exported as compact executable FLDD without runtime neural inference";
        case CompressionAlgorithm::NeuralLodMimic: return "Neural LOD mimic: per-octree-LOD neural students are trained to mimic the original reference SDF and minimize weighted SDF error; their disagreement guides adaptive octree refinement and local quadratic residuals are distilled at every LOD into compact executable FLDD type-14 analytical hierarchies (no runtime neural inference)";
        case CompressionAlgorithm::NeuralLodMimicNormal: return "Neural LOD mimic + normal: per-octree-LOD neural students jointly minimize weighted original-SDF error and surface normal-vector error through an auxiliary normal head; student disagreement guides adaptive octree refinement and leaf local quadratic residuals are distilled/refined with normal-vector constraints into compact executable FLDD type-14 analytical hierarchies (no runtime neural inference)";
        case CompressionAlgorithm::NeuralLodMimicLipschitz: return "Neural LOD mimic + normal + Lipschitz: per-octree-LOD normal-aware neural students also minimize analytic 1-Lipschitz/eikonal input-gradient penalties; the LOD-0 primitive root is projected to conservative 1-Lipschitz ellipsoid bounds and internal/leaf quadratic residuals are refit with value + normal-gradient + 1-Lipschitz hinge constraints on dense surface/near/lattice probes, with linear octree blending, damped residuals and a conservative audited descriptor Lipschitz bound for safe sphere tracing (no runtime neural inference)";
        case CompressionAlgorithm::NeuralEvolutionaryLodMimic: return "Neural evolutionary + NLM (all NLM techniques): warm-starts the evolved hierarchical analytical SDF, distills an NLM multi-ellipsoid LOD-0 root while retaining the evolved octree, and applies normal-aware per-octree-LOD neural students with 1-Lipschitz/eikonal constraints and coupled adjacent-LOD interpolation fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 octree blending, multi-pass endpoint/interpolation Lipschitz-hinge residual refits on dense surface/near/lattice probes, and an audited conservative descriptor Lipschitz bound covering endpoints and interpolated fields (no runtime neural inference)";
        case CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic: return "Neural evolutionary + mixed-shape NLM (all NLM techniques): warm-starts the evolved hierarchical analytical SDF, fits a mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with optimized non-uniform scale and quaternion rotations to capture sharp features, retains and refits the evolved octree, and applies normal-aware per-octree-LOD neural students with 1-Lipschitz/eikonal constraints and coupled adjacent-LOD interpolation fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 octree blending, multi-pass endpoint/interpolation Lipschitz-hinge residual refits on dense surface/near/lattice probes, and an audited conservative descriptor Lipschitz bound covering endpoints and interpolated fields (no runtime neural inference)";
        case CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic: return "Neural evolutionary + rabbit-skeleton NLM (all NLM techniques): warm-starts the evolved hierarchical analytical SDF, constructs a detailed articulated rabbit skeleton (69 joints, 68 bones, 19-vertebra vertebral column, five rib pairs, skull/jaw/snout, two 3-joint ears, forelimbs, hindlimbs and tail with stored head/shoulder/elbow/wrist/hip/knee/hock rotations), places 25 skeleton-anchored shapes around its bones using all nine basic SDF primitive types with non-uniform scale and quaternion rotations, jointly refines the skeleton-anchored LOD-0 root within bounded bone anchor offsets, retains and refits the evolved octree, and applies normal-aware per-octree-LOD neural students with 1-Lipschitz/eikonal constraints and coupled adjacent-LOD interpolation fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 octree blending, multi-pass endpoint/interpolation Lipschitz-hinge residual refits on dense surface/near/lattice probes, and an audited conservative descriptor Lipschitz bound covering endpoints and interpolated fields (no runtime neural inference); skeleton JSON and overlay are serialized for render/video visualization";
        case CompressionAlgorithm::NeuralLodMimicLipschitzInterp: return "Interpolation-aware Neural LOD mimic + normal + Lipschitz: extends the Lipschitz-constrained normal-aware codec with an interpolation-optimized six-LOD cutoff schedule, a coupled adjacent-LOD linear interpolation blend loss in per-LOD student training and multi-pass internal/leaf quadratic residual refits that jointly minimize endpoint LOD fields and continuous adjacent-LOD interpolations across alpha samples, while preserving conservative 1-Lipschitz ellipsoid root projection, value+normal+Lipschitz hinge constraints, smoothstep C1 octree blending, damped residuals and an audited conservative descriptor Lipschitz bound covering interpolated fields (no runtime neural inference)";
        case CompressionAlgorithm::Xdf: return "Execution-Aware Predictive Cell Hierarchy (XDF): paged sparse octree of parent-predicted quantized local quadratic corrections with adaptive sparse coefficient masks, shared page scales, Morton-ordered spatial pages, bounded state-carrying GPU traversal, analytic gradients and certified trilinear-model error/Lipschitz bounds";
        default: return "";
    }
}

int codecEvaluatorType(CompressionAlgorithm a) {
    switch (a) {
        case CompressionAlgorithm::NoCompression: return 1;
        case CompressionAlgorithm::Uniform16: return 2;
        case CompressionAlgorithm::Deflate16: return 2;
        case CompressionAlgorithm::NarrowBand: return 3;
        case CompressionAlgorithm::Wavelet: return 4;
        case CompressionAlgorithm::Recursive: return 5;
        case CompressionAlgorithm::SelfOptimizing: return 6;
        case CompressionAlgorithm::Symbol: return 7;
        case CompressionAlgorithm::Predictive: return 8;
        case CompressionAlgorithm::BlockTransform: return 9;
        case CompressionAlgorithm::GpuTexture: return 10;
        case CompressionAlgorithm::LiftingWavelet: return 11;
        case CompressionAlgorithm::TensorTrain: return 12;
        case CompressionAlgorithm::Adaptive: return 13;
        case CompressionAlgorithm::NeuralEvolutionary: return 14;
        case CompressionAlgorithm::NeuralLodMimic: return 14;
        case CompressionAlgorithm::NeuralLodMimicNormal: return 14;
        case CompressionAlgorithm::NeuralLodMimicLipschitz: return 14;
        case CompressionAlgorithm::NeuralLodMimicLipschitzInterp: return 14;
        case CompressionAlgorithm::NeuralEvolutionaryLodMimic: return 14;
        case CompressionAlgorithm::NeuralEvolutionaryMixedLodMimic: return 14;
        case CompressionAlgorithm::NeuralEvolutionarySkeletonLodMimic: return 14;
        case CompressionAlgorithm::Xdf: return 15;
        default: return 0;
    }
}

std::vector<CompressionAlgorithm> allCodecAlgorithms() {
    std::vector<CompressionAlgorithm> out;
    for (const auto& e : codecRegistry()) out.push_back(e.algorithm);
    return out;
}

bool isNewCodecAlgorithm(CompressionAlgorithm a) { const auto* e = findCodecInfo(a); return e && e->newCodec; }
bool isAdaptiveAlgorithm(CompressionAlgorithm a) { return a == CompressionAlgorithm::Adaptive; }

const CodecInfo* findCodecInfoByName(const std::string& name) {
    CompressionAlgorithm a;
    if (!parseCodecName(name, a)) return nullptr;
    return findCodecInfo(a);
}

bool buildWithCodecRegistry(CodecContext& ctx, CompressionAlgorithm a, CodecBuildOutput& out, std::string* err) {
    const CodecInfo* e = findCodecInfo(a);
    if (!e || !e->factory) { if (err) *err = "no codec factory registered"; return false; }
    auto codec = std::unique_ptr<ICodec>(e->factory());
    if (ctx.cfg && !codec->validateConfig(*ctx.cfg, err)) return false;
    return codec->compress(ctx, out, err);
}

bool validateNewCodecDiskPayload(const CompressedAsset& asset, std::string* err) {
    const CodecInfo* e = findCodecInfo((CompressionAlgorithm)asset.meta.algorithmId);
    if (!e || !e->factory) return true;
    auto codec = std::unique_ptr<ICodec>(e->factory());
    return codec->validateDiskPayload(asset, err);
}

bool prepareNewCodecRuntime(CompressedAsset& asset, std::string* err) {
    const CodecInfo* e = findCodecInfo((CompressionAlgorithm)asset.meta.algorithmId);
    if (!e || !e->factory) return true;
    auto codec = std::unique_ptr<ICodec>(e->factory());
    return codec->prepareRuntime(asset, err);
}

bool isNewEvaluatorType(int t) { return t >= 8 && t <= 15; }
bool isCachedRuntimeEvaluator(int t) { return t == 8 || t == 9 || t == 11 || t == 13; }
bool isProgressiveGridEvaluator(int t) { return t >= 8 && t <= 14; }

} // namespace sdfc
