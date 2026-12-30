#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include "Math.hpp"
#include "../render/RenderSettings.hpp"

namespace sdfc {

static constexpr int kMaxLods = 8;
static constexpr int kMaxPrimDefs = 64;
static constexpr int kMaxInstances = 64;
static constexpr int kMaxExprOps = 128;

enum class PrimType : uint32_t {
    Sphere = 0, Ellipsoid = 1, Box = 2, RoundedBox = 3, Capsule = 4,
    Cylinder = 5, Cone = 6, Torus = 7, Plane = 8, Count = 9
};

enum class ExprOp : uint32_t {
    Prim = 0, Union = 1, Intersect = 2, Subtract = 3,
    SmoothUnion = 4, SmoothSubtract = 5, SmoothIntersect = 6
};

// Compact GPU-facing expression representation
struct GpuPrimDef {
    uint32_t type;
    uint32_t reserved;
    float p[8] = {0,0,0,0,0,0,0,0};
};
static_assert(sizeof(GpuPrimDef) == 40);

// An instance maps world -> primitive local affine, plus folds & distance scale.
struct GpuPrimInstance {
    uint32_t primDef;
    uint32_t foldFlags;   // bit0 mirrorX bit1 mirrorY bit2 mirrorZ bit3 repeatX bit4 repeatY bit5 repeatZ bit6 radial
    float invM[12];       // local = M * p + t (row-major 3x4)
    float distScale;
    float foldParams[4];  // repeat periods xyz, radial count
};
static_assert(sizeof(GpuPrimInstance) == 76);

struct GpuExprInst {
    uint32_t op;
    uint32_t arg;   // instance index for Prim
    float k;        // smooth blend radius
    float pad;
};
static_assert(sizeof(GpuExprInst) == 16);

// CPU-side representation
struct ExprInstr {
    ExprOp op = ExprOp::Prim;
    uint32_t arg = 0; // instance index
    float k = 0.0f;
};

struct PrimitiveDef {
    PrimType type = PrimType::Sphere;
    float p[8] = {0,0,0,0,0,0,0,0};
};

enum FoldFlags : uint32_t {
    FoldMirrorX = 1u << 0, FoldMirrorY = 1u << 1, FoldMirrorZ = 1u << 2,
    FoldRepeatX = 1u << 3, FoldRepeatY = 1u << 4, FoldRepeatZ = 1u << 5,
    FoldRadial  = 1u << 6
};

struct PrimitiveInstance {
    uint32_t primDef = 0;
    uint32_t foldFlags = 0;
    Mat3 invRot;           // local = invRot * p + invTrans
    Vec3 invTrans;
    float distScale = 1.0f;
    float foldParams[4] = {0,0,0,0};
};

struct SymmetryInfo {
    bool enabled = false;
    bool rotational = false;
    bool reflection = false;
    bool translationPeriodic = false;
    bool repetitionDetected = false;
    Vec3 mirrorNormal{1,0,0};
    float mirrorOffset = 0.0f;   // plane: dot(n,p) = mirrorOffset
    Vec3 rotationAxis{0,1,0};
    uint32_t rotationCount = 1;
    Vec3 period{0,0,0};          // 0 = no repetition along axis
    float symmetryError = 0.0f;  // normalized sum |D(p)-D(T(p))|
    float threshold = 0.02f;
    bool repetitionTranslation = false, repetitionRadial = false, repetitionGrid = false;
    bool repetitionComponents = false;
    uint32_t repeatedComponentCount = 0;
    float repetitionError = 0.0f;
    bool foldApplied = false; // reflection fold used to compress only one half-domain
};

struct ObjectiveWeights {
    float geometry = 1.0f;
    float normal = 0.35f;
    float topology = 0.5f;
    float memory = 0.15f;
    float evaluation = 0.15f;
};

struct EvalQualityConfig {
    int residualTerms = 2;          // 0 const, 1 linear, 2 quadratic
    int maxPrimitiveEval = 64;      // plain-union culling budget (conservative fallback)
    bool reducedPrecision = false;  // half-quantized residual coefficients in evaluator
    float stepScale = 0.85f;
    int maxSteps = 192;
    int shadowSteps = 48;
    float epsilon = 1.5e-4f;
    int samplingEffort = 2;         // 0 low, 1 medium, 2 high (ray step/refinement effort)
    bool conservativeFallback = true;
};

struct OperationEvalConfigs {
    EvalQualityConfig primary;
    EvalQualityConfig secondary;
    EvalQualityConfig reflection;
    EvalQualityConfig refraction;
    EvalQualityConfig shadow;
    EvalQualityConfig collision;
    EvalQualityConfig physics;
    OperationEvalConfigs() {
        secondary.stepScale = 0.72f; secondary.maxSteps = 128; secondary.samplingEffort = 1;
        reflection.residualTerms = 1; reflection.stepScale = 0.70f; reflection.maxSteps = 96; reflection.samplingEffort = 1;
        refraction.residualTerms = 1; refraction.stepScale = 0.70f; refraction.maxSteps = 96; refraction.samplingEffort = 1;
        shadow.residualTerms = 1; shadow.stepScale = 0.50f; shadow.maxSteps = 48; shadow.shadowSteps = 48; shadow.epsilon = 2.5e-4f; shadow.samplingEffort = 1;
        collision.residualTerms = 2; collision.stepScale = 0.8f; collision.maxSteps = 256; collision.epsilon = 5e-5f; collision.samplingEffort = 2;
        physics.residualTerms = 1; physics.stepScale = 0.65f; physics.maxSteps = 128; physics.epsilon = 1e-4f; physics.samplingEffort = 1;
    }
};

enum class CompressionAlgorithm : int {
    Hybrid = 0,        // analytical primitive graph + adaptive octree trilinear residuals (LOD hierarchy)
    Analytical = 1,    // analytical primitive expression graph only (no residuals)
    NoCompression = 2, // dense 128^3 FP32 SDF grid, trilinear interpolation (uncompressed baseline)
    Uniform16 = 3,     // dense 128^3 FP16 SDF grid, trilinear interpolation
    NarrowBand = 4,    // sparse narrow-band bricks (8^3 cells, FP16) + sign bits
    Wavelet = 5,       // sparse 3D Haar/Walsh-Hadamard wavelet detail coefficients (multi-level LOD)
    Deflate16 = 6,     // dense FP16 grid entropy-coded with zlib/deflate, inflated on load
    Recursive = 7,     // recursive parent-predicted compact local-model tree (polynomial/spectral/classification)
    SelfOptimizing = 8, // self-optimizing hierarchical SDF: function discovery + global rate-distortion optimization
    Symbol = 9,         // JPEG-inspired learned SDF symbol dictionary + residuals
    Predictive = 10,    // causal/adaptive block vector-transform predictor
    BlockTransform = 11,// block-adaptive sparse 3D DCT/Haar/lifting transform
    GpuTexture = 12,    // hardware-style BC4 block-compressed field
    LiftingWavelet = 13,// multilevel CDF 5/3 / 9/7 lifting wavelet blocks
    TensorTrain = 14,   // per-block tensor-train / low-rank decomposition
    Adaptive = 15,      // adaptive multi-codec hierarchical SDF
    NeuralEvolutionary = 16, // neural-guided evolutionary hierarchical analytical SDF
    NeuralLodMimic = 17, // per-octree-LOD neural SDF mimic distillation into analytical FLDD
    NeuralLodMimicNormal = 18, // normal-aware per-octree-LOD neural SDF mimic distillation into analytical FLDD
    NeuralLodMimicLipschitz = 19, // normal-aware Lipschitz/eikonal-constrained neural LOD mimic distillation into FLDD
    NeuralLodMimicLipschitzInterp = 20, // interpolation-aware Lipschitz-constrained normal-aware neural LOD mimic distillation into FLDD
    NeuralEvolutionaryLodMimic = 21, // neural-evolutionary warm-started hierarchy + all NLM techniques (normal/Lipschitz/interp)
    NeuralEvolutionaryMixedLodMimic = 22, // neural-evolutionary warm-started hierarchy + mixed-shape (all basic SDF primitives with scale/rotation) NLM root + all NLM techniques
    NeuralEvolutionarySkeletonLodMimic = 23, // neural-evolutionary warm-started hierarchy + rabbit-skeleton-anchored (19-vertebra spine, ribs, rotated head/arms/legs) shape root + all NLM techniques
    Xdf = 24,          // execution-aware predictive cell hierarchy with paged GPU runtime and state-carrying traversal
    Count = 25
};

enum class LodMode : int { Auto = 0, Manual = 1, Distance = 2 };

struct RuntimeConfig {
    LodMode lodMode = LodMode::Auto;
    int manualLod = 4;
    int minLod = 0;
    int maxLod = 7;
    float targetPixelError = 1.0f;
    float hysteresisStrength = 0.25f;   // fraction of threshold
    float transitionDuration = 0.15f;   // seconds; 0 = discrete
    bool useTransitions = false;
    // Optional continuous-time rigid/similarity motion prototype (never serialized).
    // Forward world transform: x = c + s(t) R(axis, theta(t)) (y - c) + b(t),
    // with c = root center and closed-form oscillator trajectories:
    //   osc = sin(2*pi*frequency*t + phase)
    //   b = motionTranslate * osc, theta = motionRotateDeg * osc,
    //   s = 1 + motionScaleAmp * osc.
    // Static mode (disabled) is exactly identity and matches the baseline field.
    bool motionEnabled = false;
    float motionTime = 0.0f;             // timestamp t in seconds (random access)
    float motionFrequency = 0.5f;        // Hz
    float motionPhase = 0.0f;            // radians (phase 0 => identity at t=0)
    Vec3 motionTranslate{0.12f, 0.0f, 0.0f};
    Vec3 motionRotateAxis{0.0f, 1.0f, 0.0f};
    float motionRotateDeg = 30.0f;
    float motionScaleAmp = 0.0f;         // 0 = rigid; >0 = similarity breathing
    // Continuous LOD interpolation: when enabled, time in seconds maps linearly across
    // adjacent LOD fields: [0,1) blends LOD0->LOD1, [1,2) LOD1->LOD2, ..., one second
    // per transition, so t in [0, N-1] traverses LOD0->LOD(N-1) in the field itself.
    bool useLodInterpolation = false;
    float lodTime = 0.0f;
    bool useOrtho = false;
    float orthoHeight = 1.5f;
    float viewportHeight = 720.0f;
    float verticalFovDeg = 45.0f;
    float distanceLodFalloff = 2.0f;
    float cameraDistance = 2.0f;
    int debugMode = 1;
    bool renderTiled = false; // optional horizontal band tiling for slow still renders
    int tileY0 = 0;
    int tileY1 = 0;
    int tileFullHeight = 0;
    bool symmetryEnabled = true;
    bool referenceAvailable = false;
    OperationEvalConfigs operations;
    RenderLabConfig render; // render-only Photosphere & Material Lab state (never serialized)
};

struct CompressionConfig {
    std::string preset = "balanced";
    CompressionAlgorithm algorithm = CompressionAlgorithm::Hybrid;
    // Grid / narrow-band / wavelet algorithm parameters
    float narrowBandWidth = 0.10f;   // half-width of stored surface band (normalized units)
    int narrowBandBlock = 8;         // brick size in cells
    float waveletThreshold = 0.0038f; // detail-cell coefficient threshold (max |c_m|)
    // Recursive parent-predicted algorithm parameters
    float recursiveErrorTarget = 0.0040f;       // permitted geometric error per region (normalized units)
    int recursiveMaxCoeffs = 10;                // maximum polynomial/spectral coefficients per node
    float recursivePredictionStrength = 1.0f;   // 0..1: regularize child corrections toward parent prediction
    int recursiveSpectralBudget = 8;            // maximum local spectral modes per node (0 disables)
    float recursiveSubdivisionThreshold = 1.0f; // multiplier on error target for subdivision decision
    int recursiveQuantBits = 16;                // coefficient quantization precision: 8, 16 or 32
    int64_t recursiveMemoryBudgetBytes = 4 * 1024 * 1024;
    float recursiveBlendDelta = 0.04f;           // smooth parent/child blending band half-width in local coords
    bool recursiveEnableLinear = true;
    bool recursiveEnableQuadratic = true;
    bool recursiveEnableSpectral = true;
    bool recursiveEnableAnalytical = true;
    bool recursiveEnableClassification = true;
    // Self-optimizing SDF parameters
    float selfOptErrorTarget = 0.0040f;
    int selfOptMaxDepth = 6;
    int selfOptMaxNodes = 60000;
    int selfOptMaxCandidatesPerRegion = 16;
    int selfOptMaxPrimitives = 4;
    int selfOptPolynomialOrder = 2;
    int selfOptSpectralBudget = 8;
    int selfOptWaveletBudget = 8;
    int selfOptFittingIterations = 4;
    int selfOptCandidateEvalBudget = 300000;
    int selfOptPrimitiveMaxDepth = 3;
    bool selfOptParentPrediction = true;
    bool selfOptBoundaryConstraints = true;
    bool selfOptSharedRepresentation = true;
    bool selfOptGlobalOptimization = true;
    float selfOptSymmetryTolerance = 0.025f;
    int64_t selfOptMemoryBudgetBytes = 6 * 1024 * 1024;
    float selfOptEvalCostBudget = 512.0f;
    float selfOptTimeBudgetSec = 25.0f;
    float selfOptFitTimeBudgetSec = 18.0f;
    int selfOptQuantBits = 16;
    float selfOptBlendDelta = 0.04f;
    bool selfOptEnablePrimitives = true;
    bool selfOptEnableLinear = true;
    bool selfOptEnableQuadratic = true;
    bool selfOptEnableSpectral = true;
    bool selfOptEnableWavelet = true;
    bool selfOptEnableComposed = true;
    bool selfOptEnableExpression = true;
    bool selfOptEnableClassification = true;
    float selfOptWeightError = 1.0f;
    float selfOptWeightStorage = 0.5f;
    float selfOptWeightEval = 0.2f;
    float selfOptWeightMemory = 0.1f;
    float selfOptWeightBoundary = 0.2f;
    std::string selfOptParetoSelection = "balanced"; // balanced|accuracy|size|speed|memory
    // JPEG-inspired SDF symbol dictionary parameters
    float symbolErrorTarget = 0.0040f;
    int symbolMaxDepth = 6;
    int symbolMaxNodes = 60000;
    int symbolMaxPatches = 600;
    int symbolMaxSymbols = 64;
    int symbolDiscoveryIters = 8;
    int symbolShortlist = 6;
    int symbolMaxCoeffs = 16;              // sparse cosine coefficients per dictionary symbol
    int symbolMaxResidualTerms = 24;       // sparse 4^3 DCT residual coefficients (max 64)
    int symbolMaxResidualLayers = 3;
    int symbolPatchMinDepth = 2;
    int symbolPatchMaxDepth = 5;
    int symbolQuantBits = 16;
    int64_t symbolMemoryBudgetBytes = 6 * 1024 * 1024;
    float symbolNormalErrorTarget = 25.0f; // degrees (config/reporting; soft constraints via objective)
    float symbolEvalCostBudget = 512.0f;
    float symbolOptimizationTimeSec = 25.0f;
    float symbolFitTimeSec = 18.0f;
    float symbolSymmetryTolerance = 0.025f;
    float symbolMergeTolerance = 0.03f;
    float symbolBlendDelta = 0.04f;
    bool symbolGlobalOptimization = true;
    bool symbolEnableClassification = true;
    bool symbolEnableBlockFamily = true;
    bool symbolEnableCosineFamily = true;
    bool symbolEnableResiduals = true;
    bool symbolEnableFallbackBlock = true;
    bool symbolEnableFallbackPoly = true;
    std::string symbolEntropyMode = "zlib"; // raw|zlib (disk payload; runtime words random-access)
    std::string symbolParetoSelection = "balanced"; // balanced|accuracy|size|speed|memory
    float symbolWeightError = 1.0f;
    float symbolWeightStorage = 1.0f;
    float symbolWeightEval = 0.2f;
    float symbolWeightMemory = 0.2f;
    float symbolWeightBoundary = 0.2f;
    // Vector-transform predictor codec
    int predictiveBlockSize = 8;                 // 4, 8 or 16 samples per axis
    std::string predictivePredictor = "auto";    // auto|first|linear|gradient|second
    int predictiveQuantBits = 8;                 // 8, 10, 12, 16 or 24
    int predictiveLods = 2;                      // progressive residual layers
    bool predictiveSparse = true;                // sparse/zero-run residual block mode
    bool predictiveRle = true;                   // zero-run encoding
    std::string predictiveEntropy = "raw";       // raw|zlib
    // Block-adaptive transform codec
    std::string blockTransformType = "dct";      // dct|haar|lifting
    int blockTransformBlockSize = 8;
    int blockTransformQuantBits = 12;
    float blockTransformThreshold = 0.0f;        // optional absolute significance threshold
    float blockTransformQuantMatrix = 0.45f;     // frequency weighting strength (0 = uniform)
    int blockTransformLayers = 3;
    // Hardware-compressed BC4 texture codec
    std::string gpuTextureFormat = "auto";       // auto|bc4_snorm|bc4_unorm
    bool gpuTextureFallback = true;
    // Lifting wavelet codec
    std::string liftingWavelet = "cdf53";        // cdf53|cdf97|haar_lifting
    int liftingBlockSize = 8;
    int liftingMaxLevels = 0;                    // 0 = auto (log2 block size)
    float liftingThreshold = 0.0f;
    int liftingQuantBits = 12;
    std::string liftingBoundaryMode = "symmetric"; // symmetric|periodic
    int liftingLayers = 3;
    // Tensor-train codec
    int tensorBlockSize = 8;
    int tensorRank = 4;
    float tensorRankTolerance = 0.01f;
    int tensorQuantBits = 16;
    int tensorLods = 2;
    std::string tensorRuntimeMode = "cache";     // cache|direct
    // Adaptive multi-codec algorithm
    std::string adaptiveCodecs = "analytical,hybrid,recursive,predictive,block_transform,gpu_texture,lifting_wavelet,symbol,tensor_train";
    float adaptiveErrorTarget = 0.0040f;
    float adaptiveNormalErrorTarget = 25.0f;
    int adaptiveMaxDepth = 5;
    int adaptiveMaxNodes = 12000;
    int adaptiveMaxCandidates = 10;
    int adaptiveCandidateBudget = 240000;
    int adaptiveLods = 5;
    int adaptiveDictionarySize = 16;
    int adaptiveTensorRank = 4;
    int adaptiveQuantBits = 16;
    float adaptiveBlendDelta = 0.04f;
    float adaptiveWeightError = 1.0f;
    float adaptiveWeightStorage = 0.6f;
    float adaptiveWeightEval = 0.2f;
    float adaptiveWeightMemory = 0.15f;
    float adaptiveWeightBoundary = 0.3f;
    int64_t adaptiveMemoryBudgetBytes = 8 * 1024 * 1024;
    float adaptiveTimeSec = 35.0f;
    bool adaptiveGlobalOptimization = true;
    std::string adaptiveParetoSelection = "balanced";
    // Adaptive 2.0: calibrated GPU costs, regional features, full Pareto
    // frontiers, bounded global beam optimization, execution grouping,
    // gradient-safe blending/topology safety and LOD-aware scheduling.
    int adaptiveVersion = 2;                       // 1 = legacy v1 layout, 2 = Adaptive 2.0
    std::string adaptiveMode = "G";                // ablation stage A..G (A = legacy adaptive)
    std::string adaptiveCalibrationPath = "assets/calibration/current.json";
    bool adaptiveCalibrationEnabled = true;
    int adaptiveBeamWidth = 16;                    // bounded global Pareto beam width
    int adaptiveFrontierCap = 16;                  // bounded subtree frontier states
    int adaptiveSearchStrategy = 0;                // 0 beam, 1 contextual, 2 multifidelity
    int adaptivePortfolioLimit = 12;               // bounded candidate portfolio per region
    std::string adaptiveDumpParetoPath;            // optional raw per-region Pareto JSON
    std::string adaptiveFeatureStatsPath;          // optional regional feature JSON
    // Shared geometry/topology certification profile (Prompt 05).
    // fast_empirical preserves the legacy empirical/validation policy; other
    // presets add conservative error/quantization/regularity/topology constraints.
    std::string certificationProfile = "fast_empirical";
    double certificationErrorTarget = -1.0;        // <0: use profile scale * codec target
    double certificationMaxUnresolved = -1.0;      // <0: use profile default; else max unresolved fraction
    bool certificationRequireError = false;        // custom_certification flags
    bool certificationRequireRegularity = false;
    bool certificationRequireSign = false;
    bool certificationRequireBoundary = false;
    bool certificationRequireTopology = false;
    bool certificationRejectQuantization = false;
    std::string certificationSidecarPath;          // optional compact sidecar manifest
    int adaptiveSeed = 42;                         // deterministic tie-break seed
    // Neural evolutionary hierarchical analytical codec
    std::string neuralModelPath;                 // optional trainer .nevs file or model directory
    std::string neuralParetoSelection = "balanced"; // balanced|accuracy|compact|speed|memory
    bool neuralUseNeural = true;                 // trainer guidance toggle (built-in / imported metadata)
    bool neuralEnableDictionary = true;
    float neuralErrorTarget = 0.0040f;           // target geometric error per region
    int neuralMaxDepth = 4;                      // spatial hierarchy depth
    int neuralMaxNodes = 2500;
    int neuralMaxLods = 5;
    int neuralMaxPrimitives = 64;
    int neuralMaxInstructions = 512;
    int neuralMaxDictionary = 64;
    int neuralMaxTreeDepth = 8;
    int neuralQuantBits = 16;                    // 16 or 32
    int neuralParamSteps = 8;
    float neuralBlendDelta = 0.04f;
    double neuralTimeBudgetSec = 30.0;
    // Execution-aware predictive cell hierarchy (XDF) production runtime parameters
    float xdfErrorTarget = 0.0040f;              // target max error per leaf region
    int xdfMaxDepth = 6;                         // octree depth cap (1..7)
    int xdfMaxLods = 5;                          // >=1; LOD 0 is the compact base-level cutoff
    int xdfQuantBits = 16;                       // per-page shared-scale quantized residual coefficients: 8, 16 or 32
    float xdfBlendDelta = 0.04f;                 // smooth sibling blend band in local cell coordinates (<= 0.30)
    int xdfMaxNodes = 70000;                      // hard node budget for the adaptive octree
    bool xdfSparse = true;                       // prune quadratic terms to adaptive per-cell masks when accuracy allows
    std::string inputPath = "rabbit.obj";
    std::string outputPath = "rabbit.sdfc";
    int referenceGridRes = 128;
    float rootHalfExtent = 0.62f;
    int maxPrimitives = 10;
    int maxLods = 5;
    int maxOctreeDepth = 6;
    float refinementErrorTarget = 0.004f; // target for finest LOD (normalized units)
    float growthFactor = 1.6f;             // error budget vs LOD (coarser LODs allowed larger error)
    int64_t maxResidualMemoryBytes = 8 * 1024 * 1024;
    float maxCompressionTimeSec = 120.0f;
    float geometryErrorThreshold = 0.025f;
    float normalErrorThresholdDeg = 35.0f;
    bool spectralAnalysis = true;
    int spectralGridSize = 64;
    int spectralQuality = 2;       // 0 off, 1 coarse, 2 full
    bool symmetryDetection = true;
    bool repetitionDetection = true;
    float symmetryThreshold = 0.025f;
    bool automaticPrimitiveDiscovery = true;
    int primitiveFitSamples = 8192;
    int primitiveOptimizeIters = 24;
    int primitiveBatch = 48;
    bool smoothUnion = true;
    bool allowSubtraction = true;
    bool halfResiduals = false;
    bool embedReference = false;
    bool includeValidationSamples = true;
    int validationSamples = 24000;
    // XDF defaults follow the shared error/LOD knobs unless overridden by --xdf-* flags.
    bool xdfMirrorSharedDefaults = true;
    bool progressive = false;
    int stopAfterLod = -1;
    ObjectiveWeights weights;
};

inline CompressionConfig presetConfig(const std::string& name) {
    CompressionConfig c;
    c.preset = name;
    if (name == "extreme") {
        c.maxPrimitives = 5;
        c.maxLods = 4;
        c.maxOctreeDepth = 5;
        c.refinementErrorTarget = 0.010f;
        c.maxResidualMemoryBytes = 512 * 1024;
        c.geometryErrorThreshold = 0.045f;
        c.normalErrorThresholdDeg = 50.0f;
        c.spectralAnalysis = true;
        c.spectralQuality = 1;
        c.spectralGridSize = 32;
        c.primitiveOptimizeIters = 14;
        c.primitiveFitSamples = 4096;
        c.halfResiduals = true;
        c.weights.memory = 0.8f;
        c.weights.evaluation = 0.6f;
    } else if (name == "balanced") {
        // defaults above
    } else if (name == "high") {
        c.maxPrimitives = 16;
        c.maxLods = 6;
        c.maxOctreeDepth = 7;
        c.refinementErrorTarget = 0.0015f;
        c.maxResidualMemoryBytes = 16 * 1024 * 1024;
        c.geometryErrorThreshold = 0.010f;
        c.normalErrorThresholdDeg = 25.0f;
        c.spectralQuality = 2;
        c.primitiveOptimizeIters = 36;
        c.primitiveFitSamples = 12288;
        c.weights.geometry = 1.5f;
        c.weights.memory = 0.05f;
        c.weights.evaluation = 0.05f;
    } else if (name == "reference") {
        c.maxPrimitives = 16;
        c.maxLods = 8;
        c.maxOctreeDepth = 8;
        c.refinementErrorTarget = 0.0005f;
        c.maxResidualMemoryBytes = 32 * 1024 * 1024;
        c.referenceGridRes = 160;
        c.geometryErrorThreshold = 0.004f;
        c.normalErrorThresholdDeg = 15.0f;
        c.spectralQuality = 2;
        c.spectralGridSize = 128;
        c.primitiveOptimizeIters = 48;
        c.primitiveFitSamples = 16384;
        c.embedReference = true;
        c.weights.geometry = 2.0f;
        c.weights.memory = 0.0f;
        c.weights.evaluation = 0.0f;
    }
    c.recursiveErrorTarget = c.refinementErrorTarget;
    c.selfOptErrorTarget = c.refinementErrorTarget;
    c.selfOptMaxDepth = c.maxOctreeDepth;
    c.selfOptMemoryBudgetBytes = std::min<int64_t>(c.maxResidualMemoryBytes, 6 * 1024 * 1024);
    c.selfOptSymmetryTolerance = c.symmetryThreshold;
    c.symbolErrorTarget = c.refinementErrorTarget;
    c.symbolMaxDepth = c.maxOctreeDepth;
    c.symbolMemoryBudgetBytes = std::min<int64_t>(c.maxResidualMemoryBytes, 6 * 1024 * 1024);
    c.symbolSymmetryTolerance = c.symmetryThreshold;
    c.symbolMaxPatches = (name == "extreme") ? 300 : (name == "high" ? 900 : (name == "reference" ? 1400 : 600));
    c.symbolMaxSymbols = (name == "extreme") ? 32 : (name == "high" ? 96 : (name == "reference" ? 128 : 64));
    c.symbolQuantBits = (name == "extreme") ? 8 : 16;
    c.symbolFitTimeSec = (name == "reference") ? 35.0f : (name == "high" ? 28.0f : 18.0f);
    c.symbolOptimizationTimeSec = (name == "reference") ? 45.0f : (name == "high" ? 35.0f : 25.0f);
    c.predictiveQuantBits = (name == "extreme") ? 8 : (name == "high" ? 12 : (name == "reference" ? 16 : 8));
    c.blockTransformQuantBits = (name == "extreme") ? 8 : (name == "high" ? 16 : (name == "reference" ? 16 : 12));
    c.liftingQuantBits = c.blockTransformQuantBits;
    c.tensorQuantBits = (name == "extreme") ? 8 : 16;
    c.tensorRank = (name == "extreme") ? 2 : (name == "high" ? 6 : (name == "reference" ? 8 : 4));
    c.tensorLods = std::min(c.maxLods, 2);
    c.adaptiveErrorTarget = c.refinementErrorTarget;
    c.adaptiveMaxDepth = std::min(c.maxOctreeDepth, 5);
    c.adaptiveMaxNodes = (name == "extreme") ? 2500 : (name == "high" ? 16000 : (name == "reference" ? 28000 : 9000));
    c.adaptiveDictionarySize = (name == "extreme") ? 8 : (name == "high" ? 24 : (name == "reference" ? 32 : 16));
    c.adaptiveTensorRank = (name == "extreme") ? 2 : (name == "high" ? 4 : (name == "reference" ? 4 : 3));
    c.adaptiveQuantBits = c.symbolQuantBits;
    c.adaptiveLods = std::min(c.maxLods, 5);
    c.adaptiveMemoryBudgetBytes = std::min<int64_t>(c.maxResidualMemoryBytes, 12 * 1024 * 1024);
    c.adaptiveTimeSec = (name == "reference") ? 70.0f : (name == "high" ? 55.0f : 32.0f);
    c.adaptiveCandidateBudget = (name == "extreme") ? 60000 : (name == "high" ? 320000 : (name == "reference" ? 480000 : 160000));
    c.neuralErrorTarget = c.refinementErrorTarget;
    c.neuralMaxDepth = std::min(c.maxOctreeDepth, (name == "extreme") ? 3 : (name == "high" ? 5 : (name == "reference" ? 6 : 4)));
    c.neuralMaxNodes = (name == "extreme") ? 600 : (name == "high" ? 3500 : (name == "reference" ? 6000 : 1800));
    c.neuralMaxLods = std::min(c.maxLods, kMaxLods);
    c.neuralQuantBits = (name == "extreme") ? 16 : 16;
    c.neuralMaxDictionary = (name == "extreme") ? 16 : (name == "high" ? 96 : (name == "reference" ? 128 : 64));
    c.neuralTimeBudgetSec = (name == "reference") ? 60.0 : (name == "high" ? 45.0 : 25.0);
    return c;
}

struct CameraState {
    Vec3 position{1.6f, 0.6f, 1.6f};
    Vec3 target{0, 0, 0};
    Vec3 up{0, 1, 0};
    float fovDeg = 45.0f;
    float orbitYaw = 45.0f;
    float orbitPitch = 18.0f;
    float distance = 2.4f;
};

struct ValidationMetrics {
    // geometry
    float sdfRms = 0, sdfMae = 0, sdfMax = 0;
    float surfaceMeanDisp = 0, surfaceRmsDisp = 0, surfaceMaxDisp = 0;
    float surfaceHausdorffApprox = 0;
    // normal
    float normalMeanDeg = 0, normalRmsDeg = 0, normalMaxDeg = 0;
    float gradMagMeanDev = 0, gradMagMax = 0;
    // topology
    float signMismatchFrac = 0;
    float occupancyIoU = 0;
    int refComponents = 0, compComponents = 0;
    int missingComponents = 0, extraComponents = 0;
    float thinFeatureRecall = 0;
    // runtime
    float evalTimeUs = 0;
    int exprNodes = 0;
    int residualAccesses = 0;
    int octreeTraversalSteps = 0;
    float rayHitRate = 0;
    float rayAvgSteps = 0;
    int rayConverged = 0, rayTotal = 0;
    float memoryBandwidthMB = 0;
    bool thresholdSatisfied = true;
    std::string thresholdReport;
};

} // namespace sdfc
