#pragma once
#include "../core/Config.hpp"
#include "../mesh/Mesh.hpp"
#include <vector>
#include <array>
#include <string>
#include <cstdint>
#include <limits>

namespace sdfc {

struct GpuNode {
    Vec4 centerHalf;
    int32_t firstChild;
    int32_t parent;
    int32_t residualIndex;
    uint32_t flags;
    int32_t maxAvailableLod;
    int32_t depth;
    int32_t primitiveCount;
    int32_t explanation;
};
static_assert(sizeof(GpuNode) == 48);

// Adaptive trilinear residual cell: 8 corner values, index = ix + 2*iy + 4*iz.
struct ResidualData {
    float c[8] = {0,0,0,0,0,0,0,0};
};
static_assert(sizeof(ResidualData) == 32);

struct NodeStatsData {
    float fitErrorBefore = 0, fitErrorAfter = 0;
    float rmsBefore = 0, rmsAfter = 0;
    float gradientMean = 0, gradientMax = 0;
    float curvatureMean = 0, curvatureMax = 0;
    float waveletDetail = 0;
    float minAbsRef = 0;
    float surfaceProximity = 0;
    int32_t primitiveCount = 0;
    int32_t explanation = 0;
    int32_t pad0 = 0;
    float pad1 = 0, pad2 = 0;
};
static_assert(sizeof(NodeStatsData) == 64);

struct GpuLodState {
    int32_t selectedLod = 0;
    int32_t prevLod = 0;
    int32_t overrideLod = -1;
    float transition = 1.0f;
};
static_assert(sizeof(GpuLodState) == 16);

// ---------------- Expression ----------------
struct Expression {
    std::vector<PrimitiveDef> defs;
    std::vector<PrimitiveInstance> insts;
    std::vector<ExprInstr> ops;

    void clear() { defs.clear(); insts.clear(); ops.clear(); }
    bool empty() const { return ops.empty(); }
    int primitiveCount() const;
    int opCount() const { return (int)ops.size(); }
    int instructionCost() const;
    float estimatedEvalCost() const;
    bool isPlainUnion() const;

    // Append a primitive to the chain: first => prim; else chainOp(previous, prim)
    uint32_t appendPrimitive(const PrimitiveDef& def, const PrimitiveInstance& inst,
                             ExprOp chainOp = ExprOp::Union, float k = 0.0f,
                             bool shareDefs = true, bool shareInstances = true);
    // Rebuild expression from a subset of chain primitives.
    void keepChainPrimitives(const std::vector<int>& keepIndices, const std::vector<ExprOp>& chainOps, const std::vector<float>& chainKs);
    void dedupe(bool shareDefs = true, bool shareInstances = true);
    // Returns cost of primitive type in relative units
    static float primitiveCost(PrimType t);
    static const char* primitiveTypeName(PrimType t);
    static const char* opName(ExprOp op);
};

// Build instance transform from local axes and world position/scale.
// World point p -> local = R^T * (p - center) / scale.
PrimitiveInstance makeInstance(const PrimitiveDef& def, const Vec3& center, const Mat3& rot, const Vec3& scale);
void mirrorInstanceX(PrimitiveInstance& inst, float planeX = 0.0f); // reflect final world shape across x=planeX (keeps local shape)
PrimitiveDef makeSphere(float r);
PrimitiveDef makeEllipsoid(float rx, float ry, float rz);
PrimitiveDef makeBox(const Vec3& halfExtents);
PrimitiveDef makeRoundedBox(const Vec3& halfExtents, float rounding);
PrimitiveDef makeCapsule(float halfHeight, float radius);
PrimitiveDef makeCylinder(float halfHeight, float radius);
PrimitiveDef makeCone(float halfHeight, float r1, float r2);
PrimitiveDef makeTorus(float majorRadius, float minorRadius);
PrimitiveDef makePlane(float offset);

// ---------------- Octree ----------------
enum NodeFlags : uint32_t {
    NodeLeaf = 1u << 0, NodeHasResidual = 1u << 1, NodeNearSurf = 1u << 2,
    NodeMirrorSkip = 1u << 3, NodeMirrored = 1u << 4, NodeLocked = 1u << 5
};

enum NodeExplanation : int32_t {
    ExplainUnresolved = 0,
    ExplainAnalyticalSufficient = 1,
    ExplainResidualPolynomial = 2,
    ExplainSubdivided = 3,
    ExplainFarField = 4,
    ExplainMirrorSkipped = 5,
    ExplainBudgetLimited = 6,
    // Recursive algorithm local model types (disjoint from hybrid explanation values).
    ExplainRecursiveConstant = 10,
    ExplainRecursiveLinear = 11,
    ExplainRecursiveQuadratic = 12,
    ExplainRecursiveSpectral = 13,
    ExplainRecursiveExpression = 14,
    // Self-optimizing model families / decisions.
    ExplainSelfOptimizingBase = 20,
    ExplainSelfConstant = 20,
    ExplainSelfLinear = 21,
    ExplainSelfQuadratic = 22,
    ExplainSelfSpectral = 23,
    ExplainSelfExpression = 24,
    ExplainSelfPrimitive = 25,
    ExplainSelfWavelet = 26,
    ExplainSelfComposed = 27,
    ExplainSelfMirrorSkipped = 28,
    ExplainSelfBudgetLimited = 29,
    // Symbol dictionary algorithm model kinds / decisions.
    ExplainSymbolBase = 30,
    ExplainSymbolBlock = 30,
    ExplainSymbolCosine = 31,
    ExplainSymbolLocalBlock = 32,
    ExplainSymbolPoly = 33,
    ExplainSymbolResidual = 34,
    ExplainSymbolSubdivided = 35,
    ExplainSymbolBudgetLimited = 36,
    ExplainSymbolDepthLimited = 37,
    // Neural evolutionary hierarchy kinds/decisions.
    ExplainNeuralBase = 40,
    ExplainNeuralPrimitive = 40,
    ExplainNeuralExpression = 41,
    ExplainNeuralDictionary = 42,
    ExplainNeuralResidual = 43,
    ExplainNeuralSubdivided = 44,
    ExplainNeuralDepthLimited = 45,
    ExplainNeuralBudgetLimited = 46,
    // Execution-aware predictive cell hierarchy (XDF) decisions.
    ExplainXdfBase = 50,
    ExplainXdfLeaf = 51,
    ExplainXdfSubdivided = 52,
    ExplainXdfBudgetLimited = 53,
    ExplainXdfClassifiedOutside = 54,
    ExplainXdfClassifiedInside = 55
};

struct OctreeNode {
    Vec3 center{};
    float half = 0.0f;
    int32_t parent = -1;
    int32_t firstChild = -1;
    int32_t depth = 0;
    uint32_t flags = 0;
    int32_t residualIndex = -1;
    int32_t maxAvailableLod = 0;
    int32_t primitiveCount = 0;
    int32_t explanation = ExplainUnresolved;
    float memoryBytes = 0.0f;
    float evalCost = 0.0f;
    float gradientMagMean = 0.0f, gradientMagMax = 0.0f;
    float curvatureMean = 0.0f, curvatureMax = 0.0f;
    float waveletDetail = 0.0f;
    float surfaceProximity = 0.0f;
    float fitErrorBefore = 0.0f, fitErrorAfter = 0.0f;
    std::array<float, kMaxLods> errorBound{};
    std::array<float, kMaxLods> rmsError{};
    bool isLeaf() const { return firstChild < 0; }
    bool hasResidual() const { return residualIndex >= 0; }
};

struct OctreeData {
    std::vector<OctreeNode> nodes;
    std::vector<ResidualData> residuals;
    int maxLods = 0;
    std::vector<int> lodDepth; // cutoff octree depth for each LOD
    std::vector<float> errorBounds; // nodes * maxLods flat (conservative)
    std::vector<float> rmsErrors;   // nodes * maxLods flat
    int leafCount = 0;

    float errorBound(int node, int lod) const { return errorBounds[(size_t)node * maxLods + std::min(lod, maxLods - 1)]; }
    float rmsError(int node, int lod) const { return rmsErrors[(size_t)node * maxLods + std::min(lod, maxLods - 1)]; }
    void allocateBounds() {
        errorBounds.assign((size_t)nodes.size() * maxLods, 0.0f);
        rmsErrors.assign((size_t)nodes.size() * maxLods, 0.0f);
    }
};

struct SpectralInfo {
    bool enabled = false;
    bool fftComputed = false;
    bool waveletComputed = false;
    int gridSize = 0;
    float spectralCentroid = 0.0f;   // normalized [0,1]
    float highFreqRatio = 0.0f;
    float lowFreqRatio = 0.0f;
    float anisotropy = 0.0f;         // directional energy imbalance
    float dominantFreqX = 0, dominantFreqY = 0, dominantFreqZ = 0;
    float waveletEnergy[5] = {0,0,0,0,0};
    float meanDetailScore = 0.0f;
    float compressionGuidanceWeight = 0.0f;
    float fftTimeMs = 0.0f;
    float waveletTimeMs = 0.0f;
};

// Alternative compressed-field payload (grid / narrow-band / wavelet algorithms).
// gpuWords holds the complete GPU-ready representation including a 16-word header
// (see Algorithms.hpp for the word layout). storedFieldBytes is the compressed core
// field payload size used for compression accounting (zlib blob size for Deflate16).
struct AlgorithmData {
    CompressionAlgorithm algorithm = CompressionAlgorithm::Hybrid;
    int evaluatorType = 0; // 0 expression/octree (Hybrid/Analytical), 1 grid32, 2 grid16, 3 narrowband, 4 wavelet, 5 recursive, 6 self-optimizing, 7 symbol dictionary, 8 predictive, 9 block transform, 10 BC4 texture, 11 lifting wavelet, 12 tensor train, 13 adaptive
    int gridDim = 0;
    Vec3 gridMin{}, gridMax{};
    int bandBlock = 8;
    int bandBricksAxis = 0;
    float bandWidth = 0.0f;
    int waveletLevels = 0;
    float waveletThreshold = 0.0f;
    uint64_t keptBricks = 0;
    uint64_t keptDetailCells = 0;
    std::vector<uint32_t> gpuWords;      // runtime GPU payload (header + random-access words)
    std::vector<uint32_t> diskWords;     // optional compact disk payload when different from runtime cache
    std::vector<uint8_t> compressedBlob; // Deflate16 only (kept for re-saving)
    uint64_t storedFieldBytes = 0;
    uint64_t runtimeFieldBytes = 0;
    bool zlibStored = false;
};

// Self-optimizing FLDD (evaluator type 6) local model types and per-node flags.
enum SelfModelType : int32_t {
    SelfModelConstant = 0,
    SelfModelLinear = 1,
    SelfModelQuadratic = 2,
    SelfModelSpectral = 3,
    SelfModelExpression = 4,
    SelfModelPrimitive = 5,
    SelfModelWavelet = 6,
    SelfModelComposed = 7
};
enum SelfModelFlags : uint32_t {
    SelfFlagClassOutside = 1u << 0,
    SelfFlagClassInside = 1u << 1,
    SelfFlagCertifiedClass = 1u << 2,
    SelfFlagCertifiedError = 1u << 3,
    SelfFlagShared = 1u << 4,
    SelfFlagMirrorSkipped = 1u << 5,
    SelfFlagSharedTransform = 1u << 6,
    SelfFlagEmpiricalOnly = 1u << 7
};
struct SelfOptNodeInfo {
    int modelType = 0;
    uint32_t flags = 0;
    int coeffWordOffset = 0;
    int coeffCount = 0;
    float step = 1.0f;
    float localLip = 0.0f;
    uint32_t aux = 0;
    float certifiedBound = 0.0f;
    float empiricalError = 0.0f;
    float evalCost = 0.0f;
    float fieldLip = 1.0f;
    int candidateCount = 0;
    int paretoCount = 0;
    int decisionCode = 0;
    int boundType = 0;
    int transformMask = 0;
    int quantBits = 16;
    bool hasValidDescriptor = false;
};
bool decodeSelfOptNode(const AlgorithmData& alg, int nodeIndex, SelfOptNodeInfo& out);
bool decodeSelfOptCoefficients(const AlgorithmData& alg, int nodeIndex, std::vector<float>& out);
const char* selfOptModelTypeName(int type);

// Symbol dictionary FLDD (evaluator type 7) families, flags and decoded descriptors.
enum SymbolModelKind : int32_t {
    SymbolModelDictBlock = 0,
    SymbolModelDictCosine = 1,
    SymbolModelLocalBlock = 2,
    SymbolModelPoly = 3,
    SymbolModelRootBlock = 4
};
enum SymbolResidualKind : int32_t {
    SymbolResidualNone = 0,
    SymbolResidualCosine = 1
};
enum SymbolModelFlags : uint32_t {
    SymbolFlagClassOutside = 1u << 0,
    SymbolFlagClassInside = 1u << 1,
    SymbolFlagCertifiedClass = 1u << 2,
    SymbolFlagCertifiedError = 1u << 3,
    SymbolFlagEmpiricalOnly = 1u << 4,
    SymbolFlagTransform = 1u << 5,
    SymbolFlagFallback = 1u << 6,
    SymbolFlagMirrorSkipped = 1u << 7
};
enum SymbolDecisionCode : int32_t {
    SymbolDecisionLeaf = 0,
    SymbolDecisionResidualLeaf = 1,
    SymbolDecisionLocalBlock = 2,
    SymbolDecisionPolyFallback = 3,
    SymbolDecisionSubdivided = 4,
    SymbolDecisionDepthLimited = 5,
    SymbolDecisionBudgetLimited = 6,
    SymbolDecisionErrorLimited = 7
};
enum SymbolDictFamily : int32_t {
    SymbolFamilyBlock = 0,
    SymbolFamilyCosine = 1
};
struct SymbolNodeInfo {
    int kind = 0;
    uint32_t flags = 0;
    int transformId = 0;
    int residualLayers = 0;
    int residualKind = 0;
    int symbolIndex = 0xFFFF;
    int offsetX = 0, offsetY = 0, offsetZ = 0; // raw int8 values / 127
    int quatX = 0, quatY = 0, quatZ = 0, quatW = 127; // raw int8 quaternion bytes / 127
    float amplitude = 1.0f;
    int coeffWordOffset = 0;
    int coeffCount = 0;
    float step = 1.0f;
    float localLip = 0.0f;
    float certifiedBound = 0.0f;
    float empiricalError = 0.0f;
    float evalCost = 0.0f;
    float fieldLip = 1.0f;
    float boundaryError = 0.0f;
    int candidateCount = 0;
    int shortlistCount = 0;
    int decisionCode = 0;
    int boundType = 0;
    int quantBits = 16;
    bool hasValidDescriptor = false;
};
struct SymbolDictEntryInfo {
    int family = 0;
    uint32_t flags = 0;
    int coeffWordOffset = 0;
    int coeffCount = 0;
    float step = 1.0f;
    float localLip = 0.0f;
    uint32_t modeMask = 0;
    float error = 0.0f;
    int usageCount = 0;
    int quantBits = 16;
    bool hasValidEntry = false;
};
bool decodeSymbolNode(const AlgorithmData& alg, int nodeIndex, SymbolNodeInfo& out);
bool decodeSymbolNodeCoefficients(const AlgorithmData& alg, int nodeIndex, std::vector<float>& out);
bool decodeSymbolDictEntry(const AlgorithmData& alg, int dictIndex, SymbolDictEntryInfo& out);
bool decodeSymbolDictCoefficients(const AlgorithmData& alg, int dictIndex, std::vector<float>& out);
const char* symbolFamilyName(int family);
const char* symbolModelKindName(int kind);
const char* symbolDecisionName(int code);

// Recursive FLDD (evaluator type 5) local model types and per-node flags.
enum RecursiveModelType : int32_t {
    RecModelConstant = 0,
    RecModelLinear = 1,
    RecModelQuadratic = 2,
    RecModelSpectral = 3,
    RecModelExpression = 4
};
enum RecursiveModelFlags : uint32_t {
    RecFlagClassOutside = 1u << 0,
    RecFlagClassInside = 1u << 1,
    RecFlagCertifiedClass = 1u << 2,
    RecFlagCertifiedError = 1u << 3
};

// Decoded view of a recursive FLDD model descriptor (8 words per node).
struct RecursiveNodeInfo {
    int modelType = 0;
    uint32_t flags = 0;
    int coeffWordOffset = 0;
    int coeffCount = 0;
    float step = 1.0f;
    float localLip = 0.0f;
    uint32_t modeMask = 0;
    float certifiedBound = 0.0f;
    float empiricalError = 0.0f;
    int quantBits = 16;
    bool hasValidDescriptor = false;
};
bool decodeRecursiveNode(const AlgorithmData& alg, int nodeIndex, RecursiveNodeInfo& out);
bool decodeRecursiveCoefficients(const AlgorithmData& alg, int nodeIndex, std::vector<float>& out);
const char* recursiveModelTypeName(int type);

// Optional CDEC section metadata for the multi-codec architecture (format v1.5).
struct CodecMetadata {
    bool present = false;
    std::string registryVersion = "multi-codec-1";
    int evaluatorType = 0;
    std::string codecName;
    uint64_t diskBytes = 0;
    uint64_t runtimeBytes = 0;
    uint64_t descriptorBytes = 0;
    uint64_t payloadBytes = 0;
    uint64_t poolWords = 0;
    uint64_t blockCount = 0;
    int quantBits = 0;
    int blockSize = 0;
    int maxLods = 0;
    int layerCount = 0;
    int maxRank = 0;
    std::string transform;
    std::string wavelet;
    std::string boundaryMode;
    std::string textureFormat;
    std::string runtimeMode;
    bool bc4UnormSupported = false;
    bool bc4SnormSupported = false;
    bool formatFallbackUsed = false;
    int predictorUses[5] = {0,0,0,0,0}; // first, linear, gradient, second, adaptive/selected
    int rleBlocks = 0;
    int sparseBlocks = 0;
    // Adaptive statistics
    int adaptiveRegionsAnalyzed = 0;
    int adaptiveLeaves = 0;
    int adaptiveSubdivided = 0;
    int adaptiveBudgetLimited = 0;
    int adaptiveDepthLimited = 0;
    int adaptiveFallbackRegions = 0;
    int adaptiveCandidateCount = 0;
    uint64_t adaptiveCandidateEvals = 0;
    uint64_t adaptiveParetoTotal = 0;
    int adaptiveCodecCounts[10] = {0,0,0,0,0,0,0,0,0,0}; // analytical,hybrid,recursive,predictive,block_transform,gpu_texture,lifting_wavelet,symbol,tensor_train,direct_fallback
    uint64_t adaptiveDictionaryEntries = 0;
    uint64_t adaptiveDictionaryBytes = 0;
    uint64_t adaptiveDescriptorBytes = 0;
    uint64_t adaptivePoolBytes = 0;
    uint64_t adaptiveRuntimeBytes = 0;
    int adaptiveAssignedAfterOptimization = 0;
    double adaptiveSearchTimeSec = 0.0;
    double adaptiveOptimizeTimeSec = 0.0;
    float adaptiveBestError = 0.0f;
    float adaptiveEstEvalCost = 0.0f;
    std::string adaptiveStatus = "not_run";
    std::string adaptiveOptimizationStatus = "not_run";
    // Adaptive 2.0 calibrated multi-objective optimization statistics
    int adaptiveVersion = 1;
    std::string adaptiveMode = "A";
    std::string adaptiveCalibrationSource = "none";
    std::string adaptiveCalibrationPath;
    bool adaptiveCalibrationValid = false;
    bool adaptiveCalibrationFallback = false;
    double adaptiveCalibrationR2 = 0.0;
    double adaptiveCalibrationMAE = 0.0;
    int adaptiveCalibrationRows = 0;
    int adaptivePortfolioEvaluated = 0;
    uint64_t adaptiveLocalFrontierTotal = 0;
    int adaptiveObjectiveCount = 10;
    int adaptiveGlobalStates = 0;
    int adaptiveGlobalBeamWidth = 0;
    int adaptiveGlobalFrontierRoot = 0;
    int adaptiveGlobalSplits = 0;
    int adaptiveGlobalLeaves = 0;
    int adaptiveGlobalPrunedByDictionary = 0;
    int adaptiveGroupingPages = 0;
    int adaptiveGroupingFamilies = 0;
    int adaptiveGroupingHomogeneousPages = 0;
    int adaptiveGroupingPaddingWords = 0;
    uint64_t adaptiveHotRuntimeBytes = 0;
    uint64_t adaptiveColdRuntimeBytes = 0;
    uint64_t adaptiveDictionaryPackBytes = 0;
    uint64_t adaptiveTotalPredictedNs = 0;
    float adaptiveMaxPredictedNs = 0.0f;
    float adaptiveMaxBlendDerivative = 0.0f;
    int adaptiveC1Leaves = 0;
    int adaptiveGradientSafeLeaves = 0;
    int adaptiveTopologySafeLeaves = 0;
    int adaptiveQuantSafeLeaves = 0;
    int adaptiveConservativeFallbacks = 0;
    int adaptiveFeatureRegions = 0;
    float adaptiveMeanCurvature = 0.0f;
    float adaptiveMeanGradientVariation = 0.0f;
    float adaptiveMeanSurfaceProximity = 0.0f;
    float adaptiveMeanComplexity = 0.0f;
    float adaptiveMeanThinRisk = 0.0f;
    float adaptiveMeanTopologyRisk = 0.0f;
    float adaptiveMeanDifficulty = 0.0f;
    float adaptiveMeanRepetition = 0.0f;
    float adaptiveMeanSymmetry = 0.0f;
    float adaptiveMeanParentQuality = 0.0f;
    float adaptiveMeanExpectedFrequency = 0.0f;
    int adaptiveLodScheduleDepths = 0;
    std::string adaptiveLodSchedule;
    float adaptiveMeanLodError = 0.0f;
    int adaptiveSearchStrategy = 0;
    uint64_t adaptivePredictedSavingsNs = 0;
    // Neural evolutionary statistics (format 1.6, FLDD evaluator type 14)
    int neuralNodes = 0;
    int neuralPrimitives = 0;
    int neuralInstructions = 0;
    int neuralDictionaryEntries = 0;
    int neuralDictionaryRefs = 0;
    int neuralExpressionTrees = 0;
    int neuralResidualNodes = 0;
    int neuralLeaves = 0;
    int neuralSubdivided = 0;
    int neuralMaxDepth = 0;
    int neuralCandidateCount = 0;
    int neuralParetoCount = 0;
    int neuralGenerationCount = 0;
    int neuralPopulationSize = 0;
    double neuralTrainingTimeSec = 0.0;
    float neuralErrorMapMax = 0.0f;
    float neuralGuidanceDelta = 0.0f;
    int neuralModelSource = 0; // 0 built-in builder, 1 imported trainer model
    std::string neuralSelection = "balanced";
    std::string neuralModelFormat = "runtime-type14";
    std::string neuralCoordinateSystem = "normalized-y-up";
    // XDF paged runtime statistics (format 1.7, FLDD evaluator type 15)
    uint64_t xdfPages = 0, xdfCells = 0, xdfInternalCells = 0, xdfLeafCells = 0;
    uint64_t xdfCoeffCount = 0, xdfCoeffWords = 0;
    int xdfQuantBits = 0, xdfMaxDepth = 0, xdfMaxLods = 0;
    int xdfClassifiedOutside = 0, xdfClassifiedInside = 0, xdfBudgetLimited = 0;
    float xdfBlendDelta = 0.0f, xdfMaxCertBound = 0.0f, xdfMaxLip = 0.0f, xdfEmpiricalMax = 0.0f;
    double xdfBuildTimeSec = 0.0;
};

// Adaptive multi-codec local model kinds (FLDD evaluator type 13).
enum AdaptiveCodecId : int32_t {
    AdaptiveAnalytical = 0,
    AdaptiveHybrid = 1,
    AdaptiveRecursive = 2,
    AdaptivePredictive = 3,
    AdaptiveBlockTransform = 4,
    AdaptiveGpuTexture = 5,
    AdaptiveLiftingWavelet = 6,
    AdaptiveSymbol = 7,
    AdaptiveTensorTrain = 8,
    AdaptiveDirectFallback = 9,
    AdaptiveCodecCount = 10
};
enum AdaptiveNodeFlags : uint32_t {
    AdaptiveFlagClassOutside = 1u << 0,
    AdaptiveFlagClassInside = 1u << 1,
    AdaptiveFlagCertifiedClass = 1u << 2,
    AdaptiveFlagCertifiedError = 1u << 3,
    AdaptiveFlagParentPredicted = 1u << 4,
    AdaptiveFlagFallback = 1u << 5,
    AdaptiveFlagBudgetLimited = 1u << 6,
    AdaptiveFlagDepthLimited = 1u << 7,
    AdaptiveFlagMirrorSkipped = 1u << 8,
    AdaptiveFlagC1Blended = 1u << 9,
    AdaptiveFlagGradientSafe = 1u << 10,
    AdaptiveFlagTopologySafe = 1u << 11,
    AdaptiveFlagQuantSafe = 1u << 12,
    AdaptiveFlagConservativeFallback = 1u << 13,
    AdaptiveFlagGroupedPage = 1u << 14,
    AdaptiveFlagLodAware = 1u << 15
};
enum AdaptiveDecisionCode : int32_t {
    AdaptiveDecisionLeaf = 0,
    AdaptiveDecisionSubdivided = 1,
    AdaptiveDecisionParentPredicted = 2,
    AdaptiveDecisionFallback = 3,
    AdaptiveDecisionBudgetLimited = 4,
    AdaptiveDecisionDepthLimited = 5,
    AdaptiveDecisionPruned = 6
};
struct AdaptiveNodeInfo {
    int codecId = 0;
    uint32_t flags = 0;
    int decisionCode = 0;
    int boundType = 0;
    int payloadOffset = 0;
    int payloadCount = 0;
    float paramA = 0.0f;
    float paramB = 0.0f;
    float localLip = 0.0f;
    float certifiedBound = 0.0f;
    float empiricalError = 0.0f;
    float rmsError = 0.0f;
    float evalCost = 0.0f;
    float storageBytes = 0.0f;
    int symbolIndex = -1;
    int transformId = 0;
    int coeffCount = 0;
    int rank1 = 0, rank2 = 0;
    int candidateCount = 0;
    int paretoCount = 0;
    int lodLayers = 1;
    bool hasValidDescriptor = false;
};
bool decodeAdaptiveNode(const AlgorithmData& alg, int nodeIndex, AdaptiveNodeInfo& out);
const char* adaptiveCodecName(int codecId);
const char* adaptiveDecisionName(int code);

// Neural evolutionary FLDD (evaluator type 14) decoded descriptors.
struct NeuralNodeInfo {
    int kind = 0;            // 0 absolute expression, 1 inherit parent, 2 relative additive expression
    uint32_t flags = 0;
    int instrStart = 0;
    int instrCount = 0;
    float localLip = 0.0f;
    float empiricalError = 0.0f;
    float certifiedBound = 0.0f;
    float evalCost = 0.0f;
    int primitiveCount = 0;
    int dictRefCount = 0;
    int candidateCount = 0;
    int paretoCount = 0;
    int decisionCode = 0;
    int boundType = 0;
    float storageBytes = 0.0f;
    bool hasValidDescriptor = false;
};
struct NeuralDictEntryInfo {
    int kind = 0;
    uint32_t flags = 0;
    int instrStart = 0;
    int instrCount = 0;
    float boundingRadius = 0.0f;
    float errorEstimate = 0.0f;
    float lipEstimate = 0.0f;
    int usageCount = 0;
    int complexity = 0;
    int version = 0;
    bool hasValidEntry = false;
};
enum NeuralOpcode : uint32_t {
    NeuralOpPrimitive = 0,
    NeuralOpDictionaryRef = 1,
    NeuralOpUnion = 2,
    NeuralOpIntersect = 3,
    NeuralOpSubtract = 4,
    NeuralOpSmoothUnion = 5,
    NeuralOpSmoothIntersect = 6,
    NeuralOpSmoothSubtract = 7,
    NeuralOpAdd = 8,
    NeuralOpPolynomial = 9,
    NeuralOpPolynomialTemplate = 10
};
bool decodeNeuralNode(const AlgorithmData& alg, int nodeIndex, NeuralNodeInfo& out);
bool decodeNeuralDictEntry(const AlgorithmData& alg, int dictIndex, NeuralDictEntryInfo& out);
const char* neuralNodeKindName(int kind);
const char* neuralOpcodeName(int op);

struct CompressionMetadata {
    std::string sourcePath;
    std::string preset = "balanced";
    std::string algorithmName = "hybrid";
    int algorithmId = 0;
    int fieldGridDim = 0;
    double algorithmBuildTimeSec = 0.0;
    uint64_t storedFieldBytes = 0;
    uint64_t runtimeFieldBytes = 0;
    uint64_t keptBricks = 0;
    uint64_t keptDetailCells = 0;
    float bandWidth = 0.0f;
    float waveletThreshold = 0.0f;
    int waveletLevels = 0;
    // Recursive algorithm statistics
    uint64_t recursiveCoeffCount = 0;
    uint64_t recursiveModelBytes = 0;
    uint64_t recursiveModelDescriptorCount = 0;
    int recursiveCertifiedLeaves = 0;
    int recursiveClassifiedLeaves = 0;
    int recursiveBudgetLimitedLeaves = 0;
    int recursiveConstantNodes = 0;
    int recursiveLinearNodes = 0;
    int recursiveQuadraticNodes = 0;
    int recursiveSpectralNodes = 0;
    int recursiveExpressionNodes = 0;
    float recursiveBlendDelta = 0.0f;
    int recursiveQuantBits = 0;
    // Self-optimizing algorithm statistics
    uint64_t selfOptCoeffCount = 0;
    uint64_t selfOptModelBytes = 0;
    uint64_t selfOptDescriptorCount = 0;
    uint64_t selfOptCandidateEvaluations = 0;
    uint64_t selfOptParetoFrontierTotal = 0;
    uint64_t selfOptSharedBytesSaved = 0;
    int selfOptSharedNodes = 0;
    int selfOptTransformedNodes = 0;
    int selfOptSymmetrySkippedNodes = 0;
    int selfOptConstNodes = 0, selfOptLinearNodes = 0, selfOptQuadraticNodes = 0, selfOptSpectralNodes = 0;
    int selfOptWaveletNodes = 0, selfOptPrimitiveNodes = 0, selfOptComposedNodes = 0, selfOptExpressionNodes = 0;
    int selfOptLeafNodes = 0, selfOptSubdividedNodes = 0, selfOptGlobalCompared = 0, selfOptGlobalSubdivided = 0;
    int selfOptDepthLimited = 0, selfOptBudgetLimited = 0, selfOptClassifiedLeaves = 0;
    int selfOptBoundCertifiedNodes = 0, selfOptBoundEmpiricalNodes = 0;
    float selfOptFitTimeSec = 0.0f, selfOptOptimizeTimeSec = 0.0f;
    float selfOptSpectralPredMAE = 0.0f;
    int selfOptSpectralPredCount = 0;
    float selfOptBlendDelta = 0.0f;
    int selfOptQuantBits = 0;
    std::string selfOptGlobalStatus = "not_run";
    bool selfOptGlobalOptimized = false;
    bool selfOptBudgetExhausted = false;
    // Symbol dictionary algorithm statistics (format 1.4)
    uint64_t symbolDictBytes = 0;
    uint64_t symbolCoeffBytes = 0;
    uint64_t symbolDescriptorCount = 0;
    uint64_t symbolPatchCount = 0;
    uint64_t symbolCandidateEvals = 0;
    int symbolBlockSymbols = 0, symbolCosineSymbols = 0;
    int symbolBlockNodes = 0, symbolCosineNodes = 0, symbolResidualNodes = 0;
    int symbolFallbackBlockNodes = 0, symbolFallbackPolyNodes = 0;
    int symbolLeafNodes = 0, symbolSubdividedNodes = 0;
    int symbolDepthLimited = 0, symbolBudgetLimited = 0;
    int symbolClassifiedLeaves = 0, symbolBoundCertifiedNodes = 0, symbolBoundEmpiricalNodes = 0;
    int symbolPrunedSymbols = 0, symbolMergedSymbols = 0, symbolReassignedNodes = 0, symbolSplitSymbols = 0;
    int symbolResidualLayer1 = 0, symbolResidualLayer2 = 0, symbolResidualLayer3 = 0;
    float symbolFitTimeSec = 0.0f, symbolOptimizeTimeSec = 0.0f;
    float symbolBlendDelta = 0.0f, symbolEntropyBits = 0.0f;
    int symbolQuantBits = 0;
    std::string symbolOptimizationStatus = "not_run";
    bool symbolGlobalOptimized = false;
    bool symbolBudgetExhausted = false;
    // Neural evolutionary metadata (format 1.6)
    uint64_t neuralPrimitiveCount = 0;
    uint64_t neuralInstructionCount = 0;
    uint64_t neuralDictionaryEntries = 0;
    uint64_t neuralDictionaryRefs = 0;
    int neuralNodeCount = 0, neuralLeafNodes = 0, neuralSubdividedNodes = 0, neuralMaxDepth = 0;
    int neuralGenerationCount = 0, neuralPopulationSize = 0, neuralParetoCount = 0;
    double neuralTrainingTimeSec = 0.0;
    float neuralErrorMapMax = 0.0f, neuralGuidanceDelta = 0.0f;
    int neuralModelSource = 0, neuralQuantBits = 0;
    std::string neuralSelection = "balanced";
    std::string neuralModelFormat = "runtime-type14";
    std::string neuralCoordinateSystem = "normalized-y-up";
    // XDF statistics (format 1.7, FLDD evaluator type 15)
    uint64_t xdfPages = 0, xdfCells = 0, xdfInternalCells = 0, xdfLeafCells = 0;
    uint64_t xdfCoeffCount = 0, xdfCoeffWords = 0;
    int xdfQuantBits = 0, xdfMaxDepth = 0, xdfMaxLods = 0;
    int xdfClassifiedOutside = 0, xdfClassifiedInside = 0, xdfBudgetLimited = 0;
    float xdfBlendDelta = 0.0f, xdfMaxCertBound = 0.0f, xdfMaxLip = 0.0f, xdfEmpiricalMax = 0.0f;
    double xdfBuildTimeSec = 0.0;
    std::string coordinateSystem = "normalized-y-up";
    ObjectiveWeights weights;
    int maxPrimitivesRequested = 0;
    int maxLods = 0;
    int maxOctreeDepth = 0;
    double referenceBuildTimeSec = 0.0;
    double spectralTimeSec = 0.0;
    double symmetryTimeSec = 0.0;
    double primitiveDiscoveryTimeSec = 0.0;
    double octreeBuildTimeSec = 0.0;
    double residualFitTimeSec = 0.0;
    double errorBoundsTimeSec = 0.0;
    double validationTimeSec = 0.0;
    double totalCompressionTimeSec = 0.0;
    int primitiveCount = 0;
    int primitiveDefCount = 0;
    int exprNodeCount = 0;
    int octreeNodeCount = 0;
    int octreeLeafCount = 0;
    uint64_t residualRecordCount = 0;
    uint64_t residualBytes = 0;
    uint64_t octreeBytes = 0;
    uint64_t expressionBytes = 0;
    uint64_t totalCompressedBytes = 0;
    uint64_t referenceGridBytes = 0;
    uint64_t referenceSampleBytes = 0;
    uint64_t originalMeshBytes = 0;
    uint64_t uncompressedGridBytes = 0;
    int32_t sourceTriangles = 0;
    int32_t sourceVertices = 0;
    float compressionRatioVsGrid = 0.0f;
    float compressionRatioVsMesh = 0.0f;
    bool symmetryDetected = false;
    bool repetitionDetected = false;
    bool halfResidualsEnabled = false;
    bool halfResidualsValidated = false;
    bool transitionSafe = false;
    bool targetSatisfiedFinest = false;
    std::string feasibilityNotes;
    std::string thresholdReport;
    std::string validationReportText;
    std::vector<std::string> stageReport;
    bool progressive = false;
    int availableLods = 0;
};

struct CompressedAsset {
    static constexpr uint32_t kFormatVersion = 1;
    std::string magic = "SDFC";

    AABB originalBounds;
    AABB normalizedBounds;
    Vec3 originalCenter{};
    float normalizationScale = 1.0f;
    Vec3 rootMin{-0.62f, -0.62f, -0.62f};
    Vec3 rootMax{0.62f, 0.62f, 0.62f};
    float rootHalf = 0.62f;
    int maxLods = 0;
    int maxOctreeDepth = 0;
    std::vector<int> lodDepth;

    Expression expr;
    OctreeData octree;
    AlgorithmData alg;
    SymmetryInfo symmetry;
    SpectralInfo spectral;
    CodecMetadata codec;
    CompressionMetadata meta;
    ValidationMetrics validation;
    std::vector<ValidationMetrics> perLodMetrics;

    std::vector<SurfaceSample> refSurfaceSamples;
    bool hasReferenceSamples = false;
    std::vector<float> refGrid;
    int refGridDim = 0;
    Vec3 refGridMin{}, refGridMax{};
    bool hasReferenceGrid = false;
    bool transitionSafe = false;

    uint64_t serializedSizeEstimate() const;
    std::vector<GpuNode> packGpuNodes() const;
    void packExpressionBuffers(std::vector<GpuPrimDef>& defs, std::vector<GpuPrimInstance>& insts, std::vector<GpuExprInst>& ops) const;
};

// Packing helpers
GpuPrimDef toGpuPrimDef(const PrimitiveDef& d);
GpuPrimInstance toGpuPrimInstance(const PrimitiveInstance& i);
GpuExprInst toGpuExprInst(const ExprInstr& op);

} // namespace sdfc
