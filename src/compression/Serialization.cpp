#include "Serialization.hpp"
#include "Algorithms.hpp"
#include "Codec.hpp"
#include "../core/Util.hpp"
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <cmath>

namespace sdfc {

// Separate bit-exact helpers (the public floatToHalf above is kept for convenience; these
// return/accept raw half bit patterns).
uint16_t encodeHalfBits(float f) {
    union { float f; uint32_t u; } v; v.f = f;
    uint32_t x = v.u;
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t m = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) m++;
        return (uint16_t)(sign | m);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    } else {
        uint32_t m = mant + 0x1000u;
        if (m & 0x800000u) { m = 0; exp++; }
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | ((uint32_t)exp << 10) | (m >> 13));
    }
}
float decodeHalfBits(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } v; v.u = out;
    return v.f;
}


namespace {

struct Writer {
    std::vector<uint8_t> buf;
    void bytes(const void* p, size_t n) { const uint8_t* b = (const uint8_t*)p; buf.insert(buf.end(), b, b + n); }
    void u32(uint32_t v) { bytes(&v, 4); }
    void i32(int32_t v) { bytes(&v, 4); }
    void f32(float v) { bytes(&v, 4); }
    void f64(double v) { bytes(&v, 8); }
    void u64(uint64_t v) { bytes(&v, 8); }
    void str(const std::string& s) { u32((uint32_t)s.size()); bytes(s.data(), s.size()); }
    void vec3(const Vec3& v) { f32(v.x); f32(v.y); f32(v.z); }
    void section(uint32_t tag, uint32_t ver, const std::vector<uint8_t>& payload) {
        u32(tag); u32(ver); u64(payload.size()); bytes(payload.data(), payload.size());
    }
};

struct Reader {
    const uint8_t* data; size_t size; size_t pos = 0;
    bool need(size_t n) { return pos + n <= size; }
    bool bytes(void* dst, size_t n) { if (!need(n)) return false; std::memcpy(dst, data + pos, n); pos += n; return true; }
    bool u32(uint32_t& v) { return bytes(&v, 4); }
    bool i32(int32_t& v) { return bytes(&v, 4); }
    bool f32(float& v) { return bytes(&v, 4); }
    bool f64(double& v) { return bytes(&v, 8); }
    bool u64(uint64_t& v) { return bytes(&v, 8); }
    bool str(std::string& s) { uint32_t n; if (!u32(n) || n > 1u << 20) return false; if (!need(n)) return false; s.assign((const char*)data + pos, n); pos += n; return true; }
    bool vec3(Vec3& v) { return f32(v.x) && f32(v.y) && f32(v.z); }
};

uint32_t crc32(const uint8_t* data, size_t n) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int)(crc & 1u)));
    }
    return ~crc;
}

enum SectionTag : uint32_t {
    TagInfo = 0x494E464F, TagExpr = 0x45585052, TagOctree = 0x4F435452,
    TagBounds = 0x424E4453, TagMeta = 0x4D455441, TagValid = 0x56414C49,
    TagRefSurf = 0x52534643, TagRefGrid = 0x52475244, TagField = 0x464C4444,
    TagCdec = 0x43444543, TagEnd = 0x454E4421
};

std::vector<uint8_t> makeInfo(const CompressedAsset& a) {
    Writer w;
    w.u32(kAssetFormatVersion);
    w.vec3(a.originalBounds.bmin); w.vec3(a.originalBounds.bmax);
    w.vec3(a.normalizedBounds.bmin); w.vec3(a.normalizedBounds.bmax);
    w.vec3(a.originalCenter); w.f32(a.normalizationScale);
    w.vec3(a.rootMin); w.vec3(a.rootMax); w.f32(a.rootHalf);
    w.i32(a.maxLods); w.i32(a.maxOctreeDepth);
    for (int i = 0; i < kMaxLods; ++i) w.i32(i < (int)a.lodDepth.size() ? a.lodDepth[i] : 0);
    // symmetry
    const auto& s = a.symmetry;
    w.u32(s.enabled ? 1 : 0); w.u32(s.rotational ? 1 : 0); w.u32(s.reflection ? 1 : 0);
    w.u32(s.translationPeriodic ? 1 : 0); w.u32(s.repetitionDetected ? 1 : 0);
    w.vec3(s.mirrorNormal); w.f32(s.mirrorOffset); w.vec3(s.rotationAxis); w.u32(s.rotationCount);
    w.vec3(s.period); w.f32(s.symmetryError); w.f32(s.threshold);
    w.u32(s.repetitionTranslation ? 1 : 0); w.u32(s.repetitionRadial ? 1 : 0); w.u32(s.repetitionGrid ? 1 : 0);
    w.u32(s.repetitionComponents ? 1 : 0); w.u32(s.repeatedComponentCount); w.f32(s.repetitionError);
    w.u32(s.foldApplied ? 1 : 0);
    // spectral
    const auto& sp = a.spectral;
    w.u32(sp.enabled ? 1 : 0); w.u32(sp.fftComputed ? 1 : 0); w.u32(sp.waveletComputed ? 1 : 0);
    w.i32(sp.gridSize); w.f32(sp.spectralCentroid); w.f32(sp.highFreqRatio); w.f32(sp.lowFreqRatio);
    w.f32(sp.anisotropy); w.f32(sp.dominantFreqX); w.f32(sp.dominantFreqY); w.f32(sp.dominantFreqZ);
    for (int i = 0; i < 5; ++i) w.f32(sp.waveletEnergy[i]);
    w.f32(sp.meanDetailScore); w.f32(sp.compressionGuidanceWeight); w.f32(sp.fftTimeMs); w.f32(sp.waveletTimeMs);
    w.u32(a.transitionSafe ? 1 : 0);
    w.u32(a.hasReferenceSamples ? 1 : 0); w.u32(a.hasReferenceGrid ? 1 : 0); w.i32(a.refGridDim);
    w.vec3(a.refGridMin); w.vec3(a.refGridMax);
    return w.buf;
}

std::vector<uint8_t> makeExpr(const CompressedAsset& a) {
    Writer w;
    w.u32((uint32_t)a.expr.defs.size());
    for (auto& d : a.expr.defs) { w.u32((uint32_t)d.type); for (int i = 0; i < 8; ++i) w.f32(d.p[i]); }
    w.u32((uint32_t)a.expr.insts.size());
    for (auto& i : a.expr.insts) {
        w.u32(i.primDef); w.u32(i.foldFlags);
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) w.f32(i.invRot.m[r][c]);
        w.vec3(i.invTrans); w.f32(i.distScale);
        for (int k = 0; k < 4; ++k) w.f32(i.foldParams[k]);
    }
    w.u32((uint32_t)a.expr.ops.size());
    for (auto& o : a.expr.ops) { w.u32((uint32_t)o.op); w.u32(o.arg); w.f32(o.k); }
    return w.buf;
}

std::vector<uint8_t> makeOctree(const CompressedAsset& a) {
    Writer w;
    w.u32((uint32_t)a.octree.nodes.size());
    w.u32((uint32_t)a.octree.residuals.size());
    w.u32((uint32_t)a.octree.maxLods);
    for (int i = 0; i < kMaxLods; ++i) w.i32(i < (int)a.octree.lodDepth.size() ? a.octree.lodDepth[i] : 0);
    float rootSide = std::max(a.rootMax.x - a.rootMin.x, 1e-6f);
    for (auto& n : a.octree.nodes) {
        int depth = std::max(n.depth, 0);
        float cellSize = rootSide / (float)(1 << std::min(depth, 9));
        int ix = (int)std::lround((n.center.x - n.half - a.rootMin.x) / cellSize);
        int iy = (int)std::lround((n.center.y - n.half - a.rootMin.y) / cellSize);
        int iz = (int)std::lround((n.center.z - n.half - a.rootMin.z) / cellSize);
        ix = std::clamp(ix, 0, 1023); iy = std::clamp(iy, 0, 1023); iz = std::clamp(iz, 0, 1023);
        uint32_t packed = (uint32_t)ix | ((uint32_t)iy << 10) | ((uint32_t)iz << 20);
        w.u32(packed);
        w.i32(depth);
        w.u32(n.flags);
        w.i32(n.parent); w.i32(n.firstChild); w.i32(n.residualIndex);
        w.i32(n.maxAvailableLod); w.i32(n.primitiveCount); w.i32(n.explanation);
        float stats[8] = {n.gradientMagMean, n.gradientMagMax, n.curvatureMean, n.curvatureMax,
                          n.waveletDetail, n.surfaceProximity, n.fitErrorBefore, n.fitErrorAfter};
        for (int k = 0; k < 8; ++k) { uint16_t h = encodeHalfBits(stats[k]); w.bytes(&h, 2); }
    }
    bool half = a.meta.halfResidualsEnabled;
    w.u32(half ? 1u : 0u);
    for (auto& r : a.octree.residuals) {
        if (half) { for (int k = 0; k < 8; ++k) { uint16_t h = encodeHalfBits(r.c[k]); w.bytes(&h, 2); } }
        else { for (int k = 0; k < 8; ++k) w.f32(r.c[k]); }
    }
    return w.buf;
}

std::vector<uint8_t> makeBounds(const CompressedAsset& a) {
    Writer w;
    w.u32((uint32_t)a.octree.errorBounds.size());
    w.u32((uint32_t)a.octree.rmsErrors.size());
    for (float f : a.octree.errorBounds) w.f32(f);
    w.u32(1u); // rms stored as half precision (for UI/statistics only; error bounds stay FP32)
    for (float f : a.octree.rmsErrors) { uint16_t h = encodeHalfBits(f); w.bytes(&h, 2); }
    return w.buf;
}

std::vector<uint8_t> makeMeta(const CompressedAsset& a) {
    Writer w;
    const auto& m = a.meta;
    w.str(m.sourcePath); w.str(m.preset); w.str(m.coordinateSystem);
    w.f32(m.weights.geometry); w.f32(m.weights.normal); w.f32(m.weights.topology); w.f32(m.weights.memory); w.f32(m.weights.evaluation);
    w.i32(m.maxPrimitivesRequested); w.i32(m.maxLods); w.i32(m.maxOctreeDepth);
    w.f64(m.referenceBuildTimeSec); w.f64(m.spectralTimeSec); w.f64(m.symmetryTimeSec); w.f64(m.primitiveDiscoveryTimeSec);
    w.f64(m.octreeBuildTimeSec); w.f64(m.residualFitTimeSec); w.f64(m.errorBoundsTimeSec); w.f64(m.validationTimeSec); w.f64(m.totalCompressionTimeSec);
    w.i32(m.primitiveCount); w.i32(m.primitiveDefCount); w.i32(m.exprNodeCount); w.i32(m.octreeNodeCount); w.i32(m.octreeLeafCount);
    w.u64(m.residualRecordCount); w.u64(m.residualBytes); w.u64(m.octreeBytes); w.u64(m.expressionBytes);
    w.u64(m.totalCompressedBytes); w.u64(m.referenceGridBytes); w.u64(m.referenceSampleBytes);
    w.u64(m.originalMeshBytes); w.u64(m.uncompressedGridBytes); w.i32(m.sourceTriangles); w.i32(m.sourceVertices);
    w.f32(m.compressionRatioVsGrid); w.f32(m.compressionRatioVsMesh);
    w.u32(m.symmetryDetected ? 1 : 0); w.u32(m.repetitionDetected ? 1 : 0);
    w.u32(m.halfResidualsEnabled ? 1 : 0); w.u32(m.halfResidualsValidated ? 1 : 0);
    w.u32(m.transitionSafe ? 1 : 0); w.u32(m.targetSatisfiedFinest ? 1 : 0);
    w.str(m.feasibilityNotes); w.str(m.thresholdReport);
    w.str(m.validationReportText);
    w.u32((uint32_t)m.stageReport.size());
    for (auto& s : m.stageReport) w.str(s);
    w.i32(m.progressive ? 1 : 0); w.i32(m.availableLods);
    w.str(m.algorithmName); w.i32(m.algorithmId); w.i32(m.fieldGridDim); w.f64(m.algorithmBuildTimeSec);
    w.u64(m.storedFieldBytes); w.u64(m.runtimeFieldBytes); w.u64(m.keptBricks); w.u64(m.keptDetailCells);
    w.f32(m.bandWidth); w.f32(m.waveletThreshold); w.i32(m.waveletLevels);
    w.u64(m.recursiveCoeffCount); w.u64(m.recursiveModelBytes); w.u64(m.recursiveModelDescriptorCount);
    w.i32(m.recursiveCertifiedLeaves); w.i32(m.recursiveClassifiedLeaves); w.i32(m.recursiveBudgetLimitedLeaves);
    w.i32(m.recursiveConstantNodes); w.i32(m.recursiveLinearNodes); w.i32(m.recursiveQuadraticNodes);
    w.i32(m.recursiveSpectralNodes); w.i32(m.recursiveExpressionNodes);
    w.f32(m.recursiveBlendDelta); w.i32(m.recursiveQuantBits);
    // self-optimizing metadata (format 1.3)
    w.u64(m.selfOptCoeffCount); w.u64(m.selfOptModelBytes); w.u64(m.selfOptDescriptorCount);
    w.u64(m.selfOptCandidateEvaluations); w.u64(m.selfOptParetoFrontierTotal); w.u64(m.selfOptSharedBytesSaved);
    w.i32(m.selfOptSharedNodes); w.i32(m.selfOptTransformedNodes); w.i32(m.selfOptSymmetrySkippedNodes);
    w.i32(m.selfOptConstNodes); w.i32(m.selfOptLinearNodes); w.i32(m.selfOptQuadraticNodes); w.i32(m.selfOptSpectralNodes);
    w.i32(m.selfOptWaveletNodes); w.i32(m.selfOptPrimitiveNodes); w.i32(m.selfOptComposedNodes); w.i32(m.selfOptExpressionNodes);
    w.i32(m.selfOptLeafNodes); w.i32(m.selfOptSubdividedNodes); w.i32(m.selfOptGlobalCompared); w.i32(m.selfOptGlobalSubdivided);
    w.i32(m.selfOptDepthLimited); w.i32(m.selfOptBudgetLimited); w.i32(m.selfOptClassifiedLeaves);
    w.i32(m.selfOptBoundCertifiedNodes); w.i32(m.selfOptBoundEmpiricalNodes); w.i32(m.selfOptSpectralPredCount);
    w.f32(m.selfOptFitTimeSec); w.f32(m.selfOptOptimizeTimeSec); w.f32(m.selfOptSpectralPredMAE); w.f32(m.selfOptBlendDelta);
    w.i32(m.selfOptQuantBits);
    w.str(m.selfOptGlobalStatus);
    w.u32(m.selfOptGlobalOptimized ? 1u : 0u); w.u32(m.selfOptBudgetExhausted ? 1u : 0u);
    // symbol dictionary metadata (format 1.4)
    w.u64(m.symbolDictBytes); w.u64(m.symbolCoeffBytes); w.u64(m.symbolDescriptorCount);
    w.u64(m.symbolPatchCount); w.u64(m.symbolCandidateEvals);
    w.i32(m.symbolBlockSymbols); w.i32(m.symbolCosineSymbols);
    w.i32(m.symbolBlockNodes); w.i32(m.symbolCosineNodes); w.i32(m.symbolResidualNodes);
    w.i32(m.symbolFallbackBlockNodes); w.i32(m.symbolFallbackPolyNodes);
    w.i32(m.symbolLeafNodes); w.i32(m.symbolSubdividedNodes);
    w.i32(m.symbolDepthLimited); w.i32(m.symbolBudgetLimited);
    w.i32(m.symbolClassifiedLeaves); w.i32(m.symbolBoundCertifiedNodes); w.i32(m.symbolBoundEmpiricalNodes);
    w.i32(m.symbolPrunedSymbols); w.i32(m.symbolMergedSymbols); w.i32(m.symbolReassignedNodes); w.i32(m.symbolSplitSymbols);
    w.i32(m.symbolResidualLayer1); w.i32(m.symbolResidualLayer2); w.i32(m.symbolResidualLayer3);
    w.f32(m.symbolFitTimeSec); w.f32(m.symbolOptimizeTimeSec); w.f32(m.symbolBlendDelta); w.f32(m.symbolEntropyBits);
    w.i32(m.symbolQuantBits);
    w.str(m.symbolOptimizationStatus);
    w.u32(m.symbolGlobalOptimized ? 1u : 0u); w.u32(m.symbolBudgetExhausted ? 1u : 0u);
    // neural evolutionary metadata (format 1.6; appended for backward-compatible reads)
    w.u64(m.neuralPrimitiveCount); w.u64(m.neuralInstructionCount);
    w.u64(m.neuralDictionaryEntries); w.u64(m.neuralDictionaryRefs);
    w.i32(m.neuralNodeCount); w.i32(m.neuralLeafNodes); w.i32(m.neuralSubdividedNodes); w.i32(m.neuralMaxDepth);
    w.i32(m.neuralGenerationCount); w.i32(m.neuralPopulationSize); w.i32(m.neuralParetoCount);
    w.f64(m.neuralTrainingTimeSec); w.f32(m.neuralErrorMapMax); w.f32(m.neuralGuidanceDelta);
    w.i32(m.neuralModelSource); w.i32(m.neuralQuantBits);
    w.str(m.neuralSelection); w.str(m.neuralModelFormat); w.str(m.neuralCoordinateSystem);
    // XDF metadata (format 1.7; appended for backward-compatible reads)
    w.u64(m.xdfPages); w.u64(m.xdfCells); w.u64(m.xdfInternalCells); w.u64(m.xdfLeafCells);
    w.u64(m.xdfCoeffCount); w.u64(m.xdfCoeffWords);
    w.i32(m.xdfQuantBits); w.i32(m.xdfMaxDepth); w.i32(m.xdfMaxLods);
    w.i32(m.xdfClassifiedOutside); w.i32(m.xdfClassifiedInside); w.i32(m.xdfBudgetLimited);
    w.f32(m.xdfBlendDelta); w.f32(m.xdfMaxCertBound); w.f32(m.xdfMaxLip); w.f32(m.xdfEmpiricalMax);
    w.f64(m.xdfBuildTimeSec);
    return w.buf;
}

void writeMetrics(Writer& w, const ValidationMetrics& m) {
    w.f32(m.sdfRms); w.f32(m.sdfMae); w.f32(m.sdfMax);
    w.f32(m.surfaceMeanDisp); w.f32(m.surfaceRmsDisp); w.f32(m.surfaceMaxDisp); w.f32(m.surfaceHausdorffApprox);
    w.f32(m.normalMeanDeg); w.f32(m.normalRmsDeg); w.f32(m.normalMaxDeg);
    w.f32(m.gradMagMeanDev); w.f32(m.gradMagMax);
    w.f32(m.signMismatchFrac); w.f32(m.occupancyIoU);
    w.i32(m.refComponents); w.i32(m.compComponents); w.i32(m.missingComponents); w.i32(m.extraComponents);
    w.f32(m.thinFeatureRecall);
    w.f32(m.evalTimeUs); w.i32(m.exprNodes); w.i32(m.residualAccesses); w.i32(m.octreeTraversalSteps);
    w.f32(m.rayHitRate); w.f32(m.rayAvgSteps); w.i32(m.rayConverged); w.i32(m.rayTotal);
    w.f32(m.memoryBandwidthMB);
    w.u32(m.thresholdSatisfied ? 1 : 0); w.str(m.thresholdReport);
}
bool readMetrics(Reader& r, ValidationMetrics& m) {
    return r.f32(m.sdfRms) && r.f32(m.sdfMae) && r.f32(m.sdfMax) &&
           r.f32(m.surfaceMeanDisp) && r.f32(m.surfaceRmsDisp) && r.f32(m.surfaceMaxDisp) && r.f32(m.surfaceHausdorffApprox) &&
           r.f32(m.normalMeanDeg) && r.f32(m.normalRmsDeg) && r.f32(m.normalMaxDeg) &&
           r.f32(m.gradMagMeanDev) && r.f32(m.gradMagMax) &&
           r.f32(m.signMismatchFrac) && r.f32(m.occupancyIoU) &&
           r.i32(m.refComponents) && r.i32(m.compComponents) && r.i32(m.missingComponents) && r.i32(m.extraComponents) &&
           r.f32(m.thinFeatureRecall) &&
           r.f32(m.evalTimeUs) && r.i32(m.exprNodes) && r.i32(m.residualAccesses) && r.i32(m.octreeTraversalSteps) &&
           r.f32(m.rayHitRate) && r.f32(m.rayAvgSteps) && r.i32(m.rayConverged) && r.i32(m.rayTotal) &&
           r.f32(m.memoryBandwidthMB) &&
           ([&]() { uint32_t t; if (!r.u32(t)) return false; m.thresholdSatisfied = t != 0; return r.str(m.thresholdReport); })();
}

std::vector<uint8_t> makeValid(const CompressedAsset& a) {
    Writer w;
    writeMetrics(w, a.validation);
    w.u32((uint32_t)a.perLodMetrics.size());
    for (auto& m : a.perLodMetrics) writeMetrics(w, m);
    return w.buf;
}

std::vector<uint8_t> makeRefSurf(const CompressedAsset& a) {
    Writer w;
    w.u32((uint32_t)a.refSurfaceSamples.size());
    for (auto& s : a.refSurfaceSamples) {
        w.vec3(s.position); w.f32(s.pad0); w.vec3(s.normal); w.f32(s.pad1);
    }
    return w.buf;
}

std::vector<uint8_t> makeRefGrid(const CompressedAsset& a) {
    Writer w;
    w.i32(a.refGridDim); w.vec3(a.refGridMin); w.vec3(a.refGridMax);
    w.u32((uint32_t)a.refGrid.size());
    for (float f : a.refGrid) w.f32(f);
    return w.buf;
}

std::vector<uint8_t> makeField(const CompressedAsset& a) {
    Writer w;
    const auto& g = a.alg;
    // New cache-backed codecs serialise the compact on-disk payload (diskWords) and reconstruct
    // their runtime cache deterministically on load. Legacy evaluator layouts keep gpuWords.
    const std::vector<uint32_t>& payloadWords = !g.diskWords.empty() ? g.diskWords : g.gpuWords;
    w.u32((uint32_t)g.algorithm);
    w.u32((uint32_t)g.evaluatorType);
    w.i32(g.gridDim);
    w.vec3(g.gridMin); w.vec3(g.gridMax);
    w.f32(g.bandWidth); w.i32(g.bandBlock); w.i32(g.bandBricksAxis);
    w.i32(g.waveletLevels); w.f32(g.waveletThreshold);
    w.u64(g.keptBricks); w.u64(g.keptDetailCells);
    w.u64(g.storedFieldBytes); w.u64(g.runtimeFieldBytes);
    uint32_t gpuWordCount = (uint32_t)payloadWords.size();
    bool zlibMode = g.zlibStored && payloadWords.size() >= (size_t)kAlgHeaderWords && g.diskWords.empty();
    w.u32(zlibMode ? 1u : 0u);
    w.u32(gpuWordCount);
    w.u32((uint32_t)kAlgHeaderWords);
    for (int i = 0; i < kAlgHeaderWords && i < (int)payloadWords.size(); ++i) w.u32(payloadWords[i]);
    if (zlibMode) {
        uint32_t payloadWordsCount = gpuWordCount > (uint32_t)kAlgHeaderWords ? gpuWordCount - kAlgHeaderWords : 0;
        w.u32(payloadWordsCount);
        w.u32((uint32_t)g.compressedBlob.size());
        w.bytes(g.compressedBlob.data(), g.compressedBlob.size());
    } else {
        for (size_t i = kAlgHeaderWords; i < payloadWords.size(); ++i) w.u32(payloadWords[i]);
    }
    return w.buf;
}

std::vector<uint8_t> makeCdec(const CompressedAsset& a) {
    Writer w;
    const auto& c = a.codec;
    w.str(codecRegistryVersion());
    w.i32(c.evaluatorType);
    w.str(c.codecName);
    w.u64(c.diskBytes); w.u64(c.runtimeBytes); w.u64(c.descriptorBytes); w.u64(c.payloadBytes);
    w.u64(c.poolWords); w.u64(c.blockCount);
    w.i32(c.quantBits); w.i32(c.blockSize); w.i32(c.maxLods); w.i32(c.layerCount); w.i32(c.maxRank);
    w.str(c.transform); w.str(c.wavelet); w.str(c.boundaryMode); w.str(c.textureFormat); w.str(c.runtimeMode);
    w.u32(c.bc4UnormSupported ? 1u : 0u); w.u32(c.bc4SnormSupported ? 1u : 0u); w.u32(c.formatFallbackUsed ? 1u : 0u);
    for (int i = 0; i < 5; ++i) w.i32(c.predictorUses[i]);
    w.i32(c.rleBlocks); w.i32(c.sparseBlocks);
    w.i32(c.adaptiveRegionsAnalyzed); w.i32(c.adaptiveLeaves); w.i32(c.adaptiveSubdivided);
    w.i32(c.adaptiveBudgetLimited); w.i32(c.adaptiveDepthLimited); w.i32(c.adaptiveFallbackRegions);
    w.i32(c.adaptiveCandidateCount); w.u64(c.adaptiveCandidateEvals); w.u64(c.adaptiveParetoTotal);
    for (int i = 0; i < 10; ++i) w.i32(c.adaptiveCodecCounts[i]);
    w.u64(c.adaptiveDictionaryEntries); w.u64(c.adaptiveDictionaryBytes);
    w.u64(c.adaptiveDescriptorBytes); w.u64(c.adaptivePoolBytes); w.u64(c.adaptiveRuntimeBytes);
    w.i32(c.adaptiveAssignedAfterOptimization);
    w.f64(c.adaptiveSearchTimeSec); w.f64(c.adaptiveOptimizeTimeSec);
    w.f32(c.adaptiveBestError); w.f32(c.adaptiveEstEvalCost);
    w.str(c.adaptiveStatus);
    // neural evolutionary metadata (format 1.6; appended for backward-compatible reads)
    w.i32(c.neuralNodes); w.i32(c.neuralPrimitives); w.i32(c.neuralInstructions);
    w.i32(c.neuralDictionaryEntries); w.i32(c.neuralDictionaryRefs);
    w.i32(c.neuralExpressionTrees); w.i32(c.neuralResidualNodes);
    w.i32(c.neuralLeaves); w.i32(c.neuralSubdivided); w.i32(c.neuralMaxDepth);
    w.i32(c.neuralCandidateCount); w.i32(c.neuralParetoCount);
    w.i32(c.neuralGenerationCount); w.i32(c.neuralPopulationSize);
    w.f64(c.neuralTrainingTimeSec); w.f32(c.neuralErrorMapMax); w.f32(c.neuralGuidanceDelta);
    w.i32(c.neuralModelSource);
    w.str(c.neuralSelection); w.str(c.neuralModelFormat); w.str(c.neuralCoordinateSystem);
    // XDF codec metadata (format 1.7; appended for backward-compatible reads)
    w.u64(c.xdfPages); w.u64(c.xdfCells); w.u64(c.xdfInternalCells); w.u64(c.xdfLeafCells);
    w.u64(c.xdfCoeffCount); w.u64(c.xdfCoeffWords);
    w.i32(c.xdfQuantBits); w.i32(c.xdfMaxDepth); w.i32(c.xdfMaxLods);
    w.i32(c.xdfClassifiedOutside); w.i32(c.xdfClassifiedInside); w.i32(c.xdfBudgetLimited);
    w.f32(c.xdfBlendDelta); w.f32(c.xdfMaxCertBound); w.f32(c.xdfMaxLip); w.f32(c.xdfEmpiricalMax);
    w.f64(c.xdfBuildTimeSec);
    return w.buf;
}

} // namespace

bool saveAsset(const std::string& path, const CompressedAsset& asset, std::string* errorOut) {
    try {
        Writer w;
        const char magic[4] = {'S','D','F','C'};
        w.bytes(magic, 4);
        w.u32(kAssetFormatVersion);
        w.u32(0); // flags
        w.u32(0); // checksum placeholder
        w.u32(0); // section count placeholder
        size_t headerPos = 0;
        w.section(TagInfo, 1, makeInfo(asset));
        w.section(TagExpr, 1, makeExpr(asset));
        w.section(TagOctree, 1, makeOctree(asset));
        w.section(TagBounds, 1, makeBounds(asset));
        w.section(TagMeta, 1, makeMeta(asset));
        if (!asset.perLodMetrics.empty() || true) w.section(TagValid, 1, makeValid(asset));
        if (asset.hasReferenceSamples) w.section(TagRefSurf, 1, makeRefSurf(asset));
        if (asset.hasReferenceGrid) w.section(TagRefGrid, 1, makeRefGrid(asset));
        if (!asset.alg.gpuWords.empty() && asset.alg.evaluatorType != 0) w.section(TagField, 1, makeField(asset));
        if (asset.codec.present) w.section(TagCdec, 1, makeCdec(asset));
        std::vector<uint8_t> endPayload;
        w.section(TagEnd, 1, endPayload);
        // Count sections and patch header
        uint32_t sections = 0;
        size_t p = 20;
        while (p + 16 <= w.buf.size()) {
            uint32_t tag; uint64_t len;
            std::memcpy(&tag, &w.buf[p], 4);
            std::memcpy(&len, &w.buf[p + 8], 8);
            p += 16 + (size_t)len;
            sections++;
            if (tag == TagEnd) break;
        }
        std::memcpy(&w.buf[16], &sections, 4);
        uint32_t crc = crc32(w.buf.data() + 20, w.buf.size() - 20);
        std::memcpy(&w.buf[12], &crc, 4);
        std::ofstream f(path, std::ios::binary);
        if (!f) { if (errorOut) *errorOut = "cannot open output file: " + path; return false; }
        f.write((const char*)w.buf.data(), (std::streamsize)w.buf.size());
        if (!f) { if (errorOut) *errorOut = "failed writing file: " + path; return false; }
        LOGI("Saved compressed asset %s (%zu bytes, %u sections)", path.c_str(), w.buf.size(), sections);
        return true;
    } catch (const std::exception& e) {
        if (errorOut) *errorOut = e.what();
        return false;
    }
}

bool validateSelfOptimizingPayload(const CompressedAsset& asset, std::string* errorOut) {
    auto fail = [&](const std::string& msg) { if (errorOut) *errorOut = "invalid self-optimizing FLDD payload: " + msg; return false; };
    auto bitsToFloat = [](uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
    const auto& w = asset.alg.gpuWords;
    const int N = (int)asset.octree.nodes.size();
    if (w.size() < 16) return fail("truncated header");
    if (w[0] != 6u) return fail("evaluator type mismatch");
    if ((int)w[1] != 16) return fail("descriptor base must be 16");
    if ((int)w[3] != N) return fail("node count mismatch");
    if ((int)w[6] != 0) return fail("root index must be 0");
    if ((int)w[7] > 8) return fail("max depth out of range");
    int quantBits = (int)w[5];
    if (quantBits != 8 && quantBits != 16 && quantBits != 32) return fail("invalid quantization bits");
    int descBase = (int)w[1];
    int coeffBase = (int)w[2];
    if (coeffBase != descBase + 10 * N) return fail("coefficient base does not follow descriptors");
    if (N <= 0 || (size_t)coeffBase > w.size()) return fail("descriptor/coefficient pool exceeds payload");
    const int per = quantBits == 32 ? 1 : (quantBits == 16 ? 2 : 4);
    int usedExpression = 0;
    uint64_t totalCoeffCount = 0;
    for (int i = 0; i < N; ++i) {
        const auto& node = asset.octree.nodes[i];
        if (i == 0) { if (node.parent != -1) return fail("root has a parent"); }
        else {
            if (node.parent < 0 || node.parent >= i) return fail("invalid/cyclic parent reference");
        }
        if (node.firstChild >= 0) {
            if (node.firstChild + 7 >= N) return fail("child range exceeds node array");
        } else {
            if (node.depth > (int)w[7]) return fail("node depth exceeds header max depth");
        }
        if (node.depth < 0 || node.depth > 8) return fail("node depth out of range");
        size_t base = (size_t)descBase + (size_t)i * 10;
        if (base + 9 >= w.size()) return fail("truncated descriptor");
        uint32_t w0 = w[base + 0];
        int type = (int)(w0 & 0xFFu);
        uint32_t flags = (w0 >> 8) & 0xFFFFFFu;
        if (type < 0 || type > 7) return fail("invalid representation type identifier");
        int transform = (int)((flags >> 8) & 7u);
        if (transform != 0 && !(type == 0 || type == 1 || type == 2 || type == 3 || type == 6)) return fail("invalid transform mask for model type");
        int offset = (int)w[base + 1];
        int count = (int)w[base + 2];
        float step = bitsToFloat(w[base + 3]);
        float lip = bitsToFloat(w[base + 4]);
        uint32_t aux = w[base + 5];
        float cert = bitsToFloat(w[base + 6]);
        float emp = bitsToFloat(w[base + 7]);
        float evalCost = bitsToFloat(w[base + 8]);
        if (!std::isfinite(step) || step <= 0.0f) return fail("invalid quantization step");
        if (!std::isfinite(lip) || lip < -1e-4f) return fail("invalid Lipschitz bound");
        if (!std::isfinite(cert) || !std::isfinite(emp) || !std::isfinite(evalCost)) return fail("non-finite error/evaluation metadata");
        if (cert < -1e-6f || emp < -1e-6f) return fail("negative error bound");
        if ((flags & SelfFlagCertifiedError) && cert + 1e-4f < emp) return fail("certified bound below empirical error");
        int maxCount = 0;
        switch (type) {
            case SelfModelConstant: maxCount = 1; break;
            case SelfModelLinear: maxCount = 4; break;
            case SelfModelQuadratic: maxCount = 10; break;
            case SelfModelSpectral: maxCount = 27; if ((aux & ~((1u << 27) - 1u)) != 0u) return fail("invalid spectral mode mask"); break;
            case SelfModelExpression: maxCount = 0; usedExpression++; break;
            case SelfModelPrimitive: maxCount = 13; if (int(aux & 0xFu) > 8) return fail("invalid primitive identifier"); break;
            case SelfModelWavelet: maxCount = 8; if ((aux & ~0xFFu) != 0u) return fail("invalid wavelet coefficient mask"); break;
            case SelfModelComposed: maxCount = 27; {
                int op = int(aux & 0x7u), t1 = int((aux >> 4) & 0xFu), t2 = int((aux >> 8) & 0xFu);
                if (op > 4 || t1 > 8 || t2 > 8) return fail("invalid composed primitive metadata");
                break;
            }
        }
        if (count < 0 || count > maxCount) return fail("invalid parameter count for representation type");
        if (count > 0) {
            int wordsNeeded = (count + per - 1) / per;
            if (offset < coeffBase || (size_t)offset + (size_t)wordsNeeded > w.size()) return fail("coefficient range out of bounds");
        }
        totalCoeffCount += (uint64_t)count;
    }
    if (totalCoeffCount != (uint64_t)w[8]) return fail("total coefficient count mismatch");
    if (usedExpression > 0 && asset.expr.empty()) return fail("expression model present without expression graph");
    if ((int)w[11] != 0 && asset.expr.empty()) return fail("usesExpression flag without expression graph");
    return true;
}

bool validateSymbolPayload(const CompressedAsset& asset, std::string* errorOut) {
    auto fail = [&](const std::string& msg) { if (errorOut) *errorOut = "invalid symbol FLDD payload: " + msg; return false; };
    auto fbits = [](uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
    const auto& w = asset.alg.gpuWords;
    const int N = (int)asset.octree.nodes.size();
    if (w.size() < 16) return fail("truncated header");
    if (w[0] != 7u) return fail("evaluator type mismatch");
    int descBase = (int)w[1];
    int dictBase = (int)w[2];
    int nodeCount = (int)w[3];
    int dictCount = (int)w[9];
    int coeffBase = (int)w[8];
    int quantBits = (int)w[5];
    if (descBase != 16) return fail("descriptor base must be 16");
    if (nodeCount != N) return fail("node count mismatch");
    if (dictCount < 0 || dictCount > 100000) return fail("invalid dictionary count");
    if ((int)w[6] != 0) return fail("root index must be 0");
    if ((int)w[7] > 8) return fail("max depth out of range");
    if ((int)w[10] < 1 || (int)w[10] > kMaxLods) return fail("max LODs out of range");
    if (quantBits != 8 && quantBits != 16 && quantBits != 32) return fail("invalid quantization bits");
    if (dictBase != descBase + 12 * N) return fail("dictionary base does not follow descriptors");
    if (coeffBase != dictBase + 8 * dictCount) return fail("coefficient base does not follow dictionary headers");
    if (N <= 0 || coeffBase < 16 || (size_t)coeffBase > w.size()) return fail("descriptor/dictionary/coefficient layout exceeds payload");
    if ((size_t)coeffBase + (size_t)w[11] > w.size()) return fail("coefficient pool word count exceeds payload");
    const int per = quantBits == 32 ? 1 : (quantBits == 16 ? 2 : 4);
    auto validRange = [&](int off, int count) -> bool {
        if (count <= 0) return true;
        if (off < coeffBase) return false;
        uint64_t words = (uint64_t)(count + per - 1) / (uint64_t)per;
        return (uint64_t)off + words <= (uint64_t)w.size();
    };
    // Dictionary entries.
    for (int d = 0; d < dictCount; ++d) {
        size_t base = (size_t)dictBase + (size_t)d * 8;
        if (base + 7 >= w.size()) return fail("truncated dictionary entry");
        uint32_t w0 = w[base + 0];
        int family = (int)(w0 & 0xFFu);
        int off = (int)w[base + 1];
        int count = (int)w[base + 2];
        float step = fbits(w[base + 3]);
        float lip = fbits(w[base + 4]);
        uint32_t mask = w[base + 5];
        float err = fbits(w[base + 6]);
        if (family != SymbolFamilyBlock && family != SymbolFamilyCosine) return fail("invalid dictionary family identifier");
        if (!std::isfinite(step) || step <= 0.0f) return fail("invalid dictionary quantization step");
        if (!std::isfinite(lip) || lip < -1e-4f) return fail("invalid dictionary Lipschitz bound");
        if (!std::isfinite(err) || err < 0.0f) return fail("invalid dictionary reconstruction error");
        if (family == SymbolFamilyBlock) {
            if (count != 64) return fail("dictionary block must contain 64 coefficients");
            if (mask != 0u) return fail("dictionary block must not carry a cosine mode mask");
        } else {
            if (count < 1 || count > 27) return fail("invalid dictionary cosine coefficient count");
            if ((mask & ~((1u << 27) - 1u)) != 0u) return fail("invalid dictionary cosine mode mask");
            if (__builtin_popcount(mask) != count) return fail("dictionary cosine mode mask/count mismatch");
        }
        if (!validRange(off, count)) return fail("dictionary coefficient range out of bounds");
    }
    // Node descriptors.
    for (int i = 0; i < N; ++i) {
        const auto& node = asset.octree.nodes[i];
        if (i == 0) { if (node.parent != -1) return fail("root has a parent"); }
        else if (node.parent < 0 || node.parent >= i) return fail("invalid/cyclic node parent reference");
        if (node.firstChild >= 0) {
            if (node.firstChild + 7 >= N) return fail("child range exceeds node array");
        } else if (node.depth > (int)w[7]) return fail("leaf depth exceeds header max depth");
        if (node.depth < 0 || node.depth > 8) return fail("node depth out of range");
        size_t base = (size_t)descBase + (size_t)i * 12;
        if (base + 11 >= w.size()) return fail("truncated node descriptor");
        uint32_t w0 = w[base + 0];
        int kind = (int)(w0 & 0xFFu);
        uint32_t flags = (w0 >> 8) & 0xFFu;
        int transform = (int)((w0 >> 16) & 0xFFu);
        int resLayers = (int)((w0 >> 24) & 0xFu);
        int resKind = (int)((w0 >> 28) & 0xFu);
        if (kind < 0 || kind > 4) return fail("invalid node model kind");
        if (transform < 0 || transform > 47) return fail("invalid transform identifier");
        if (resLayers < 0 || resLayers > 3) return fail("invalid residual layer count");
        if (resKind < 0 || resKind > 1) return fail("invalid residual basis identifier");
        if ((resKind == 0 && resLayers != 0) || (resKind == 1 && resLayers == 0)) return fail("residual kind/layer metadata mismatch");
        if ((flags & ~0xFFu) != 0u) return fail("invalid node descriptor flags");
        int symIndex = (int)(w[base + 1] & 0xFFFFu);
        int off = (int)w[base + 3];
        int count = (int)w[base + 4];
        float step = fbits(w[base + 5]);
        float lip = fbits(w[base + 6]);
        float cert = fbits(w[base + 7]);
        float emp = fbits(w[base + 8]);
        float evalCost = fbits(w[base + 9]);
        uint32_t meta = w[base + 10];
        // word 11 packs the four normalized signed bytes of the symbol rotation quaternion.
        int qx = (int)(int8_t)(w[base + 11] & 0xFFu);
        int qy = (int)(int8_t)((w[base + 11] >> 8) & 0xFFu);
        int qz = (int)(int8_t)((w[base + 11] >> 16) & 0xFFu);
        int qw = (int)(int8_t)((w[base + 11] >> 24) & 0xFFu);
        if (qx * qx + qy * qy + qz * qz + qw * qw < 64) return fail("invalid zero quantization of rotation quaternion");
        if (!std::isfinite(step) || step <= 0.0f) return fail("invalid node quantization step");
        if (!std::isfinite(lip) || lip < -1e-4f) return fail("invalid node Lipschitz bound");
        if (!std::isfinite(cert) || !std::isfinite(emp) || !std::isfinite(evalCost)) return fail("non-finite node error/evaluation metadata");
        if (cert < -1e-6f || emp < -1e-6f || evalCost < -1e-6f) return fail("negative node error/evaluation metadata");
        if ((flags & SymbolFlagCertifiedError) && cert + 1e-4f < emp) return fail("certified bound below empirical error");
        int decision = (int)((meta >> 12) & 7u);
        if (decision < 0 || decision > 7) return fail("invalid decision code");
        int boundType = (int)((meta >> 15) & 1u);
        if (boundType == 1 && !(flags & SymbolFlagCertifiedError)) return fail("certified bound type flag mismatch");
        if (kind == SymbolModelDictBlock || kind == SymbolModelDictCosine) {
            if (symIndex < 0 || symIndex >= dictCount) return fail("invalid symbol dictionary index");
            SymbolDictEntryInfo de;
            if (!decodeSymbolDictEntry(asset.alg, symIndex, de)) return fail("cannot decode referenced dictionary entry");
            int expectedFamily = (kind == SymbolModelDictBlock) ? SymbolFamilyBlock : SymbolFamilyCosine;
            if (de.family != expectedFamily) return fail("node model kind does not match dictionary family");
            if (((int)(int8_t)((w[base + 2] >> 8) & 0xFFu)) <= 0) return fail("invalid non-positive symbol amplitude");
            if (resKind == 0) {
                if (count != 0) return fail("symbol node without residual must not carry residual coefficients");
            } else {
                if (count < 1 || count > 64) return fail("invalid residual coefficient count");
                if (off < coeffBase) return fail("residual coefficient range out of bounds");
                int rw = (count + per - 1) / per;
                if ((size_t)off + 2u + (size_t)rw > w.size()) return fail("residual coefficient range out of bounds");
                uint32_t lo = w[(size_t)off], hi = w[(size_t)off + 1];
                if (lo == 0u && hi == 0u) return fail("empty residual mode mask");
                int bits = __builtin_popcount(lo) + __builtin_popcount(hi);
                if (bits != count) return fail("residual mode mask/count mismatch");
            }
        } else if (kind == SymbolModelLocalBlock) {
            if (count != 64) return fail("local block fallback must contain 64 coefficients");
            if (!validRange(off, count)) return fail("local block coefficient range out of bounds");
            if (resKind != 0) return fail("local block fallback must not carry residual layers");
        } else if (kind == SymbolModelRootBlock) {
            if (count != 512 && count != 4096) return fail("root coarse block fallback must contain 512 or 4096 coefficients");
            if (!validRange(off, count)) return fail("root coarse block coefficient range out of bounds");
            if (resKind != 0) return fail("root coarse block fallback must not carry residual layers");
        } else {
            if (count < 1 || count > 10) return fail("invalid polynomial fallback coefficient count");
            if (!validRange(off, count)) return fail("polynomial coefficient range out of bounds");
            if (resKind != 0) return fail("polynomial fallback must not carry residual layers");
        }
    }
    if ((int)w[13] < 0 || (int)w[13] > 4) return fail("invalid validity class");
    return true;
}

bool loadAsset(const std::string& path, CompressedAsset& asset, std::string* errorOut, std::string* infoOut) {
    try {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { if (errorOut) *errorOut = "cannot open file: " + path; return false; }
        size_t sz = (size_t)f.tellg();
        if (sz < 20) { if (errorOut) *errorOut = "file too small to be SDFC asset"; return false; }
        std::vector<uint8_t> buf(sz);
        f.seekg(0); f.read((char*)buf.data(), (std::streamsize)sz);
        if (std::memcmp(buf.data(), "SDFC", 4) != 0) { if (errorOut) *errorOut = "bad magic (not an SDFC file)"; return false; }
        uint32_t version, flags, crc, sections;
        std::memcpy(&version, &buf[4], 4);
        std::memcpy(&flags, &buf[8], 4);
        std::memcpy(&crc, &buf[12], 4);
        std::memcpy(&sections, &buf[16], 4);
        (void)flags;
        if ((version >> 16) != (kAssetFormatVersion >> 16)) {
            if (errorOut) *errorOut = fmt("unsupported SDFC major version %u (this build supports %u)", version >> 16, kAssetFormatVersion >> 16);
            return false;
        }
        uint32_t actualCrc = crc32(buf.data() + 20, buf.size() - 20);
        if (actualCrc != crc) { if (errorOut) *errorOut = fmt("checksum mismatch (stored %08x, computed %08x)", crc, actualCrc); return false; }
        Reader r{buf.data(), buf.size(), 20};
        asset = CompressedAsset();
        int parsed = 0, unknown = 0;
        std::unordered_map<uint32_t, bool> seen;
        for (uint32_t si = 0; si < sections; ++si) {
            uint32_t tag, sver; uint64_t len;
            if (!r.u32(tag) || !r.u32(sver) || !r.u64(len)) { if (errorOut) *errorOut = "truncated section header"; return false; }
            if (!r.need((size_t)len)) { if (errorOut) *errorOut = "truncated section payload"; return false; }
            Reader sr{r.data + r.pos, (size_t)len, 0};
            r.pos += (size_t)len;
            if (tag == TagEnd) break;
            seen[tag] = true;
            if (sver > 1 && (tag == TagInfo || tag == TagExpr || tag == TagOctree || tag == TagBounds)) {
                if (errorOut) *errorOut = fmt("unsupported required section version %u for tag %08x", sver, tag);
                return false;
            }
            switch (tag) {
                case TagInfo: {
                    uint32_t fv; sr.u32(fv);
                    sr.vec3(asset.originalBounds.bmin); sr.vec3(asset.originalBounds.bmax);
                    sr.vec3(asset.normalizedBounds.bmin); sr.vec3(asset.normalizedBounds.bmax);
                    sr.vec3(asset.originalCenter); sr.f32(asset.normalizationScale);
                    sr.vec3(asset.rootMin); sr.vec3(asset.rootMax); sr.f32(asset.rootHalf);
                    sr.i32(asset.maxLods); sr.i32(asset.maxOctreeDepth);
                    asset.lodDepth.resize(kMaxLods);
                    for (int i = 0; i < kMaxLods; ++i) sr.i32(asset.lodDepth[i]);
                    auto& s = asset.symmetry;
                    auto readU32 = [&](bool& b) { uint32_t x = 0; sr.u32(x); b = x != 0; };
                    readU32(s.enabled); readU32(s.rotational); readU32(s.reflection);
                    readU32(s.translationPeriodic); readU32(s.repetitionDetected);
                    sr.vec3(s.mirrorNormal); sr.f32(s.mirrorOffset); sr.vec3(s.rotationAxis); sr.u32(s.rotationCount);
                    sr.vec3(s.period); sr.f32(s.symmetryError); sr.f32(s.threshold);
                    readU32(s.repetitionTranslation); readU32(s.repetitionRadial); readU32(s.repetitionGrid);
                    readU32(s.repetitionComponents); sr.u32(s.repeatedComponentCount); sr.f32(s.repetitionError);
                    { uint32_t fa = 0; sr.u32(fa); s.foldApplied = fa != 0; }
                    auto& sp = asset.spectral;
                    readU32(sp.enabled); readU32(sp.fftComputed); readU32(sp.waveletComputed);
                    sr.i32(sp.gridSize); sr.f32(sp.spectralCentroid); sr.f32(sp.highFreqRatio); sr.f32(sp.lowFreqRatio);
                    sr.f32(sp.anisotropy); sr.f32(sp.dominantFreqX); sr.f32(sp.dominantFreqY); sr.f32(sp.dominantFreqZ);
                    for (int i = 0; i < 5; ++i) sr.f32(sp.waveletEnergy[i]);
                    sr.f32(sp.meanDetailScore); sr.f32(sp.compressionGuidanceWeight); sr.f32(sp.fftTimeMs); sr.f32(sp.waveletTimeMs);
                    uint32_t ts, hrs, hrg; sr.u32(ts); asset.transitionSafe = ts != 0;
                    sr.u32(hrs); asset.hasReferenceSamples = hrs != 0;
                    sr.u32(hrg); asset.hasReferenceGrid = hrg != 0;
                    sr.i32(asset.refGridDim); sr.vec3(asset.refGridMin); sr.vec3(asset.refGridMax);
                    parsed++;
                    break;
                }
                case TagExpr: {
                    uint32_t nd, ni, no; sr.u32(nd);
                    asset.expr.defs.resize(nd);
                    for (auto& d : asset.expr.defs) { uint32_t t; sr.u32(t); d.type = (PrimType)t; for (int i = 0; i < 8; ++i) sr.f32(d.p[i]); }
                    sr.u32(ni); asset.expr.insts.resize(ni);
                    for (auto& i : asset.expr.insts) {
                        sr.u32(i.primDef); sr.u32(i.foldFlags);
                        for (int rr = 0; rr < 3; ++rr) for (int cc = 0; cc < 3; ++cc) sr.f32(i.invRot.m[rr][cc]);
                        sr.vec3(i.invTrans); sr.f32(i.distScale);
                        for (int k = 0; k < 4; ++k) sr.f32(i.foldParams[k]);
                    }
                    sr.u32(no); asset.expr.ops.resize(no);
                    for (auto& o : asset.expr.ops) { uint32_t op; sr.u32(op); o.op = (ExprOp)op; sr.u32(o.arg); sr.f32(o.k); }
                    parsed++;
                    break;
                }
                case TagOctree: {
                    uint32_t nn, nr, nl; sr.u32(nn); sr.u32(nr); sr.u32(nl);
                    asset.octree.maxLods = (int)nl;
                    std::vector<int> ld(kMaxLods, 0);
                    for (int i = 0; i < kMaxLods; ++i) sr.i32(ld[i]);
                    asset.octree.lodDepth = ld;
                    asset.octree.nodes.resize(nn);
                    float rootSide = std::max(asset.rootMax.x - asset.rootMin.x, 1e-6f);
                    for (uint32_t i = 0; i < nn; ++i) {
                        auto& n = asset.octree.nodes[i];
                        uint32_t packed, flags; int32_t depth;
                        sr.u32(packed); sr.i32(depth); sr.u32(flags);
                        sr.i32(n.parent); sr.i32(n.firstChild); sr.i32(n.residualIndex);
                        sr.i32(n.maxAvailableLod); sr.i32(n.primitiveCount); sr.i32(n.explanation);
                        n.depth = depth;
                        n.flags = flags;
                        int ix = (int)(packed & 1023u), iy = (int)((packed >> 10) & 1023u), iz = (int)((packed >> 20) & 1023u);
                        float cellSize = rootSide / (float)(1 << std::min(std::max(depth, 0), 9));
                        n.half = cellSize * 0.5f;
                        n.center = Vec3{asset.rootMin.x + (ix + 0.5f) * cellSize,
                                        asset.rootMin.y + (iy + 0.5f) * cellSize,
                                        asset.rootMin.z + (iz + 0.5f) * cellSize};
                        float st[8];
                        for (int k = 0; k < 8; ++k) { uint16_t h; sr.bytes(&h, 2); st[k] = decodeHalfBits(h); }
                        n.gradientMagMean = st[0]; n.gradientMagMax = st[1];
                        n.curvatureMean = st[2]; n.curvatureMax = st[3];
                        n.waveletDetail = st[4]; n.surfaceProximity = st[5];
                        n.fitErrorBefore = st[6]; n.fitErrorAfter = st[7];
                        n.memoryBytes = 56.0f + (n.residualIndex >= 0 ? 32.0f : 0.0f);
                        n.evalCost = 0.0f;
                    }
                    uint32_t half; sr.u32(half);
                    asset.octree.residuals.resize(nr);
                    for (auto& rec : asset.octree.residuals) {
                        if (half) { for (int k = 0; k < 8; ++k) { uint16_t h; sr.bytes(&h, 2); rec.c[k] = decodeHalfBits(h); } }
                        else { for (int k = 0; k < 8; ++k) sr.f32(rec.c[k]); }
                    }
                    parsed++;
                    break;
                }
                case TagBounds: {
                    uint32_t ne, nrms; sr.u32(ne); sr.u32(nrms);
                    asset.octree.errorBounds.resize(ne);
                    for (float& f : asset.octree.errorBounds) sr.f32(f);
                    uint32_t rmsHalf = 0; sr.u32(rmsHalf);
                    asset.octree.rmsErrors.resize(nrms);
                    if (rmsHalf) { for (float& f : asset.octree.rmsErrors) { uint16_t h; sr.bytes(&h, 2); f = decodeHalfBits(h); } }
                    else { for (float& f : asset.octree.rmsErrors) sr.f32(f); }
                    parsed++;
                    break;
                }
                case TagMeta: {
                    auto& m = asset.meta;
                    sr.str(m.sourcePath); sr.str(m.preset); sr.str(m.coordinateSystem);
                    sr.f32(m.weights.geometry); sr.f32(m.weights.normal); sr.f32(m.weights.topology); sr.f32(m.weights.memory); sr.f32(m.weights.evaluation);
                    sr.i32(m.maxPrimitivesRequested); sr.i32(m.maxLods); sr.i32(m.maxOctreeDepth);
                    sr.f64(m.referenceBuildTimeSec); sr.f64(m.spectralTimeSec); sr.f64(m.symmetryTimeSec); sr.f64(m.primitiveDiscoveryTimeSec);
                    sr.f64(m.octreeBuildTimeSec); sr.f64(m.residualFitTimeSec); sr.f64(m.errorBoundsTimeSec); sr.f64(m.validationTimeSec); sr.f64(m.totalCompressionTimeSec);
                    sr.i32(m.primitiveCount); sr.i32(m.primitiveDefCount); sr.i32(m.exprNodeCount); sr.i32(m.octreeNodeCount); sr.i32(m.octreeLeafCount);
                    sr.u64(m.residualRecordCount); sr.u64(m.residualBytes); sr.u64(m.octreeBytes); sr.u64(m.expressionBytes);
                    sr.u64(m.totalCompressedBytes); sr.u64(m.referenceGridBytes); sr.u64(m.referenceSampleBytes);
                    sr.u64(m.originalMeshBytes); sr.u64(m.uncompressedGridBytes); sr.i32(m.sourceTriangles); sr.i32(m.sourceVertices);
                    sr.f32(m.compressionRatioVsGrid); sr.f32(m.compressionRatioVsMesh);
                    auto rd = [&](bool& b) { uint32_t x = 0; sr.u32(x); b = x != 0; };
                    rd(m.symmetryDetected); rd(m.repetitionDetected); rd(m.halfResidualsEnabled); rd(m.halfResidualsValidated);
                    rd(m.transitionSafe); rd(m.targetSatisfiedFinest);
                    sr.str(m.feasibilityNotes); sr.str(m.thresholdReport); sr.str(m.validationReportText);
                    uint32_t ns; sr.u32(ns); m.stageReport.resize(ns);
                    for (auto& s : m.stageReport) sr.str(s);
                    int32_t prog; sr.i32(prog); m.progressive = prog != 0; sr.i32(m.availableLods);
                    sr.str(m.algorithmName); sr.i32(m.algorithmId); sr.i32(m.fieldGridDim); sr.f64(m.algorithmBuildTimeSec);
                    sr.u64(m.storedFieldBytes); sr.u64(m.runtimeFieldBytes); sr.u64(m.keptBricks); sr.u64(m.keptDetailCells);
                    sr.f32(m.bandWidth); sr.f32(m.waveletThreshold); sr.i32(m.waveletLevels);
                    // recursive metadata (format 1.2; absent fields remain default for older assets)
                    sr.u64(m.recursiveCoeffCount); sr.u64(m.recursiveModelBytes); sr.u64(m.recursiveModelDescriptorCount);
                    sr.i32(m.recursiveCertifiedLeaves); sr.i32(m.recursiveClassifiedLeaves); sr.i32(m.recursiveBudgetLimitedLeaves);
                    sr.i32(m.recursiveConstantNodes); sr.i32(m.recursiveLinearNodes); sr.i32(m.recursiveQuadraticNodes);
                    sr.i32(m.recursiveSpectralNodes); sr.i32(m.recursiveExpressionNodes);
                    sr.f32(m.recursiveBlendDelta); sr.i32(m.recursiveQuantBits);
                    // self-optimizing metadata (format 1.3; absent fields keep defaults for older assets)
                    sr.u64(m.selfOptCoeffCount); sr.u64(m.selfOptModelBytes); sr.u64(m.selfOptDescriptorCount);
                    sr.u64(m.selfOptCandidateEvaluations); sr.u64(m.selfOptParetoFrontierTotal); sr.u64(m.selfOptSharedBytesSaved);
                    sr.i32(m.selfOptSharedNodes); sr.i32(m.selfOptTransformedNodes); sr.i32(m.selfOptSymmetrySkippedNodes);
                    sr.i32(m.selfOptConstNodes); sr.i32(m.selfOptLinearNodes); sr.i32(m.selfOptQuadraticNodes); sr.i32(m.selfOptSpectralNodes);
                    sr.i32(m.selfOptWaveletNodes); sr.i32(m.selfOptPrimitiveNodes); sr.i32(m.selfOptComposedNodes); sr.i32(m.selfOptExpressionNodes);
                    sr.i32(m.selfOptLeafNodes); sr.i32(m.selfOptSubdividedNodes); sr.i32(m.selfOptGlobalCompared); sr.i32(m.selfOptGlobalSubdivided);
                    sr.i32(m.selfOptDepthLimited); sr.i32(m.selfOptBudgetLimited); sr.i32(m.selfOptClassifiedLeaves);
                    sr.i32(m.selfOptBoundCertifiedNodes); sr.i32(m.selfOptBoundEmpiricalNodes); sr.i32(m.selfOptSpectralPredCount);
                    sr.f32(m.selfOptFitTimeSec); sr.f32(m.selfOptOptimizeTimeSec); sr.f32(m.selfOptSpectralPredMAE); sr.f32(m.selfOptBlendDelta);
                    sr.i32(m.selfOptQuantBits);
                    sr.str(m.selfOptGlobalStatus);
                    { uint32_t g = 0, be = 0; sr.u32(g); sr.u32(be); m.selfOptGlobalOptimized = g != 0; m.selfOptBudgetExhausted = be != 0; }
                    // symbol dictionary metadata (format 1.4; absent fields keep defaults for older assets)
                    sr.u64(m.symbolDictBytes); sr.u64(m.symbolCoeffBytes); sr.u64(m.symbolDescriptorCount);
                    sr.u64(m.symbolPatchCount); sr.u64(m.symbolCandidateEvals);
                    sr.i32(m.symbolBlockSymbols); sr.i32(m.symbolCosineSymbols);
                    sr.i32(m.symbolBlockNodes); sr.i32(m.symbolCosineNodes); sr.i32(m.symbolResidualNodes);
                    sr.i32(m.symbolFallbackBlockNodes); sr.i32(m.symbolFallbackPolyNodes);
                    sr.i32(m.symbolLeafNodes); sr.i32(m.symbolSubdividedNodes);
                    sr.i32(m.symbolDepthLimited); sr.i32(m.symbolBudgetLimited);
                    sr.i32(m.symbolClassifiedLeaves); sr.i32(m.symbolBoundCertifiedNodes); sr.i32(m.symbolBoundEmpiricalNodes);
                    sr.i32(m.symbolPrunedSymbols); sr.i32(m.symbolMergedSymbols); sr.i32(m.symbolReassignedNodes); sr.i32(m.symbolSplitSymbols);
                    sr.i32(m.symbolResidualLayer1); sr.i32(m.symbolResidualLayer2); sr.i32(m.symbolResidualLayer3);
                    sr.f32(m.symbolFitTimeSec); sr.f32(m.symbolOptimizeTimeSec); sr.f32(m.symbolBlendDelta); sr.f32(m.symbolEntropyBits);
                    sr.i32(m.symbolQuantBits);
                    sr.str(m.symbolOptimizationStatus);
                    { uint32_t g = 0, be = 0; sr.u32(g); sr.u32(be); m.symbolGlobalOptimized = g != 0; m.symbolBudgetExhausted = be != 0; }
                    if (sr.pos < sr.size) {
                        sr.u64(m.neuralPrimitiveCount); sr.u64(m.neuralInstructionCount);
                        sr.u64(m.neuralDictionaryEntries); sr.u64(m.neuralDictionaryRefs);
                        sr.i32(m.neuralNodeCount); sr.i32(m.neuralLeafNodes); sr.i32(m.neuralSubdividedNodes); sr.i32(m.neuralMaxDepth);
                        sr.i32(m.neuralGenerationCount); sr.i32(m.neuralPopulationSize); sr.i32(m.neuralParetoCount);
                        sr.f64(m.neuralTrainingTimeSec); sr.f32(m.neuralErrorMapMax); sr.f32(m.neuralGuidanceDelta);
                        sr.i32(m.neuralModelSource); sr.i32(m.neuralQuantBits);
                        sr.str(m.neuralSelection); sr.str(m.neuralModelFormat); sr.str(m.neuralCoordinateSystem);
                    }
                    if (sr.pos < sr.size) {
                        sr.u64(m.xdfPages); sr.u64(m.xdfCells); sr.u64(m.xdfInternalCells); sr.u64(m.xdfLeafCells);
                        sr.u64(m.xdfCoeffCount); sr.u64(m.xdfCoeffWords);
                        sr.i32(m.xdfQuantBits); sr.i32(m.xdfMaxDepth); sr.i32(m.xdfMaxLods);
                        sr.i32(m.xdfClassifiedOutside); sr.i32(m.xdfClassifiedInside); sr.i32(m.xdfBudgetLimited);
                        sr.f32(m.xdfBlendDelta); sr.f32(m.xdfMaxCertBound); sr.f32(m.xdfMaxLip); sr.f32(m.xdfEmpiricalMax);
                        sr.f64(m.xdfBuildTimeSec);
                    }
                    parsed++;
                    break;
                }
                case TagValid: {
                    if (!readMetrics(sr, asset.validation)) return false;
                    uint32_t nl; sr.u32(nl); asset.perLodMetrics.resize(nl);
                    for (auto& mm : asset.perLodMetrics) if (!readMetrics(sr, mm)) return false;
                    parsed++;
                    break;
                }
                case TagRefSurf: {
                    uint32_t n; sr.u32(n); asset.refSurfaceSamples.resize(n);
                    for (auto& s : asset.refSurfaceSamples) {
                        sr.vec3(s.position); sr.f32(s.pad0); sr.vec3(s.normal); sr.f32(s.pad1);
                    }
                    if (!asset.hasReferenceSamples) asset.hasReferenceSamples = n > 0;
                    parsed++;
                    break;
                }
                case TagRefGrid: {
                    sr.i32(asset.refGridDim); sr.vec3(asset.refGridMin); sr.vec3(asset.refGridMax);
                    uint32_t n; sr.u32(n); asset.refGrid.resize(n);
                    for (float& v : asset.refGrid) sr.f32(v);
                    if (!asset.hasReferenceGrid) asset.hasReferenceGrid = n > 0;
                    parsed++;
                    break;
                }
                case TagField: {
                    auto& g = asset.alg;
                    uint32_t alg = 0, etype = 0, zlibMode = 0, gpuWordCount = 0, headerCount = 0;
                    sr.u32(alg); sr.u32(etype); sr.i32(g.gridDim);
                    sr.vec3(g.gridMin); sr.vec3(g.gridMax);
                    sr.f32(g.bandWidth); sr.i32(g.bandBlock); sr.i32(g.bandBricksAxis);
                    sr.i32(g.waveletLevels); sr.f32(g.waveletThreshold);
                    sr.u64(g.keptBricks); sr.u64(g.keptDetailCells);
                    sr.u64(g.storedFieldBytes); sr.u64(g.runtimeFieldBytes);
                    sr.u32(zlibMode); sr.u32(gpuWordCount); sr.u32(headerCount);
                    g.algorithm = (CompressionAlgorithm)alg;
                    g.evaluatorType = (int)etype;
                    g.zlibStored = zlibMode != 0;
                    g.gpuWords.assign(std::max(headerCount, (uint32_t)kAlgHeaderWords), 0u);
                    for (uint32_t i = 0; i < headerCount; ++i) sr.u32(g.gpuWords[i]);
                    if (zlibMode != 0) {
                        uint32_t payloadWords = 0, blobSize = 0;
                        sr.u32(payloadWords); sr.u32(blobSize);
                        if (!sr.need(blobSize)) return false;
                        g.compressedBlob.assign(sr.data + sr.pos, sr.data + sr.pos + blobSize);
                        sr.pos += blobSize;
                        std::vector<uint8_t> inflated;
                        if (!zlibDecompressBytes(g.compressedBlob.data(), g.compressedBlob.size(), (size_t)payloadWords * 4, inflated)) {
                            if (errorOut) *errorOut = "failed to inflate deflated field payload";
                            return false;
                        }
                        const uint32_t* pw = reinterpret_cast<const uint32_t*>(inflated.data());
                        g.gpuWords.resize(kAlgHeaderWords + payloadWords);
                        for (uint32_t i = 0; i < payloadWords; ++i) g.gpuWords[kAlgHeaderWords + i] = pw[i];
                    } else {
                        if (gpuWordCount < (uint32_t)kAlgHeaderWords) { if (errorOut) *errorOut = "invalid field word count"; return false; }
                        g.gpuWords.resize(gpuWordCount);
                        for (uint32_t i = kAlgHeaderWords; i < gpuWordCount; ++i) sr.u32(g.gpuWords[i]);
                    }
                    g.runtimeFieldBytes = (uint64_t)g.gpuWords.size() * 4;
                    parsed++;
                    break;
                }
                case TagCdec: {
                    auto& c = asset.codec;
                    sr.str(c.registryVersion);
                    sr.i32(c.evaluatorType);
                    sr.str(c.codecName);
                    sr.u64(c.diskBytes); sr.u64(c.runtimeBytes); sr.u64(c.descriptorBytes); sr.u64(c.payloadBytes);
                    sr.u64(c.poolWords); sr.u64(c.blockCount);
                    sr.i32(c.quantBits); sr.i32(c.blockSize); sr.i32(c.maxLods); sr.i32(c.layerCount); sr.i32(c.maxRank);
                    sr.str(c.transform); sr.str(c.wavelet); sr.str(c.boundaryMode); sr.str(c.textureFormat); sr.str(c.runtimeMode);
                    auto rdFlag = [&](bool& b) { uint32_t v = 0; sr.u32(v); b = v != 0; };
                    rdFlag(c.bc4UnormSupported); rdFlag(c.bc4SnormSupported); rdFlag(c.formatFallbackUsed);
                    for (int i = 0; i < 5; ++i) sr.i32(c.predictorUses[i]);
                    sr.i32(c.rleBlocks); sr.i32(c.sparseBlocks);
                    sr.i32(c.adaptiveRegionsAnalyzed); sr.i32(c.adaptiveLeaves); sr.i32(c.adaptiveSubdivided);
                    sr.i32(c.adaptiveBudgetLimited); sr.i32(c.adaptiveDepthLimited); sr.i32(c.adaptiveFallbackRegions);
                    sr.i32(c.adaptiveCandidateCount); sr.u64(c.adaptiveCandidateEvals); sr.u64(c.adaptiveParetoTotal);
                    for (int i = 0; i < 10; ++i) sr.i32(c.adaptiveCodecCounts[i]);
                    sr.u64(c.adaptiveDictionaryEntries); sr.u64(c.adaptiveDictionaryBytes);
                    sr.u64(c.adaptiveDescriptorBytes); sr.u64(c.adaptivePoolBytes); sr.u64(c.adaptiveRuntimeBytes);
                    sr.i32(c.adaptiveAssignedAfterOptimization);
                    sr.f64(c.adaptiveSearchTimeSec); sr.f64(c.adaptiveOptimizeTimeSec);
                    sr.f32(c.adaptiveBestError); sr.f32(c.adaptiveEstEvalCost);
                    sr.str(c.adaptiveStatus);
                    if (sr.pos < sr.size) {
                        sr.i32(c.neuralNodes); sr.i32(c.neuralPrimitives); sr.i32(c.neuralInstructions);
                        sr.i32(c.neuralDictionaryEntries); sr.i32(c.neuralDictionaryRefs);
                        sr.i32(c.neuralExpressionTrees); sr.i32(c.neuralResidualNodes);
                        sr.i32(c.neuralLeaves); sr.i32(c.neuralSubdivided); sr.i32(c.neuralMaxDepth);
                        sr.i32(c.neuralCandidateCount); sr.i32(c.neuralParetoCount);
                        sr.i32(c.neuralGenerationCount); sr.i32(c.neuralPopulationSize);
                        sr.f64(c.neuralTrainingTimeSec); sr.f32(c.neuralErrorMapMax); sr.f32(c.neuralGuidanceDelta);
                        sr.i32(c.neuralModelSource);
                        sr.str(c.neuralSelection); sr.str(c.neuralModelFormat); sr.str(c.neuralCoordinateSystem);
                    }
                    if (sr.pos < sr.size) {
                        sr.u64(c.xdfPages); sr.u64(c.xdfCells); sr.u64(c.xdfInternalCells); sr.u64(c.xdfLeafCells);
                        sr.u64(c.xdfCoeffCount); sr.u64(c.xdfCoeffWords);
                        sr.i32(c.xdfQuantBits); sr.i32(c.xdfMaxDepth); sr.i32(c.xdfMaxLods);
                        sr.i32(c.xdfClassifiedOutside); sr.i32(c.xdfClassifiedInside); sr.i32(c.xdfBudgetLimited);
                        sr.f32(c.xdfBlendDelta); sr.f32(c.xdfMaxCertBound); sr.f32(c.xdfMaxLip); sr.f32(c.xdfEmpiricalMax);
                        sr.f64(c.xdfBuildTimeSec);
                    }
                    c.present = true;
                    parsed++;
                    break;
                }
                default:
                    unknown++; // forward-compatible: skip unknown optional chunks
                    break;
            }
        }
        bool ok = seen.count(TagInfo) && seen.count(TagExpr) && seen.count(TagOctree);
        if (!ok) { if (errorOut) *errorOut = "missing required sections in SDFC file"; return false; }
        // Expression graphs must be left-deep chains (PRIM, PRIM, OP, PRIM, OP, ... or a single PRIM)
        if (!asset.expr.ops.empty()) {
            int prims = 0;
            for (auto& o : asset.expr.ops) if (o.op == ExprOp::Prim) prims++;
            bool chain = prims > 0 && asset.expr.ops.size() == (size_t)(2 * prims - 1);
            if (chain) {
                for (size_t i = 0; i < asset.expr.ops.size(); ++i) {
                    bool expectPrim = (i == 0) || (i % 2 == 1);
                    if ((asset.expr.ops[i].op == ExprOp::Prim) != expectPrim) { chain = false; break; }
                }
            }
            if (!chain) { if (errorOut) *errorOut = "unsupported non-chain expression graph"; return false; }
        }
        if (asset.alg.evaluatorType != 0 && asset.alg.gpuWords.size() < (size_t)kAlgHeaderWords) {
            if (errorOut) *errorOut = "algorithm asset is missing its FLDD field section";
            return false;
        }
        if (asset.maxLods > kMaxLods) { if (errorOut) *errorOut = fmt("asset requests %d LODs (max supported %d)", asset.maxLods, kMaxLods); return false; }
        if (asset.alg.evaluatorType == 6) {
            if (!validateSelfOptimizingPayload(asset, errorOut)) return false;
        }
        if (asset.alg.evaluatorType == 7) {
            if (!validateSymbolPayload(asset, errorOut)) return false;
        }
        if (isNewEvaluatorType(asset.alg.evaluatorType)) {
            // The FLDD section stores the compact on-disk payload for new codecs; validate it and
            // deterministically build the runtime cache/direct layout required by the GPU evaluator.
            asset.alg.diskWords = std::move(asset.alg.gpuWords);
            asset.alg.gpuWords.clear();
            // The FLDD algorithm id is authoritative for the new registry-backed payloads.
            asset.meta.algorithmId = (int)asset.alg.algorithm;
            asset.meta.algorithmName = algorithmName(asset.alg.algorithm);
            std::string nerr;
            if (!validateNewCodecDiskPayload(asset, &nerr)) { if (errorOut) *errorOut = nerr; return false; }
            if (!prepareNewCodecRuntime(asset, &nerr)) { if (errorOut) *errorOut = nerr; return false; }
            asset.alg.runtimeFieldBytes = (uint64_t)asset.alg.gpuWords.size() * 4;
            if (asset.codec.present) asset.codec.runtimeBytes = asset.alg.runtimeFieldBytes;
            if (asset.alg.gpuWords.size() < (size_t)kAlgHeaderWords) {
                if (errorOut) *errorOut = "new codec runtime preparation produced no GPU payload";
                return false;
            }
        }
        if (!asset.codec.present) {
            asset.codec.present = true;
            asset.codec.registryVersion = codecRegistryVersion();
            asset.codec.evaluatorType = asset.alg.evaluatorType;
            asset.codec.codecName = asset.meta.algorithmName;
            asset.codec.diskBytes = asset.alg.storedFieldBytes;
            asset.codec.runtimeBytes = asset.alg.runtimeFieldBytes;
        }
        asset.lodDepth.resize(asset.maxLods);
        asset.octree.lodDepth.resize(asset.maxLods);
        if (asset.meta.availableLods <= 0 || asset.meta.availableLods > asset.maxLods) asset.meta.availableLods = asset.maxLods;
        for (int i = 0; i < asset.maxLods; ++i) asset.octree.lodDepth[i] = asset.lodDepth[i];
        // Populate per-node error arrays and derived evaluation cost after load
        int L = asset.octree.maxLods;
        float baseCost = asset.expr.estimatedEvalCost();
        for (size_t i = 0; i < asset.octree.nodes.size(); ++i) {
            auto& n = asset.octree.nodes[i];
            for (int l = 0; l < kMaxLods; ++l) {
                size_t idx = i * (size_t)L + (size_t)std::min(l, std::max(L - 1, 0));
                n.errorBound[l] = (L > 0 && idx < asset.octree.errorBounds.size()) ? asset.octree.errorBounds[idx] : 0.0f;
                n.rmsError[l] = (L > 0 && idx < asset.octree.rmsErrors.size()) ? asset.octree.rmsErrors[idx] : 0.0f;
            }
            int pathRes = 0;
            for (int cur = n.parent; cur >= 0; cur = asset.octree.nodes[cur].parent)
                if (asset.octree.nodes[cur].residualIndex >= 0) pathRes++;
            if (n.residualIndex >= 0) pathRes++;
            n.evalCost = baseCost + 1.5f * (float)pathRes + 0.4f;
        }
        asset.meta.octreeNodeCount = (int)asset.octree.nodes.size();
        asset.meta.residualRecordCount = asset.octree.residuals.size();
        if (infoOut) *infoOut = fmt("loaded SDFC v%u: %u sections (%d known, %d unknown skipped), %d LODs, %zu nodes, %zu residuals", version, sections, parsed, unknown, asset.maxLods, asset.octree.nodes.size(), asset.octree.residuals.size());
        return true;
    } catch (const std::exception& e) {
        if (errorOut) *errorOut = e.what();
        return false;
    }
}

} // namespace sdfc
