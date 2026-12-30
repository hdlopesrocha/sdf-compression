#pragma once
// Shared geometry/topology certification subsystem for SDF compression.
//
// This module separates empirical evidence from mathematical certificates.  It
// provides outward-rounded interval arithmetic, Bernstein and Taylor enclosures,
// quantization-aware bounds, conservative sign classification, safe stepping,
// blending/hierarchy/LOD composition, a compact certificate record with explicit
// status levels, and an explicit zero-set isotopy/regularity condition.  It is
// used by the production builders/tests/audit CLI and by the Prompt 05 research
// experiments; no method silently promotes empirical evidence to a proof.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace sdfc {

// ---------------------------------------------------------------------------
// Outward-rounded binary64 intervals (math.nextafter outward rounding).
// ---------------------------------------------------------------------------
struct CertInterval {
    double lo = 0.0, hi = 0.0;
    CertInterval() = default;
    CertInterval(double v) : lo(v), hi(v) {}
    CertInterval(double a, double b) : lo(a), hi(b) { if (lo > hi) { double t = lo; lo = hi; hi = t; } }
    double width() const { return hi - lo; }
    double mag() const;
    bool finite() const;
    bool definitelyPositive() const { return lo > 0.0; }
    bool definitelyNegative() const { return hi < 0.0; }
    bool containsZero() const { return lo <= 0.0 && hi >= 0.0; }
    bool contains(double x) const { return x >= lo && x <= hi; }
    CertInterval abs() const;
    CertInterval square() const;
    CertInterval sqrt() const;
};

CertInterval certInterval(double v);
CertInterval certIntervalDown(double v);
CertInterval certIntervalUp(double v);
CertInterval certAdd(const CertInterval& a, const CertInterval& b);
CertInterval certSub(const CertInterval& a, const CertInterval& b);
CertInterval certMul(const CertInterval& a, const CertInterval& b);
CertInterval certDiv(const CertInterval& a, const CertInterval& b);
CertInterval certMin(const CertInterval& a, const CertInterval& b);
CertInterval certMax(const CertInterval& a, const CertInterval& b);
CertInterval certScale(const CertInterval& a, double s);
CertInterval certShift(const CertInterval& a, double s);

// Conservative defaults for binary64 forward error analysis.
double certEps64();
double certEps32();

// ---------------------------------------------------------------------------
// Local quadratic polynomials in normalized local coordinates u in [-1,1]^3.
// Term order matches the builders: 1,x,y,z,x^2,xy,xz,y^2,yz,z^2.
// ---------------------------------------------------------------------------
constexpr int kCertPolyTerms = 10;
double certEvalQuadratic(const double c[kCertPolyTerms], int terms, double x, double y, double z);
CertInterval certEvalQuadraticInterval(const double c[kCertPolyTerms], int terms,
                                       const CertInterval& x, const CertInterval& y, const CertInterval& z);
CertInterval certEvalQuadraticBox(const double c[kCertPolyTerms], int terms,
                                  const double lo[3], const double hi[3]);
CertInterval certQuadraticGradientComponent(const double c[kCertPolyTerms], int terms,
                                            const double lo[3], const double hi[3], int axis);
double certQuadraticGradientUpperBound(const double c[kCertPolyTerms], int terms,
                                       const double lo[3], const double hi[3], double halfExtent);

// Tensor-product Bernstein coefficients on an axis-aligned local box.
// `outB` is indexed [i][j][k] for x,y,z Bernstein indices 0..2.
void certQuadraticToBernsteinOnBox(const double c[kCertPolyTerms], int terms,
                                   const double lo[3], const double hi[3],
                                   double outB[3][3][3], double* padOut = nullptr);
CertInterval certBernsteinRange(const double B[3][3][3], double pad = 0.0);
CertInterval certBernsteinQuadraticRangeOnBox(const double c[kCertPolyTerms], int terms,
                                              const double lo[3], const double hi[3]);
// Univariate helpers (degree 1..4 power->Bernstein and degree elevation).
void certPowerToBernstein1D(const double* power, int degree, double* bernstein);
void certElevateBernstein1D(const double* in, int degree, double* out, int newDegree);

// ---------------------------------------------------------------------------
// Rigorous Taylor model arithmetic: f(u) = P(u) + R, P degree <= 2 tensor
// polynomial (10 coefficients), R a closed interval remainder.
// ---------------------------------------------------------------------------
struct CertTaylorModel {
    double c[kCertPolyTerms] = {0,0,0,0,0,0,0,0,0,0};
    int terms = kCertPolyTerms;
    CertInterval remainder{0.0, 0.0};
    CertInterval remainderGrad[3] = {CertInterval(0.0), CertInterval(0.0), CertInterval(0.0)};
};
CertTaylorModel certTaylorFromQuadratic(const double c[kCertPolyTerms], int terms = kCertPolyTerms);
CertTaylorModel certTaylorConstant(double value);
CertTaylorModel certTaylorVariable(int axis);
CertTaylorModel certTaylorAdd(const CertTaylorModel& a, const CertTaylorModel& b);
CertTaylorModel certTaylorSub(const CertTaylorModel& a, const CertTaylorModel& b);
CertTaylorModel certTaylorMul(const CertTaylorModel& a, const CertTaylorModel& b, const double lo[3], const double hi[3]);
CertInterval certTaylorEvalInterval(const CertTaylorModel& m, const double lo[3], const double hi[3]);
CertInterval certTaylorGradientComponent(const CertTaylorModel& m, const double lo[3], const double hi[3], int axis);

// ---------------------------------------------------------------------------
// Covering geometry and quantization.
// ---------------------------------------------------------------------------
// For an N-point-per-axis tensor lattice spanning [-H,H]^3 the exact worst-case
// nearest-sample distance is sqrt(3)*H/(N-1).  The legacy half-radius formula is
// retained only for audit/comparison.
double certTrueCoveringRadius(double halfExtent, int pointsPerAxis);
double certLegacyHalfCoveringRadius(double halfExtent, int pointsPerAxis);
// Conservative covering radius for a non-lattice sample set: minimum over
// samples of farthest-bound-box-corner distance (always valid, intentionally loose).
double certConservativeCoveringRadius(const std::vector<std::array<double,3>>& samples,
                                      const double boxMin[3], const double boxMax[3]);
bool certSamplesAreTensorLattice(const std::vector<std::array<double,3>>& samples, int pointsPerAxis);

enum class CertQuantFormat : int { Fp32 = 0, Fp16 = 1, Int16 = 2, Int8 = 3 };
const char* certQuantFormatName(CertQuantFormat f);
uint16_t certFloatToHalfBits(float value);
float certHalfBitsToFloat(uint16_t bits);

struct CertQuantizedPolynomial {
    CertQuantFormat format = CertQuantFormat::Int16;
    int terms = 0;
    double raw32[kCertPolyTerms] = {0};       // intended coefficients after float32 fit rounding
    double decoded[kCertPolyTerms] = {0};     // exact real values of stored decoded coefficients
    double coeffError[kCertPolyTerms] = {0};  // conservative |raw32 - decoded| per coefficient
    double step = 1.0;
    double quantizationBound = 0.0;           // conservative polynomial error over [-1,1]^3
};
CertQuantizedPolynomial certQuantizeAndDecode(const double raw[kCertPolyTerms], int terms,
                                              CertQuantFormat format, double step = 0.0);
CertInterval certQuantizationPolynomialInterval(const CertQuantizedPolynomial& q,
                                                const CertInterval& x, const CertInterval& y, const CertInterval& z);

// ---------------------------------------------------------------------------
// Certification levels, profiles, evidence records and compact packed record.
// ---------------------------------------------------------------------------
enum class CertStatus : uint8_t {
    Uncertified = 0,
    Empirical = 1,
    ErrorCertified = 2,
    SignCertified = 3,
    RegularityCertified = 4,
    BoundaryCertified = 5,
    ConditionalTopologyCertified = 6,
    TopologyCertified = 7,
    Rejected = 8
};
const char* certStatusName(CertStatus s);
bool certParseStatus(const std::string& name, CertStatus& out);

enum class CertMethod : uint8_t {
    None = 0,
    Empirical = 1,
    Interval = 2,
    Bernstein = 3,
    Taylor = 4,
    LipschitzCovering = 5,
    Quantization = 6,
    Hybrid = 7
};
const char* certMethodName(CertMethod m);

enum class CertProfileKind : uint8_t {
    FastEmpirical = 0,
    BalancedSafe = 1,
    StrictCertified = 2,
    TopologyPreserving = 3,
    MaximumAccuracy = 4,
    CustomCertification = 5
};

struct CertProfile {
    CertProfileKind kind = CertProfileKind::FastEmpirical;
    std::string name = "fast_empirical";
    bool empiricalOnly = true;
    bool requireErrorCertificate = false;
    bool requireRegularityCertificate = false;
    bool requireBoundaryCertificate = false;
    bool requireTopologyCertificate = false;
    bool rejectQuantizationUnsafe = false;
    bool requireZeroSignMismatch = false;
    bool allowFallbackRegions = true;
    double errorTargetScale = 1.0;       // conservative bound must be <= scale * base target
    double customErrorTarget = -1.0;     // absolute override when >= 0
    double maxQuantizationRisk = 1e9;
    double maxTopologyRisk = 1e9;
    double maxUnresolvedFraction = 1.0;  // maximum unresolved region fraction for the profile
    int maxSubdivisionDepth = 8;
    double fpMargin = 1e-4;
};

CertProfile certProfileFromName(const std::string& name);
bool certProfileNameIsValid(const std::string& name);
CertProfile certProfileForConfig(const std::string& name, double errorTarget, double maxUnresolved,
                                 bool requireError, bool requireRegularity, bool requireSign,
                                 bool requireBoundary, bool requireTopology, bool rejectQuantization);
std::vector<std::string> certProfileNames();
std::string certProfileDescription(const CertProfile& p);

// Compact 32-byte region certificate record (cold-side / optional sidecar;
// never uploaded to GPU hot traversal data).
struct CertRecord {
    uint8_t status = 0;       // CertStatus
    uint8_t method = 0;       // CertMethod
    uint8_t precision = 0;    // 0 fp32, 1 fp16, 2 int16, 3 int8, 4 mixed
    uint8_t signClass = 0;    // 0 uncertain, 1 inside, 2 outside
    uint16_t flags = 0;       // bit0 error, bit1 quant, bit2 sign, bit3 regularity, bit4 boundary, bit5 topoCond, bit6 topoCert, bit7 unresolved
    uint16_t reserved = 0;
    float eps = 0.0f;         // conservative total error bound
    float quantEps = 0.0f;    // quantization error component
    float lip = 0.0f;         // Lipschitz/gradient bound
    float gradError = 0.0f;   // gradient-error bound
    float half = 0.0f;        // certified domain half-extent
    float signMargin = 0.0f;  // |field| lower bound outside zero band (0 if uncertain)
};
static_assert(sizeof(CertRecord) == 32, "CertRecord must stay 32 bytes");
std::array<uint8_t, 32> certPackRecord(const CertRecord& r);
CertRecord certUnpackRecord(const std::array<uint8_t, 32>& bytes);
std::string certRecordHex(const CertRecord& r);

enum CertRecordFlags : uint16_t {
    CertFlagError = 1u << 0,
    CertFlagQuantization = 1u << 1,
    CertFlagSign = 1u << 2,
    CertFlagRegularity = 1u << 3,
    CertFlagBoundary = 1u << 4,
    CertFlagTopologyConditional = 1u << 5,
    CertFlagTopologyCertified = 1u << 6,
    CertFlagUnresolved = 1u << 7,
    CertFlagRejected = 1u << 8
};

struct RegionCertEvidence {
    bool hasEmpiricalEvidence = false;
    bool hasErrorCertificate = false;
    bool hasSignCertificate = false;
    bool hasRegularityCertificate = false;
    bool hasBoundaryCertificate = false;
    bool hasConditionalTopologyCertificate = false;
    bool hasTopologyCertificate = false;
    bool quantizationSafe = true;
    bool finite = true;
    double empiricalError = 0.0;
    double certifiedError = 0.0;
    double quantizationError = 0.0;
    double gradientError = 0.0;
    double localLip = 0.0;
    double fieldMin = 0.0;
    double fieldMax = 0.0;
    double halfExtent = 0.0;
    double targetError = 0.0;
    double topologyRisk = 0.0;
    int signMismatchCount = 0;
    CertMethod method = CertMethod::Empirical;
    CertQuantFormat precision = CertQuantFormat::Fp32;
};

// Classify evidence strictly: never promote empirical evidence to a certificate
// and never infer topology from sampled sign agreement.  Returns false when the
// selected profile rejects the region (record.status is set to Rejected).
bool certClassifyRegion(const RegionCertEvidence& e, const CertProfile& profile, CertRecord& out);

// ---------------------------------------------------------------------------
// Safe stepping, hierarchy/blending and LOD interpolation bounds.
// ---------------------------------------------------------------------------
double certSafeStep(double absFieldValue, double errorBound, double lipUpperBound);
bool certIntervalSign(const CertInterval& field, CertInterval error, int& signClass); // 1 inside, 2 outside, 0 uncertain
CertInterval certRayStepInterval(const CertInterval& field, const CertInterval& error, const CertInterval& lip);

struct CertBlendBound {
    double valueError = 0.0;
    double gradientError = 0.0;
    double weightSumError = 0.0;
};
// errors[i], weightGradientMag[i] = |grad w_i|, fieldMag[i] = |D_i| bound,
// gradientErrors[i] = ||grad(D_i - D_hat_i)||.
CertBlendBound certBlendBound(const std::vector<double>& weights,
                              const std::vector<double>& errors,
                              const std::vector<double>& gradientErrors,
                              const std::vector<double>& fieldMag,
                              const std::vector<double>& weightGradientMag,
                              double weightSumRounding = 0.0);

struct CertLodInterpolation {
    double valueErrorBound = 0.0;
    double gradientErrorBound = 0.0;
    bool endpointsCertified = false;
    bool allIntermediateCertified = false;
};
CertLodInterpolation certInterpolateCertificate(double errorA, double errorB,
                                                double gradErrorA, double gradErrorB,
                                                bool endpointAErrorCertified, bool endpointBErrorCertified);
double certInterpolatedErrorAt(double errorA, double errorB, double t);

// ---------------------------------------------------------------------------
// Zero-set regularity / isotopy sufficient condition.
// ---------------------------------------------------------------------------
struct CertTopologyInput {
    double errorBound = 0.0;
    double gradientErrorBound = 0.0;
    double referenceGradientLowerBound = 0.0; // m > 0 on T_E if valid
    double declaredReach = 0.0;               // certified reach / smoothness radius
    double boundaryMinAbs = 0.0;              // min |reference| on domain boundary
    bool referenceSmoothOnBand = false;       // C^1 on {|D| <= errorBound}
    bool gradientLowerBoundValid = false;     // m was proved on T_E
    bool declaredReferenceSignedDistance = false; // 1-Lipschitz exact SDF convention
};
struct CertTopologyResult {
    CertStatus status = CertStatus::Uncertified;
    bool certified = false;
    bool conditional = false;
    bool rejected = false;
    std::string reason;
};
// Sufficient condition: if on T_E={|D|<=E} the reference is C^1 with
// ||grad D|| >= m and ||grad(D_hat-D)|| <= G < m, on the domain boundary
// |D| > E, and E < reach, then D_t=(1-t)D+t D_hat has nonzero gradient on T_E
// and no zeros outside T_E for every t in [0,1], so zero sets are isotopic.
CertTopologyResult certZeroSetIsotopyCondition(const CertTopologyInput& input);

// ---------------------------------------------------------------------------
// GPU/FP32 evaluation numerical error budget.
// ---------------------------------------------------------------------------
struct CertGpuBudget {
    double fp32Roundoff = 0.0;
    double decodeError = 0.0;
    double total = 0.0;
    int operations = 0;
};
// Conservative binary32 arithmetic budget gamma_n * sum(|terms|) for a
// straight-line evaluation, plus explicit decoded-coefficient error.
CertGpuBudget certGpuFp32Budget(int operations, double sumAbsTerms, double decodeError = 0.0);

// ---------------------------------------------------------------------------
// Self-test / production asset audit.
// ---------------------------------------------------------------------------
bool runCertificationSelftest(std::string& jsonOut, std::string* errOut = nullptr);
bool writeCertificationAudit(const std::string& assetPath, const std::string& outPath,
                             const std::string& profileName = "fast_empirical",
                             double targetError = -1.0,
                             std::string* errOut = nullptr);

} // namespace sdfc
