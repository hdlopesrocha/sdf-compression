#include "Certification.hpp"
#include "Representation.hpp"
#include "Serialization.hpp"
#include "XdfBuilder.hpp"
#include "Codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace sdfc {

namespace {

inline double certDown(double x) {
    if (std::isnan(x)) return -std::numeric_limits<double>::infinity();
    if (!std::isfinite(x)) return x;
    return std::nextafter(x, -std::numeric_limits<double>::infinity());
}
inline double certUp(double x) {
    if (std::isnan(x)) return std::numeric_limits<double>::infinity();
    if (!std::isfinite(x)) return x;
    return std::nextafter(x, std::numeric_limits<double>::infinity());
}
inline CertInterval certWide() {
    return CertInterval(-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity());
}
inline CertInterval certSafeMul(const CertInterval& a, const CertInterval& b) {
    if (std::isnan(a.lo) || std::isnan(a.hi) || std::isnan(b.lo) || std::isnan(b.hi)) return certWide();
    return certMul(a, b);
}
inline CertInterval certPowInt(CertInterval a, int e) {
    CertInterval r(1.0);
    for (int i = 0; i < e; ++i) r = certMul(r, a);
    if (e == 0) return CertInterval(1.0);
    return r;
}
inline double certMaxAbsBox(const double lo[3], const double hi[3]) {
    double m = 0.0;
    for (int i = 0; i < 3; ++i) m = std::max(m, std::max(std::fabs(lo[i]), std::fabs(hi[i])));
    return m;
}

// Monomial exponents for the 10 local polynomial terms.
constexpr int kMonoExp[10][3] = {
    {0,0,0}, {1,0,0}, {0,1,0}, {0,0,1},
    {2,0,0}, {1,1,0}, {1,0,1}, {0,2,0}, {0,1,1}, {0,0,2}
};
int monoIndex(int ex, int ey, int ez) {
    for (int i = 0; i < 10; ++i)
        if (kMonoExp[i][0] == ex && kMonoExp[i][1] == ey && kMonoExp[i][2] == ez) return i;
    return -1;
}

// Compensated tiny value handling for rigorous interval wrappers.
bool certAllFinite(const double c[kCertPolyTerms], int terms) {
    if (terms < 1 || terms > 10) return false;
    for (int i = 0; i < terms; ++i) if (!std::isfinite(c[i])) return false;
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Interval implementation
// ---------------------------------------------------------------------------
CertInterval certInterval(double v) { return CertInterval(v, v); }
CertInterval certIntervalDown(double v) { return CertInterval(certDown(v), certDown(v)); }
CertInterval certIntervalUp(double v) { return CertInterval(certUp(v), certUp(v)); }

double CertInterval::mag() const { return std::max(std::fabs(lo), std::fabs(hi)); }
bool CertInterval::finite() const { return std::isfinite(lo) && std::isfinite(hi); }

CertInterval CertInterval::abs() const {
    if (lo >= 0.0) return *this;
    if (hi <= 0.0) return CertInterval(-hi, -lo);
    return CertInterval(0.0, std::max(-lo, hi));
}
CertInterval CertInterval::square() const {
    if (lo >= 0.0) return CertInterval(certDown(lo * lo), certUp(hi * hi));
    if (hi <= 0.0) return CertInterval(certDown(hi * hi), certUp(lo * lo));
    return CertInterval(0.0, certUp(std::max(lo * lo, hi * hi)));
}
CertInterval CertInterval::sqrt() const {
    if (hi < 0.0) return certWide();
    double l = lo <= 0.0 ? 0.0 : certDown(std::sqrt(std::max(0.0, lo)));
    double h = certUp(std::sqrt(std::max(0.0, hi)));
    if (l < 0.0) l = 0.0;
    return CertInterval(l, h);
}

CertInterval certAdd(const CertInterval& a, const CertInterval& b) {
    if (std::isnan(a.lo + b.lo) || std::isnan(a.hi + b.hi)) return certWide();
    return CertInterval(certDown(a.lo + b.lo), certUp(a.hi + b.hi));
}
CertInterval certSub(const CertInterval& a, const CertInterval& b) {
    if (std::isnan(a.lo - b.hi) || std::isnan(a.hi - b.lo)) return certWide();
    return CertInterval(certDown(a.lo - b.hi), certUp(a.hi - b.lo));
}
CertInterval certMul(const CertInterval& a, const CertInterval& b) {
    if (!std::isfinite(a.lo) || !std::isfinite(a.hi) || !std::isfinite(b.lo) || !std::isfinite(b.hi)) {
        // Handle infinities with sign knowledge conservatively.
        if (a.contains(0.0) || b.contains(0.0)) return certWide();
        double p[4] = {a.lo*b.lo, a.lo*b.hi, a.hi*b.lo, a.hi*b.hi};
        double mn = p[0], mx = p[0];
        for (int i = 1; i < 4; ++i) { if (std::isnan(p[i])) return certWide(); mn = std::min(mn, p[i]); mx = std::max(mx, p[i]); }
        return CertInterval(certDown(mn), certUp(mx));
    }
    double p[4] = {a.lo*b.lo, a.lo*b.hi, a.hi*b.lo, a.hi*b.hi};
    double mn = p[0], mx = p[0];
    for (int i = 1; i < 4; ++i) { mn = std::min(mn, p[i]); mx = std::max(mx, p[i]); }
    return CertInterval(certDown(mn), certUp(mx));
}
CertInterval certDiv(const CertInterval& a, const CertInterval& b) {
    if (b.lo <= 0.0 && b.hi >= 0.0) return certWide();
    CertInterval inv(certDown(1.0 / b.hi), certUp(1.0 / b.lo));
    // The reciprocal formula above works for both signs: if b<0, 1/b.hi <= 1/b.lo.
    if (b.lo > 0.0) inv = CertInterval(certDown(1.0 / b.hi), certUp(1.0 / b.lo));
    else inv = CertInterval(certDown(1.0 / b.hi), certUp(1.0 / b.lo));
    return certMul(a, inv);
}
CertInterval certMin(const CertInterval& a, const CertInterval& b) {
    return CertInterval(std::min(a.lo, b.lo), std::min(a.hi, b.hi));
}
CertInterval certMax(const CertInterval& a, const CertInterval& b) {
    return CertInterval(std::max(a.lo, b.lo), std::max(a.hi, b.hi));
}
CertInterval certScale(const CertInterval& a, double s) { return certMul(a, CertInterval(s)); }
CertInterval certShift(const CertInterval& a, double s) { return certAdd(a, CertInterval(s)); }

double certEps64() { return std::numeric_limits<double>::epsilon() * 0.5; }
double certEps32() { return std::numeric_limits<float>::epsilon() * 0.5; }

// ---------------------------------------------------------------------------
// Quadratic evaluation / gradient
// ---------------------------------------------------------------------------
double certEvalQuadratic(const double c[kCertPolyTerms], int terms, double x, double y, double z) {
    if (terms <= 1) return c[0];
    double v = c[0] + c[1]*x + c[2]*y + c[3]*z;
    if (terms >= 10)
        v += c[4]*x*x + c[5]*x*y + c[6]*x*z + c[7]*y*y + c[8]*y*z + c[9]*z*z;
    return v;
}

CertInterval certEvalQuadraticInterval(const double c[kCertPolyTerms], int terms,
                                       const CertInterval& x, const CertInterval& y, const CertInterval& z) {
    if (terms <= 0 || terms > 10) return certWide();
    CertInterval r(c[0]);
    if (terms >= 4) {
        r = certAdd(r, certAdd(certMul(certInterval(c[1]), x),
                    certAdd(certMul(certInterval(c[2]), y), certMul(certInterval(c[3]), z))));
    }
    if (terms >= 10) {
        CertInterval q = certMul(certInterval(c[4]), x.square());
        q = certAdd(q, certMul(certInterval(c[5]), certMul(x, y)));
        q = certAdd(q, certMul(certInterval(c[6]), certMul(x, z)));
        q = certAdd(q, certMul(certInterval(c[7]), y.square()));
        q = certAdd(q, certMul(certInterval(c[8]), certMul(y, z)));
        q = certAdd(q, certMul(certInterval(c[9]), z.square()));
        r = certAdd(r, q);
    }
    return r;
}

CertInterval certEvalQuadraticBox(const double c[kCertPolyTerms], int terms,
                                  const double lo[3], const double hi[3]) {
    return certEvalQuadraticInterval(c, terms, CertInterval(lo[0], hi[0]),
                                     CertInterval(lo[1], hi[1]), CertInterval(lo[2], hi[2]));
}

CertInterval certQuadraticGradientComponent(const double c[kCertPolyTerms], int terms,
                                            const double lo[3], const double hi[3], int axis) {
    if (terms <= 1) return CertInterval(0.0);
    CertInterval x(lo[0], hi[0]), y(lo[1], hi[1]), z(lo[2], hi[2]);
    if (terms < 10) {
        if (axis == 0) return CertInterval(c[1]);
        if (axis == 1) return CertInterval(c[2]);
        return CertInterval(c[3]);
    }
    if (axis == 0) {
        CertInterval r(c[1]);
        r = certAdd(r, certMul(certInterval(2.0 * c[4]), x));
        r = certAdd(r, certMul(certInterval(c[5]), y));
        r = certAdd(r, certMul(certInterval(c[6]), z));
        return r;
    }
    if (axis == 1) {
        CertInterval r(c[2]);
        r = certAdd(r, certMul(certInterval(c[5]), x));
        r = certAdd(r, certMul(certInterval(2.0 * c[7]), y));
        r = certAdd(r, certMul(certInterval(c[8]), z));
        return r;
    }
    CertInterval r(c[3]);
    r = certAdd(r, certMul(certInterval(c[6]), x));
    r = certAdd(r, certMul(certInterval(c[8]), y));
    r = certAdd(r, certMul(certInterval(2.0 * c[9]), z));
    return r;
}

double certQuadraticGradientUpperBound(const double c[kCertPolyTerms], int terms,
                                       const double lo[3], const double hi[3], double halfExtent) {
    if (terms <= 1 || !certAllFinite(c, terms)) return 0.0;
    if (terms < 10) {
        double g = std::sqrt(c[1]*c[1] + c[2]*c[2] + c[3]*c[3]);
        return certUp(g / std::max(halfExtent, 1e-30));
    }
    // Gradient affine: max norm over box attained at one of its eight vertices.
    double best = 0.0;
    for (int v = 0; v < 8; ++v) {
        double x = (v & 1) ? hi[0] : lo[0];
        double y = (v & 2) ? hi[1] : lo[1];
        double z = (v & 4) ? hi[2] : lo[2];
        double gx = c[1] + 2.0*c[4]*x + c[5]*y + c[6]*z;
        double gy = c[2] + c[5]*x + 2.0*c[7]*y + c[8]*z;
        double gz = c[3] + c[6]*x + c[8]*y + 2.0*c[9]*z;
        best = std::max(best, std::sqrt(gx*gx + gy*gy + gz*gz));
    }
    // Allow a small outward pad for floating-point gradient evaluation.
    double pad = 64.0 * certEps64() * (best + 1.0);
    return certUp((best + pad) / std::max(halfExtent, 1e-30));
}

// ---------------------------------------------------------------------------
// Bernstein utilities
// ---------------------------------------------------------------------------
void certPowerToBernstein1D(const double* power, int degree, double* bernstein) {
    auto binom = [](int n, int k) -> double {
        if (k < 0 || k > n) return 0.0;
        double r = 1.0;
        for (int i = 0; i < k; ++i) r = r * double(n - i) / double(i + 1);
        return r;
    };
    for (int k = 0; k <= degree; ++k) {
        double s = 0.0;
        for (int j = 0; j <= k; ++j) {
            double w = binom(k, j) / binom(degree, j);
            s += power[j] * w;
        }
        bernstein[k] = s;
    }
}

void certElevateBernstein1D(const double* in, int degree, double* out, int newDegree) {
    auto binom = [](int n, int k) -> double {
        if (k < 0 || k > n) return 0.0;
        double r = 1.0;
        for (int i = 0; i < k; ++i) r = r * double(n - i) / double(i + 1);
        return r;
    };
    if (newDegree < degree) { for (int i = 0; i <= newDegree; ++i) out[i] = in[i]; return; }
    for (int k = 0; k <= newDegree; ++k) {
        double s = 0.0;
        for (int j = 0; j <= degree; ++j) {
            int kj = k - j;
            if (kj < 0 || kj > newDegree - degree) continue;
            double w = binom(degree, j) * binom(newDegree - degree, kj) / binom(newDegree, k);
            s += in[j] * w;
        }
        out[k] = s;
    }
}

void certQuadraticToBernsteinOnBox(const double c[kCertPolyTerms], int terms,
                                   const double lo[3], const double hi[3],
                                   double outB[3][3][3], double* padOut) {
    double P[3][3][3] = {};
    if (terms >= 1) P[0][0][0] = c[0];
    if (terms >= 4) {
        P[1][0][0] = c[1]; P[0][1][0] = c[2]; P[0][0][1] = c[3];
    }
    if (terms >= 10) {
        P[2][0][0] = c[4]; P[1][1][0] = c[5]; P[1][0][1] = c[6];
        P[0][2][0] = c[7]; P[0][1][1] = c[8]; P[0][0][2] = c[9];
    }
    // Transform one axis at a time from power to degree-2 Bernstein on [lo,hi].
    double Q[3][3][3] = {};
    double maxAbs = 0.0;
    for (int ax = 0; ax < 3; ++ax) {
        double a = lo[ax], b = hi[ax] - lo[ax];
        double M[3][3] = {
            {1.0, a, a*a},
            {1.0, a + b*0.5, a*a + a*b},
            {1.0, a + b, (a + b)*(a + b)}
        };
        // apply contraction on axis `ax` to P -> Q
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) Q[i][j][k] = 0.0;
        for (int outIdx = 0; outIdx < 3; ++outIdx) {
            for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) {
                double acc = 0.0;
                for (int inIdx = 0; inIdx < 3; ++inIdx) {
                    double coeff;
                    if (ax == 0) coeff = P[inIdx][j][k];
                    else if (ax == 1) coeff = P[j][inIdx][k];
                    else coeff = P[j][k][inIdx];
                    acc += M[outIdx][inIdx] * coeff;
                }
                if (ax == 0) Q[outIdx][j][k] = acc;
                else if (ax == 1) Q[j][outIdx][k] = acc;
                else Q[j][k][outIdx] = acc;
                maxAbs = std::max(maxAbs, std::fabs(acc));
            }
        }
        std::memcpy(P, Q, sizeof(P));
    }
    std::memcpy(outB, P, sizeof(P));
    if (padOut) *padOut = 128.0 * certEps64() * (maxAbs + 1.0);
}

CertInterval certBernsteinRange(const double B[3][3][3], double pad) {
    double mn = B[0][0][0], mx = B[0][0][0];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) {
        mn = std::min(mn, B[i][j][k]); mx = std::max(mx, B[i][j][k]);
    }
    return CertInterval(certDown(mn - pad), certUp(mx + pad));
}

CertInterval certBernsteinQuadraticRangeOnBox(const double c[kCertPolyTerms], int terms,
                                              const double lo[3], const double hi[3]) {
    double B[3][3][3]; double pad = 0.0;
    certQuadraticToBernsteinOnBox(c, terms, lo, hi, B, &pad);
    return certBernsteinRange(B, pad);
}

// ---------------------------------------------------------------------------
// Taylor model arithmetic
// ---------------------------------------------------------------------------
CertTaylorModel certTaylorFromQuadratic(const double c[kCertPolyTerms], int terms) {
    CertTaylorModel m;
    m.terms = kCertPolyTerms;
    for (int i = 0; i < 10; ++i) m.c[i] = (i < terms) ? c[i] : 0.0;
    m.remainder = CertInterval(0.0);
    for (int a = 0; a < 3; ++a) m.remainderGrad[a] = CertInterval(0.0);
    return m;
}
CertTaylorModel certTaylorConstant(double value) {
    CertTaylorModel m; m.c[0] = value; return m;
}
CertTaylorModel certTaylorVariable(int axis) {
    CertTaylorModel m;
    if (axis >= 0 && axis < 3) m.c[1 + axis] = 1.0;
    return m;
}
CertTaylorModel certTaylorAdd(const CertTaylorModel& a, const CertTaylorModel& b) {
    CertTaylorModel r;
    for (int i = 0; i < 10; ++i) r.c[i] = a.c[i] + b.c[i];
    r.remainder = certAdd(a.remainder, b.remainder);
    for (int ax = 0; ax < 3; ++ax) r.remainderGrad[ax] = certAdd(a.remainderGrad[ax], b.remainderGrad[ax]);
    return r;
}
CertTaylorModel certTaylorSub(const CertTaylorModel& a, const CertTaylorModel& b) {
    CertTaylorModel r;
    for (int i = 0; i < 10; ++i) r.c[i] = a.c[i] - b.c[i];
    r.remainder = certSub(a.remainder, b.remainder);
    for (int ax = 0; ax < 3; ++ax) r.remainderGrad[ax] = certSub(a.remainderGrad[ax], b.remainderGrad[ax]);
    return r;
}

CertTaylorModel certTaylorMul(const CertTaylorModel& a, const CertTaylorModel& b,
                              const double lo[3], const double hi[3]) {
    CertTaylorModel out;
    CertInterval box[3] = {CertInterval(lo[0], hi[0]), CertInterval(lo[1], hi[1]), CertInterval(lo[2], hi[2])};
    // Product polynomial (degree <= 4) split into degree <= 2 coefficients plus remainder.
    double newC[10] = {0};
    CertInterval rem(0.0);
    CertInterval remGrad[3] = {CertInterval(0.0), CertInterval(0.0), CertInterval(0.0)};
    auto monoInterval = [&](const int e[3]) -> CertInterval {
        CertInterval m(1.0);
        for (int ax = 0; ax < 3; ++ax) if (e[ax] > 0) m = certMul(m, certPowInt(box[ax], e[ax]));
        return m;
    };
    auto monoGradInterval = [&](const int e[3], int ax) -> CertInterval {
        if (e[ax] == 0) return CertInterval(0.0);
        int e2[3] = {e[0], e[1], e[2]}; e2[ax] -= 1;
        CertInterval m = certInterval((double)e[ax]);
        for (int a2 = 0; a2 < 3; ++a2) if (e2[a2] > 0) m = certMul(m, certPowInt(box[a2], e2[a2]));
        return m;
    };
    for (int i = 0; i < 10; ++i) {
        if (a.c[i] == 0.0) continue;
        for (int j = 0; j < 10; ++j) {
            if (b.c[j] == 0.0) continue;
            int e[3] = {kMonoExp[i][0] + kMonoExp[j][0],
                        kMonoExp[i][1] + kMonoExp[j][1],
                        kMonoExp[i][2] + kMonoExp[j][2]};
            double prod = a.c[i] * b.c[j];
            int idx = monoIndex(e[0], e[1], e[2]);
            if (idx >= 0) {
                newC[idx] += prod;
                // Accumulate floating-point rounding of the retained coefficient.
                double err = 8.0 * certEps64() * (std::fabs(prod) + std::fabs(newC[idx]) + 1e-300);
                rem = certAdd(rem, certMul(CertInterval(-err, err), monoInterval(e)));
                double errG[3];
                for (int ax = 0; ax < 3; ++ax) {
                    errG[ax] = 8.0 * certEps64() * (std::fabs(prod) + 1e-300);
                    remGrad[ax] = certAdd(remGrad[ax], certMul(CertInterval(-errG[ax], errG[ax]), monoGradInterval(e, ax)));
                }
            } else {
                // Truncated high-degree term (exact product plus rounding uncertainty).
                double err = 8.0 * certEps64() * (std::fabs(prod) + 1e-300);
                CertInterval ci(prod - err, prod + err);
                rem = certAdd(rem, certMul(ci, monoInterval(e)));
                for (int ax = 0; ax < 3; ++ax) {
                    CertInterval ciPad(prod - err, prod + err);
                    remGrad[ax] = certAdd(remGrad[ax], certMul(ciPad, monoGradInterval(e, ax)));
                }
            }
        }
    }
    out.terms = kCertPolyTerms;
    for (int i = 0; i < 10; ++i) out.c[i] = newC[i];
    // Cross terms with interval remainders.
    CertInterval pA = certEvalQuadraticInterval(a.c, 10, box[0], box[1], box[2]);
    CertInterval pB = certEvalQuadraticInterval(b.c, 10, box[0], box[1], box[2]);
    CertInterval cross1 = certMul(pA, b.remainder);
    CertInterval cross2 = certMul(pB, a.remainder);
    CertInterval cross3 = certMul(a.remainder, b.remainder);
    rem = certAdd(rem, certAdd(cross1, certAdd(cross2, cross3)));
    for (int ax = 0; ax < 3; ++ax) {
        CertInterval gA = certQuadraticGradientComponent(a.c, 10, lo, hi, ax);
        CertInterval gB = certQuadraticGradientComponent(b.c, 10, lo, hi, ax);
        CertInterval t = certMul(gA, b.remainder);
        t = certAdd(t, certMul(pA, b.remainderGrad[ax]));
        t = certAdd(t, certMul(gB, a.remainder));
        t = certAdd(t, certMul(pB, a.remainderGrad[ax]));
        t = certAdd(t, certMul(a.remainderGrad[ax], b.remainder));
        t = certAdd(t, certMul(a.remainder, b.remainderGrad[ax]));
        remGrad[ax] = certAdd(remGrad[ax], t);
    }
    out.remainder = rem;
    for (int ax = 0; ax < 3; ++ax) out.remainderGrad[ax] = remGrad[ax];
    return out;
}

CertInterval certTaylorEvalInterval(const CertTaylorModel& m, const double lo[3], const double hi[3]) {
    CertInterval poly = certEvalQuadraticInterval(m.c, 10, CertInterval(lo[0], hi[0]),
                                                  CertInterval(lo[1], hi[1]), CertInterval(lo[2], hi[2]));
    return certAdd(poly, m.remainder);
}
CertInterval certTaylorGradientComponent(const CertTaylorModel& m, const double lo[3], const double hi[3], int axis) {
    CertInterval g = certQuadraticGradientComponent(m.c, 10, lo, hi, axis);
    if (axis >= 0 && axis < 3) g = certAdd(g, m.remainderGrad[axis]);
    return g;
}

// ---------------------------------------------------------------------------
// Covering geometry
// ---------------------------------------------------------------------------
double certTrueCoveringRadius(double halfExtent, int pointsPerAxis) {
    if (pointsPerAxis < 2 || !(halfExtent > 0.0)) return std::numeric_limits<double>::infinity();
    return std::sqrt(3.0) * halfExtent / double(pointsPerAxis - 1);
}
double certLegacyHalfCoveringRadius(double halfExtent, int pointsPerAxis) {
    return 0.5 * certTrueCoveringRadius(halfExtent, pointsPerAxis);
}
bool certSamplesAreTensorLattice(const std::vector<std::array<double,3>>& samples, int pointsPerAxis) {
    if (pointsPerAxis < 2 || samples.size() != (size_t)pointsPerAxis * pointsPerAxis * pointsPerAxis) return false;
    // Verify that each coordinate has exactly N distinct values appearing N^2 times
    // and every combination is present (up to a small tolerance).
    for (int ax = 0; ax < 3; ++ax) {
        std::vector<double> vals;
        for (const auto& s : samples) vals.push_back(s[ax]);
        std::sort(vals.begin(), vals.end());
        std::vector<double> uniq;
        for (double v : vals) {
            if (uniq.empty() || std::fabs(v - uniq.back()) > 1e-9) uniq.push_back(v);
        }
        if ((int)uniq.size() != pointsPerAxis) return false;
        for (int i = 0; i < pointsPerAxis; ++i) {
            int c = 0;
            for (double v : vals) if (std::fabs(v - uniq[i]) <= 1e-9) c++;
            if (c < pointsPerAxis * pointsPerAxis) return false;
        }
    }
    // Check each grid point exists.
    std::vector<double> axes[3];
    for (int ax = 0; ax < 3; ++ax) {
        for (const auto& s : samples) axes[ax].push_back(s[ax]);
        std::sort(axes[ax].begin(), axes[ax].end());
        axes[ax].erase(std::unique(axes[ax].begin(), axes[ax].end(), [](double a, double b){ return std::fabs(a-b)<=1e-9; }), axes[ax].end());
    }
    for (double x : axes[0]) for (double y : axes[1]) for (double z : axes[2]) {
        bool found = false;
        for (const auto& s : samples)
            if (std::fabs(s[0]-x) <= 1e-9 && std::fabs(s[1]-y) <= 1e-9 && std::fabs(s[2]-z) <= 1e-9) { found = true; break; }
        if (!found) return false;
    }
    return true;
}
double certConservativeCoveringRadius(const std::vector<std::array<double,3>>& samples,
                                      const double boxMin[3], const double boxMax[3]) {
    if (samples.empty()) return std::numeric_limits<double>::infinity();
    // Pick the sample whose farthest box corner distance is minimal.  For every
    // query point x and that sample s, dist(x,s) <= max_corner dist(corner,s), so
    // this is a valid (loose) covering radius; nearest sample is at least as close.
    double best = std::numeric_limits<double>::infinity();
    for (const auto& s : samples) {
        double worst = 0.0;
        for (int c = 0; c < 8; ++c) {
            double dx = ((c & 1) ? boxMax[0] : boxMin[0]) - s[0];
            double dy = ((c & 2) ? boxMax[1] : boxMin[1]) - s[1];
            double dz = ((c & 4) ? boxMax[2] : boxMin[2]) - s[2];
            worst = std::max(worst, std::sqrt(dx*dx + dy*dy + dz*dz));
        }
        best = std::min(best, worst);
    }
    return certUp(best);
}

// ---------------------------------------------------------------------------
// Quantization-aware certification
// ---------------------------------------------------------------------------
const char* certQuantFormatName(CertQuantFormat f) {
    switch (f) {
        case CertQuantFormat::Fp32: return "fp32";
        case CertQuantFormat::Fp16: return "fp16";
        case CertQuantFormat::Int16: return "int16";
        case CertQuantFormat::Int8: return "int8";
    }
    return "unknown";
}

uint16_t certFloatToHalfBits(float value) {
    uint32_t f;
    std::memcpy(&f, &value, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    uint32_t mant = f & 0x007FFFFFu;
    int exp = int((f >> 23) & 0xFFu) - 127;
    if (exp == 128) return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp < -14) {
        // Subnormal half (or underflow to zero).
        int rshift = -(exp + 1);
        if (rshift >= 24) return (uint16_t)sign;
        uint64_t M = (uint64_t)(mant | 0x00800000u);
        uint64_t half = M >> rshift;
        uint64_t rem = M & ((1ULL << rshift) - 1ULL);
        uint64_t halfway = 1ULL << (rshift - 1);
        if (rem > halfway || (rem == halfway && (half & 1ULL))) half++;
        if (half >= 0x400ULL) return (uint16_t)(sign | 0x0400u);
        return (uint16_t)(sign | (uint16_t)half);
    }
    int he = exp + 15;
    uint32_t hm = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm == 0x400u) { hm = 0; he++; if (he >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)he << 10) | hm);
}
float certHalfBitsToFloat(uint16_t bits) {
    uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    uint32_t exp = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; e--; }
            mant &= 0x3FFu;
            f = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) f = sign | 0x7F800000u | (mant << 13);
    else f = sign | ((exp + 112u) << 23) | (mant << 13);
    float out; std::memcpy(&out, &f, 4); return out;
}

CertQuantizedPolynomial certQuantizeAndDecode(const double raw[kCertPolyTerms], int terms,
                                              CertQuantFormat format, double stepOverride) {
    CertQuantizedPolynomial q;
    q.format = format;
    q.terms = terms;
    for (int i = 0; i < terms; ++i) q.raw32[i] = (double)(float)raw[i];
    auto padErr = [](double mag) { return 8.0 * certEps64() * (mag + 1e-30); };
    if (format == CertQuantFormat::Fp32) {
        q.step = 1.0;
        for (int i = 0; i < terms; ++i) {
            q.decoded[i] = q.raw32[i];
            q.coeffError[i] = std::fabs(raw[i] - q.decoded[i]) + padErr(std::fabs(raw[i]));
        }
    } else if (format == CertQuantFormat::Fp16) {
        q.step = 1.0;
        for (int i = 0; i < terms; ++i) {
            float f = (float)q.raw32[i];
            uint16_t h = certFloatToHalfBits(f);
            double dec = (double)certHalfBitsToFloat(h);
            q.decoded[i] = dec;
            q.coeffError[i] = std::fabs(raw[i] - dec) + padErr(std::fabs(raw[i]));
        }
    } else {
        int qmax = (format == CertQuantFormat::Int16) ? 32767 : 127;
        double maxabs = 0.0;
        for (int i = 0; i < terms; ++i) maxabs = std::max(maxabs, std::fabs(q.raw32[i]));
        float stepF;
        if (stepOverride > 0.0) stepF = (float)stepOverride;
        else stepF = maxabs > 1e-8 ? (float)(maxabs / double(qmax)) : 1.0f;
        q.step = (double)stepF;
        for (int i = 0; i < terms; ++i) {
            double ratio = q.raw32[i] / q.step;
            long long qi = (long long)std::llround(ratio);
            qi = std::clamp<long long>(qi, -qmax, qmax);
            float decF = (float)((float)qi * stepF);
            double dec = (double)decF;
            q.decoded[i] = dec;
            double mag = std::max(std::fabs(q.raw32[i]), std::fabs(dec));
            double pad = std::max(padErr(mag), 4.0 * certEps32() * (mag + q.step));
            q.coeffError[i] = std::fabs(raw[i] - dec) + pad;
        }
    }
    // Conservative error polynomial bound over |u_i|<=1: sum_i coeffError_i * |mono_i| <= sum_i coeffError_i.
    double sum = 0.0;
    for (int i = 0; i < terms; ++i) sum = certUp(sum + q.coeffError[i]);
    q.quantizationBound = sum;
    return q;
}

CertInterval certQuantizationPolynomialInterval(const CertQuantizedPolynomial& q,
                                                const CertInterval& x, const CertInterval& y, const CertInterval& z) {
    double ec[kCertPolyTerms] = {};
    for (int i = 0; i < 10; ++i) ec[i] = (i < q.terms) ? q.coeffError[i] : 0.0;
    CertInterval e = certEvalQuadraticInterval(ec, q.terms, x, y, z);
    // Error coefficients are non-negative; absolute value of a symmetric error
    // polynomial is bounded by evaluating with non-negative magnitudes.
    if (q.terms < 10) return CertInterval(0.0, std::fabs(e.lo) + std::fabs(e.hi));
    return CertInterval(0.0, std::fabs(e.lo) + std::fabs(e.hi));
}

// ---------------------------------------------------------------------------
// Status/profile/records
// ---------------------------------------------------------------------------
const char* certStatusName(CertStatus s) {
    switch (s) {
        case CertStatus::Uncertified: return "uncertified";
        case CertStatus::Empirical: return "empirical";
        case CertStatus::ErrorCertified: return "error_certified";
        case CertStatus::SignCertified: return "sign_certified";
        case CertStatus::RegularityCertified: return "regularity_certified";
        case CertStatus::BoundaryCertified: return "boundary_certified";
        case CertStatus::ConditionalTopologyCertified: return "conditional_topology_certified";
        case CertStatus::TopologyCertified: return "topology_certified";
        case CertStatus::Rejected: return "rejected";
    }
    return "uncertified";
}
bool certParseStatus(const std::string& name, CertStatus& out) {
    for (int i = 0; i <= (int)CertStatus::Rejected; ++i) {
        CertStatus s = (CertStatus)i;
        if (name == certStatusName(s)) { out = s; return true; }
    }
    return false;
}
const char* certMethodName(CertMethod m) {
    switch (m) {
        case CertMethod::None: return "none";
        case CertMethod::Empirical: return "empirical";
        case CertMethod::Interval: return "interval";
        case CertMethod::Bernstein: return "bernstein";
        case CertMethod::Taylor: return "taylor";
        case CertMethod::LipschitzCovering: return "lipschitz_covering";
        case CertMethod::Quantization: return "quantization";
        case CertMethod::Hybrid: return "hybrid";
    }
    return "none";
}

CertProfile certProfileFromName(const std::string& in) {
    std::string name = in;
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c){ return (char)std::tolower(c); });
    if (name.empty() || name == "off" || name == "legacy" || name == "empirical") name = "fast_empirical";
    CertProfile p;
    p.name = name;
    if (name == "fast_empirical") {
        p.kind = CertProfileKind::FastEmpirical;
        p.empiricalOnly = true;
    } else if (name == "balanced_safe") {
        p.kind = CertProfileKind::BalancedSafe;
        p.name = "balanced_safe";
        p.empiricalOnly = false;
        p.requireErrorCertificate = true;
        p.requireRegularityCertificate = false;
        p.rejectQuantizationUnsafe = true;
        p.maxQuantizationRisk = 0.5;
        p.errorTargetScale = 8.0;
        p.maxUnresolvedFraction = 0.5;
        p.maxSubdivisionDepth = 8;
    } else if (name == "strict_certified") {
        p.kind = CertProfileKind::StrictCertified;
        p.name = "strict_certified";
        p.empiricalOnly = false;
        p.requireErrorCertificate = true;
        p.requireRegularityCertificate = true;
        p.rejectQuantizationUnsafe = true;
        p.maxQuantizationRisk = 0.25;
        p.errorTargetScale = 1.0;
        p.maxTopologyRisk = 0.25;
        p.maxUnresolvedFraction = 0.0;
        p.maxSubdivisionDepth = 8;
    } else if (name == "topology_preserving") {
        p.kind = CertProfileKind::TopologyPreserving;
        p.name = "topology_preserving";
        p.empiricalOnly = false;
        p.requireErrorCertificate = true;
        p.requireRegularityCertificate = true;
        p.rejectQuantizationUnsafe = true;
        p.requireZeroSignMismatch = true;
        p.maxQuantizationRisk = 0.15;
        p.maxTopologyRisk = 0.05;
        p.errorTargetScale = 1.0;
        p.maxUnresolvedFraction = 0.0;
        p.maxSubdivisionDepth = 8;
    } else if (name == "maximum_accuracy") {
        p.kind = CertProfileKind::MaximumAccuracy;
        p.name = "maximum_accuracy";
        p.empiricalOnly = false;
        p.requireErrorCertificate = true;
        p.requireRegularityCertificate = true;
        p.rejectQuantizationUnsafe = true;
        p.requireZeroSignMismatch = false;
        p.maxQuantizationRisk = 0.05;
        p.maxTopologyRisk = 0.10;
        p.errorTargetScale = 0.5;
        p.maxUnresolvedFraction = 0.0;
        p.maxSubdivisionDepth = 8;
    } else if (name == "custom_certification") {
        p.kind = CertProfileKind::CustomCertification;
        p.name = "custom_certification";
        p.empiricalOnly = false;
        p.requireErrorCertificate = true;
        p.requireRegularityCertificate = false;
        p.rejectQuantizationUnsafe = true;
        p.maxQuantizationRisk = 0.5;
        p.errorTargetScale = 1.0;
        p.maxUnresolvedFraction = 1.0;
    } else {
        p.name = "fast_empirical";
        p.kind = CertProfileKind::FastEmpirical;
        p.empiricalOnly = true;
    }
    return p;
}
bool certProfileNameIsValid(const std::string& in) {
    std::string name = in;
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c){ return (char)std::tolower(c); });
    if (name == "off" || name == "legacy" || name == "empirical") return true;
    for (const auto& n : certProfileNames()) if (name == n) return true;
    return false;
}

CertProfile certProfileForConfig(const std::string& name, double errorTarget, double maxUnresolved,
                                 bool requireError, bool requireRegularity, bool requireSign,
                                 bool requireBoundary, bool requireTopology, bool rejectQuantization) {
    CertProfile p = certProfileFromName(name);
    if (p.kind == CertProfileKind::CustomCertification) {
        p.customErrorTarget = errorTarget >= 0.0 ? errorTarget : p.customErrorTarget;
        p.requireErrorCertificate = requireError || p.requireErrorCertificate;
        p.requireRegularityCertificate = requireRegularity;
        p.requireBoundaryCertificate = requireBoundary;
        p.requireTopologyCertificate = requireTopology;
        p.rejectQuantizationUnsafe = rejectQuantization || p.rejectQuantizationUnsafe;
    } else if (errorTarget >= 0.0) {
        p.customErrorTarget = errorTarget;
    }
    if (maxUnresolved >= 0.0) p.maxUnresolvedFraction = maxUnresolved;
    return p;
}
std::vector<std::string> certProfileNames() {
    return {"fast_empirical", "balanced_safe", "strict_certified", "topology_preserving",
            "maximum_accuracy", "custom_certification"};
}
std::string certProfileDescription(const CertProfile& p) {
    std::ostringstream o;
    o << "profile=" << p.name
      << " empiricalOnly=" << (p.empiricalOnly ? "yes" : "no")
      << " requireError=" << (p.requireErrorCertificate ? "yes" : "no")
      << " requireRegularity=" << (p.requireRegularityCertificate ? "yes" : "no")
      << " rejectQuantUnsafe=" << (p.rejectQuantizationUnsafe ? "yes" : "no")
      << " maxQuantRisk=" << p.maxQuantizationRisk
      << " errorTargetScale=" << p.errorTargetScale
      << " maxTopologyRisk=" << p.maxTopologyRisk
      << " maxUnresolvedFraction=" << p.maxUnresolvedFraction;
    return o.str();
}

std::array<uint8_t, 32> certPackRecord(const CertRecord& r) {
    std::array<uint8_t, 32> b{};
    b[0] = r.status; b[1] = r.method; b[2] = r.precision; b[3] = r.signClass;
    b[4] = (uint8_t)(r.flags & 0xFFu); b[5] = (uint8_t)((r.flags >> 8) & 0xFFu);
    b[6] = (uint8_t)(r.reserved & 0xFFu); b[7] = (uint8_t)((r.reserved >> 8) & 0xFFu);
    float vals[6] = {r.eps, r.quantEps, r.lip, r.gradError, r.half, r.signMargin};
    for (int i = 0; i < 6; ++i) std::memcpy(&b[8 + i * 4], &vals[i], 4);
    return b;
}
CertRecord certUnpackRecord(const std::array<uint8_t, 32>& b) {
    CertRecord r;
    r.status = b[0]; r.method = b[1]; r.precision = b[2]; r.signClass = b[3];
    r.flags = (uint16_t)b[4] | ((uint16_t)b[5] << 8);
    r.reserved = (uint16_t)b[6] | ((uint16_t)b[7] << 8);
    float vals[6];
    for (int i = 0; i < 6; ++i) std::memcpy(&vals[i], &b[8 + i * 4], 4);
    r.eps = vals[0]; r.quantEps = vals[1]; r.lip = vals[2];
    r.gradError = vals[3]; r.half = vals[4]; r.signMargin = vals[5];
    return r;
}
std::string certRecordHex(const CertRecord& r) {
    auto b = certPackRecord(r);
    static const char* hex = "0123456789abcdef";
    std::string s; s.reserve(64);
    for (uint8_t v : b) { s.push_back(hex[v >> 4]); s.push_back(hex[v & 15]); }
    return s;
}

bool certClassifyRegion(const RegionCertEvidence& e, const CertProfile& profile, CertRecord& out) {
    out = CertRecord();
    out.method = (uint8_t)e.method;
    out.precision = (uint8_t)e.precision;
    out.eps = (float)e.certifiedError;
    out.quantEps = (float)e.quantizationError;
    out.lip = (float)e.localLip;
    out.gradError = (float)e.gradientError;
    out.half = (float)e.halfExtent;
    out.flags = 0;
    if (!e.finite || e.certifiedError < 0.0 || e.empiricalError < 0.0 ||
        (e.hasErrorCertificate && e.certifiedError + 1e-9 < e.empiricalError)) {
        out.status = (uint8_t)CertStatus::Rejected;
        out.flags |= CertFlagRejected | CertFlagUnresolved;
        return false;
    }
    bool errorOk = e.hasErrorCertificate;
    bool signProof = e.hasSignCertificate;
    int signClass = 0;
    double signMargin = 0.0;
    if (errorOk) {
        if (e.fieldMin - e.certifiedError > 0.0) {
            signProof = true; signClass = 2; signMargin = e.fieldMin - e.certifiedError;
        } else if (e.fieldMax + e.certifiedError < 0.0) {
            signProof = true; signClass = 1; signMargin = -(e.fieldMax + e.certifiedError);
        }
    }
    out.signClass = (uint8_t)signClass;
    out.signMargin = (float)signMargin;
    if (errorOk) out.flags |= CertFlagError;
    if (e.quantizationError > 0.0) out.flags |= CertFlagQuantization;
    if (signProof) out.flags |= CertFlagSign;
    if (e.hasRegularityCertificate) out.flags |= CertFlagRegularity;
    if (e.hasBoundaryCertificate) out.flags |= CertFlagBoundary;
    if (e.hasConditionalTopologyCertificate) out.flags |= CertFlagTopologyConditional;
    if (e.hasTopologyCertificate) out.flags |= CertFlagTopologyCertified;
    if (!errorOk) out.flags |= CertFlagUnresolved;

    CertStatus status = CertStatus::Uncertified;
    if (e.hasEmpiricalEvidence) status = CertStatus::Empirical;
    if (errorOk) status = CertStatus::ErrorCertified;
    if (errorOk && signProof) status = CertStatus::SignCertified;
    if (errorOk && e.hasRegularityCertificate) status = CertStatus::RegularityCertified;
    if (errorOk && e.hasBoundaryCertificate) status = CertStatus::BoundaryCertified;
    if (errorOk && e.hasConditionalTopologyCertificate) status = CertStatus::ConditionalTopologyCertified;
    if (errorOk && e.hasTopologyCertificate) status = CertStatus::TopologyCertified;
    out.status = (uint8_t)status;

    // Profile constraints reject (never silently promote) regions without the
    // requested evidence.  Empirical-only profile preserves legacy behavior.
    if (!profile.empiricalOnly) {
        double target = profile.customErrorTarget >= 0.0 ? profile.customErrorTarget
                       : (e.targetError > 0.0 ? e.targetError * profile.errorTargetScale
                                              : std::numeric_limits<double>::infinity());
        bool reject = false;
        if (!profile.allowFallbackRegions && status == CertStatus::Uncertified) reject = true;
        if (profile.requireErrorCertificate && !errorOk) reject = true;
        if (profile.requireErrorCertificate && errorOk && e.certifiedError > target + 1e-12) reject = true;
        if (profile.requireRegularityCertificate && !e.hasRegularityCertificate) reject = true;
        if (profile.requireBoundaryCertificate && !e.hasBoundaryCertificate) reject = true;
        if (profile.requireTopologyCertificate && !e.hasTopologyCertificate) reject = true;
        if (profile.rejectQuantizationUnsafe && !e.quantizationSafe) reject = true;
        if (profile.rejectQuantizationUnsafe && e.quantizationError > profile.maxQuantizationRisk * std::max(e.halfExtent, 1e-12)) reject = true;
        if (profile.requireZeroSignMismatch && e.signMismatchCount != 0) reject = true;
        if (e.topologyRisk > profile.maxTopologyRisk) reject = true;
        if (reject) {
            out.status = (uint8_t)CertStatus::Rejected;
            out.flags |= CertFlagRejected;
            if (!errorOk) out.flags |= CertFlagUnresolved;
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Safe stepping / blending / LOD / topology
// ---------------------------------------------------------------------------
double certSafeStep(double absFieldValue, double errorBound, double lipUpperBound) {
    double num = std::max(0.0, absFieldValue - std::max(0.0, errorBound));
    if (!(lipUpperBound > 0.0) || !std::isfinite(lipUpperBound)) return 0.0;
    double s = num / lipUpperBound;
    // Round downward so FP64 step never overestimates the safe distance.
    return s > 0.0 ? certDown(s) : 0.0;
}

bool certIntervalSign(const CertInterval& field, CertInterval error, int& signClass) {
    signClass = 0;
    if (!field.finite()) return false;
    error = error.abs();
    double lo = field.lo - error.hi;
    double hi = field.hi + error.hi;
    if (lo > 0.0) { signClass = 2; return true; }   // definitely outside (positive)
    if (hi < 0.0) { signClass = 1; return true; }   // definitely inside (negative)
    return false;
}
CertInterval certRayStepInterval(const CertInterval& field, const CertInterval& error, const CertInterval& lip) {
    if (!(lip.lo > 0.0)) return CertInterval(0.0);
    CertInterval ae = field.abs();
    CertInterval num = certSub(ae, error.abs());
    if (num.hi <= 0.0) return CertInterval(0.0);
    CertInterval lo = certMax(num, CertInterval(0.0));
    return certDiv(lo, lip);
}

CertBlendBound certBlendBound(const std::vector<double>& weights,
                              const std::vector<double>& errors,
                              const std::vector<double>& gradientErrors,
                              const std::vector<double>& fieldMag,
                              const std::vector<double>& weightGradientMag,
                              double weightSumRounding) {
    CertBlendBound b;
    size_t n = weights.size();
    CertInterval wsum(0.0);
    CertInterval err(0.0), gerr(0.0);
    for (size_t i = 0; i < n; ++i) {
        double w = i < weights.size() ? weights[i] : 0.0;
        double E = i < errors.size() ? errors[i] : 0.0;
        double G = i < gradientErrors.size() ? gradientErrors[i] : 0.0;
        double D = i < fieldMag.size() ? fieldMag[i] : 0.0;
        double dW = i < weightGradientMag.size() ? weightGradientMag[i] : 0.0;
        CertInterval wi = certInterval(w);
        wsum = certAdd(wsum, wi);
        err = certAdd(err, certMul(wi.abs(), certInterval(E)));
        CertInterval term = certAdd(certMul(wi.abs(), certInterval(G)), certMul(certInterval(D), certInterval(dW)));
        gerr = certAdd(gerr, term);
        (void)weightSumRounding;
    }
    CertInterval ws = certSub(wsum, certInterval(1.0));
    b.weightSumError = certUp(ws.abs().hi + std::max(0.0, weightSumRounding));
    b.valueError = certUp(err.hi);
    b.gradientError = certUp(gerr.hi);
    return b;
}

double certInterpolatedErrorAt(double errorA, double errorB, double t) {
    double tc = std::clamp(t, 0.0, 1.0);
    CertInterval e = certAdd(certMul(certInterval(1.0 - tc), certIntervalUp(errorA)),
                             certMul(certInterval(tc), certIntervalUp(errorB)));
    return e.hi;
}
CertLodInterpolation certInterpolateCertificate(double errorA, double errorB,
                                                double gradErrorA, double gradErrorB,
                                                bool endpointAErrorCertified, bool endpointBErrorCertified) {
    CertLodInterpolation r;
    // For D_t = (1-t)D_A + t D_B, |D_t-D_ref| <= (1-t)E_A + t E_B <= max(E_A,E_B)
    // (and similarly for a shared gradient-error bound): endpoints' certification
    // for the same reference implies all intermediate t.  Endpoint checks alone
    // do NOT certify topology; that additionally needs the isotopy condition.
    CertInterval ea = certIntervalUp(errorA);
    CertInterval eb = certIntervalUp(errorB);
    CertInterval ga = certIntervalUp(gradErrorA);
    CertInterval gb = certIntervalUp(gradErrorB);
    r.valueErrorBound = std::max(ea.hi, eb.hi);
    r.gradientErrorBound = std::max(ga.hi, gb.hi);
    r.endpointsCertified = endpointAErrorCertified && endpointBErrorCertified;
    r.allIntermediateCertified = r.endpointsCertified;
    return r;
}

CertTopologyResult certZeroSetIsotopyCondition(const CertTopologyInput& in) {
    CertTopologyResult out;
    if (!std::isfinite(in.errorBound) || in.errorBound < 0.0 ||
        !std::isfinite(in.gradientErrorBound) || in.gradientErrorBound < 0.0) {
        out.status = CertStatus::Uncertified;
        out.reason = "invalid/non-finite error or gradient bound";
        return out;
    }
    bool explicitFailure = false;
    if (in.declaredReach > 0.0 && in.errorBound >= in.declaredReach) explicitFailure = true;
    if (in.gradientErrorBound >= in.referenceGradientLowerBound && in.referenceGradientLowerBound > 0.0) explicitFailure = true;
    if (in.boundaryMinAbs > 0.0 && in.boundaryMinAbs <= in.errorBound) explicitFailure = true;
    if (explicitFailure) {
        out.status = CertStatus::Rejected;
        out.rejected = true;
        out.reason = "explicit condition violated (error >= reach, gradient perturbation >= lower bound, or boundary sign risk)";
        return out;
    }
    bool smooth = in.referenceSmoothOnBand && in.referenceGradientLowerBound > 0.0 && in.gradientLowerBoundValid;
    bool gradOk = in.gradientErrorBound < in.referenceGradientLowerBound;
    bool reachOk = in.declaredReferenceSignedDistance ? (in.declaredReach > in.errorBound) : true;
    bool boundaryOk = in.boundaryMinAbs > in.errorBound;
    if (smooth && gradOk && boundaryOk && reachOk) {
        out.status = CertStatus::TopologyCertified;
        out.certified = true;
        out.reason = "regular zero set on tubular band, boundary signs preserved, gradient perturbation < lower bound: ambient isotopy holds on [0,1]";
    } else if (in.errorBound >= 0.0 && boundaryOk && in.gradientErrorBound < in.referenceGradientLowerBound &&
               in.referenceGradientLowerBound > 0.0) {
        out.status = CertStatus::ConditionalTopologyCertified;
        out.conditional = true;
        out.reason = "conditional isotopy: error/gradient/boundary inequalities hold; reference smoothness/reach/gradient proof missing";
    } else {
        out.status = CertStatus::Uncertified;
        out.reason = "insufficient certified reference regularity or boundary/gradient margin";
    }
    return out;
}

CertGpuBudget certGpuFp32Budget(int operations, double sumAbsTerms, double decodeError) {
    CertGpuBudget b;
    b.operations = std::max(1, operations);
    double u = certEps32();
    double n = (double)b.operations;
    double gamma = (n * u) / std::max(1e-12, 1.0 - n * u);
    if (!(n * u < 1.0)) gamma = std::numeric_limits<double>::infinity();
    // Add a conservative floor for rounding of constants and branch selection;
    // this is an arithmetic model, not a proof of FMA/deviation/transcendental behavior.
    b.fp32Roundoff = certUp(gamma * std::fabs(sumAbsTerms) + 4.0 * u * (std::fabs(sumAbsTerms) + 1.0));
    b.decodeError = certUp(std::fabs(decodeError));
    b.total = certUp(b.fp32Roundoff + b.decodeError);
    return b;
}

// ---------------------------------------------------------------------------
// Selftest with measured/quantified outputs
// ---------------------------------------------------------------------------
namespace {
std::string escJson(const std::string& s);
struct SelfTestState {
    bool ok = true;
    std::ostringstream checks;
    int count = 0;
    void check(bool cond, const std::string& name, const std::string& detail = "") {
        ++count;
        if (count > 1) checks << ",";
        checks << "{\"name\":\"" << name << "\",\"pass\":" << (cond ? "true" : "false")
               << ",\"detail\":\"" << escJson(detail) << "\"}";
        if (!cond) ok = false;
    }
};
std::string escJson(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else o.push_back(c);
    }
    return o;
}
} // namespace

bool runCertificationSelftest(std::string& jsonOut, std::string* errOut) {
    (void)errOut;
    auto t0 = std::chrono::steady_clock::now();
    SelfTestState st;

    // 1. Interval arithmetic outward rounding.
    {
        CertInterval s = certAdd(CertInterval(0.1), CertInterval(0.2));
        double exactish = 0.30000000000000004;
        bool encloses = s.contains(exactish) && s.lo <= 0.3 && s.hi >= 0.3;
        CertInterval p = certMul(CertInterval(-2.0, 3.0), CertInterval(-4.0, 5.0));
        bool prod = p.contains(-8.0) && p.contains(15.0) && p.contains(-12.0) && p.contains(12.0);
        CertInterval sq = CertInterval(-2.0, 3.0).square();
        bool sqok = sq.lo >= 0.0 && sq.hi >= 9.0 && sq.contains(4.0);
        CertInterval rt = CertInterval(4.0, 9.0).sqrt();
        bool rtok = rt.lo <= 2.0 && rt.hi >= 3.0;
        bool divok = certDiv(CertInterval(1.0), CertInterval(3.0)).contains(1.0/3.0);
        bool widezero = !certDiv(CertInterval(1.0), CertInterval(-1.0, 1.0)).finite();
        st.check(encloses && prod && sqok && rtok && divok && widezero, "interval_outward_rounding",
                 "add/mul/square/sqrt/div enclosures conservative; division through zero returns unbounded interval");
    }

    // 2. Bernstein degree elevation and tight range.
    {
        double p1[2] = {0.2, 0.8};
        double b1[2]; certPowerToBernstein1D(p1, 1, b1);
        double b2[3]; certElevateBernstein1D(b1, 1, b2, 2);
        double maxErr = 0.0;
        for (int i = 0; i <= 20; ++i) {
            double t = i / 20.0;
            double val = 0.2 + 0.8 * t;
            double bern = (1-t)*(1-t)*b2[0] + 2*t*(1-t)*b2[1] + t*t*b2[2];
            maxErr = std::max(maxErr, std::fabs(val - bern));
        }
        double c[10] = {0.15, 0.4, -0.2, 0.1, 0.35, -0.22, 0.18, 0.12, -0.09, 0.25};
        double lo[3] = {-0.9, -0.9, -0.9}, hi[3] = {0.8, 0.7, 0.6};
        CertInterval br = certBernsteinQuadraticRangeOnBox(c, 10, lo, hi);
        CertInterval ir = certEvalQuadraticBox(c, 10, lo, hi);
        double dense = 0.0; bool encl = true;
        for (int k = 0; k < 11; ++k) for (int j = 0; j < 11; ++j) for (int i = 0; i < 11; ++i) {
            double x = lo[0] + (hi[0]-lo[0])*i/10.0;
            double y = lo[1] + (hi[1]-lo[1])*j/10.0;
            double z = lo[2] + (hi[2]-lo[2])*k/10.0;
            double v = certEvalQuadratic(c, 10, x, y, z);
            dense = std::max(dense, std::fabs(v));
            if (!br.contains(v)) encl = false;
        }
        bool tighter = br.width() <= ir.width() + 1e-12 && br.width() < 50.0;
        st.check(maxErr < 1e-12 && encl && br.hi >= dense - 1e-6 && tighter, "bernstein_range_and_elevation",
                 "degree-elevation identity and tensor Bernstein enclosure on sub-box");
    }

    // 3. Taylor model multiplication and gradient remainder.
    {
        double lo[3] = {-0.75, -0.8, -0.7}, hi[3] = {0.9, 0.85, 0.8};
        double cx[10] = {0.3, 1.0, 0, 0, 0.15, 0, 0, 0, 0, 0};
        double cy[10] = {0.8, 0, -1.0, 0, 0, 0, 0, 0.1, 0, 0};
        CertTaylorModel x = certTaylorFromQuadratic(cx, 10);
        CertTaylorModel y = certTaylorFromQuadratic(cy, 10);
        CertTaylorModel prod = certTaylorMul(x, y, lo, hi);
        bool encl = true, gencl = true;
        double mx = 0.0;
        for (int j = 0; j < 9; ++j) for (int i = 0; i < 9; ++i) {
            double u = lo[0] + (hi[0]-lo[0])*i/8.0;
            double v = lo[1] + (hi[1]-lo[1])*j/8.0;
            double f = (0.3 + u + 0.15*u*u) * (0.8 - v + 0.1*v*v);
            double dfdu = (1.0 + 0.3*u) * (0.8 - v + 0.1*v*v);
            CertInterval e = certTaylorEvalInterval(prod, lo, hi);
            CertInterval g = certTaylorGradientComponent(prod, lo, hi, 0);
            if (!e.contains(f)) encl = false;
            if (!g.contains(dfdu)) gencl = false;
            mx = std::max(mx, std::fabs(f - certEvalQuadratic(prod.c, 10, u, v, 0.0)));
        }
        st.check(encl && gencl && mx > 1e-8, "taylor_model_enclosure",
                 "product of linear Taylor models has nonempty rigorous remainder and gradient remainder");
    }

    // 4. Correct covering radius and legacy witness.
    {
        double rTrue = certTrueCoveringRadius(1.0, 5);
        double rLegacy = certLegacyHalfCoveringRadius(1.0, 5);
        double expected = std::sqrt(3.0) / 4.0;
        // 5^3 lattice points on [-1,1]^3; point at (0.25,0.25,0.25) is center
        // of a subcube whose corners are lattice nodes; nearest distance = sqrt3/4.
        double w = std::sqrt(3.0) * 0.25;
        std::vector<std::array<double,3>> lattice;
        for (int k = 0; k < 5; ++k) for (int j = 0; j < 5; ++j) for (int i = 0; i < 5; ++i)
            lattice.push_back({-1.0 + 0.5*i, -1.0 + 0.5*j, -1.0 + 0.5*k});
        bool isLattice = certSamplesAreTensorLattice(lattice, 5);
        bool unsound = rLegacy < w && rTrue >= w - 1e-12;
        double bmin[3] = {-1.0, -1.0, -1.0}, bmax[3] = {1.0, 1.0, 1.0};
        double loose = certConservativeCoveringRadius(lattice, bmin, bmax);
        st.check(std::fabs(rTrue - expected) < 1e-15 && isLattice && unsound && loose >= rTrue,
                 "covering_radius_true_and_legacy_witness",
                 "true sqrt3*H/(N-1)=0.4330127H; legacy half-radius 0.216506H underbounds witness 0.4330127H");
    }

    // 5. Quantization-aware bounds on all formats.
    {
        double raw[10] = {0.12, -0.23, 0.17, 0.09, 0.31, -0.14, 0.07, -0.19, 0.11, 0.27};
        const char* fnames[] = {"fp32", "fp16", "int16", "int8"};
        bool allOk = true; double worstRatio = 0.0;
        std::ostringstream qdetail;
        for (int fi = 0; fi < 4; ++fi) {
            CertQuantFormat f = (CertQuantFormat)fi;
            CertQuantizedPolynomial q = certQuantizeAndDecode(raw, 10, f);
            double dense = 0.0;
            for (int k = 0; k < 7; ++k) for (int j = 0; j < 7; ++j) for (int i = 0; i < 7; ++i) {
                double x = -1.0 + 2.0*i/6.0, y = -1.0 + 2.0*j/6.0, z = -1.0 + 2.0*k/6.0;
                double r = certEvalQuadratic(raw, 10, x, y, z);
                double d = certEvalQuadratic(q.decoded, 10, x, y, z);
                dense = std::max(dense, std::fabs(r - d));
            }
            if (q.quantizationBound + 1e-12 < dense) allOk = false;
            worstRatio = std::max(worstRatio, dense > 1e-12 ? q.quantizationBound / dense : 0.0);
            if (fi) qdetail << ",";
            qdetail << "\"" << fnames[fi] << "\":" << q.quantizationBound;
        }
        st.check(allOk, "quantization_aware_bound_all_formats", qdetail.str());
    }

    // 6. Conservative sign classification and safe stepping.
    {
        bool signOk = true, stepOk = true;
        for (int trial = 0; trial < 200; ++trial) {
            double field = -1.2 + 2.4 * trial / 199.0;
            double err = 0.15;
            CertInterval fi(field, field);
            int sc = 0; bool proved = certIntervalSign(fi, CertInterval(err), sc);
            if (proved && sc == 2 && field - err <= 0.0) signOk = false;
            if (proved && sc == 1 && field + err >= 0.0) signOk = false;
            double step = certSafeStep(std::fabs(field), err, 1.3);
            double trueSafe = std::max(0.0, (std::fabs(field) - err) / 1.3);
            if (step > trueSafe + 1e-15) stepOk = false;
        }
        st.check(signOk && stepOk, "conservative_sign_and_safe_step",
                 "200 sign intervals classified only when proved; safe step never exceeds (|D|-E)/L");
    }

    // 7. Gradient enclosure and FP32 arithmetic budget.
    {
        double c[10] = {0.1, 0.2, -0.3, 0.15, 0.08, -0.04, 0.02, 0.05, -0.01, 0.03};
        double lo[3] = {-1, -1, -1}, hi[3] = {1, 1, 1};
        CertInterval gi = certQuadraticGradientComponent(c, 10, lo, hi, 0);
        bool gradOk = true;
        for (int t = 0; t < 200; ++t) {
            double x = -1 + 2.0*((t*37)%101)/101.0;
            double y = -1 + 2.0*((t*53)%97)/97.0;
            double z = -1 + 2.0*((t*71)%89)/89.0;
            double g = c[1] + 2*c[4]*x + c[5]*y + c[6]*z;
            if (!gi.contains(g)) gradOk = false;
        }
        CertGpuBudget b = certGpuFp32Budget(64, 11.0, 1e-5);
        st.check(gradOk && b.total >= b.decodeError && b.total > 0.0, "gradient_enclosure_and_gpu_budget",
                 "gradient interval encloses 200 samples; FP32 budget includes gamma_n and decode error");
    }

    // 8. Blending derivative identity and bound.
    {
        const double delta = 0.04;
        auto smooth = [&](double u, double* dOut) {
            double t = std::clamp((u + delta) / (2*delta), 0.0, 1.0);
            if (dOut) *dOut = (t > 0.0 && t < 1.0) ? (6.0*t*(1.0-t)/(2*delta)) : 0.0;
            return t*t*(3-2*t);
        };
        bool ok = true; double maxErr = 0.0;
        for (int i = 0; i < 81; ++i) {
            double u = -0.08 + 0.16*i/80.0;
            double dw; double w = smooth(u, &dw);
            // Analytic derivative of w(u)*f1 + (1-w)*f0.
            double f0 = 0.5*u + 0.2, f1 = 0.2*u + 0.7;
            double analytic = w*0.2 + (1-w)*0.5 + dw*(f1-f0);
            double h = 1e-6;
            double up = u + h, um = u - h;
            double fp = smooth(up, nullptr)*((0.2*up+0.7)) + (1-smooth(up,nullptr))*((0.5*up+0.2));
            double fm = smooth(um, nullptr)*((0.2*um+0.7)) + (1-smooth(um,nullptr))*((0.5*um+0.2));
            double num = (fp-fm)/(2*h);
            maxErr = std::max(maxErr, std::fabs(num - analytic));
        }
        // Test blend bound at a fixed point with weights w,1-w.
        CertBlendBound bb = certBlendBound({0.3, 0.7}, {0.01, 0.02}, {0.05, 0.04}, {1.0, 1.0}, {2.0, 2.0}, 0.0);
        if (maxErr > 2.5e-4 || bb.valueError < 0.017 - 1e-12 || bb.gradientError < 0.3 + 0.7*0.05 - 1e-12) ok = false;
        {
            std::ostringstream bd;
            bd << "maxErr=" << maxErr << " value=" << bb.valueError << " grad=" << bb.gradientError;
            st.check(ok, "blending_gradient_and_error_bound", bd.str());
        }
    }

    // 9. Hierarchy / LOD interpolation composition.
    {
        CertLodInterpolation lod = certInterpolateCertificate(0.01, 0.02, 0.05, 0.04, true, true);
        bool convex = true;
        for (int i = 0; i <= 20; ++i) {
            double t = i / 20.0;
            if (certInterpolatedErrorAt(0.01, 0.02, t) > lod.valueErrorBound + 1e-15) convex = false;
            if (certInterpolatedErrorAt(0.01, 0.02, t) > 0.02 + 1e-12) convex = false;
        }
        st.check(lod.allIntermediateCertified && convex && std::fabs(lod.valueErrorBound - 0.02) < 1e-12,
                 "lod_interpolation_convex_bounds",
                 "D_t=(1-t)D_A+tD_B error and gradient bounds are convex; shared-reference endpoints imply all t");
    }

    // 10. Topology/isotopy sufficient condition and non-promotion.
    {
        CertTopologyInput good;
        good.errorBound = 0.01; good.gradientErrorBound = 0.05;
        good.referenceGradientLowerBound = 1.0; good.declaredReach = 0.5;
        good.boundaryMinAbs = 0.6; good.referenceSmoothOnBand = true;
        good.gradientLowerBoundValid = true; good.declaredReferenceSignedDistance = true;
        CertTopologyResult tg = certZeroSetIsotopyCondition(good);
        CertTopologyInput missing = good; missing.gradientLowerBoundValid = false; missing.referenceSmoothOnBand = false;
        CertTopologyResult tm = certZeroSetIsotopyCondition(missing);
        CertTopologyInput bad = good; bad.errorBound = 0.4; // > reach 0.5? not yet; set reach small
        bad.declaredReach = 0.2; // E >= reach
        CertTopologyResult tb = certZeroSetIsotopyCondition(bad);
        st.check(tg.status == CertStatus::TopologyCertified && tg.certified
                 && tm.status == CertStatus::ConditionalTopologyCertified && !tm.certified
                 && tb.status == CertStatus::Rejected && tb.rejected,
                 "zero_set_isotopy_condition",
                 "sufficient condition certifies; missing reference proof stays conditional; violated reach/gradient/boundary rejects");
    }

    // 11. Profile/status/compact record.
    {
        bool ok = true;
        for (const char* nm : {"fast_empirical", "balanced_safe", "strict_certified", "topology_preserving", "maximum_accuracy", "custom_certification"}) {
            CertProfile p = certProfileFromName(nm);
            if (p.name != nm) ok = false;
        }
        RegionCertEvidence emp;
        emp.hasEmpiricalEvidence = true; emp.empiricalError = 0.002; emp.certifiedError = 0.003;
        CertRecord r; certClassifyRegion(emp, certProfileFromName("fast_empirical"), r);
        RegionCertEvidence noCert = emp; noCert.hasErrorCertificate = false; noCert.certifiedError = 0.003;
        CertRecord r2; bool keep2 = certClassifyRegion(noCert, certProfileFromName("strict_certified"), r2);
        RegionCertEvidence signE = emp; signE.hasErrorCertificate = true; signE.fieldMin = 0.1;
        CertRecord r3; certClassifyRegion(signE, certProfileFromName("balanced_safe"), r3);
        RegionCertEvidence topo = signE; topo.hasRegularityCertificate = true; topo.hasConditionalTopologyCertificate = true;
        CertRecord r4; certClassifyRegion(topo, certProfileFromName("strict_certified"), r4);
        auto packed = certPackRecord(r4); CertRecord r5 = certUnpackRecord(packed);
        CertStatus parsedStatus; bool ps = certParseStatus(certStatusName((CertStatus)r5.status), parsedStatus);
        st.check(ok && r.status == (uint8_t)CertStatus::Empirical && !keep2 && r2.status == (uint8_t)CertStatus::Rejected
                 && r3.status == (uint8_t)CertStatus::SignCertified && r3.signClass == 2 && r3.signMargin > 0
                 && r4.status == (uint8_t)CertStatus::ConditionalTopologyCertified
                 && r5.status == r4.status && r5.flags == r4.flags && std::fabs(r5.eps - r4.eps) < 1e-6
                 && sizeof(CertRecord) == 32 && ps,
                 "profiles_status_nonpromotion_and_compact_record",
                 "empirical never promoted; strict rejects missing certificate; 32-byte pack round-trip");
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::ostringstream o;
    o << "{\n  \"schema\": \"certification-selftest-v1\",\n";
    o << "  \"ok\": " << (st.ok ? "true" : "false") << ",\n";
    o << "  \"checks\": " << st.count << ",\n";
    o << "  \"elapsed_ms\": " << std::fixed << std::setprecision(3) << ms << ",\n";
    o << "  \"record_bytes\": 32,\n";
    o << "  \"covering_radius_N5_H1\": " << std::setprecision(12) << certTrueCoveringRadius(1.0, 5) << ",\n";
    o << "  \"legacy_covering_N5_H1\": " << certLegacyHalfCoveringRadius(1.0, 5) << ",\n";
    o << "  \"profile_names\": [";
    auto names = certProfileNames();
    for (size_t i = 0; i < names.size(); ++i) o << (i ? "," : "") << "\"" << names[i] << "\"";
    o << "],\n";
    o << "  \"results\": [" << st.checks.str() << "]\n}\n";
    jsonOut = o.str();
    return st.ok;
}

// ---------------------------------------------------------------------------
// Production asset certification audit (stored descriptors -> manifest)
// ---------------------------------------------------------------------------
bool writeCertificationAudit(const std::string& assetPath, const std::string& outPath,
                             const std::string& profileName, double targetError, std::string* errOut) {
    CompressedAsset asset;
    std::string info;
    if (!loadAsset(assetPath, asset, errOut, &info)) return false;
    CertProfile auditProfile = certProfileForConfig(profileName, targetError, -1.0, false, false, false, false, false, false);
    if (targetError >= 0.0) auditProfile.customErrorTarget = targetError;
    const int eval = asset.alg.evaluatorType;
    std::vector<CertRecord> recs;
    std::vector<std::string> statuses;
    int nErr = 0, nSign = 0, nReg = 0, nBoundary = 0, nCondTopo = 0, nTopo = 0, nReject = 0, nEmp = 0, nUncert = 0;
    auto addRec = [&](const CertRecord& r) {
        recs.push_back(r);
        if (r.status == (uint8_t)CertStatus::ErrorCertified) nErr++;
        else if (r.status == (uint8_t)CertStatus::SignCertified) { nErr++; nSign++; }
        else if (r.status == (uint8_t)CertStatus::RegularityCertified) { nErr++; nReg++; }
        else if (r.status == (uint8_t)CertStatus::BoundaryCertified) { nErr++; nBoundary++; }
        else if (r.status == (uint8_t)CertStatus::ConditionalTopologyCertified) { nErr++; nCondTopo++; }
        else if (r.status == (uint8_t)CertStatus::TopologyCertified) { nErr++; nTopo++; }
        else if (r.status == (uint8_t)CertStatus::Rejected) nReject++;
        else if (r.status == (uint8_t)CertStatus::Empirical) nEmp++;
        else nUncert++;
    };
    if (eval == 13) { // adaptive
        int N = asset.codec.adaptiveRegionsAnalyzed > 0 ? asset.codec.adaptiveRegionsAnalyzed : (int)asset.octree.nodes.size();
        for (int i = 0; i < N; ++i) {
            AdaptiveNodeInfo ni;
            if (!decodeAdaptiveNode(asset.alg, i, ni)) continue;
            RegionCertEvidence e;
            e.hasEmpiricalEvidence = std::isfinite(ni.empiricalError);
            e.hasErrorCertificate = ni.boundType != 0 && ni.certifiedBound + 1e-4f >= ni.empiricalError;
            e.hasSignCertificate = (ni.flags & AdaptiveFlagCertifiedClass) != 0;
            e.hasRegularityCertificate = std::isfinite(ni.localLip) && ni.localLip >= 0.0f;
            // Sampled safety/topology flags are heuristic; audit never promotes them
            // to a topology certificate.  Conditional topology remains for explicit
            // profile/experiment evidence only.
            e.hasConditionalTopologyCertificate = false;
            e.hasBoundaryCertificate = false;
            e.quantizationSafe = (ni.flags & AdaptiveFlagQuantSafe) != 0 || ni.flags == 0;
            e.empiricalError = ni.empiricalError;
            e.certifiedError = ni.certifiedBound;
            e.localLip = ni.localLip;
            e.topologyRisk = 0.0;
            e.signMismatchCount = (ni.flags & AdaptiveFlagTopologySafe) ? 0 : 1;
            e.method = e.hasErrorCertificate ? CertMethod::LipschitzCovering : CertMethod::Empirical;
            e.precision = (asset.codec.quantBits == 32) ? CertQuantFormat::Fp32 : (asset.codec.quantBits == 8 ? CertQuantFormat::Int8 : CertQuantFormat::Int16);
            CertRecord r;
            e.targetError = targetError >= 0.0 ? targetError : 0.0;
            certClassifyRegion(e, auditProfile, r);
            addRec(r);
        }
    } else if (eval == 15 || asset.meta.algorithmId == (int)CompressionAlgorithm::Xdf) { // XDF
        int N = asset.meta.xdfCells > 0 ? (int)asset.meta.xdfCells : (int)asset.octree.nodes.size();
        for (int i = 0; i < N; ++i) {
            XdfCellInfo ci;
            if (!decodeXdfCell(asset, i, ci)) continue;
            RegionCertEvidence e;
            e.hasEmpiricalEvidence = true;
            e.hasErrorCertificate = std::isfinite(ci.certBound) && ci.certBound >= 0.0f;
            e.hasSignCertificate = (ci.flags & (XdfFlagCertifiedOutside | XdfFlagCertifiedInside)) != 0;
            e.hasRegularityCertificate = std::isfinite(ci.combinedLip) && ci.combinedLip >= 0.0f;
            e.hasConditionalTopologyCertificate = false;
            e.quantizationSafe = std::isfinite(ci.pageScale) && ci.pageScale > 0.0f;
            e.empiricalError = 0.0;
            e.certifiedError = ci.certBound;
            e.localLip = ci.combinedLip;
            e.quantizationError = 0.0;
            e.method = CertMethod::LipschitzCovering;
            e.precision = asset.codec.quantBits == 32 ? CertQuantFormat::Fp32 : (asset.codec.quantBits == 8 ? CertQuantFormat::Int8 : CertQuantFormat::Int16);
            e.fieldMin = 1.0; e.fieldMax = -1.0;
            CertRecord r;
            e.targetError = targetError >= 0.0 ? targetError : 0.0;
            certClassifyRegion(e, auditProfile, r);
            addRec(r);
        }
    } else if (eval == 5 || eval == 6 || eval == 7 || eval == 14) {
        int N = (int)asset.octree.nodes.size();
        if (N == 0) N = asset.meta.octreeNodeCount;
        for (int i = 0; i < N; ++i) {
            RegionCertEvidence e;
            e.hasEmpiricalEvidence = true;
            e.targetError = 0.0;
            if (eval == 5) {
                RecursiveNodeInfo ni;
                if (!decodeRecursiveNode(asset.alg, i, ni)) continue;
                e.hasErrorCertificate = ((ni.flags & RecFlagCertifiedError) != 0) && ni.certifiedBound + 1e-4f >= ni.empiricalError;
                e.hasSignCertificate = (ni.flags & RecFlagCertifiedClass) != 0;
                e.hasRegularityCertificate = std::isfinite(ni.localLip);
                e.empiricalError = ni.empiricalError; e.certifiedError = ni.certifiedBound; e.localLip = ni.localLip;
                e.method = CertMethod::LipschitzCovering;
                e.precision = ni.quantBits == 32 ? CertQuantFormat::Fp32 : (ni.quantBits == 8 ? CertQuantFormat::Int8 : CertQuantFormat::Int16);
            } else if (eval == 6) {
                SelfOptNodeInfo ni;
                if (!decodeSelfOptNode(asset.alg, i, ni)) continue;
                e.hasErrorCertificate = ni.boundType != 0 && ni.certifiedBound + 1e-4f >= ni.empiricalError;
                e.hasSignCertificate = (ni.flags & SelfFlagCertifiedClass) != 0;
                e.hasRegularityCertificate = std::isfinite(ni.localLip);
                e.empiricalError = ni.empiricalError; e.certifiedError = ni.certifiedBound; e.localLip = ni.localLip;
                e.method = CertMethod::LipschitzCovering;
                e.precision = ni.quantBits == 32 ? CertQuantFormat::Fp32 : (ni.quantBits == 8 ? CertQuantFormat::Int8 : CertQuantFormat::Int16);
            } else if (eval == 7) {
                SymbolNodeInfo ni;
                if (!decodeSymbolNode(asset.alg, i, ni)) continue;
                e.hasErrorCertificate = (ni.boundType != 0 || (ni.flags & SymbolFlagCertifiedError) != 0) && ni.certifiedBound + 1e-4f >= ni.empiricalError;
                e.hasSignCertificate = (ni.flags & SymbolFlagCertifiedClass) != 0;
                e.hasRegularityCertificate = std::isfinite(ni.localLip);
                e.empiricalError = ni.empiricalError; e.certifiedError = ni.certifiedBound; e.localLip = ni.localLip;
                e.method = CertMethod::LipschitzCovering;
                e.precision = ni.quantBits == 32 ? CertQuantFormat::Fp32 : (ni.quantBits == 8 ? CertQuantFormat::Int8 : CertQuantFormat::Int16);
            } else {
                NeuralNodeInfo ni;
                if (!decodeNeuralNode(asset.alg, i, ni)) continue;
                e.hasErrorCertificate = ni.boundType != 0 && ni.certifiedBound + 1e-4f >= ni.empiricalError;
                e.hasSignCertificate = false;
                e.hasRegularityCertificate = std::isfinite(ni.localLip);
                e.empiricalError = ni.empiricalError; e.certifiedError = ni.certifiedBound; e.localLip = ni.localLip;
                e.method = CertMethod::LipschitzCovering;
            }
            CertRecord r;
            e.targetError = targetError >= 0.0 ? targetError : 0.0;
            certClassifyRegion(e, auditProfile, r);
            addRec(r);
        }
    } else {
        // Dense/grid/transform codecs: one aggregate certificate entry from asset validation bounds.
        RegionCertEvidence e;
        e.hasEmpiricalEvidence = true;
        e.hasErrorCertificate = asset.validation.thresholdSatisfied;
        e.empiricalError = asset.validation.surfaceMaxDisp;
        e.certifiedError = std::max((double)asset.validation.surfaceMaxDisp, 0.0);
        e.fieldMin = 1.0; e.fieldMax = -1.0;
        e.halfExtent = std::max(asset.rootHalf, 0.0f);
        e.method = CertMethod::Empirical;
        e.targetError = targetError >= 0.0 ? targetError : 0.0;
        CertRecord r;
        certClassifyRegion(e, auditProfile, r);
        addRec(r);
    }
    if (recs.empty()) {
        RegionCertEvidence e; e.hasEmpiricalEvidence = true; e.empiricalError = asset.validation.surfaceMaxDisp;
        e.certifiedError = e.empiricalError; e.fieldMin = 1.0; e.fieldMax = -1.0;
        e.targetError = targetError >= 0.0 ? targetError : 0.0;
        CertRecord r; certClassifyRegion(e, auditProfile, r); addRec(r);
    }
    std::ofstream f(outPath);
    if (!f) { if (errOut) *errOut = "cannot write certification audit " + outPath; return false; }
    f << "{\n  \"schema\": \"certification-audit-v1\",\n";
    f << "  \"asset\": \"" << escJson(assetPath) << "\",\n";
    f << "  \"algorithm\": \"" << escJson(asset.meta.algorithmName) << "\",\n";
    f << "  \"profile\": \"" << escJson(auditProfile.name) << "\",\n";
    f << "  \"targetError\": " << (targetError >= 0.0 ? targetError : -1.0) << ",\n";
    f << "  \"evaluatorType\": " << eval << ",\n";
    f << "  \"records\": " << recs.size() << ",\n";
    f << "  \"recordBytes\": 32,\n";
    f << "  \"sidecarRecordBytes\": " << recs.size() * 32 << ",\n";
    f << "  \"statusCounts\": {\"uncertified\": " << nUncert << ", \"empirical\": " << nEmp
      << ", \"error_certified\": " << nErr << ", \"sign_certified\": " << nSign
      << ", \"regularity_certified\": " << nReg << ", \"boundary_certified\": " << nBoundary
      << ", \"conditional_topology_certified\": " << nCondTopo << ", \"topology_certified\": " << nTopo
      << ", \"rejected\": " << nReject << "},\n";
    f << "  \"note\": \"Audit maps stored node/descriptor bound classes to explicit certification statuses. It does not re-prove bounds or reference-grid approximation error; topology entries are conditional at most and no global topology proof is asserted.\",\n";
    f << "  \"recordsHex\": [";
    for (size_t i = 0; i < recs.size(); ++i) f << (i ? "," : "") << "\"" << certRecordHex(recs[i]) << "\"";
    f << "]\n}\n";
    return true;
}

} // namespace sdfc
