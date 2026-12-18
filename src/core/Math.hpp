#pragma once
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace sdfc {

struct Vec2 {
    float x = 0, y = 0;
    Vec2() = default;
    Vec2(float x_, float y_) : x(x_), y(y_) {}
    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
};

struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    float& operator[](int i) { return (&x)[i]; }
    float operator[](int i) const { return (&x)[i]; }
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};
inline Vec3 operator*(float s, const Vec3& v) { return v * s; }
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& v) { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return l > 1e-20f ? v / l : Vec3{0, 0, 0};
}
inline Vec3 vmin(const Vec3& a, const Vec3& b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline Vec3 vmax(const Vec3& a, const Vec3& b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
inline Vec3 lerp(const Vec3& a, const Vec3& b, float t) { return a + (b - a) * t; }
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float radians(float deg) { return deg * 0.017453292519943295f; }
inline float degrees(float rad) { return rad * 57.29577951308232f; }

struct Vec4 {
    float x = 0, y = 0, z = 0, w = 0;
    Vec4() = default;
    Vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    Vec4(const Vec3& v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
};

struct IVec4 {
    int32_t x = 0, y = 0, z = 0, w = 0;
    IVec4() = default;
    IVec4(int32_t x_, int32_t y_, int32_t z_, int32_t w_) : x(x_), y(y_), z(z_), w(w_) {}
};

struct Mat3 {
    float m[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    static Mat3 identity() { return Mat3(); }
    static Mat3 rotationAxis(const Vec3& axisIn, float angle) {
        Vec3 a = normalize(axisIn);
        float c = std::cos(angle), s = std::sin(angle), t = 1 - c;
        Mat3 r;
        r.m[0][0] = t*a.x*a.x + c;      r.m[0][1] = t*a.x*a.y - s*a.z; r.m[0][2] = t*a.x*a.z + s*a.y;
        r.m[1][0] = t*a.x*a.y + s*a.z;  r.m[1][1] = t*a.y*a.y + c;     r.m[1][2] = t*a.y*a.z - s*a.x;
        r.m[2][0] = t*a.x*a.z - s*a.y;  r.m[2][1] = t*a.y*a.z + s*a.x; r.m[2][2] = t*a.z*a.z + c;
        return r;
    }
    static Mat3 fromEuler(float rx, float ry, float rz) {
        return rotationAxis({0,1,0}, ry) * rotationAxis({1,0,0}, rx) * rotationAxis({0,0,1}, rz);
    }
    Mat3 operator*(const Mat3& o) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                r.m[i][j] = 0;
                for (int k = 0; k < 3; ++k) r.m[i][j] += m[i][k] * o.m[k][j];
            }
        return r;
    }
    Vec3 operator*(const Vec3& v) const {
        return {m[0][0]*v.x + m[0][1]*v.y + m[0][2]*v.z,
                m[1][0]*v.x + m[1][1]*v.y + m[1][2]*v.z,
                m[2][0]*v.x + m[2][1]*v.y + m[2][2]*v.z};
    }
    Mat3 transpose() const {
        Mat3 r;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) r.m[i][j] = m[j][i];
        return r;
    }
    float det() const {
        return m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
             - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
             + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]);
    }
    Mat3 inverse() const {
        float d = det();
        Mat3 r;
        if (std::fabs(d) < 1e-20f) return r;
        float id = 1.0f / d;
        r.m[0][0] =  (m[1][1]*m[2][2]-m[1][2]*m[2][1])*id;
        r.m[0][1] = -(m[0][1]*m[2][2]-m[0][2]*m[2][1])*id;
        r.m[0][2] =  (m[0][1]*m[1][2]-m[0][2]*m[1][1])*id;
        r.m[1][0] = -(m[1][0]*m[2][2]-m[1][2]*m[2][0])*id;
        r.m[1][1] =  (m[0][0]*m[2][2]-m[0][2]*m[2][0])*id;
        r.m[1][2] = -(m[0][0]*m[1][2]-m[0][2]*m[1][0])*id;
        r.m[2][0] =  (m[1][0]*m[2][1]-m[1][1]*m[2][0])*id;
        r.m[2][1] = -(m[0][0]*m[2][1]-m[0][1]*m[2][0])*id;
        r.m[2][2] =  (m[0][0]*m[1][1]-m[0][1]*m[1][0])*id;
        return r;
    }
};

struct Mat4 {
    float m[4][4];
    Mat4() { std::memset(m, 0, sizeof(m)); m[0][0] = m[1][1] = m[2][2] = m[3][3] = 1; }
    static Mat4 translation(const Vec3& t) { Mat4 r; r.m[0][3]=t.x; r.m[1][3]=t.y; r.m[2][3]=t.z; return r; }
    static Mat4 scale(const Vec3& s) { Mat4 r; r.m[0][0]=s.x; r.m[1][1]=s.y; r.m[2][2]=s.z; return r; }
    static Mat4 fromMat3(const Mat3& a, const Vec3& t = {}) {
        Mat4 r;
        for (int i=0;i<3;++i){ for(int j=0;j<3;++j) r.m[i][j]=a.m[i][j]; r.m[i][3]=t[i]; }
        return r;
    }
    Mat4 operator*(const Mat4& o) const {
        Mat4 r;
        std::memset(r.m, 0, sizeof(r.m));
        for (int i=0;i<4;++i) for(int j=0;j<4;++j) for(int k=0;k<4;++k) r.m[i][j]+=m[i][k]*o.m[k][j];
        return r;
    }
    Vec3 transformPoint(const Vec3& p) const {
        return {m[0][0]*p.x+m[0][1]*p.y+m[0][2]*p.z+m[0][3],
                m[1][0]*p.x+m[1][1]*p.y+m[1][2]*p.z+m[1][3],
                m[2][0]*p.x+m[2][1]*p.y+m[2][2]*p.z+m[2][3]};
    }
};

struct AABB {
    Vec3 bmin{1e30f, 1e30f, 1e30f};
    Vec3 bmax{-1e30f, -1e30f, -1e30f};
    void expand(const Vec3& p) { bmin = vmin(bmin, p); bmax = vmax(bmax, p); }
    void expand(const AABB& b) { bmin = vmin(bmin, b.bmin); bmax = vmax(bmax, b.bmax); }
    bool valid() const { return bmin.x <= bmax.x; }
    Vec3 center() const { return (bmin + bmax) * 0.5f; }
    Vec3 extent() const { return bmax - bmin; }
};

struct Quat {
    float x = 0, y = 0, z = 0, w = 1;
    static Quat fromAxisAngle(const Vec3& axis, float angle) {
        Vec3 a = normalize(axis);
        float s = std::sin(angle * 0.5f);
        return {a.x * s, a.y * s, a.z * s, std::cos(angle * 0.5f)};
    }
    Quat normalized() const {
        float n = std::sqrt(x*x + y*y + z*z + w*w);
        return {x/n, y/n, z/n, w/n};
    }
    Quat operator*(const Quat& o) const {
        return { w*o.x + x*o.w + y*o.z - z*o.y,
                 w*o.y - x*o.z + y*o.w + z*o.x,
                 w*o.z + x*o.y - y*o.x + z*o.w,
                 w*o.w - x*o.x - y*o.y - z*o.z };
    }
    Mat3 toMat3() const {
        Quat q = normalized();
        Mat3 r;
        r.m[0][0] = 1 - 2*(q.y*q.y + q.z*q.z); r.m[0][1] = 2*(q.x*q.y - q.z*q.w); r.m[0][2] = 2*(q.x*q.z + q.y*q.w);
        r.m[1][0] = 2*(q.x*q.y + q.z*q.w); r.m[1][1] = 1 - 2*(q.x*q.x + q.z*q.z); r.m[1][2] = 2*(q.y*q.z - q.x*q.w);
        r.m[2][0] = 2*(q.x*q.z - q.y*q.w); r.m[2][1] = 2*(q.y*q.z + q.x*q.w); r.m[2][2] = 1 - 2*(q.x*q.x + q.y*q.y);
        return r;
    }
    static Quat fromMat3(const Mat3& m) {
        float tr = m.m[0][0] + m.m[1][1] + m.m[2][2];
        Quat q;
        if (tr > 0.0f) {
            float s = std::sqrt(tr + 1.0f) * 2.0f;
            q.w = 0.25f * s;
            q.x = (m.m[2][1] - m.m[1][2]) / s;
            q.y = (m.m[0][2] - m.m[2][0]) / s;
            q.z = (m.m[1][0] - m.m[0][1]) / s;
        } else if (m.m[0][0] > m.m[1][1] && m.m[0][0] > m.m[2][2]) {
            float s = std::sqrt(1.0f + m.m[0][0] - m.m[1][1] - m.m[2][2]) * 2.0f;
            q.w = (m.m[2][1] - m.m[1][2]) / s;
            q.x = 0.25f * s;
            q.y = (m.m[0][1] + m.m[1][0]) / s;
            q.z = (m.m[0][2] + m.m[2][0]) / s;
        } else if (m.m[1][1] > m.m[2][2]) {
            float s = std::sqrt(1.0f + m.m[1][1] - m.m[0][0] - m.m[2][2]) * 2.0f;
            q.w = (m.m[0][2] - m.m[2][0]) / s;
            q.x = (m.m[0][1] + m.m[1][0]) / s;
            q.y = 0.25f * s;
            q.z = (m.m[1][2] + m.m[2][1]) / s;
        } else {
            float s = std::sqrt(1.0f + m.m[2][2] - m.m[0][0] - m.m[1][1]) * 2.0f;
            q.w = (m.m[1][0] - m.m[0][1]) / s;
            q.x = (m.m[0][2] + m.m[2][0]) / s;
            q.y = (m.m[1][2] + m.m[2][1]) / s;
            q.z = 0.25f * s;
        }
        return q.normalized();
    }
    void toAxisAngle(Vec3& axis, float& angle) const {
        Quat q = normalized();
        float s = std::sqrt(std::max(0.0f, 1 - q.w*q.w));
        if (s < 1e-6f) { axis = {1,0,0}; angle = 0; return; }
        axis = {q.x/s, q.y/s, q.z/s};
        angle = 2 * std::acos(clampf(q.w, -1.0f, 1.0f));
    }
};

inline uint32_t floatBits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float bitsFloat(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// Minimal deterministic RNG
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 12345) : s(seed ? seed : 1) {}
    uint32_t nextU32() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return (uint32_t)((s * 2685821657736338717ULL) >> 32);
    }
    float next() { return (nextU32() >> 8) * (1.0f / 16777216.0f); }
    float range(float a, float b) { return a + (b - a) * next(); }
    int rangeInt(int a, int b) { return a + (int)(nextU32() % (uint32_t)(b - a + 1)); }
};

} // namespace sdfc
