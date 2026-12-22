#pragma once
// CPU post-process visualization of the rabbit-skeleton codec's skeleton overlay.
// The parser consumes the compact text file emitted by the trainer
// (`skeleton.overlay`: J joint lines, B bone lines, R rotation/animation rule lines),
// projects joints/bones with the exact camera basis used by the Vulkan ray-march
// shader, and draws a color-coded, dark-outlined skeleton on top of RGBA frames.
// It is intentionally render-only and never modifies the compressed asset/field.
#include "../core/Math.hpp"
#include "../core/Config.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace sdfc {

struct SkeletonOverlay {
    struct Joint {
        std::string name, group, parent;
        Vec3 position{};
        float radius = 0.01f;
    };
    struct Bone {
        std::string name, group;
        int a = -1, b = -1;
    };
    struct Rule {
        std::string name, joint;
        Vec3 axis{};
        float amplitudeDeg = 0.0f, frequencyHz = 0.0f, phaseDeg = 0.0f;
    };
    std::vector<Joint> joints;
    std::vector<Bone> bones;
    std::vector<Rule> rules;
    std::string name;

    bool empty() const { return joints.empty() && bones.empty(); }

    size_t jointCount() const { return joints.size(); }
    size_t boneCount() const { return bones.size(); }
    size_t ruleCount() const { return rules.size(); }
};

inline bool loadSkeletonOverlay(const std::string& path, SkeletonOverlay& out) {
    std::ifstream f(path);
    if (!f) return false;
    out = SkeletonOverlay();
    std::unordered_map<std::string, int> index;
    struct RawBone { std::string name, a, b, group; };
    std::vector<RawBone> rawBones;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        char kind = 0;
        ss >> kind;
        if (kind == 'J') {
            SkeletonOverlay::Joint j;
            if (!(ss >> j.name >> j.group >> j.parent >> j.position.x >> j.position.y >> j.position.z >> j.radius)) continue;
            index[j.name] = (int)out.joints.size();
            out.joints.push_back(std::move(j));
        } else if (kind == 'B') {
            RawBone b;
            if (!(ss >> b.name >> b.a >> b.b >> b.group)) continue;
            rawBones.push_back(std::move(b));
        } else if (kind == 'R') {
            SkeletonOverlay::Rule r;
            if (!(ss >> r.name >> r.joint >> r.axis.x >> r.axis.y >> r.axis.z >> r.amplitudeDeg >> r.frequencyHz >> r.phaseDeg)) continue;
            out.rules.push_back(std::move(r));
        }
    }
    for (const auto& rb : rawBones) {
        auto ia = index.find(rb.a), ib = index.find(rb.b);
        if (ia == index.end() || ib == index.end()) continue;
        SkeletonOverlay::Bone b;
        b.name = rb.name; b.group = rb.group; b.a = ia->second; b.b = ib->second;
        out.bones.push_back(std::move(b));
    }
    return !out.empty();
}

namespace skeleton_overlay_detail {

inline Vec3 groupColor(const std::string& g) {
    if (g == "spine" || g == "body") return Vec3{0.24f, 0.92f, 1.00f};
    if (g == "rib") return Vec3{0.52f, 0.76f, 1.00f};
    if (g == "head") return Vec3{1.00f, 0.88f, 0.24f};
    if (g == "ear") return Vec3{1.00f, 0.42f, 0.80f};
    if (g == "forelimb") return Vec3{0.38f, 1.00f, 0.48f};
    if (g == "hindlimb") return Vec3{1.00f, 0.46f, 0.16f};
    if (g == "tail") return Vec3{0.74f, 0.48f, 1.00f};
    return Vec3{0.90f, 0.95f, 1.00f};
}

struct Projector {
    Vec3 pos{}, fwd{0, 0, -1}, right{1, 0, 0}, up{0, 1, 0};
    float tanHalf = 0.4142f;
    float aspect = 1.0f;
    bool ortho = false;
    float orthoHeight = 1.5f;
    int W = 1, H = 1;

    Projector(const CameraState& cam, int w, int h, bool useOrtho, float oh)
        : pos(cam.position), ortho(useOrtho), orthoHeight(std::max(oh, 0.01f)), W(std::max(w, 1)), H(std::max(h, 1)) {
        aspect = (float)W / (float)H;
        Vec3 target = cam.target;
        if (length(target - pos) < 1e-5f) target = pos + Vec3{0, 0, -1};
        fwd = normalize(target - pos);
        right = normalize(cross(fwd, cam.up));
        if (length(right) < 1e-5f) right = normalize(cross(fwd, Vec3{0, 0, 1}));
        up = normalize(cross(right, fwd));
        tanHalf = std::tan(radians(std::max(cam.fovDeg, 1.0f)) * 0.5f);
    }

    bool project(const Vec3& p, float& sx, float& sy, float& depth) const {
        if (ortho) {
            Vec3 base = pos - fwd * 4.0f;
            Vec3 rel = p - base;
            float nx = dot(rel, right) / std::max(aspect * orthoHeight * 0.5f, 1e-5f);
            float ny = dot(rel, up) / std::max(orthoHeight * 0.5f, 1e-5f);
            depth = dot(rel, fwd);
            sx = (nx + 1.0f) * 0.5f * (float)W;
            sy = (1.0f - ny) * 0.5f * (float)H;
            return depth > 0.01f;
        }
        Vec3 rel = p - pos;
        float z = dot(rel, fwd);
        if (z <= 0.04f) return false;
        float nx = dot(rel, right) / (z * tanHalf * aspect);
        float ny = dot(rel, up) / (z * tanHalf);
        sx = (nx + 1.0f) * 0.5f * (float)W;
        sy = (1.0f - ny) * 0.5f * (float)H;
        depth = z;
        return true;
    }

    float pixelRadius(float worldRadius, float depth) const {
        float r;
        if (ortho) r = worldRadius * (float)H / std::max(orthoHeight, 1e-5f);
        else r = worldRadius * (float)H * 0.5f / std::max(depth * tanHalf, 1e-5f);
        return std::clamp(r, 1.8f, 7.0f);
    }
};

inline void blendPixel(std::vector<uint8_t>& rgba, int W, int H, int x, int y,
                       const Vec3& c, float alpha) {
    if (x < 0 || y < 0 || x >= W || y >= H || alpha <= 0.0f) return;
    size_t i = ((size_t)y * (size_t)W + (size_t)x) * 4u;
    if (i + 3 >= rgba.size()) return;
    float a = std::clamp(alpha, 0.0f, 1.0f);
    float r = std::clamp(c.x, 0.0f, 1.0f) * 255.0f;
    float g = std::clamp(c.y, 0.0f, 1.0f) * 255.0f;
    float b = std::clamp(c.z, 0.0f, 1.0f) * 255.0f;
    rgba[i + 0] = (uint8_t)std::lround(r * a + (float)rgba[i + 0] * (1.0f - a));
    rgba[i + 1] = (uint8_t)std::lround(g * a + (float)rgba[i + 1] * (1.0f - a));
    rgba[i + 2] = (uint8_t)std::lround(b * a + (float)rgba[i + 2] * (1.0f - a));
    rgba[i + 3] = 255;
}

inline void drawDisc(std::vector<uint8_t>& rgba, int W, int H, float cx, float cy, float radius,
                     const Vec3& color, float alpha) {
    int x0 = (int)std::floor(cx - radius - 1.0f), x1 = (int)std::ceil(cx + radius + 1.0f);
    int y0 = (int)std::floor(cy - radius - 1.0f), y1 = (int)std::ceil(cy + radius + 1.0f);
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            float dx = (float)x + 0.5f - cx, dy = (float)y + 0.5f - cy;
            float d = std::sqrt(dx * dx + dy * dy);
            float cov = std::clamp(radius + 0.55f - d, 0.0f, 1.0f);
            if (cov > 0.0f) blendPixel(rgba, W, H, x, y, color, alpha * cov);
        }
    }
}

inline void drawSegment(std::vector<uint8_t>& rgba, int W, int H,
                        float ax, float ay, float bx, float by,
                        float radius, const Vec3& color, float alpha) {
    float vx = bx - ax, vy = by - ay;
    float len2 = vx * vx + vy * vy;
    float expand = radius + 1.2f;
    int x0 = (int)std::floor(std::min(ax, bx) - expand), x1 = (int)std::ceil(std::max(ax, bx) + expand);
    int y0 = (int)std::floor(std::min(ay, by) - expand), y1 = (int)std::ceil(std::max(ay, by) + expand);
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            float px = (float)x + 0.5f, py = (float)y + 0.5f;
            float t = len2 > 1e-6f ? std::clamp(((px - ax) * vx + (py - ay) * vy) / len2, 0.0f, 1.0f) : 0.0f;
            float dx = px - (ax + vx * t), dy = py - (ay + vy * t);
            float d = std::sqrt(dx * dx + dy * dy);
            float cov = std::clamp(radius + 0.55f - d, 0.0f, 1.0f);
            if (cov > 0.0f) blendPixel(rgba, W, H, x, y, color, alpha * cov);
        }
    }
}

} // namespace skeleton_overlay_detail

// Draw the parsed skeleton over an RGBA frame using the camera used for the frame.
// Returns true when at least one bone/joint was projected and drawn.
inline bool applySkeletonOverlay(std::vector<uint8_t>& rgba, int W, int H,
                                 const CameraState& cam, bool useOrtho, float orthoHeight,
                                 const SkeletonOverlay& overlay) {
    if (overlay.empty() || W <= 0 || H <= 0 || (int)rgba.size() != W * H * 4) return false;
    using namespace skeleton_overlay_detail;
    Projector proj(cam, W, H, useOrtho, orthoHeight);
    const int n = (int)overlay.joints.size();
    std::vector<float> sx((size_t)n, 0.0f), sy((size_t)n, 0.0f), depth((size_t)n, 0.0f);
    std::vector<uint8_t> visible((size_t)n, 0);
    int visibleCount = 0;
    for (int i = 0; i < n; ++i) {
        if (proj.project(overlay.joints[(size_t)i].position, sx[(size_t)i], sy[(size_t)i], depth[(size_t)i])) {
            visible[(size_t)i] = 1;
            visibleCount++;
        }
    }
    if (visibleCount == 0) return false;
    float scale = (float)H / 360.0f;
    float outline = std::max(0.8f, 1.35f * scale);
    float lineRadius = std::max(1.15f, 1.45f * scale);
    int order[] = {1, 2, 3, 4, 5, 6, 0, 7}; // ribs first, then tail/hindlimbs/forelimbs/head/ears/spine/other
    auto groupRank = [](const std::string& g) -> int {
        if (g == "rib") return 0;
        if (g == "tail") return 1;
        if (g == "hindlimb") return 2;
        if (g == "forelimb") return 3;
        if (g == "head") return 4;
        if (g == "ear") return 5;
        if (g == "spine" || g == "body") return 6;
        return 7;
    };
    (void)order;
    std::vector<std::vector<int>> buckets(8);
    for (int bi = 0; bi < (int)overlay.bones.size(); ++bi) {
        const auto& b = overlay.bones[(size_t)bi];
        buckets[(size_t)groupRank(b.group)].push_back(bi);
    }
    const Vec3 outlineColor{0.025f, 0.035f, 0.065f};
    for (const auto& bucket : buckets) {
        for (int bi : bucket) {
            const auto& b = overlay.bones[(size_t)bi];
            if (b.a < 0 || b.b < 0 || b.a >= n || b.b >= n) continue;
            if (!visible[(size_t)b.a] || !visible[(size_t)b.b]) continue;
            float ax = sx[(size_t)b.a], ay = sy[(size_t)b.a];
            float bx = sx[(size_t)b.b], by = sy[(size_t)b.b];
            Vec3 color = groupColor(b.group);
            float rad = lineRadius * (b.group == "rib" ? 0.82f : 1.0f);
            drawSegment(rgba, W, H, ax, ay, bx, by, rad + outline, outlineColor, 0.72f);
            drawSegment(rgba, W, H, ax, ay, bx, by, rad, color, 0.96f);
        }
    }
    // Joints: dark outlined discs with a bright core, slightly smaller for spine/ribs so the
    // vertebral column and rib cage remain readable while head/limb joints stand out.
    for (int i = 0; i < n; ++i) {
        if (!visible[(size_t)i]) continue;
        const auto& j = overlay.joints[(size_t)i];
        float r = proj.pixelRadius(j.radius * 1.45f, depth[(size_t)i]);
        if (j.group == "spine") r *= 0.82f;
        Vec3 color = groupColor(j.group);
        drawDisc(rgba, W, H, sx[(size_t)i], sy[(size_t)i], r + outline * 0.8f, outlineColor, 0.80f);
        drawDisc(rgba, W, H, sx[(size_t)i], sy[(size_t)i], r, color, 0.97f);
        drawDisc(rgba, W, H, sx[(size_t)i] - r * 0.22f, sy[(size_t)i] - r * 0.22f, r * 0.28f,
                 Vec3{1.0f, 1.0f, 1.0f}, 0.82f);
    }
    return true;
}

} // namespace sdfc
