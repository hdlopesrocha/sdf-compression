#pragma once
#include "../core/Math.hpp"
#include <string>
#include <vector>

namespace sdfc {

struct GpuTriangle { Vec3 a, b, c; };

struct SurfaceSample {
    Vec3 position;
    float pad0 = 0;
    Vec3 normal;
    float pad1 = 0;
};
static_assert(sizeof(SurfaceSample) == 32);

struct MeshData {
    std::vector<Vec3> vertices;       // normalized positions
    std::vector<uint32_t> indices;    // 3 per triangle
    std::vector<GpuTriangle> triangles;
    std::vector<Vec3> triNormals;
    std::vector<Vec3> vertexNormals; // angle-weighted pseudonormals (welded by position)
    std::vector<Vec3> triEdgeNormals; // 3 per triangle: AB, BC, CA edge pseudonormals
    std::vector<uint32_t> weldIds;
    std::vector<Vec3> originalVertices;
    AABB originalBounds;
    AABB normalizedBounds;
    Vec3 originalCenter;
    float normalizationScale = 1.0f; // normalized = (original - center) * scale
    int triangleCount = 0;
    int vertexCount = 0;

    Vec3 toOriginal(const Vec3& p) const { return p / normalizationScale + originalCenter; }
    Vec3 toNormalized(const Vec3& p) const { return (p - originalCenter) * normalizationScale; }
};

MeshData loadObjMesh(const std::string& path, bool doNormalize = true, float targetMaxExtent = 1.0f);
std::vector<SurfaceSample> generateSurfaceSamples(const MeshData& mesh, int count, uint64_t seed = 1337);
std::vector<uint32_t> packTriangles(const MeshData& mesh);

} // namespace sdfc
