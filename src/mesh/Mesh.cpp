#include "Mesh.hpp"
#include "../core/Log.hpp"
#include <fstream>
#include <sstream>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <unordered_map>

namespace sdfc {

static int parseObjIndex(const std::string& tok) {
    size_t slash = tok.find('/');
    std::string s = slash == std::string::npos ? tok : tok.substr(0, slash);
    int idx = std::stoi(s);
    return idx;
}

MeshData loadObjMesh(const std::string& path, bool doNormalize, float targetMaxExtent) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open OBJ: " + path);
    MeshData mesh;
    std::string line;
    std::vector<std::vector<int>> faces;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string tag;
        ss >> tag;
        if (tag == "v") {
            Vec3 p;
            ss >> p.x >> p.y >> p.z;
            mesh.originalVertices.push_back(p);
            mesh.originalBounds.expand(p);
        } else if (tag == "f") {
            std::vector<int> face;
            std::string tok;
            while (ss >> tok) {
                int idx = parseObjIndex(tok);
                if (idx < 0) idx = (int)mesh.originalVertices.size() + idx;
                else idx -= 1;
                face.push_back(idx);
            }
            if (face.size() >= 3) faces.push_back(std::move(face));
        }
    }
    if (mesh.originalVertices.empty() || faces.empty())
        throw std::runtime_error("OBJ contains no geometry: " + path);

    mesh.vertexCount = (int)mesh.originalVertices.size();
    // Normalization: keep aspect ratio, fit largest extent into targetMaxExtent, centered at origin.
    Vec3 ext = mesh.originalBounds.extent();
    float maxExt = std::max(ext.x, std::max(ext.y, ext.z));
    mesh.originalCenter = mesh.originalBounds.center();
    mesh.normalizationScale = doNormalize ? (targetMaxExtent / std::max(maxExt, 1e-9f)) : 1.0f;

    mesh.vertices.resize(mesh.originalVertices.size());
    for (size_t i = 0; i < mesh.originalVertices.size(); ++i) {
        mesh.vertices[i] = (mesh.originalVertices[i] - mesh.originalCenter) * mesh.normalizationScale;
        mesh.normalizedBounds.expand(mesh.vertices[i]);
    }

    for (auto& face : faces) {
        for (size_t k = 1; k + 1 < face.size(); ++k) {
            uint32_t i0 = (uint32_t)face[0], i1 = (uint32_t)face[k], i2 = (uint32_t)face[k + 1];
            mesh.indices.push_back(i0); mesh.indices.push_back(i1); mesh.indices.push_back(i2);
            GpuTriangle t{mesh.vertices[i0], mesh.vertices[i1], mesh.vertices[i2]};
            mesh.triangles.push_back(t);
            Vec3 n = normalize(cross(t.b - t.a, t.c - t.a));
            mesh.triNormals.push_back(n);
        }
    }
    mesh.triangleCount = (int)mesh.triangles.size();

    // Ensure outward winding using signed volume.
    {
        double vol = 0.0;
        for (const auto& t : mesh.triangles) vol += (double)dot(t.a, cross(t.b, t.c));
        if (vol < 0.0) {
            for (int ti = 0; ti < mesh.triangleCount; ++ti) {
                std::swap(mesh.triangles[ti].b, mesh.triangles[ti].c);
                std::swap(mesh.indices[(size_t)ti * 3 + 1], mesh.indices[(size_t)ti * 3 + 2]);
                mesh.triNormals[ti] = -mesh.triNormals[ti];
            }
            LOGI("OBJ winding was inward (volume %.5f); flipped triangle orientation", vol);
        }
    }

    // Close open boundary loops so the signed distance field is well defined everywhere
    // (scan meshes such as the Stanford bunny have small holes at the feet/base).
    {
        struct EKey { uint32_t a, b; bool operator==(const EKey& o) const { return a==o.a && b==o.b; } };
        struct EHash { size_t operator()(const EKey& k) const { return ((size_t)k.a * 1000003u) ^ ((size_t)k.b * 9176u); } };
        std::unordered_map<EKey, int, EHash> undCount;
        std::unordered_map<uint32_t, std::vector<uint32_t>> directed; // boundary candidates: from -> to
        // First pass: count undirected edges
        for (size_t ti = 0; ti < mesh.indices.size() / 3; ++ti) {
            uint32_t i0 = mesh.indices[ti*3], i1 = mesh.indices[ti*3+1], i2 = mesh.indices[ti*3+2];
            uint32_t v[3] = {i0, i1, i2};
            for (int k = 0; k < 3; ++k) {
                uint32_t a = v[k], b = v[(k + 1) % 3];
                EKey key{a < b ? a : b, a < b ? b : a};
                undCount[key]++;
            }
        }
        // Collect directed boundary edges (edge is boundary if its undirected count is 1)
        for (size_t ti = 0; ti < mesh.indices.size() / 3; ++ti) {
            uint32_t i0 = mesh.indices[ti*3], i1 = mesh.indices[ti*3+1], i2 = mesh.indices[ti*3+2];
            uint32_t v[3] = {i0, i1, i2};
            for (int k = 0; k < 3; ++k) {
                uint32_t a = v[k], b = v[(k + 1) % 3];
                EKey key{a < b ? a : b, a < b ? b : a};
                if (undCount[key] == 1) directed[a].push_back(b);
            }
        }
        int holesClosed = 0;
        int capTris = 0;
        // Follow each directed boundary loop and triangulate with a centroid fan.
        std::unordered_map<uint32_t, bool> usedOut;
        for (auto& kv : directed) {
            for (uint32_t startTo : kv.second) {
                auto keyIt = usedOut.find(kv.first);
                (void)keyIt;
                std::vector<uint32_t> loop;
                uint32_t cur = kv.first, next = startTo;
                // walk until back to start
                size_t guard = 0;
                bool closed = false;
                std::vector<std::pair<uint32_t,uint32_t>> edges;
                uint32_t walkA = cur, walkB = next;
                while (guard++ < 100000) {
                    auto it = directed.find(walkA);
                    if (it == directed.end() || it->second.empty()) break;
                    // choose an unused outgoing edge
                    bool found = false;
                    for (uint32_t cand : it->second) {
                        if ((int)cand == -1) continue;
                        edges.push_back({walkA, cand});
                        if (cand == cur) { closed = true; found = true; break; }
                        walkA = cand; found = true; break;
                    }
                    if (!found || closed) break;
                    // mark edge used to avoid infinite loops on non-manifold boundary vertices
                    for (uint32_t& cand : directed[edges.back().first]) {
                        if (cand == edges.back().second) { cand = 0xFFFFFFFFu; break; }
                    }
                }
                if (!closed || edges.size() < 3) continue;
                // Mark first edge used too
                for (uint32_t& cand : directed[edges[0].first]) {
                    if (cand == edges[0].second) { cand = 0xFFFFFFFFu; break; }
                }
                loop.clear();
                for (auto& e : edges) loop.push_back(e.first);
                Vec3 center{0,0,0};
                for (uint32_t vi : loop) center += mesh.vertices[vi];
                center = center / (float)loop.size();
                uint32_t newIdx = (uint32_t)mesh.vertices.size();
                mesh.vertices.push_back(center);
                for (auto& e : edges) {
                    uint32_t a = e.first, b = e.second;
                    // Existing triangle traverses a -> b; cap triangle traverses b -> a -> center for
                    // consistent manifold orientation.
                    mesh.indices.push_back(b); mesh.indices.push_back(a); mesh.indices.push_back(newIdx);
                    GpuTriangle t{mesh.vertices[b], mesh.vertices[a], mesh.vertices[newIdx]};
                    mesh.triangles.push_back(t);
                    mesh.triNormals.push_back(normalize(cross(t.b - t.a, t.c - t.a)));
                    capTris++;
                }
                holesClosed++;
            }
        }
        mesh.vertexCount = (int)mesh.vertices.size();
        mesh.triangleCount = (int)mesh.triangles.size();
        if (holesClosed > 0) LOGI("Closed %d mesh boundary loop(s) with %d cap triangles", holesClosed, capTris);
    }

    // Weld vertices by position so split seams still produce consistent pseudonormals.
    std::vector<int> weldId;
    std::vector<Vec3> weldNormals;
    {
        struct Key { long long x, y, z; bool operator==(const Key& o) const { return x==o.x && y==o.y && z==o.z; } };
        struct KeyHash { size_t operator()(const Key& k) const { return (size_t)(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); } };
        std::unordered_map<Key, int, KeyHash> weld;
        weld.reserve(mesh.vertices.size() * 2);
        weldId.resize(mesh.vertices.size());
        auto quant = [](float v) { return (long long)std::llround((double)v * 1e7); };
        for (size_t i = 0; i < mesh.vertices.size(); ++i) {
            Key k{quant(mesh.vertices[i].x), quant(mesh.vertices[i].y), quant(mesh.vertices[i].z)};
            auto it = weld.find(k);
            if (it == weld.end()) {
                int id = (int)weldNormals.size();
                weld.emplace(k, id);
                weldNormals.push_back({0,0,0});
                weldId[i] = id;
            } else weldId[i] = it->second;
        }
        for (int ti = 0; ti < mesh.triangleCount; ++ti) {
            const auto& t = mesh.triangles[ti];
            uint32_t ids[3] = {mesh.indices[(size_t)ti * 3], mesh.indices[(size_t)ti * 3 + 1], mesh.indices[(size_t)ti * 3 + 2]};
            Vec3 n = mesh.triNormals[ti];
            Vec3 e[3] = {normalize(t.b - t.a), normalize(t.c - t.b), normalize(t.a - t.c)};
            for (int k = 0; k < 3; ++k) {
                Vec3 ePrev = e[(k + 2) % 3] * -1.0f;
                Vec3 eNext = e[k];
                float ang = std::acos(clampf(dot(ePrev, eNext), -1.0f, 1.0f));
                weldNormals[weldId[ids[k]]] += n * ang;
            }
        }
        mesh.vertexNormals.resize(mesh.vertices.size());
        mesh.weldIds.resize(mesh.vertices.size());
        for (size_t i = 0; i < mesh.vertices.size(); ++i) {
            mesh.vertexNormals[i] = normalize(weldNormals[weldId[i]]);
            mesh.weldIds[i] = (uint32_t)weldId[i];
        }
    }
    // Edge pseudonormals: sum of incident face normals for each welded undirected edge.
    {
        struct EKey { uint32_t a, b; bool operator==(const EKey& o) const { return a==o.a && b==o.b; } };
        struct EHash { size_t operator()(const EKey& k) const { return ((size_t)k.a * 1000003u) ^ ((size_t)k.b * 9176u); } };
        std::unordered_map<EKey, Vec3, EHash> edgeNormals;
        edgeNormals.reserve((size_t)mesh.triangleCount * 3);
        auto ekey = [](uint32_t a, uint32_t b) { return a < b ? EKey{a, b} : EKey{b, a}; };
        for (int ti = 0; ti < mesh.triangleCount; ++ti) {
            uint32_t ids[3] = {mesh.indices[(size_t)ti * 3], mesh.indices[(size_t)ti * 3 + 1], mesh.indices[(size_t)ti * 3 + 2]};
            uint32_t w[3] = {mesh.weldIds[ids[0]], mesh.weldIds[ids[1]], mesh.weldIds[ids[2]]};
            Vec3 n = mesh.triNormals[ti];
            for (int k = 0; k < 3; ++k) edgeNormals[ekey(w[k], w[(k + 1) % 3])] += n;
        }
        mesh.triEdgeNormals.resize((size_t)mesh.triangleCount * 3);
        for (int ti = 0; ti < mesh.triangleCount; ++ti) {
            uint32_t ids[3] = {mesh.indices[(size_t)ti * 3], mesh.indices[(size_t)ti * 3 + 1], mesh.indices[(size_t)ti * 3 + 2]};
            uint32_t w[3] = {mesh.weldIds[ids[0]], mesh.weldIds[ids[1]], mesh.weldIds[ids[2]]};
            for (int k = 0; k < 3; ++k) {
                Vec3 n = edgeNormals[ekey(w[k], w[(k + 1) % 3])];
                if (length(n) < 1e-8f) n = mesh.triNormals[ti];
                mesh.triEdgeNormals[(size_t)ti * 3 + k] = normalize(n);
            }
        }
    }
    LOGI("Loaded OBJ %s: %d vertices, %d triangles (scale %.5f)", path.c_str(), mesh.vertexCount, mesh.triangleCount, mesh.normalizationScale);
    return mesh;
}

std::vector<uint32_t> packTriangles(const MeshData& mesh) {
    std::vector<uint32_t> out((size_t)mesh.triangleCount * 9);
    for (int i = 0; i < mesh.triangleCount; ++i) {
        const auto& t = mesh.triangles[i];
        float v[9] = {t.a.x, t.a.y, t.a.z, t.b.x, t.b.y, t.b.z, t.c.x, t.c.y, t.c.z};
        std::memcpy(&out[(size_t)i * 9], v, 9 * sizeof(float));
    }
    return out;
}

std::vector<SurfaceSample> generateSurfaceSamples(const MeshData& mesh, int count, uint64_t seed) {
    std::vector<double> cdf(mesh.triangleCount);
    double total = 0;
    for (int i = 0; i < mesh.triangleCount; ++i) {
        const auto& t = mesh.triangles[i];
        double area = 0.5 * (double)length(cross(t.b - t.a, t.c - t.a));
        total += area;
        cdf[i] = total;
    }
    std::vector<SurfaceSample> out;
    out.reserve(count);
    Rng rng(seed);
    for (int s = 0; s < count; ++s) {
        double u = rng.next() * total;
        int tri = (int)(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
        tri = std::min(tri, mesh.triangleCount - 1);
        float r1 = std::sqrt(rng.next());
        float r2 = rng.next();
        const auto& t = mesh.triangles[tri];
        // In barycentric coordinates, r1 is often used as sqrt; uniform triangle sampling:
        float a = 1.0f - r1;
        float b = r1 * (1.0f - r2);
        float c = r1 * r2;
        Vec3 p = t.a * a + t.b * b + t.c * c;
        SurfaceSample ss;
        ss.position = p;
        ss.normal = mesh.triNormals[tri];
        out.push_back(ss);
    }
    return out;
}

} // namespace sdfc
