#include "PrimitiveDiscovery.hpp"
#include "../core/Util.hpp"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cstring>

namespace sdfc {

// High-level primitive specification used by the fitter/optimizer.
struct PrimSpec {
    PrimType type = PrimType::Sphere;
    Vec3 center{0,0,0};
    Quat rot;
    Vec3 scale{1,1,1};
    float shape[4] = {0,0,0,0};
    ExprOp chainOp = ExprOp::Union;
    float k = 0.0f;
    uint32_t foldFlags = 0;
    float foldParams[4] = {0,0,0,0};
};

static int shapeParamCount(PrimType t) {
    switch (t) {
        case PrimType::Sphere: return 1;
        case PrimType::Ellipsoid: return 3;
        case PrimType::Box: return 3;
        case PrimType::RoundedBox: return 4;
        case PrimType::Capsule: return 2;
        case PrimType::Cylinder: return 2;
        case PrimType::Cone: return 3;
        case PrimType::Torus: return 2;
        case PrimType::Plane: return 1;
        default: return 1;
    }
}

static PrimitiveDef makeDef(const PrimSpec& s) {
    PrimitiveDef d;
    d.type = s.type;
    for (int i = 0; i < 8; ++i) d.p[i] = 0;
    int n = shapeParamCount(s.type);
    for (int i = 0; i < n; ++i) d.p[i] = s.shape[i];
    return d;
}

static PrimitiveDef makeDefFromShape(PrimType t, const float* sh) {
    PrimitiveDef d;
    d.type = t;
    for (int i = 0; i < 8; ++i) d.p[i] = 0;
    int n = shapeParamCount(t);
    for (int i = 0; i < n; ++i) d.p[i] = sh[i];
    return d;
}

static void clampShape(PrimSpec& s) {
    switch (s.type) {
        case PrimType::Sphere:
            s.shape[0] = clampf(s.shape[0], 0.012f, 0.75f); break;
        case PrimType::Ellipsoid:
            for (int i = 0; i < 3; ++i) s.shape[i] = clampf(s.shape[i], 0.012f, 0.75f); break;
        case PrimType::Box:
            for (int i = 0; i < 3; ++i) s.shape[i] = clampf(s.shape[i], 0.012f, 0.75f); break;
        case PrimType::RoundedBox:
            for (int i = 0; i < 3; ++i) s.shape[i] = clampf(s.shape[i], 0.02f, 0.75f);
            s.shape[3] = clampf(s.shape[3], 0.002f, std::min({s.shape[0], s.shape[1], s.shape[2]}) * 0.6f);
            break;
        case PrimType::Capsule:
            s.shape[0] = clampf(s.shape[0], 0.0f, 0.75f);
            s.shape[1] = clampf(s.shape[1], 0.008f, 0.5f); break;
        case PrimType::Cylinder:
            s.shape[0] = clampf(s.shape[0], 0.005f, 0.75f);
            s.shape[1] = clampf(s.shape[1], 0.008f, 0.5f); break;
        case PrimType::Cone:
            s.shape[0] = clampf(s.shape[0], 0.005f, 0.75f);
            s.shape[1] = clampf(s.shape[1], 0.004f, 0.5f);
            s.shape[2] = clampf(s.shape[2], 0.004f, 0.5f); break;
        case PrimType::Torus:
            s.shape[0] = clampf(s.shape[0], 0.02f, 0.55f);
            s.shape[1] = clampf(s.shape[1], 0.004f, 0.3f); break;
        case PrimType::Plane:
            s.shape[0] = clampf(s.shape[0], -0.75f, 0.75f); break;
        default: break;
    }
    s.k = clampf(s.k, 0.0f, 0.15f);
}

static void specToDefInst(const PrimSpec& s, PrimitiveDef& def, PrimitiveInstance& inst) {
    def = makeDef(s);
    inst = makeInstance(def, s.center, s.rot.toMat3(), s.scale);
    inst.foldFlags = s.foldFlags;
    for (int i = 0; i < 4; ++i) inst.foldParams[i] = s.foldParams[i];
}

static PrimSpec specFromDefInst(const PrimitiveDef& def, const PrimitiveInstance& inst, ExprOp op, float k) {
    PrimSpec s;
    s.type = def.type;
    int n = shapeParamCount(def.type);
    for (int i = 0; i < n; ++i) s.shape[i] = def.p[i];
    // Decompose invRot = diag(1/scale) * R^T (row norms = 1/scale_i)
    Mat3 invR = inst.invRot;
    Vec3 scale;
    Mat3 rT;
    for (int i = 0; i < 3; ++i) {
        float nrm = std::sqrt(invR.m[i][0]*invR.m[i][0] + invR.m[i][1]*invR.m[i][1] + invR.m[i][2]*invR.m[i][2]);
        if (nrm < 1e-8f) nrm = 1.0f;
        scale[i] = 1.0f / nrm;
        for (int j = 0; j < 3; ++j) rT.m[i][j] = invR.m[i][j] / nrm;
    }
    Mat3 R = rT.transpose();
    Vec3 scaledT{inst.invTrans.x * scale.x, inst.invTrans.y * scale.y, inst.invTrans.z * scale.z};
    s.center = -(R * scaledT);
    s.scale = scale;
    s.rot = Quat::fromMat3(R);
    s.chainOp = op; s.k = k;
    s.foldFlags = inst.foldFlags;
    for (int i = 0; i < 4; ++i) s.foldParams[i] = inst.foldParams[i];
    return s;
}

Expression buildExpressionFromSpecs(const std::vector<PrimSpec>& specs) {
    Expression e;
    for (size_t i = 0; i < specs.size(); ++i) {
        PrimitiveDef def; PrimitiveInstance inst;
        specToDefInst(specs[i], def, inst);
        if (i == 0) e.appendPrimitive(def, inst, ExprOp::Union, 0.0f);
        else e.appendPrimitive(def, inst, specs[i].chainOp, specs[i].k);
    }
    e.dedupe();
    return e;
}

// ---------- PCA / Jacobi ----------
static void jacobiEigen3(Mat3 A, float evals[3], Vec3 evecs[3]) {
    float a[3][3] = {{A.m[0][0], A.m[0][1], A.m[0][2]},
                     {A.m[1][0], A.m[1][1], A.m[1][2]},
                     {A.m[2][0], A.m[2][1], A.m[2][2]}};
    float v[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    for (int iter = 0; iter < 32; ++iter) {
        int p = 0, q = 1;
        float maxOff = std::fabs(a[0][1]);
        if (std::fabs(a[0][2]) > maxOff) { maxOff = std::fabs(a[0][2]); p = 0; q = 2; }
        if (std::fabs(a[1][2]) > maxOff) { maxOff = std::fabs(a[1][2]); p = 1; q = 2; }
        if (maxOff < 1e-10f) break;
        float phi = 0.5f * std::atan2(2.0f * a[p][q], a[q][q] - a[p][p]);
        float c = std::cos(phi), s = std::sin(phi);
        for (int k = 0; k < 3; ++k) {
            float akp = a[k][p], akq = a[k][q];
            a[k][p] = c * akp - s * akq;
            a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
            float apk = a[p][k], aqk = a[q][k];
            a[p][k] = c * apk - s * aqk;
            a[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 3; ++k) {
            float vkp = v[k][p], vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    int order[3] = {0, 1, 2};
    std::sort(order, order + 3, [&](int i, int j) { return a[i][i] > a[j][j]; });
    for (int i = 0; i < 3; ++i) {
        int o = order[i];
        evals[i] = std::max(a[o][o], 0.0f);
        evecs[i] = normalize(Vec3{v[0][o], v[1][o], v[2][o]});
    }
}

struct PcaResult {
    Vec3 mean{};
    Vec3 axes[3];
    float evals[3] = {0,0,0};
    int count = 0;
};

static PcaResult computePca(const std::vector<FitSample>& samples, const std::vector<int>& idx, const Vec3& fallbackCenter) {
    PcaResult r;
    r.count = (int)idx.size();
    if (r.count == 0) { r.mean = fallbackCenter; r.axes[0] = {1,0,0}; r.axes[1] = {0,1,0}; r.axes[2] = {0,0,1}; return r; }
    Vec3 mean{};
    for (int i : idx) mean += samples[i].pos;
    mean = mean / (float)r.count;
    Mat3 cov;
    std::memset(cov.m, 0, sizeof(cov.m));
    for (int i : idx) {
        Vec3 d = samples[i].pos - mean;
        cov.m[0][0] += d.x*d.x; cov.m[0][1] += d.x*d.y; cov.m[0][2] += d.x*d.z;
        cov.m[1][1] += d.y*d.y; cov.m[1][2] += d.y*d.z; cov.m[2][2] += d.z*d.z;
    }
    cov.m[1][0] = cov.m[0][1]; cov.m[2][0] = cov.m[0][2]; cov.m[2][1] = cov.m[1][2];
    float inv = 1.0f / (float)r.count;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) cov.m[i][j] *= inv;
    r.mean = mean;
    jacobiEigen3(cov, r.evals, r.axes);
    // Ensure right-handed basis
    if (dot(cross(r.axes[0], r.axes[1]), r.axes[2]) < 0) r.axes[2] = -r.axes[2];
    return r;
}

static Mat3 basisFromAxes(const Vec3& xAxis, const Vec3& yAxis, const Vec3& zAxis) {
    Mat3 R;
    for (int i = 0; i < 3; ++i) { R.m[i][0] = xAxis[i]; R.m[i][1] = yAxis[i]; R.m[i][2] = zAxis[i]; }
    return R;
}

// ---------- PrimitiveDiscovery methods ----------
void PrimitiveDiscovery::init(VulkanContext& context) {
    ctx = &context;
    std::string sd = ctx->shaderDir + "/";
    pipeEvalSamples.create(*ctx, sd + "expr_eval_samples.spv",
        {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
         {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
         {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, 32);
    pipeEvalBatch.create(*ctx, sd + "expr_eval_batch.spv",
        {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
         {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
         {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
         {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, 16);

    defsBuf.create(*ctx, (VkDeviceSize)kFlatDefCap * sizeof(GpuPrimDef), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    instsBuf.create(*ctx, (VkDeviceSize)kFlatInstCap * sizeof(GpuPrimInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    opsBuf.create(*ctx, (VkDeviceSize)kFlatOpCap * sizeof(GpuExprInst), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    viewsBuf.create(*ctx, (VkDeviceSize)kMaxCand * 6 * sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    lossBuf.create(*ctx, (VkDeviceSize)kMaxCand * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    sampleOutBuf.create(*ctx, 65536 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    samplePosBuf.create(*ctx, 65536 * sizeof(Vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    sampleRefBuf.create(*ctx, 65536 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    DescriptorWriter w(*ctx);
    evalBatchSet = w.allocate(pipeEvalBatch.setLayout);
    evalSamplesSet = w.allocate(pipeEvalSamples.setLayout);
    ready = true;
}

void PrimitiveDiscovery::destroy() {
    if (!ctx) return;
    pipeEvalSamples.destroy(*ctx); pipeEvalBatch.destroy(*ctx);
    samplePosBuf.destroy(*ctx); sampleRefBuf.destroy(*ctx);
    defsBuf.destroy(*ctx); instsBuf.destroy(*ctx); opsBuf.destroy(*ctx);
    viewsBuf.destroy(*ctx); lossBuf.destroy(*ctx); sampleOutBuf.destroy(*ctx);
    ctx = nullptr; ready = false;
}

void PrimitiveDiscovery::uploadSamples() {
    sampleCount = (int)samples.size();
    std::vector<Vec4> pos(sampleCount);
    std::vector<float> refs(sampleCount);
    for (int i = 0; i < sampleCount; ++i) {
        pos[i] = Vec4(samples[i].pos, samples[i].weight);
        refs[i] = samples[i].ref;
    }
    samplePosBuf.upload(*ctx, pos.data(), pos.size() * sizeof(Vec4));
    sampleRefBuf.upload(*ctx, refs.data(), refs.size() * sizeof(float));
}

int PrimitiveDiscovery::evaluateBatch(const std::vector<Expression>& candidates, float delta, std::vector<float>& losses) {
    int n = (int)candidates.size();
    if (n > kMaxCand) throw std::runtime_error("evaluateBatch: too many candidates");
    std::vector<GpuPrimDef> flatDefs;
    std::vector<GpuPrimInstance> flatInsts;
    std::vector<GpuExprInst> flatOps;
    struct View { int32_t opOffset, opCount, instOffset, instCount, defOffset, defCount; };
    std::vector<View> views(n);
    for (int c = 0; c < n; ++c) {
        const auto& e = candidates[c];
        View v{};
        v.defOffset = (int32_t)flatDefs.size(); v.defCount = (int32_t)e.defs.size();
        v.instOffset = (int32_t)flatInsts.size(); v.instCount = (int32_t)e.insts.size();
        v.opOffset = (int32_t)flatOps.size(); v.opCount = (int32_t)e.ops.size();
        if ((int)(flatDefs.size() + e.defs.size()) > kFlatDefCap ||
            (int)(flatInsts.size() + e.insts.size()) > kFlatInstCap ||
            (int)(flatOps.size() + e.ops.size()) > kFlatOpCap)
            throw std::runtime_error("evaluateBatch: expression buffers overflow");
        // Views carry per-candidate base offsets; indices remain candidate-local.
        for (auto& d : e.defs) flatDefs.push_back(toGpuPrimDef(d));
        for (auto& i : e.insts) flatInsts.push_back(toGpuPrimInstance(i));
        for (auto& op : e.ops) flatOps.push_back(toGpuExprInst(op));
        views[c] = v;
    }
    if (!flatDefs.empty()) std::memcpy(defsBuf.mapped, flatDefs.data(), flatDefs.size() * sizeof(GpuPrimDef));
    if (!flatInsts.empty()) std::memcpy(instsBuf.mapped, flatInsts.data(), flatInsts.size() * sizeof(GpuPrimInstance));
    if (!flatOps.empty()) std::memcpy(opsBuf.mapped, flatOps.data(), flatOps.size() * sizeof(GpuExprInst));
    if (!views.empty()) std::memcpy(viewsBuf.mapped, views.data(), views.size() * sizeof(View));
    std::memset(lossBuf.mapped, 0, (size_t)n * sizeof(float));

    DescriptorWriter w(*ctx);
    w.reuse(evalBatchSet).buffer(0, defsBuf).buffer(1, instsBuf).buffer(2, opsBuf)
     .buffer(3, samplePosBuf).buffer(4, sampleRefBuf).buffer(5, viewsBuf).buffer(6, lossBuf);

    VkCommandBuffer cmd = ctx->beginSingleTime();
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    hb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    pipeEvalBatch.bind(cmd);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeEvalBatch.layout, 0, 1, &evalBatchSet, 0, nullptr);
    struct PC { int32_t candidateCount; int32_t sampleCount; float delta; float pad; } pc{n, sampleCount, delta, 0};
    vkCmdPushConstants(cmd, pipeEvalBatch.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    pipeEvalBatch.dispatch(cmd, (uint32_t)n, 1, 1);
    VkMemoryBarrier rb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    rb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb, 0, nullptr, 0, nullptr);
    ctx->endSingleTime(cmd);

    losses.resize(n);
    const float* mapped = (const float*)lossBuf.mapped;
    for (int i = 0; i < n; ++i) losses[i] = mapped[i];
    return n;
}

void PrimitiveDiscovery::evaluateValues(const Expression& expr, std::vector<float>& values) {
    std::vector<GpuPrimDef> defs(expr.defs.size());
    for (size_t i = 0; i < expr.defs.size(); ++i) defs[i] = toGpuPrimDef(expr.defs[i]);
    std::vector<GpuPrimInstance> insts(expr.insts.size());
    for (size_t i = 0; i < expr.insts.size(); ++i) insts[i] = toGpuPrimInstance(expr.insts[i]);
    std::vector<GpuExprInst> ops(expr.ops.size());
    for (size_t i = 0; i < expr.ops.size(); ++i) ops[i] = toGpuExprInst(expr.ops[i]);
    if (!defs.empty()) std::memcpy(defsBuf.mapped, defs.data(), defs.size() * sizeof(GpuPrimDef));
    if (!insts.empty()) std::memcpy(instsBuf.mapped, insts.data(), insts.size() * sizeof(GpuPrimInstance));
    if (!ops.empty()) std::memcpy(opsBuf.mapped, ops.data(), ops.size() * sizeof(GpuExprInst));

    DescriptorWriter w(*ctx);
    w.reuse(evalSamplesSet).buffer(0, defsBuf).buffer(1, instsBuf).buffer(2, opsBuf)
     .buffer(3, samplePosBuf).buffer(4, sampleOutBuf);

    VkCommandBuffer cmd = ctx->beginSingleTime();
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    hb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    pipeEvalSamples.bind(cmd);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeEvalSamples.layout, 0, 1, &evalSamplesSet, 0, nullptr);
    struct PC { int32_t opOffset, opCount, instOffset, instCount, defOffset, defCount, sampleCount, pad; };
    PC pc{0, (int32_t)ops.size(), 0, (int32_t)insts.size(), 0, (int32_t)defs.size(), sampleCount, 0};
    vkCmdPushConstants(cmd, pipeEvalSamples.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    pipeEvalSamples.dispatch(cmd, (uint32_t)((sampleCount + 63) / 64), 1, 1);
    VkMemoryBarrier rb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    rb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb, 0, nullptr, 0, nullptr);
    ctx->endSingleTime(cmd);

    values.resize(sampleCount);
    std::memcpy(values.data(), sampleOutBuf.mapped, (size_t)sampleCount * sizeof(float));
}

PrimitiveDiscoveryResult PrimitiveDiscovery::run(GpuReference& ref, const CompressionConfig& cfg, const SymmetryInfo* symmetry) {
    if (!ready) throw std::runtime_error("PrimitiveDiscovery not initialized");
    PrimitiveDiscoveryResult result;
    double tStart = nowSeconds();
    result.log.push_back("Primitive discovery started (" + cfg.preset + ")");

    // Ensure grid cache available
    if (ref.gridHostCache.size() != (size_t)ref.gridDim * ref.gridDim * ref.gridDim) ref.downloadGrid(ref.gridHostCache);
    const auto& grid = ref.gridHostCache;
    int dim = ref.gridDim;
    Vec3 gmin = ref.gridMin, gmax = ref.gridMax;
    Vec3 cell = (gmax - gmin) / (float)(dim - 1);

    auto gridPos = [&](int x, int y, int z) {
        return Vec3(gmin.x + (gmax.x - gmin.x) * (float)x / (float)(dim - 1),
                    gmin.y + (gmax.y - gmin.y) * (float)y / (float)(dim - 1),
                    gmin.z + (gmax.z - gmin.z) * (float)z / (float)(dim - 1));
    };
    auto gridAt = [&](int x, int y, int z) { return grid[((size_t)z * dim + y) * dim + x]; };

    // Optional symmetry fold in the learned domain (mirror x by default)
    bool foldX = symmetry && symmetry->enabled && symmetry->reflection && symmetry->foldApplied;
    Vec3 foldN = symmetry ? symmetry->mirrorNormal : Vec3{1,0,0};
    float foldOff = symmetry ? symmetry->mirrorOffset : 0.0f;
    auto foldPoint = [&](Vec3 p) {
        if (foldX) {
            float sd = dot(foldN, p) - foldOff;
            if (sd < 0) p = p - foldN * (2.0f * sd);
        }
        return p;
    };

    // Build fitting sample set from narrow band around reference surface
    std::vector<int> bandIndices;
    bandIndices.reserve(200000);
    const float band = 0.055f;
    for (int z = 0; z < dim; ++z)
        for (int y = 0; y < dim; ++y)
            for (int x = 0; x < dim; ++x) {
                float v = gridAt(x, y, z);
                if (std::fabs(v) <= band) bandIndices.push_back((z * dim + y) * dim + x);
            }
    if (foldX) {
        // Keep only folded half for sampling
        std::vector<int> folded;
        folded.reserve(bandIndices.size());
        for (int idx : bandIndices) {
            int x = idx % dim, y = (idx / dim) % dim, z = idx / (dim * dim);
            Vec3 p = gridPos(x, y, z);
            if (dot(foldN, p) - foldOff >= -std::max(cell.x, std::max(cell.y, cell.z)) * 0.51f) folded.push_back(idx);
        }
        bandIndices = std::move(folded);
    }
    int targetSamples = std::clamp(cfg.primitiveFitSamples, 512, 32768);
    Rng rng(12345);
    // Fisher-Yates partial shuffle for subset selection
    int take = std::min((int)bandIndices.size(), targetSamples);
    for (int i = 0; i < take; ++i) {
        int j = rng.rangeInt(i, (int)bandIndices.size() - 1);
        std::swap(bandIndices[i], bandIndices[j]);
    }
    bandIndices.resize(take);
    samples.clear();
    samples.reserve(targetSamples);
    for (int idx : bandIndices) {
        int x = idx % dim, y = (idx / dim) % dim, z = idx / (dim * dim);
        Vec3 p = foldPoint(gridPos(x, y, z));
        float r = gridAt(x, y, z);
        // ref value at p in folded domain equals grid value at mirrored source = gridAt(x,y,z) since ref symmetric
        samples.push_back({p, 1.0f, r});
    }
    if ((int)samples.size() < targetSamples) {
        for (int i = (int)samples.size(); i < targetSamples; ++i) {
            Vec3 p{rng.range(gmin.x, gmax.x), rng.range(gmin.y, gmax.y), rng.range(gmin.z, gmax.z)};
            if (foldX) p = foldPoint(p);
            samples.push_back({p, 0.35f, ref.sampleGridCPU(p)});
        }
    }
    uploadSamples();
    LOGI("Primitive discovery samples: %d (band cells: %zu)", sampleCount, bandIndices.size());

    // Inside points from reference grid for the initial volumetric fit
    std::vector<Vec3> insidePts;
    {
        int step = std::max(1, dim / 48);
        for (int z = 0; z < dim; z += step)
            for (int y = 0; y < dim; y += step)
                for (int x = 0; x < dim; ++x) {
                    if (gridAt(x, y, z) < -0.004f) {
                        Vec3 p = gridPos(x, y, z);
                        if (foldX && dot(foldN, p) - foldOff < 0) continue;
                        insidePts.push_back(p);
                    }
                }
    }
    Vec3 insideMean{0,0,0};
    Mat3 insideCov;
    std::memset(insideCov.m, 0, sizeof(insideCov.m));
    if (!insidePts.empty()) {
        for (auto& p : insidePts) insideMean += p;
        insideMean = insideMean / (float)insidePts.size();
        for (auto& p : insidePts) {
            Vec3 d = p - insideMean;
            insideCov.m[0][0] += d.x*d.x; insideCov.m[0][1] += d.x*d.y; insideCov.m[0][2] += d.x*d.z;
            insideCov.m[1][1] += d.y*d.y; insideCov.m[1][2] += d.y*d.z; insideCov.m[2][2] += d.z*d.z;
        }
        insideCov.m[1][0] = insideCov.m[0][1]; insideCov.m[2][0] = insideCov.m[0][2]; insideCov.m[2][1] = insideCov.m[1][2];
        float inv = 1.0f / (float)insidePts.size();
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) insideCov.m[i][j] *= inv;
    } else {
        insideMean = {0,0,0};
    }
    float iev[3]; Vec3 iax[3];
    jacobiEigen3(insideCov, iev, iax);
    if (dot(cross(iax[0], iax[1]), iax[2]) < 0) iax[2] = -iax[2];
    Mat3 insideR = basisFromAxes(iax[0], iax[1], iax[2]);
    float insideRadii[3] = {std::sqrt(5.0f * iev[0]), std::sqrt(5.0f * iev[1]), std::sqrt(5.0f * iev[2])};

    std::vector<PrimSpec> specs;
    float currentLoss = 1e30f;
    float initialLoss = 0.0f;
    int totalOptBudget = std::max(cfg.primitiveOptimizeIters, 0);
    int totalOptUsed = 0;
    const float huberDelta = 0.012f;

    // Initial candidate seeds (single primitive)
    {
        std::vector<PrimSpec> initSpecs;
        for (float sf : {0.88f, 1.0f, 1.12f}) {
            PrimSpec s;
            s.type = PrimType::Ellipsoid;
            s.center = insideMean;
            s.rot = Quat::fromMat3(insideR);
            for (int i = 0; i < 3; ++i) s.shape[i] = std::max(0.02f, insideRadii[i] * sf);
            initSpecs.push_back(s);
        }
        {
            PrimSpec s;
            s.type = PrimType::RoundedBox;
            s.center = insideMean;
            s.rot = Quat::fromMat3(insideR);
            for (int i = 0; i < 3; ++i) s.shape[i] = std::max(0.02f, std::sqrt(3.0f * iev[i]) * 1.05f);
            s.shape[3] = 0.03f;
            initSpecs.push_back(s);
        }
        {
            PrimSpec s;
            s.type = PrimType::Sphere;
            s.center = insideMean;
            s.shape[0] = std::max(0.03f, (insideRadii[0] + insideRadii[1] + insideRadii[2]) / 3.0f * 0.85f);
            initSpecs.push_back(s);
        }
        std::vector<Expression> exprs;
        for (auto& s : initSpecs) exprs.push_back(buildExpressionFromSpecs({s}));
        std::vector<float> losses;
        evaluateBatch(exprs, huberDelta, losses);
        result.batchEvaluations++;
        int best = 0;
        for (int i = 1; i < (int)losses.size(); ++i) if (losses[i] < losses[best]) best = i;
        specs.push_back(initSpecs[best]);
        currentLoss = losses[best];
        initialLoss = currentLoss;
        result.log.push_back(fmt("Initial primitive: %s type=%d loss=%.6f", Expression::primitiveTypeName(initSpecs[best].type), best, currentLoss));
    }

    // Helper: optimize specs with random pattern search
    auto optimizeSpecs = [&](std::vector<PrimSpec>& sp, float& loss, int iterations) {
        if (iterations <= 0 || sp.empty()) return;
        float stepScale = 1.0f;
        int B = std::clamp(cfg.primitiveBatch, 8, kMaxCand);
        Rng orng(777 + totalOptUsed * 131);
        for (int it = 0; it < iterations; ++it) {
            std::vector<std::vector<PrimSpec>> candSpecs(B);
            for (int c = 0; c < B; ++c) {
                candSpecs[c] = sp;
                // perturb one or two random specs
                int numPert = (orng.next() < 0.15f && sp.size() > 1) ? 2 : 1;
                for (int pp = 0; pp < numPert; ++pp) {
                    int si = orng.rangeInt(0, (int)candSpecs[c].size() - 1);
                    PrimSpec& s = candSpecs[c][si];
                    int nShape = shapeParamCount(s.type);
                    int param = orng.rangeInt(0, 6 + nShape + (si > 0 ? 1 : 0) - 1);
                    if (param < 3) {
                        Vec3 d{orng.range(-1,1), orng.range(-1,1), orng.range(-1,1)};
                        float r = orng.range(0.0f, 1.0f);
                        s.center += d * (r * 0.055f * stepScale);
                    } else if (param < 6) {
                        Vec3 ax{orng.range(-1,1), orng.range(-1,1), orng.range(-1,1)};
                        if (length(ax) < 1e-4f) ax = {0,1,0};
                        float ang = orng.range(-1,1) * 0.35f * stepScale;
                        s.rot = (Quat::fromAxisAngle(ax, ang) * s.rot).normalized();
                    } else if (param < 6 + nShape) {
                        int k = param - 6;
                        float mag = 0.055f * stepScale * std::max(1.0f, 0.5f / std::max(s.shape[k], 0.02f) * 0.05f);
                        s.shape[k] += orng.range(-1,1) * 0.05f * stepScale * (0.5f + std::fabs(s.shape[k]));
                        (void)mag;
                    } else {
                        // smooth k or op toggle
                        if (orng.next() < 0.8f) {
                            s.k += orng.range(-1,1) * 0.03f * stepScale;
                            if (s.k < 0.0f) s.k = 0.0f;
                        } else {
                            bool smooth = (s.chainOp == ExprOp::SmoothUnion || s.chainOp == ExprOp::SmoothSubtract);
                            bool sub = (s.chainOp == ExprOp::Subtract || s.chainOp == ExprOp::SmoothSubtract);
                            if (smooth) s.chainOp = sub ? ExprOp::Subtract : ExprOp::Union;
                            else s.chainOp = sub ? ExprOp::SmoothSubtract : ExprOp::SmoothUnion;
                            if (smooth) s.k = 0.0f;
                        }
                    }
                    clampShape(s);
                }
            }
            std::vector<Expression> exprs(B);
            for (int c = 0; c < B; ++c) exprs[c] = buildExpressionFromSpecs(candSpecs[c]);
            std::vector<float> losses;
            evaluateBatch(exprs, huberDelta, losses);
            result.batchEvaluations++;
            int best = 0;
            for (int c = 1; c < B; ++c) if (losses[c] < losses[best]) best = c;
            if (losses[best] < loss * (1.0f - 1e-6f)) {
                float improvement = (loss - losses[best]) / std::max(loss, 1e-12f);
                sp = std::move(candSpecs[best]);
                loss = losses[best];
                stepScale = std::min(2.5f, stepScale * (improvement > 0.002f ? 1.22f : 1.05f));
            } else {
                stepScale = std::max(0.02f, stepScale * 0.88f);
            }
            totalOptUsed++;
        }
    };

    auto buildCandidateList = [&](const std::vector<PrimSpec>& base, const std::vector<float>& vals) {
        std::vector<PrimSpec> cands;
        struct Seed { int idx; float err; };
        std::vector<Seed> seeds;
        for (int i = 0; i < sampleCount; ++i) {
            float e = vals[i] - samples[i].ref;
            seeds.push_back({i, e});
        }
        std::sort(seeds.begin(), seeds.end(), [](const Seed& a, const Seed& b) { return std::fabs(a.err) > std::fabs(b.err); });
        std::vector<int> chosenSeeds;
        int posCount = 0, negCount = 0;
        for (auto& s : seeds) {
            if (std::fabs(s.err) < 0.006f) break;
            if (std::fabs(samples[s.idx].ref) > 0.03f) continue;
            bool farEnough = true;
            for (int cs : chosenSeeds) if (length(samples[cs].pos - samples[s.idx].pos) < 0.13f) { farEnough = false; break; }
            if (!farEnough) continue;
            if (s.err > 0 && posCount >= 2) continue;
            if (s.err < 0 && negCount >= 2) continue;
            chosenSeeds.push_back(s.idx);
            if (s.err > 0) posCount++; else negCount++;
            if (chosenSeeds.size() >= 4) break;
        }
        if (chosenSeeds.empty()) return cands;
        const int maxCands = std::min(kMaxCand - 1, 56);
        for (int seedIdx : chosenSeeds) {
            if ((int)cands.size() >= maxCands) break;
            float seedErr = vals[seedIdx] - samples[seedIdx].ref;
            bool positive = seedErr > 0.0f; // missing geometry -> union
            Vec3 seedPos = samples[seedIdx].pos;
            // adaptive radius cluster
            std::vector<std::pair<float, int>> dists;
            dists.reserve(sampleCount);
            for (int i = 0; i < sampleCount; ++i) {
                float d = length(samples[i].pos - seedPos);
                if (d < 0.45f) dists.push_back({d, i});
            }
            std::sort(dists.begin(), dists.end());
            int want = std::min((int)dists.size(), 220);
            std::vector<int> cluster;
            cluster.reserve(want);
            for (int i = 0; i < want; ++i) cluster.push_back(dists[i].second);
            if ((int)cluster.size() < 12) continue;
            PcaResult pca = computePca(samples, cluster, seedPos);
            Mat3 R = basisFromAxes(pca.axes[0], pca.axes[1], pca.axes[2]);
            Quat q = Quat::fromMat3(R);
            float r0 = std::sqrt(5.0f * pca.evals[0]);
            float r1 = std::sqrt(5.0f * pca.evals[1]);
            float r2 = std::sqrt(5.0f * pca.evals[2]);
            float rmax = std::max(r0, std::max(r1, r2));
            auto addCandidate = [&](PrimSpec s) {
                if ((int)cands.size() >= maxCands) return;
                s.chainOp = positive ? ExprOp::Union : ExprOp::Subtract;
                s.k = 0.0f;
                clampShape(s);
                cands.push_back(s);
                if (cfg.smoothUnion && (int)cands.size() < maxCands) {
                    PrimSpec sm = s;
                    sm.chainOp = positive ? ExprOp::SmoothUnion : ExprOp::SmoothSubtract;
                    sm.k = std::max(0.008f, std::min(0.05f, 0.15f * rmax));
                    cands.push_back(sm);
                }
            };
            // Ellipsoid variants
            {
                PrimSpec s; s.type = PrimType::Ellipsoid; s.center = pca.mean; s.rot = q;
                s.shape[0] = r0; s.shape[1] = r1; s.shape[2] = r2;
                addCandidate(s);
                PrimSpec s2 = s;
                float minR = 0.38f * rmax;
                for (int i = 0; i < 3; ++i) s2.shape[i] = std::max(s2.shape[i], minR);
                addCandidate(s2);
            }
            // Capsule along principal axis
            {
                Vec3 axis = pca.axes[0];
                float pmin = 1e9f, pmax = -1e9f;
                for (int i : cluster) {
                    float t = dot(samples[i].pos - pca.mean, axis);
                    pmin = std::min(pmin, t); pmax = std::max(pmax, t);
                }
                float halfLen = std::max(0.005f, 0.5f * (pmax - pmin) * 0.55f);
                float rad = std::max(0.02f, 1.55f * std::sqrt(pca.evals[1] + pca.evals[2]));
                PrimSpec s; s.type = PrimType::Capsule;
                s.center = pca.mean;
                Vec3 xAxis = pca.axes[1];
                Vec3 yAxis = axis;
                Vec3 zAxis = normalize(cross(xAxis, yAxis));
                xAxis = normalize(cross(yAxis, zAxis));
                s.rot = Quat::fromMat3(basisFromAxes(xAxis, yAxis, zAxis));
                s.shape[0] = halfLen; s.shape[1] = rad;
                addCandidate(s);
            }
            // Sphere
            {
                PrimSpec s; s.type = PrimType::Sphere; s.center = pca.mean;
                s.shape[0] = std::max(0.025f, 1.15f * std::sqrt(pca.evals[0] + pca.evals[1] + pca.evals[2]));
                addCandidate(s);
            }
            // Rounded box
            {
                PrimSpec s; s.type = PrimType::RoundedBox; s.center = pca.mean; s.rot = q;
                for (int i = 0; i < 3; ++i) s.shape[i] = std::max(0.02f, std::sqrt(3.0f * pca.evals[i]) * 1.05f);
                s.shape[3] = 0.025f;
                addCandidate(s);
            }
            // Cylinder along principal axis
            {
                Vec3 axis = pca.axes[0];
                float pmin = 1e9f, pmax = -1e9f;
                for (int i : cluster) {
                    float t = dot(samples[i].pos - pca.mean, axis);
                    pmin = std::min(pmin, t); pmax = std::max(pmax, t);
                }
                PrimSpec s; s.type = PrimType::Cylinder;
                s.center = pca.mean;
                Vec3 xAxis = pca.axes[1], yAxis = axis, zAxis = normalize(cross(xAxis, yAxis));
                xAxis = normalize(cross(yAxis, zAxis));
                s.rot = Quat::fromMat3(basisFromAxes(xAxis, yAxis, zAxis));
                s.shape[0] = std::max(0.008f, 0.5f * (pmax - pmin) * 0.7f);
                s.shape[1] = std::max(0.02f, 1.35f * std::sqrt(pca.evals[1] + pca.evals[2]));
                addCandidate(s);
            }
        }
        return cands;
    };

    // Greedy primitive addition
    int maxPrims = std::max(1, std::min(cfg.maxPrimitives, kMaxInstances));
    while ((int)specs.size() < maxPrims) {
        std::vector<float> vals;
        evaluateValues(buildExpressionFromSpecs(specs), vals);
        auto candSpecs = buildCandidateList(specs, vals);
        if (candSpecs.empty()) break;
        std::vector<Expression> candExprs;
        candExprs.reserve(candSpecs.size());
        for (auto& cs : candSpecs) {
            auto trial = specs;
            trial.push_back(cs);
            candExprs.push_back(buildExpressionFromSpecs(trial));
        }
        std::vector<float> losses;
        evaluateBatch(candExprs, huberDelta, losses);
        result.batchEvaluations++;
        int best = 0;
        for (int i = 1; i < (int)losses.size(); ++i) if (losses[i] < losses[best]) best = i;
        // Objective: accept only meaningful improvement, accounting for memory/eval cost weight
        float relImp = (currentLoss - losses[best]) / std::max(currentLoss, 1e-12f);
        Expression prevExpr = buildExpressionFromSpecs(specs);
        Expression nextExpr = buildExpressionFromSpecs([&]() { auto t = specs; t.push_back(candSpecs[best]); return t; }());
        auto objCost = [&](const Expression& e) {
            float evalCost = e.estimatedEvalCost();
            float memKB = (e.ops.size() * 16 + e.insts.size() * 76 + e.defs.size() * 40) / 1024.0f;
            return cfg.weights.evaluation * evalCost * 1e-6f + cfg.weights.memory * memKB * 1e-7f;
        };
        float objBefore = cfg.weights.geometry * currentLoss + objCost(prevExpr);
        float objAfter = cfg.weights.geometry * losses[best] + objCost(nextExpr);
        if (objAfter >= objBefore * 0.9998f || relImp < 0.001f) {
            result.log.push_back(fmt("Greedy stop at %zu primitives: best rel improvement %.4f%%",
                                     specs.size(), relImp * 100.0f));
            break;
        }
        specs.push_back(candSpecs[best]);
        currentLoss = losses[best];
        result.greedyAccepted++;
        // Optimize new state using shared budget
        int remainingSlots = std::max(1, maxPrims - (int)specs.size() + 1);
        int budgetLeft = totalOptBudget - totalOptUsed;
        int iters = 0;
        if (budgetLeft > 0) {
            iters = std::max(1, budgetLeft / remainingSlots);
            iters = std::min(iters, std::max(1, budgetLeft / 2));
        }
        if (iters > 0) optimizeSpecs(specs, currentLoss, iters);
        result.log.push_back(fmt("Added primitive %zu (%s, op=%s): loss=%.6f", specs.size(),
                                 Expression::primitiveTypeName(specs.back().type),
                                 Expression::opName(specs.back().chainOp), currentLoss));
    }

    // Use remaining optimization budget
    if (totalOptUsed < totalOptBudget) {
        optimizeSpecs(specs, currentLoss, totalOptBudget - totalOptUsed);
        result.log.push_back(fmt("Joint refinement complete (%d iters): loss=%.6f", totalOptUsed, currentLoss));
    }

    // Pruning pass: remove primitives whose removal barely increases loss
    bool removedAny = true;
    int prunePasses = 0;
    while (removedAny && specs.size() > 1 && prunePasses < 2) {
        removedAny = false;
        prunePasses++;
        int nP = (int)specs.size();
        std::vector<std::vector<PrimSpec>> trials(nP);
        std::vector<Expression> exprs;
        for (int i = 0; i < nP; ++i) {
            for (int j = 0; j < nP; ++j) if (j != i) trials[i].push_back(specs[j]);
            exprs.push_back(buildExpressionFromSpecs(trials[i]));
        }
        std::vector<float> losses;
        evaluateBatch(exprs, huberDelta, losses);
        result.batchEvaluations++;
        int best = 0;
        for (int i = 1; i < nP; ++i) if (losses[i] < losses[best]) best = i;
        float relLoss = (losses[best] - currentLoss) / std::max(currentLoss, 1e-12f);
        Expression keepExpr = buildExpressionFromSpecs(specs);
        Expression dropExpr = buildExpressionFromSpecs(trials[best]);
        auto objCost = [&](const Expression& e) {
            float evalCost = e.estimatedEvalCost();
            float memKB = (e.ops.size() * 16 + e.insts.size() * 76 + e.defs.size() * 40) / 1024.0f;
            return cfg.weights.evaluation * evalCost * 1e-6f + cfg.weights.memory * memKB * 1e-7f;
        };
        float objKeep = cfg.weights.geometry * currentLoss + objCost(keepExpr);
        float objDrop = cfg.weights.geometry * losses[best] + objCost(dropExpr);
        if (relLoss < 0.035f && objDrop <= objKeep * 1.0005f) {
            specs = std::move(trials[best]);
            currentLoss = losses[best];
            result.pruned++;
            removedAny = true;
            result.log.push_back(fmt("Pruned primitive; %zu remain, loss=%.6f (rel %.2f%%)", specs.size(), currentLoss, relLoss * 100.0f));
        }
    }

    Expression finalExpr = buildExpressionFromSpecs(specs);
    finalExpr.dedupe();
    result.expr = finalExpr;
    result.initialLoss = initialLoss;
    result.finalLoss = currentLoss;
    result.timeSec = nowSeconds() - tStart;
    result.log.push_back(fmt("Primitive discovery done: %d primitives, %d defs, %d ops, loss %.6f -> %.6f, %d GPU batches, %.2fs",
                             result.expr.primitiveCount(), (int)result.expr.defs.size(), (int)result.expr.ops.size(),
                             initialLoss, currentLoss, result.batchEvaluations, result.timeSec));
    for (auto& l : result.log) LOGI("  [prim] %s", l.c_str());
    return result;
}

} // namespace sdfc
