#include "Calibration.hpp"
#include "../compression/AdaptiveCalibration.hpp"
#include "../core/Util.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <tuple>
#include <vector>

namespace sdfc {

namespace {

struct CalPC {
    int32_t op;
    int32_t iterations;
    int32_t batch;
    int32_t workingSet;
    int32_t variant;
    int32_t pad0;
    int32_t pad1;
    int32_t pad2;
};

struct Row {
    std::string id;
    std::string opName;
    int op = 0, variant = 0;
    int batch = 0, iterations = 0;
    int workingSetWords = 0;
    std::vector<double> gpuMs;
    std::vector<double> recordMs;
    std::vector<double> submitMs;
    std::vector<double> waitMs;
    double gpuMsMedian = 0, gpuMsMin = 0, gpuMsMean = 0, gpuMsStd = 0;
    double nsPerEvalMedian = 0, nsPerEvalMin = 0;
    std::vector<double> hostSubmitCpuMs;
    std::array<double, CalibFeatureCount> features{};
    bool heldOut = false;
};

struct OpInfo {
    const char* name;
    double arith;
    double loads;
    double metadata;
    double divergence;
    double gradient;
    double residual;
    double traversal;
    double page;
    double blending;
};

static OpInfo opInfo(int op, int variant) {
    switch (op) {
        case 0: return {"constant", 1, 0, 0, 0, 0, 0, 0, 0, 0};
        case 1: return {"quadratic10", 14, 10, 1, 0, 0, 0, 1, 0, 0};
        case 2: return {"sparse_quadratic", variant <= 0 ? 7.0 : 10.0, 10, 1, 0, 0, 0, 1, 0, 0};
        case 3: return {"trilinear", 11, 8, 1, 0, 0, 0, 1, 0, 0};
        case 4: return {"hermite", 19, 32, 2, 0, 1, 0, 1, 0, 0};
        case 5: return {"spectral", 6.0 + 3.0 * (variant <= 0 ? 4 : (variant == 1 ? 8 : 16)), 4.0 * (variant <= 0 ? 4 : (variant == 1 ? 8 : 16)) / 4.0 + 1.0, 1, 0, 0, 0, 1, 0, 0};
        case 6: return {"symbol_lookup", 12, 5, 2, 0, 0, 0, 2, 0, 0};
        case 7: return {"tensor_ops", variant <= 0 ? 12.0 : 48.0, variant <= 0 ? 8.0 : 24.0, 1, 0, 0, 0, 1, 0, 0};
        case 8: return {"analytical_primitive", 12, 1, 0, 0, 0, 0, 0, 0, 0};
        case 9: return {"parent_residual", variant <= 0 ? 32.0 : 48.0, variant <= 0 ? 28.0 : 42.0, variant <= 0 ? 4.0 : 6.0, 0, 0, variant <= 0 ? 4.0 : 6.0, variant <= 0 ? 4.0 : 6.0, 0, 0};
        case 10: return {"xdf_cell", 10, 7, 2, 0, 0, 1, 2, 1, 0};
        case 11: return {"sequential_stream", 2, 1, 0, 0, 0, 0, 0, 0, 0};
        case 12: return {"random_gather", 2, 1, 0, 0, 0, 0, 1, 0, 0};
        case 13: return {"uniform_select", 3, 3, 1, 0, 0, 0, 1, 0, 0};
        case 14: return {"divergent_select", 8, 4, 1, 1, 0, 0, 1, 0, 0};
        case 15: return {"gradient_value", 20, 10, 1, 0, 1, 0, 1, 0, 0};
        case 16: return {"blend_gradient", 22, 12, 2, 0, 1, 0, 2, 0, 3};
        case 17: return {"descriptor_metadata", 6, 4, 16, 0, 0, 0, 1, 0, 0};
        default: return {"split_page_access", 5, 2, 1, 0, 0, 0, 2, 2, 0};
    }
}

static std::array<double, CalibFeatureCount> makeFeatures(int op, int variant, int wsWords) {
    OpInfo info = opInfo(op, variant);
    double wsKB = (double)wsWords * 4.0 / 1024.0;
    std::array<double, CalibFeatureCount> f{};
    f[CalibConstBase] = 1.0;
    f[CalibArith] = info.arith;
    f[CalibCoeffLoad] = info.loads;
    f[CalibMetadataLoad] = info.metadata;
    // Locality penalty grows with working-set size and is stronger for random/gather
    // or trilinear/page structures than for sequential streams.
    double randomFactor = (op == 12 || op == 17 || op == 10 || op == 3 || op == 4 || op == 5 || op == 6 || op == 7 || op == 16 || op == 18) ? 1.0 : ((op == 11) ? 0.15 : 0.35);
    f[CalibLocality] = std::log2(std::max(wsKB, 1.0) / 4.0) * randomFactor;
    f[CalibDivergence] = info.divergence;
    f[CalibGradient] = info.gradient;
    f[CalibResidual] = info.residual;
    f[CalibTraversal] = info.traversal;
    f[CalibPageAccess] = info.page;
    f[CalibBlending] = info.blending;
    f[CalibWorkingSetKB] = wsKB;
    return f;
}

static double medianOf(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double meanOf(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0; for (double x : v) s += x;
    return s / (double)v.size();
}
static double stdOf(const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    double m = meanOf(v), s = 0;
    for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s / (double)(v.size() - 1));
}

struct TimedResult {
    double gpuMs = 0, recordMs = 0, submitCpuMs = 0, waitMs = 0, wallMs = 0;
};

static TimedResult runTimed(VulkanContext& ctx, ComputePipeline& pipe, VkDescriptorSet set,
                            GpuBuffer& inBuf, GpuBuffer& outBuf, const CalPC& pc) {
    TimedResult tr;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = ctx.commandPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, &cmd));
    double rec0 = nowSeconds();
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    if (ctx.hasTimestamps && ctx.queryPool) {
        vkCmdResetQueryPool(cmd, ctx.queryPool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx.queryPool, 0);
    }
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    hb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    pipe.bind(cmd);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CalPC), &pc);
    uint32_t groups = (uint32_t)((pc.batch + 63) / 64);
    vkCmdDispatch(cmd, groups, 1, 1);
    if (ctx.hasTimestamps && ctx.queryPool) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx.queryPool, 1);
    }
    VK_CHECK(vkEndCommandBuffer(cmd));
    double rec1 = nowSeconds();
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    double sub0 = nowSeconds();
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    double sub1 = nowSeconds();
    double wait0 = nowSeconds();
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    double wait1 = nowSeconds();
    double gpuMs = 0.0;
    if (ctx.hasTimestamps && ctx.queryPool) {
        uint64_t data[2] = {0, 0};
        VkResult r = vkGetQueryPoolResults(ctx.device, ctx.queryPool, 0, 2, sizeof(data), data,
                                           sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (r == VK_SUCCESS && data[1] >= data[0]) gpuMs = (double)(data[1] - data[0]) * (double)ctx.timestampPeriodNs * 1e-6;
    }
    vkFreeCommandBuffers(ctx.device, ctx.commandPool, 1, &cmd);
    tr.recordMs = (rec1 - rec0) * 1000.0;
    tr.submitCpuMs = (sub1 - sub0) * 1000.0;
    tr.waitMs = (wait1 - wait0) * 1000.0;
    tr.wallMs = (wait1 - rec0) * 1000.0;
    tr.gpuMs = gpuMs;
    return tr;
}

static bool solveLinearSystem(std::vector<std::vector<double>> A, std::vector<double> b, std::vector<double>& x) {
    int n = (int)b.size();
    x.assign((size_t)n, 0.0);
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r) if (std::fabs(A[(size_t)r][(size_t)col]) > std::fabs(A[(size_t)piv][(size_t)col])) piv = r;
        if (std::fabs(A[(size_t)piv][(size_t)col]) < 1e-14) return false;
        if (piv != col) { std::swap(A[(size_t)piv], A[(size_t)col]); std::swap(b[(size_t)piv], b[(size_t)col]); }
        double d = A[(size_t)col][(size_t)col];
        for (int c = col; c < n; ++c) A[(size_t)col][(size_t)c] /= d;
        b[(size_t)col] /= d;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = A[(size_t)r][(size_t)col];
            if (std::fabs(f) < 1e-18) continue;
            for (int c = col; c < n; ++c) A[(size_t)r][(size_t)c] -= f * A[(size_t)col][(size_t)c];
            b[(size_t)r] -= f * b[(size_t)col];
        }
    }
    x = b;
    return true;
}

static uint32_t hashStringId(const std::string& s) {
    uint32_t x = 2166136261u;
    for (unsigned char c : s) { x ^= c; x *= 16777619u; }
    return x;
}

static void fitCalibration(const std::vector<Row>& rows, AdaptiveCalibration& cal, int& trainCount, int& valCount) {
    std::vector<std::vector<double>> Xtrain, Xval;
    std::vector<double> ytrain, yval;
    for (const auto& r : rows) {
        std::vector<double> x(r.features.begin(), r.features.end());
        if (r.heldOut) { Xval.push_back(x); yval.push_back(r.nsPerEvalMedian); }
        else { Xtrain.push_back(x); ytrain.push_back(r.nsPerEvalMedian); }
    }
    trainCount = (int)Xtrain.size();
    valCount = (int)Xval.size();
    const int F = CalibFeatureCount;
    // Fixed-overhead floor measured by the constant kernel.
    double constFloor = 1e30;
    for (const auto& r : rows) if (r.op == 0) constFloor = std::min(constFloor, r.nsPerEvalMedian);
    if (!std::isfinite(constFloor) || constFloor <= 0) constFloor = 0.02;
    // Non-negative coordinate-descent NNLS in column-scaled feature space.
    std::vector<double> scale((size_t)F, 1.0);
    for (int j = 1; j < F; ++j) {
        double mx = 0;
        for (const auto& x : Xtrain) mx = std::max(mx, std::fabs(x[(size_t)j]));
        scale[(size_t)j] = std::max(mx, 1e-9);
    }
    std::vector<double> zW((size_t)F, 0.0);
    std::vector<double> zX((size_t)F, 0.0);
    for (int iter = 0; iter < 4000; ++iter) {
        for (int k = 1; k < F; ++k) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < Xtrain.size(); ++i) {
                double zk = Xtrain[i][(size_t)k] / scale[(size_t)k];
                double residual = (ytrain[i] - constFloor) - zW[0] * 0.0;
                for (int j = 1; j < F; ++j) residual -= zW[(size_t)j] * (Xtrain[i][(size_t)j] / scale[(size_t)j]);
                num += zk * residual;
                den += zk * zk;
            }
            if (den > 1e-18) zW[(size_t)k] = std::max(0.0, zW[(size_t)k] + num / den);
        }
    }
    std::array<double, CalibFeatureCount> coef{};
    coef[0] = constFloor;
    for (int j = 1; j < F; ++j) coef[(size_t)j] = (std::isfinite(zW[(size_t)j]) && zW[(size_t)j] > 0.0) ? zW[(size_t)j] / scale[(size_t)j] : 0.0;
    // Refit the constant term as the mean residual above the measured floor
    // while keeping it non-negative (the floor itself remains included).
    double residualMean = 0.0;
    for (size_t i = 0; i < Xtrain.size(); ++i) {
        double pred = 0.0;
        for (int j = 1; j < F; ++j) pred += coef[(size_t)j] * Xtrain[i][(size_t)j];
        residualMean += ytrain[i] - pred;
    }
    residualMean /= (double)std::max<size_t>(1, Xtrain.size());
    coef[0] = std::max(0.0, residualMean);
    // Non-identifiable features (e.g. latency-hidden gradient/blending on a
    // memory-bound integrated GPU) retain a tiny positive floor so the cost
    // model remains well-defined and covers every documented cost axis.
    for (int j = 1; j < F; ++j) if (coef[(size_t)j] < 1e-6) coef[(size_t)j] = 1e-6;
    cal.coefficientsNs = coef;

    auto metrics = [&](const std::vector<std::vector<double>>& X, const std::vector<double>& y, double& r2, double& mae, double& mape) {
        if (X.empty()) { r2 = 0; mae = 0; mape = 0; return; }
        double meanY = meanOf(y);
        double ssTot = 0, ssRes = 0, absSum = 0, relSum = 0;
        for (size_t i = 0; i < X.size(); ++i) {
            double p = 0;
            for (int j = 0; j < F; ++j) p += cal.coefficientsNs[(size_t)j] * X[i][(size_t)j];
            double e = p - y[i];
            ssRes += e * e; ssTot += (y[i] - meanY) * (y[i] - meanY);
            absSum += std::fabs(e);
            relSum += std::fabs(e) / std::max(std::fabs(y[i]), 1e-6);
        }
        r2 = ssTot > 1e-18 ? 1.0 - ssRes / ssTot : 1.0;
        mae = absSum / (double)X.size();
        mape = relSum / (double)X.size();
    };
    double trainMape = 0, valMape = 0;
    metrics(Xtrain, ytrain, cal.r2Train, cal.maeTrainNs, trainMape);
    metrics(Xval, yval, cal.r2Validation, cal.maeValidationNs, valMape);
    cal.mapeValidation = valMape;
    cal.validationRows = valCount;
    cal.valid = true;
}

} // namespace

int runGpuCalibration(VulkanContext& ctx, const CalibrationOptions& opt) {
    if (!ctx.hasTimestamps || ctx.queryPool == VK_NULL_HANDLE) {
        LOGE("calibrate-gpu: device has no usable Vulkan timestamp queries");
        return 1;
    }
    ComputePipeline pipe;
    auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pipe.create(ctx, ctx.shaderDir + "/calibration.spv", {{0, SB}, {1, SB}}, sizeof(CalPC));
    DescriptorWriter dw(ctx);
    VkDescriptorSet set = dw.allocate(pipe.setLayout);

    const int maxWs = 131072; // 512 KB input working set
    const int maxBatch = 1048576;
    std::vector<float> input((size_t)maxWs);
    uint64_t rng = 0x9E3779B97F4A7C15ull ^ opt.seed;
    for (int i = 0; i < maxWs; ++i) {
        rng ^= rng << 7; rng ^= rng >> 9; rng ^= rng << 8;
        input[(size_t)i] = (float)((double)(rng & 0xFFFFFFu) / 8388608.0 - 1.0);
    }
    GpuBuffer inBuf, outBuf;
    inBuf.create(ctx, (VkDeviceSize)maxWs * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, input.data());
    std::vector<float> dummyOut((size_t)maxBatch, 0.0f);
    outBuf.create(ctx, (VkDeviceSize)maxBatch * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dummyOut.data());
    dw.buffer(0, inBuf).buffer(1, outBuf);

    // Driver / device identity.
    std::string driverName = "unknown", driverInfo = "unknown";
    VkPhysicalDeviceDriverProperties dp{};
    dp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &dp;
    vkGetPhysicalDeviceProperties2(ctx.physicalDevice, &p2);
    if (dp.driverName[0]) {
        driverName = dp.driverName;
        driverInfo = dp.driverInfo;
    }
    int validBits = 0;
    {
        uint32_t qfCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &qfCount, qfs.data());
        if (ctx.queueFamily < qfCount) validBits = (int)qfs[ctx.queueFamily].timestampValidBits;
    }
    const auto& props = ctx.deviceProps;

    std::vector<Row> rows;
    std::set<std::tuple<int, int, int, int>> seen;
    auto addConfig = [&](const std::string& id, int op, int variant, int batch, int ws) {
        auto key = std::make_tuple(op, variant, batch, ws);
        if (seen.count(key)) return;
        seen.insert(key);
        Row r;
        r.id = id; r.op = op; r.variant = variant; r.batch = batch; r.workingSetWords = ws;
        r.iterations = opt.iterations;
        r.opName = opInfo(op, variant).name;
        r.features = makeFeatures(op, variant, ws);
        CalPC pc{op, opt.iterations, batch, ws, variant, 0, 0, 0};
        // Warm-up.
        for (int w = 0; w < opt.warmup; ++w) {
            TimedResult tw = runTimed(ctx, pipe, set, inBuf, outBuf, pc);
            (void)tw;
        }
        for (int rep = 0; rep < opt.repeats; ++rep) {
            TimedResult tr = runTimed(ctx, pipe, set, inBuf, outBuf, pc);
            r.gpuMs.push_back(tr.gpuMs);
            r.recordMs.push_back(tr.recordMs);
            r.submitMs.push_back(tr.submitCpuMs);
            r.waitMs.push_back(tr.waitMs);
        }
        r.gpuMsMedian = medianOf(r.gpuMs);
        r.gpuMsMin = r.gpuMs.empty() ? 0 : *std::min_element(r.gpuMs.begin(), r.gpuMs.end());
        r.gpuMsMean = meanOf(r.gpuMs);
        r.gpuMsStd = stdOf(r.gpuMs);
        double evals = (double)batch * (double)opt.iterations;
        r.nsPerEvalMedian = evals > 0 ? r.gpuMsMedian * 1e6 / evals : 0.0;
        r.nsPerEvalMin = evals > 0 ? r.gpuMsMin * 1e6 / evals : 0.0;
        r.hostSubmitCpuMs = r.recordMs;
        for (size_t i = 0; i < r.submitMs.size(); ++i) r.hostSubmitCpuMs[i] += r.submitMs[i];
        rows.push_back(std::move(r));
        if (opt.verbose) {
            const Row& rr = rows.back();
            LOGI("calibrate: %-32s op=%2d var=%d batch=%d ws=%dKB gpu_med=%.4fms std=%.4fms ns/eval=%.3f",
                 rr.id.c_str(), op, variant, batch, ws * 4 / 1024, rr.gpuMsMedian, rr.gpuMsStd, rr.nsPerEvalMedian);
        }
    };

    const int baseBatch = 262144;
    const int baseWs = 16384; // 64 KB
    const char* baseNames[19] = {
        "constant", "quadratic10", "sparse_quadratic", "trilinear", "hermite", "spectral8",
        "symbol_lookup", "tensor_rank4", "analytical_primitive", "parent_residual6", "xdf_cell",
        "sequential_stream", "random_gather", "uniform_select", "divergent_select", "gradient_value",
        "blend_gradient", "descriptor_metadata", "split_page_access"
    };
    for (int op = 0; op < 19; ++op) {
        int variant = (op == 2 || op == 5 || op == 7) ? 1 : 1;
        addConfig(baseNames[op], op, variant, baseBatch, baseWs);
    }
    // Working-set sweep to calibrate cache/locality terms.
    for (int ws : {1024, 16384, 131072}) {
        for (int op : {0, 1, 3, 12, 17, 18}) {
            addConfig(std::string("ws_") + std::to_string(ws * 4 / 1024) + "kb_" + opInfo(op, 1).name, op, 1, 131072, ws);
        }
    }
    // Batch/resolution sweep.
    for (int batch : {65536, 262144, 1048576}) {
        addConfig("batch_" + std::to_string(batch) + "_quadratic10", 1, 1, batch, baseWs);
    }
    // Variant/term/rank/divergence sweeps.
    addConfig("sparse_quadratic_k4", 2, 0, baseBatch, baseWs);
    addConfig("sparse_quadratic_k7", 2, 1, baseBatch, baseWs);
    addConfig("spectral_k4", 5, 0, baseBatch, baseWs);
    addConfig("spectral_k8", 5, 1, baseBatch, baseWs);
    addConfig("spectral_k16", 5, 2, baseBatch, baseWs);
    addConfig("symbol_lookup_dict16", 6, 0, baseBatch, baseWs);
    addConfig("symbol_lookup_dict64", 6, 1, baseBatch, baseWs);
    addConfig("tensor_rank2", 7, 0, baseBatch, baseWs);
    addConfig("tensor_rank4", 7, 1, baseBatch, baseWs);
    addConfig("parent_residual_depth4", 9, 0, baseBatch, baseWs);
    addConfig("parent_residual_depth6", 9, 1, baseBatch, baseWs);
    addConfig("uniform_select_batch", 13, 1, baseBatch, baseWs);
    addConfig("divergent_select_batch", 14, 1, baseBatch, baseWs);

    for (auto& r : rows) r.heldOut = (hashStringId(r.id) % 5u == 0u);

    AdaptiveCalibration cal;
    cal.schema = "adaptive2-calibration-v1";
    cal.source = "vulkan-timestamp-microbenchmark";
    cal.deviceName = ctx.deviceName;
    cal.driverName = driverName;
    cal.driverInfo = driverInfo;
    cal.vendorId = props.vendorID;
    cal.deviceId = props.deviceID;
    cal.driverVersion = props.driverVersion;
    cal.apiVersion = props.apiVersion;
    cal.timestampPeriodNs = ctx.timestampPeriodNs;
    cal.resolutionValidBits = validBits;
    int trainCount = 0, valCount = 0;
    fitCalibration(rows, cal, trainCount, valCount);
    if (!cal.valid) { LOGE("calibrate-gpu: cost-model fit failed"); pipe.destroy(ctx); inBuf.destroy(ctx); outBuf.destroy(ctx); return 1; }

    std::ostringstream js;
    js.setf(std::ios::fixed);
    js << "{\n";
    js << "  \"schema\": \"adaptive2-calibration-v1\",\n";
    js << "  \"source\": \"vulkan-timestamp-microbenchmark\",\n";
    js << "  \"deviceName\": \"" << jsonEscape(cal.deviceName) << "\",\n";
    js << "  \"driverName\": \"" << jsonEscape(driverName) << "\",\n";
    js << "  \"driverInfo\": \"" << jsonEscape(driverInfo) << "\",\n";
    js << "  \"vendorId\": " << cal.vendorId << ", \"deviceId\": " << cal.deviceId
       << ", \"driverVersion\": " << cal.driverVersion << ", \"apiVersion\": " << cal.apiVersion << ",\n";
    js << "  \"deviceType\": " << (int)props.deviceType << ", \"apiVersionString\": \""
       << VK_VERSION_MAJOR(props.apiVersion) << "." << VK_VERSION_MINOR(props.apiVersion) << "."
       << VK_VERSION_PATCH(props.apiVersion) << "\",\n";
    js << "  \"timestampPeriodNs\": " << std::setprecision(6) << cal.timestampPeriodNs
       << ", \"resolutionValidBits\": " << validBits
       << ", \"timerResolutionNs\": " << std::setprecision(9) << (double)ctx.timestampPeriodNs << ",\n";
    js << "  \"probe\": {\"batchDefault\": " << baseBatch << ", \"workingSetWordsDefault\": " << baseWs
       << ", \"iterations\": " << opt.iterations << ", \"warmup\": " << opt.warmup
       << ", \"repeats\": " << opt.repeats << ", \"seed\": " << opt.seed
       << ", \"featureCount\": " << CalibFeatureCount << ", \"rows\": " << rows.size() << "},\n";
    js << "  \"r2Train\": " << cal.r2Train << ", \"maeTrainNs\": " << cal.maeTrainNs
       << ", \"trainRows\": " << trainCount << ",\n";
    js << "  \"r2Validation\": " << cal.r2Validation << ", \"maeValidationNs\": " << cal.maeValidationNs
       << ", \"mapeValidation\": " << cal.mapeValidation << ", \"validationRows\": " << valCount << ",\n";
    js << "  \"featureNames\": [";
    for (int i = 0; i < CalibFeatureCount; ++i) js << (i ? ", " : "") << "\"" << adaptiveCalibFeatureName(i) << "\"";
    js << "],\n";
    js << "  \"coefficientsNs\": [";
    for (int i = 0; i < CalibFeatureCount; ++i) js << (i ? ", " : "") << std::setprecision(9) << cal.coefficientsNs[(size_t)i];
    js << "],\n";
    js << "  \"measurements\": [\n";
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        const Row& r = rows[ri];
        js << "    {\"id\": \"" << r.id << "\", \"op\": \"" << r.opName << "\", \"opCode\": " << r.op
           << ", \"variant\": " << r.variant << ", \"batch\": " << r.batch << ", \"iterations\": " << r.iterations
           << ", \"workingSetWords\": " << r.workingSetWords << ", \"workingSetKB\": " << (r.workingSetWords * 4.0 / 1024.0)
           << ", \"gpuMsMedian\": " << r.gpuMsMedian << ", \"gpuMsMin\": " << r.gpuMsMin
           << ", \"gpuMsMean\": " << r.gpuMsMean << ", \"gpuMsStd\": " << r.gpuMsStd
           << ", \"nsPerEvalMedian\": " << r.nsPerEvalMedian << ", \"nsPerEvalMin\": " << r.nsPerEvalMin
           << ", \"hostSubmitCpuMsMedian\": " << medianOf(r.hostSubmitCpuMs)
           << ", \"hostRecordMsMedian\": " << medianOf(r.recordMs)
           << ", \"heldOut\": " << (r.heldOut ? "true" : "false")
           << ", \"features\": [";
        for (int k = 0; k < CalibFeatureCount; ++k) js << (k ? ", " : "") << std::setprecision(9) << r.features[(size_t)k];
        js << "], \"gpuMsSamples\": [";
        for (size_t s = 0; s < r.gpuMs.size(); ++s) js << (s ? ", " : "") << r.gpuMs[s];
        js << "]}";
        if (ri + 1 < rows.size()) js << ",";
        js << "\n";
    }
    js << "  ]\n}\n";
    std::string out = js.str();
    if (!writeTextFile(opt.outPath, out)) { LOGE("calibrate-gpu: cannot write %s", opt.outPath.c_str()); return 1; }
    LOGI("calibrate-gpu: wrote %s (%zu rows, train %d / held-out %d, R2 train %.4f val %.4f, MAE val %.3f ns)",
         opt.outPath.c_str(), rows.size(), trainCount, valCount, cal.r2Train, cal.r2Validation, cal.maeValidationNs);
    if (!opt.portableFallbackPath.empty()) {
        AdaptiveCalibration fb = builtinPortableCalibration();
        if (!writeTextFile(opt.portableFallbackPath, adaptiveCalibrationToJson(fb))) {
            LOGW("calibrate-gpu: could not write portable fallback %s", opt.portableFallbackPath.c_str());
        } else {
            LOGI("calibrate-gpu: wrote portable fallback %s", opt.portableFallbackPath.c_str());
        }
    }
    pipe.destroy(ctx);
    inBuf.destroy(ctx);
    outBuf.destroy(ctx);
    return 0;
}

} // namespace sdfc
