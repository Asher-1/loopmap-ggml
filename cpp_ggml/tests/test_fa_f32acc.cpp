// Direct ggml flash-attention regression test for the fa-f32acc lever.
//
// Summary of tests in this file:
// - check_long_case: a 64-head-dim, mask-less, GQA=1 flash_attn_ext with
//   enough output tiles (Q=2048, 16 heads) that stream-K assigns whole key
//   ranges to one block at a long key axis (8192 keys) matches an exact
//   double-precision host reference when the dst carries GGML_PREC_F32; the
//   same graph without the flag (default F16 VKQ accumulator on CUDA) drifts
//   far past that floor. ON/OFF must also differ measurably so a silent
//   fallback to the default kernel is caught.
// - check_small_case (Q=8/16/17/20/32/33/40/64, nkeys=2048): exercises the
//   ncols1 16/32/64 kernel variants and their query-length switch boundaries,
//   produces finite results close to the exact reference, and (CPU) confirms
//   GGML_PREC_F32 does not change the F32 CPU flash path.
// - check_small_case (decode Q=1, nkeys=1024): the VEC decode path, outside
//   the F32ACC MMA dispatch, still produces finite results close to the exact
//   reference.
//
// All error computations reject NaN/Inf instead of letting std::max swallow a
// NaN difference.
//
// Usage: test_fa_f32acc [device]     (default LOOPMAP_TEST_DEVICE or cpu)
//
// The test uses the fast-profile Vulkan knobs (vulkan_f32_accuracy=false) so
// the Vulkan run exercises the fp16 shader path that fa_acc32 selects from.

#include "backend.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            g_failures++;                                                  \
        }                                                                  \
    } while (0)

constexpr int kDim = 64;
constexpr int kHeads = 16;
constexpr int kLongKeys = 8192;

// Deterministic f32 values exact in FP16 (multiples of 1/128 in [-2, 2]).
float exact_f16_value(uint32_t& s, float lo, float hi) {
    s = s * 1664525u + 1013904223u;
    const int steps = (int)std::lround((hi - lo) * 128.0f) + 1;
    const int v = (int)(s % (uint32_t)steps);
    return lo + (float)v / 128.0f;
}

void make_inputs(int nq, int nkeys, int nh, std::vector<float>& q,
                 std::vector<float>& k, std::vector<float>& v) {
    uint32_t s = 20261216u;
    q.resize((size_t)kDim * nq * nh);
    k.resize((size_t)kDim * nkeys * nh);
    v.resize((size_t)kDim * nkeys * nh);
    for (float& x : q) x = exact_f16_value(s, -0.5f, 0.5f);
    for (float& x : k) x = exact_f16_value(s, -0.5f, 0.5f);
    // Positive values near 1 make a long FP16 P*V sum visibly saturate/round;
    // F32 accumulation still reproduces the exact weighted mean.
    for (float& x : v) x = exact_f16_value(s, 0.5f, 1.5f);
}

// Exact attention in double for the requested (token, head) rows. Inputs are
// token-major per head: q[head][token][d], k/v[head][key][d].
std::vector<float> exact_attention_rows(
    const std::vector<float>& q, const std::vector<float>& k,
    const std::vector<float>& v, int nq, int nkeys, int nh,
    const std::vector<int>& tokens, int head) {
    const double scale = 1.0 / std::sqrt((double)kDim);
    std::vector<float> out((size_t)kDim * tokens.size());
    std::vector<double> scores(nkeys);
    for (size_t ti = 0; ti < tokens.size(); ti++) {
        const int t = tokens[ti];
        const float* qp = q.data() + ((size_t)head * nq + t) * kDim;
        const float* kh = k.data() + (size_t)head * nkeys * kDim;
        const float* vh = v.data() + (size_t)head * nkeys * kDim;
        double mx = -1e300;
        for (int j = 0; j < nkeys; j++) {
            double dot = 0.0;
            const float* kp = kh + (size_t)j * kDim;
            for (int d = 0; d < kDim; d++)
                dot += (double)qp[d] * (double)kp[d];
            dot *= scale;
            scores[j] = dot;
            if (dot > mx) mx = dot;
        }
        double sum = 0.0;
        for (int j = 0; j < nkeys; j++) {
            scores[j] = std::exp(scores[j] - mx);
            sum += scores[j];
        }
        for (int d = 0; d < kDim; d++) {
            double acc = 0.0;
            for (int j = 0; j < nkeys; j++)
                acc += scores[j] * (double)vh[(size_t)j * kDim + d];
            out[(size_t)d + kDim * ti] = (float)(acc / sum);
        }
    }
    return out;
}

struct FlashResult {
    bool ok = false;
    std::vector<float> data;
};

FlashResult run_flash(ggml_backend_t backend, int nq, int nkeys, int nh,
                      const std::vector<float>& q, const std::vector<float>& k,
                      const std::vector<float>& v, bool f32acc) {
    FlashResult res;
    ggml_init_params params = {1u << 20, nullptr, true};
    ggml_context* ctx = ggml_init(params);
    if (!ctx) return res;
    ggml_tensor* qt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kDim, nq, nh, 1);
    ggml_tensor* kt =
        ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kDim, nkeys, nh, 1);
    ggml_tensor* vt =
        ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kDim, nkeys, nh, 1);
    ggml_tensor* out = ggml_flash_attn_ext(
        ctx, qt, kt, vt, nullptr, 1.0f / std::sqrt((float)kDim), 0.0f, 0.0f);
    if (f32acc) ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return res;
    }
    ggml_backend_tensor_set(qt, q.data(), 0, q.size() * sizeof(float));
    ggml_backend_tensor_set(kt, k.data(), 0, k.size() * sizeof(float));
    ggml_backend_tensor_set(vt, v.data(), 0, v.size() * sizeof(float));
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st == GGML_STATUS_SUCCESS) {
        // result layout {dv, n_head, n_q, batch(1)}
        res.data.resize((size_t)kDim * nh * nq);
        ggml_backend_tensor_get(out, res.data.data(), 0,
                                res.data.size() * sizeof(float));
        res.ok = true;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        const float d = std::fabs(a[i] - b[i]);
        if (!std::isfinite(d)) return INFINITY;
        if (d > m) m = d;
    }
    return m;
}

float max_abs_diff_at(const std::vector<float>& data, int nq, int nkeys,
                      int nh, const std::vector<int>& tokens, int head,
                      const std::vector<float>& ref) {
    float m = 0.0f;
    for (size_t ti = 0; ti < tokens.size(); ti++) {
        const int t = tokens[ti];
        for (int d = 0; d < kDim; d++) {
            const size_t idx =
                (size_t)d + (size_t)kDim * (head + (size_t)nh * t);
            const float diff = std::fabs(data[idx] - ref[(size_t)d + kDim * ti]);
            if (!std::isfinite(diff)) return INFINITY;
            if (diff > m) m = diff;
        }
    }
    return m;
}

void check_long_case(ggml_backend_t backend, bool is_cuda, bool is_vulkan) {
    const int nq = 2048, nkeys = kLongKeys, nh = kHeads;
    std::vector<float> q, k, v;
    make_inputs(nq, nkeys, nh, q, k, v);
    const FlashResult on = run_flash(backend, nq, nkeys, nh, q, k, v, true);
    const FlashResult off = run_flash(backend, nq, nkeys, nh, q, k, v, false);
    CHECK(on.ok && off.ok);
    if (!on.ok || !off.ok) return;
    const float on_off = max_abs_diff(on.data, off.data);

    // Compare a few rows per head against the exact double reference. The
    // long input is exact in FP16, so the only kernel-side rounding left is
    // the P conversion plus the accumulator type under test.
    const std::vector<int> tokens = {0, 1, 1023, 2047};
    float on_err = 0.0f, off_err = 0.0f;
    for (int h = 0; h < nh; h++) {
        const std::vector<float> ref =
            exact_attention_rows(q, k, v, nq, nkeys, nh, tokens, h);
        on_err = std::max(
            on_err, max_abs_diff_at(on.data, nq, nkeys, nh, tokens, h, ref));
        off_err = std::max(
            off_err, max_abs_diff_at(off.data, nq, nkeys, nh, tokens, h, ref));
    }
    printf("long nkeys=%d Q=%d heads=%d: on_max_abs_err=%.6g "
           "off_max_abs_err=%.6g on_off_max_diff=%.6g\n",
           nkeys, nq, nh, on_err, off_err, on_off);

    if (is_cuda) {
        // The F32 VKQ accumulator should match the exact reference to the
        // half-precision P conversion floor, while the default FP16 VKQ path
        // drifts by orders of magnitude more on this long positive sum. The
        // ON/OFF difference is asserted instead of an absolute OFF floor so
        // the test stays valid if stream-K splits keys differently on another
        // GPU.
        CHECK(on_err < 5e-3f);
        CHECK(on_off > 1e-2f);
        CHECK(on_err < off_err * 0.1f);
    } else if (is_vulkan) {
        // Fast-profile Vulkan: fp16 shader with f32acc changing the
        // score/softmax ACC_TYPE to float (the O accumulator stays
        // float16_t). ON/OFF must differ when GGML_PREC_F32 reaches the
        // kernel.
        CHECK(on_err < 2e-2f);
        CHECK(off_err < 2e-2f);
        CHECK(on_off > 0.0f);
    } else {
        // CPU flash attention is F32 math and ignores the precision flag.
        CHECK(on_err < 2e-4f);
        CHECK(off_err < 2e-4f);
        CHECK(on_off == 0.0f);
    }
}

void check_small_case(ggml_backend_t backend, int nq, int nkeys, bool is_cuda,
                      bool is_vulkan) {
    std::vector<float> q, k, v;
    make_inputs(nq, nkeys, 1, q, k, v);
    const FlashResult on = run_flash(backend, nq, nkeys, 1, q, k, v, true);
    const FlashResult off = run_flash(backend, nq, nkeys, 1, q, k, v, false);
    CHECK(on.ok && off.ok);
    if (!on.ok || !off.ok) return;
    const std::vector<int> tokens = {0, nq / 2, nq - 1};
    const std::vector<float> ref =
        exact_attention_rows(q, k, v, nq, nkeys, 1, tokens, 0);
    const float on_err =
        max_abs_diff_at(on.data, nq, nkeys, 1, tokens, 0, ref);
    const float off_err =
        max_abs_diff_at(off.data, nq, nkeys, 1, tokens, 0, ref);
    const float on_off = max_abs_diff(on.data, off.data);
    printf("small Q=%d nkeys=%d: on_max_abs_err=%.6g off_max_abs_err=%.6g "
           "on_off_max_diff=%.6g\n",
           nq, nkeys, on_err, off_err, on_off);
    CHECK(on_err < 2e-2f);
    CHECK(off_err < 2e-2f);
    if (is_cuda) {
        if (nq > 1) {
            // ncols1 16/32/64 MMA paths: the F32 VKQ accumulator must not be
            // worse than OFF and must visibly differ from it (ON==OFF catches
            // a silent fallback; <= avoids a cross-GPU rounding tie).
            CHECK(on_err <= off_err);
            CHECK(on_off > 0.0f);
        } else {
            // Q=1 stays on the VEC decode path: GGML_PREC_F32 does not select
            // the F32ACC MMA variant and must not change the result.
            CHECK(on_off == 0.0f);
        }
    } else if (is_vulkan) {
        CHECK(on_err < 5e-3f);
        CHECK(off_err < 5e-3f);
        CHECK(on_off > 0.0f);
    } else {
        // CPU has one F32 flash implementation: ON and OFF must be identical.
        CHECK(on_err < 2e-4f);
        CHECK(off_err < 2e-4f);
        CHECK(on_off == 0.0f);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* env_dev = getenv("LOOPMAP_TEST_DEVICE");
    const char* device = argc > 1 ? argv[1] : env_dev;
    if (!device || !*device) device = "cpu";

    loopmap::BackendOptions bo;
    bo.device = device;
    // The flash-attention fast path is what fa-f32acc / Vulkan fa_acc32 tune.
    bo.vulkan_f32_accuracy = false;
    bo.cuda_f32_accuracy = true;
    loopmap::Backend be = loopmap::init_backend(bo);
    const bool is_cuda = be.name.rfind("CUDA", 0) == 0;
    const bool is_vulkan = be.name.rfind("Vulkan", 0) == 0;
    printf("device requested=%s backend=%s\n", device, be.name.c_str());

    check_long_case(be.handle, is_cuda, is_vulkan);
    check_small_case(be.handle, 8, 2048, is_cuda, is_vulkan);
    check_small_case(be.handle, 16, 2048, is_cuda, is_vulkan);
    check_small_case(be.handle, 17, 2048, is_cuda, is_vulkan);
    check_small_case(be.handle, 20, 2048, is_cuda, is_vulkan);
    check_small_case(be.handle, 32, 2048, is_cuda, is_vulkan);
    check_small_case(be.handle, 33, 2048, is_cuda, is_vulkan);
    check_small_case(be.handle, 40, 2048, is_cuda, is_vulkan);
    check_small_case(be.handle, 64, 2048, is_cuda, is_vulkan);
    check_small_case(be.handle, 1, 1024, is_cuda, is_vulkan);

    printf(g_failures ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", g_failures);
    return g_failures ? 1 : 0;
}
