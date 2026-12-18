// C API contract tests (include/loopmap_ggml/capi.h).
//
// Summary of tests in this file:
// - abi_version_matches_header: loopmap_abi_version() equals the header macro.
// - options_setters_are_total: every setter (including the 08f4522/7b8a2a7
//   schedule setters: accelerate / accelerate_backend / memory_efficient /
//   quantize_weights / accelerate fields / chunk_tokens /
//   host_offload_above_patches / retained_outputs) tolerates NULL options and
//   invalid values (no crash, previous state kept).
// - load_rejects_bad_paths: NULL/empty/missing paths return NULL and set
//   loopmap_last_error(); explicit accelerate on CPU loads and runs through
//   the native portable path, while backend='triton' on CPU is rejected at
//   load time with a diagnostic.
// - device_enumeration_is_sane: count >= 1, "auto" first, cpu available,
//   warmup_backend("cpu") succeeds.
// - schedule_defaults_resolve_auto: the default options resolve auto on CPU
//   to the plain schedule and still run fixed/adaptive loops; CUDA/Vulkan
//   runs in this file exercise the default accelerated/ME/W8A16 path.
// - run_frames_fixed_budget: cutoff 0 runs exactly max_steps passes, decodes
//   K_stop, reports max_steps - 1 signals, and every buffer is finite with the
//   documented length.
// - run_frames_decode_steps: extra decode steps are decoded in ascending order
//   and the loop still stops at the rule's endpoint.
// - loop_state_resume: run_frames_state returns a continuation state that can
//   be saved/loaded, resumed past a stop, matches an uninterrupted loop
//   bit-exactly and rejects invalid bounds/decode steps.
// - thread_count_independence: two contexts (1 and 8 CPU threads) produce
//   bit-identical pose_enc / depth / points (CPU only).
// - run_images_upstream_preprocessing: loopmap_run_images uses the upstream
//   strict grid by default (rejects mixed aspect ratios > 1 %) and the stretch
//   mode accepts them on the first view's grid.
// - run_frames_rejects_bad_shapes: non-patch-multiple geometry and NULL
//   arguments fail with -1 instead of producing a wrong-resolution result.
// - result_free_is_safe: NULL and repeated frees are no-ops.
//
// Usage: test_capi <tiny-or-real.gguf> [device] [parity|fast]
//   device defaults to LOOPMAP_TEST_DEVICE or "cpu"; the third argument
//   selects the graph profile (default parity, f32 accuracy). The model
//   tests run on the selected device/profile, so `test_capi <gguf> cuda fast`
//   exercises the C API fast profile on a real model.

#include "loopmap_ggml/capi.h"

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

std::vector<float> make_frames(int S, int H, int W) {
    std::vector<float> v((size_t)S * 3 * H * W);
    uint32_t s = 12345u;
    for (float& x : v) {
        s = s * 1664525u + 1013904223u;
        x = (float)(s >> 8) / (float)(1u << 24);
    }
    return v;
}

bool same_floats(const float* a, const float* b, size_t n) {
    return n == 0 || (a && b && std::memcmp(a, b, n * sizeof(float)) == 0);
}

bool all_finite(const float* p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!std::isfinite(p[i])) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const char* gguf = argc > 1 ? argv[1] : getenv("LOOPMAP_TEST_GGUF");
    const char* env_dev = getenv("LOOPMAP_TEST_DEVICE");
    const char* device = argc > 2 ? argv[2] : env_dev;
    if (!device || !*device) device = "cpu";
    bool fast = false;
    if (argc > 3) {
        fast = std::strcmp(argv[3], "fast") == 0 ||
               std::strcmp(argv[3], "0") == 0;
    } else if (const char* e = getenv("LOOPMAP_TEST_FAST")) {
        fast = e && *e && std::strcmp(e, "0") != 0;
    }
    printf("device=%s profile=%s\n", device, fast ? "fast" : "parity");
    auto set_common = [&](loopmap_options* opt) {
        loopmap_options_set_device(opt, device);
        loopmap_options_set_f32_accuracy(opt, fast ? 0 : 1);
    };

    CHECK(loopmap_abi_version() == LOOPMAP_CAPI_ABI_VERSION);

    // ---- options: total setters ----
    loopmap_options* o = loopmap_options_new();
    CHECK(o != nullptr);
    loopmap_options_set_device(nullptr, "cpu");       // no-ops
    loopmap_options_set_threads(nullptr, 4);
    loopmap_options_set_max_steps(nullptr, 4);
    loopmap_options_set_cutoff(nullptr, 0.5);
    loopmap_options_set_patience(nullptr, 2);
    loopmap_options_set_decode_steps(nullptr, nullptr, 0);
    loopmap_options_set_accelerate(nullptr, "balanced");
    loopmap_options_set_accelerate_backend(nullptr, "pytorch");
    loopmap_options_set_memory_efficient(nullptr, "on");
    loopmap_options_set_quantize_weights(nullptr, 0);
    loopmap_options_set_accelerate_budget(nullptr, 0.01);
    loopmap_options_set_accelerate_dense_token_threshold(nullptr, 0);
    loopmap_options_set_accelerate_min_sampled_keys(nullptr, 2);
    loopmap_options_set_accelerate_warm_start_kmeans(nullptr, 0);
    loopmap_options_set_accelerate_seed(nullptr, 1);
    loopmap_options_set_chunk_tokens(nullptr, 8192);
    loopmap_options_set_host_offload_above_patches(nullptr, 0);
    loopmap_options_set_retained_outputs(nullptr, 1);
    loopmap_options_set_device(o, nullptr);           // ignored, keeps state
    loopmap_options_set_device(o, "");
    loopmap_options_set_max_steps(o, 0);              // invalid -> ignored
    loopmap_options_set_cutoff(o, -1.0);              // invalid -> ignored
    loopmap_options_set_cutoff(o, NAN);               // non-finite -> ignored
    loopmap_options_set_cutoff(o, INFINITY);          // non-finite -> ignored
    loopmap_options_set_patience(o, 0);               // invalid -> ignored
    loopmap_options_set_resize_mode(o, "nonsense");   // invalid -> ignored
    loopmap_options_set_threads(o, -3);               // invalid -> ignored
    const int steps[2] = {1, 2};
    loopmap_options_set_accelerate(o, "nonsense");    // ignored
    loopmap_options_set_accelerate_backend(o, "nonsense");  // ignored
    loopmap_options_set_accelerate_backend(o, "");          // ignored
    loopmap_options_set_memory_efficient(o, "nope");  // ignored
    loopmap_options_set_retained_outputs(o, 9);       // ignored
    loopmap_options_set_accelerate_budget(o, 0.0);    // ignored
    loopmap_options_set_accelerate_min_sampled_keys(o, 1);  // ignored
    loopmap_options_set_chunk_tokens(o, 0);           // ignored
    loopmap_options_set_host_offload_above_patches(o, -2);  // ignored
    loopmap_options_set_decode_steps(o, steps, 2);
    loopmap_options_free(o);

    // ---- load: error paths ----
    CHECK(loopmap_load(nullptr, nullptr) == nullptr);
    CHECK(std::strlen(loopmap_last_error()) > 0);
    CHECK(loopmap_load("", nullptr) == nullptr);
    CHECK(loopmap_load("/nonexistent/loopmap.gguf", nullptr) == nullptr);
    CHECK(std::strlen(loopmap_last_error()) > 0);

    // ---- device enumeration ----
    CHECK(loopmap_device_count() >= 1);
    const loopmap_device_info* d0 = loopmap_device_at(0);
    CHECK(d0 != nullptr && d0->id != nullptr && d0->is_default == 1);
    CHECK(loopmap_device_at(-1) == nullptr);
    CHECK(loopmap_device_at(loopmap_device_count()) == nullptr);
    CHECK(loopmap_device_available("cpu") == 1);
    CHECK(std::strlen(loopmap_auto_device_order()) > 0);
    CHECK(loopmap_warmup_backend("cpu") == 0);

    // ---- NULL result / ctx ----
    loopmap_result_free(nullptr);  // safe
    CHECK(loopmap_run_frames(nullptr, nullptr, 0, 0, 0, nullptr) == -1);

    if (!gguf) {
        printf("no GGUF given (argv[1] or LOOPMAP_TEST_GGUF); "
               "skipping the model tests\n");
        printf(g_failures ? "RESULT: FAIL\n" : "RESULT: PASS\n");
        return g_failures ? 1 : 0;
    }

    const int S = 2, H = 64, W = 64;
    const std::vector<float> frames = make_frames(S, H, W);

    // ---- schedule options on CPU (upstream 7b8a2a7) ----
    {
        // Explicit accelerate presets are allowed on CPU through the native
        // portable accelerated path (global attention is dense for this tiny
        // geometry, so it takes the plain inventory and runs normally).
        loopmap_options* opt = loopmap_options_new();
        loopmap_options_set_device(opt, "cpu");
        loopmap_options_set_accelerate(opt, "balanced");
        loopmap_options_set_max_steps(opt, 1);
        loopmap_options_set_cutoff(opt, 0.0);
        void* ctx = loopmap_load(gguf, opt);
        loopmap_options_free(opt);
        CHECK(ctx != nullptr);
        if (ctx) {
            loopmap_result r;
            const int rc = loopmap_run_frames(ctx, frames.data(), S, H, W, &r);
            CHECK(rc == 0);
            if (rc == 0) {
                CHECK(r.executed_steps == 1 && r.n_passes == 1);
                if (r.n_passes == 1) {
                    CHECK(all_finite(r.passes[0].pose_enc, (size_t)S * 9));
                    CHECK(all_finite(r.passes[0].depth, (size_t)S * H * W));
                }
                loopmap_result_free(&r);
            }
            loopmap_ctx_free(ctx);
        }

        // backend='pytorch' maps to the same native accelerated path.
        opt = loopmap_options_new();
        loopmap_options_set_device(opt, "cpu");
        loopmap_options_set_accelerate(opt, "sparse");
        loopmap_options_set_accelerate_backend(opt, "pytorch");
        loopmap_options_set_max_steps(opt, 1);
        loopmap_options_set_cutoff(opt, 0.0);
        ctx = loopmap_load(gguf, opt);
        loopmap_options_free(opt);
        CHECK(ctx != nullptr);
        if (ctx) loopmap_ctx_free(ctx);

        // backend='triton' requires the CUDA/Vulkan class; rejected on CPU.
        opt = loopmap_options_new();
        loopmap_options_set_device(opt, "cpu");
        loopmap_options_set_accelerate(opt, "balanced");
        loopmap_options_set_accelerate_backend(opt, "triton");
        ctx = loopmap_load(gguf, opt);
        loopmap_options_free(opt);
        CHECK(ctx == nullptr);
        CHECK(std::strstr(loopmap_last_error(), "triton") != nullptr);
    }

    // ---- fixed budget: cutoff 0 never fires ----
    {
        loopmap_options* opt = loopmap_options_new();
        set_common(opt);
        loopmap_options_set_max_steps(opt, 3);
        loopmap_options_set_cutoff(opt, 0.0);
        void* ctx = loopmap_load(gguf, opt);
        CHECK(ctx != nullptr);
        loopmap_options_free(opt);
        if (ctx) {
            CHECK(loopmap_patch_size(ctx) > 0);
            CHECK(loopmap_default_image_size(ctx) > 0);
            loopmap_result r;
            const int rc = loopmap_run_frames(ctx, frames.data(), S, H, W, &r);
            CHECK(rc == 0);
            if (rc == 0) {
                CHECK(r.n_views == S);
                CHECK(r.height == H && r.width == W);
                CHECK(std::strcmp(r.architecture, "loopmap") == 0);
                CHECK(r.executed_steps == 3);
                CHECK(r.stop_step == 3);
                CHECK(r.stopped == 0);
                CHECK(r.n_signals == 2);
                CHECK(r.n_passes == 1);
                CHECK(r.signals != nullptr && all_finite(r.signals, 2));
                if (r.n_passes == 1) {
                    const loopmap_pass& p = r.passes[0];
                    CHECK(p.step == 3);
                    CHECK(all_finite(p.pose_enc, (size_t)S * 9));
                    CHECK(all_finite(p.camera_to_world, (size_t)S * 16));
                    CHECK(all_finite(p.intrinsics, (size_t)S * 9));
                    CHECK(all_finite(p.depth, (size_t)S * H * W));
                    CHECK(all_finite(p.points, (size_t)S * H * W * 3));
                    // view 0 is the reference frame: c2w is the identity
                    CHECK(std::fabs(p.camera_to_world[0] - 1.0f) < 1e-5f);
                    CHECK(std::fabs(p.camera_to_world[5] - 1.0f) < 1e-5f);
                    CHECK(std::fabs(p.camera_to_world[10] - 1.0f) < 1e-5f);
                    CHECK(std::fabs(p.camera_to_world[15] - 1.0f) < 1e-5f);
                    for (size_t i = 0; i < (size_t)S * H * W; i++)
                        if (!(p.depth[i] > 0.0f)) {
                            CHECK(false && "depth must be positive");
                            break;
                        }
                }
                loopmap_result_free(&r);
                loopmap_result_free(&r);  // double free is a no-op
            }
            // geometry that is not a patch multiple must fail loudly
            loopmap_result bad;
            CHECK(loopmap_run_frames(ctx, frames.data(), S, 65, W, &bad) == -1);
            CHECK(loopmap_run_frames(ctx, nullptr, S, H, W, &bad) == -1);
            CHECK(loopmap_run_frames(ctx, frames.data(), 0, H, W, &bad) == -1);
            loopmap_ctx_free(ctx);
        }
    }

    // ---- decode_steps ----
    {
        loopmap_options* opt = loopmap_options_new();
        set_common(opt);
        loopmap_options_set_max_steps(opt, 3);
        loopmap_options_set_cutoff(opt, 0.0);
        const int ds[2] = {1, 2};
        loopmap_options_set_decode_steps(opt, ds, 2);
        void* ctx = loopmap_load(gguf, opt);
        loopmap_options_free(opt);
        CHECK(ctx != nullptr);
        if (ctx) {
            loopmap_result r;
            if (loopmap_run_frames(ctx, frames.data(), S, H, W, &r) == 0) {
                CHECK(r.n_passes == 3);
                if (r.n_passes == 3) {
                    CHECK(r.passes[0].step == 1);
                    CHECK(r.passes[1].step == 2);
                    CHECK(r.passes[2].step == 3);
                }
                loopmap_result_free(&r);
            } else {
                CHECK(false && "run_frames failed");
            }
            loopmap_ctx_free(ctx);
        }
    }

    // ---- thread-count independence (bit-identical) ----
    if (std::strcmp(device, "cpu") == 0) {
        std::vector<float> pose[2], depth[2], points[2];
        for (int arm = 0; arm < 2; arm++) {
            loopmap_options* opt = loopmap_options_new();
            set_common(opt);
            loopmap_options_set_threads(opt, arm == 0 ? 1 : 8);
            loopmap_options_set_max_steps(opt, 2);
            loopmap_options_set_cutoff(opt, 0.0);
            void* ctx = loopmap_load(gguf, opt);
            loopmap_options_free(opt);
            CHECK(ctx != nullptr);
            if (!ctx) continue;
            loopmap_result r;
            if (loopmap_run_frames(ctx, frames.data(), S, H, W, &r) == 0 &&
                r.n_passes == 1) {
                pose[arm].assign(r.passes[0].pose_enc,
                                 r.passes[0].pose_enc + (size_t)S * 9);
                depth[arm].assign(r.passes[0].depth,
                                  r.passes[0].depth + (size_t)S * H * W);
                points[arm].assign(r.passes[0].points,
                                   r.passes[0].points + (size_t)S * H * W * 3);
                loopmap_result_free(&r);
            }
            loopmap_ctx_free(ctx);
        }
        CHECK(pose[0].size() == pose[1].size() && !pose[0].empty());
        CHECK(depth[0].size() == depth[1].size() && !depth[0].empty());
        CHECK(points[0].size() == points[1].size() && !points[0].empty());
        if (pose[0].size() == pose[1].size() && !pose[0].empty()) {
            CHECK(std::memcmp(pose[0].data(), pose[1].data(),
                              pose[0].size() * sizeof(float)) == 0);
            CHECK(std::memcmp(depth[0].data(), depth[1].data(),
                              depth[0].size() * sizeof(float)) == 0);
            CHECK(std::memcmp(points[0].data(), points[1].data(),
                              points[0].size() * sizeof(float)) == 0);
        }
    }

    // ---- image-view preprocessing: default mirrors upstream load_images ----
    {
        const int Hv = 64, Wv = 64;
        std::vector<uint8_t> px0((size_t)Hv * Wv * 3, 128);
        std::vector<uint8_t> px1((size_t)Hv * Wv * 3, 200);
        loopmap_image_view views[2] = {
            {px0.data(), Wv, Hv, (size_t)Wv * 3, LOOPMAP_IMAGE_RGB8},
            {px1.data(), Wv, Hv, (size_t)Wv * 3, LOOPMAP_IMAGE_RGB8},
        };
        loopmap_options* opt = loopmap_options_new();
        set_common(opt);
        loopmap_options_set_image_size(opt, 64);
        loopmap_options_set_max_steps(opt, 1);
        loopmap_options_set_cutoff(opt, 0.0);
        void* ctx = loopmap_load(gguf, opt);
        loopmap_options_free(opt);
        CHECK(ctx != nullptr);
        if (ctx) {
            loopmap_result r;
            const int rc = loopmap_run_images(ctx, views, 2, &r);
            CHECK(rc == 0);
            if (rc == 0) {
                CHECK(r.n_views == 2);
                CHECK(r.height == Hv && r.width == Wv);
                CHECK(r.n_passes == 1);
                if (r.n_passes == 1) {
                    CHECK(all_finite(r.passes[0].pose_enc, (size_t)2 * 9));
                    CHECK(all_finite(r.passes[0].depth,
                                     (size_t)2 * Hv * Wv));
                }
                loopmap_result_free(&r);
            }
            // the state-returning image variant matches it
            {
                loopmap_loop_state* img_state = nullptr;
                loopmap_result rs;
                const int rcs = loopmap_run_images_state(
                    ctx, views, 2, &img_state, &rs);
                CHECK(rcs == 0);
                if (rcs == 0) {
                    CHECK(img_state != nullptr);
                    CHECK(loopmap_loop_state_steps_done(img_state) == 1);
                    CHECK(rs.n_passes == 1);
                    loopmap_result_free(&rs);
                }
                loopmap_loop_state_free(img_state);
            }
            // strict (default): mixed aspect ratios differing > 1% fail
            std::vector<uint8_t> px_wide((size_t)Hv * 80 * 3, 100);
            loopmap_image_view mixed[2] = {
                views[0],
                {px_wide.data(), 80, Hv, (size_t)80 * 3, LOOPMAP_IMAGE_RGB8},
            };
            loopmap_result bad;
            CHECK(loopmap_run_images(ctx, mixed, 2, &bad) == -1);
            loopmap_ctx_free(ctx);

            // stretch accepts them and uses the first view's grid
            opt = loopmap_options_new();
            set_common(opt);
            loopmap_options_set_image_size(opt, 64);
            loopmap_options_set_max_steps(opt, 1);
            loopmap_options_set_cutoff(opt, 0.0);
            loopmap_options_set_resize_mode(opt, "stretch");
            void* ctx2 = loopmap_load(gguf, opt);
            loopmap_options_free(opt);
            CHECK(ctx2 != nullptr);
            if (ctx2) {
                loopmap_result r2;
                const int rc2 = loopmap_run_images(ctx2, mixed, 2, &r2);
                CHECK(rc2 == 0);
                if (rc2 == 0) {
                    CHECK(r2.height == Hv && r2.width == Wv);
                    loopmap_result_free(&r2);
                }
                loopmap_ctx_free(ctx2);
            }
        }
    }

    // ---- loop continuation: return_state / resume / continue_loop ----
    {
        loopmap_options* opt = loopmap_options_new();
        set_common(opt);
        loopmap_options_set_max_steps(opt, 2);
        loopmap_options_set_cutoff(opt, 0.0);
        void* ctx = loopmap_load(gguf, opt);
        loopmap_options_free(opt);
        CHECK(ctx != nullptr);
        if (ctx) {
            loopmap_loop_state* st = nullptr;
            loopmap_result a;
            CHECK(loopmap_run_frames_state(ctx, frames.data(), S, H, W, &st,
                                           &a) == 0);
            CHECK(st != nullptr);
            if (st) {
                CHECK(loopmap_loop_state_steps_done(st) == 2);
                CHECK(loopmap_loop_state_stopped(st) == 0);
                CHECK(a.executed_steps == 2 && a.n_signals == 1);
                loopmap_result_free(&a);
                const char* path = "/tmp/loopmap_test_state.bin";
                CHECK(loopmap_loop_state_save(st, path) == 0);
                loopmap_loop_state* loaded = loopmap_loop_state_load(path);
                CHECK(loaded != nullptr);
                if (loaded) {
                    CHECK(loopmap_loop_state_steps_done(loaded) == 2);
                    CHECK(loopmap_loop_state_save(loaded, path) == 0);
                    loopmap_loop_state_free(loaded);
                }
                std::remove(path);
                // resume to 4 passes: decode the new last pass, carry the
                // signal history; must match a fresh 4-pass loop bit-exactly.
                loopmap_ctx_set_max_steps(ctx, 4);
                loopmap_result b;
                CHECK(loopmap_resume_frames(ctx, st, &b) == 0);
                CHECK(loopmap_loop_state_steps_done(st) == 4);
                if (b.executed_steps == 4) {
                    CHECK(b.stop_step == 4 && b.stopped == 0);
                    CHECK(b.n_passes == 1 && b.passes[0].step == 4);
                    CHECK(b.n_signals == 3);
                    loopmap_result c;
                    CHECK(loopmap_run_frames(ctx, frames.data(), S, H, W,
                                             &c) == 0);
                    if (c.n_passes == 1 && c.passes[0].step == 4) {
                        CHECK(c.n_signals == b.n_signals);
                        CHECK(same_floats(b.signals, c.signals,
                                          (size_t)b.n_signals));
                        const loopmap_pass& pb = b.passes[0];
                        const loopmap_pass& pc = c.passes[0];
                        CHECK(same_floats(pb.pose_enc, pc.pose_enc,
                                          (size_t)S * 9));
                        CHECK(same_floats(pb.depth, pc.depth,
                                          (size_t)S * H * W));
                        CHECK(same_floats(pb.points, pc.points,
                                          (size_t)S * H * W * 3));
                    } else {
                        CHECK(false && "fresh reference failed");
                    }
                    loopmap_result_free(&c);
                } else {
                    CHECK(false && "resume failed");
                }
                loopmap_result_free(&b);
                // a continuation bound that does not advance is rejected
                loopmap_result bad;
                CHECK(loopmap_resume_frames(ctx, st, &bad) == -1);
                // absolute decode steps must lie after the resumed point
                const int stale[1] = {2};
                loopmap_ctx_set_decode_steps(ctx, stale, 1);
                loopmap_ctx_set_max_steps(ctx, 6);
                CHECK(loopmap_resume_frames(ctx, st, &bad) == -1);
                loopmap_ctx_set_decode_steps(ctx, nullptr, 0);
                loopmap_loop_state_free(st);
            }
            loopmap_ctx_free(ctx);
        }

        // Firing rule: resume from 1 pass finds K_stop, then continuing past
        // it keeps K_stop and decodes only the new last pass.
        {
            loopmap_options* o2 = loopmap_options_new();
            set_common(o2);
            loopmap_options_set_max_steps(o2, 4);
            loopmap_options_set_cutoff(o2, 0.0);
            void* c2 = loopmap_load(gguf, o2);
            loopmap_options_free(o2);
            CHECK(c2 != nullptr);
            if (c2) {
                // learn the model's signals (pass 2 on)
                loopmap_result ref;
                CHECK(loopmap_run_frames(c2, frames.data(), S, H, W, &ref) ==
                      0);
                float cutoff = 0.2f;
                if (ref.n_signals > 0) {
                    float mx = 0.0f;
                    for (int i = 0; i < ref.n_signals; i++)
                        mx = std::max(mx, ref.signals[i]);
                    cutoff = mx + std::max(1e-6f, 0.01f * std::fabs(mx));
                }
                loopmap_result_free(&ref);
                loopmap_ctx_free(c2);

                const int kTotal = 6;
                loopmap_options* o3 = loopmap_options_new();
                set_common(o3);
                loopmap_options_set_max_steps(o3, 1);
                loopmap_options_set_cutoff(o3, cutoff);
                void* c3 = loopmap_load(gguf, o3);
                loopmap_options_free(o3);
                CHECK(c3 != nullptr);
                if (c3) {
                    loopmap_loop_state* st = nullptr;
                    loopmap_result r1;
                    CHECK(loopmap_run_frames_state(c3, frames.data(), S, H, W,
                                                   &st, &r1) == 0);
                    loopmap_result_free(&r1);
                    CHECK(st != nullptr);
                    if (st) {
                        loopmap_ctx_set_max_steps(c3, kTotal);
                        loopmap_result r6;
                        CHECK(loopmap_resume_frames(c3, st, &r6) == 0);
                        CHECK(r6.stopped == 1);
                        CHECK(loopmap_loop_state_steps_done(st) == kTotal);
                        CHECK(r6.stop_step >= 2 && r6.stop_step <= kTotal);
                        bool has_stop = false, has_last = false;
                        for (int i = 0; i < r6.n_passes; i++) {
                            if (r6.passes[i].step == r6.stop_step)
                                has_stop = true;
                            if (r6.passes[i].step == kTotal) has_last = true;
                        }
                        CHECK(has_stop && has_last);
                        const int sig_before = r6.n_signals;
                        const int stop_before = r6.stop_step;
                        loopmap_result_free(&r6);
                        loopmap_ctx_set_max_steps(c3, kTotal + 2);
                        loopmap_result r8;
                        CHECK(loopmap_resume_frames(c3, st, &r8) == 0);
                        CHECK(r8.stopped == 1);
                        CHECK(r8.stop_step == stop_before);
                        CHECK(r8.n_signals == sig_before);
                        CHECK(r8.n_passes == 1 &&
                              r8.passes[0].step == kTotal + 2);
                        loopmap_result_free(&r8);
                        loopmap_loop_state_free(st);
                    }
                    loopmap_ctx_free(c3);
                }
            }
        }
    }

    printf(g_failures ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", g_failures);
    return g_failures ? 1 : 0;
}
