// loopmap C ABI implementation. See include/loopmap_ggml/capi.h for the
// contract: opaque contexts, explicit options, typed results with release
// functions, thread-local last_error, no STL/ggml types across the boundary.

#include "loopmap_ggml/capi.h"

#include "backend.hpp"
#include "common.hpp"
#include "gguf_loader.hpp"
#include "image_io.hpp"
#include "loopmap_graph.hpp"
#include "schedule.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) { g_last_error = msg; }

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct Options {
    std::string device = "auto";
    int threads = 0;
    int image_size = 0;  // 0 = checkpoint default
    std::string resize_mode = "strict";
    bool f32_accuracy = true;
    int max_steps = 32;
    double cutoff = 0.2;
    int patience = 1;
    std::vector<int> decode_steps;
    loopmap::ScheduleOptions sched;
};

struct Ctx {
    std::unique_ptr<loopmap::GGUFModel> model;
    loopmap::Backend backend;
    loopmap::RuntimeOptions ropts;
    int image_size = 0;
    std::string resize_mode = "strict";
    // The first runtime owns the staged weight buffer; runtimes for other
    // shapes share it (LoopMapRuntime's shared-weights constructor) instead of
    // re-staging a multi-GB GGUF per shape.
    std::unique_ptr<loopmap::LoopMapRuntime> owner;
    std::unique_ptr<loopmap::LoopMapRuntime> cur;
    bool owner_f32 = false;
    const char* arch = "loopmap";
};

float* dup_floats(const std::vector<float>& v) {
    if (v.empty()) return nullptr;
    float* p = (float*)malloc(v.size() * sizeof(float));
    if (!p) return nullptr;
    memcpy(p, v.data(), v.size() * sizeof(float));
    return p;
}

loopmap::LoopMapRuntime* get_runtime(Ctx& c, int S, int H, int W) {
    const bool f32 = c.ropts.f32_accuracy;
    if (c.owner && c.owner_f32 != f32) {
        // the attention path is baked into the graph: rebuild from scratch
        c.cur.reset();
        c.owner.reset();
    }
    if (c.owner && c.owner->n_views() == S && c.owner->height() == H &&
        c.owner->width() == W) {
        return c.owner.get();
    }
    if (c.cur && c.cur->n_views() == S && c.cur->height() == H &&
        c.cur->width() == W) {
        return c.cur.get();
    }
    if (!c.owner) {
        c.owner = std::make_unique<loopmap::LoopMapRuntime>(
            *c.model, c.backend, S, H, W, c.ropts);
        c.owner_f32 = f32;
        return c.owner->valid() ? c.owner.get() : nullptr;
    }
    c.cur = std::make_unique<loopmap::LoopMapRuntime>(*c.owner, S, H, W,
                                                      c.ropts);
    return c.cur->valid() ? c.cur.get() : nullptr;
}

int fill_result(const loopmap::LoopMapOutputs& o, int S, int H, int W,
                loopmap_result* out) {
    memset(out, 0, sizeof(*out));
    out->n_views = S;
    out->height = o.out_h > 0 ? o.out_h : H;
    out->width = o.out_w > 0 ? o.out_w : W;
    out->architecture = "loopmap";
    out->stop_step = o.stop_step;
    out->stopped = o.stopped ? 1 : 0;
    out->executed_steps = o.executed_steps;
    out->n_signals = (int32_t)o.signals.size();
    out->signals = dup_floats(o.signals);
    if (!o.signals.empty() && !out->signals) {
        set_error("out of memory (signals)");
        return -1;
    }
    out->n_passes = (int32_t)o.passes.size();
    if (out->n_passes > 0) {
        out->passes = (loopmap_pass*)calloc((size_t)out->n_passes,
                                            sizeof(loopmap_pass));
        if (!out->passes) {
            set_error("out of memory (passes)");
            return -1;
        }
    }
    int i = 0;
    for (const auto& [step, pass] : o.passes) {
        loopmap_pass& p = out->passes[i++];
        p.step = step;
        p.pose_enc = dup_floats(pass.pose_enc);
        p.camera_to_world = dup_floats(pass.camera_to_world);
        p.intrinsics = dup_floats(pass.intrinsics);
        p.depth = dup_floats(pass.depth);
        p.points = dup_floats(pass.points);
        if ((!pass.pose_enc.empty() && !p.pose_enc) ||
            (!pass.camera_to_world.empty() && !p.camera_to_world) ||
            (!pass.intrinsics.empty() && !p.intrinsics) ||
            (!pass.depth.empty() && !p.depth) ||
            (!pass.points.empty() && !p.points)) {
            set_error("out of memory (pass buffers)");
            return -1;
        }
    }
    return 0;
}

void fill_timings(const loopmap::LoopMapOutputs& o, double preprocess_ms,
                  double e2e_ms, loopmap_timings* t) {
    auto get = [&](const char* k) {
        auto it = o.timing_ms.find(k);
        return it == o.timing_ms.end() ? 0.0 : it->second;
    };
    t->preprocess_ms = preprocess_ms;
    t->inference_ms = get("inference_total");
    t->postprocess_ms = 0.0;
    t->e2e_ms = e2e_ms;
}

}  // namespace

// The opaque handle the C header declares. It MUST live in the global
// namespace (the header's `typedef struct loopmap_options loopmap_options;`
// is global), and it derives from the internal option block so the setters
// can cast back to it without the ABI leaking the C++ layout.
struct loopmap_options : Options {};
struct loopmap_loop_state {
    loopmap::LoopMapState st;
};

extern "C" {

int loopmap_abi_version(void) { return LOOPMAP_CAPI_ABI_VERSION; }

loopmap_options* loopmap_options_new(void) { return new loopmap_options(); }

void loopmap_options_free(loopmap_options* opts) { delete opts; }

void loopmap_options_set_device(loopmap_options* opts, const char* device) {
    if (!opts || !device || !*device) return;
    ((Options*)opts)->device = device;
}

void loopmap_options_set_threads(loopmap_options* opts, int n_threads) {
    if (!opts || n_threads < 0) return;
    ((Options*)opts)->threads = n_threads;
}

void loopmap_options_set_image_size(loopmap_options* opts, int image_size) {
    if (!opts || image_size < 0) return;
    ((Options*)opts)->image_size = image_size;
}

void loopmap_options_set_resize_mode(loopmap_options* opts, const char* mode) {
    if (!opts || !mode || !*mode) return;
    const std::string m(mode);
    if (m != "strict" && m != "stretch" && m != "balanced" &&
        m != "max_size")
        return;
    ((Options*)opts)->resize_mode = m;
}

void loopmap_options_set_f32_accuracy(loopmap_options* opts, int enable) {
    if (!opts) return;
    ((Options*)opts)->f32_accuracy = enable != 0;
}

void loopmap_options_set_accelerate(loopmap_options* opts,
                                    const char* preset) {
    if (!opts || !preset || !*preset) return;
    const std::string p(preset);
    if (p != "auto" && p != "balanced" && p != "sparse" &&
        p != "low_vram" && p != "off")
        return;
    ((Options*)opts)->sched.accelerate = p;
}

void loopmap_options_set_accelerate_backend(loopmap_options* opts,
                                            const char* backend) {
    if (!opts || !backend || !*backend) return;
    const std::string b(backend);
    if (b != "auto" && b != "triton" && b != "pytorch") return;
    ((Options*)opts)->sched.accelerate_backend = b;
}

void loopmap_options_set_memory_efficient(loopmap_options* opts,
                                          const char* preset) {
    if (!opts || !preset || !*preset) return;
    const std::string p(preset);
    if (p != "auto" && p != "on" && p != "offload" && p != "low_vram" &&
        p != "off")
        return;
    ((Options*)opts)->sched.memory_efficient = p;
}

void loopmap_options_set_quantize_weights(loopmap_options* opts, int enable) {
    if (!opts) return;
    ((Options*)opts)->sched.quantize_weights = enable != 0 ? 1 : 0;
}

void loopmap_options_set_accelerate_budget(loopmap_options* opts,
                                           double budget) {
    if (!opts || !std::isfinite(budget) || budget <= 0.0 || budget > 1.0)
        return;
    ((Options*)opts)->sched.budget = budget;
}

void loopmap_options_set_accelerate_dense_token_threshold(
    loopmap_options* opts, int tokens) {
    if (!opts || tokens < 0) return;
    ((Options*)opts)->sched.dense_token_threshold = tokens;
}

void loopmap_options_set_accelerate_min_sampled_keys(loopmap_options* opts,
                                                     int min_keys) {
    if (!opts || min_keys < 2) return;
    ((Options*)opts)->sched.min_sampled_keys = min_keys;
}

void loopmap_options_set_accelerate_warm_start_kmeans(loopmap_options* opts,
                                                      int enable) {
    if (!opts) return;
    ((Options*)opts)->sched.warm_start_kmeans = enable != 0 ? 1 : 0;
}

void loopmap_options_set_accelerate_seed(loopmap_options* opts, int seed) {
    if (!opts) return;
    ((Options*)opts)->sched.seed = seed;
}

void loopmap_options_set_chunk_tokens(loopmap_options* opts,
                                       int chunk_tokens) {
    if (!opts || chunk_tokens < 1) return;
    ((Options*)opts)->sched.chunk_tokens = chunk_tokens;
}

void loopmap_options_set_host_offload_above_patches(loopmap_options* opts,
                                                    int patches) {
    if (!opts || patches < -1) return;
    ((Options*)opts)->sched.host_offload_above_patches = patches;
}

void loopmap_options_set_retained_outputs(loopmap_options* opts, int mode) {
    if (!opts || mode < -1 || mode > 2) return;
    ((Options*)opts)->sched.retained_outputs = mode;
}

void loopmap_options_set_max_steps(loopmap_options* opts, int max_steps) {
    if (!opts || max_steps < 1) return;
    ((Options*)opts)->max_steps = max_steps;
}

void loopmap_options_set_cutoff(loopmap_options* opts, double cutoff) {
    if (!opts || !std::isfinite(cutoff) || cutoff < 0.0) return;
    ((Options*)opts)->cutoff = cutoff;
}

void loopmap_options_set_patience(loopmap_options* opts, int patience) {
    if (!opts || patience < 1) return;
    ((Options*)opts)->patience = patience;
}

void loopmap_options_set_decode_steps(loopmap_options* opts, const int* steps,
                                      int n) {
    if (!opts) return;
    Options* o = (Options*)opts;
    o->decode_steps.clear();
    if (!steps || n <= 0) return;
    for (int i = 0; i < n; i++) {
        if (steps[i] < 1) continue;
        o->decode_steps.push_back(steps[i]);
    }
}

void loopmap_ctx_set_max_steps(void* ctx, int max_steps) {
    if (!ctx || max_steps < 1) return;
    Ctx& c = *(Ctx*)ctx;
    c.ropts.max_steps = max_steps;
    if (c.owner) c.owner->set_max_steps(max_steps);
    if (c.cur) c.cur->set_max_steps(max_steps);
}

void loopmap_ctx_set_decode_steps(void* ctx, const int* steps, int n) {
    if (!ctx) return;
    Ctx& c = *(Ctx*)ctx;
    c.ropts.decode_steps.clear();
    if (steps && n > 0) {
        for (int i = 0; i < n; i++)
            if (steps[i] >= 1) c.ropts.decode_steps.push_back(steps[i]);
    }
    if (c.owner) c.owner->set_decode_steps(c.ropts.decode_steps);
    if (c.cur) c.cur->set_decode_steps(c.ropts.decode_steps);
}

void* loopmap_load(const char* gguf_path, const loopmap_options* opts) {
    g_last_error.clear();
    if (!gguf_path || !*gguf_path) {
        set_error("loopmap_load: NULL/empty gguf_path");
        return nullptr;
    }
    const Options o = opts ? *(const Options*)opts : Options();

    auto ctx = std::make_unique<Ctx>();
    ctx->model = loopmap::load_gguf(gguf_path);
    if (!ctx->model) {
        set_error(std::string("failed to load GGUF: ") + gguf_path);
        return nullptr;
    }
    loopmap::BackendOptions bo;
    bo.device = o.device;
    bo.cpu_threads = o.threads;
    bo.vulkan_f32_accuracy = o.f32_accuracy;
    // CUDA exact-F32 GEMM math is a separate policy from the graph kernel
    // profile: the CLI's --no-f32-accuracy arm keeps TF32 off for the FP32
    // fusion/head GEMMs (torch's own default allow_tf32=false), so the C API
    // must do the same. Tying it to !o.f32_accuracy made the C API fast arm
    // silently run TF32 while the CLI fast arm did not.
    bo.cuda_f32_accuracy = true;
    bo.cuda_tf32 = false;
    ctx->backend = loopmap::init_backend(bo);
    if (!ctx->backend.handle) {
        set_error("no ggml backend available");
        return nullptr;
    }
    ctx->ropts.f32_accuracy = o.f32_accuracy;
    ctx->ropts.max_steps = o.max_steps;
    ctx->ropts.cutoff = (float)o.cutoff;
    ctx->ropts.patience = o.patience;
    ctx->ropts.decode_steps = o.decode_steps;
    loopmap::ResolvedSchedule rs;
    std::string sched_err;
    if (!loopmap::resolve_schedule(
            o.sched, loopmap::backend_profile(ctx->backend.name), false, rs,
            &sched_err)) {
        set_error("invalid schedule options: " + sched_err);
        return nullptr;
    }
    ctx->ropts.memory_efficient = rs.memory_efficient;
    ctx->ropts.accelerated = rs.accelerated;
    ctx->ropts.accelerate_preset = rs.accelerate_preset;
    ctx->ropts.sparse_budget = (float)rs.sparse_budget;
    ctx->ropts.dense_token_threshold = rs.dense_token_threshold;
    ctx->ropts.min_sampled_keys = rs.min_sampled_keys;
    ctx->ropts.warm_start_kmeans = rs.warm_start_kmeans;
    ctx->ropts.accelerate_seed = rs.accelerate_seed;
    ctx->ropts.memory_preset = rs.memory_preset;
    ctx->ropts.chunk_tokens = rs.chunk_tokens;
    ctx->ropts.host_offload_above_patches = rs.host_offload_above_patches;
    ctx->ropts.quantize_weights = rs.quantize_weights;
    ctx->ropts.retained_outputs = rs.retained_outputs;
    ctx->image_size = o.image_size > 0 ? o.image_size
                                       : ctx->model->meta.image_resolution;
    ctx->resize_mode = o.resize_mode;
    return ctx.release();
}

void loopmap_ctx_free(void* ctx) { delete (Ctx*)ctx; }

int loopmap_run_frames(void* ctx, const float* frames_f32, int n_views,
                       int height, int width, loopmap_result* out) {
    g_last_error.clear();
    if (!ctx || !out) {
        set_error("loopmap_run_frames: NULL ctx/result");
        return -1;
    }
    Ctx& c = *(Ctx*)ctx;
    if (!frames_f32 || n_views < 1 || height < 1 || width < 1) {
        set_error("loopmap_run_frames: invalid frames/shape");
        return -1;
    }
    const double t0 = now_ms();
    loopmap::LoopMapRuntime* rt = get_runtime(c, n_views, height, width);
    if (!rt) {
        set_error("runtime construction failed (see stderr)");
        return -1;
    }
    loopmap::LoopMapOutputs o;
    if (!rt->run(frames_f32, o)) {
        set_error("inference failed (see stderr)");
        return -1;
    }
    if (fill_result(o, n_views, height, width, out) != 0) {
        loopmap_result_free(out);
        return -1;
    }
    fill_timings(o, 0.0, now_ms() - t0, &out->timings);
    return 0;
}

int loopmap_run_images(void* ctx, const loopmap_image_view* views, int n_views,
                       loopmap_result* out) {
    g_last_error.clear();
    if (!ctx || !out) {
        set_error("loopmap_run_images: NULL ctx/result");
        return -1;
    }
    Ctx& c = *(Ctx*)ctx;
    if (!views || n_views < 1) {
        set_error("loopmap_run_images: no views");
        return -1;
    }
    for (int i = 0; i < n_views; i++) {
        if (!views[i].data || views[i].width <= 0 || views[i].height <= 0) {
            set_error("loopmap_run_images: invalid view");
            return -1;
        }
    }
    const double t0 = now_ms();
    std::vector<float> frames;
    int H = 0, W = 0;
    if (!loopmap::load_images_official_views(views, n_views, c.image_size,
                                             c.model->meta.patch_size, frames,
                                             H, W, c.resize_mode)) {
        set_error("image preprocessing failed (see stderr)");
        return -1;
    }
    const double t_pre = now_ms() - t0;
    loopmap::LoopMapRuntime* rt = get_runtime(c, n_views, H, W);
    if (!rt) {
        set_error("runtime construction failed (see stderr)");
        return -1;
    }
    loopmap::LoopMapOutputs o;
    if (!rt->run(frames.data(), o)) {
        set_error("inference failed (see stderr)");
        return -1;
    }
    if (fill_result(o, n_views, H, W, out) != 0) {
        loopmap_result_free(out);
        return -1;
    }
    fill_timings(o, t_pre, now_ms() - t0, &out->timings);
    return 0;
}

int loopmap_run_frames_state(void* ctx, const float* frames_f32, int n_views,
                             int height, int width,
                             loopmap_loop_state** out_state,
                             loopmap_result* out) {
    g_last_error.clear();
    if (out_state) *out_state = nullptr;
    if (!ctx || !out) {
        set_error("loopmap_run_frames_state: NULL ctx/result");
        return -1;
    }
    if (!out_state)
        return loopmap_run_frames(ctx, frames_f32, n_views, height, width,
                                  out);
    Ctx& c = *(Ctx*)ctx;
    if (!frames_f32 || n_views < 1 || height < 1 || width < 1) {
        set_error("loopmap_run_frames_state: invalid frames/shape");
        return -1;
    }
    const double t0 = now_ms();
    loopmap::LoopMapRuntime* rt = get_runtime(c, n_views, height, width);
    if (!rt) {
        set_error("runtime construction failed (see stderr)");
        return -1;
    }
    auto state = std::make_unique<loopmap_loop_state>();
    loopmap::LoopMapOutputs o;
    if (!rt->run_state(frames_f32, &state->st, o)) {
        set_error("inference failed (see stderr)");
        return -1;
    }
    if (fill_result(o, n_views, height, width, out) != 0) {
        loopmap_result_free(out);
        return -1;
    }
    fill_timings(o, 0.0, now_ms() - t0, &out->timings);
    *out_state = state.release();
    return 0;
}

int loopmap_run_images_state(void* ctx, const loopmap_image_view* views,
                             int n_views, loopmap_loop_state** out_state,
                             loopmap_result* out) {
    g_last_error.clear();
    if (out_state) *out_state = nullptr;
    if (!ctx || !out) {
        set_error("loopmap_run_images_state: NULL ctx/result");
        return -1;
    }
    if (!out_state) return loopmap_run_images(ctx, views, n_views, out);
    Ctx& c = *(Ctx*)ctx;
    if (!views || n_views < 1) {
        set_error("loopmap_run_images_state: no views");
        return -1;
    }
    for (int i = 0; i < n_views; i++) {
        if (!views[i].data || views[i].width <= 0 || views[i].height <= 0) {
            set_error("loopmap_run_images_state: invalid view");
            return -1;
        }
    }
    const double t0 = now_ms();
    std::vector<float> frames;
    int H = 0, W = 0;
    if (!loopmap::load_images_official_views(views, n_views, c.image_size,
                                             c.model->meta.patch_size, frames,
                                             H, W, c.resize_mode)) {
        set_error("image preprocessing failed (see stderr)");
        return -1;
    }
    const double t_pre = now_ms() - t0;
    loopmap::LoopMapRuntime* rt = get_runtime(c, n_views, H, W);
    if (!rt) {
        set_error("runtime construction failed (see stderr)");
        return -1;
    }
    auto state = std::make_unique<loopmap_loop_state>();
    loopmap::LoopMapOutputs o;
    if (!rt->run_state(frames.data(), &state->st, o)) {
        set_error("inference failed (see stderr)");
        return -1;
    }
    if (fill_result(o, n_views, H, W, out) != 0) {
        loopmap_result_free(out);
        return -1;
    }
    fill_timings(o, t_pre, now_ms() - t0, &out->timings);
    *out_state = state.release();
    return 0;
}

int loopmap_resume_frames(void* ctx, loopmap_loop_state* state,
                          loopmap_result* out) {
    g_last_error.clear();
    if (!ctx || !state || !out) {
        set_error("loopmap_resume_frames: NULL ctx/state/result");
        return -1;
    }
    Ctx& c = *(Ctx*)ctx;
    const loopmap::LoopMapState& st = state->st;
    if (st.n_views < 1 || st.height < 1 || st.width < 1 ||
        st.steps_done < 1) {
        set_error("loopmap_resume_frames: invalid loop state");
        return -1;
    }
    const double t0 = now_ms();
    loopmap::LoopMapRuntime* rt = get_runtime(c, st.n_views, st.height,
                                              st.width);
    if (!rt) {
        set_error("runtime construction failed (see stderr)");
        return -1;
    }
    loopmap::LoopMapOutputs o;
    if (!rt->run_state(nullptr, &state->st, o)) {
        set_error("resume failed (see stderr)");
        return -1;
    }
    if (fill_result(o, st.n_views, st.height, st.width, out) != 0) {
        loopmap_result_free(out);
        return -1;
    }
    fill_timings(o, 0.0, now_ms() - t0, &out->timings);
    return 0;
}

int loopmap_loop_state_steps_done(const loopmap_loop_state* state) {
    return state ? state->st.steps_done : 0;
}
int loopmap_loop_state_stop_step(const loopmap_loop_state* state) {
    return state ? state->st.stop_step : 0;
}
int loopmap_loop_state_stopped(const loopmap_loop_state* state) {
    return state && state->st.stopped ? 1 : 0;
}
int loopmap_loop_state_save(const loopmap_loop_state* state,
                            const char* path) {
    g_last_error.clear();
    if (!state || !path || !*path) {
        set_error("loopmap_loop_state_save: NULL state/path");
        return -1;
    }
    if (!loopmap::save_loopmap_state(state->st, path)) {
        set_error("failed to save loop state");
        return -1;
    }
    return 0;
}
loopmap_loop_state* loopmap_loop_state_load(const char* path) {
    g_last_error.clear();
    if (!path || !*path) {
        set_error("loopmap_loop_state_load: NULL/empty path");
        return nullptr;
    }
    auto state = std::make_unique<loopmap_loop_state>();
    if (!loopmap::load_loopmap_state(path, state->st)) {
        set_error("failed to load loop state");
        return nullptr;
    }
    return state.release();
}
void loopmap_loop_state_free(loopmap_loop_state* state) { delete state; }

int loopmap_patch_size(void* ctx) {
    if (!ctx) return 0;
    return ((Ctx*)ctx)->model->meta.patch_size;
}

int loopmap_default_image_size(void* ctx) {
    if (!ctx) return 0;
    return ((Ctx*)ctx)->model->meta.image_resolution;
}

void loopmap_result_free(loopmap_result* r) {
    if (!r) return;
    if (r->passes) {
        for (int i = 0; i < r->n_passes; i++) {
            loopmap_pass& p = r->passes[i];
            free((void*)p.pose_enc);
            free((void*)p.camera_to_world);
            free((void*)p.intrinsics);
            free((void*)p.depth);
            free((void*)p.points);
        }
        free(r->passes);
    }
    free((void*)r->signals);
    memset(r, 0, sizeof(*r));
}

const char* loopmap_last_error(void) { return g_last_error.c_str(); }

int loopmap_device_count(void) { return loopmap::backend_device_count(); }

const loopmap_device_info* loopmap_device_at(int index) {
    const loopmap::DeviceEntry* e = loopmap::backend_device_at(index);
    if (!e) return nullptr;
    // The C struct borrows the entry's stable strings; a small static pool
    // keeps the (id, label, is_default) triples alive for the process.
    static std::vector<loopmap_device_info> pool;
    static std::vector<std::string> ids, labels;
    if (pool.size() < (size_t)loopmap::backend_device_count()) {
        const int n = loopmap::backend_device_count();
        pool.resize(n);
        ids.resize(n);
        labels.resize(n);
        for (int i = 0; i < n; i++) {
            const loopmap::DeviceEntry* d = loopmap::backend_device_at(i);
            ids[i] = d ? d->id : "";
            labels[i] = d ? d->label : "";
            pool[i].id = ids[i].c_str();
            pool[i].label = labels[i].c_str();
            pool[i].is_default = d && d->is_default ? 1 : 0;
        }
    }
    if (index < 0 || (size_t)index >= pool.size()) return nullptr;
    return &pool[index];
}

const char* loopmap_auto_device_order(void) {
    return loopmap::backend_auto_device_order();
}

int loopmap_device_available(const char* device) {
    return loopmap::backend_device_available(device);
}

int loopmap_warmup_backend(const char* device) {
    g_last_error.clear();
    loopmap::BackendOptions bo;
    bo.device = (device && *device) ? device : "auto";
    loopmap::Backend b = loopmap::init_backend(bo);
    if (!b.handle) {
        set_error("no ggml backend available");
        return -1;
    }
    return 0;
}

}  // extern "C"
