// ----------------------------------------------------------------------------
// loopmap C ABI — integration surface for host applications (plugins, Python
// bindings, the AICore-style host contract). Opaque contexts, explicit
// options, typed results with release functions, thread-local last_error,
// borrowed stride-aware image views, and NO environment variables for logic
// control. No STL, Qt, OpenCV, exceptions or ggml types cross this boundary.
//
// LoopMap is a RECURRENT model: one call runs encode once, then K refinement
// passes, and decodes only the passes the caller asked for. The result
// therefore carries several decoded passes plus the stopping rule's state
// (K_stop, whether it fired, the per-transition signals).
// ----------------------------------------------------------------------------
#ifndef LOOPMAP_CAPI_H
#define LOOPMAP_CAPI_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(LOOPMAP_SHARED)
#ifdef LOOPMAP_BUILD
#define LOOPMAP_CAPI __declspec(dllexport)
#else
#define LOOPMAP_CAPI __declspec(dllimport)
#endif
#elif defined(LOOPMAP_BUILD)
#define LOOPMAP_CAPI __attribute__((visibility("default")))
#else
#define LOOPMAP_CAPI
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Binary contract of this header. The implementation returns it; bump when
 * any struct layout or function signature changes. */
#define LOOPMAP_CAPI_ABI_VERSION 1
LOOPMAP_CAPI int loopmap_abi_version(void);

/* ---- borrowed image view (layout-compatible with AICore's
 * aicore_image_view: a host adapter can convert field by field) ---- */

typedef enum loopmap_image_format {
    LOOPMAP_IMAGE_RGB8 = 1,
    LOOPMAP_IMAGE_RGBA8 = 2,
    LOOPMAP_IMAGE_GRAY8 = 3,
    LOOPMAP_IMAGE_BGR8 = 4,
    LOOPMAP_IMAGE_BGRA8 = 5
} loopmap_image_format;

typedef struct loopmap_image_view {
    const uint8_t* data;        /* borrowed, read-only, alive for the call */
    int32_t width;
    int32_t height;
    size_t row_stride_bytes;    /* bytes between consecutive rows */
    loopmap_image_format format;
} loopmap_image_view;

/* ---- options (opaque, heap-allocated, value semantics; all setters are
 * no-ops on NULL and ignore invalid values, keeping the previous state) ---- */

typedef struct loopmap_options loopmap_options;

LOOPMAP_CAPI loopmap_options* loopmap_options_new(void);
LOOPMAP_CAPI void loopmap_options_free(loopmap_options* opts);

/* "auto|cpu|cuda|vulkan|metal" or an instance name such as "CUDA0".
 * NULL/empty keeps the current value. "auto" picks the first available
 * compiled-in backend (CUDA -> Metal -> Vulkan -> CPU). */
LOOPMAP_CAPI void loopmap_options_set_device(loopmap_options* opts,
                                             const char* device);
/* 0 = backend default thread count (CPU backend only). */
LOOPMAP_CAPI void loopmap_options_set_threads(loopmap_options* opts,
                                              int n_threads);
/* Preprocess target before inference. 0 (the default) uses the checkpoint's
 * nominal resolution (loopmap_default_image_size, 512 for the released
 * checkpoint). For the default "strict"/"stretch" modes this is the target
 * long side; for the legacy "balanced"/"max_size" modes it is the
 * MapAnything/VGGT image_resolution. It must be a positive multiple of the
 * patch size (loopmap_patch_size), otherwise preprocessing fails. */
LOOPMAP_CAPI void loopmap_options_set_image_size(loopmap_options* opts,
                                                 int image_size);
/* Image preprocessing mode:
 *   "strict" (default): loopmap.inference.load_images semantics (EXIF
 *       orientation, long-side grid from the first image, 1% aspect check);
 *   "stretch": same grid rules, mixed aspect ratios allowed;
 *   "balanced"/"max_size": legacy MapAnything/VGGT-style preprocessing
 *       (token-area target + center crop + white padding).
 * NULL/empty keeps the current value. Only affects the image-view entry
 * point; loopmap_run_frames / --bin bypass preprocessing. */
LOOPMAP_CAPI void loopmap_options_set_resize_mode(loopmap_options* opts,
                                                  const char* mode);
/* F32-accuracy graph profile for the GPU backends (default 1, torch parity):
 * disables ggml-vulkan's fp16/coop-mat shader paths and selects the exact
 * attention/staging path on CUDA. CUDA exact-FP32 cuBLAS math is a separate
 * policy pinned on by default (TF32 off, matching torch's default); this
 * option does not enable TF32. Consumed once at the first backend device
 * init; 0 opts into the fast (F16) kernels. */
LOOPMAP_CAPI void loopmap_options_set_f32_accuracy(loopmap_options* opts,
                                                   int enable);

/* Unified inference schedules (upstream loopmap 08f4522 + 7b8a2a7; Python
 * tree synced through upstream main 7b8a2a7).
 *   accelerate: "auto" (default) | "balanced" | "sparse" | "low_vram" | "off"
 *       On a GPU/accelerator backend (CUDA / Vulkan / Metal) "auto" resolves
 *       to "balanced" (native fast path + hybrid dense/ASAP3R sampled global
 *       attention); on CPU it resolves to "off". Upstream 7b8a2a7 allows
 *       explicit presets on CPU through its portable PyTorch backend; the
 *       native C++ accelerated path is the equivalent and is allowed on CPU
 *       for explicit presets.
 *   accelerate_backend: "auto" (default) | "triton" | "pytorch"
 *       Mirrors upstream AcceleratedInference.backend. The native ggml runtime
 *       has one accelerated implementation, so "auto"/"pytorch" resolve to
 *       "native" on every backend. "triton" is accepted only on the
 *       CUDA/ROCm/XPU-class GPU backends (CUDA/Vulkan) and rejected on CPU and
 *       Metal (Apple Silicon, the native counterpart of upstream MPS).
 *   memory_efficient: "auto" (default) | "on" | "offload" | "low_vram" | "off"
 *       On CUDA/Vulkan "auto" uses 65,536-token chunks, host offload above
 *       1,000,000 patches and W8A16 trunk weight quantization (16,384 /
 *       250,000 with accelerate low_vram). On Metal (Apple Silicon unified
 *       memory, upstream MPS policy) "auto" keeps the chunk sizes and W8A16
 *       but disables host offload for balanced and low_vram pairings. On CPU
 *       single-process "auto" resolves to "off"; CPU sequence_parallel to
 *       "on". All three explicit modes are implemented: "on" keeps
 *       x_0/latent/taps on device, "offload" moves them to host, and
 *       "low_vram" combines chunk 16384 with offload above 250,000 patches.
 *   quantize_weights: per-channel INT8 trunk weights (W8A16) on accelerator
 *       (GPU) memory-efficient models; 1 requests on (still requires a GPU
 *       backend and memory_efficient enabled), 0 disables
 *       (--no-quantize-weights).
 *       Fast CUDA/Vulkan keep the INT8 values resident as ggml Q8_0 blocks
 *       and dequantize on the fly; parity keeps F32 staging. CUDA's exact
 *       fast path dequantizes through cuBLAS (the runtime sets
 *       LOOPMAP_CUDA_FORCE_CUBLAS); LOOPMAP_W8A16_MMQ=1 selects the faster
 *       native q8_1-activation MMQ arm. Default follows the memory preset.
 * Invalid values are ignored (keeping the previous option state). */
LOOPMAP_CAPI void loopmap_options_set_accelerate(loopmap_options* opts,
                                                 const char* preset);
LOOPMAP_CAPI void loopmap_options_set_accelerate_backend(
    loopmap_options* opts, const char* backend);
LOOPMAP_CAPI void loopmap_options_set_memory_efficient(
    loopmap_options* opts, const char* preset);
LOOPMAP_CAPI void loopmap_options_set_quantize_weights(loopmap_options* opts,
                                                       int enable);
/* Explicit C++ overrides of the resolved AcceleratedInference fields. */
LOOPMAP_CAPI void loopmap_options_set_accelerate_budget(loopmap_options* opts,
                                                        double budget);
LOOPMAP_CAPI void loopmap_options_set_accelerate_dense_token_threshold(
    loopmap_options* opts, int tokens);
LOOPMAP_CAPI void loopmap_options_set_accelerate_min_sampled_keys(
    loopmap_options* opts, int min_keys);
LOOPMAP_CAPI void loopmap_options_set_accelerate_warm_start_kmeans(
    loopmap_options* opts, int enable);
LOOPMAP_CAPI void loopmap_options_set_accelerate_seed(loopmap_options* opts,
                                                      int seed);
/* Explicit C++ overrides of the resolved memory schedule fields. */
LOOPMAP_CAPI void loopmap_options_set_chunk_tokens(loopmap_options* opts,
                                                   int chunk_tokens);
LOOPMAP_CAPI void loopmap_options_set_host_offload_above_patches(
    loopmap_options* opts, int patches);
/* Retained cached outputs: -1 auto (upstream: dense only on endpoint/decode
 * passes), 0 dense, 1 camera, 2 none. */
LOOPMAP_CAPI void loopmap_options_set_retained_outputs(loopmap_options* opts,
                                                       int mode);

/* ---- the refinement loop (loopmap.models.adaptive_stopping) ---- */
/* Upper bound on the refinement passes (default 32, >= 1). */
LOOPMAP_CAPI void loopmap_options_set_max_steps(loopmap_options* opts,
                                                int max_steps);
/* Latent-token RMSE cutoff (default 0.2, finite and >= 0). 0 never fires,
 * i.e. exactly max_steps passes — the fixed-budget mode. Non-finite values
 * are ignored. */
LOOPMAP_CAPI void loopmap_options_set_cutoff(loopmap_options* opts,
                                             double cutoff);
/* Consecutive transitions below the cutoff required to stop (default 1). */
LOOPMAP_CAPI void loopmap_options_set_patience(loopmap_options* opts,
                                               int patience);
/* Extra passes to decode besides K_stop; every entry must lie in
 * [1, max_steps]. The loop then runs until every requested pass is decoded
 * and the rule has decided. n <= 0 or a NULL array clears the list. */
LOOPMAP_CAPI void loopmap_options_set_decode_steps(loopmap_options* opts,
                                                   const int* steps, int n);

/* ---- context lifecycle ---- */

/* Load a GGUF checkpoint (general.architecture must be "loopmap"). The
 * checkpoint's mean/std travels in the GGUF and is applied as the first graph
 * op. NULL on failure (see loopmap_last_error). opts may be NULL. */
LOOPMAP_CAPI void* loopmap_load(const char* gguf_path,
                                const loopmap_options* opts);
/* Contexts are not thread-safe: serialize run calls (one worker at a time);
 * distinct contexts may run concurrently. */
LOOPMAP_CAPI void loopmap_ctx_free(void* ctx);

/* ---- inference ---- */

/* Wall-clock timings (semantics follow AICore's pipeline timings:
 * preprocess = decode/resize/normalize + graph-input preparation;
 * inference = input upload + graph execution + readback; postprocess =
 * typed-result construction; e2e = entry until the result is ready). */
typedef struct loopmap_timings {
    double preprocess_ms;
    double inference_ms;
    double postprocess_ms;
    double e2e_ms;
} loopmap_timings;

/* One decoded refinement pass. Every pointer is malloc'd by the library and
 * released by loopmap_result_free. */
typedef struct loopmap_pass {
    int32_t step;                /* the pass index K (1-based) */
    const float* pose_enc;       /* [n*9]  T(3) quat xyzw(4) FoV(2) */
    const float* camera_to_world;/* [n*16] row-major, relative to view 0 */
    const float* intrinsics;     /* [n*9]  row-major pinhole K */
    const float* depth;          /* [n*H*W] z-depth */
    const float* points;         /* [n*H*W*3] world points (view-0 frame) */
} loopmap_pass;

/* Typed result of one refinement loop. */
typedef struct loopmap_result {
    int32_t n_views;
    int32_t height;              /* processed geometry (dense outputs) */
    int32_t width;
    const char* architecture;    /* "loopmap"; owned by the context */
    loopmap_timings timings;

    int32_t stop_step;           /* K_stop: max_steps when the rule never fired */
    int32_t stopped;             /* 1 when the rule fired */
    int32_t executed_steps;      /* passes actually run */
    int32_t n_signals;           /* evaluated transitions (pass 2 on) */
    const float* signals;        /* [n_signals] */
    int32_t n_passes;            /* decoded passes (K_stop + decode_steps) */
    loopmap_pass* passes;        /* [n_passes], ascending step */
} loopmap_result;

/* Inference from preprocessed frames — the bit-exact parity path (same
 * contract as the CLI --bin feed): frames_f32 is n*3*H*W floats in [0,1],
 * torch (n,3,H,W) order, H and W multiples of the patch size. The result's
 * height/width echo H/W. Returns 0 ok, -1 error (loopmap_last_error). */
LOOPMAP_CAPI int loopmap_run_frames(void* ctx, const float* frames_f32,
                                    int n_views, int height, int width,
                                    loopmap_result* out);

/* Inference from DECODED images (borrowed views). Runs the selected
 * preprocessing mode inside (default "strict" mirrors
 * loopmap.inference.load_images up to the stb-vs-PIL resampler; legacy
 * "balanced"/"max_size" are MapAnything/VGGT-style). For bit-exact parity
 * with loopmap.inference.load_images use loopmap_run_frames. n_views >= 1;
 * every view must be non-NULL with positive dimensions. Returns 0 ok, -1
 * error (loopmap_last_error). */
LOOPMAP_CAPI int loopmap_run_images(void* ctx,
                                    const loopmap_image_view* views,
                                    int n_views,
                                    loopmap_result* out);

/* Model metadata needed by hosts to pick a sane input size: the patch size
 * (16 for LoopMap) and the checkpoint's default preprocessing resolution. */
LOOPMAP_CAPI int loopmap_patch_size(void* ctx);
LOOPMAP_CAPI int loopmap_default_image_size(void* ctx);

/* Releases buffers owned by a result. Safe on NULL. */
LOOPMAP_CAPI void loopmap_result_free(loopmap_result* r);

/* ---- refinement-loop continuation (loopmap.inference.LoopState) ----
 *
 * Mirrors LoopMapper.loop(..., return_state=True / resume=state) and
 * continue_loop(). A state is an opaque in-process handle (or a file snapshot
 * via save/load) holding the image encoding, the latent state, the stopping
 * rule and its signal history. It must be continued with the same model,
 * backend/profile/schedule settings and stopping rule; the context supplies
 * the new max_steps bound (via loopmap_ctx_set_max_steps or a fresh context),
 * which must exceed state->steps_done. A continuation updates the state in
 * place and its result carries only the passes decoded by this call (K_stop is
 * still reported in stop_step if an earlier call decoded it). */
typedef struct loopmap_loop_state loopmap_loop_state;

/* Like loopmap_run_frames, optionally returning the loop state in
 * *out_state (newly allocated; free with loopmap_loop_state_free). If
 * out_state is NULL this behaves exactly like loopmap_run_frames. */
LOOPMAP_CAPI int loopmap_run_frames_state(void* ctx, const float* frames_f32,
                                          int n_views, int height, int width,
                                          loopmap_loop_state** out_state,
                                          loopmap_result* out);
/* Like loopmap_run_images, optionally returning the loop state. */
LOOPMAP_CAPI int loopmap_run_images_state(
    void* ctx, const loopmap_image_view* views, int n_views,
    loopmap_loop_state** out_state, loopmap_result* out);
/* Continue a kept state. Frames/images are not passed again (the state holds
 * the encoding). The context's max_steps / decode_steps define the new bound
 * and extra decoded passes; its backend/profile/schedule settings and the
 * state's stopping rule must match. Returns 0 ok, -1 error. */
LOOPMAP_CAPI int loopmap_resume_frames(void* ctx, loopmap_loop_state* state,
                                       loopmap_result* out);

/* Update the refinement budget / extra decoded passes on an existing
 * context (all runtimes it owns are updated; no graph rebuild). For a fresh
 * run max_steps >= 1; decode_steps entries are validated at run time. */
LOOPMAP_CAPI void loopmap_ctx_set_max_steps(void* ctx, int max_steps);
LOOPMAP_CAPI void loopmap_ctx_set_decode_steps(void* ctx, const int* steps,
                                               int n);

/* State accessors / persistence. */
LOOPMAP_CAPI int loopmap_loop_state_steps_done(
    const loopmap_loop_state* state);
LOOPMAP_CAPI int loopmap_loop_state_stop_step(
    const loopmap_loop_state* state);
LOOPMAP_CAPI int loopmap_loop_state_stopped(
    const loopmap_loop_state* state);
/* Binary snapshot (little-endian, version 1); returns 0 ok, -1 error. */
LOOPMAP_CAPI int loopmap_loop_state_save(const loopmap_loop_state* state,
                                         const char* path);
LOOPMAP_CAPI loopmap_loop_state* loopmap_loop_state_load(const char* path);
LOOPMAP_CAPI void loopmap_loop_state_free(loopmap_loop_state* state);

/* ---- diagnostics ---- */

/* Last error on the calling thread (empty string when none). The pointer
 * stays valid until the next loopmap call on that thread. */
LOOPMAP_CAPI const char* loopmap_last_error(void);

/* ---- backend/device enumeration (for UI dropdowns) ---- */

typedef struct {
    const char* id;      /* device string accepted by options_set_device */
    const char* label;   /* human-readable */
    int is_default;      /* 1 for the "auto" entry */
} loopmap_device_info;

/* Number of discovered devices plus the synthetic "auto" entry (>= 1). */
LOOPMAP_CAPI int loopmap_device_count(void);
/* Device info at 0-based index; NULL when out of range. Pointers are valid
 * for the lifetime of the process. */
LOOPMAP_CAPI const loopmap_device_info* loopmap_device_at(int index);
/* Human-readable auto-pick order, e.g. "CUDA -> Vulkan -> CPU". */
LOOPMAP_CAPI const char* loopmap_auto_device_order(void);
/* 1 when the requested device resolves to an available backend. */
LOOPMAP_CAPI int loopmap_device_available(const char* device);
/* Lightweight backend registration + device verification; call on the UI
 * thread before spawning a worker. Returns 0 ok, -1 unavailable. */
LOOPMAP_CAPI int loopmap_warmup_backend(const char* device);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* LOOPMAP_CAPI_H */
