// LoopMap compute graph for ggml.
//
// Layout contract (patch 16, the released checkpoint):
//   images:   {W, H, 3, S}  f32 in [0, 1]; the ImageNet mean/std of the
//             DINOv3 encoder is applied as the first graph op
//   tokens:   {C, T, S}  f32, C contiguous per token
//   attention q/k/v: {dh, nh, T, B} views of the qkv projection, permuted to
//             {dh, T, nh, B} for ggml_flash_attn_ext (no mask)
//   rope:     axial 2D rope with normalized coords; per-token cos/sin rows
//             [dh] are precomputed on the host (identity rows for the
//             camera/register/cls/storage prefix) and fed as {dh, nh, T, S}
//   feature maps: {W', H', C', B} as required by ggml_conv_2d
//
// The graphs are rebuilt whenever (S, H, W) changes; weights are staged once.
//
// Output contract (the official python API's Reconstruction):
//   pose_enc {S, 9}      translation(3) + quaternion(4, xyzw) + FoV(2)
//   camera_to_world {S, 4, 4} row-major, OpenCV axes, RELATIVE TO VIEW 0
//   intrinsics {S, 3, 3} row-major, zero skew, principal point (W/2, H/2)
//   depth {S, H, W}      z-depth, exp of the dense head's logits
//   points {S, H, W, 3}  world points in the same frame as the cameras
#pragma once

#include "backend.hpp"
#include "gguf_loader.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace loopmap {

class SpComm;

// Multi-process sequence-parallel rank configuration (ParallelLoopMapper
// equivalent). rank < 0 means off: the normal single-process schedule is
// used, or the in-process sequence_parallel schedule when
// RuntimeOptions::sequence_parallel > 1.
struct SpRankConfig {
    int rank = -1;
    int world_size = 0;
    int global_views = 0;
    int offset = 0;               // global index of this rank's first view
    std::vector<int> view_counts;  // contiguous split over world_size
    SpComm* comm = nullptr;        // non-owning; must outlive the runtime
};

// Explicit runtime switches. Everything that used to travel through
// environment variables goes through this struct, so behavior is
// reproducible from the call site alone.
struct RuntimeOptions {
    // Stage-dump directory (only effective in builds compiled with
    // LOOPMAP_ENABLE_DUMP=ON). "" = off.
    std::string dump_dir;
    // Optional path PREFIX for ggml_graph_dump_dot: PREFIX.encode / .refine /
    // .decode are written. "" = off.
    std::string dot_path;
    // F32-accuracy attention: build attention from explicit F32
    // softmax/matmul ops instead of ggml_flash_attn_ext (whose CUDA kernels
    // convert F32 K/V to F16 — ~5e-4 relative per call, amplified through 24
    // aggregator blocks x K passes). CPU/Vulkan flash is already F32-exact.
    bool f32_accuracy = false;

    // ---- the adaptive stopping rule (loopmap.models.adaptive_stopping) ----
    // signal = camera-token RMSE mean + patch-token RMSE mean between
    // consecutive latent states; stop at the first pass whose signal stays
    // below `cutoff` for `patience` transitions, else at `max_steps`.
    float cutoff = 0.2f;
    int patience = 1;
    int max_steps = 32;
    // Extra passes to decode (each in [1, max_steps]); K_stop is always
    // decoded.
    std::vector<int> decode_steps;

    // ---- memory-efficient schedule (loopmap.models.memory_efficient_inference) ----
    // Same arithmetic in a chunked schedule: encoding, fusion and the frame
    // blocks run over chunks of WHOLE frames targeting `chunk_tokens` tokens;
    // a global block first projects/normalizes every key and value, then
    // finishes at most `chunk_tokens` queries per sample at a time; register
    // blocks still see every camera/register token at once.
    bool memory_efficient = false;
    // Target rows per chunk (>= 8192, the python MIN_CHUNK_TOKENS: below that
    // GEMM/flash heuristics pick other kernels than the unchunked call).
    // <= 0 is the upstream unchunked_memory_for_tokens sentinel: the runtime
    // expands it to max(8192, local tokens) at init (single tile).
    int chunk_tokens = 65536;
    // Total patches above which x_0, the latent and the dense taps live in
    // host memory and move to the device one chunk at a time (-1 = never).
    int host_offload_above_patches = -1;
    // Which cached layers a refinement step keeps: 0 = all four (dense head),
    // 1 = the final layer's camera/register tokens (camera head), 2 = none,
    // -1 = upstream automatic schedule: dense on passes that can be an
    // endpoint or are decoded, none otherwise (when accelerated or
    // memory-efficient inference is active).
    int retained_outputs = -1;
    // Per-channel symmetric INT8 trunk weight quantization (W8A16,
    // loopmap.models.weight_quantization): applies to the image_encoder and
    // aggregator linears (bb.blocks.*, agg.frame.*, agg.inter.*). Resolved by
    // schedule resolution (default on for GPU memory-efficient models) and
    // applied at weight staging.
    bool quantize_weights = false;

    // ---- accelerated inference (loopmap.models.accelerated) ----
    // Native ggml fast path + hybrid dense/sparse global attention
    // (AcceleratedInference). The preset name/config fields mirror the
    // upstream dataclass; when the global token count exceeds
    // dense_token_threshold (or dense_token_threshold == 0, or the preset is
    // low_vram/sparse), global inter-frame blocks use ASAP3R-style clustered
    // importance-sampled attention with warm-started k-means centroids.
    bool accelerated = false;
    std::string accelerate_preset = "off";
    float sparse_budget = 0.01f;
    int dense_token_threshold = 53248;
    int min_sampled_keys = 2560;
    bool warm_start_kmeans = true;
    int accelerate_seed = 31;
    // Resolved memory preset name (for state/settings comparison); "off",
    // "on", "offload", "low_vram", "balanced-auto".
    std::string memory_preset = "off";

    // ---- sequence-parallel schedule (loopmap.models.sequence_parallel_inference) ----
    // Number of ranks the views are split across (1 = off). Each rank owns a
    // contiguous slice of the views and one ggml backend; the global block
    // exchanges K/V between ranks, the register block and the camera head
    // gather every camera/register token, the dense decode stays local.
    // Sequence-parallel rides on the memory-efficient schedule (the python
    // forces MemoryEfficientInference when sequence_parallel is set).
    int sequence_parallel = 1;
    // How the peers' backends are created (same device + accuracy profile as
    // the driving runtime). Only read when sequence_parallel > 1.
    BackendOptions backend_opts;

    // ---- multi-process distributed sequence-parallel (run_rank) ----
    // Set by the SpRankConfig constructor. Each process owns one rank's views
    // and one ggml backend; collectives go through SpComm. n_views passed to
    // that constructor is the GLOBAL view count.
    SpRankConfig distributed;
};

// One decoded pass.
struct LoopMapPass {
    std::vector<float> pose_enc;         // {S, 9}
    std::vector<float> camera_to_world;  // {S, 4, 4} row-major, rel. to view 0
    std::vector<float> intrinsics;       // {S, 3, 3} row-major
    std::vector<float> depth;            // {S, H, W}
    std::vector<float> points;           // {S, H, W, 3}
};

struct LoopMapOutputs {
    // pass index -> decoded result. On a fresh call it contains K_stop (and
    // every pass in RuntimeOptions::decode_steps); a continued loop returns
    // only the passes decoded by that call (K_stop is still reported in
    // stop_step if an earlier call decoded it).
    std::map<int, LoopMapPass> passes;
    // The adaptive endpoint: the first pass at which the rule fired
    // (max_steps when it never did), whether it fired, the passes actually
    // executed, and the evaluated signals (pass 2 on, while undecided).
    // The signal history is cumulative across loop continuations, matching
    // loopmap.inference.LoopResult.signals.
    int stop_step = 0;
    bool stopped = false;
    int executed_steps = 0;
    std::vector<float> signals;
    // Geometry of the dense outputs (the pixel-shuffle head returns the input
    // resolution).
    int out_h = 0;
    int out_w = 0;
    // wall-clock timings (ms) filled by run(): "build_graphs", "encode",
    // "refine_total", "decode_total", "inference_total".
    std::map<std::string, double> timing_ms;
    // Resident weight accounting: total staged backend buffer, the W8A16 trunk
    // bytes actually staged as INT8, and the F16-equivalent size of those
    // weights (so hosts can quantify the saving without parsing logs).
    size_t weights_buffer_bytes = 0;
    size_t w8a16_resident_bytes = 0;
    size_t w8a16_f16_bytes = 0;
    // Device free/total memory sampled after graph construction (0/0 when the
    // backend does not report it). The difference between the W8A16 and
    // --no-quantize-weights runs is the realized VRAM saving.
    size_t device_free_bytes = 0;
    size_t device_total_bytes = 0;
    // Per-iteration timed inference totals recorded by the CLI `--repeats`
    // loop (empty for one-shot/batch calls), so benchmark harnesses can
    // quote the same steady-state P50 the fleet protocol uses.
    std::vector<double> iterations_ms;

    const LoopMapPass* primary() const {
        auto it = passes.find(stop_step);
        return it == passes.end() ? nullptr : &it->second;
    }
};

// Accelerated sparse attention session (loopmap AcceleratedSession): the
// pass counter and the per-global-layer k-means centroids reused as the
// warm-start initialisation on passes >= 2. One session per runtime/rank;
// `centroids[layer]` is empty when the layer never ran sparse attention.
struct SparseSessionState {
    int step = 0;
    std::vector<std::vector<float>> centroids;  // [layer][nh*G*dh] fp32
};

// Everything a refinement loop needs to continue (loopmap.inference.LoopState).
// `passed` to run_state() with steps_done > 0 continues that loop; on a fresh
// call run_state() fills it. x0/latent are host copies of the encoded original
// tokens and the latent state after steps_done passes, in the runtime's
// [C, Nagg, views] order.
struct LoopMapState {
    int n_views = 0;
    int height = 0;
    int width = 0;
    int steps_done = 0;
    int stop_step = 0;
    bool stopped = false;
    int consecutive_hits = 0;
    float cutoff = 0.2f;
    int patience = 1;
    std::vector<float> signals;
    std::vector<float> x0;
    std::vector<float> latent;
    // Settings signature (the C++ analogue of LoopMapper._state_settings);
    // a resumed loop must keep them.
    int embed_dim = 0;
    int patch_size = 0;
    bool f32_accuracy = false;
    bool memory_efficient = false;
    int parallel_ranks = 1;  // sequence_parallel P (1 = off)
    int chunk_tokens = 0;
    int host_offload_above_patches = -1;
    int retained_outputs = 0;
    // Accelerated / W8A16 settings (LoopMapper._state_settings).
    bool accelerated = false;
    std::string accelerate_preset = "off";
    float sparse_budget = 0.01f;
    int dense_token_threshold = 53248;
    int min_sampled_keys = 2560;
    bool warm_start_kmeans = true;
    int accelerate_seed = 31;
    std::string memory_preset = "off";
    bool quantize_weights = false;
    std::string backend;
    // Accelerated sparse-attention session(s) (one per rank; empty without
    // sparse attention).
    std::vector<SparseSessionState> sparse_sessions;
};

bool save_loopmap_state(const LoopMapState& state, const std::string& path);
bool load_loopmap_state(const std::string& path, LoopMapState& state);

class LoopMapRuntime {
   public:
    // Does not take ownership of the GGUFModel; it must outlive the runtime.
    LoopMapRuntime(const GGUFModel& model, Backend backend, int n_views,
                   int height, int width,
                   const RuntimeOptions& opts = RuntimeOptions());
    // Multi-process sequence-parallel rank runtime: n_views is the GLOBAL
    // view count; sp carries this process's rank slice and transport.
    LoopMapRuntime(const GGUFModel& model, Backend backend, int n_views,
                   int height, int width, const RuntimeOptions& opts,
                   const SpRankConfig& sp);
    // Another view count / resolution on the SAME staged weights: the graphs
    // are built anew, the weight buffer of `weights` is shared, not copied.
    // `weights` must be valid and outlive this runtime.
    LoopMapRuntime(const LoopMapRuntime& weights, int n_views, int height,
                   int width, const RuntimeOptions& opts = RuntimeOptions());
    ~LoopMapRuntime();

    // images_f32: S*3*H*W floats in [0,1], torch (S,3,H,W) order.
    // Returns false and logs on failure.
    bool run(const float* images_f32, LoopMapOutputs& out);

    // Fresh loop (state->steps_done == 0) or continuation (state->steps_done >
    // 0, images_f32 must be NULL) that also fills/updates `state`. Mirrors
    // LoopMapper.loop(..., return_state=True / resume=state): a continuation
    // uses the stopping rule saved in `state`, the runtime's max_steps as the
    // new bound (must exceed steps_done), and runs every pass up to
    // max_steps (decoding the new last pass, and K_stop if the rule fires).
    bool run_state(const float* images_f32, LoopMapState* state,
                   LoopMapOutputs& out);

    // Distributed sequence-parallel rank execution. Rank 0 passes the full
    // global images_f32 ((S,3,H,W), torch order) on a fresh loop (or NULL when
    // resuming) plus the LoopMapState when requested; every other rank passes
    // (NULL, NULL, out). All ranks must call it concurrently after collecting
    // on sp.comm; rank 0's out/state carry the full result.
    bool run_rank(const float* images_f32, LoopMapState* state,
                  LoopMapOutputs& out);

    // Update the refinement budget / extra decoded passes on an existing
    // runtime (the C API exposes these as ctx setters). No graph rebuild.
    void set_max_steps(int max_steps);
    void set_decode_steps(const std::vector<int>& steps);

    // False when construction failed (unknown architecture / init error);
    // run() would return false as well.
    bool valid() const { return impl_ != nullptr; }

    int n_views() const { return s_; }
    int height() const { return h_; }
    int width() const { return w_; }

    // The LoopMap builder (registered as "loopmap"). Kept public so the
    // registry's dynamic_cast target is nameable.
    struct Impl;

   private:
    std::unique_ptr<Impl> impl_;
    int s_ = 0, h_ = 0, w_ = 0;
};

}  // namespace loopmap
