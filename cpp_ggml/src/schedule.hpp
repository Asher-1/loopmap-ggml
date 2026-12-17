// Unified inference-schedule presets (upstream loopmap 08f4522):
//   accelerate:       auto | balanced | sparse | low_vram | off
//   memory_efficient: auto | on | offload | low_vram | off
// plus the per-channel INT8 trunk quantization ("W8A16") switch and the
// explicit C++ extensions (budget / dense threshold / sampled-key floor /
// warm-start / seed / chunk size / offload threshold).
//
// The resolver mirrors loopmap.models.accelerated.resolve_accelerated,
// loopmap.models.memory_efficient_inference.resolve_memory_efficient and
// LoopMapper.__init__'s W8A16 construction rules, with one C++ difference:
// ggml has no Triton dependency and every GPU backend (CUDA / Vulkan / Metal)
// runs the native accelerated path, so "auto" acceleration resolves on any
// GPU backend and stays off on CPU.
#pragma once

#include <limits>
#include <string>

namespace loopmap {

struct ScheduleOptions {
    // User-facing presets (same names as the Python CLI).
    std::string accelerate = "auto";
    std::string memory_efficient = "auto";
    // Tri-state: -1 = follow the memory preset (default true on GPU), 0 = off
    // (--no-quantize-weights), 1 = request on.
    int quantize_weights = -1;

    // Optional explicit overrides of the resolved AcceleratedInference fields.
    // Sentinels keep "unset" distinct from valid values.
    double budget = -1.0;
    int dense_token_threshold = std::numeric_limits<int>::min();
    int min_sampled_keys = std::numeric_limits<int>::min();
    int warm_start_kmeans = -1;  // -1 unset, 0/1
    int seed = std::numeric_limits<int>::min();
    // Optional override of the resolved memory schedule fields.
    int chunk_tokens = -1;
    int host_offload_above_patches = std::numeric_limits<int>::min();
    // -1 auto (upstream loop: dense only on endpoint/decode passes), or the
    // explicit C++ retained-outputs modes 0=dense, 1=camera, 2=none.
    int retained_outputs = std::numeric_limits<int>::min();
};

struct ResolvedSchedule {
    // AcceleratedInference (upstream loopmap.models.accelerated.config).
    bool accelerated = false;
    std::string accelerate_preset = "off";
    double sparse_budget = 0.01;
    int dense_token_threshold = 53248;
    int min_sampled_keys = 2560;
    bool warm_start_kmeans = true;
    int accelerate_seed = 31;

    // MemoryEfficientInference (upstream memory_efficient_inference.py).
    // `memory_efficient` is the resolved chunked schedule; when acceleration
    // is active with memory_efficient="off", the accelerated path still runs
    // through the single-tile chunked inventory (upstream
    // unchunked_memory_for_tokens), signalled by chunk_tokens <= 0 ("one
    // unchunked tile"). `accelerated` remains the authoritative flag and the
    // runtime expands chunk_tokens to max(8192, N) at init.
    bool memory_efficient = false;
    std::string memory_preset = "off";
    int chunk_tokens = 65536;  // <= 0 = single unchunked tile
    int host_offload_above_patches = -1;  // -1 = never
    bool quantize_weights = false;

    // -1 = upstream automatic retained-outputs schedule (dense on endpoint /
    // decode passes when accelerated or memory-efficient, none otherwise);
    // 0=dense, 1=camera, 2=none are the explicit C++ retained-outputs modes.
    int retained_outputs = -1;

    bool uses_chunked_schedule() const {
        return memory_efficient || accelerated;
    }
};

// Resolve user-facing schedule options for a backend. `gpu_backend` is true
// for CUDA / Vulkan / Metal; `sequence_parallel` matches the Python
// LoopMapper.loop(sequence_parallel=True) / ParallelLoopMapper mode (it
// forces memory efficiency on CPU and rejects memory_efficient="off").
// Returns false and fills `error` on invalid presets, out-of-range overrides,
// GPU-only acceleration requested on CPU, or sequence-parallel with memory
// efficiency disabled.
bool resolve_schedule(const ScheduleOptions& in, bool gpu_backend,
                      bool sequence_parallel, ResolvedSchedule& out,
                      std::string* error);

// True when a ggml backend name denotes a GPU backend (CUDA*, Vulkan*,
// Metal); CPU is the only non-GPU backend.
bool backend_name_is_gpu(const std::string& name);

}  // namespace loopmap
