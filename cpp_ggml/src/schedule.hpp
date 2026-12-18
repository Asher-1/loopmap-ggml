// Unified inference-schedule presets (upstream loopmap 7b8a2a7 / 08f4522):
//   accelerate:       auto | balanced | sparse | low_vram | off
//   memory_efficient: auto | on | offload | low_vram | off
//   accelerate_backend: auto | triton | pytorch (upstream AcceleratedInference.backend)
// plus the per-channel INT8 trunk quantization ("W8A16") switch and the
// explicit C++ extensions (budget / dense threshold / sampled-key floor /
// warm-start / seed / chunk size / offload threshold).
//
// The resolver mirrors loopmap.models.accelerated.resolve_accelerated,
// loopmap.models.memory_efficient_inference.resolve_memory_efficient and
// LoopMapper.__init__'s W8A16 construction rules. Upstream 7b8a2a7 allows
// explicit accelerate presets on CPU through its portable PyTorch backend;
// the native C++ ggml accelerated path plays the same role on CPU, so it is
// enabled there for explicit presets while "auto" stays off on CPU. Metal is
// an Apple Silicon unified-memory backend, so "auto" memory resolves without
// host offload there (matching upstream MPS).
#pragma once

#include <limits>
#include <string>
#include <vector>

namespace loopmap {

// Native ggml backend classes used by the schedule resolver and auto picker.
enum class BackendKind { Cpu, Cuda, Metal, Vulkan };

// Canonical lower-case name: "cpu" | "cuda" | "metal" | "vulkan".
const char* backend_kind_name(BackendKind kind);

struct BackendProfile {
    std::string name;  // ggml backend name, e.g. "CUDA0", "Vulkan0", "Metal", "CPU"
    std::string kind;  // "cpu" | "cuda" | "vulkan" | "metal"
    // Upstream is_accelerator_device(): CUDA / Vulkan / Metal are accelerators;
    // CPU is not.
    bool accelerator = false;
    // Upstream is_unified_memory_device(): Metal is Apple Silicon unified
    // memory (the native counterpart of upstream MPS); CUDA/Vulkan are
    // discrete-memory GPU backends.
    bool unified_memory = false;
    // Upstream backend='triton' eligibility class: CUDA / Vulkan are the
    // native GPU-kernel backends (the C++ equivalent of the Triton-capable
    // CUDA/ROCm/XPU class); Metal follows upstream MPS (no Triton) and CPU has
    // no GPU kernels. The native ggml kernel path is the actual implementation
    // on every backend; this flag only mirrors upstream's selector rules.
    bool triton_capable = false;
};

// Parse a ggml backend name into its schedule-relevant profile. Unknown names
// resolve to the plain CPU profile (matching backend_name_is_gpu()).
BackendProfile backend_profile(const std::string& backend_name);
bool backend_name_is_gpu(const std::string& name);
bool backend_name_is_unified_memory(const std::string& name);

// Native auto-pick order, testable without hardware: CUDA -> Metal -> Vulkan
// -> CPU. This maps upstream default_device() priority (cuda/ROCm -> xpu ->
// mps -> cpu) onto ggml's native backends: CUDA ~= upstream cuda, Metal on
// Apple ~= upstream mps, Vulkan ~= non-NVIDIA GPU / upstream xpu/ROCm class,
// CPU = CPU. MLX is Python-only and has no native ggml backend. CPU is always
// the final entry so the returned order is non-empty.
std::vector<BackendKind> backend_auto_order(bool cuda_available,
                                            bool metal_available,
                                            bool vulkan_available);
BackendKind select_auto_backend_kind(bool cuda_available, bool metal_available,
                                     bool vulkan_available);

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
    // Upstream AcceleratedInference.backend: "auto" | "triton" | "pytorch".
    // C++ ggml has one native accelerated implementation; resolve_schedule
    // maps "auto"/"pytorch" to it on every backend and honors upstream's
    // triton-capability rules for "triton" (CUDA/Vulkan only).
    std::string accelerate_backend = "auto";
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
    // Resolved accelerated implementation selector: "native" when accelerated
    // (the single ggml C++ accelerated path, equivalent to upstream's resolved
    // triton/pytorch backend), "off" when acceleration is disabled.
    std::string accelerate_backend = "off";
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

// Resolve user-facing schedule options for a concrete backend profile.
// `sequence_parallel` matches the Python LoopMapper.loop(sequence_parallel=True)
// / ParallelLoopMapper mode (it forces memory efficiency on CPU and rejects
// memory_efficient="off").
// Returns false and fills `error` on invalid presets/fields, an unavailable
// accelerate backend selector (e.g. backend="triton" on CPU/Metal), or
// sequence-parallel with memory efficiency disabled.
bool resolve_schedule(const ScheduleOptions& in, const BackendProfile& backend,
                      bool sequence_parallel, ResolvedSchedule& out,
                      std::string* error);

// Legacy shorthand overload: gpu_backend=true is a generic discrete GPU
// profile (accelerator, not unified memory, triton-capable); false is CPU.
bool resolve_schedule(const ScheduleOptions& in, bool gpu_backend,
                      bool sequence_parallel, ResolvedSchedule& out,
                      std::string* error);

}  // namespace loopmap
