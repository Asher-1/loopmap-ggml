// Backend selection for loopmap (six-model ggml inference).
// GPU backends are compiled in via LOOPMAP_USE_CUDA / LOOPMAP_USE_METAL /
// LOOPMAP_USE_VULKAN; CPU is always available. The device string ("auto", "cpu",
// "cuda", "vulkan", "metal", or an instance name such as "CUDA0") picks
// among the compiled-in backends at RUNTIME — no environment variables.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <string>

namespace loopmap {

struct Backend {
    ggml_backend_t handle = nullptr;
    std::string name = "CPU";
};

// Explicit backend options — every field replaces a former process-global
// switch; this interface has no environment variables (AICore integration
// style: rmbg GraphOptions / aicore_*_options setters).
struct BackendOptions {
    // "auto|cpu|cuda|vulkan|metal" or an instance name such as "CUDA0".
    std::string device = "auto";
    // CPU thread count; <= 0 picks hardware_concurrency (CPU backend only).
    int cpu_threads = 0;
    // Vulkan f32-accuracy profile (was the GGML_VK_DISABLE_F16/COOPMAT/
    // COOPMAT2/DOT2/INTEGER_DOT_PRODUCT environment knobs): disables the
    // fp16/coop-mat shader paths whose kernels drift ~20x past the f16 CPU
    // noise floor through deep decoder stacks (querysplat gate 13/15 FAIL,
    // gaussians corr 0.968); with the profile the Vulkan gate equals the CPU
    // floor and still runs several-x faster than CPU.
    bool vulkan_f32_accuracy = true;
    // Opt back into the NV_coopmat2 GEMM/flash shader path. OFF by default:
    // on this model set it is a net loss on BOTH axes, not a precision/speed
    // trade-off. Measured 2026-12-10 on an RTX 4090 at 518x518 S=1 (min-of-10,
    // RESULTS.md 14.8): disabling it made all four moge2/moge3 x f16/q8_0 cells
    // FASTER (-4.6% / -9.3% / -8.2% / -10.6%) while the f16 gate floor dropped
    // 4.75-32x (moge3 local_points 0.00683 -> 0.00034, depth 0.00613 ->
    // 0.00019, intrinsics fx 0.000990 -> 0.000328, scale 0.006113 -> 0.001221).
    // The coopmat2 shaders round their operands to fp16 without an fp32
    // accumulator, which the deep ConvStack amplifies; the plain path costs
    // nothing because im2col + elementwise dominate moge's Vulkan profile.
    // vulkan_f32_accuracy is a WIDER, separate profile that additionally
    // disables F16/COOPMAT/DOT2/INTEGER_DOT_PRODUCT.
    bool vk_coopmat2 = false;
    // CUDA f32-accuracy profile (was the GGML_CUDA_DISABLE_TF32 environment
    // knob): selects exact-F32 cuBLAS GEMMs — ggml-cuda otherwise runs them
    // in TF32 tensor-core math (10-bit mantissa), while torch defaults to
    // allow_tf32 = false. The flash-attention F32->F16 K/V conversion is
    // bypassed separately at the graph level (RuntimeOptions::f32_accuracy).
    bool cuda_f32_accuracy = true;
    // Opt back into TF32 tensor-core math for F32 GEMMs. Off by default:
    // perf-neutral on this model set (moge3-f16 min-of-5 inference p50
    // 43.81 ms on vs 43.59 ms off) while TF32 costs 1.2-2.9x against the
    // CPU floor on the gate metrics (pi4 depth 2.07x / pose 2.16x,
    // vggt-omega pose 2.87x, moge2 depth 2.13x, moge3 scale 5.51x).
    // cuda_f32_accuracy is the older spelling of the same knob: TF32 is
    // disabled when it is set and cuda_tf32 is not.
    bool cuda_tf32 = false;
};

// Initialize the compiled-in backend from explicit options. Returns a
// Backend whose handle is owned by ggml (do not free). The accuracy profiles
// are consumed ONCE at the first device init of each backend in the process,
// so init_backend applies them here — the options are the only configuration
// surface (vendored ggml transports the resolved values to its device-init
// reads internally; that mechanism is not part of this interface). "auto"
// picks the first available compiled-in GPU backend (CUDA -> Metal ->
// Vulkan) and falls back to CPU; an explicit device that is not compiled in
// or has no device falls back to CPU with a logged warning. Dies with a
// clear message when nothing is available.
Backend init_backend(const BackendOptions& opts);
// Deprecated convenience overloads (default accuracy profile).
Backend init_backend(const char* device, int cpu_threads = 0);
// Convenience overload: "auto".
Backend init_backend(int cpu_threads = 0);

// ---- device enumeration (for UI dropdowns / the C API) ----

struct DeviceEntry {
    std::string id;      // "auto" "cpu" "cuda" "vulkan" "metal" "CUDA0" ...
    std::string label;   // human-readable
    bool is_default = false;
};

// Discovered devices plus the synthetic "auto" entry (>= 1).
int backend_device_count();
const DeviceEntry* backend_device_at(int index);
// Human-readable auto-pick order, e.g. "CUDA -> Vulkan -> CPU" (static).
const char* backend_auto_device_order();
// 1 when the device string resolves to an available compiled-in backend.
int backend_device_available(const char* device);
// Physical device counts for the multi-process sequence-parallel rank device
// mapping (0 when the backend is not compiled in / no device is visible).
int backend_cuda_device_count();
int backend_vulkan_device_count();

}  // namespace loopmap
