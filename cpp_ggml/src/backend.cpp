#include "backend.hpp"
#include "common.hpp"
#include "ggml-cpu.h"
#include "schedule.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#ifdef LOOPMAP_USE_CUDA
#  include "ggml-cuda.h"
#endif
#ifdef LOOPMAP_USE_METAL
#  include "ggml-metal.h"
#endif
#ifdef LOOPMAP_USE_VULKAN
#  include "ggml-vulkan.h"
#endif

namespace loopmap {

namespace {

bool have_cuda() {
#ifdef LOOPMAP_USE_CUDA
    return ggml_backend_cuda_get_device_count() > 0;
#else
    return false;
#endif
}
bool have_metal() {
#ifdef LOOPMAP_USE_METAL
    return true;  // presence decided by ggml_backend_metal_init at init time
#else
    return false;
#endif
}
bool have_vulkan() {
#ifdef LOOPMAP_USE_VULKAN
    return true;
#else
    return false;
#endif
}

ggml_backend_t try_cuda(int dev = 0) {
#ifdef LOOPMAP_USE_CUDA
    const int n = ggml_backend_cuda_get_device_count();
    if (dev >= 0 && dev < n) return ggml_backend_cuda_init(dev);
#endif
    return nullptr;
}
ggml_backend_t try_metal() {
#ifdef LOOPMAP_USE_METAL
    return ggml_backend_metal_init();
#else
    return nullptr;
#endif
}
ggml_backend_t try_vulkan(int dev = 0) {
#ifdef LOOPMAP_USE_VULKAN
    const int n = ggml_backend_vk_get_device_count();
    if (dev >= 0 && dev < n) return ggml_backend_vk_init((size_t)dev);
#endif
    return nullptr;
}

void set_cpu_threads(ggml_backend_t handle, int cpu_threads) {
    // ggml's library default is GGML_DEFAULT_N_THREADS == 4, which leaves a
    // 32-core box ~2x slower than tuned (measured: pi3x q8_0 24.9s @4 vs
    // 13.1s @24). Default to hardware_concurrency; caller overrides.
    int n = cpu_threads;
    if (n <= 0) n = (int)std::thread::hardware_concurrency();
    if (n > 0) ggml_backend_cpu_set_n_threads(handle, n);
}

std::string to_lower_ascii(const char* s) {
    std::string out = s ? s : "";
    for (char& ch : out)
        if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
    return out;
}

// "cuda", "cuda:1", "cuda1", "CUDA1" -> index; returns false when the string
// has a malformed suffix.
bool parse_device_index(const std::string& want, const char* prefix, int* dev) {
    *dev = 0;
    const std::string p(prefix);
    if (want == p) return true;
    if (want.rfind(p, 0) != 0) return false;
    std::string tail = want.substr(p.size());
    if (!tail.empty() && tail[0] == ':') tail.erase(0, 1);
    if (tail.empty()) return true;
    for (char ch : tail)
        if (ch < '0' || ch > '9') return false;
    try {
        *dev = std::stoi(tail);
    } catch (...) {
        return false;
    }
    return *dev >= 0;
}

// Vendored ggml reads its accuracy knobs ONCE at device init from the
// process environment; init_backend resolves the explicit BackendOptions
// flags and transports them through that mechanism (overwrite=0 keeps any
// variable the user exported before process start). Not part of the public
// interface — hosts configure everything through BackendOptions.
void apply_vulkan_default_knobs() {
#ifdef LOOPMAP_USE_VULKAN
    // NV_coopmat2 off by default: a net loss on BOTH axes for this model set
    // (see BackendOptions::vk_coopmat2 and RESULTS.md 14.8). Deliberately
    // NOT the f32-accuracy profile — adding GGML_VK_DISABLE_F16 on top of
    // this is only a win on moge3 f16 (intrinsics fx 0.000328 -> 0.000011)
    // and REGRESSES the q8_0 tier (moge3 q8_0 local_points 0.00251 ->
    // 0.00727), so it stays behind vulkan_f32_accuracy.
    setenv("GGML_VK_DISABLE_COOPMAT2", "1", 0);
#endif
}

void apply_vulkan_f32_accuracy_knobs() {
#ifdef LOOPMAP_USE_VULKAN
    // The default fp16/coop-mat kernels drift ~20x past the f16 CPU noise
    // floor through deep decoder stacks (querysplat: 13/15 seams FAIL,
    // gaussians corr 0.968); with all of them disabled the Vulkan gate
    // equals the CPU floor and still runs ~6.8x faster than CPU.
    for (const char* knob : {"GGML_VK_DISABLE_F16", "GGML_VK_DISABLE_COOPMAT",
                             "GGML_VK_DISABLE_COOPMAT2", "GGML_VK_DISABLE_DOT2",
                             "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT"})
        setenv(knob, "1", 0);
#endif
}

void apply_cuda_f32_accuracy_knobs() {
#ifdef LOOPMAP_USE_CUDA
    // ggml-cuda's cuBLAS path runs F32 GEMMs in TF32 tensor-core math
    // (10-bit mantissa); the knob selects exact F32 (torch-parity).
    //
    // ggml 1.2.0 REMOVED its GGML_CUDA_DISABLE_TF32 variable and pins every
    // cuBLAS handle to CUBLAS_TF32_TENSOR_OP_MATH, so the switch now lives in
    // our own patch 0001 (third_party/ggml-patches), which reads
    // LOOPMAP_CUDA_DISABLE_TF32 at handle creation. Setting the removed
    // variable here would be a silent no-op.
    setenv("LOOPMAP_CUDA_DISABLE_TF32", "1", 0);
    // The batched-mul_mat path has its own compute-type override; "f32"
    // keeps it from downcasting an F32 request on the way in.
    setenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "f32", 0);
#endif
}

}  // namespace

Backend init_backend(const BackendOptions& opts) {
    // NV_coopmat2 is transported EXPLICITLY in both directions, unlike the
    // f32-accuracy knobs below: those use setenv(..., 0) so a variable the
    // user exported before process start wins, but here an inherited
    // GGML_VK_DISABLE_COOPMAT2 (stale shell, A/B harness) would silently pin
    // the default arm to the WRONG configuration — and getenv() != nullptr
    // already means "on", even for an empty string (pitfall #30).
    if (opts.vk_coopmat2) {
        unsetenv("GGML_VK_DISABLE_COOPMAT2");
    } else {
        apply_vulkan_default_knobs();
    }
    // vulkan_f32_accuracy is the WIDER profile and re-disables COOPMAT2, so
    // --vk-coopmat2 --f32-accuracy still lands on the f32 profile.
    if (opts.vulkan_f32_accuracy) apply_vulkan_f32_accuracy_knobs();
    // TF32 is off unless explicitly opted into. cuda_tf32 also clears an
    // inherited GGML_CUDA_DISABLE_TF32 so an A/B arm is unambiguous (the
    // transport setenv below does not overwrite).
    if (opts.cuda_f32_accuracy && !opts.cuda_tf32) {
        apply_cuda_f32_accuracy_knobs();
    } else {
        unsetenv("LOOPMAP_CUDA_DISABLE_TF32");
        unsetenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    }

    Backend b;
    const char* device = opts.device.c_str();
    const std::string want = to_lower_ascii(device);
    ggml_backend_t gpu = nullptr;

    if (want.empty() || want == "auto" || want == "gpu") {
        // Auto pick order is resolved by the shared backend_auto_order helper
        // (CUDA -> Metal -> Vulkan -> CPU, with CPU always the fallback).
        for (BackendKind kind :
             backend_auto_order(have_cuda(), have_metal(), have_vulkan())) {
            if (kind == BackendKind::Cpu) break;
            if (kind == BackendKind::Cuda && (gpu = try_cuda())) {
                b.handle = gpu;
                b.name = "CUDA0";
                return b;
            }
            if (kind == BackendKind::Metal && (gpu = try_metal())) {
                b.handle = gpu;
                b.name = "Metal";
                return b;
            }
            if (kind == BackendKind::Vulkan && (gpu = try_vulkan())) {
                b.handle = gpu;
                b.name = "Vulkan0";
                return b;
            }
        }
    } else if (want == "cuda" || want.rfind("cuda", 0) == 0) {
        int dev = 0;
        if (parse_device_index(want, "cuda", &dev) &&
            (gpu = try_cuda(dev))) {
            b.handle = gpu;
            b.name = "CUDA" + std::to_string(dev);
            return b;
        }
        log_warn("device '%s' requested but CUDA is unavailable in this "
                 "build (or the device index is invalid); falling back to CPU",
                 device);
    } else if (want == "metal") {
        if ((gpu = try_metal())) {
            b.handle = gpu;
            b.name = "Metal";
            return b;
        }
        log_warn("device '%s' requested but Metal is unavailable in this "
                 "build; falling back to CPU",
                 device);
    } else if (want == "vulkan" || want.rfind("vulkan", 0) == 0) {
        int dev = 0;
        if (parse_device_index(want, "vulkan", &dev) &&
            (gpu = try_vulkan(dev))) {
            b.handle = gpu;
            b.name = "Vulkan" + std::to_string(dev);
            return b;
        }
        log_warn("device '%s' requested but Vulkan is unavailable in this "
                 "build (or the device index is invalid); falling back to CPU",
                 device);
    } else if (want != "cpu") {
        log_warn("unknown device '%s'; falling back to CPU", device);
    }

    b.handle = ggml_backend_cpu_init();
    b.name = "CPU";
    if (!b.handle) {
        log_error("no backend could be initialized (device request: '%s')",
                  device ? device : "auto");
        return b;
    }
    set_cpu_threads(b.handle, opts.cpu_threads);
    return b;
}

Backend init_backend(const char* device, int cpu_threads) {
    BackendOptions o;
    o.device = device ? device : "auto";
    o.cpu_threads = cpu_threads;
    return init_backend(o);
}

Backend init_backend(int cpu_threads) { return init_backend("auto", cpu_threads); }

int backend_cuda_device_count() {
#ifdef LOOPMAP_USE_CUDA
    return ggml_backend_cuda_get_device_count();
#else
    return 0;
#endif
}

int backend_vulkan_device_count() {
#ifdef LOOPMAP_USE_VULKAN
    return ggml_backend_vk_get_device_count();
#else
    return 0;
#endif
}

// ---- device enumeration ----

int backend_device_count() {
    int n = 1;  // the synthetic "auto" entry
    if (have_cuda()) n++;
    if (have_metal()) n++;
    if (have_vulkan()) n++;
    n++;  // cpu
    return n;
}

const DeviceEntry* backend_device_at(int index) {
    static std::vector<DeviceEntry> table;
    if (table.empty()) {
        DeviceEntry auto_e;
        auto_e.id = "auto";
        auto_e.label = "Auto (" + std::string(backend_auto_device_order()) + ")";
        auto_e.is_default = true;
        table.push_back(auto_e);
        if (have_cuda())
            table.push_back({"cuda", "CUDA (NVIDIA GPU)", false});
        if (have_metal()) table.push_back({"metal", "Metal (Apple GPU)", false});
        if (have_vulkan())
            table.push_back({"vulkan", "Vulkan (GPU)", false});
        table.push_back({"cpu", "CPU", false});
    }
    if (index < 0 || index >= (int)table.size()) return nullptr;
    return &table[index];
}

const char* backend_auto_device_order() {
    static const std::string order = [] {
        std::string o;
        for (BackendKind kind : backend_auto_order(
                 have_cuda(), have_metal(), have_vulkan())) {
            if (!o.empty()) o += " -> ";
            switch (kind) {
                case BackendKind::Cuda:
                    o += "CUDA";
                    break;
                case BackendKind::Metal:
                    o += "Metal";
                    break;
                case BackendKind::Vulkan:
                    o += "Vulkan";
                    break;
                case BackendKind::Cpu:
                    o += "CPU";
                    break;
            }
        }
        return o;
    }();
    return order.c_str();
}

int backend_device_available(const char* device) {
    const std::string want = to_lower_ascii(device);
    if (want.empty() || want == "auto" || want == "gpu")
        return 1;  // always resolvable: CPU is the built-in fallback
    if (want == "cpu") return 1;
    if (want.rfind("cuda", 0) == 0) return have_cuda() ? 1 : 0;
    if (want == "metal") return have_metal() ? 1 : 0;
    if (want.rfind("vulkan", 0) == 0) return have_vulkan() ? 1 : 0;
    return 0;
}

}  // namespace loopmap
