// Unified schedule preset resolution tests (upstream loopmap 08f4522 +
// 7b8a2a7 multi-hardware accelerated inference).
//
// Summary of tests in this file:
// - backend_profiles_and_auto_selection: backend_profile() classifies CPU /
//   CUDA / Vulkan / Metal (accelerator, Metal unified memory, triton-class),
//   backend_auto_order()/select_auto_backend_kind() resolve the native
//   CUDA -> Metal -> Vulkan -> CPU priority for every availability combination.
// - auto_resolution: CPU auto acceleration/memory resolve off; CUDA/Vulkan
//   auto resolves accelerated balanced + native backend + chunked memory
//   (65,536 / offload above 1,000,000 patches) + W8A16; Metal (unified memory)
//   auto resolves the same chunks with host offload disabled; CPU
//   sequence-parallel auto resolves memory "on" without quantization.
// - explicit_presets: balanced/sparse/low_vram accelerate defaults, memory
//   on/offload/low_vram presets, the low_vram pairing, and
//   --no-quantize-weights.
// - cpu_explicit_accelerate: upstream 7b8a2a7 allows explicit accelerate
//   presets on CPU (native accelerated path); memory auto stays off with the
//   single-tile sentinel, explicit memory stays unquantized on CPU, and CPU SP
//   auto memory resolves "on".
// - metal_unified_memory_offload: Metal auto (and low_vram auto pairing)
//   disables host offload while explicit memory presets and thresholds keep
//   their values; CUDA keeps the discrete-GPU offload thresholds.
// - backend_selector: accelerate_backend auto/pytorch resolve to native on all
//   backends; triton is accepted on CUDA/Vulkan and rejected on CPU/Metal;
//   invalid values fail; inactive acceleration resolves backend "off".
// - overrides_and_validation: explicit accelerate/memory field overrides,
//   invalid preset/field rejection, sequence_parallel with memory_efficient
//   off, retained-output validation, and the legacy bool overload.
//
// Build/run: build-<backend>/bin/test_schedule_options (no model needed).

#include "schedule.hpp"

#include <cmath>
#include <cstdio>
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

bool resolve(const loopmap::ScheduleOptions& in,
             const loopmap::BackendProfile& backend, bool sp,
             loopmap::ResolvedSchedule* out, std::string* err = nullptr) {
    std::string e;
    const bool ok = loopmap::resolve_schedule(in, backend, sp, *out, &e);
    if (err) *err = e;
    if (!ok) printf("  expected failure: %s\n", e.c_str());
    return ok;
}

bool resolve(const loopmap::ScheduleOptions& in, const char* backend_name,
             bool sp, loopmap::ResolvedSchedule* out,
             std::string* err = nullptr) {
    return resolve(in, loopmap::backend_profile(backend_name), sp, out, err);
}

}  // namespace

int main() {
    using namespace loopmap;

    // ---- backend profiles + pure auto selection ----
    {
        CHECK(std::string(backend_kind_name(BackendKind::Cpu)) == "cpu");
        CHECK(std::string(backend_kind_name(BackendKind::Cuda)) == "cuda");
        CHECK(std::string(backend_kind_name(BackendKind::Metal)) == "metal");
        CHECK(std::string(backend_kind_name(BackendKind::Vulkan)) == "vulkan");

        const BackendProfile cpu = backend_profile("CPU");
        CHECK(cpu.kind == "cpu" && !cpu.accelerator &&
              !cpu.unified_memory && !cpu.triton_capable);
        const BackendProfile cuda = backend_profile("CUDA0");
        CHECK(cuda.kind == "cuda" && cuda.accelerator &&
              !cuda.unified_memory && cuda.triton_capable);
        const BackendProfile vulkan = backend_profile("Vulkan1");
        CHECK(vulkan.kind == "vulkan" && vulkan.accelerator &&
              !vulkan.unified_memory && vulkan.triton_capable);
        const BackendProfile metal = backend_profile("Metal");
        CHECK(metal.kind == "metal" && metal.accelerator &&
              metal.unified_memory && !metal.triton_capable);
        CHECK(backend_profile("weird").kind == "cpu");

        CHECK(backend_name_is_gpu("CUDA0"));
        CHECK(backend_name_is_gpu("Vulkan0"));
        CHECK(backend_name_is_gpu("Metal"));
        CHECK(!backend_name_is_gpu("CPU"));
        CHECK(backend_name_is_unified_memory("Metal"));
        CHECK(!backend_name_is_unified_memory("CUDA0"));
        CHECK(!backend_name_is_unified_memory("Vulkan0"));
        CHECK(!backend_name_is_unified_memory("CPU"));

        // Upstream default_device() priority mapped to native ggml backends:
        // CUDA -> Metal -> Vulkan -> CPU.
        auto all = backend_auto_order(true, true, true);
        CHECK(all.size() == 4 && all[0] == BackendKind::Cuda &&
              all[1] == BackendKind::Metal && all[2] == BackendKind::Vulkan &&
              all[3] == BackendKind::Cpu);
        CHECK(select_auto_backend_kind(true, true, true) ==
              BackendKind::Cuda);

        auto no_cuda = backend_auto_order(false, true, true);
        CHECK(no_cuda.size() == 3 && no_cuda[0] == BackendKind::Metal &&
              no_cuda[1] == BackendKind::Vulkan &&
              no_cuda[2] == BackendKind::Cpu);
        CHECK(select_auto_backend_kind(false, true, true) ==
              BackendKind::Metal);

        auto only_vk = backend_auto_order(false, false, true);
        CHECK(only_vk.size() == 2 && only_vk[0] == BackendKind::Vulkan &&
              only_vk[1] == BackendKind::Cpu);
        CHECK(select_auto_backend_kind(false, false, true) ==
              BackendKind::Vulkan);

        auto cpu_only = backend_auto_order(false, false, false);
        CHECK(cpu_only.size() == 1 && cpu_only[0] == BackendKind::Cpu);
        CHECK(select_auto_backend_kind(false, false, false) ==
              BackendKind::Cpu);

        auto cuda_vk = backend_auto_order(true, false, true);
        CHECK(cuda_vk.size() == 3 && cuda_vk[0] == BackendKind::Cuda &&
              cuda_vk[1] == BackendKind::Vulkan &&
              cuda_vk[2] == BackendKind::Cpu);
        CHECK(select_auto_backend_kind(true, false, true) ==
              BackendKind::Cuda);
    }

    // ---- auto resolution across backend classes ----
    {
        ScheduleOptions in;
        ResolvedSchedule r;

        // CPU: auto acceleration and single-process auto memory stay off.
        CHECK(resolve(in, "CPU", false, &r));
        CHECK(!r.accelerated && r.accelerate_preset == "off");
        CHECK(r.accelerate_backend == "off");
        CHECK(!r.memory_efficient && r.memory_preset == "off");
        CHECK(!r.quantize_weights);
        CHECK(r.retained_outputs == -1);

        // CPU sequence-parallel: auto memory resolves "on", no quantization.
        CHECK(resolve(in, "CPU", true, &r));
        CHECK(!r.accelerated && r.accelerate_backend == "off");
        CHECK(r.memory_efficient && r.memory_preset == "on");
        CHECK(r.chunk_tokens == 65536);
        CHECK(r.host_offload_above_patches == -1);
        CHECK(!r.quantize_weights);

        // CUDA / Vulkan (discrete-memory GPU backends).
        for (const char* name : {"CUDA0", "Vulkan0"}) {
            CHECK(resolve(in, name, false, &r));
            CHECK(r.accelerated && r.accelerate_preset == "balanced");
            CHECK(r.accelerate_backend == "native");
            CHECK(r.dense_token_threshold == 53248);
            CHECK(r.min_sampled_keys == 2560);
            CHECK(std::fabs(r.sparse_budget - 0.01) < 1e-12);
            CHECK(r.warm_start_kmeans);
            CHECK(r.accelerate_seed == 31);
            CHECK(r.memory_efficient && r.memory_preset == "balanced-auto");
            CHECK(r.chunk_tokens == 65536);
            CHECK(r.host_offload_above_patches == 1000000);
            CHECK(r.quantize_weights);
        }

        // Metal (Apple Silicon unified memory): same accel/W8A16 policy,
        // host offload disabled in auto.
        CHECK(resolve(in, "Metal", false, &r));
        CHECK(r.accelerated && r.accelerate_preset == "balanced");
        CHECK(r.accelerate_backend == "native");
        CHECK(r.memory_efficient && r.memory_preset == "balanced-auto");
        CHECK(r.chunk_tokens == 65536);
        CHECK(r.host_offload_above_patches == -1);
        CHECK(r.quantize_weights);
    }

    // ---- explicit presets (discrete GPU) ----
    {
        ScheduleOptions in;
        ResolvedSchedule r;
        in.accelerate = "balanced";
        in.memory_efficient = "auto";
        CHECK(resolve(in, "CUDA0", false, &r));
        CHECK(r.accelerated && r.accelerate_preset == "balanced");
        CHECK(r.accelerate_backend == "native");

        in.accelerate = "sparse";
        CHECK(resolve(in, "CUDA0", false, &r));
        CHECK(r.accelerated && r.accelerate_preset == "sparse");
        CHECK(r.accelerate_backend == "native");
        CHECK(r.dense_token_threshold == 0);
        CHECK(r.min_sampled_keys == 2);

        in.accelerate = "low_vram";
        CHECK(resolve(in, "CUDA0", false, &r));
        CHECK(r.accelerated && r.accelerate_preset == "low_vram");
        CHECK(r.accelerate_backend == "native");
        CHECK(r.dense_token_threshold == 32768);
        CHECK(r.min_sampled_keys == 1536);
        CHECK(r.memory_efficient && r.memory_preset == "low_vram");
        CHECK(r.chunk_tokens == 16384);
        CHECK(r.host_offload_above_patches == 250000);
        CHECK(r.quantize_weights);

        for (const char* preset : {"on", "offload", "low_vram", "off"}) {
            ScheduleOptions m;
            m.accelerate = "off";
            m.memory_efficient = preset;
            CHECK(resolve(m, "CUDA0", false, &r));
            CHECK(r.accelerate_backend == "off");
            if (std::string(preset) == "on") {
                CHECK(r.memory_efficient && r.memory_preset == "on");
                CHECK(r.chunk_tokens == 65536);
                CHECK(r.host_offload_above_patches == -1);
                CHECK(r.quantize_weights);
            } else if (std::string(preset) == "offload") {
                CHECK(r.memory_efficient && r.memory_preset == "offload");
                CHECK(r.host_offload_above_patches == 0);
            } else if (std::string(preset) == "low_vram") {
                CHECK(r.memory_preset == "low_vram");
                CHECK(r.chunk_tokens == 16384);
                CHECK(r.host_offload_above_patches == 250000);
            } else {
                CHECK(!r.memory_efficient && r.memory_preset == "off");
                CHECK(!r.quantize_weights);
            }
        }

        // --no-quantize-weights
        ScheduleOptions nq;
        nq.quantize_weights = 0;
        CHECK(resolve(nq, "CUDA0", false, &r));
        CHECK(r.memory_efficient && !r.quantize_weights);

        // accelerated with memory off: single-tile sentinel, no quantization.
        ScheduleOptions am;
        am.memory_efficient = "off";
        CHECK(resolve(am, "CUDA0", false, &r));
        CHECK(r.accelerated && r.memory_efficient == false);
        CHECK(r.accelerate_backend == "native");
        CHECK(r.chunk_tokens == 0);
        CHECK(r.host_offload_above_patches == -1);
        CHECK(!r.quantize_weights);
    }

    // ---- CPU explicit accelerate (upstream 7b8a2a7 portable path) ----
    {
        ResolvedSchedule r;
        {
            ScheduleOptions in;
            in.accelerate = "balanced";
            CHECK(resolve(in, "CPU", false, &r));
            CHECK(r.accelerated && r.accelerate_preset == "balanced");
            CHECK(r.accelerate_backend == "native");
            // Single-process CPU auto memory stays off; accelerated path uses
            // the unchunked single-tile sentinel (chunk_tokens <= 0).
            CHECK(!r.memory_efficient && r.memory_preset == "off");
            CHECK(r.chunk_tokens == 0);
            CHECK(r.host_offload_above_patches == -1);
            CHECK(!r.quantize_weights);
        }
        {
            ScheduleOptions in;
            in.accelerate = "sparse";
            CHECK(resolve(in, "CPU", false, &r));
            CHECK(r.accelerated && r.accelerate_preset == "sparse");
            CHECK(r.accelerate_backend == "native");
            CHECK(r.dense_token_threshold == 0);
            CHECK(r.min_sampled_keys == 2);
            CHECK(!r.memory_efficient);
            CHECK(r.chunk_tokens == 0);
            CHECK(!r.quantize_weights);
        }
        {
            ScheduleOptions in;
            in.accelerate = "low_vram";
            CHECK(resolve(in, "CPU", false, &r));
            CHECK(r.accelerated && r.accelerate_preset == "low_vram");
            CHECK(r.accelerate_backend == "native");
            CHECK(r.dense_token_threshold == 32768);
            CHECK(r.min_sampled_keys == 1536);
            CHECK(!r.memory_efficient);
            CHECK(r.chunk_tokens == 0);
            CHECK(!r.quantize_weights);
        }
        {
            // Explicit memory on CPU keeps chunking/offload policy but never
            // enables W8A16 on CPU.
            ScheduleOptions in;
            in.accelerate = "balanced";
            in.memory_efficient = "on";
            CHECK(resolve(in, "CPU", false, &r));
            CHECK(r.accelerated && r.memory_efficient);
            CHECK(r.memory_preset == "on");
            CHECK(r.chunk_tokens == 65536);
            CHECK(r.host_offload_above_patches == -1);
            CHECK(!r.quantize_weights);
        }
        {
            ScheduleOptions in;
            in.accelerate = "balanced";
            in.memory_efficient = "off";
            CHECK(resolve(in, "CPU", false, &r));
            CHECK(r.accelerated && !r.memory_efficient);
            CHECK(r.chunk_tokens == 0);
            CHECK(r.host_offload_above_patches == -1);
            CHECK(!r.quantize_weights);
        }
        {
            // CPU sequence-parallel + explicit accelerate: auto memory -> on.
            ScheduleOptions in;
            in.accelerate = "balanced";
            CHECK(resolve(in, "CPU", true, &r));
            CHECK(r.accelerated && r.accelerate_backend == "native");
            CHECK(r.memory_efficient && r.memory_preset == "on");
            CHECK(r.chunk_tokens == 65536);
            CHECK(r.host_offload_above_patches == -1);
            CHECK(!r.quantize_weights);
        }
        {
            // CPU auto accelerate + explicit memory low_vram: memory active,
            // acceleration stays off, no quantization.
            ScheduleOptions in;
            in.memory_efficient = "low_vram";
            CHECK(resolve(in, "CPU", false, &r));
            CHECK(!r.accelerated && r.accelerate_backend == "off");
            CHECK(r.memory_efficient && r.memory_preset == "low_vram");
            CHECK(r.chunk_tokens == 16384);
            CHECK(r.host_offload_above_patches == 250000);
            CHECK(!r.quantize_weights);
        }
    }

    // ---- Metal unified-memory offload policy ----
    {
        ResolvedSchedule r;

        // Auto with accelerate low_vram pairing keeps chunk 16384 but no
        // host offload on unified memory (upstream MPS policy).
        {
            ScheduleOptions in;
            in.accelerate = "low_vram";
            CHECK(resolve(in, "Metal", false, &r));
            CHECK(r.accelerated && r.accelerate_preset == "low_vram");
            CHECK(r.accelerate_backend == "native");
            CHECK(r.memory_efficient && r.memory_preset == "low_vram");
            CHECK(r.chunk_tokens == 16384);
            CHECK(r.host_offload_above_patches == -1);
            CHECK(r.quantize_weights);
        }
        // CUDA contrast: same preset keeps the 250,000 offload threshold.
        {
            ScheduleOptions in;
            in.accelerate = "low_vram";
            CHECK(resolve(in, "CUDA0", false, &r));
            CHECK(r.chunk_tokens == 16384);
            CHECK(r.host_offload_above_patches == 250000);
        }
        // Accelerate off + memory auto on Metal still picks chunked W8A16
        // with offload disabled (upstream is_accelerator_device(MPS)).
        {
            ScheduleOptions in;
            in.accelerate = "off";
            CHECK(resolve(in, "Metal", false, &r));
            CHECK(!r.accelerated && r.accelerate_backend == "off");
            CHECK(r.memory_efficient && r.memory_preset == "balanced-auto");
            CHECK(r.chunk_tokens == 65536);
            CHECK(r.host_offload_above_patches == -1);
            CHECK(r.quantize_weights);
        }
        // Explicit memory presets keep from_preset values on Metal.
        {
            ScheduleOptions in;
            in.accelerate = "off";
            in.memory_efficient = "offload";
            CHECK(resolve(in, "Metal", false, &r));
            CHECK(r.host_offload_above_patches == 0);
            CHECK(r.quantize_weights);
        }
        {
            ScheduleOptions in;
            in.accelerate = "off";
            in.memory_efficient = "low_vram";
            CHECK(resolve(in, "Metal", false, &r));
            CHECK(r.chunk_tokens == 16384);
            CHECK(r.host_offload_above_patches == 250000);
        }
        {
            ScheduleOptions in;
            in.accelerate = "off";
            in.memory_efficient = "on";
            CHECK(resolve(in, "Metal", false, &r));
            CHECK(r.chunk_tokens == 65536);
            CHECK(r.host_offload_above_patches == -1);
        }
        // Explicit offload-threshold override still wins over the auto policy.
        {
            ScheduleOptions in;
            in.host_offload_above_patches = 0;
            CHECK(resolve(in, "Metal", false, &r));
            CHECK(r.host_offload_above_patches == 0);
        }
    }

    // ---- accelerate backend selector rules ----
    {
        ResolvedSchedule r;
        std::string err;

        // Invalid selector value.
        {
            ScheduleOptions b;
            b.accelerate = "balanced";
            b.accelerate_backend = "nope";
            CHECK(!resolve(b, "CUDA0", false, &r, &err));
            CHECK(err.find("accelerate backend") != std::string::npos);
        }
        // auto / pytorch -> native on every backend class.
        for (const char* backend_name : {"CPU", "CUDA0", "Vulkan0", "Metal"}) {
            for (const char* sel : {"auto", "pytorch"}) {
                ScheduleOptions b;
                b.accelerate = "balanced";
                b.accelerate_backend = sel;
                CHECK(resolve(b, backend_name, false, &r));
                CHECK(r.accelerated && r.accelerate_backend == "native");
            }
        }
        // triton accepted on CUDA/Vulkan (native GPU-kernel class), rejected
        // on CPU and Metal (upstream rejects Triton on CPU/MPS).
        for (const char* backend_name : {"CUDA0", "Vulkan0"}) {
            ScheduleOptions b;
            b.accelerate = "balanced";
            b.accelerate_backend = "triton";
            CHECK(resolve(b, backend_name, false, &r));
            CHECK(r.accelerated && r.accelerate_backend == "native");
        }
        for (const char* backend_name : {"CPU", "Metal"}) {
            ScheduleOptions b;
            b.accelerate = "balanced";
            b.accelerate_backend = "triton";
            err.clear();
            CHECK(!resolve(b, backend_name, false, &r, &err));
            CHECK(err.find("triton") != std::string::npos);
            CHECK(err.find("pytorch") != std::string::npos);
            CHECK(err.find(backend_name) != std::string::npos);
        }
        // Inactive acceleration resolves backend "off" (off shortcut in
        // upstream resolve_accelerated; CPU auto stays off).
        {
            ScheduleOptions b;
            b.accelerate = "auto";
            b.accelerate_backend = "triton";
            CHECK(resolve(b, "CPU", false, &r));
            CHECK(!r.accelerated && r.accelerate_backend == "off");
        }
        {
            ScheduleOptions b;
            b.accelerate = "off";
            b.accelerate_backend = "triton";
            CHECK(resolve(b, "CUDA0", false, &r));
            CHECK(!r.accelerated && r.accelerate_backend == "off");
        }
    }

    // ---- overrides and validation ----
    {
        ScheduleOptions in;
        ResolvedSchedule r;
        in.budget = 0.05;
        in.dense_token_threshold = 100000;
        in.min_sampled_keys = 64;
        in.warm_start_kmeans = 0;
        in.seed = 7;
        in.chunk_tokens = 8192;
        in.host_offload_above_patches = 0;
        in.retained_outputs = 2;
        in.quantize_weights = 0;
        CHECK(resolve(in, "CUDA0", false, &r));
        CHECK(std::fabs(r.sparse_budget - 0.05) < 1e-12);
        CHECK(r.dense_token_threshold == 100000);
        CHECK(r.min_sampled_keys == 64);
        CHECK(!r.warm_start_kmeans);
        CHECK(r.accelerate_seed == 7);
        CHECK(r.chunk_tokens == 8192);
        CHECK(r.host_offload_above_patches == 0);
        CHECK(r.retained_outputs == 2);
        CHECK(!r.quantize_weights);

        std::string err;
        {
            ScheduleOptions b;
            b.budget = 0.0;
            CHECK(!resolve(b, "CUDA0", false, &r, &err));
            b.budget = 1.5;
            CHECK(!resolve(b, "CUDA0", false, &r, &err));
        }
        {
            ScheduleOptions b;
            b.dense_token_threshold = -1;
            CHECK(!resolve(b, "CUDA0", false, &r, &err));
            b.dense_token_threshold = 0;
            CHECK(resolve(b, "CUDA0", false, &r));
        }
        {
            ScheduleOptions b;
            b.min_sampled_keys = 1;
            CHECK(!resolve(b, "CUDA0", false, &r, &err));
        }
        {
            ScheduleOptions b;
            b.accelerate = "nope";
            CHECK(!resolve(b, "CUDA0", false, &r, &err));
            b.accelerate = "auto";
            b.memory_efficient = "nope";
            CHECK(!resolve(b, "CUDA0", false, &r, &err));
        }
        {
            ScheduleOptions b;
            b.accelerate = "sparse";
            CHECK(resolve(b, "CUDA0", true, &r));  // GPU SP with memory auto ok
            b.memory_efficient = "off";
            CHECK(!resolve(b, "CUDA0", true, &r, &err));
            CHECK(err.find("memory_efficient") != std::string::npos);
        }
        {
            ScheduleOptions b;
            b.retained_outputs = 3;
            CHECK(!resolve(b, "CUDA0", false, &r, &err));
        }
        {
            // Legacy bool overload: true = generic discrete GPU, false = CPU.
            ScheduleOptions b;
            ResolvedSchedule rb;
            CHECK(resolve_schedule(b, true, false, rb, &err));
            CHECK(rb.accelerated && rb.memory_preset == "balanced-auto");
            CHECK(rb.host_offload_above_patches == 1000000);
            CHECK(resolve_schedule(b, false, false, rb, &err));
            CHECK(!rb.accelerated && rb.memory_preset == "off");
        }
    }

    if (g_failures) {
        printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    printf("ALL SCHEDULE TESTS PASSED\n");
    return 0;
}
