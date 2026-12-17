// Unified schedule preset resolution tests (upstream loopmap 08f4522).
//
// Summary of tests in this file:
// - auto_resolution: CPU ``auto`` acceleration/memory resolve off; GPU
//   ``auto`` resolves accelerated balanced + chunked memory (65,536 / offload
//   above 1,000,000 patches) + W8A16 trunk quantization; CPU sequence-parallel
//   auto resolves memory "on" without quantization.
// - explicit_presets: balanced/sparse/low_vram accelerate defaults, memory
//   on/offload/low_vram presets, the low_vram pairing, and
//   --no-quantize-weights.
// - overrides_and_validation: explicit accelerate/memory field overrides,
//   invalid preset/field rejection, GPU-only acceleration on CPU, and
//   sequence_parallel with memory_efficient off.
// - accelerated_without_memory_quantizes_off: accelerate on with
//   memory_efficient off yields the single-tile memory sentinel and no W8A16.
//
// Build/run: build-<backend>/bin/test_schedule_options (no model needed).

#include "schedule.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            g_failures++;                                                  \
        }                                                                  \
    } while (0)

bool resolve(const loopmap::ScheduleOptions& in, bool gpu, bool sp,
             loopmap::ResolvedSchedule* out, std::string* err = nullptr) {
    std::string e;
    const bool ok = loopmap::resolve_schedule(in, gpu, sp, *out, &e);
    if (err) *err = e;
    if (!ok) printf("  expected failure: %s\n", e.c_str());
    return ok;
}

}  // namespace

int main() {
    using namespace loopmap;
    // ---- auto resolution ----
    {
        ScheduleOptions in;
        ResolvedSchedule r;
        CHECK(resolve(in, false, false, &r));
        CHECK(!r.accelerated && r.accelerate_preset == "off");
        CHECK(!r.memory_efficient && r.memory_preset == "off");
        CHECK(!r.quantize_weights);
        CHECK(r.retained_outputs == -1);

        CHECK(resolve(in, true, false, &r));
        CHECK(r.accelerated && r.accelerate_preset == "balanced");
        CHECK(r.dense_token_threshold == 53248);
        CHECK(r.min_sampled_keys == 2560);
        CHECK(std::fabs(r.sparse_budget - 0.01) < 1e-12);
        CHECK(r.warm_start_kmeans);
        CHECK(r.accelerate_seed == 31);
        CHECK(r.memory_efficient && r.memory_preset == "balanced-auto");
        CHECK(r.chunk_tokens == 65536);
        CHECK(r.host_offload_above_patches == 1000000);
        CHECK(r.quantize_weights);

        // CPU sequence-parallel: auto memory resolves "on", no quantization.
        CHECK(resolve(in, false, true, &r));
        CHECK(!r.accelerated);
        CHECK(r.memory_efficient && r.memory_preset == "on");
        CHECK(r.chunk_tokens == 65536);
        CHECK(r.host_offload_above_patches == -1);
        CHECK(!r.quantize_weights);
    }

    // ---- explicit presets ----
    {
        ScheduleOptions in;
        ResolvedSchedule r;
        in.accelerate = "balanced";
        in.memory_efficient = "auto";
        CHECK(resolve(in, true, false, &r));
        CHECK(r.accelerated && r.accelerate_preset == "balanced");

        in.accelerate = "sparse";
        CHECK(resolve(in, true, false, &r));
        CHECK(r.accelerated && r.accelerate_preset == "sparse");
        CHECK(r.dense_token_threshold == 0);
        CHECK(r.min_sampled_keys == 2);

        in.accelerate = "low_vram";
        CHECK(resolve(in, true, false, &r));
        CHECK(r.accelerated && r.accelerate_preset == "low_vram");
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
            CHECK(resolve(m, true, false, &r));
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
        CHECK(resolve(nq, true, false, &r));
        CHECK(r.memory_efficient && !r.quantize_weights);

        // accelerated with memory off: single-tile sentinel, no quantization.
        ScheduleOptions am;
        am.memory_efficient = "off";
        CHECK(resolve(am, true, false, &r));
        CHECK(r.accelerated && r.memory_efficient == false);
        CHECK(r.chunk_tokens == 0);
        CHECK(r.host_offload_above_patches == -1);
        CHECK(!r.quantize_weights);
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
        CHECK(resolve(in, true, false, &r));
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
            CHECK(!resolve(b, true, false, &r, &err));
            b.budget = 1.5;
            CHECK(!resolve(b, true, false, &r, &err));
        }
        {
            ScheduleOptions b;
            b.dense_token_threshold = -1;
            CHECK(!resolve(b, true, false, &r, &err));
            b.dense_token_threshold = 0;
            CHECK(resolve(b, true, false, &r));
        }
        {
            ScheduleOptions b;
            b.min_sampled_keys = 1;
            CHECK(!resolve(b, true, false, &r, &err));
        }
        {
            ScheduleOptions b;
            b.accelerate = "nope";
            CHECK(!resolve(b, true, false, &r, &err));
            b.accelerate = "auto";
            b.memory_efficient = "nope";
            CHECK(!resolve(b, true, false, &r, &err));
        }
        {
            ScheduleOptions b;
            b.accelerate = "balanced";
            CHECK(!resolve(b, false, false, &r, &err));
            CHECK(err.find("requires a GPU") != std::string::npos);
        }
        {
            ScheduleOptions b;
            b.accelerate = "sparse";
            CHECK(resolve(b, true, true, &r));  // GPU SP with memory auto ok
            b.memory_efficient = "off";
            CHECK(!resolve(b, true, true, &r, &err));
            CHECK(err.find("memory_efficient") != std::string::npos);
        }
        {
            ScheduleOptions b;
            b.retained_outputs = 3;
            CHECK(!resolve(b, true, false, &r, &err));
        }
    }

    if (g_failures) {
        printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    printf("ALL SCHEDULE TESTS PASSED\n");
    return 0;
}
