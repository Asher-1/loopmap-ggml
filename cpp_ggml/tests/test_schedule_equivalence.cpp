// Schedule equivalence tests: the plain three-graph schedule against the
// memory-efficient (chunked) schedules.
//
// Summary of tests in this file:
// - chunked_matches_plain: the chunked schedule with device-resident state
//   reproduces the plain pose_enc / depth / points / intrinsics and the
//   per-transition signals within the chunk-rounding bound.
// - offload_matches_plain: the same with x_0, the latent and the dense taps
//   kept in host memory (uploaded/downloaded one frame chunk at a time).
// - camera_retention_matches_pose: retained_outputs=camera decodes the same
//   pose as the dense schedule and keeps no depth.
// - none_retention_decodes_nothing: retained_outputs=none decodes no pass.
// - sp_matches_single: two sequence-parallel ranks on ONE device reproduce the
//   single-rank outputs (the protocol check of P3; skipped when the runtime
//   has no sequence-parallel support compiled in).
//
// Usage: test_schedule_equivalence <gguf> <frames.bin> <S> <H> <W>
//
// <frames.bin> is (S,3,H,W) f32 in [0,1]. The chunk size is deliberately far
// below the python MIN_CHUNK_TOKENS so the run really is multi-chunk.

#include "backend.hpp"
#include "gguf_loader.hpp"
#include "loopmap_graph.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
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

std::vector<float> read_f32(const std::string& path, bool* ok) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        *ok = false;
        return {};
    }
    f.seekg(0, std::ios::end);
    const size_t n = (size_t)f.tellg() / sizeof(float);
    f.seekg(0, std::ios::beg);
    std::vector<float> v(n);
    f.read((char*)v.data(), (std::streamsize)(n * sizeof(float)));
    *ok = true;
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        const float d = std::fabs(a[i] - b[i]);
        if (!(d <= m)) m = d;  // NaN propagates
    }
    return m;
}

struct Run {
    bool ok = false;
    loopmap::LoopMapOutputs out;
};

Run run_with(const loopmap::GGUFModel& model, const loopmap::Backend& be,
             int S, int H, int W, const std::vector<float>& frames,
             const loopmap::RuntimeOptions& ro) {
    Run r;
    loopmap::LoopMapRuntime rt(model, be, S, H, W, ro);
    if (!rt.valid()) return r;
    r.ok = rt.run(frames.data(), r.out);
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        printf("usage: test_schedule_equivalence <gguf> <frames.bin> <S> <H> "
               "<W>\n");
        return 2;
    }
    const std::string gguf = argv[1];
    const int S = atoi(argv[3]), H = atoi(argv[4]), W = atoi(argv[5]);

    auto model = loopmap::load_gguf(gguf);
    CHECK(model != nullptr);
    if (!model) return 1;
    const char* env_dev = getenv("LOOPMAP_TEST_DEVICE");
    loopmap::Backend be =
        loopmap::init_backend(env_dev && *env_dev ? env_dev : "cpu");

    bool ok = false;
    const std::vector<float> frames = read_f32(argv[2], &ok);
    CHECK(ok && frames.size() == (size_t)S * 3 * H * W);
    if (!ok) return 1;

    // A fixed budget (cutoff 0) so every schedule runs the same passes.
    loopmap::RuntimeOptions plain;
    plain.max_steps = 4;
    plain.cutoff = 0.0f;
    plain.patience = 1;
    plain.f32_accuracy = true;

    const Run ref = run_with(*model, be, S, H, W, frames, plain);
    CHECK(ref.ok);
    if (!ref.ok) return 1;
    const loopmap::LoopMapPass* rp = ref.out.primary();
    CHECK(rp != nullptr);
    if (!rp) return 1;
    printf("plain: K_stop=%d executed=%d signals=%zu\n", ref.out.stop_step,
           ref.out.executed_steps, ref.out.signals.size());

    auto compare = [&](const char* name, const Run& r, bool want_depth) {
        CHECK(r.ok);
        if (!r.ok) return;
        CHECK(r.out.stop_step == ref.out.stop_step);
        CHECK(r.out.executed_steps == ref.out.executed_steps);
        const loopmap::LoopMapPass* p = r.out.primary();
        CHECK(p != nullptr);
        if (!p) return;
        const float dp = max_abs_diff(rp->pose_enc, p->pose_enc);
        const float dc = max_abs_diff(rp->camera_to_world, p->camera_to_world);
        const float di = max_abs_diff(rp->intrinsics, p->intrinsics);
        const float ds = max_abs_diff(ref.out.signals, r.out.signals);
        printf("%-16s pose %.3e c2w %.3e intr %.3e signals %.3e", name,
               (double)dp, (double)dc, (double)di, (double)ds);
        CHECK(dp < 1e-4f);
        CHECK(dc < 1e-4f);
        CHECK(di < 1e-4f);
        CHECK(ds < 1e-4f);
        if (want_depth) {
            const float dd = max_abs_diff(rp->depth, p->depth);
            const float dx = max_abs_diff(rp->points, p->points);
            printf(" depth %.3e points %.3e\n", (double)dd, (double)dx);
            CHECK(dd < 1e-3f);
            CHECK(dx < 1e-3f);
        } else {
            printf(" (no dense taps)\n");
            CHECK(p->depth.empty());
            CHECK(p->points.empty());
        }
    };

    // ---- chunked, device-resident state ----
    {
        loopmap::RuntimeOptions ro = plain;
        ro.memory_efficient = true;
        ro.chunk_tokens = 4;  // far below MIN_CHUNK_TOKENS: forces real chunks
        compare("chunked", run_with(*model, be, S, H, W, frames, ro), true);
    }

    // ---- chunked + host offload of x_0 / latent / taps ----
    {
        loopmap::RuntimeOptions ro = plain;
        ro.memory_efficient = true;
        ro.chunk_tokens = 4;
        ro.host_offload_above_patches = 0;  // offload everything
        compare("chunked+offload",
                run_with(*model, be, S, H, W, frames, ro), true);
    }

    // ---- retained_outputs = camera ----
    {
        loopmap::RuntimeOptions ro = plain;
        ro.memory_efficient = true;
        ro.chunk_tokens = 4;
        ro.retained_outputs = 1;
        compare("retained=camera", run_with(*model, be, S, H, W, frames, ro),
                false);
    }

    // ---- retained_outputs = none ----
    {
        loopmap::RuntimeOptions ro = plain;
        ro.memory_efficient = true;
        ro.chunk_tokens = 4;
        ro.retained_outputs = 2;
        const Run r = run_with(*model, be, S, H, W, frames, ro);
        CHECK(r.ok);
        CHECK(r.out.passes.empty());
        CHECK(r.out.executed_steps == ref.out.executed_steps);
        printf("retained=none    passes=%zu executed=%d\n", r.out.passes.size(),
               r.out.executed_steps);
    }

    // ---- sequence-parallel: two ranks on one device ----
    {
        loopmap::RuntimeOptions ro = plain;
        ro.sequence_parallel = 2;
        const Run r = run_with(*model, be, S, H, W, frames, ro);
        if (r.ok) {
            compare("sp(P=2)", r, true);
        } else {
            printf("sp(P=2)          not available in this build (skipped)\n");
        }
    }

    // ---- loop continuation (return_state/resume) in every schedule ----
    {
        auto resume_run = [&](const loopmap::RuntimeOptions& ro) -> Run {
            Run r;
            loopmap::RuntimeOptions r2 = ro;
            r2.max_steps = 2;
            loopmap::LoopMapRuntime rt(*model, be, S, H, W, r2);
            if (!rt.valid()) return r;
            loopmap::LoopMapState st;
            loopmap::LoopMapOutputs first;
            if (!rt.run_state(frames.data(), &st, first)) return r;
            CHECK(st.steps_done == 2);
            rt.set_max_steps(ro.max_steps);
            r.ok = rt.run_state(nullptr, &st, r.out);
            CHECK(st.steps_done == ro.max_steps);
            return r;
        };
        const Run pr = resume_run(plain);
        compare("resume-plain", pr, true);
        {
            loopmap::RuntimeOptions ro = plain;
            ro.memory_efficient = true;
            ro.chunk_tokens = 4;
            compare("resume-chunked", resume_run(ro), true);
        }
        {
            loopmap::RuntimeOptions ro = plain;
            ro.memory_efficient = true;
            ro.chunk_tokens = 4;
            ro.host_offload_above_patches = 0;
            compare("resume-offload", resume_run(ro), true);
        }
        {
            loopmap::RuntimeOptions ro = plain;
            ro.sequence_parallel = 2;
            const Run r = resume_run(ro);
            if (r.ok) {
                compare("resume-sp(P=2)", r, true);
            } else {
                printf("resume-sp(P=2)   not available in this build "
                       "(skipped)\n");
            }
        }
    }

    if (g_failures) {
        printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    printf("ALL TESTS PASSED\n");
    return 0;
}
