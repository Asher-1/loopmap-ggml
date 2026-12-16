// Graph rebuild / shape independence tests.
//
// Summary of tests in this file:
// - shapes_rebuild: a runtime is built and run for several (S, H, W) shapes;
//   every shape must produce finite outputs at the requested resolution.
// - shared_weights_runtime: a second runtime on the SAME staged weights (the
//   shared-weights constructor) produces the same result as a fresh runtime.
// - single_view_runs: S = 1 works (the special-token concat takes its
//   S == 1 branch) and still decodes a camera.
//
// Usage: test_s2_independence <gguf>

#include "backend.hpp"
#include "gguf_loader.hpp"
#include "loopmap_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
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

std::vector<float> make_frames(int S, int H, int W) {
    std::vector<float> v((size_t)S * 3 * H * W);
    uint32_t s = 777u;
    for (float& x : v) {
        s = s * 1664525u + 1013904223u;
        x = (float)(s >> 8) / (float)(1u << 24);
    }
    return v;
}

bool outputs_sane(const loopmap::LoopMapOutputs& o, int S, int H, int W) {
    if (o.out_h != H || o.out_w != W) return false;
    const loopmap::LoopMapPass* p = o.primary();
    if (!p) return false;
    if (p->depth.size() != (size_t)S * H * W) return false;
    if (p->points.size() != (size_t)S * H * W * 3) return false;
    if (p->pose_enc.size() != (size_t)S * 9) return false;
    for (float d : p->depth)
        if (!std::isfinite(d) || !(d > 0.0f)) return false;
    for (float v : p->pose_enc)
        if (!std::isfinite(v)) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("usage: test_s2_independence <gguf>\n");
        return 2;
    }
    auto model = loopmap::load_gguf(argv[1]);
    CHECK(model != nullptr);
    if (!model) return 1;
    const char* env_dev = getenv("LOOPMAP_TEST_DEVICE");
    loopmap::Backend be =
        loopmap::init_backend(env_dev && *env_dev ? env_dev : "cpu");

    loopmap::RuntimeOptions ro;
    ro.f32_accuracy = true;
    ro.max_steps = 2;
    ro.cutoff = 0.0f;

    // ---- several shapes, one process ----
    const int shapes[4][3] = {{1, 64, 64}, {2, 64, 64}, {3, 48, 64}, {2, 64, 48}};
    std::vector<float> ref_depth;
    for (const auto& sh : shapes) {
        const int S = sh[0], H = sh[1], W = sh[2];
        loopmap::LoopMapRuntime rt(*model, be, S, H, W, ro);
        CHECK(rt.valid());
        if (!rt.valid()) continue;
        const std::vector<float> frames = make_frames(S, H, W);
        loopmap::LoopMapOutputs out;
        CHECK(rt.run(frames.data(), out));
        CHECK(outputs_sane(out, S, H, W));
        CHECK(out.executed_steps == 2);
        CHECK(out.signals.size() == 1);
        if (S == 2 && H == 64 && W == 64) ref_depth = out.primary()->depth;
    }

    // ---- shared weights: same result as a fresh runtime ----
    {
        const int S = 2, H = 64, W = 64;
        const std::vector<float> frames = make_frames(S, H, W);
        loopmap::LoopMapRuntime owner(*model, be, S, H, W, ro);
        CHECK(owner.valid());
        loopmap::LoopMapRuntime shared(owner, S, H, W, ro);
        CHECK(shared.valid());
        loopmap::LoopMapOutputs a, b;
        CHECK(owner.run(frames.data(), a));
        CHECK(shared.run(frames.data(), b));
        CHECK(outputs_sane(a, S, H, W) && outputs_sane(b, S, H, W));
        CHECK(a.primary()->depth.size() == b.primary()->depth.size());
        CHECK(std::equal(a.primary()->depth.begin(), a.primary()->depth.end(),
                         b.primary()->depth.begin()));
        // the shared runtime must match the independently staged one too
        CHECK(!ref_depth.empty());
        CHECK(ref_depth.size() == a.primary()->depth.size());
        CHECK(std::equal(ref_depth.begin(), ref_depth.end(),
                         a.primary()->depth.begin()));
    }

    printf(g_failures ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", g_failures);
    return g_failures ? 1 : 0;
}
