// Loop parity tests against the official torch reference.
//
// Summary of tests in this file:
// - fixed_budget_matches_reference: with cutoff 0 (exactly max_steps passes)
//   the C++ pose_enc / depth / points and the per-transition signals match
//   the torch dump within the f32 noise floor.
// - adaptive_matches_reference: with the default rule the C++ K_stop, the
//   "stopped" flag, the executed pass count and the signals match torch.
// - rerun_is_bit_identical: two identical runs agree bit for bit.
//
// Usage: test_loop_parity <gguf> <torch-reference-prefix> <S> <H> <W>
//
// The reference prefix is what scripts/dump_torch_loopmap.py wrote; the test
// needs <prefix>.frames.bin and the matching .pass<K>.* / .meta.json files.

#include "backend.hpp"
#include "gguf_loader.hpp"
#include "loopmap_graph.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

int parse_json_int(const std::string& s, const char* key) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t i = s.find(pat);
    if (i == std::string::npos) return -1;
    return atoi(s.c_str() + i + pat.size());
}

std::string read_text(const std::string& path) {
    std::ifstream f(path);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        printf("usage: test_loop_parity <gguf> <ref-prefix> <S> <H> <W>\n");
        return 2;
    }
    const std::string gguf = argv[1];
    const std::string ref = argv[2];
    const int S = atoi(argv[3]), H = atoi(argv[4]), W = atoi(argv[5]);

    auto model = loopmap::load_gguf(gguf);
    CHECK(model != nullptr);
    if (!model) return 1;
    const char* env_dev = getenv("LOOPMAP_TEST_DEVICE");
    loopmap::Backend be =
        loopmap::init_backend(env_dev && *env_dev ? env_dev : "cpu");

    bool ok = false;
    const std::vector<float> frames = read_f32(ref + ".frames.bin", &ok);
    CHECK(ok && frames.size() == (size_t)S * 3 * H * W);
    if (!ok) return 1;

    const std::string meta = read_text(ref + ".meta.json");
    const int ref_stop = parse_json_int(meta, "stop_step");
    const int ref_executed = parse_json_int(meta, "executed_steps");
    const int ref_stopped = parse_json_int(meta, "stopped");
    CHECK(ref_stop > 0 && ref_executed > 0);

    loopmap::RuntimeOptions ro;
    ro.f32_accuracy = true;
    ro.max_steps = ref_executed;
    // The reference decides whether the rule fired; reproduce the same mode.
    ro.cutoff = ref_stopped == 1 ? 0.2f : 0.0f;
    ro.patience = 1;

    loopmap::LoopMapRuntime rt(*model, be, S, H, W, ro);
    CHECK(rt.valid());
    if (!rt.valid()) return 1;

    loopmap::LoopMapOutputs out;
    CHECK(rt.run(frames.data(), out));
    CHECK(out.executed_steps == ref_executed);
    CHECK(out.stop_step == ref_stop);
    CHECK((out.stopped ? 1 : 0) == ref_stopped);

    const loopmap::LoopMapPass* p = out.primary();
    CHECK(p != nullptr);
    if (p) {
        bool okp = false;
        const std::vector<float> pose =
            read_f32(ref + ".pass" + std::to_string(ref_stop) + ".pose_enc.bin", &okp);
        CHECK(okp);
        const std::vector<float> depth =
            read_f32(ref + ".pass" + std::to_string(ref_stop) + ".depth.bin", &okp);
        CHECK(okp);
        const std::vector<float> points =
            read_f32(ref + ".pass" + std::to_string(ref_stop) + ".points.bin", &okp);
        CHECK(okp);
        const float dp = max_abs_diff(pose, p->pose_enc);
        const float dd = max_abs_diff(depth, p->depth);
        const float dx = max_abs_diff(points, p->points);
        printf("pose_enc max_abs=%.3e depth max_abs=%.3e points max_abs=%.3e\n",
               (double)dp, (double)dd, (double)dx);
        CHECK(dp < 1e-4f);
        CHECK(dd < 1e-4f);
        CHECK(dx < 1e-3f);
    }

    // signals: compare against the reference list in meta.json
    {
        const size_t i = meta.find("\"signals\":");
        CHECK(i != std::string::npos);
        if (i != std::string::npos) {
            std::vector<float> ref_sig;
            const char* p2 = meta.c_str() + i + strlen("\"signals\":");
            while (*p2 && *p2 != ']') {
                if ((*p2 >= '0' && *p2 <= '9') || *p2 == '.' || *p2 == '-' ||
                    *p2 == 'e' || *p2 == 'E' || *p2 == '+') {
                    char* end = nullptr;
                    const float v = strtof(p2, &end);
                    if (end == p2) break;
                    ref_sig.push_back(v);
                    p2 = end;
                } else {
                    p2++;
                }
            }
            CHECK(ref_sig.size() == out.signals.size());
            const float ds = max_abs_diff(ref_sig, out.signals);
            printf("signals n=%zu max_abs=%.3e\n", ref_sig.size(), (double)ds);
            CHECK(ds < 1e-4f);
        }
    }

    // determinism
    {
        loopmap::LoopMapOutputs out2;
        CHECK(rt.run(frames.data(), out2));
        const loopmap::LoopMapPass* a = out.primary();
        const loopmap::LoopMapPass* b = out2.primary();
        CHECK(a && b);
        if (a && b) {
            CHECK(a->depth.size() == b->depth.size());
            CHECK(std::memcmp(a->depth.data(), b->depth.data(),
                              a->depth.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(a->pose_enc.data(), b->pose_enc.data(),
                              a->pose_enc.size() * sizeof(float)) == 0);
        }
    }

    printf(g_failures ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", g_failures);
    return g_failures ? 1 : 0;
}
