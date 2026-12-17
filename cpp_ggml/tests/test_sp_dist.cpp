// Multi-process sequence-parallel test: a spawned worker process and rank 0
// exchange slice collectives over SpComm and must match the in-process
// sequence-parallel schedule.
//
// Summary of tests in this file:
// - split_views_contiguous: the rank slice helper matches the Python
//   split_views rule (earlier ranks take the remainder).
// - multi_process_matches_in_process_sp: two processes (rank 0 + one spawned
//   worker) reproduce the in-process sequence-parallel pass outputs, decode
//   pass, stopping signals and K_stop.
// - sparse_resume_matches_in_process_sp: accelerated sparse attention keeps
//   its per-rank k-means centroids across a save/load + run_dist resume; the
//   resumed final pass matches an uninterrupted in-process sparse SP run.
//
// Usage: test_sp_dist <gguf> <frames.bin> <S> <H> <W> [device]
//   device defaults to cpu; pass cpu/cuda/vulkan for the in-process reference
//   and both rank processes (the worker re-execs this binary).

#include "backend.hpp"
#include "gguf_loader.hpp"
#include "loopmap_graph.hpp"
#include "sp_comm.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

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
        if (!(d <= m)) m = d;
    }
    return m;
}

std::string self_exe() {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return "";
    buf[n] = 0;
    return std::string(buf);
}

loopmap::RuntimeOptions base_opts(bool sparse = false) {
    loopmap::RuntimeOptions ro;
    ro.max_steps = 3;
    ro.cutoff = 0.0f;
    ro.patience = 1;
    ro.f32_accuracy = true;
    if (sparse) {
        ro.memory_efficient = true;
        ro.chunk_tokens = 4;
        ro.accelerated = true;
        ro.accelerate_preset = "sparse";
        ro.dense_token_threshold = 0;
        ro.sparse_budget = 0.5f;
        ro.min_sampled_keys = 2;
        ro.warm_start_kmeans = true;
        ro.accelerate_seed = 31;
    }
    return ro;
}

int worker_main(int argc, char** argv) {
    // --worker rank world port gguf S H W device [sparse]
    if (argc < 10) return 2;
    const int rank = atoi(argv[2]);
    const int world = atoi(argv[3]);
    const int port = atoi(argv[4]);
    const std::string gguf = argv[5];
    const int S = atoi(argv[6]), H = atoi(argv[7]), W = atoi(argv[8]);
    const std::string device = argv[9];
    const bool sparse = argc >= 11 && std::strcmp(argv[10], "sparse") == 0;
    auto comm = loopmap::SpComm::connect_worker((uint16_t)port, rank, world);
    if (!comm) return 1;
    auto model = loopmap::load_gguf(gguf);
    if (!model) return 1;
    loopmap::BackendOptions bo;
    bo.device = device;
    loopmap::Backend be = loopmap::init_backend(bo);
    std::vector<int> counts;
    if (!loopmap::sp_split_views(S, world, counts)) return 1;
    int off = 0;
    for (int r = 0; r < rank; r++) off += counts[r];
    loopmap::SpRankConfig sp;
    sp.rank = rank;
    sp.world_size = world;
    sp.global_views = S;
    sp.offset = off;
    sp.view_counts = counts;
    sp.comm = comm.get();
    loopmap::RuntimeOptions opts = base_opts(sparse);
    if (sparse) opts.max_steps = 2;
    loopmap::LoopMapRuntime rt(*model, be, S, H, W, opts, sp);
    if (!rt.valid()) return 1;
    if (!comm->worker_send_status(1)) return 1;
    loopmap::LoopMapOutputs out;
    if (!rt.run_rank(nullptr, nullptr, out)) return 1;
    if (sparse) {
        // Second protocol run: rank 0 resumes after pass 2 and asks for pass 4.
        rt.set_max_steps(4);
        loopmap::LoopMapOutputs resumed;
        if (!rt.run_rank(nullptr, nullptr, resumed)) return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--worker") == 0)
        return worker_main(argc, argv);
    if (argc < 6) {
        printf("usage: test_sp_dist <gguf> <frames.bin> <S> <H> <W> "
               "[device]\n");
        return 2;
    }
    const std::string gguf = argv[1];
    const std::string frames_path = argv[2];
    const int S = atoi(argv[3]), H = atoi(argv[4]), W = atoi(argv[5]);
    const std::string device = argc >= 7 ? argv[6] : "cpu";

    // split_views helper matches Python (earlier ranks take the remainder).
    {
        std::vector<int> c;
        CHECK(loopmap::sp_split_views(5, 2, c) && c ==
                                              std::vector<int>({3, 2}));
        CHECK(loopmap::sp_split_views(7, 3, c) && c ==
                                              std::vector<int>({3, 2, 2}));
        CHECK(!loopmap::sp_split_views(1, 2, c));
        CHECK(!loopmap::sp_split_views(4, 1, c));
    }

    auto model = loopmap::load_gguf(gguf);
    CHECK(model != nullptr);
    if (!model) return 1;
    bool ok = false;
    const std::vector<float> frames = read_f32(frames_path, &ok);
    CHECK(ok && frames.size() == (size_t)S * 3 * H * W);
    if (!ok) return 1;

    loopmap::BackendOptions bo;
    bo.device = device;
    loopmap::Backend be = loopmap::init_backend(bo);

    // Reference: in-process sequence-parallel over the same view split.
    loopmap::RuntimeOptions ref_opts = base_opts();
    ref_opts.sequence_parallel = 2;
    loopmap::LoopMapOutputs ref;
    {
        loopmap::LoopMapRuntime rt(*model, be, S, H, W, ref_opts);
        CHECK(rt.valid());
        if (!rt.valid() || !rt.run(frames.data(), ref)) return 1;
    }
    printf("in-process sp: K_stop=%d executed=%d signals=%zu\n",
           ref.stop_step, ref.executed_steps, ref.signals.size());

    // Distributed: rank 0 + one spawned worker process.
    uint16_t port = 0;
    const int listen_fd = loopmap::SpComm::create_listener(&port);
    CHECK(listen_fd >= 0);
    if (listen_fd < 0) return 1;
    const std::string exe = self_exe();
    CHECK(!exe.empty());
    std::vector<std::string> wargs = {exe,
                                      "--worker",
                                      "1",
                                      "2",
                                      std::to_string((int)port),
                                      gguf,
                                      std::to_string(S),
                                      std::to_string(H),
                                      std::to_string(W),
                                      device};
    std::vector<char*> av;
    for (const auto& a : wargs) av.push_back(const_cast<char*>(a.c_str()));
    av.push_back(nullptr);
    pid_t pid = -1;
    const int rc = posix_spawn(&pid, exe.c_str(), nullptr, nullptr, av.data(),
                               environ);
    CHECK(rc == 0);
    if (rc != 0) return 1;
    auto comm = loopmap::SpComm::accept_workers(listen_fd, 2);
    CHECK(comm != nullptr);
    loopmap::LoopMapOutputs mp;
    if (comm) {
        std::vector<int> counts;
        CHECK(loopmap::sp_split_views(S, 2, counts));
        loopmap::SpRankConfig sp;
        sp.rank = 0;
        sp.world_size = 2;
        sp.global_views = S;
        sp.offset = 0;
        sp.view_counts = counts;
        sp.comm = comm.get();
        loopmap::RuntimeOptions opts = base_opts();
        loopmap::LoopMapRuntime rt(*model, be, S, H, W, opts, sp);
        CHECK(rt.valid());
        std::vector<int32_t> statuses;
        CHECK(comm->root_recv_statuses(statuses) && statuses[1] == 1);
        if (rt.valid() && !rt.run_rank(frames.data(), nullptr, mp)) {
            CHECK(false && "run_rank failed");
        }
        comm->close();
    }
    int wstatus = 0;
    waitpid(pid, &wstatus, 0);
    CHECK(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

    CHECK(mp.stop_step == ref.stop_step);
    CHECK(mp.stopped == ref.stopped);
    CHECK(mp.executed_steps == ref.executed_steps);
    const float ds = max_abs_diff(mp.signals, ref.signals);
    const loopmap::LoopMapPass* rp = ref.primary();
    const loopmap::LoopMapPass* pp = mp.primary();
    CHECK(rp != nullptr && pp != nullptr);
    if (rp && pp) {
        const float dp = max_abs_diff(rp->pose_enc, pp->pose_enc);
        const float dc =
            max_abs_diff(rp->camera_to_world, pp->camera_to_world);
        const float di = max_abs_diff(rp->intrinsics, pp->intrinsics);
        const float dd = max_abs_diff(rp->depth, pp->depth);
        const float dpt = max_abs_diff(rp->points, pp->points);
        printf("multi-process: pose %.3e c2w %.3e intr %.3e depth %.3e "
               "points %.3e signals %.3e\n",
               (double)dp, (double)dc, (double)di, (double)dd, (double)dpt,
               (double)ds);
        CHECK(dp < 1e-5f);
        CHECK(dc < 1e-5f);
        CHECK(di < 1e-5f);
        CHECK(dd < 1e-5f);
        CHECK(dpt < 1e-5f);
    } else {
        printf("multi-process: missing decoded pass\n");
    }
    CHECK(ds < 1e-5f);

    // ---- accelerated sparse resume across processes + state file ----
    // Reference: an uninterrupted in-process sparse SP run over the same
    // view split. The multi-process run is stopped after pass 2, its state is
    // written/read through the v2 LoopState codec (centroid sessions
    // included), then resumed to pass 4. Both ranks must restore their own
    // centroids, so the resumed final pass has to match the full run.
    {
        loopmap::RuntimeOptions full_opts = base_opts(true);
        full_opts.max_steps = 4;
        full_opts.sequence_parallel = 2;
        loopmap::LoopMapOutputs full;
        {
            loopmap::LoopMapRuntime rt(*model, be, S, H, W, full_opts);
            CHECK(rt.valid());
            CHECK(rt.run(frames.data(), full));
        }
        printf("in-process sparse sp: K_stop=%d executed=%d signals=%zu\n",
               full.stop_step, full.executed_steps, full.signals.size());

        uint16_t port = 0;
        const int listen_fd = loopmap::SpComm::create_listener(&port);
        CHECK(listen_fd >= 0);
        if (listen_fd >= 0) {
            const std::string exe = self_exe();
            CHECK(!exe.empty());
            std::vector<std::string> wargs = {
                exe, "--worker", "1", "2", std::to_string((int)port),
                gguf, std::to_string(S), std::to_string(H),
                std::to_string(W), device, "sparse"};
            std::vector<char*> av;
            for (const auto& a : wargs)
                av.push_back(const_cast<char*>(a.c_str()));
            av.push_back(nullptr);
            pid_t pid = -1;
            const int rc = posix_spawn(&pid, exe.c_str(), nullptr, nullptr,
                                       av.data(), environ);
            CHECK(rc == 0);
            if (rc == 0) {
                auto comm = loopmap::SpComm::accept_workers(listen_fd, 2);
                CHECK(comm != nullptr);
                if (comm) {
                    std::vector<int> counts;
                    CHECK(loopmap::sp_split_views(S, 2, counts));
                    loopmap::SpRankConfig sp;
                    sp.rank = 0;
                    sp.world_size = 2;
                    sp.global_views = S;
                    sp.offset = 0;
                    sp.view_counts = counts;
                    sp.comm = comm.get();
                    loopmap::RuntimeOptions opts = base_opts(true);
                    opts.max_steps = 2;
                    loopmap::LoopMapRuntime rt(*model, be, S, H, W, opts,
                                               sp);
                    CHECK(rt.valid());
                    std::vector<int32_t> statuses;
                    CHECK(comm->root_recv_statuses(statuses) &&
                          statuses[1] == 1);
                    loopmap::LoopMapState st;
                    loopmap::LoopMapOutputs first;
                    CHECK(rt.run_rank(frames.data(), &st, first));
                    CHECK(st.sparse_sessions.size() == 2);
                    bool any_centroids = false;
                    for (const auto& sess : st.sparse_sessions)
                        for (const auto& c : sess.centroids)
                            any_centroids = any_centroids || !c.empty();
                    CHECK(any_centroids);
                    const std::string tmp =
                        "/tmp/loopmap_sparse_resume_dist_" +
                        std::to_string((int)getpid()) + ".state";
                    CHECK(loopmap::save_loopmap_state(st, tmp));
                    loopmap::LoopMapState loaded;
                    CHECK(loopmap::load_loopmap_state(tmp, loaded));
                    unlink(tmp.c_str());
                    CHECK(loaded.sparse_sessions.size() == 2);
                    rt.set_max_steps(4);
                    loopmap::LoopMapOutputs resumed;
                    const bool ok = rt.run_rank(nullptr, &loaded, resumed);
                    CHECK(ok);
                    if (ok) {
                        const loopmap::LoopMapPass* fp = full.primary();
                        const loopmap::LoopMapPass* rr = resumed.primary();
                        CHECK(fp != nullptr && rr != nullptr);
                        if (fp && rr) {
                            const float dp =
                                max_abs_diff(fp->pose_enc, rr->pose_enc);
                            const float dd =
                                max_abs_diff(fp->depth, rr->depth);
                            const float dpt =
                                max_abs_diff(fp->points, rr->points);
                            const float dss =
                                max_abs_diff(full.signals, resumed.signals);
                            printf("sparse resume dist: pose %.3e depth %.3e "
                                   "points %.3e signals %.3e sessions=%zu\n",
                                   (double)dp, (double)dd, (double)dpt,
                                   (double)dss, loaded.sparse_sessions.size());
                            CHECK(dp < 1e-5f);
                            CHECK(dd < 1e-5f);
                            CHECK(dpt < 1e-5f);
                            CHECK(dss < 1e-5f);
                        }
                    }
                    comm->close();
                }
                int wstatus = 0;
                waitpid(pid, &wstatus, 0);
                CHECK(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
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
