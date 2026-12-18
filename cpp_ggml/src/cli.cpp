// loopmap-cli: run LoopMap from GGUF weights, end to end in C++.
//
// Input paths (unified funnel — exactly one source; see load_frames):
//   --bin frames.bin --H h --W w --S n
//       raw f32 frames in [0,1], torch (S,3,H,W) order. This is the bit-exact
//       parity path: the official python loader (PIL bicubic) writes the
//       file, so decode/resize differences are out of the parity equation.
//   --bin-list list.txt --H h --W w --S n
//       many frame files at ONE shape, one process: each line is
//       "<frames.bin> <out_prefix>"; the graphs are built once (a per-sample
//       process would reload the multi-GB GGUF every time).
//   --serve --H h --W w --S n
//       the stdin-driven variant of --bin-list: one "<frames.bin>
//       <out_prefix>" line in, one "OK" / "ERR ..." line out.
//   --bin-u8 frames_u8.bin --H h --W w --S n
//       raw uint8 frames in [0,255] (same CHW order).
//   --images a.jpg [b.jpg ...] [--image-size 512]
//            [--resize-mode strict|stretch|balanced|max_size]
//       image files (stb decode) or a directory (expanded to its image files
//       in sorted order). Default mode strict mirrors
//       loopmap.inference.load_images (EXIF, long-side grid, 1% aspect check;
//       stb vs PIL resampler is the only numeric difference).
//
// The refinement loop (loopmap.inference.LoopMapper.loop):
//   --max-steps N   upper bound on the passes (default 32)
//   --cutoff F      latent-token RMSE cutoff (default 0.2)
//   --patience N    consecutive transitions below the cutoff (default 1)
//   --decode-steps K[,K...]  extra passes to decode besides K_stop
//   --no-adaptive   fixed budget: exactly --max-steps passes (cutoff = 0)
//   --save-state FILE        write the continuation state (LoopState) after
//                            the loop
//   --resume-state FILE      continue a saved state (no image/frames input;
//                            pass --max-steps M or --continue-steps N)
//   --continue-steps N       with --resume-state: run N more passes
//                            (LoopMapper.continue_loop)
//   --accelerate P           unified acceleration preset (default auto):
//                            auto|balanced|sparse|low_vram|off
//   --accelerate-backend B   upstream AcceleratedInference.backend selector:
//                            auto|triton|pytorch (native ggml path; triton is
//                            accepted only on CUDA/Vulkan for upstream parity)
//   --memory-efficient P     unified memory schedule preset (default auto):
//                            auto|on|offload|low_vram|off
//   --no-quantize-weights    disable default W8A16 trunk quantisation
//   C++ explicit overrides: --dense-token-threshold N, --sparse-budget F,
//   --min-sampled-keys N, --no-warm-start-kmeans, --accelerate-seed N,
//   --chunk-tokens N, --host-offload-above-patches N,
//   --retained-outputs auto|dense|camera|none
//
// Multi-process sequence-parallel (ParallelLoopMapper):
//   --num-gpus P (alias --sequence-parallel-processes P)
//       rank 0 stays in this process (device index 0 for --device cuda) and
//       spawns P-1 worker processes via the same binary; each rank owns its
//       views + backend + weights and the ranks exchange slices over a
//       loopback TCP collective layer. --device cpu runs P CPU processes and
//       an explicit index (--device cuda:0) reuses one device for protocol
//       verification on a single-GPU host. Single-shot runs only.
//
// Outputs, per decoded pass K:
//   <prefix>.pass<K>.pose_enc.bin   (S*9  f32, torch (S,9))
//   <prefix>.pass<K>.c2w.bin        (S*16 f32, row-major, relative to view 0)
//   <prefix>.pass<K>.intrinsics.bin (S*9  f32, row-major)
//   <prefix>.pass<K>.depth.bin      (S*H*W f32, torch (S,H,W))
//   <prefix>.pass<K>.points.bin     (S*H*W*3 f32, torch (S,H,W,3))
// plus the K_stop aliases <prefix>.{pose_enc,c2w,intrinsics,depth,points}.bin
// and <prefix>.meta.json (stop_step / stopped / executed_steps / signals /
// timings). --timing additionally prints the phase breakdown to stderr.

#include "backend.hpp"
#include "common.hpp"
#include "gguf_loader.hpp"
#include "image_io.hpp"
#include "loopmap_graph.hpp"
#include "schedule.hpp"
#include "sp_comm.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <spawn.h>
#include <sstream>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#ifdef __linux__
#  include <sys/prctl.h>
#endif

extern char** environ;

using namespace loopmap;

namespace {

double steady_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// The one tensor the graph consumes: (S,3,H,W) f32 in [0,1], C order.
struct Frames {
    std::vector<float> data;
    int S = 0, H = 0, W = 0;
};

bool expand_image_paths(const std::vector<std::string>& in,
                        std::vector<std::string>& out) {
    namespace fs = std::filesystem;
    static const char* kExts[] = {".jpg", ".jpeg", ".png", ".bmp",
                                  ".webp", ".tga", ".pgm", ".ppm"};
    for (const auto& p : in) {
        std::error_code ec;
        if (!fs::is_directory(p, ec)) {
            out.push_back(p);
            continue;
        }
        std::vector<std::string> hits;
        for (const auto& e : fs::directory_iterator(p, ec)) {
            if (!e.is_regular_file()) continue;
            std::string ext = e.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            for (const char* k : kExts) {
                if (ext == k) {
                    hits.push_back(e.path().string());
                    break;
                }
            }
        }
        if (hits.empty()) {
            log_error("no image files in directory: %s", p.c_str());
            return false;
        }
        std::sort(hits.begin(), hits.end());
        out.insert(out.end(), hits.begin(), hits.end());
    }
    return true;
}

// Unified input funnel: every supported source is normalized here, so
// nothing below this point knows where the frames came from. The
// checkpoint's mean/std is applied as the first graph op inside the runtime,
// NOT here — [0,1] is the funnel contract.
bool load_frames(const std::string& bin_f32, const std::string& bin_u8,
                 const std::vector<std::string>& image_entries, int H, int W,
                 int S_in, int image_size, int patch_size,
                 const std::string& resize_mode, Frames& fr) {
    const int n_sources =
        !bin_f32.empty() + !bin_u8.empty() + !image_entries.empty();
    if (n_sources == 0) {
        log_error("no input: use --bin, --bin-u8 or --images");
        return false;
    }
    if (n_sources > 1) {
        log_error("--bin/--bin-u8/--images are mutually exclusive");
        return false;
    }

    if (!bin_f32.empty()) {
        if (H <= 0 || W <= 0 || S_in <= 0) {
            log_error("--bin requires --H/--W/--S");
            return false;
        }
        std::vector<uint8_t> raw = read_file_bytes(bin_f32);
        const size_t want = (size_t)S_in * 3 * H * W * sizeof(float);
        if (raw.size() != want) {
            log_error("bin size %zu != expected %zu", raw.size(), want);
            return false;
        }
        fr.S = S_in;
        fr.H = H;
        fr.W = W;
        fr.data.resize(want / sizeof(float));
        memcpy(fr.data.data(), raw.data(), want);
        return true;
    }

    if (!bin_u8.empty()) {
        if (H <= 0 || W <= 0 || S_in <= 0) {
            log_error("--bin-u8 requires --H/--W/--S");
            return false;
        }
        std::vector<uint8_t> raw = read_file_bytes(bin_u8);
        const size_t n = (size_t)S_in * 3 * H * W;
        if (raw.size() != n) {
            log_error("bin-u8 size %zu != expected %zu", raw.size(), n);
            return false;
        }
        fr.S = S_in;
        fr.H = H;
        fr.W = W;
        fr.data.resize(n);
        for (size_t i = 0; i < n; i++)
            fr.data[i] = (float)raw[i] / 255.0f;  // [0,255] -> [0,1]
        return true;
    }

    std::vector<std::string> paths;
    if (!expand_image_paths(image_entries, paths)) return false;
    if (!load_images_official(paths, image_size, patch_size, fr.data, fr.H,
                              fr.W, resize_mode))
        return false;
    fr.S = (int)paths.size();
    log_info("preprocessed %d image(s) -> %dx%d (%s, res=%d, patch=%d)", fr.S,
             fr.W, fr.H, resize_mode.c_str(), image_size, patch_size);
    return true;
}

bool write_f32(const std::string& path, const std::vector<float>& v) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        log_error("cannot write %s", path.c_str());
        return false;
    }
    const size_t nw = v.empty() ? 0 : fwrite(v.data(), sizeof(float), v.size(), f);
    const bool ok = nw == v.size() && fclose(f) == 0;
    if (!ok) log_error("short write on %s", path.c_str());
    return ok;
}

bool write_pass(const LoopMapPass& p, const std::string& base) {
    return write_f32(base + ".pose_enc.bin", p.pose_enc) &&
           write_f32(base + ".c2w.bin", p.camera_to_world) &&
           write_f32(base + ".intrinsics.bin", p.intrinsics) &&
           write_f32(base + ".depth.bin", p.depth) &&
           write_f32(base + ".points.bin", p.points);
}

bool write_outputs(const LoopMapOutputs& o, const std::string& prefix,
                   bool timing) {
    for (const auto& [k, pass] : o.passes) {
        if (!write_pass(pass, prefix + ".pass" + std::to_string(k)))
            return false;
    }
    const LoopMapPass* primary = o.primary();
    if (primary) {
        if (!write_pass(*primary, prefix)) return false;
    } else {
        // A continued loop returns only the passes decoded by this call; a
        // historical K_stop decoded by an earlier call has no alias outputs.
        log_info("no pass decoded for K_stop=%d in this call", o.stop_step);
    }

    // The stop record is written twice on purpose: `.meta.json` is what the
    // gate / bench scripts read, and `.stop.json` is the artifact name the
    // plan's P0.4 contract lists next to the tensor outputs. Same bytes.
    std::ostringstream meta;
    meta << "{\n";
    meta << "  \"stop_step\": " << o.stop_step << ",\n";
    meta << "  \"stopped\": " << (o.stopped ? "true" : "false") << ",\n";
    meta << "  \"executed_steps\": " << o.executed_steps << ",\n";
    meta << "  \"passes\": [";
    bool first = true;
    for (const auto& [k, _] : o.passes) {
        meta << (first ? "" : ", ") << k;
        first = false;
    }
    meta << "],\n  \"signals\": [";
    for (size_t i = 0; i < o.signals.size(); i++) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%.9g", (double)o.signals[i]);
        meta << (i ? ", " : "") << buf;
    }
    meta << "],\n  \"out_h\": " << o.out_h << ",\n";
    meta << "  \"out_w\": " << o.out_w << ",\n";
    meta << "  \"weights_buffer_bytes\": " << o.weights_buffer_bytes
         << ",\n";
    meta << "  \"w8a16_resident_bytes\": " << o.w8a16_resident_bytes
         << ",\n";
    meta << "  \"w8a16_f16_bytes\": " << o.w8a16_f16_bytes << ",\n";
    meta << "  \"device_free_bytes\": " << o.device_free_bytes << ",\n";
    meta << "  \"device_total_bytes\": " << o.device_total_bytes << ",\n";
    meta << "  \"timing_ms\": {";
    first = true;
    for (const auto& [k, v] : o.timing_ms) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%.4f", v);
        meta << (first ? "\n    \"" : ",\n    \"") << k << "\": " << buf;
        first = false;
    }
    meta << (first ? "}\n" : "\n  }\n");
    if (!o.iterations_ms.empty()) {
        meta << ",\n  \"iterations_ms\": [";
        for (size_t i = 0; i < o.iterations_ms.size(); i++) {
            char buf[64];
            snprintf(buf, sizeof(buf), "%.4f", o.iterations_ms[i]);
            meta << (i ? ", " : "") << buf;
        }
        meta << "]";
    }
    meta << "}\n";
    for (const char* suffix : {".meta.json", ".stop.json"}) {
        const std::string path = prefix + suffix;
        std::ofstream f(path);
        if (!f) {
            log_error("cannot write %s", path.c_str());
            return false;
        }
        f << meta.str();
    }
    if (timing) {
        for (const auto& [k, v] : o.timing_ms)
            fprintf(stderr, "TIMING %-16s %10.3f ms\n", k.c_str(), v);
    }
    return true;
}

std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

// ---- multi-process sequence-parallel helpers (ParallelLoopMapper) ----
struct CliInitHeader {
    int32_t version;
    int32_t h, w, s;
    int32_t world_size;
    int32_t max_steps;
    int32_t patience;
    int32_t decode_n;
    float cutoff;
    int32_t pad;
};
static_assert(sizeof(CliInitHeader) == 10 * 4, "POD");

std::string ascii_lower(std::string v) {
    for (char& c : v)
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return v;
}

bool rank_devices_for(const std::string& base, int P,
                      std::vector<std::string>& devs) {
    const std::string w = ascii_lower(base.empty() ? "auto" : base);
    devs.assign((size_t)P, w);
    auto fill_indexed = [&](const char* prefix, int count) -> bool {
        if (count < P) {
            log_error("--num-gpus %d needs %d %s device(s), but only %d are "
                      "visible; pass an explicit shared device (e.g. "
                      "--device %s:0) to run multiple processes on one device",
                      P, P, prefix, count, prefix);
            return false;
        }
        for (int r = 0; r < P; r++)
            devs[r] = std::string(prefix) + ":" + std::to_string(r);
        return true;
    };
    if (w == "cpu") return true;
    if (w == "auto") {
        const int nc = backend_cuda_device_count();
        const int nv = backend_vulkan_device_count();
        const bool nm = backend_device_available("metal") != 0;
        for (BackendKind kind :
             backend_auto_order(nc > 0, nm, nv > 0)) {
            if (kind == BackendKind::Cuda) return fill_indexed("cuda", nc);
            if (kind == BackendKind::Metal) return true;  // shared Metal device
            if (kind == BackendKind::Vulkan)
                return fill_indexed("vulkan", nv);
            break;  // CPU fallback, matching init_backend("auto")
        }
        return true;  // CPU fallback, matching init_backend("auto")
    }
    if (w == "cuda") return fill_indexed("cuda", backend_cuda_device_count());
    if (w == "vulkan")
        return fill_indexed("vulkan", backend_vulkan_device_count());
    if (w == "metal" || w.rfind("cuda", 0) == 0 ||
        w.rfind("vulkan", 0) == 0)
        return true;  // explicit index: reuse the named device for every rank
    log_error("--num-gpus: unsupported --device '%s'", base.c_str());
    return false;
}

std::string self_exe_path() {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return "";
    buf[n] = 0;
    return std::string(buf);
}

pid_t spawn_process(const std::string& exe,
                    const std::vector<std::string>& args) {
    std::vector<char*> av;
    av.reserve(args.size() + 1);
    for (const auto& a : args) av.push_back(const_cast<char*>(a.c_str()));
    av.push_back(nullptr);
    pid_t pid = -1;
    const int rc =
        posix_spawn(&pid, exe.c_str(), nullptr, nullptr, av.data(), environ);
    if (rc != 0) {
        log_error("sequence-parallel: posix_spawn(%s) failed: %s", exe.c_str(),
                  strerror(rc));
        return -1;
    }
    return pid;
}

struct WorkerGuard {
    std::vector<pid_t> pids;
    SpComm* comm = nullptr;
    ~WorkerGuard() {
        if (comm) comm->close();
        std::vector<bool> done(pids.size(), false);
        int left = (int)pids.size();
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (left > 0) {
            for (size_t i = 0; i < pids.size(); i++) {
                if (done[i]) continue;
                int status = 0;
                const pid_t r = waitpid(pids[i], &status, WNOHANG);
                if (r == pids[i] || (r < 0 && errno == ECHILD)) {
                    done[i] = true;
                    left--;
                }
            }
            if (left == 0) break;
            if (std::chrono::steady_clock::now() > deadline) {
                for (size_t i = 0; i < pids.size(); i++)
                    if (!done[i]) kill(pids[i], SIGKILL);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        for (size_t i = 0; i < pids.size(); i++)
            if (!done[i]) waitpid(pids[i], nullptr, 0);
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, bin_path, bin_u8_path, out_prefix = "/tmp/loopmap";
    std::string bin_list;
    std::string save_state_path, resume_state_path;
    std::string device = "auto";
    bool serve = false;
    std::vector<std::string> images;
    int H = 0, W = 0, S = 0;
    int image_size = 0;  // 0 = the checkpoint's nominal resolution
    std::string resize_mode = "strict";
    int repeats = 1, warmup = 0, cpu_threads = 0;
    bool timing = false;
    bool cuda_tf32 = false;
    bool vk_coopmat2 = false;
    bool max_steps_given = false, cutoff_given = false;
    bool patience_given = false, no_adaptive_given = false;
    bool continue_given = false;
    int continue_steps = 0;
    int num_gpus = 1;
    int sp_worker_rank = -1;
    int sp_world = 0;
    int sp_master_port = 0;
    RuntimeOptions ropts;
    ScheduleOptions sched;  // unified accelerate / memory_efficient presets
    // The parity profile is the DEFAULT (same as the C API's
    // loopmap_options_set_f32_accuracy, default 1): F32 attention built from
    // explicit ops instead of ggml_flash_attn_ext, plus the Vulkan
    // f32-accuracy shader knobs. Without it the GPU backends drift past the
    // torch floor (Vulkan f16 gate: c2w 1.0e-1, depth 1.1e-3 on the gate
    // frames). --no-f32-accuracy opts into the fast kernels.
    ropts.f32_accuracy = true;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                log_error("%s requires a value", what);
                exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = next("--model");
        else if (a == "--bin") bin_path = next("--bin");
        else if (a == "--bin-u8") bin_u8_path = next("--bin-u8");
        else if (a == "--bin-list") bin_list = next("--bin-list");
        else if (a == "--serve") serve = true;
        else if (a == "--images") {
            images.push_back(next("--images"));
            // The documented form accepts several paths after one --images
            // ("--images a.jpg b.jpg"); repeated --images flags also work.
            while (i + 1 < argc) {
                const std::string b = argv[i + 1];
                if (b.rfind("--", 0) == 0 || b == "-h") break;
                images.push_back(b);
                i++;
            }
        }
        else if (a == "--H") H = std::stoi(next("--H"));
        else if (a == "--W") W = std::stoi(next("--W"));
        else if (a == "--S") S = std::stoi(next("--S"));
        else if (a == "--image-size") image_size = std::stoi(next("--image-size"));
        else if (a == "--resize-mode") resize_mode = next("--resize-mode");
        else if (a == "--out-prefix") out_prefix = next("--out-prefix");
        else if (a == "--dump-dir") ropts.dump_dir = next("--dump-dir");
        else if (a == "--dot") ropts.dot_path = next("--dot");
        else if (a == "--timing") timing = true;
        else if (a == "--f32-accuracy") ropts.f32_accuracy = true;
        else if (a == "--no-f32-accuracy") ropts.f32_accuracy = false;
        else if (a == "--cuda-tf32") cuda_tf32 = true;
        else if (a == "--vk-coopmat2") vk_coopmat2 = true;
        else if (a == "--threads") cpu_threads = std::stoi(next("--threads"));
        else if (a == "--device") device = next("--device");
        else if (a == "--repeats") repeats = std::stoi(next("--repeats"));
        else if (a == "--warmup") warmup = std::stoi(next("--warmup"));
        else if (a == "--max-steps") {
            ropts.max_steps = std::stoi(next("--max-steps"));
            max_steps_given = true;
        }
        else if (a == "--cutoff") {
            ropts.cutoff = std::stof(next("--cutoff"));
            cutoff_given = true;
        }
        else if (a == "--patience") {
            ropts.patience = std::stoi(next("--patience"));
            patience_given = true;
        }
        else if (a == "--decode-steps")
            ropts.decode_steps = parse_int_list(next("--decode-steps"));
        else if (a == "--no-adaptive") {
            ropts.cutoff = 0.0f;
            no_adaptive_given = true;
        }
        else if (a == "--save-state") save_state_path = next("--save-state");
        else if (a == "--resume-state") resume_state_path = next("--resume-state");
        else if (a == "--continue-steps") {
            continue_steps = std::stoi(next("--continue-steps"));
            continue_given = true;
        }
        else if (a == "--accelerate") {
            const std::string v = next("--accelerate");
            if (v != "auto" && v != "balanced" && v != "sparse" &&
                v != "low_vram" && v != "off") {
                log_error("--accelerate must be auto|balanced|sparse|low_vram|off, "
                          "got %s", v.c_str());
                return 1;
            }
            sched.accelerate = v;
        }
        else if (a == "--accelerate-backend") {
            const std::string v = next("--accelerate-backend");
            if (v != "auto" && v != "triton" && v != "pytorch") {
                log_error("--accelerate-backend must be auto|triton|pytorch, "
                          "got %s", v.c_str());
                return 1;
            }
            sched.accelerate_backend = v;
        }
        else if (a == "--memory-efficient") {
            const std::string v = next("--memory-efficient");
            if (v != "auto" && v != "on" && v != "offload" &&
                v != "low_vram" && v != "off") {
                log_error("--memory-efficient must be "
                          "auto|on|offload|low_vram|off, got %s",
                          v.c_str());
                return 1;
            }
            sched.memory_efficient = v;
        }
        else if (a == "--no-quantize-weights")
            sched.quantize_weights = 0;
        else if (a == "--dense-token-threshold")
            sched.dense_token_threshold =
                std::stoi(next("--dense-token-threshold"));
        else if (a == "--sparse-budget")
            sched.budget = std::stod(next("--sparse-budget"));
        else if (a == "--min-sampled-keys")
            sched.min_sampled_keys = std::stoi(next("--min-sampled-keys"));
        else if (a == "--no-warm-start-kmeans")
            sched.warm_start_kmeans = 0;
        else if (a == "--accelerate-seed")
            sched.seed = std::stoi(next("--accelerate-seed"));
        else if (a == "--sequence-parallel")
            ropts.sequence_parallel = std::stoi(next("--sequence-parallel"));
        else if (a == "--num-gpus" ||
                 a == "--sequence-parallel-processes")
            num_gpus = std::stoi(next(a.c_str()));
        else if (a == "--sp-worker-rank")
            sp_worker_rank = std::stoi(next("--sp-worker-rank"));
        else if (a == "--sp-world")
            sp_world = std::stoi(next("--sp-world"));
        else if (a == "--sp-master-port")
            sp_master_port = std::stoi(next("--sp-master-port"));
        else if (a == "--chunk-tokens")
            sched.chunk_tokens = std::stoi(next("--chunk-tokens"));
        else if (a == "--host-offload-above-patches")
            sched.host_offload_above_patches =
                std::stoi(next("--host-offload-above-patches"));
        else if (a == "--retained-outputs") {
            const std::string v = next("--retained-outputs");
            if (v == "auto" || v == "dense") {
                // auto leaves the sentinel unset (upstream automatic); dense=0
                sched.retained_outputs =
                    v == "auto" ? std::numeric_limits<int>::min() : 0;
            } else if (v == "camera") {
                sched.retained_outputs = 1;
            } else if (v == "none") {
                sched.retained_outputs = 2;
            } else {
                log_error("--retained-outputs must be "
                          "auto|dense|camera|none, got %s", v.c_str());
                return 1;
            }
        }
        else if (a == "--help" || a == "-h") {
            printf(
                "usage: loopmap-cli --model m.gguf (--bin frames.bin --H h --W "
                "w --S n | --bin-u8 f.bin --H h --W w --S n |\n"
                "                --images a.jpg [b.jpg ... | dir/])\n"
                "                [--image-size 512] [--resize-mode "
                "strict|stretch|balanced|max_size] "
                "[--out-prefix p]\n"
                "                [--max-steps n] [--cutoff f] [--patience n] "
                "[--decode-steps k,k] [--no-adaptive]\n"
                "                [--save-state FILE] [--resume-state FILE] "
                "[--continue-steps n]\n"
                "                [--accelerate auto|balanced|sparse|low_vram|off]\n"
                "                [--accelerate-backend auto|triton|pytorch]\n"
                "                [--memory-efficient auto|on|offload|low_vram|off]\n"
                "                [--no-quantize-weights] [--dense-token-threshold n]\n"
                "                [--sparse-budget f] [--min-sampled-keys n]\n"
                "                [--no-warm-start-kmeans] [--accelerate-seed n]\n"
                "                [--timing] [--warmup n] [--repeats n] [--threads n]\n"
                "                [--device auto|cpu|cuda|vulkan|metal] [--f32-accuracy] "
                "[--no-f32-accuracy]\n"
                "                [--cuda-tf32] [--vk-coopmat2]\n"
                "                [--bin-list list.txt] [--serve] [--dump-dir d] "
                "[--dot graph]\n"
                "                [--chunk-tokens n] "
                "[--host-offload-above-patches n]\n"
                "                [--retained-outputs auto|dense|camera|none]\n"
                "                [--sequence-parallel n] [--num-gpus n]\n");
            return 0;
        } else {
            log_error("unknown arg: %s", a.c_str());
            return 1;
        }
    }
    if (model_path.empty()) {
        fprintf(stderr,
                "usage: loopmap-cli --model m.gguf (--bin frames.bin --H h --W "
                "w --S n | --bin-u8 f.bin --H h --W w --S n | --images a.jpg "
                "[...|dir/]) [...]\n");
        return 1;
    }
    bool schedule_seq_parallel =
        num_gpus > 1 || ropts.sequence_parallel > 1 || sp_worker_rank >= 0;
    // Upstream ParallelLoopMapper / LoopMapper.loop(sequence_parallel=True)
    // rejects a disabled memory schedule before touching the checkpoint.
    if (schedule_seq_parallel && sched.memory_efficient == "off") {
        log_error("sequence-parallel requires memory_efficient to be "
                  "enabled (got --memory-efficient off)");
        return 1;
    }
    // Resolve the unified presets once the backend profile is known:
    // resolution depends on the backend class (GPU vs CPU, Metal unified
    // memory, triton-capability class) and on whether sequence parallelism is
    // active.
    auto apply_schedule = [&](const std::string& backend_name) -> bool {
        ResolvedSchedule rs;
        std::string err;
        const loopmap::BackendProfile profile =
            loopmap::backend_profile(backend_name);
        if (!resolve_schedule(sched, profile, schedule_seq_parallel, rs,
                              &err)) {
            log_error("%s", err.c_str());
            return false;
        }
        ropts.memory_efficient = rs.memory_efficient;
        ropts.accelerated = rs.accelerated;
        ropts.accelerate_preset = rs.accelerate_preset;
        ropts.sparse_budget = (float)rs.sparse_budget;
        ropts.dense_token_threshold = rs.dense_token_threshold;
        ropts.min_sampled_keys = rs.min_sampled_keys;
        ropts.warm_start_kmeans = rs.warm_start_kmeans;
        ropts.accelerate_seed = rs.accelerate_seed;
        ropts.memory_preset = rs.memory_preset;
        ropts.chunk_tokens = rs.chunk_tokens;
        ropts.host_offload_above_patches = rs.host_offload_above_patches;
        ropts.quantize_weights = rs.quantize_weights;
        ropts.retained_outputs = rs.retained_outputs;
        log_info("schedule: accelerate=%s (%s, backend=%s) memory=%s "
                 "(chunk=%d, offload>%d) quantize=%s retained=%s",
                 rs.accelerate_preset.c_str(),
                 rs.accelerated ? "on" : "off",
                 rs.accelerate_backend.c_str(), rs.memory_preset.c_str(),
                 rs.chunk_tokens, rs.host_offload_above_patches,
                 rs.quantize_weights ? "w8a16" : "off",
                 rs.retained_outputs < 0 ? "auto" :
                 rs.retained_outputs == 0 ? "dense" :
                 rs.retained_outputs == 1 ? "camera" : "none");
        return true;
    };
    // ---- multi-process sequence-parallel worker entry ----
    if (sp_worker_rank >= 0) {
#ifdef __linux__
        prctl(PR_SET_PDEATHSIG, SIGKILL);
#endif
        if (sp_world < 2 || sp_worker_rank < 1 ||
            sp_worker_rank >= sp_world || sp_master_port <= 0 ||
            sp_master_port > 65535) {
            log_error("invalid sequence-parallel worker parameters");
            return 1;
        }
        auto comm = SpComm::connect_worker((uint16_t)sp_master_port,
                                           sp_worker_rank, sp_world);
        if (!comm) return 1;
        CliInitHeader ih{};
        if (!comm->bcast_root(&ih, sizeof(ih)) || ih.version != 1 ||
            ih.world_size != sp_world || ih.s < sp_world || ih.h < 1 ||
            ih.w < 1 || ih.max_steps < 1 || ih.patience < 1 ||
            ih.decode_n < 0 || ih.decode_n > 1000000) {
            log_error("sequence-parallel worker %d: bad init header",
                      sp_worker_rank);
            return 1;
        }
        std::vector<int> dec((size_t)ih.decode_n);
        if (ih.decode_n > 0 &&
            !comm->bcast_root(dec.data(),
                              dec.size() * sizeof(int32_t)))
            return 1;
        H = ih.h;
        W = ih.w;
        S = ih.s;
        ropts.max_steps = ih.max_steps;
        ropts.patience = ih.patience;
        ropts.cutoff = ih.cutoff;
        ropts.decode_steps = dec;
        BackendOptions bopts;
        bopts.device = device.empty() ? "auto" : device;
        bopts.cpu_threads = cpu_threads;
        bopts.cuda_f32_accuracy = true;
        bopts.cuda_tf32 = cuda_tf32;
        bopts.vk_coopmat2 = vk_coopmat2;
        bopts.vulkan_f32_accuracy = ropts.f32_accuracy;
        ropts.backend_opts = bopts;
        Backend be = init_backend(bopts);
        log_info("sequence-parallel rank %d/%d backend: %s", sp_worker_rank,
                 sp_world, be.name.c_str());
        if (!apply_schedule(be.name)) {
            comm->worker_send_status(0);
            return 1;
        }
        auto model = load_gguf(model_path);
        if (!model) {
            comm->worker_send_status(0);
            return 1;
        }
        std::vector<int> counts;
        if (!sp_split_views(S, sp_world, counts)) {
            comm->worker_send_status(0);
            return 1;
        }
        int off = 0;
        for (int r = 0; r < sp_worker_rank; r++) off += counts[r];
        SpRankConfig sp;
        sp.rank = sp_worker_rank;
        sp.world_size = sp_world;
        sp.global_views = S;
        sp.offset = off;
        sp.view_counts = counts;
        sp.comm = comm.get();
        LoopMapRuntime rt(*model, be, S, H, W, ropts, sp);
        if (!rt.valid() || !comm->worker_send_status(1)) return 1;
        LoopMapOutputs out;
        if (!rt.run_rank(nullptr, nullptr, out)) return 1;
        return 0;
    }

    const bool resuming = !resume_state_path.empty();
    const bool has_inputs = !bin_path.empty() || !bin_u8_path.empty() ||
                            !images.empty();
    if (resuming) {
        if (has_inputs) {
            log_error("--resume-state continues a saved loop; do not pass "
                      "frames/images");
            return 1;
        }
        if (!bin_list.empty() || serve) {
            log_error("--resume-state is not supported with --bin-list/--serve");
            return 1;
        }
        if (repeats != 1 || warmup != 0) {
            log_error("--resume-state runs one loop; --warmup/--repeats are "
                      "not supported with it");
            return 1;
        }
        if (continue_given && max_steps_given) {
            log_error("pass either --max-steps or --continue-steps, not both");
            return 1;
        }
        if (continue_given && continue_steps < 1) {
            log_error("--continue-steps must be at least 1");
            return 1;
        }
        if (!continue_given && !max_steps_given) {
            log_error("--resume-state requires --max-steps M or "
                      "--continue-steps N");
            return 1;
        }
    } else if (continue_given) {
        log_error("--continue-steps requires --resume-state");
        return 1;
    }
    if (!save_state_path.empty() && (!bin_list.empty() || serve)) {
        log_error("--save-state is only supported for single-shot runs");
        return 1;
    }
    if (num_gpus < 1) {
        log_error("--num-gpus must be >= 1");
        return 1;
    }
    if (num_gpus > 1) {
        if (ropts.sequence_parallel > 1) {
            log_error("--num-gpus (multi-process) and --sequence-parallel "
                      "(in-process backends) are different schedules; choose "
                      "one");
            return 1;
        }
        if (!bin_list.empty() || serve) {
            log_error("--num-gpus > 1 supports single-shot runs only");
            return 1;
        }
        if (repeats != 1 || warmup != 0) {
            log_error("--num-gpus > 1 supports repeats=1, warmup=0");
            return 1;
        }
    }

    const double t0 = steady_ms();
    BackendOptions bopts;
    bopts.device = device.empty() ? "auto" : device;
    bopts.cpu_threads = cpu_threads;
    // The CUDA exact-F32 GEMM policy is independent of the graph kernel
    // profile (--f32-accuracy only selects exact/mul_mat attention and the
    // staging path). Keep it ON by default so the fast profile's FP32
    // fusion/head GEMMs match torch's default allow_tf32=false; --cuda-tf32
    // is the explicit opt-in for TF32 and is the only way to turn it on.
    bopts.cuda_f32_accuracy = true;
    bopts.cuda_tf32 = cuda_tf32;
    bopts.vk_coopmat2 = vk_coopmat2;
    bopts.vulkan_f32_accuracy = ropts.f32_accuracy;
    // sequence-parallel builds one backend per rank from these options
    ropts.backend_opts = bopts;
    Backend be = init_backend(bopts);
    log_info("backend: %s", be.name.c_str());
    if (!apply_schedule(be.name)) return 1;

    auto model = load_gguf(model_path);
    if (!model) return 1;
    const double t1 = steady_ms();
    if (image_size <= 0) image_size = model->meta.image_resolution;

    LoopMapState state;
    if (resuming) {
        if (!load_loopmap_state(resume_state_path, state)) return 1;
        S = state.n_views;
        H = state.height;
        W = state.width;
        if (continue_given) {
            const long long m = (long long)state.steps_done + continue_steps;
            if (m > 1000000000LL) {
                log_error("--continue-steps overflow");
                return 1;
            }
            ropts.max_steps = (int)m;
        }
        if (ropts.max_steps <= state.steps_done) {
            log_error("max_steps (%d) must exceed the passes already run "
                      "(%d)", ropts.max_steps, state.steps_done);
            return 1;
        }
        if (cutoff_given && ropts.cutoff != state.cutoff) {
            log_error("a resumed loop keeps its stopping rule (cutoff)");
            return 1;
        }
        if (patience_given && ropts.patience != state.patience) {
            log_error("a resumed loop keeps its stopping rule (patience)");
            return 1;
        }
        if (no_adaptive_given && state.cutoff != 0.0f) {
            log_error("a resumed loop keeps its stopping rule");
            return 1;
        }
        ropts.cutoff = state.cutoff;
        ropts.patience = state.patience;
        log_info("resumed loop state: %d pass(es) done, K_stop=%d, %dx%dx%d",
                 state.steps_done, state.stop_step, state.n_views,
                 state.height, state.width);
    }

    Frames frames;
    if (!resuming) {
        if (bin_list.empty() && !serve &&
            !load_frames(bin_path, bin_u8_path, images, H, W, S, image_size,
                         model->meta.patch_size, resize_mode, frames))
            return 1;
        if (bin_list.empty() && !serve) {
            S = frames.S;
            H = frames.H;
            W = frames.W;
        }
    }
    const double t2 = steady_ms();

    if (!ropts.dump_dir.empty())
        log_info("dump-dir: %s (stage dumps are effective only in "
                 "LOOPMAP_ENABLE_DUMP=ON builds)", ropts.dump_dir.c_str());

    std::unique_ptr<SpComm> sp_comm;
    std::unique_ptr<WorkerGuard> worker_guard;
    bool multi = num_gpus > 1;
    if (multi && S < num_gpus) {
        // ParallelLoopMapper.loop falls back to rank 0 when there are fewer
        // views than GPUs; mirror that instead of splitting an empty rank.
        log_info("--num-gpus %d requested but S=%d views; running on rank 0 "
                 "only", num_gpus, S);
        multi = false;
    }
    SpRankConfig sp_cfg;
    if (multi) {
        std::vector<std::string> devs;
        if (!rank_devices_for(device, num_gpus, devs)) return 1;
        const std::string exe = self_exe_path();
        if (exe.empty()) {
            log_error("sequence-parallel: cannot resolve /proc/self/exe");
            return 1;
        }
        uint16_t port = 0;
        const int listen_fd = SpComm::create_listener(&port);
        if (listen_fd < 0) return 1;
        worker_guard = std::make_unique<WorkerGuard>();
        for (int r = 1; r < num_gpus; r++) {
            std::vector<std::string> wargs;
            wargs.push_back(exe);
            for (int i = 1; i < argc; i++) {
                const std::string a = argv[i];
                if (a == "--device" || a == "--num-gpus" ||
                    a == "--sequence-parallel-processes" ||
                    a == "--sp-worker-rank" || a == "--sp-world" ||
                    a == "--sp-master-port") {
                    if (i + 1 < argc) i++;
                    continue;
                }
                wargs.push_back(a);
            }
            wargs.push_back("--device");
            wargs.push_back(devs[r]);
            wargs.push_back("--sp-worker-rank");
            wargs.push_back(std::to_string(r));
            wargs.push_back("--sp-world");
            wargs.push_back(std::to_string(num_gpus));
            wargs.push_back("--sp-master-port");
            wargs.push_back(std::to_string((int)port));
            const pid_t pid = spawn_process(exe, wargs);
            if (pid < 0) return 1;
            worker_guard->pids.push_back(pid);
        }
        sp_comm = SpComm::accept_workers(listen_fd, num_gpus);
        if (!sp_comm) return 1;
        worker_guard->comm = sp_comm.get();
        CliInitHeader ih{};
        ih.version = 1;
        ih.h = H;
        ih.w = W;
        ih.s = S;
        ih.world_size = num_gpus;
        ih.max_steps = ropts.max_steps;
        ih.patience = ropts.patience;
        ih.decode_n = (int32_t)ropts.decode_steps.size();
        ih.cutoff = ropts.cutoff;
        ih.pad = 0;
        if (!sp_comm->bcast_root(&ih, sizeof(ih))) return 1;
        if (!ropts.decode_steps.empty()) {
            std::vector<int32_t> dec(ropts.decode_steps.begin(),
                                     ropts.decode_steps.end());
            if (!sp_comm->bcast_root(dec.data(),
                                     dec.size() * sizeof(int32_t)))
                return 1;
        }
        std::vector<int> counts;
        if (!sp_split_views(S, num_gpus, counts)) return 1;
        sp_cfg.rank = 0;
        sp_cfg.world_size = num_gpus;
        sp_cfg.global_views = S;
        sp_cfg.offset = 0;
        sp_cfg.view_counts = counts;
        sp_cfg.comm = sp_comm.get();
        log_info("sequence-parallel: %d ranks over %d views (multi-process)",
                 num_gpus, S);
    }
    std::unique_ptr<LoopMapRuntime> rt_owner;
    if (multi)
        rt_owner = std::make_unique<LoopMapRuntime>(*model, be, S, H, W, ropts,
                                                    sp_cfg);
    else
        rt_owner = std::make_unique<LoopMapRuntime>(*model, be, S, H, W, ropts);
    if (!rt_owner->valid()) return 1;
    if (multi) {
        std::vector<int32_t> statuses;
        if (!sp_comm->root_recv_statuses(statuses)) return 1;
        for (int r = 1; r < num_gpus; r++) {
            if (statuses[r] != 1) {
                log_error("sequence-parallel worker rank %d failed to "
                          "initialize", r);
                return 1;
            }
        }
    }
    LoopMapRuntime& rt = *rt_owner;
    const double t3 = steady_ms();

    // ---- single shot / repeats ----
    if (bin_list.empty() && !serve) {
        LoopMapOutputs out;
        const bool state_run = resuming || !save_state_path.empty();
        if (resuming) {
            if (multi) {
                if (!rt.run_rank(nullptr, &state, out)) return 1;
            } else if (!rt.run_state(nullptr, &state, out)) {
                return 1;
            }
        } else if (multi) {
            if (!rt.run_rank(frames.data.data(),
                             state_run ? &state : nullptr, out))
                return 1;
        } else {
            for (int i = 0; i < warmup; i++) {
                LoopMapOutputs tmp;
                if (!rt.run(frames.data.data(), tmp)) return 1;
            }
            double best = 1e30;
            std::vector<double> iter_total;
            for (int i = 0; i < repeats; i++) {
                if (state_run) {
                    LoopMapState fresh;
                    if (!rt.run_state(frames.data.data(), &fresh, out))
                        return 1;
                    state = std::move(fresh);
                } else if (!rt.run(frames.data.data(), out)) {
                    return 1;
                }
                iter_total.push_back(out.timing_ms["inference_total"]);
                best = std::min(best, out.timing_ms["inference_total"]);
            }
            if (repeats > 1) {
                out.timing_ms["inference_total_best"] = best;
                // Steady-state summary over the timed iterations. The median
                // uses the lower middle element for an even count, matching
                // the fleet harness's vggt-cli med() definition.
                std::vector<double> sorted = iter_total;
                std::sort(sorted.begin(), sorted.end());
                const size_t n = sorted.size();
                const size_t p95 = std::min(
                    (size_t)(0.95 * (double)(n - 1) + 0.5), n - 1);
                double sum = 0.0;
                for (double v : sorted) sum += v;
                out.timing_ms["inference_total_p50"] = sorted[(n - 1) / 2];
                out.timing_ms["inference_total_p95"] = sorted[p95];
                out.timing_ms["inference_total_mean"] = sum / (double)n;
                out.iterations_ms = iter_total;
            }
        }
        out.timing_ms["load_gguf"] = t1 - t0;
        out.timing_ms["load_frames"] = resuming ? 0.0 : t2 - t1;
        out.timing_ms["build_runtime"] = t3 - t2;
        if (!write_outputs(out, out_prefix, timing)) return 1;
        if (!save_state_path.empty()) {
            if (!save_loopmap_state(state, save_state_path)) return 1;
            log_info("saved loop state: %s", save_state_path.c_str());
        }
        log_info("K_stop=%d (%s) executed=%d signals=%zu", out.stop_step,
                 out.stopped ? "rule fired" : "max_steps", out.executed_steps,
                 out.signals.size());
        return 0;
    }

    // ---- batch / serve: one resident runtime, many inputs ----
    auto handle = [&](const std::string& bin, const std::string& prefix) {
        std::vector<uint8_t> raw = read_file_bytes(bin);
        const size_t want = (size_t)S * 3 * H * W * sizeof(float);
        if (raw.size() != want) {
            log_error("bin %s size %zu != expected %zu", bin.c_str(),
                      raw.size(), want);
            return false;
        }
        LoopMapOutputs out;
        if (!rt.run((const float*)raw.data(), out)) return false;
        return write_outputs(out, prefix, false);
    };

    if (!bin_list.empty()) {
        std::ifstream lf(bin_list);
        std::string bin, prefix;
        int n = 0;
        while (lf >> bin >> prefix) {
            if (!handle(bin, prefix)) return 1;
            n++;
        }
        log_info("batch done: %d sample(s)", n);
        return 0;
    }

    // --serve
    std::string line;
    while (std::getline(std::cin, line)) {
        std::stringstream ss(line);
        std::string bin, prefix;
        if (!(ss >> bin >> prefix)) {
            printf("ERR bad line\n");
            fflush(stdout);
            continue;
        }
        const bool ok = handle(bin, prefix);
        printf(ok ? "OK\n" : "ERR run failed\n");
        fflush(stdout);
    }
    return 0;
}
