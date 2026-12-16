# loopmap_ggml — pure C++ LoopMap inference on ggml v1.2.0

A standalone CMake project that runs the official LoopMap checkpoint end to end
in C++ (encode → K refinement passes → camera + depth decode) on ggml
**v1.2.0** (`4b32604`). The Python package in the repository root is untouched
and is the torch reference every gate compares against.

```
cpp_ggml/
  CMakeLists.txt              LOOPMAP_GGML_{CUDA,METAL,VULKAN,HIPBLAS,ENABLE_DUMP,...}
  include/loopmap_ggml/capi.h C ABI (opaque ctx/options, typed result, thread-local last_error)
  src/                        backend / gguf_loader / image_io / camera / loopmap_graph / capi / cli
  scripts/                    converter, torch reference dump, gate matrix, patch stack,
                              bench_patches / bench_fa_f32acc_ab / bench_latency /
                              bench_memory / compare_reconstruction_loopmap /
                              recon_alignment_loopmap (multi-scene alignment +
                              GLB viewer site) / plot_charts_loopmap,
                              probe_quant_tier_torch + gate_quant_tier_matched,
                              spy_torch_loopmap + cmp_stage_alignment (P0.3)
  tests/                      test_capi, test_fa_f32acc (64-dim maskless GQA=1
                              flash-attn ON/OFF vs exact reference),
                              test_loop_parity, test_s2_independence,
                              test_schedule_equivalence (plain vs chunked vs offload),
                              test_sp_dist (multi-process sequence-parallel)
  third_party/ggml            submodule pinned to v1.2.0
  third_party/ggml-patches/   three backend rollups (loopmap-ggml-cpu.patch +
                              loopmap-ggml-cuda.patch + loopmap-ggml-vulkan.patch)
                              carrying the 13 levers (TF32 knob, convt k==s,
                              im2col tiles, convt GEMM, F16 GEMM acc32, CPU row
                              split + perf logger, CUDA/Vulkan norm block size,
                              Vulkan mul-mat split-K factor, Vulkan
                              NORM+MUL+ADD fusion, CUDA `fa-f32acc` F32 VKQ
                              flash-attention accumulator) plus
                              loopmap-ggml-alloc.patch
                              (per-chunk gallocr size query + explicit pool
                              reserve for the shared memory-efficient graph
                              inventory) — see benchmarks/results/patches.md
  scripts/vendor/mapanything_min  the official ETH3D sampling + metric code the
                              bench imports, extracted verbatim from
                              facebookresearch/map-anything @ 3d10cf7
                              (Apache-2.0) plus a ~260-line WAI reader written
                              here; no submodule — see
                              scripts/vendor/THIRD_PARTY_LICENSES.md
  third_party/stb             image decode (header-only)
  run_loopmap_ggml.sh         one-click launcher: build / convert / infer / gate /
                              bench / patches
../run_loopmap_recon.sh       repo-root one click: environment -> submodules ->
                              build -> models -> data -> reconstruction
                              alignment -> replay GUI
  models/{pytorch,gguf}       HF facebook/loopmap checkpoint + exported GGUFs
                              (the shipped GGUFs are published, see
                              "Get the GGUFs" below and models/MODEL_CARDS.md)
  benchmarks/results         gate logs / matrix, bench_*.json, REPORT.md,
                              patches.md, STATUS.md
  benchmarks/charts          15 measurement charts (plot_charts_loopmap.py),
                              the q5_K history chart, and the 5 reconstruction figures
```

## Build

```bash
git submodule update --init --recursive
cmake -S cpp_ggml -B cpp_ggml/build-cpu            # CPU
cmake -S cpp_ggml -B cpp_ggml/build-cuda -DLOOPMAP_GGML_CUDA=ON
cmake -S cpp_ggml -B cpp_ggml/build-vulkan -DLOOPMAP_GGML_VULKAN=ON
cmake --build cpp_ggml/build-cpu -j
```

`cpp_ggml/run_loopmap_ggml.sh` wraps the same commands (`build`, `convert`,
`infer`, `gate`, `bench`, `patches`) and auto-detects the backend.

The configure step applies `third_party/ggml-patches/*.patch` idempotently;
`bash scripts/verify_ggml_patch_stack.sh` replays the whole stack on a pristine
export and requires it to reproduce the worktree byte for byte (currently
`RESULT: PASS`, 4/4 patch files applied, zero skipped; the three backend
rollups carry the 13 levers and `loopmap-ggml-alloc.patch` adds the shared
pool chunk-size API). Performance levers have env-var control arms, so A/B is
one binary twice: `python scripts/bench_patches.py --frames <frames.bin>`
covers the 7 S=2 plain-schedule levers 0002–0008; 0001/0009/0010–0012 are in
`benchmarks/results/patches.md`, and the long-sequence memory-efficient
`fa-f32acc` / Vulkan ME `fa_acc32` arms are measured by
`python scripts/bench_fa_f32acc_ab.py` (`benchmarks/results/fa_f32acc_ab.json`,
`fa_f32acc_vk_ab.json`).

## Get the GGUFs

All three shipped files (`f16`, `q8_0`, and the `tiny` regression fixture) are
already exported and published, so you do not have to convert anything to run
the gates or the benchmarks:

> <https://huggingface.co/Asher-1/multi_view_recon/tree/main>

```bash
hf download Asher-1/multi_view_recon \
    loopmap-f16.gguf loopmap-q8_0.gguf loopmap-tiny-f32.gguf \
    --local-dir models/gguf
```

`models/MODEL_CARDS.md` is the reference for what each file is, every metric
measured against it, and why the K-quant tiers (q6_K, q5_K) are not supported.

## Convert the checkpoint

Only needed to re-export a shipped tier, or to rebuild the `--tiny` regression
fixture:

```bash
python scripts/convert_loopmap_to_gguf.py models/pytorch/loopmap/model.safetensors \
    models/gguf/loopmap-f16.gguf --outtype f16          # f32 | f16 | q8_0
python scripts/convert_loopmap_to_gguf.py --tiny models/gguf/loopmap-tiny-f32.gguf --outtype f32
```

Only `f32`, `f16` and `q8_0` are supported outtypes; the K-quant tiers were
removed with their support (see `models/MODEL_CARDS.md`).

Key map: `image_encoder.patch_embed.* → bb.*`, `aggregator.frame_blocks.N.* →
agg.frame.N.*`, `aggregator.inter_frame_blocks.N.* → agg.inter.N.*`,
`camera_token/register_token → agg.cam_token/agg.reg_token`, `camera_head.* →
cam.*`, `dense_head.* → dp.*`, `token_fusion.* → fusion.*`. The packed qkv is
split into q/k/v, `LinearKMaskedBias` masks are folded into the bias and
dropped, and `dense_head.proj_conf.*` / `patch_embed.mask_token` are dropped
(untrained / training-only). The head counts are per module
(`loopmap.bb_num_heads` / `loopmap.num_heads` / `loopmap.cam_num_heads`): the
DINOv3 encoder and the camera trunk hardcode 16 heads while the aggregator takes
the checkpoint's `num_heads` — they only coincide on the released checkpoint.

## Run

```bash
# bit-exact parity feed: the frames file the official python loader wrote
./build-cpu/bin/loopmap-cli --model models/gguf/loopmap-f16.gguf \
    --bin frames.bin --H 336 --W 512 --S 2 --out-prefix /tmp/out
# images (stb decode + upstream load_images semantics by default: EXIF,
# first-image long-side grid, 1% aspect check; stb vs PIL resampler is the
# only numeric difference — use --bin for bit-exact parity; legacy
# --resize-mode balanced|max_size remains available)
./build-cpu/bin/loopmap-cli --model models/gguf/loopmap-f16.gguf \
    --images a.jpg b.jpg --image-size 512 --resize-mode strict
```

The loop follows `loopmap.models.adaptive_stopping`: `--max-steps` (32),
`--cutoff` (0.2), `--patience` (1), `--decode-steps K[,K]`, `--no-adaptive`
(= cutoff 0, exactly `--max-steps` passes). Per decoded pass K the CLI writes
`<prefix>.pass<K>.{pose_enc,c2w,intrinsics,depth,points}.bin`, the K_stop
aliases `<prefix>.{...}.bin`, and `<prefix>.meta.json`
(`stop_step / stopped / executed_steps / passes / signals / timings`).

Loop continuation mirrors `LoopMapper.loop(return_state=True / resume=state)`
and `continue_loop`: `--save-state state.bin` saves the encoding, latent,
stopping rule and cumulative signal history; `--resume-state state.bin`
continues it without re-encoding (`--continue-steps N` adds N passes, or
`--max-steps M` gives an absolute bound above the passes already run). A
continued run reports the historical `stop_step` and decodes only the passes of
that call (the new last pass, plus K_stop if the rule fires there). The C API
exposes the same surface (`loopmap_run_frames_state`,
`loopmap_run_images_state`, `loopmap_resume_frames`,
`loopmap_ctx_set_max_steps/decode_steps`, `loopmap_loop_state_*`).

## One click, from a fresh clone

```bash
./run_loopmap_recon.sh            # env -> submodules -> build -> models -> data
                                  # -> reconstruction alignment -> replay GUI
./run_loopmap_recon.sh --check    # print the plan, run nothing
```

The script creates a venv (`.venv-loopmap-recon`) only when the current python
lacks torch / gguf / trimesh / imageio / matplotlib, fetches the ggml submodule
and verifies the patch stack, builds every backend you ask for, downloads the
two shipped accuracy GGUFs (f16, q8_0) plus the official torch checkpoint and
the 13 ETH3D WAI test scenes, and then runs
`scripts/recon_alignment_loopmap.py`.

That script puts the official pytorch-cuda arm and the C++ CLI side by side on
real scenes: every reconstruction metric this repository already scores
(AbsRel / SqRel / RMSE / RMSE-log / d1-d3 on depth, accuracy / completeness /
chamfer / fscore on the point cloud) plus the direct arm-vs-arm rows and both
arms' `K_stop`, per scene, into
`benchmarks/results/recon_alignment.{md,json}`. It also exports one GLB
per arm and per decoded pass through `loopmap.utils.visualization` and writes a
viewer site from `loopmap/utils/viewer.html` (step slider + Play), served on
`http://127.0.0.1:8000/index.html`.

## Architecture: three graphs, persistent state

* **ENCODE** (once): images → patch tokens → `x_0 = [camera, registers, patches]`.
* **REFINE** (K times): `[x_0, z] → fusion → aggregator → 4 cached taps + z' + signal`.
  One graph covers pass 1 and every later pass through a 0/1 gate pair:
  `agg_in = x_0·g_x0 + fusion([x_0‖z])·g_fuse`, `(g_x0, g_fuse) = (1,0)` then
  `(0,1)`. Both products are exact in f32 for 0/1 gates.
* **DECODE** (K_stop + `decode_steps`): taps → camera head + DPT depth head.

`x_0`, the latent and the four taps live in their own backend buffer and are
written in-graph by `ggml_cpy`, so no gallocr pool ever reuses them. The
stopping signal is computed **inside** the graph (`sum_rows → scale → sqrt →
mean`), so the host reads exactly one float per pass instead of the whole
latent state.

## Gates

`scripts/e2e_gate_matrix.sh loopmap` runs {CPU, CUDA, Vulkan} ×
{f16, q8_0} × {fixed K, default rule, firing rule} plus the tiny model,
and compares every cell against `scripts/dump_torch_loopmap.py` with
`scripts/cmp_gate_loopmap.py`. Three layers, because K_stop is a discontinuous
function of the numerics:

1. fixed-K numerics per decoded pass (pose_enc / c2w / intrinsics / depth / points),
2. **K_stop equality** (stop_step / stopped / executed_steps, exact),
3. per-transition signals in order.

Results and the measured per-tier floors: `benchmarks/results/gate/`
(currently **21/21 PASS** over the shipped set; the historical rows of dropped
tiers stay in that directory as evidence and are not counted). The FAST kernel
profile (`LOOPMAP_GATE_FAST=1`, the profile `bench_latency.py` and
`bench_official_eth3d.py --cpp-fast` measure) is also **21/21 PASS** on the
shipped set (`benchmarks/results/gate_fast/`): exact encoder attention,
selective FP32 accumulation on CUDA and exact-F32 camera-head linears plus
F32 flash attention, with `agg.` keeping FP16 accumulation; on Vulkan the
encoder and camera-head (`bb.`, `cam.`) linears use the f32acc coopmat
pipeline and flash attention selects the f32acc score/softmax shader (the fp16
shader's output accumulator stays `FLOAT_TYPE`; parity's `GGML_VK_DISABLE_F16`
makes the whole shader float) — see `AGENTS.md` / `STATUS.md`.

**f16 and q8_0 are the shipped tiers; no K-quant tier is shipped.** The
quantized tiers are *not* numerically equivalent to torch on this model: the
aggregator runs K times and the signal is the RMSE of a difference of two
nearly-equal latents, so weight rounding compounds and is amplified (q8_0 ≈
50× the f16 floor on the signal). Their tolerances make those
cells regression gates, not equivalence claims. K_stop matches in every
shipped cell. The K-quant tiers (q6_K, q5_K) were removed together with their
converter / gate / benchmark support: q6_K flips K_stop in the firing mode on
all three backends, and q5_K loses accuracy and speed on every axis.
`models/MODEL_CARDS.md` records why both are not supported; q5_K's landed
history stays under `benchmarks/results/`.

## Schedules

The runtime has two schedules; both are built from the same staged weights.

**plain** (default): three graphs (ENCODE once, REFINE K times, DECODE on the
passes that are decoded), each with its own context, pool and state buffer.

**memory-efficient** (`--memory-efficient`, mirrors
`loopmap/models/memory_efficient_inference.py`):

| flag | meaning |
|---|---|
| `--memory-efficient` | chunked encode / fusion / frame blocks, two-phase global blocks (all K/V, then `chunk_tokens` queries at a time), register blocks whole |
| `--chunk-tokens n` | target rows per chunk (python `MIN_CHUNK_TOKENS` is 8192; smaller values are a stress test and log a warning) |
| `--host-offload-above-patches n` | above n patches, x_0 / the latent / the dense taps live in host memory and move to the device one frame chunk at a time |
| `--retained-outputs dense\|camera\|none` | which cached layers a step keeps: all four, only the final layer's camera/register rows, or none (no decode at all) |

The whole inventory shares ONE gallocr: every graph is measured first
(`ggml_gallocr_reserve_n_size`), the per-chunk maxima across the inventory are
collected, and `ggml_gallocr_reserve_chunks` reserves one pool with those chunk
sizes before each graph is laid out and allocated (`loopmap-ggml-alloc.patch`).
This matters because ggml frees its pool whenever a reserve needs a bigger
chunk (dangling already-allocated graphs), and Vulkan's 1 GB suballocation cap
splits the same graph into chunks whose maxima can come from different graphs.

Measured: chunked == plain bit-for-bit on the real f16 checkpoint at
S=2@336x512 on CPU (2 frame chunks, 3 query chunks), and the chunked schedule
runs a 200-view sequence that the plain schedule cannot (see
`benchmarks/results/bench_memory.md`).

**sequence-parallel** (`--sequence-parallel n`, mirrors
`loopmap/models/sequence_parallel_inference.py`): the views are split into `n`
contiguous ranges (earlier ranks take the remainder) and every rank gets its own
backend, weights and graph inventory. Per-view work stays local; the ranks
synchronize only where views mix:

| where | what |
|---|---|
| global block | each rank projects its own normalized K/V, the ranks exchange them into the full K/V, then each rank attends its own query chunks over ALL keys |
| register block | the camera/register tokens of every view are gathered, the P=1 block runs, each rank writes back its own slice |
| camera head | the final tap's camera/register rows of every view are gathered, the trunk runs on the whole sequence |
| dense decode | local; only the decoded `(S,H,W)` maps are gathered |
| stopping rule | each rank reduces its own views, the driver adds the sums and divides by the GLOBAL token counts |

It rides on the memory-efficient schedule (the python forces
`MemoryEfficientInference` when `sequence_parallel` is set). Measured: P=2 over
2 views and P=3 over 3 views reproduce P=1 to the same floor as the chunked
schedule on CPU (bit-identical on the real f16 checkpoint at S=2), and two
backends on one RTX 4090 stay inside the f16 gate floor with an identical
`K_stop`.

**multi-process sequence-parallel** (`--num-gpus P`, alias
`--sequence-parallel-processes P`, mirrors
`loopmap.sequence_parallel.ParallelLoopMapper`): rank 0 stays in this process
and spawns `P-1` worker processes of the same binary; each rank owns one
backend, its own weight copy and its views. The ranks exchange the mixed-view
slices (global K/V, register rows, camera tokens, dense depth maps and the
stopping sums) through loopback TCP collectives (`src/sp_comm.cpp`, no NCCL /
MPI dependency) and keep the P=1 math bit-identical to the in-process
schedule. `--device cuda` maps ranks to `cuda:0..cuda:(P-1)` (requires P
visible GPUs), while an explicit index (`--device cuda:0`) reuses that device
for protocol checks on a single-GPU host; `--device cpu` runs P CPU processes.
Single-shot runs support `--save-state` / `--resume-state` / `--continue-steps`
on the rank-0 state. Verified bit-exact against the in-process schedule:
2-3 CPU processes (tiny model, fixed K, adaptive signals and resume state file
bytes), and two CUDA / two Vulkan processes on one RTX 4090 with the real f16
model. Multi-GPU scaling is still unmeasured on this single-GPU box.
