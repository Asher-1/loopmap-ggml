# loopmap_ggml — pure C++ LoopMap inference on ggml v1.2.0

A standalone CMake project that runs the official LoopMap checkpoint end to end
in C++ (encode → K refinement passes → camera + depth decode) on ggml
**v1.2.0** (`4b32604`). The Python package in the repository root is untouched
and is the torch reference every gate compares against.

```
cpp_ggml/
  CMakeLists.txt              LOOPMAP_GGML_{CUDA,METAL,VULKAN,HIPBLAS,ENABLE_DUMP,...}
  include/loopmap_ggml/capi.h C ABI (opaque ctx/options, typed result, thread-local last_error)
  src/                        backend / gguf_loader / image_io / camera / loopmap_graph /
                              schedule (unified accelerate/memory presets) /
                              sparse_attn (host ASAP3R sampled attention) / capi / cli
  scripts/                    converter, torch reference dump, gate matrix + schedule
                              gate, bench_w8a16 (resident memory/numeric A/B),
                              patch stack,
                              bench_patches / bench_fa_f32acc_ab / bench_latency /
                              bench_fleet_latency_unified /
                              bench_multiview_fleet / bench_pytorch_multiview /
                              plot_fleet_comparison /
                              bench_memory / compare_reconstruction_loopmap /
                              recon_alignment_loopmap (multi-scene alignment +
                              GLB viewer site) / plot_charts_loopmap,
                              probe_quant_tier_torch + gate_quant_tier_matched,
                              spy_torch_loopmap + cmp_stage_alignment (P0.3)
  tests/                      test_capi, test_fa_f32acc (64-dim maskless GQA=1
                              flash-attn ON/OFF vs exact reference),
                              test_loop_parity, test_s2_independence,
                              test_schedule_equivalence (plain vs chunked vs
                              offload vs sparse/SP),
                              test_schedule_options (preset resolution),
                              test_sp_dist (multi-process sequence-parallel +
                              sparse session resume)
  third_party/ggml            submodule pinned to v1.2.0
  third_party/ggml-patches/   three backend rollups (loopmap-ggml-cpu.patch +
                              loopmap-ggml-cuda.patch + loopmap-ggml-vulkan.patch)
                              carrying the 13 levers (TF32 knob, convt k==s,
                              im2col tiles, convt GEMM, F16 GEMM acc32, CPU row
                              split + perf logger, CUDA/Vulkan norm block size,
                              Vulkan mul-mat split-K factor, Vulkan
                              NORM+MUL+ADD fusion, CUDA `fa-f32acc` F32 VKQ
                              flash-attention accumulator) plus the
                              w8a16-exact Q8_0/cuBLAS routing and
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
                              patches.md, STATUS.md, fleet/ (fleet-chart inputs)
  benchmarks/charts          12 measurement charts (plot_charts_loopmap.py),
                              the 5 reconstruction figures, and fleet/
                              (cross-model comparison, plot_fleet_comparison.py)
```

## Build

```bash
git submodule update --init --recursive
cmake -S cpp_ggml -B cpp_ggml/build-cpu            # CPU
cmake -S cpp_ggml -B cpp_ggml/build-cuda -DLOOPMAP_GGML_CUDA=ON
cmake -S cpp_ggml -B cpp_ggml/build-vulkan -DLOOPMAP_GGML_VULKAN=ON
cmake --build cpp_ggml/build-cpu -j
```

The CUDA build defaults to the runtime-selectable W8A16 exact path
(`LOOPMAP_CUDA_FORCE_CUBLAS`, set by the runtime);
`-DLOOPMAP_W8A16_CUBLAS=ON` pins the exact cuBLAS path for an A/B-only binary,
while `LOOPMAP_W8A16_MMQ=1` selects native MMQ at process start.

`cpp_ggml/run_loopmap_ggml.sh` wraps the same commands (`build`, `convert`,
`infer`, `gate`, `bench`, `patches`) and auto-detects the backend.

The configure step applies `third_party/ggml-patches/*.patch` idempotently;
`bash scripts/verify_ggml_patch_stack.sh` replays the whole stack on a pristine
export and requires it to reproduce the worktree byte for byte (currently
`RESULT: PASS`, 4/4 patch files applied, zero skipped; the three backend
rollups carry the 13 performance levers plus the w8a16-exact routing and
`loopmap-ggml-alloc.patch` adds the shared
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

`loopmap-tiny-f32.gguf` is random weights from `tests/conftest.py`; its
`trunc_normal_` blocks depend on the torch initializer stream, so a fixture
built under a different torch version differs from the current `make_tiny_model()`.
The local fixture was rebuilt on 2026-12-17 with the converter above; if the
published copy does not match your torch's `make_tiny_model()`, rebuild it
locally (`scripts/convert_loopmap_to_gguf.py --tiny ... --outtype f32`).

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

`scripts/e2e_schedule_gate.sh loopmap` is the end-to-end gate for the upstream
08f4522 default schedule and sparse attention: it compares the torch
`LoopMapper` defaults (`accelerate=auto`, `memory_efficient=auto` -> W8A16,
balanced dense on the gate frames) and forced `sparse` (budget 0.5,
min_sampled_keys 64, dense_token_threshold 0) against the C++ CLI's default
auto and sparse preset on CUDA and Vulkan, both profiles, over the three gate
modes (`benchmarks/results/gate_schedule/schedule_gate_matrix.md`: **24/24
PASS**; the K_stop equality layer holds in every cell, including sparse
firing where both arms stop at pass 5). The `w8a16` tolerance row was
recalibrated from fresh CUDA/Vulkan floors and tightened to ~2x headroom
(pose 0.11, c2w 0.65, intrinsics 1.2e-3, depth 7.0e-3, points 0.88,
signal 6.3e-2), and the gate now also checks scale-normalized `rms_rel` and
`max_abs_rel` bounds (`TOL_NORM`); the W8A16 resident-vs-old-staging invariant
is a separate zero-tolerance bit-exact gate in `scripts/bench_w8a16.py`.
The calibration data, root cause and before/after evidence are in
`benchmarks/results/w8a16_tolerance.md`.

**f16 and q8_0 are the shipped tiers; no K-quant tier is shipped.** The
quantized tiers are *not* numerically equivalent to torch on this model: the
aggregator runs K times and the signal is the RMSE of a difference of two
nearly-equal latents, so weight rounding compounds and is amplified (q8_0 ≈
50× the f16 floor on the signal). Their tolerances make those
cells regression gates, not equivalence claims. K_stop matches in every
shipped cell. The K-quant tiers (q6_K, q5_K) were removed together with their
converter / gate / benchmark / result support: q6_K flips K_stop in the firing
mode on all three backends, and q5_K loses accuracy and speed on every axis.
`models/MODEL_CARDS.md` records why both are not supported.

## Fleet comparison charts

The cross-model fleet charts live in `benchmarks/charts/fleet/`
(`accuracy_vs_latency.png`, `speedup_vs_torch.png`, `size_vs_accuracy.png`,
`multiview_views_vs_metrics.png`, `prior_assisted_multimodal.png`,
`fleet_summary.md/.json`): the 7 reference models from MultiViewRecon's
fleet chart plus LoopMap, generated by `scripts/plot_fleet_comparison.py`
from landed artifacts only. LoopMap is added on the same protocol so the
rows are comparable:

* accuracy = **TDX-style ETH3D multi-view** (official MapAnything ETH3DWAI
  random-walk sampler, seed 777, covisibility 0.025): views 2 / 4 / 8 / 16,
  1 set per (scene, count) pair = 50 sets, 512x336 for patch-16 models
  (vggt-omega / pi4 / LoopMap) and 518x336 for patch-14 models (pi3x /
  mapanything / pi3 / vggt-1b), equal weight per view count, C++ f16 and
  shipped K tier through `scripts/bench_multiview_fleet.py` (raw JSONs under
  `benchmarks/results/fleet/multiview/`). The common panel stops at 16 views
  because the reference CLI has no chunked schedule and 32 views OOMs on the
  24 GB card (measured graph allocations 15–30 GiB plus 4–4.8 GB weights;
  LoopMap's plain schedule needs 17.4/30.6 GiB at 24/32 and uses its chunked
  schedule there); LoopMap's full 2–32-view table (`bench_tdx_eth3d_merged.md`)
  and the official paper ETH3D/TDX multi-view comparisons are documented in
  `benchmarks/results/fleet/pytorch_official_check.md`. Dust3r is pair-wise
  (S=2 only), so it has no multi-view accuracy point;
* the retired 130-set 2-view MapAnything tables and scripts' old outputs
  were deleted; no accuracy ranking uses that protocol;
* **MapAnything and Pi3X default comparison arms feed all available GT
  priors** through the rebuilt C++ multimodal GGUFs/CLI
  (`scripts/bench_multiview_fleet.py --prior-mode all_priors`, raw
  `benchmarks/results/fleet/multiview/{mapanything,pi3x}_all_priors_*.json`):
  MapAnything feeds rays + depth_along_ray + camera pose quats/trans + metric
  scale (official checkpoint-default config); Pi3X feeds pixel intrinsics +
  z-depth (`depthmap`) + `camera_pose` 4x4. Images-only and GT-intrinsics
  arms are ablations in `benchmarks/results/fleet/prior_assisted/*.json`
  (`scripts/bench_prior_assisted_torch.py`; official PyTorch forward, same
  50-set sampler/metric code). MapAnything images-only AUC@5 55.4 → GT
  intrinsics 67.5 → all GT priors (default) **98.3**; ATE 0.0236 → 0.0156 →
  **0.0093**; metric_scale 0.163 → 0.155 → **0.037**. Pi3X images-only
  AUC@5 71.7 → GT intrinsics 87.0 → all GT priors (default) **88.5**; ATE
  0.0151 → 0.0065 → **0.0043**; z-depth 0.0291 → 0.0158 → **0.0062**;
  pointmaps 0.0356 → 0.0218 → **0.0115**. The other fleet models have no
  prior input path and stay images-only; chart
  `benchmarks/charts/fleet/prior_assisted_multimodal.png`;
* **C++ multimodal integration (MultiViewRecon)**: `convert_mapanything_to_gguf.py`
  (and the Pi3X converter) keeps the geometric-input encoders
  (`ray_dirs_encoder.*`, `depth_encoder.*`, `depth_scale_encoder.*`,
  `cam_rot_encoder.*`, `cam_trans_encoder.*`, `cam_trans_scale_encoder.*`,
  `fusion_norm_layer.*`) and the C++ MapAnything/Pi3X builders implement the
  official ray/intrinsics/depth/pose fusion graph when the prior bits are
  requested (images-only stays bit-identical). `vggt-cli` accepts `--rays`,
  `--intrinsics`, `--depth`, `--depth-z`, `--poses`,
  `--pose-quats/--pose-trans`, `--is-metric-scale 0|1`,
  `--ignore-depth-scale`, `--ignore-pose-scale` (bin-list `rays= intrinsics=
  depth= depth_z= poses= pose_quats= pose_trans= metric=` tokens; the C API
  exposes the same prior inputs) and emits the official output contract:
  `.pose.bin`, `.pose_raw.bin`, `.local_points.bin` (= pts3d_cam), `.points.bin`,
  `.ray_directions.bin`, `.depth.bin` (camera-frame z for the pi3/mapanything
  family), `.depth_z.bin`, `.depth_along_ray.bin`, `.intrinsics.bin`,
  `.conf.bin`, `.mask.bin` (sigmoid), `.non_ambiguous_mask.bin`,
  `.non_ambiguous_mask_logits.bin`, `.scale.bin`;
* C++↔PyTorch parity basis: authoritative = the aligned 4/8/16-view curves
  and the 924-set 2–32-view merged multi-view table
  (`bench_tdx_eth3d_merged.md`); 2-view is reference only (12/13 sets match
  and `DSC_0634` differs by one 20-point AUC@5 bin while its continuous
  metrics agree closely);
* speed = steady-state P50 at S=2 square inputs, re-measured in one unified
  same-session pass for all 8 models (`scripts/bench_fleet_latency_unified.py`,
  `benchmarks/results/fleet/fleet_latency_unified.json`): GPU warmup 3 +
  repeats 10, CPU warmup 1 + repeats 3, lower-median P50, load/graph-build
  excluded; patch-16 models use `/tmp/frames512.bin` and patch-14 models use
  the same frame pair bilinearly resized to 518x518 (the old `frames518` had
  duplicate identical views). MapAnything/Pi3X CUDA/Vulkan C++ rows instead
  use the 2026-12-21 prior-mode measurements on the same frames
  (`benchmarks/results/fleet/latency_{mapanything,pi3x}_*all_priors*.json`),
  because their default arms include the prior branches; their CPU rows and
  every torch fp32 baseline remain the unified 2026-12-17 session. LoopMap
  runs its shipped adaptive loop
  (`K_stop=10` on those frames). This is the steady-state latency convention,
  not an accuracy metric; shared desktop load still varies, so raw samples and
  GPU clocks are in the JSON;
* each speedup uses the **same torch fp32 CUDA baseline** (no autocast, TF32
  off, model-internal autocast islands disabled) for every model, measured in
  that same session on the same frames.
  LoopMap's official bf16 autocast + TF32 recipe is also recorded separately
  (440.5 ms official vs 891.5 ms common fp32 on this session); the chart uses
  the common fp32 baseline for an apples-to-apples speedup;
* LoopMap ships f16 + q8_0 only, so its ring / K-tier column carries q8_0
  (like pi4 and vggt-1b) and the tiny random-weight fixture is not plotted;
* LoopMap has no metric-scale head, so `metric_scale_abs_rel` is N/A and it
  is not drawn on that panel rather than given a fabricated value;
* MapAnything's low images-only score is model behaviour on that ablation,
  not a harness bug (its 2-view run is already low, and official PyTorch
  images-only reproduces the C++ row); it is not the model's multi-modal
  ceiling. The default all-prior arm reaches AUC@5 98.3, ATE 0.0092,
  metric_scale 0.036 (C++ f16; q5_K 97.7 / 0.0088 / 0.0356) while dense
  z-depth/pointmaps stay 0.043/0.049; Pi3X's default all-prior arm reaches
  pointmaps 0.0117, z-depth 0.0062, ATE 0.0043, AUC@5 88.5 (C++ f16; q6_K
  0.0128 / 0.0064 / 0.0050 / 86.6). Among default arms MapAnything leads pose
  AUC/rot/center/metric-scale, Pi3X leads dense depth/pointmaps, and LoopMap
  images-only leads ATE and ray error.

The headline latency / torch-baseline input is the unified same-session
`benchmarks/results/fleet/fleet_latency_unified.json`; reference GGUF
sizes/resolutions come from `benchmarks/results/fleet/fleet_reference_gguf.json`
(read from the shipped GGUFs; no historical fields). Provenance,
fairness rules and the session caveats are in
`benchmarks/charts/fleet/fleet_summary.md` and
`benchmarks/results/fleet/README.md`. Why LoopMap has no metric-scale
value and how the upstream multi-view protocols compare with the local
66-set PyTorch reproduction is documented (with raw per-set PyTorch evidence
under `benchmarks/results/fleet/pytorch_check/`) in
`benchmarks/results/fleet/pytorch_official_check.md`; multimodal
prior-assisted inputs (MapAnything and Pi3X default all GT priors plus
images-only / GT-intrinsics ablations) are in
`benchmarks/results/fleet/prior_assisted/`. The C++ multimodal integration
and output contract are documented in
`benchmarks/results/fleet/README.md`.

## Schedules

The runtime has three schedules; all are built from the same staged weights.
Upstream `3977ded` is a Python-only refactor of `demo/demo_slam.py` (no model
or inference semantics); `08f4522`'s Gradio/SLAM changes, the five commits
through `6db89ea`, and `7b8a2a7` (multi-hardware accelerated inference across
NVIDIA CUDA, AMD ROCm, Intel XPU, Apple MPS/MLX and CPU, plus the
`AcceleratedInference.backend` selector) are aligned in the Python reference
tree, and the eight commits through `9fc415c` (the fork merge of
`facebookresearch:main` at `551a64e`) are behavior-preserving Python helper
extractions with no model, CLI, schedule or numeric change. The pure C++ path
exposes the same unified options through the CLI
and C API below, but it does not wrap the Python web demos: its user-facing
surface is `loopmap-cli` / `loopmap_run_*` and the reconstruction scripts.

### Unified upstream schedules (08f4522 + 7b8a2a7)

The Python reference tree is synced through upstream
`facebookresearch/loopmap` main `7b8a2a7` (`08f4522` + six commits:
`1e0c48f` SM100 Triton k-means `BLOCK_CLUSTERS=64` fix, four
behavior-preserving validation refactors `a0824cc`, `75a4c76`, `b5892f3`,
`6db89ea`, and `7b8a2a7` multi-hardware accelerated inference). The SM100 fix
is Triton-only; the C++ host k-means path in `src/sparse_attn.cpp` is
unaffected. `7b8a2a7`'s new `loopmap/mlx/*`, `pytorch_ops.py`, `_device.py`,
ROCm/XPU Triton gating, W8A16 FP16 bias cache and MPS inverse fix are
Python/PyTorch/MLX implementation details; the C++ runtime keeps its native
ggml backends (CUDA/Vulkan/Metal/CPU). Its C++-relevant semantic changes are
implemented natively:

* **CPU explicit accelerate** is allowed (upstream uses the portable PyTorch
  backend there; native ggml accelerated inference is the C++ equivalent).
  `accelerate=auto` still resolves `off` on CPU and single-process CPU memory
  `auto` stays `off`; explicit `balanced|sparse|low_vram` runs natively on CPU.
* **Metal unified memory** mirrors upstream MPS: `memory_efficient=auto` keeps
  chunking and W8A16 but disables host offload (`host_offload_above_patches =
  -1`) for both the balanced and `low_vram` pairings.
* **`accelerate_backend` selector** mirrors upstream
  `AcceleratedInference.backend` (`auto|triton|pytorch`): `auto`/`pytorch`
  resolve to the native ggml accelerated path on every backend; `triton` is
  accepted on the CUDA/Vulkan GPU class and rejected on CPU/Metal (upstream
  rejects Triton on CPU/MPS).
* **Native hardware mapping and auto order:** `CUDA -> Metal -> Vulkan -> CPU`
  (`backend_auto_order()`), the native counterpart of upstream
  `default_device()` (`cuda -> xpu -> mps -> cpu`): CUDA covers NVIDIA CUDA,
  Vulkan is the native non-NVIDIA GPU path (AMD/Intel GPUs; upstream uses
  ROCm/XPU via Triton), Metal is Apple Silicon (upstream MPS), CPU is CPU;
  upstream's MLX backend is Python-only and has no ggml equivalent.

| upstream device/backend | native C++ backend | scheduling class |
|---|---|---|
| `cuda` (NVIDIA CUDA / AMD ROCm) | CUDA (NVIDIA) / Vulkan (AMD or Intel GPU) | accelerator, discrete memory, triton-capable (CUDA/Vulkan) |
| `xpu` (Intel XPU) | Vulkan (Intel GPU) | accelerator, discrete memory, triton-capable |
| `mps` / `mlx` (Apple Silicon) | Metal | accelerator, unified memory (`mps` policy); not triton-capable; MLX itself is Python-only |
| `cpu` | CPU | non-accelerator; explicit `accelerate` uses the native portable path |

The pure `backend_profile()` / `backend_auto_order()` helpers in
`src/schedule.cpp` and `src/backend.cpp` make these rules testable without
hardware and drive `init_backend("auto")` (CUDA -> Metal -> Vulkan -> CPU,
CPU always available as fallback).

The CLI and C API default to the same unified presets as upstream
`LoopMapper(accelerate="auto", memory_efficient="auto")`:

| option | values | resolution |
|---|---|---|
| `--accelerate` | `auto\|balanced\|sparse\|low_vram\|off` | `auto` is `balanced` on an accelerator backend (CUDA / Vulkan / Metal) and `off` on CPU; explicit `balanced\|sparse\|low_vram` presets are also accepted on CPU (native accelerated path, upstream 7b8a2a7 portable-path parity) |
| `--accelerate-backend` | `auto\|triton\|pytorch` | upstream `AcceleratedInference.backend`: `auto`/`pytorch` resolve to `native` on all backends; `triton` is accepted only on CUDA/Vulkan and rejected on CPU/Metal with a diagnostic; invalid values error |
| `--memory-efficient` | `auto\|on\|offload\|low_vram\|off` | `auto` on CUDA/Vulkan is chunk 65536 + host offload above 1,000,000 patches + W8A16; `low_vram` pair is 16384 / 250,000; on Metal (unified memory) auto keeps the chunk sizes/W8A16 but disables host offload (`-1`) for balanced and low_vram pairings; explicit memory presets keep their preset values; CPU+SP `auto` is `on` (no W8A16); CPU single-process `auto` is `off`; SP requires memory efficiency |
| `--no-quantize-weights` | flag | disable the default W8A16 trunk weight quantization |
| `--sparse-budget f` | `(0,1]` | fraction of candidate patch keys sampled per query cluster (preset 0.01) |
| `--dense-token-threshold n` | `>=0` | dense global attention up to `n` global tokens; 0 always samples (balanced 53248, low_vram 32768, sparse 0) |
| `--min-sampled-keys n` | `>=2` | sampled patch-key floor per `(head, cluster)` (balanced 2560, low_vram 1536, sparse 2) |
| `--no-warm-start-kmeans` | flag | disable cross-pass centroid warm start (pass 2 uses 2 Lloyd iterations, later passes 1) |
| `--accelerate-seed n` | int | base sampling seed (default 31) |
| `--chunk-tokens n` / `--host-offload-above-patches n` | explicit fields | override the resolved memory schedule |
| `--retained-outputs auto\|dense\|camera\|none` | default `auto` | `auto` mirrors upstream `can_be_endpoint`: capture cached taps only on passes that can be an endpoint, are in `decode_steps`, or are the resumed last pass; explicit modes keep the old fixed layout |

The same presets and fields are exposed through the C API
(`loopmap_options_set_accelerate`, `loopmap_options_set_accelerate_backend`,
`loopmap_options_set_memory_efficient`, `loopmap_options_set_quantize_weights`,
the accelerate field setters, and `loopmap_options_set_chunk_tokens` /
`set_host_offload_above_patches` / `set_retained_outputs`), validated and
resolved by the shared `src/schedule.cpp` (also `test_schedule_options`).
`accelerate` on with `memory_efficient=off` runs the single-tile chunked
inventory (`chunk_tokens = max(8192, local tokens)`), exactly like upstream
`unchunked_memory_for_tokens`. On single-process CPU, explicit `accelerate`
with memory `auto` uses that same sentinel (`chunk_tokens=0`) and runs the
native host path (dense on the tiny 64x64 gate fixture through the single-tile
plain inventory, bit-identical to plain; sampled attention through the host
sparse engine). C++ host sparse attention keeps its deterministic xoshiro RNG
and BF16 rounding (see below), so it is the native counterpart of upstream's
accelerated paths rather than the new Python portable PyTorch kernels.

**Single-tile fast path.** When the resolved geometry fits ONE frame chunk and
ONE query chunk and neither host offload, sampled global attention nor
sequence parallelism is active, the scheduler uses the plain three-graph
inventory. It is mathematically identical to the chunked inventory but avoids
the per-layer graph-dispatch tax (measured on S=2 336x512: 323.5 ms vs 392.8 ms
for the chunked inventory, same 11 passes and W8A16 exact arm).
`LOOPMAP_NO_SINGLE_TILE=1` is the same-binary A/B control; the explicit
`camera`/`none` retentions, offload (`host_offload_above_patches` reached),
sparse, and SP paths always stay chunked. The three memory presets (`on`,
`offload`, `low_vram`) are all implemented by the same chunked inventory:
`on` keeps x_0/the latent/taps on device, `offload` (threshold 0) moves them
to host, and `low_vram` combines chunk 16384 with offload above 250,000
patches.

**W8A16 trunk quantization** (`loopmap/models/weight_quantization.py`): the
432 linear weights of `image_encoder` (`bb.blocks.*`) and `aggregator`
(`agg.frame.*`, `agg.inter.*`) are quantized with per-output-channel symmetric
INT8: `absmax = max(|w|).clamp_min(1e-8)`, `scale = absmax / 127`,
`q = round_half_even(w * 127 / absmax).clamp(-127, 127)`. `patch_embed`,
`token_fusion`, camera/dense heads, norms and tokens stay full precision;
LayerScale folding is disabled while quantizing.

The fast GPU profile keeps the INT8 values **resident** as ggml `Q8_0` blocks:
the Q8_0 payload is the exact W8A16 int8 value (`d = 1` block marker), and the
exact per-output-row scale is a **separate F32 tensor** passed to
`ggml_mul_mat_ext` (CUDA dequant reads it directly; Vulkan has the
`dequant_q8_0_scale` shader/pipeline that consumes the F32 scale and skips the
post-scale pass, converting 16 contiguous elements per thread with two
16-byte vector stores). The CUDA exact arm (`LOOPMAP_CUDA_FORCE_CUBLAS`, set by
default) dequantizes Q8_0 to `fp16(q * scale_f32)` in the cuBLAS wrapper
without quantizing activations; Vulkan uses its F16 dequant pipeline and
disables its q8_1 activation hint. The parity profile keeps the old
staging-time dequantization to F32 as the numeric reference. The resident and
old-staging paths are **bit-exact** on CUDA and Vulkan (all six metrics and
K_stop; `scripts/bench_w8a16.py` fails if not), which also fixed the old
fp16-block-scale rounding and Q8_0 accumulate-skip-marker bugs; see
`benchmarks/results/w8a16_tolerance.md`. On `loopmap-f16.gguf` the 432 trunk
weights drop from 1.812 GB F16 to **0.963 GB Q8_0** and the staged weight
buffer from 2.915 GB to **1.854 GB**; the controlled single-pass
`ggml_backend_dev_memory` delta is **~1.06 GB** (device-free accounting) and
1.058 GB of weight buffer. `scripts/bench_w8a16.py` reproduces the
CUDA/Vulkan memory and numeric A/B evidence
(`benchmarks/results/w8a16_resident_*.json/.md`). The CLI meta JSON exposes
`weights_buffer_bytes`, `w8a16_resident_bytes`, `w8a16_f16_bytes`,
`device_free_bytes` and `device_total_bytes`; `Impl::~Impl` releases the staged
weight buffer, graph contexts/pools and the shared SP buffers.

The native Q8_0 MMQ arm is available with `LOOPMAP_W8A16_MMQ=1`; it quantizes
activations to q8_1 as well, still passes the measured `w8a16` gate tier, but
it is not the W8A16 weight-only reference. On the fused exact path it is
slower than the default (293.7 ms vs 198.7 ms fixed-11 S=2 fast), so it is an
optional comparison arm rather than the speed path.
`LOOPMAP_W8A16_DEQUANT_STAGE=1` restores the pre-resident staging path for a
same-binary A/B. `LOOPMAP_W8A16_CUBLAS=ON` at configure time pins the exact
cuBLAS path into the binary.

**Measured end-to-end latency (S=2 336x512, fast).** On the official
interleaved `scripts/bench_latency.py --upstream-schedule --no-f32-accuracy`
protocol (python3.12 / torch 2.13.0+cu130, rounds=3, repeats=5, warmup=2, both
arms 10 adaptive passes) the C++ upstream-auto path is **182.4 ms** vs torch
`LoopMapper` defaults (bf16/Triton) **188.6 ms** — **1.034x**
(`benchmarks/results/bench_latency_cuda_f16_upstream.json`; clean GPU-free
rerun, C++ rounds 182.4/182.5/182.5 ms, torch 190.3/188.6/189.7 ms), up from
315.7 ms / 0.699x at the start of the kernel work. On the fixed 11-pass fast
CLI the quick best-of-5 time dropped from 317.4 ms (old W8A16 resident
evidence) to **198.7 ms**, bit-identical to the pre-optimization fast outputs.
The speed
stack adds F16 K/V production inside the fused QKV normalize+rope kernel
(`LOOPMAP_NO_CUDA_F16_LINEAR`), raw-F16 GEMM output consumed in-register by
the fused chain/GELU/QKV kernels with an explicit F32 cast fallback
(`LOOPMAP_NO_CUDA_F16_RAW=1`), QKV bias fusion, the warp-per-token head_dim64
QKV kernel (`LOOPMAP_QKV_WARP_OFF`), vectorized FC1 bias+GELU
(`LOOPMAP_NO_GELU_VEC2`), fused attention scale+softmax
(`LOOPMAP_NO_SM_FUSE`) and the bit-exact warp-chunked CUDA softmax
(`LOOPMAP_NO_FAST_SOFTMAX`); the Vulkan exact dequant shader was vectorized
(fixed-11 resident 451.9 -> 321.6 ms, bit-exact). Every CUDA lever has a
same-binary OFF arm and is verified bit-exact on CUDA parity/fast. The native
MMQ comparison arm remains available with `LOOPMAP_W8A16_MMQ=1`; the
same-workload 11-pass accuracy vs
the torch upstream default is in
`benchmarks/results/accuracy_cuda_f16_upstream_11pass.json` (all six metrics
inside the tightened `w8a16` + normalized gates, K_stop 11/11).

**Accelerated global attention** (`loopmap/models/accelerated`): when the
global token count exceeds `dense_token_threshold` (or the threshold is 0 / the
preset is `sparse`), global inter-frame blocks run the host C++ ASAP3R-style
sampled attention (`src/sparse_attn.cpp`): per-head query k-means (D² + Gumbel
seeding, BF16-rounded assignment scores, 4 Lloyd iterations with 2/1 pass warm
start), water-filling PPS threshold on a key subsample, exact-certain/tail
measurement, region sizing with safety slots, 24-bit fixed-point systematic key
sampling, Horvitz-Thompson / Hajek tail correction, and exact special-key +
sampled patch-key attention with BF16 Q/K/V/probs/output rounding. The engine
uses its own deterministic xoshiro RNG seeded per layer/rank
(`seed + layer + 1009*rank`) rather than torch's Philox stream, so sampled
masks differ from torch while the output stays inside the measured sparse gate
floor; the warm-start centroids live in `LoopMapState` (state file v2,
`LMAPST02`; v1 files remain readable). Multi-process `--num-gpus` resume now
exchanges each rank's session through the SpComm variable-length blob channel
on resume and gathers it back on state export, so sparse continuation is
bit-exact across processes too. `test_sp_dist` covers dense multi-process
parity, the v2 state-file round trip, and sparse resume with two ranks;
`test_schedule_equivalence` covers sparse vs dense, sparse SP vs single, and
single-process sparse resume; `scripts/e2e_schedule_gate.sh` is the end-to-end
gate (`benchmarks/results/gate_schedule/`).

**Adaptive stopping** now matches upstream's two-stage patch mean: the patch
term is the mean of per-frame patch-token RMSEs (not the mean over all patch
tokens), and SP ranks reduce per-frame sums divided by the global view count.

**plain** (legacy raw path, selected on CPU by `auto` and explicitly with
`--accelerate off --memory-efficient off --no-quantize-weights`): three graphs
(ENCODE once, REFINE K times, DECODE on the passes that are decoded), each
with its own context, pool and state buffer. The benchmark and gate scripts
that measure the historical raw/tier arms pin these flags so their numbers
stay reproducible against the older torch references.

**memory-efficient** (`--memory-efficient on|offload|low_vram`, mirrors
`loopmap/models/memory_efficient_inference.py`):

| flag | meaning |
|---|---|
| `--memory-efficient VALUE` | chunked encode / fusion / frame blocks, two-phase global blocks (all K/V, then `chunk_tokens` queries at a time), register blocks whole; a bare flag is now rejected like upstream |
| `--chunk-tokens n` | target rows per chunk (python `MIN_CHUNK_TOKENS` is 8192; smaller values are a stress test and log a warning) |
| `--host-offload-above-patches n` | above n patches, x_0 / the latent / the dense taps live in host memory and move to the device one frame chunk at a time |
| `--retained-outputs auto\|dense\|camera\|none` | which cached layers a step keeps: `auto` (upstream endpoint/decode schedule), all four, only the final layer's camera/register rows, or none (no decode at all) |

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
