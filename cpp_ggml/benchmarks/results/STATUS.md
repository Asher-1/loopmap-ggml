# cpp_ggml status (ggml v1.2.0, commit 4b32604)

Measured on this box: 32 cores, 94 GB RAM, one RTX 4090 (no second GPU).

## Published artifacts, and what this file no longer reflects

The shipped GGUFs are on Hugging Face, next to the other reconstruction models
this project is benchmarked against:

> <https://huggingface.co/Asher-1/multi_view_recon/tree/main>

`loopmap-f16.gguf` and `loopmap-q8_0.gguf` are published and byte-identical to
the local ones. The tiny file is a regression fixture (random weights,
different head geometry), not an accuracy model; it rebuilds in seconds with
`scripts/convert_loopmap_to_gguf.py --tiny`. `models/gguf/` is gitignored, so a
fresh clone has no model files — fetch them before running anything here.

**Tiny fixture rebuilt 2026-12-17.** The published `loopmap-tiny-f32.gguf`
was built under an older torch whose `nn.init.trunc_normal_` stream differs
from the current torch (root-caused: the 170 differing tensors are exactly the
170 `trunc_normal_` weights; all biases, norms and non-trunc aggregator weights
match). A fresh `dump_torch_loopmap.py --tiny` reference therefore disagreed
with the old fixture (pose max abs 0.041) while the old cached `/tmp` ref and
old GGUF agreed with each other. The local `models/gguf/loopmap-tiny-f32.gguf`
was rebuilt from the current `tests/conftest.py` with
`convert_loopmap_to_gguf.py --tiny --outtype f32` (sha256 `ed66b741…`, byte
identical on a second rebuild) and the stale cached tiny refs were removed; a
fresh tiny reference now matches the C++ CLI to 2e-6. If a downloaded copy
does not match the local torch's `make_tiny_model()`, rebuild it before
running the tiny gate row.

**Both K-quant tiers (q6_K and q5_K) were removed, support included.** The
shipped set is `f16 / q8_0 / tiny-f32` and the gate matrix is **21/21**
(`gate_summary.json`); `models/MODEL_CARDS.md` records the measurements behind
that decision. This file is a running work log, so older sections below still
quote `q5_K`, the retired 130-set 2-view bench and the pre-unification
336x512 latency files as historical records; their evidence files were
deleted in the 2026-12-17 cleanup (`gate*/*q5_K*`,
`quant_tier_probe_q5_K.json`, `gate_quant_tier_matched_with_q5_K_history.*`,
`weight_error_budget_q5_K.json`, `tier_attribution.*`, the old 336x512
`bench_latency_*` files, `bench_official_eth3d*` and the legacy 130-set
JSONs). q6_K's gate cells, probe evidence and chart were deleted with the
tier on 2026-12-15 (its short "not supported" record is in
`models/MODEL_CARDS.md`). Current headline numbers are `REPORT.md`,
`../../models/MODEL_CARDS.md`, `../charts/fleet/fleet_summary.md`,
`fleet/fleet_latency_unified.json`, `fleet/multiview/*.json` and the separate
multimodal prior-assisted `fleet/prior_assisted/*.json`. The
converter, `cmp_gate_loopmap.TOL`, the gate matrix and every benchmark arm
have no K-quant outtype/row/arm any more; reproducing those numbers would
require re-adding the tier first.

## Fork sync through upstream 9fc415c (2026-12-29)

`Asher-1/loopmap-ggml` main fast-forwarded to `9fc415c`
(`Merge branch 'facebookresearch:main' into main`), which merges upstream
`facebookresearch/loopmap` main at `551a64e` and adds eight Python-only
commits. All eight are behavior-preserving extractions of existing
validation/schedule helpers; no model, CLI, schedule, state or numeric
semantics changed, so the C++ runtime needs no code change:

- `11604bf` Separate acceleration preset resolution and Triton validation
  (#23) — `loopmap/models/accelerated/config.py`
- `7f1723b` Split memory benchmark setup and reporting (#22) —
  `loopmap/cli/benchmark_memory.py`
- `ebbf847` Extract parser and output validation from infer main (#29) —
  `loopmap/cli/infer.py`
- `4e4e8a8` Extract sequence-parallel worker preflight (#30), `0d60a92`
  Extract per-call sequence-parallel schedule checks —
  `loopmap/sequence_parallel.py`
- `ee25209` Split accelerated global attention scheduling —
  `loopmap/models/accelerated/schedule.py`
- `b02f656` Separate inference schedule validation and selection (#24),
  `551a64e` Separate resumable inference request validation (#25) —
  `loopmap/inference.py`
- `9fc415c` Merge branch 'facebookresearch:main' into main

Verification on the synced tree (2026-12-29):

- **C++ CPU tests:** `test_schedule_options`, `test_capi` (cpu parity and
  cpu fast), `test_s2_independence`, `test_schedule_equivalence` (tiny),
  `test_sp_dist` (cpu), `test_fa_f32acc` (cpu) and `test_loop_parity` (tiny
  fixed-K vs the re-synced torch reference) PASS;
  `scripts/verify_ggml_patch_stack.sh` PASS (4 patches, byte-identical).
- **Tiny gate:** `cpu-tiny-{fixed,adaptive,firing}` PASS against freshly
  dumped references from the synced Python tree (`cmp_gate_loopmap.py`:
  pose/c2w/intrinsics/depth/points all at the f32 rounding floor, ~1e-6).
- **Python suite:** `pytest -m 'not cuda'` 120 passed, 14 skipped, 11
  deselected (cuda); the 3 failed + 17 errors are all in
  `tests/test_glb_http.py` from the local environment's fastapi 0.115.0 /
  starlette 1.7.0 mismatch (`Router.__init__() got an unexpected keyword
  argument 'on_startup'`), unrelated to the refactored files.

## Fleet multimodal prior-assisted re-evaluation and C++ multimodal integration (2026-12-21)

Prompted by a review that MapAnything is a unified multi-modal architecture
whose reconstruction metrics rise sharply when priors are supplied, and
that the C++ integration must match the official PyTorch-CUDA optional
input/output contract. Final scope (both prior-capable fleet models, final
after the S=16 OOM fix):

- **MapAnything and Pi3X default comparison arms = all available GT priors.**
  MapAnything feeds the official checkpoint-default geometric config
  (`overall_prob=1`, `dropout_prob=0`, `ray_dirs_prob=1`, `depth_prob=1`,
  `cam_prob=1`, `sparse_depth_prob=0`) with GT rays + `depth_along_ray` +
  camera pose quats/trans + metric scale; Pi3X feeds its official multimodal
  forward conditions `intrinsics=K`, `depths=depthmap` (z-depth) and
  `poses=camera_pose` 4x4. Same 50-set TDX-style ETH3D sampler
  (`scripts/bench_prior_assisted_torch.py` for torch,
  `scripts/bench_multiview_fleet.py --prior-mode all_priors` for C++: seed
  777, covisibility 0.025, views 2/4/8/16, 13/13/13/11 sets, 518x336, equal
  weight per view count, metric code with TF32 off):
  - C++ MapAnything f16 (rebuilt multimodal GGUF): AUC@1/5/30 95.05 / 98.25 /
    99.63, ATE 0.00923, ray 0.243°, z-depth 0.04331, pointmaps 0.04889, rot
    0.236°, center 0.401, metric_scale 0.0357; q5_K: 92.54 / 97.72 / 99.51,
    0.00878, 0.244°, 0.04346, 0.04894, 0.290°, 0.472, 0.0356.
    Official PyTorch all-prior matches at rounding level: AUC@1/5/30
    95.03 / 98.25 / 99.64, ATE 0.00931, ray 0.243°, z-depth 0.04329,
    pointmaps 0.04890, rot 0.236°, center 0.399, metric_scale 0.0366.
  - C++ Pi3X f16: AUC@1/5/30 73.07 / 88.51 / 97.83, ATE 0.00433, ray 0.245°,
    z-depth 0.00625, pointmaps 0.01170, rot 0.407°, center 1.064,
    metric_scale 0.2165; q6_K: 63.58 / 86.58 / 97.54, 0.00497, 0.248°,
    0.00642, 0.01278, 0.481°, 1.166, 0.2187. Official PyTorch all-prior:
    AUC@5 88.56, ATE 0.00430, z-depth 0.0062, pointmaps 0.01148, rot 0.409°,
    metric_scale 0.2158.
  - Landed `fleet/multiview/{mapanything,pi3x}_all_priors_*.json`;
    `charts/fleet/prior_assisted_multimodal.png` replaces the earlier
    GT-intrinsics-only chart.
- **Ablations / fairness:** images-only scores (MapAnything C++ f16 AUC@5
  55.4 / ATE 0.0235; Pi3X 71.3 / 0.0152; official PyTorch images-only
  reproduces both, 55.39 / 71.74) and GT-intrinsics-only arms (MapAnything
  torch AUC@5 67.5, ATE 0.0156; Pi3X 87.01 / 0.0065) stay separate in
  `fleet/prior_assisted/*.json`; images-only was never a harness bug, it is
  model behaviour on that ablation. The other five fleet models have no
  prior input path and stay images-only. LoopMap remains scale-free
  (metric-scale N/A), the strongest images-only model, and leads ATE and ray
  error among default rows; MapAnything all-prior leads pose AUC / rot /
  center / metric-scale; Pi3X all-prior leads dense z-depth / pointmaps.
- **C++ multimodal integration (MultiViewRecon, 2026-12-21):** the converters
  keep the official geometric-input encoders (MapAnything
  `ray_dirs_encoder.*`, `depth_encoder.*`, `depth_scale_encoder.*`,
  `cam_rot_encoder.*`, `cam_trans_encoder.*`, `cam_trans_scale_encoder.*`,
  `fusion_norm_layer.*`; Pi3X `ray_embed`, `depth_encoder`, `depth_emb`,
  `pose_inject_blk`; GGUF metadata `*.multimodal=1`). Rebuilt
  `models/gguf/mapanything-{f16,q8_0,q5_K}.gguf` (2.638 / 1.575 / 1.150 GB;
  images-only backups `mapanything-*-images_only.gguf`) and
  `pi3x-{f16,q8_0,q6_K}.gguf` (2.776 / 1.527 / 1.204 GB). `vggt-cli` accepts
  `--rays`, `--intrinsics`, `--depth`, `--depth-z`, `--poses`,
  `--pose-quats/--pose-trans`, `--is-metric-scale 0|1`,
  `--ignore-depth-scale`, `--ignore-pose-scale` and bin-list tokens
  `rays= intrinsics= depth= depth_z= poses= pose_quats= pose_trans= metric=`;
  the C ABI v2 exposes the same prior inputs. Outputs follow the official
  contract: `.pose.bin`, `.pose_raw.bin`, `.local_points.bin` (= pts3d_cam),
  `.points.bin`, `.ray_directions.bin`, `.depth.bin` (camera-frame z for
  the pi3/mapanything family), `.depth_along_ray.bin`, `.depth_z.bin`,
  `.intrinsics.bin`, `.conf.bin`, `.mask.bin` (sigmoid),
  `.non_ambiguous_mask.bin`, `.non_ambiguous_mask_logits.bin`, `.scale.bin`.
  The 2026-12-21 graph fix chunks large `conv_2d_f32` batch axes to remove the
  MapAnything f16 S=16 all-prior OOM (pool 15,068.7 MiB -> fits); all
  fleet JSONs were re-run with the final binary and are numerically identical
  to the pre-fix artifacts.
- **Parity evidence:** `MultiViewRecon/scripts/test_multimodal_parity.py`
  logs **18/18 PASS** across mapanything/pi3x x tiers x CPU/CUDA/Vulkan
  (`fleet/multimodal_parity_2026-12-21.txt`; CUDA mapanything f16: rays
  med_rel 1.2e-4, depth_along_ray 5.8e-4, pts3d_cam 6.8e-4, depth_z 5.3e-4,
  pts3d 6.4e-4, conf 3.0e-3, scale rel 6.8e-5, pose med_rel 8.2e-6,
  `non_ambiguous_mask` disagree 0). Full 50-set C++ f16/K means match the
  official PyTorch all-prior arms at rounding level (see numbers above).
  `test_capi` on `mapanything-f16.gguf` passes `run_frames_priors`, `prior
  outputs present/finite`, `mapanything prior output extras present` and
  `images-only after prior run`. Images-only on the rebuilt GGUFs stays
  bit-identical to the legacy path.
- **Reproduce:** `python3 scripts/bench_prior_assisted_torch.py --arch
  mapanything|pi3x --mode images_only|intrinsics_prior|all_priors --out
  <json>`; `python3 scripts/bench_multiview_fleet.py --arch
  mapanything|pi3x --gguf <rebuilt> --prior-mode all_priors --out
  benchmarks/results/fleet/multiview/
  {mapanything,pi3x}_all_priors_{f16,K}.json`; `python3
  scripts/plot_fleet_comparison.py`.


## Upstream research and trade-offs (2026-12-17)

Sources read before implementing the three follow-ups (local vendored paths in
parentheses are the exact v1.2.0 code the C++ links against):

- **ggml quantized storage/matmul.** `ggml-org/ggml` `src/ggml-common.h`
  (`block_q8_0`: one fp16 `d` per 32 int8 values) and
  `https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu`
  (`ggml_cuda_mul_mat_cublas` dequantizes a quantized src0 into the GEMM dtype;
  MMQ in `mmq.cu` quantizes the ACTIVATION to q8_1). `ggml-vulkan/ggml-vulkan.cpp`
  has the same fork: `ggml_vk_src1_prec_allows_q8` chooses a q8_1 B path unless
  the graph requests F16/F32 src1 precision.
- **Why Q8_0 for W8A16 rather than a new custom type.** Q8_0 is the only
  8-bit block type implemented by CPU, CUDA and Vulkan with native dequant
  kernels. The first resident build packed the per-output-channel scale into
  Q8_0's fp16 block scale by replication; that 11-bit rounding was later found
  to be one of the two root causes of the resident-vs-staging error (see
  `w8a16_tolerance.md`). The final exact layout stores only the exact int8
  payload in the Q8_0 blocks (`d = 1` marker) and carries the upstream F32
  per-row scale in a separate F32 side tensor consumed by the CUDA/Vulkan
  dequant kernels, so no new storage type or backend kernel family is needed.
  The exact CUDA arm keeps upstream's W8A16 weight-only math (cuBLAS dequant,
  no activation quantization); `LOOPMAP_W8A16_MMQ=1` remains an optional native
  q8_1-activation comparison arm (gate-clean but not the reference contract,
  and slower than the fused exact path on the fixed-11 S=2 frames).
- **Upstream Python references.** `loopmap/models/weight_quantization.py`
  (`_dequantize_int8_rows`, per-channel absmax/127),
  `loopmap/models/memory_efficient_inference.py` (`on` / `offload` / `low_vram`),
  `loopmap/models/accelerated/sparse_ops.py` (k-means + water-filling + PPS +
  Horvitz-Thompson), and `loopmap/inference.py` (`LoopState`,
  `_accelerated_session`, `can_be_endpoint`). The C++ state v2 mirrors these
  and the multi-process exchange is a transport detail, not a new schedule.
- **Sparse session persistence.** The existing `LoopState` v2 blob format is
  reused; the multi-process driver adds length-prefixed rank-targeted blobs
  over the same loopback `SpComm` used for K/V and state vectors. This keeps
  one codec and one compatibility rule (v1 read, v2 read/write) instead of a
  second sidecar format.
- **Performance.** The measured C++ bottleneck was the 81-graph ME inventory
  (per-layer dispatch) and per-call W8A16 dequantization, not the model math.
  The single-tile route uses the already-tested plain three-graph inventory;
  CUDA graph capture is already compiled in (`GGML_CUDA_GRAPHS=ON`) and the
  exact/MMQ arms are a runtime env switch added to the vendored CUDA dispatch.
  This is the same trade-off llama.cpp makes between dequant+BLAS and MMQ:
  dequant+BLAS is the precision reference, MMQ is the small-batch speed path.

## Upstream 7b8a2a7 multi-hardware alignment pass (2026-12-18, later same day)

After the `6db89ea` audit, upstream `facebookresearch/loopmap` landed
`7b8a2a7` (`Add multi-hardware accelerated inference (AMD ROCm, Intel XPU,
Apple MPS/MLX, CPU) (#21)`). The Python reference tree is now synced through
`7b8a2a7` (`08f4522` + six commits); `git diff upstream/main -- .
':!cpp_ggml'` (with the new files materialized) contains only the seven fork
integration files (`.gitignore`, `.gitmodules`, `.vscode/settings.json`,
`AGENTS.md`, `README.md`, `ruff.toml`, `run_loopmap_recon.sh`).

* **Python side synced.** The commit adds `loopmap/models/_device.py`
  (device/precision/unified-memory/distributed helpers, `default_device()`),
  `loopmap/models/accelerated/pytorch_ops.py` (portable vectorized PyTorch
  accelerated backend), `AcceleratedInference.backend =
  auto|triton|pytorch`, `resolve_accelerated`/`resolve_memory_efficient`
  updates, `loopmap/mlx/*` native Apple Silicon MLX backend + optional `[mlx]`
  dependency, ROCm/XPU Triton gating and stage caps, per-device compute-dtype
  selection (BF16/FP16/FP32), W8A16 FP16 bias cache, `closed_form_inverse_se3`
  replacing `torch.linalg.inv` in camera decoding (MPS fix), XPU/gloo
  `ParallelLoopMapper` support, CLI auto device detection / `benchmark_memory
  --device`, docs and `tests/test_multi_backend.py` + updated
  `tests/test_accelerated.py`. `1e0c48f` remains the only earlier functional
  change and is still Triton-only.
* **C++ schedule semantics aligned (`src/schedule.cpp`, `src/backend.cpp`,
  `src/cli.cpp`, `src/capi.cpp`, `include/loopmap_ggml/capi.h`).**
  - Explicit `accelerate=balanced|sparse|low_vram` is now accepted on CPU
    (upstream's portable PyTorch path there; native ggml host accelerated path
    is the C++ equivalent). `accelerate=auto` stays `off` on CPU;
    single-process CPU `memory_efficient=auto` stays `off`; CPU sequence
    parallel auto memory is `on`; W8A16 stays off on CPU. With memory auto the
    accelerated CPU schedule uses the single-tile sentinel (`chunk_tokens=0` ->
    `max(8192, local tokens)`), matching upstream `unchunked_memory_for_tokens`.
  - Metal is classified as an Apple Silicon unified-memory accelerator (the
    native counterpart of upstream MPS). `memory_efficient=auto` keeps chunks
    65536 (low_vram pairing 16384) and W8A16 but disables host offload
    (`host_offload_above_patches=-1`) for both auto pairings; explicit memory
    presets and explicit threshold overrides keep their values (matching
    `resolve_memory_efficient`: only the auto branch consults unified memory).
    W8A16 uses accelerator semantics (`is_accelerator_device` includes MPS ->
    Metal included; CUDA/Vulkan unchanged).
  - New `accelerate_backend` selector (`ScheduleOptions` / `ResolvedSchedule`,
    `--accelerate-backend auto|triton|pytorch`, C API
    `loopmap_options_set_accelerate_backend`) mirrors
    `AcceleratedInference.backend`: `auto`/`pytorch` resolve to `native` on all
    backends (the single native ggml accelerated implementation), while
    `triton` is accepted only on CUDA/Vulkan (`triton_capable`) and rejected
    on CPU/Metal with a diagnostic (upstream rejects Triton on CPU/MPS);
    inactive acceleration resolves `off`. Log line now reports
    `backend=native|off`.
  - Pure `backend_profile()` and `backend_auto_order()` /
    `select_auto_backend_kind()` make the native auto priority explicit and
    hardware-free testable: `CUDA -> Metal -> Vulkan -> CPU`, mapping upstream
    `default_device()` (`cuda -> xpu -> mps -> cpu`): CUDA covers NVIDIA CUDA,
    Vulkan is the non-NVIDIA GPU path (AMD/Intel via ggml Vulkan; upstream
    ROCm/XPU class), Metal is Apple Silicon (upstream MPS), CPU is CPU; MLX is
    Python-only. `init_backend("auto")` and `backend_auto_device_order()` now
    use this helper; `backend_name_is_unified_memory()` was added.
  - C++ host sparse attention remains deterministic xoshiro + BF16 rounding
    (the native counterpart of upstream's accelerated kernels), not the new
    Python portable PyTorch kernels; no model graph or numeric kernel changed.
* **Tests added / updated.** `tests/test_schedule_options.cpp` now covers
  backend profiles + all auto-order availability combinations, CPU explicit
  accelerate resolution, CPU memory auto/sentinel + no W8A16, Metal unified
  memory offload policy (auto balanced/low_vram, explicit presets/overrides,
  CUDA contrast), backend selector rules (auto/pytorch/triton per backend,
  invalid/inactive), legacy bool overload. `tests/test_capi.cpp` now verifies
  CPU explicit accelerate loads and runs a fixed-budget pass, backend=
  `pytorch` loads on CPU, backend=`triton` fails with a diagnostic on CPU,
  and the new setter is total.
* **Verification (run 2026-12-18):** C++ `test_schedule_options` PASS;
  `test_capi` tiny CPU PASS (including explicit CPU accelerate run);
  `test_s2_independence`, `test_schedule_equivalence` (tiny S=2 64x64),
  `test_sp_dist` (tiny), `test_fa_f32acc cpu` PASS;
  `verify_ggml_patch_stack.sh` PASS; CLI tiny smoke `--device cpu --accelerate
  balanced` is bit-identical to plain (`pose_enc/depth/points` max abs diff
  0.0) and `--accelerate-backend triton` exits 1 with the CUDA/Vulkan-class
  error. Python `pytest -m 'not cuda' -p no:randomly` -> **121 passed, 33
  skipped, 11 deselected** in 55.4 s (clean idle rerun; an earlier run hit the
  pre-existing `test_sequence_parallel.py` busy-box timeout, and the single
  test passed alone in 7.0 s before the clean rerun); `ruff check` +
  `ruff format --check` clean on `loopmap tests demo scripts`. Pinned
  third-party sources unchanged: ggml `v1.2.0` (`4b32604`), map-anything
  `3d10cf7`.
* **Gate provenance note.** The recorded 2026-12-17 gate matrices
  (21/21 parity, 21/21 fast, 24/24 schedule) and their printed per-backend
  `loopmap-cli` sha256 values belong to the gate-run binaries from before
  this schedule/backend-selector change. 7b8a2a7 alignment does not modify
  any model graph, weight staging, numeric kernel, tolerance, or gate-run
  command; CUDA/Vulkan default schedule math is unchanged. Rebuilt binaries
  therefore have different hashes while the gate verdicts remain valid; no
  threshold or result file was rewritten. The rebuilt 2026-12-18 `loopmap-cli`
  hashes are cpu `83683a56…`, cuda `d80e820c…`, vulkan `f3be0c8c…` (versus
  the recorded gate-run hashes cpu `23603af9…` / cuda `ce6dacd4…` / vulkan
  `b269f450…`).

## Upstream official-repo audit pass (2026-12-18)

Audited the fork against `facebookresearch/loopmap` main (`6db89ea` at the time
of the audit) and the pinned third-party sources.

* **Python tree was 5 commits behind upstream** (`08f4522` -> `6db89ea`) and
  has been synced in place: `1e0c48f` fixes SM100 (Blackwell) Triton k-means
  centroid corruption by capping `BLOCK_CLUSTERS` at 64 on compute capability
  >= 10 (plus a regression test); `a0824cc` / `75a4c76` / `b5892f3` /
  `6db89ea` are behavior-preserving validation-helper refactors
  (`run_keyframe_slam._resumed_timeline`, `write_colmap_zip._validate_inputs`,
  `DenseHead.forward` validation split, visualization `_validated_*`).
  `git diff upstream/main -- . ':!cpp_ggml'` now contains only the fork
  integration files (`.gitignore`, `.gitmodules`, `.vscode/settings.json`,
  `AGENTS.md`, `README.md`, `ruff.toml`, `run_loopmap_recon.sh`).
* **C++ contract unchanged.** `1e0c48f` is Python/Triton-only: the C++ host
  k-means in `src/sparse_attn.cpp` has no Triton `tl.atomic_add` kernel; the
  four refactors preserve behavior. The remaining C++ vs Python differences
  are the deliberate ones already documented (native accelerated path on all
  GPU backends without Triton; explicit `--retained-outputs` / C++ schedule
  overrides; Python demos/SLAM/COLMAP/visualization not wrapped).
* **One minor CLI edge noted (not changed):** on CPU single-process the
  upstream Python CLI turns `--no-quantize-weights` into
  `memory_efficient={'quantize_weights': False}`, whose mapping branch
  constructs a default `MemoryEfficientInference` (so Python CLI enables
  chunking on CPU). The C++ CLI resolves `memory_efficient=auto` on CPU to
  plain, matching Python `resolve_memory_efficient('auto')` / `LoopMapper`
  defaults; GPU paths are identical. The only effect is CPU chunking vs plain,
  bounded by the documented chunk-rounding floor.
* **Pinned dependencies checked:** ggml submodule is `v1.2.0` (`4b32604`);
  upstream latest tag is `v1.3.0` (`1b7fc2e`) — intentionally pinned, and
  `verify_ggml_patch_stack.sh` confirms the 4-patch stack replays byte-identical
  and reverse-applies to pristine `v1.2.0`. Vendored `mapanything_min` is from
  map-anything `3d10cf7`; upstream main `b9e220c` only changes Rerun imports
  (not the vendored metrics/geometry/cropping paths), and
  `verify_vendor.py` surface + metrics/geometry/cropping checks PASS (the
  optional `uniception` normalization comparison was skipped because that
  package is absent in the local env).
* **Verification:** Python `pytest -m 'not cuda' -p no:randomly` -> **118
  passed, 31 skipped, 10 deselected**; `ruff check` and `ruff format --check`
  clean on `loopmap demo scripts tests`; C++ `test_schedule_options`,
  `test_capi` (tiny + f16, CPU), `test_s2_independence`,
  `test_schedule_equivalence` (tiny S=2 64x64), `test_sp_dist` (tiny) PASS;
  at that audit, built CLI sha256 hashes equaled `gate/gate_matrix.md`
  (21/21), `gate_fast/gate_matrix.md` (21/21) and
  `gate_schedule/schedule_gate_matrix.md` (24/24); the later `7b8a2a7`
  schedule/CLI change rebuilds binaries with new hashes (see the newest
  section).

## Upstream 08f4522 schedule alignment pass (2026-12-17)

The two upstream commits (`3977ded` SLAM demo preflight refactor, no model or
inference semantics; `08f4522` unified accelerated / memory-efficient
schedules) are now aligned in the pure C++ path:

* **Unified presets in CLI, C API and runtime.** New `src/schedule.cpp` is
the shared resolver for `accelerate` (`auto|balanced|sparse|low_vram|off`),
`memory_efficient` (`auto|on|offload|low_vram|off`), `quantize_weights` and
all explicit fields (`budget`, `dense_token_threshold`, `min_sampled_keys`,
`warm_start_kmeans`, `seed`, `chunk_tokens`, `host_offload_above_patches`,
`retained_outputs`). `auto` resolves on GPU backends (CUDA/Vulkan/Metal) to
`balanced` + chunk 65536 / offload 1,000,000 + W8A16; CPU single-process auto
resolves `off/off`; CPU+SP auto resolves memory `on`; SP with memory `off`
fails. Explicit GPU presets on CPU failed at 08f4522 (now allowed since
7b8a2a7; see the newest section). CLI flags mirror upstream values (`--accelerate`,
`--memory-efficient VALUE`, `--no-quantize-weights`, sparse/tuning fields); C
API exposes the same setters; `test_schedule_options` PASSES. Old raw/tier
scripts pin `--accelerate off --memory-efficient off --no-quantize-weights`
so the historical evidence remains reproducible; `--memory-efficient` now
requires a value. State files are v2 (`LMAPST02`) with all schedule settings
and sparse sessions, v1 still readable.
* **W8A16 is now INT8-resident, bit-exact with the old staging reference.**
Fast CUDA/Vulkan stage the 432 trunk linears as ggml Q8_0 blocks carrying the
exact W8A16 int8 payload (`d = 1` marker) plus a separate **F32 per-row
scale tensor** attached via `ggml_mul_mat_ext`. CUDA's exact fast arm routes
Q8_0 through cuBLAS dequantization (`LOOPMAP_CUDA_FORCE_CUBLAS`, set by the
runtime; no q8_1 activation rounding) and consumes the F32 scale in
`loopmap_dequant_q8_0_f32scale*` (the kernel writes `fp16(q * scale_f32)`).
Vulkan consumes it in the new `dequant_q8_0_scale` shader/pipeline, which
converts 16 contiguous elements per thread with two 16-byte vector stores
(coalesced, unlike the upstream scalar 16-bit stores), and disables the
post-scale pass and q8_1 src1 hint. The CUDA
FP16-accumulate skip marker now also covers Q8_0 (MMQ arm excluded), removing
the second root cause of the old resident-vs-oldstage delta. Parity keeps F32
staging as the numeric reference. On `loopmap-f16.gguf` the 432 trunk weights
are **0.963 GB** instead of 1.812 GB F16, the staged buffer drops **2.915 ->
1.854 GB**, and the controlled single-pass `ggml_backend_dev_memory` delta is
**~1.06 GB**; `scripts/bench_w8a16.py` writes
`benchmarks/results/w8a16_resident_*.json/.md` and enforces a zero-tolerance
bit-exact gate (all six metrics + K_stop pass on CUDA and Vulkan; before the
fix CUDA measured pose 5.4e-3 / c2w 6.1e-2 / intrinsics 9.1e-5 / depth 1.0e-3 /
points 1.2e-1 / signal 7.1e-3 and Vulkan was worse). Clean fixed-11 S=2 fast
runs: CUDA resident 198.7 ms vs oldstage 191.5 / noq 187.9 / MMQ 293.7 ms;
Vulkan resident 321.6 ms vs oldstage 305.2 / noq 305.3 ms (the vectorized
exact shader cuts the earlier 451.9 ms scalar-store version to the old
321.9 ms level without changing a bit). `LOOPMAP_W8A16_MMQ=1` is the native
q8_1-activation MMQ comparison arm; `LOOPMAP_W8A16_DEQUANT_STAGE=1` is the old
staging A/B. Full decomposition, survey, stricter tolerance table and
before/after evidence: `benchmarks/results/w8a16_tolerance.md`.
* **Adaptive stopping and retained outputs.** Patch term is the upstream
two-stage mean (per-frame patch mean, then mean over frames); SP divides the
rank sums by the global view count. `retained_outputs=auto` mirrors
`can_be_endpoint`: taps are only captured on passes that can be an endpoint,
are in `decode_steps`, or are the resumed last pass. Chunked/offload/SP
bit-identity (`test_schedule_equivalence`) still holds.
* **Sparse global attention (ASAP3R-style).** `src/sparse_attn.cpp` implements
the upstream `sparse_ops.py` planner and attention on host buffers: per-head
query k-means (D²+Gumbel seeding, BF16-rounded assignment, 4 Lloyd iterations;
warm start 2 on pass 2 and 1 later), water-filling PPS threshold on a 4096-key
subsample, certain/tail counts per split, region sizing with 2 safety slots,
24-bit fixed-point systematic sampling, Horvitz-Thompson/Hajek tail
correction, exact special-key + sampled patch-key attention with BF16
Q/K/V/probs/output rounding. Warm-start centroids persist in `LoopMapState`
v2 and restore bit-exactly on single/in-process SP resume. Multi-process SP
(`--num-gpus`) resume now exchanges each rank's session as a variable-length
SpComm blob and gathers it back on state export; the two-rank test with a v2
file round trip matches the uninterrupted in-process sparse SP run
bit-for-bit (pose/depth/points/signals 0.0, `sessions=2`). The RNG is a
deterministic xoshiro stream seeded per layer/rank (`seed + layer + 1009*rank`),
not torch Philox, so sampled masks still differ from torch.
* **Schedule gate (`scripts/e2e_schedule_gate.sh`).** Torch CUDA upstream
default (`--upstream-schedule`: balanced dense + ME/offload + W8A16) and forced
sparse (`budget=0.5`, `min_sampled_keys=64`, `dense_token_threshold=0`) vs C++
default auto and sparse on CUDA and Vulkan, both parity and fast, three gate
modes. **24/24 PASS** (`benchmarks/results/gate_schedule/schedule_gate_matrix.md`),
K_stop equal in every cell (fixed 4/4, adaptive 8/8, firing 4/4 dense and 5/5
sparse on both sides). Measured max_rel floors over backends/profiles/modes
(1% denominator):

| tier | pose_enc | c2w | intrinsics | depth | points | signal |
|---|---|---|---|---|---|---|
| w8a16 | 5.31e-2 | 2.48e-1 | 5.90e-4 | 3.47e-3 | 4.37e-1 | 3.13e-2 |
| sparse | 2.03e-1 | 4.48e-1 | 1.35e-3 | 9.80e-3 | 5.42e-1 | 1.15e-1 |

`cmp_gate_loopmap.py` sets `w8a16` (pose 0.11, c2w 0.65, intrinsics 1.2e-3,
depth 7.0e-3, points 0.88, signal 6.3e-2 — ~2x fresh floors; c2w stays 0.65
for the 11-pass near-zero residue) and `sparse` (pose 0.5, c2w 1.1,
intrinsics 3.5e-3, depth 2.5e-2, points 1.4, signal 0.30). `w8a16` also gets
scale-normalized `TOL_NORM` gates: rms_rel signal 2.6e-2 / pose 9.7e-3 / c2w
4.0e-3 / intrinsics 5.1e-4 / depth 3.7e-3 / points 5.8e-3 and max_abs_rel
signal 3.0e-2 / pose 1.3e-2 / c2w 1.1e-2 / intrinsics 1.2e-3 / depth 6.8e-3 /
points 1.1e-2 (each ~2x measured normalized floor; 11-pass fixed comparison
also passes all gates, `accuracy_cuda_f16_upstream_11pass.json`).
`test_schedule_equivalence` adds sparse vs dense (3.7e-5 pose on tiny),
sparse SP(P=2) vs sparse single (2.7e-5), and sparse resume depth 0.0.
* **New-schedule latency (single-tile + W8A16 residency + CUDA kernel
  fusion).** On the official interleaved `bench_latency.py
  --upstream-schedule --no-f32-accuracy` protocol (python3.12 / torch
  2.13.0+cu130, S=2 336x512, rounds=3, repeats=5, warmup=2, both arms 10
  adaptive passes): C++ upstream-auto fast **182.4 ms** vs torch bf16/Triton
  default **188.6 ms** = **1.034x**
  (`benchmarks/results/bench_latency_cuda_f16_upstream.json`, clean GPU-free
  rerun: C++ rounds 182.4/182.5/182.5 ms, torch 190.3/188.6/189.7 ms), up from
  the start-of-work 315.7 ms / 0.699x on the earlier fixed-11-pass run.
  The fixed-11-pass fast CLI best-of-5 dropped from 317.4 ms (old W8A16
  resident evidence) to **199.1 ms** (clean bench_w8a16 rerun 198.7 ms),
  bit-identical to the previous fast and parity outputs. Kernel levers (all
  bit-exact, same-binary OFF arms): F16 K/V written by the fused QKV kernel
  (`LOOPMAP_NO_CUDA_F16_LINEAR`), raw-F16 GEMM output + explicit F32 cast
  absorbed by chain/GELU/QKV kernels (`LOOPMAP_NO_CUDA_F16_RAW`), QKV bias
  fusion, warp-per-token head_dim64 QKV kernel (`LOOPMAP_QKV_WARP_OFF`),
  vectorized FC1 bias+GELU (`LOOPMAP_NO_GELU_VEC2`), scale folded into
  `ggml_soft_max_ext` (`LOOPMAP_NO_SM_FUSE`), bit-exact warp-chunked CUDA
  softmax (`LOOPMAP_NO_FAST_SOFTMAX`), vectorized Vulkan `dequant_q8_0_scale`
  (451.9 -> 321.6 ms fixed-11, bit-exact), plus the earlier chain P1/P2/P3/FC1
  fusion and packed int8 dequant. `LOOPMAP_W8A16_MMQ=1` is now an optional
  q8_1-activation comparison arm (293.7 ms vs 198.7 ms exact on the fixed-11
  S=2 frames); the historical 315.7 ms / 220.6 ms fixed-11 record is
  superseded by the same-protocol numbers above.

Final verification on the 2026-12-17 evening rebuild (all PASS, binaries CPU
`23603af9…`, CUDA `ce6dacd4…`, Vulkan `b269f450…`; the Vulkan shader change
is in `libggml-vulkan.so` `4de093d8…`; gates rerun 22:23-22:29 on the final
builds; `w8a16_resident_*` bit-exact gate PASS on CUDA/Vulkan; 11-pass
accuracy vs torch upstream all gates PASS; patch stack `RESULT: PASS`):
`test_schedule_options`; `test_capi` tiny CPU and CUDA/Vulkan fast+parity and
real `loopmap-f16.gguf` CUDA/Vulkan fast+parity; `test_schedule_equivalence`
CPU (single-tile plain bit-identical, chunked/offload/retained auto/SP/P=2/
sparse/sparse-SP/sparse resume); `test_loop_parity` tiny (pose 1.2e-7, depth
2.4e-7, signals 6.0e-8); `test_s2_independence` tiny CPU/CUDA/Vulkan;
`test_sp_dist` tiny CPU/CUDA/Vulkan (dense multi-process 0.0; sparse resume +
v2 file round trip 0.0, sessions=2); `test_fa_f32acc` CPU/CUDA/Vulkan;
`verify_ggml_patch_stack.sh` (`RESULT: PASS`); schedule gate **24/24**
(22:23:34); raw gate matrix **21/21** on parity (22:26:42) and fast (22:29:35);
clean GPU-free official latency rerun C++ 182.4 vs torch 188.6 ms (1.034x,
C++ rounds 182.4/182.5/182.5, torch 190.3/188.6/189.7); clean fixed-11 W8A16
evidence CUDA 198.7 ms / Vulkan 321.6 ms, both bit-exact.

Remaining limits of this alignment (recorded, not hidden): the custom sparse
RNG means torch-identical sampled masks are not achievable; the default exact
W8A16 fast path is now **1.034x** faster than the upstream bf16/Triton default
on the same-protocol adaptive run (fixed 11-pass CLI 198.7 ms; the optional
MMQ arm trades the weight-only contract for q8_1 activation rounding and is
slower on the fused exact path);
cross-implementation W8A16 floors are still dominated by the torch bf16
reference vs the C++ FP16/FP32 compute mode (see `w8a16_tolerance.md`);
multi-GPU scaling still cannot be measured on this single-GPU box.

## Upstream alignment pass (2026-12-16) and remaining gaps

Aligned in the 2026-12-16 pass (model graph numerics untouched; gate matrices
re-run on the rebuilt binaries):

* **Image input now mirrors `loopmap.inference.load_images` by default.**
  `--images` / `loopmap_run_images` default to `strict`: JPEG APP1 / PNG eXIf
  EXIF orientation, first-image long-side grid (round half up, patch
  multiples), 1 % aspect-ratio check, resize every frame to that grid, no crop
  or padding; `stretch` allows mixed ratios. Verified against Python
  `load_images`: all 8 EXIF orientations are bit-identical at 1:1, PNG eXIf
  orientation is bit-identical, and an 800x600 PNG resized to long side 512
  lands on the same 384x512 grid (max pixel diff 7.8e-3 from the stb-vs-PIL
  resampler). The legacy MapAnything/VGGT-style `balanced` / `max_size` modes
  remain explicit opt-ins. `--bin` / `loopmap_run_frames` stays the bit-exact
  path (stb Catmull-Rom vs PIL BICUBIC; EXIF parsing covers JPEG/PNG, not
  TIFF/WebP, and stb does not decode TIFF files at all).
* **CLI `--images` accepts several paths after one flag** (`--images a.jpg
  b.jpg ...`), matching the documented syntax (previously only one path per
  flag was parsed).
* **C API / headers updated**: `loopmap_options_set_resize_mode` accepts
  `strict|stretch|balanced|max_size` (default `strict`); `capi.h` and
  `image_io.hpp` now describe the real `image_size` (long side in
  strict/stretch, patch multiple required — no clamping), `f32_accuracy`
  (graph profile; CUDA TF32 stays off independently), and `run_images`
  semantics.
* **Stopping cutoff finite validation**: CLI `--cutoff nan` now fails at
  runtime construction and the C API setter ignores non-finite values,
  matching Python's finite/non-negative check.
* **Empty register-attention list accepted**: `gguf_loader.cpp` accepts an
  explicitly empty `loopmap.register_attn_block_idx` (upstream allows zero
  register-attention blocks); the released/tiny configs still carry their
  non-empty lists.
* **Gate script tiny row honors `LOOPMAP_GATE_FAST`** so all 21 fast cells
  really run the fast profile.
* **Loop continuation (upstream `return_state` / `resume` / `continue_loop`)
  is now exposed by the C++ runtime, C ABI and CLI.** `LoopMapState` +
  `LoopMapRuntime::run_state` keep x_0, the latent, the stopping rule, its
  consecutive-hit counter and the cumulative signal history; resuming uses the
  saved rule, requires the same model/backend/profile/schedule settings and a
  `max_steps` above `steps_done`, runs every pass up to the new bound and
  returns only the passes decoded by that call while preserving an earlier
  K_stop (the Python `LoopResult.primary is None` case). C API:
  `loopmap_run_frames_state`, `loopmap_run_images_state`,
  `loopmap_resume_frames`, `loopmap_ctx_set_max_steps/decode_steps`,
  `loopmap_loop_state_{save,load,free,steps_done,stop_step,stopped}`. CLI:
  `--save-state FILE`, `--resume-state FILE`, `--continue-steps N` (a version-1
  little-endian binary snapshot). The plain, memory-efficient, host-offload
  and sequence-parallel schedules are all covered.
* **`test_capi` covers `loopmap_run_images`**: strict grid + 1 % aspect
  rejection, stretch acceptance on the first view's grid; it also covers the
  continuation state (save/load, resume bit-exact vs an uninterrupted loop,
  firing/past-stop semantics, invalid bound/decode rejection) and
  `loopmap_run_images_state`.
* **True multi-process sequence-parallel (ParallelLoopMapper) implemented.**
  `--num-gpus P` (alias `--sequence-parallel-processes P`) makes rank 0 spawn
  P-1 worker processes of the same binary; each rank owns one backend, its own
  weight copy and its contiguous view slice (`sp_split_views`). Mixed-view
  tensors (K/V, register tokens, camera/register rows, dense depth maps) and
  the stopping-rule sums are exchanged through a zero-dependency loopback TCP
  collective layer (`src/sp_comm.{hpp,cpp}`: broadcast, all-gather,
  gather-to-root, scatter-from-root and rank-ordered two-float all-reduce).
  `--device cuda` maps rank r to `cuda:r` (requires P visible GPUs),
  `--device cuda:0` explicitly reuses one device for single-GPU protocol
  checks, and `--device cpu` runs P CPU processes. `--save-state` /
  `--resume-state` / `--continue-steps` work on the multi-process path (the
  rank-0 state is scattered to the ranks on resume and gathered back at the
  end). `src/backend.cpp` now parses device indices (`cuda:N`, `vulkan:N`)
  instead of always opening device 0. New unit test `tests/test_sp_dist.cpp`
  spawns a worker process and checks bit-exactness against the in-process
  sequence-parallel schedule. Measured on the final binaries: CPU tiny
  P=2/P=3 in-process vs multi-process max abs diff **0.0** on pose/depth/
  points/signals, state file bytes identical and resumed run bit-identical;
  real f16 S=2@336x512 on CUDA and Vulkan (two processes on one RTX 4090)
  in-process vs multi-process max abs diff **0.0**; GPU guard showed only the
  NX display process before/after. Multi-process CLI is deliberately
  single-shot (`repeats=1, warmup=0`, no `--bin-list`/`--serve`).
* **Shared memory-efficient graph pool fixed for multi-chunk backends
  (Vulkan 64–128 views).** `loopmap-ggml-alloc.patch` adds
  `ggml_gallocr_get_chunk_sizes` / `ggml_gallocr_reserve_chunks`.
  `build_me_graphs` now measures every graph, takes per-chunk maxima across the
  whole inventory and reserves ONE pool before giving each graph its own layout
  and allocating it. Previously the largest-total graph did not dominate every
  Vulkan 1 GB suballocation chunk, so a later reserve freed/reallocated the pool
  and left stale tensor data pointers (OOM at 64 views under torch's 14 GB
  cache, then a compute-time segfault once the parent GPU footprint was
  fixed). `scripts/bench_tdx_wai.py` now keeps the torch model on the host and
  batch/predictions on CPU between the torch arm and the out-of-process C++
  arms (`torch.cuda.empty_cache()`), so the Vulkan CLI has the full 24 GB card;
  TAv2 128-view CV / ScanNet 128-view / ETH3D runs complete with zero failures.
* **Test device/profile coverage extended**: `test_capi <gguf> [device]
  [parity|fast]` (also `LOOPMAP_TEST_DEVICE` / `LOOPMAP_TEST_FAST`) runs the
  whole C API contract suite on a selected backend/profile; the other three C++
  tests honor `LOOPMAP_TEST_DEVICE` (default `cpu`). Measured on the final
  binaries: all four tests PASS on CPU; `test_capi` on the real
  `loopmap-f16.gguf` with `cuda fast` **PASS** and `vulkan fast` **PASS**;
  `test_s2_independence` PASS on CUDA and Vulkan with the tiny model. The
  torch-reference `test_loop_parity` stays calibrated to CPU (CUDA parity tiny
  depth 1.9e-4, Vulkan parity pose/depth/signals 4.4e-4/6.6e-4/2.5e-4 exceed
  its 1e-4 CPU threshold; thresholds were not widened), and CUDA
  memory-efficient/graph tiny runs hit the pre-existing tiny-head flash-attn
  geometry limit (`ggml-cuda/fattn.cu:926`); real-model GPU fast/gate coverage
  is the 21/21 gate matrices + these real-model `test_capi` runs.

Still not identical / not covered (by design or scope):

* **Multi-GPU scaling is still unmeasured on this single-GPU box.** The
  true multi-process `ParallelLoopMapper` path is implemented (`--num-gpus P`
  / `--sequence-parallel-processes P`, one rank per process, TCP loopback
  collectives in `src/sp_comm.cpp`, per-rank device mapping cuda:0..P-1,
  state resume); protocol parity is verified on 2-3 CPU processes and on two
  CUDA / two Vulkan processes sharing one RTX 4090, but the speedup and memory
  scaling of P physical GPUs cannot be landed here. `--sequence-parallel P`
  remains the in-process multi-backend schedule. Batched B>1 inference is
  Python-only.
* **Protocol / evidence notes (aligned 2026-12-16):** the paper's exact TDX
  view selection is unpublished and the other 20 TDX datasets have no official
  MapAnything WAI test release, so the 23-dataset paper aggregate cannot be
  reproduced from public artifacts alone. The landed check runs the paper
  view-count set 2,4,8,16,24,32,48,64,96,128 with the >=1/3-scene rule over
  every downloaded scene of the three released WAI families (ETH3D 13/13,
  TAv2 WB 3/5 hosted zips, ScanNet++ v2 1/30 hosted zips), with
  upstream-bit-identical dataset preprocessing and paired arms
  (`bench_tdx_*_views2_128_k1.*`, `*_matched.*`, `*_fixed4.*`); it still uses
  1 paired set per (scene,count) rather than the paper's 14 (924 ETH3D sets).
  All seven result files were re-generated on the post-fix binaries (CUDA
  `d29bef95…` / Vulkan `16cf32fc…`, recorded in each file's provenance);
  `scripts/bench_tdx_wai.py` records provenance in every JSON/MD: UTC
  timestamp, argv, Python/torch version, repo/ggml git heads+dirty flags, CLI
  and GGUF sha256, env overrides and control-arm booleans. After the final
  review round rebuilt the binaries (CPU `c0c33d4d…`, CUDA `c0201dc6…`,
  Vulkan `f0aa02af…`), the 21/21 gate on both profiles, four `test_capi`
  profiles and `test_fa_f32acc` on all three backends were re-run on the final
  hashes; that round only changed AMD-HIP-only combine gating, atomic warning
  wording, equivalent `fa_acc32()` helper reuse in the Vulkan ME branch and
  test hardening. The same applies to `fa_f32acc_ab.json` /
  `fa_f32acc_vk_ab.json` (CUDA `d29bef95…` / Vulkan `16cf32fc…`). The CUDA long-sequence (>=96 views) memory-efficient
  flash-attention residual was root-caused and fixed on 2026-12-16: the
  upstream MMA kernel accumulated P·V and its online-softmax rescale in FP16;
  the new `fa-f32acc` lever selects an F32 VKQ accumulator (ncols1 16/32/64,
  exact dispatch boundary in `AGENTS.md`), and the Vulkan ME global block
  follows `fa_acc32()` (F32 score/softmax `ACC_TYPE`; the fp16 shader's
  output accumulator stays `FLOAT_TYPE`, parity's `GGML_VK_DISABLE_F16` is
  all-float). The old 130-set 2-view `bench_official_eth3d.md` / xval files
  were deleted in the 2026-12-17 cleanup (status recorded here and in
  `models/MODEL_CARDS.md`);
  `verify_vendor.py` can only run its `surface` check now that the
  mapanything submodule is gone.

## Done and verified

| item | evidence |
|---|---|
| ggml v1.2.0 submodule + CPU/CUDA/Vulkan builds | configure prints `ggml version: 1.2.0 / ggml commit: 4b32604`; `loopmap_ggml`, `loopmap-cli` and the test binaries build on all three backends |
| patch stack discipline | `bash scripts/verify_ggml_patch_stack.sh` → `RESULT: PASS` (4 patch files: the 3 backend rollups carrying the 13 levers `0001`…`0012` + `fa-f32acc` + `loopmap-ggml-alloc.patch` for the shared-pool chunk API, zero skipped, replay byte-identical to the worktree, reverse back to pristine HEAD) |
| converter (`scripts/convert_loopmap_to_gguf.py`) | tiny f32, real f16/q8_0 exported (2.29 GB / 1.32 GB); 459 matrices quantized per quant tier; per-module head counts in the GGUF. `--dry-run` enumerates every key (758 tiny / 459 quantized real matrices); `GGUFReader` type distribution checked (`loopmap-tiny-f32`: 758 F32). Supported outtypes are `f32` / `f16` / `q8_0`; the K-quant outtypes were removed from the converter (q5_K on 2026-12-14, q6_K on 2026-12-15) |
| three-graph builder + in-graph stopping signal | tiny model vs torch: pose_enc 1.2e-7, depth 2.4e-7, points 4.8e-7, signals 1.5e-8 max abs |
| **per-stage alignment (`scripts/spy_torch_loopmap.py`, plan P0.3)** | `bash scripts/stage_alignment.sh` → **125/125 PASS** over all five families the plan names (token 2, rope 23, cached 36, camera 16, depth 48), **10 tensors bit-identical** (both RoPE tables and both stopping signals among them); worst tensor 3.4e-4 on the `cmp_gate_loopmap.py` scale = 3.4e-6 relative to its own max, i.e. f32 summation-order rounding. Every tensor's element count matches, so the ggml memory layout is verified too. Report: `benchmarks/results/stage_alignment.md` |
| real checkpoint, S=2 @ 336×512, CPU | 17 s wall (4 passes + decode); f16 vs torch: depth 1.4e-4, intrinsics 9.7e-5, signals 1.2e-3 (K=4) / 2.6e-3 (K=8) max rel |
| C API + CLI + camera decode | `test_capi` PASS, `test_s2_independence` PASS, `test_loop_parity` PASS on CPU (re-run 2026-12-16 on the continuation-state binaries; `test_capi` also covers `loopmap_run_images` strict/stretch preprocessing, continuation state save/load/resume and `loopmap_run_images_state`). Device/profile coverage now exists: `test_capi <gguf> [device] [fast]` PASSES on the real `loopmap-f16.gguf` with `cuda fast` and `vulkan fast` (2026-12-16), and `test_s2_independence` PASSES on CUDA/Vulkan tiny with parity; the other tests honor `LOOPMAP_TEST_DEVICE`. `test_schedule_equivalence` **PASS on CPU only** and includes resume for plain/chunked/offload/SP: its `sp(P=2)` arm aborts on CUDA (tiny head geometry vs `ggml-cuda/fattn.cu:926`) and measures pose 1.9e-4 / depth 6.0e-4 / intrinsics 6.0e-3 on Vulkan against a CPU-calibrated 1e-4 tolerance. Both are the pre-existing limits recorded under P3 below, reproduced with every patch control arm OFF; the tolerance was NOT widened. Thread-count independence `--threads 1` vs `--threads 8` on the real f16 checkpoint is **bit-identical** for pose_enc / depth / points / c2w / intrinsics; `.stop.json` is written next to `.meta.json` (byte-identical). Final post-fix run (2026-12-16 evening, after the AMD-combine gating, atomic warning and test-hardening review fixes): `test_capi` **PASS** on real `loopmap-f16.gguf` with `cuda fast`, `vulkan fast`, `cuda parity` and `vulkan parity` |
| direct `fa-f32acc` regression (`test_fa_f32acc`) | New `cpp_ggml/tests/test_fa_f32acc.cpp` (built by all three backends; run `build-<backend>/bin/test_fa_f32acc <device>`). 64-dim maskless GQA=1 long-key case (Q=2048, 16 heads, 8192 keys, stream-K sized so one block gets whole key ranges) vs exact double host reference: **CUDA ON max abs 1.032e-4, OFF 4.456e-2 (430x), ON/OFF max diff 5.108e-2 — PASS**; small Q=8/16/17/20/32/33/40/64 cover the ncols1 16/32/64 variants and the Q=16/17/32/33 switch boundaries, decode Q=1 covers the VEC path; **Vulkan fast ON/OFF 5.28e-3 / 5.28e-3** (fast fp16 output accumulator, `ACC_TYPE` scores only; max diff 3.9e-3) — PASS; **CPU 5.19e-6** — PASS. Error helpers now reject NaN/Inf instead of letting `std::max` swallow them; ON/OFF path assertions were added (CUDA Q>1 `ON <= OFF` and `ON/OFF > 0`, CUDA Q=1 identical, Vulkan differs, CPU identical) and the Vulkan/CPU thresholds were tightened to 2e-2/5e-3 and 2e-4. Added to CMake's test target list; no tolerance was relaxed to make it pass (the CUDA ON threshold sits ~48x above the measured ON floor and ~9x below the observed OFF drift; the `on_off > 1e-2` floor is ~5x below the measured 5.108e-2 diff). |
| loop continuation (return_state / resume / continue_loop) | `LoopMapState` + `LoopMapRuntime::run_state`; C API `loopmap_run_frames_state` / `loopmap_run_images_state` / `loopmap_resume_frames` / `loopmap_ctx_set_max_steps` / `loopmap_ctx_set_decode_steps` / `loopmap_loop_state_*`; CLI `--save-state` / `--resume-state` / `--continue-steps` (v2 binary state file `LMAPST02` with schedule settings + sparse sessions; v1 remains readable). Verified bit-exact vs an uninterrupted loop for plain, memory-efficient, host-offload, SP P=2 and single/in-process-SP sparse (`test_schedule_equivalence` resume rows), stop/past-stop semantics in `test_capi`, and CLI round-trips on the tiny model. |
| gate matrix (parity profile) | 21 cells over the shipped set (3 backends × 2 tiers × 3 modes + tiny): **21/21 PASS**, final run **2026-12-17T22:26:42+08:00** on the W8A16-resident build (`gate/gate_matrix.md` records run time, profile and per-backend CLI sha256: cpu `23603af9…`, cuda `ce6dacd4…`, vulkan `b269f450…`; all 21 cell JSONs refreshed in the same run, including the rebuilt tiny fixture's fresh reference). The whole speed stack is enabled (F16 GEMM, fused q/k/v, native VISION rope, LayerScale fold, Vulkan dequant, patches 0009/0010/0011/0012, strided Q/K/V into flash attention). The nine historical q5_K cells were deleted in the 2026-12-17 cleanup (like the q6_K cells); `gate_summary.json` still filters by shipped tier |
| gate matrix (FAST profile, `LOOPMAP_GATE_FAST=1`) | **21/21 PASS** over the shipped set, final run **2026-12-17T22:29:35+08:00** (`gate_fast/gate_matrix.md` records run time, profile and matching per-backend CLI sha256: cpu `23603af9…`, cuda `ce6dacd4…`, vulkan `b269f450…`; all 21 cell JSONs refreshed; the tiny row honors `LOOPMAP_GATE_FAST` and uses the rebuilt fixture). All six f16 GPU cells pass (`cuda-f16-{fixed,adaptive,firing}`, `vulkan-f16-{fixed,adaptive,firing}`), as do the q8_0, CPU and tiny cells. **No threshold was changed.** The two backends fix the fast profile's F16 error where it originates instead of paying for FP32 accumulation everywhere — see "Fast-profile alignment" and "Camera-head exact-F32 fix" below: on CUDA the encoder runs exact (mul_mat/softmax) attention with FP32 GEMMs, its once-per-inference linears keep FP32 accumulation, the recurrent `agg.` linears stay on FP16 accumulation and the camera head (`cam.`) runs exact F32; on Vulkan the encoder and camera-head (`bb.`, `cam.`) F16 linears select the f32acc coopmat pipeline and flash attention selects the f32acc score/softmax shader (the fp16 output accumulator stays `FLOAT_TYPE`; parity's `GGML_VK_DISABLE_F16` uses the all-float shader). Cost: CUDA f16 ~270 ms, Vulkan ~291 ms (see the latency section). **Runs 22:26:42 (parity) / 22:29:35 (fast): 21/21 PASS on both profiles** (the S=2 gate uses the plain schedule, so the ME global-block fix is not exercised by these cells; its evidence is the `test_fa_f32acc` test and TDX reruns below) |
| tier-matched gate layer | **9/9 PASS** on the fresh landed run (`gate_quant_tier_matched.md`, 2026-12-15 22:35 on the camera-head-fixed binaries; q8_0 cells compared against torch running the *same* dequantized GGUF weights, K_stop equal in all 9). The historical 18-row file including the removed q5_K rows was deleted in the 2026-12-17 cleanup. A fresh run defaults to `--tiers q8_0` |
| official ETH3D dense-n-view bench, both runtimes | 130 sets × 2 views, 512×336, seed 777, official sampling + metric code vendored under `scripts/vendor/mapanything_min` (extracted from facebookresearch/map-anything @ `3d10cf7`, numpy-2 `np.linalg.linalg` shim applied in-process; no submodule). **Current reading (2026-12-15 evening: torch bf16 autocast with TF32 OFF — torch's own default and the C++ exact-FP32 cuBLAS policy — against the fast profile `--cpp-fast` on the camera-head-fixed binaries, `bench_official_eth3d_{cuda,vulkan}_{f16,q8_0}.md`, sidecars carry `"torch_tf32": false`):** torch `pose_auc_5` **89.846**; C++ **89.692 (CUDA f16) / 89.846 (CUDA q8_0) / 89.692 (Vulkan f16) / 90.154 (Vulkan q8_0)** — differences **−0.154 / 0.000 / −0.154 / +0.308** points, with 8–11 of 130 per-set AUCs flipping (per-set AUC is quantised to 20 points for 2 views; one set = 0.154 on the mean). Largest continuous-metric |diff|: **0.0041** (CUDA q8_0 `ray_dirs_err_deg`), **0.0031** (CUDA f16 inlier), **0.0037** (Vulkan f16 `ray_dirs_err_deg`), **0.0092** (Vulkan q8_0 `ray_dirs_err_deg`; all other metrics ≤ 0.0034). K_stop equal **125/130 (CUDA f16), 126/130 (CUDA q8_0), 126/130 (Vulkan f16), 125/130 (Vulkan q8_0)**. **Historical rows below**: the earlier 86.462 torch / 86.615–87.538 C++ table was measured with TF32 on for torch and F16 compute for the camera head; the TF32-policy mismatch and the camera-head F16 root cause are recorded in "Fast-profile alignment" and "Camera-head exact-F32 fix" below, and the parity-profile `bench_official_eth3d.md` was a pre-camera-fix record (130-set files deleted in the 2026-12-17 cleanup) |
| one-click launcher | `run_loopmap_ggml.sh` (`build` / `convert` / `infer` / `gate` / `stage` / `bench` / `patches`), smoke-tested end to end on the tiny model; `../run_loopmap_recon.sh` at the repository root is the one click for a fresh clone (environment → submodules + patch stack → build → models → ETH3D data → reconstruction alignment → replay GUI) |
| Python-side suite (untouched, as the plan requires) | `python -m pytest -m 'not cuda' -p no:randomly` → **109 passed, 31 skipped, 3 deselected** (36 s) on an idle box (re-run 2026-12-15); `ruff check` and `ruff format --check` clean over the repo minus the vendored ggml. Two **pre-existing** flakes in `tests/test_sequence_parallel.py`, neither touched by this work: (a) `pytest-randomly` with `--randomly-seed=777` hangs at teardown (a spawned gloo rank never exits); (b) `test_cpu_gloo_sequence_parallel_matches_single_rank[3-True-1e9-False]` asserts `proc.exitcode == 0` after `proc.join(timeout=60)`, so it FAILS with `rank exited with None` whenever the box is busy — measured: it failed once while `bench_patches.py` was saturating all 32 cores, and passes on an idle box. Python package and tests are untouched by this work, so per the plan it is recorded, not fixed on the C++ side. |
| P2 memory-efficient schedule | see below |

## No K-quant tier is supported; the shipped matrix is 21/21

The plan asked for "f16 + q8_0 + one **measured** K tier". Both K-quant
candidates were removed, support included (`models/MODEL_CARDS.md` has the
full record):

- **q6_K** failed layer 2 (`K_stop` equality) in the firing mode on all three
  backends: its rounding moves the pass-4 stopping signal above the 0.5 cutoff
  (C++ 0.591 vs the f32 torch reference 0.467), so the loop stops at pass 5
  instead of pass 4. Tier-matched probing proved this is the tier's own
  property, not a C++ defect: torch flips `K_stop` 4 -> 5 the moment it is
  handed the same dequantized weights. Its gate cells, probe evidence and
  chart were deleted with the tier on 2026-12-15.
- **q5_K** passed the gate matrix (9/9 at its own ~3x-floor tolerances) but
  lost 5.2-5.4 points of `pose_auc_5` on both backends (12.5 under parity) and
  ran two extra passes, so it was not worth shipping either. Its support was
  removed on 2026-12-14; its historical evidence (`tier_attribution.*`,
  `weight_error_budget_q5_K.json`, `quant_tier_probe_q5_K.json`,
  `gate*/*q5_K*`, `bench_*q5_K*`) was deleted in the 2026-12-17 cleanup and
  the removed-tier record is in `models/MODEL_CARDS.md`.

**No tolerance was widened anywhere.** The shipped set is **f16 / q8_0 /
tiny-f32** and the matrix is **21/21 PASS**.

### The tier-matched gate layer (landed 9/9)

`benchmarks/results/gate_quant_tier_matched.md`: the q8_0 cells compared
against torch running the **same** dequantized weights — **9/9 PASS** on the
2026-12-15 22:35 run (final binaries, signal max rel 2.86e-2 to 4.33e-2 against
q8_0's 3.0e-1 tolerance, K_stop equal in every row). The historical 18-row
file that also carried the removed q5_K rows was deleted in the 2026-12-17
cleanup, like the q6_K rows. The signal tolerance each row landed with is
its
tier's own value from `cmp_gate_loopmap.TOL`, never a new number. The
f32-reference matrix above is kept exactly as it was. A fresh run defaults to
`--tiers q8_0`.

## What was tried for speed (all measured)

The phase split says where the time is: `refine_total` 617.5 ms of 660.9 ms
(93 %), `encode` 30.7 ms, `decode` 12.6 ms. The DPT head — the only place the
im2col / conv_transpose levers touch — is **1.9 %** of the run.

The requirement is "faster than the official pytorch-cuda arm", i.e. the bf16
autocast path `LoopMap.forward` actually runs on CUDA, on **both** GPU backends
and **both shipped tiers**. `scripts/bench_latency.py` interleaves the two
arms round by round, so a clock or thermal drift hits both equally. Final
numbers, S=2 @ 336×512, min-of-5 × 3 rounds, **one session** (2026-12-15
22:56-23:01, final camera-head-fixed binaries; GPU guard: `nvidia-smi
--query-compute-apps` showed only the NX display process pid 4158 (500 MiB) before
and after the run, and the benchmark's own child processes during it). Two
protocols, because on an adaptive-stopping model a ratio computed from totals
alone cannot say whether the two arms did the same work.

**Adaptive** — the model's own stopping rule:

| arm | C++ ms | C++ passes | torch bf16+TF32 ms | torch passes | ratio |
|---|---|---|---|---|---|
| CUDA f16 | 270.4 | 11 | 309.3 | 11 | **1.144x** |
| CUDA q8_0 | 270.6 | 11 | 309.1 | 11 | **1.142x** |
| Vulkan f16 | 290.6 | 11 | 309.2 | 11 | **1.064x** |
| Vulkan q8_0 | 291.8 | 11 | 309.2 | 11 | **1.059x** |

**Pinned to 11 passes on both arms** (`--max-steps 11`) — equal work:

| arm | C++ ms | torch ms | ratio |
|---|---|---|---|
| CUDA f16 | 270.9 | 309.4 | 1.142x |
| CUDA q8_0 | 270.8 | 309.1 | 1.141x |
| Vulkan f16 | 291.0 | 309.2 | 1.063x |
| Vulkan q8_0 | 292.6 | 309.3 | 1.057x |

All four arms clear 1.0x under both protocols, and both arms ran 11 passes in
every cell, so no ratio here hides a tier's pass count. CPU is recorded
honestly and is not in the requirement: the C++ CPU arm is 27625.6 ms against
torch CPU 22328.1 ms (0.808x).

Both pass counts are written into every evidence file (`executed_steps` /
`torch_executed_steps`). The **tier-matched** protocol (`--torch-tier-gguf`,
torch running the tier's own dequantized weights) is unchanged, and its landed
f16 / q8_0 files from the 20:56 session
(`bench_latency_{cuda,vulkan}_{f16,q8_0}_fast_tiermatched.json`) were the
earlier historical record; they were deleted in the 2026-12-17 cleanup and
were not re-measured in that session.

**The numbers moved because the fast defaults changed twice on 2026-12-15.**
The previous 251.7 / 252.8 / 286.2 / 285.6 ms numbers came from the
pre-alignment default, where six fast-profile f16 GPU gate cells failed. The
alignment default measured 268.5 / 265.2 / 291.1 / 289.4 ms; the evening
camera-head exact-F32 fix added ~2–5 ms on CUDA and 0–2.5 ms on Vulkan. All
four arms still clear 1.0x under both protocols with 5.7–14.4 % margin
(min-of-5 × 3 rounds, both arms 11 passes in every cell).

**The Vulkan parity profile, priced.** `bench_latency_vulkan_q8_0_parity.json`
measures **1125.3 ms = 0.275x** against 291.8 ms = 1.059x for the final fast
profile — a 3.9x cost and not shippable. It was once the only lever that moved
Vulkan q8_0 onto its tier ceiling; the aligned fast default now lands at
90.154 (see below) without it.

### Fast-profile alignment (2026-12-15): f16 GPU gate cells now pass

Starting point: the fast profile failed all six f16 GPU gate cells; parity was
21/21. Dumping every intermediate tensor (`LOOPMAP_ENABLE_DUMP=ON`) and
comparing L2 relative error against the torch f32 reference attributed the
errors to two places:

| stage / tensor (dump, S=2 336x512, pass 4) | CUDA fast (ACC32) | CUDA parity | Vulkan fast |
|---|---|---|---|
| encoder `b0_fattn` (flash attention core) | 2.394e-3 | 1.319e-4 | 1.544e-3 |
| encoder `b0_qraw` (qkv projection) | 8.614e-5 | 5.972e-5 | — |
| refine1 `tap2` | 7.337e-3 | 1.131e-3 | 4.961e-3 |
| decode4 `dpt2_ln` | 1.763e-2 | 2.724e-3 | 1.093e-2 |
| decode4 `cam_raw` / `cam_trunk3` | 5.72e-4 / 4.19e-4 | 2.54e-4 / — | 2.13e-4 / 1.80e-4 |

The dominant fast-profile error is **flash attention**, not the GEMMs: the
CUDA mma-f16 kernel and the Vulkan flash shader both round Q/K/V to F16, which
perturbs the softmax logits (18x the parity error on `b0_fattn`); on CUDA the
GEMMs' F16 accumulation and F16-temporary outputs then compound the residual
error across the recurrent passes. No threshold was touched.

**CUDA fast default** (all in `src/loopmap_graph.cpp`, plus one extension to
merged patch 0005):

* `exact_attn_here()`: the 24 encoder blocks (`bb.*`) use the exact
  mul_mat/softmax attention (`exact_attention_core`) instead of flash
  attention. Its two GEMMs carry `GGML_PREC_F32`, and the patched ggml-cuda
  `ggml_cuda_mul_mat_cublas()` no longer lets the env-wide
  `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16` downgrade an explicit `GGML_PREC_F32`
  request, so they run the F32 cuBLAS path. The encoder runs once per
  inference (~+13 ms); exact attention in the recurrent aggregator costs ~10x
  that, so it is not used. Arms: `LOOPMAP_NO_CUDA_EXACT_ATTN`,
  `LOOPMAP_CUDA_EXACT_ATTN_PREFIXES`.
* `configure_backend_env()`: CUDA fast turns on patch 0005's FP32 accumulation
  (`LOOPMAP_F16_GEMM_ACC32=1`, default) and `prefer_f32_output` (F32 dst, no
  F16 temporary; control arm `LOOPMAP_NO_F16_F32OUT`). Linears matching the
  skip list (`LOOPMAP_CUDA_ACC32_SKIP`, default `agg.,cam.`) are marked with
  `ggml_prec_set_src(r, GGML_PREC_F32, 1)` and drop back to the faster FP16
  accumulation inside the patch; the once-per-inference encoder/fusion/dense
  linears keep FP32 accumulation. Arms: `LOOPMAP_NO_CUDA_ACC32`,
  `LOOPMAP_CUDA_ACC32_SKIP=none` (no skip).

**Vulkan fast default**: `fa_acc32()` selects the f32acc flash-attention shader
(`ggml_prec_set_acc(dst, GGML_PREC_F32)`; arm `LOOPMAP_NO_FA_ACC32`, ~+1 ms;
the ME global block follows `fa_acc32()` too, with `LOOPMAP_NO_VK_ME_FA_ACC32`
for a ME-only OFF arm). In the generated fp16 shaders `f32acc` makes the
score/softmax `ACC_TYPE` float; the output accumulator `O_TYPE` stays
`FLOAT_TYPE` (`float16_t`) unless the parity profile's `GGML_VK_DISABLE_F16`
forces the all-float shader. `lin()` selects the f32acc coopmat pipeline for
the encoder's and camera head's F16 linears (`bb.` and `cam.` since the
camera-head fix below; arm `LOOPMAP_NO_VK_F16_ACC32`, `LOOPMAP_VK_F16_ACC32`
forces all, `LOOPMAP_VK_ACC32_PREFIXES` overrides the prefix list). Cost +5 ms
total.

Measured gate outcome (S=2, 336x512, f16 fast gate floors; same-binary knobs):

| config | fixed | adaptive | firing |
|---|---|---|---|
| CUDA pre-alignment | FAIL (pose 2.36e-2, c2w 1.02e-1, depth 2.47e-3, points 1.88e-1) | FAIL | FAIL |
| CUDA ACC32 all linears, F16 dst | PASS | FAIL (c2w 1.01e-1, depth 2.51e-3, points 2.71e-1) | PASS |
| CUDA ACC32 + exact encoder attn + F32 attn GEMMs (shipped) | PASS (sig 2.84e-3, pose 9.79e-3, c2w 2.13e-2, intr 1.31e-4, depth 6.67e-4, pts 3.36e-2) | PASS (sig 2.84e-3, pose 2.67e-3, c2w 2.67e-2, intr 2.40e-4, depth 6.30e-4, pts 6.83e-2) | PASS |
| Vulkan pre-alignment | FAIL (pose 2.61e-2, c2w 5.81e-2, intr 6.67e-4, depth 2.58e-3, pts 1.67e-1) | FAIL | FAIL |
| Vulkan encoder f32acc only | FAIL | FAIL | FAIL |
| Vulkan FA f32acc only | FAIL (intr 6.09e-4, depth 1.84e-3) | FAIL (sig 1.76e-2, depth 1.59e-3) | FAIL |
| Vulkan encoder f32acc + FA f32acc (shipped) | PASS (sig 3.31e-3, pose 8.11e-3, c2w 2.58e-2, intr 4.06e-4, depth 8.03e-4, pts 4.90e-2) | PASS (sig 8.06e-3, pose 4.88e-3, c2w 1.51e-2, intr 2.79e-4, depth 8.21e-4, pts 4.69e-2) | PASS |

**Cost and rejected alternatives** (fixed 11 passes, same binary, C++ only;
torch reference ~309 ms):

| arm / config | ms | verdict |
|---|---|---|
| CUDA base (pre-alignment) | 250.5 | 3 failing gate cells |
| CUDA encoder exact attn + ACC32 on all linears | 286.1 | gate-clean, +20.6 ms |
| **CUDA shipped (exact encoder attn + ACC32, skip `agg.,cam.`)** | **265.8** | **gate-clean, 1.16x torch** |
| CUDA exact attention everywhere + F32 attn GEMMs | 647.5 | gate-clean but 0.48x, rejected |
| Vulkan base (pre-alignment) | 285.5 | 6 failing gate cells |
| Vulkan f32acc on every F16 linear + FA f32acc | 353.3 | gate-clean but 0.87x, rejected |
| **Vulkan shipped (encoder f32acc + FA f32acc)** | **290.6** | **gate-clean, 1.06x torch** |
| Vulkan ACC32 all + FA32, alternative: `LOOPMAP_VK_SPLIT_K=2/8` | — | split-K 8 improves depth/points but pose/c2w stay over the floor; not a substitute for f32acc |

**Correction to the earlier record.** The 2026-12-13 note that
`LOOPMAP_F16_GEMM_ACC32=1` made "all three CUDA cells PASS" was only true for
`fixed` and `firing`; the `adaptive` cell failed there (c2w 1.010e-1, depth
2.514e-3, points 2.709e-1, `bench_latency_cuda_f16_fast_acc32.json` is that
pre-alignment arm). The shipped default above is the first configuration where
all three CUDA cells and all three Vulkan f16 cells pass with the f32 floors
unchanged.

### Camera-head exact-F32 fix (2026-12-15 evening)

**Symptom, exposed once the torch arm was precision-matched.** With torch
TF32 **off** (torch's own default `allow_tf32=false`, and the C++ exact-FP32
cuBLAS policy — see the policy fix below), the official 130-set torch arm
scores `pose_auc_5` **89.846** (it scores 86.462 with TF32 on; 28 of the 130
per-set AUCs flip between the two, and one 2-view set moves the mean by
0.154). Under that matched policy the C++ fast arms of the time sat ~3.2
points low: 86.615 (CUDA f16), 86.923 (CUDA q8_0), 86.308 (Vulkan f16),
87.538 (Vulkan q8_0), while the parity-profile C++ arm (~exact F32) scored
90.000. The earlier 86.462-torch table had masked the gap because both sides
were degraded in different places.

**Root cause.** The camera head (`cam.*` linears) was being downgraded by the
fast profile's GEMM policy on both backends:

* **CUDA:** the global `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16` knob set for the F16
  GEMM island applied to every cuBLAS call, including the camera-head linears,
  so they ran F16 compute instead of the FP32 the official model uses for its
  heads. The camera head is the final pose decoder, and `pose_auc_5` is a
  thresholded metric: its rounding moved enough 2-view sets across the 5°
  threshold to cost 3.2 points. The dense-head GEMMs were already F32 (its
  im2col/conv path is F32 and its weights are not in the F16-native prefix
  set).
* **Vulkan:** the fast-profile f32acc coopmat pipeline was enabled only for
  the encoder's `bb.` linears; `cam.` kept the f16acc coopmat pipeline.

**Fix (in `src/loopmap_graph.cpp`, no threshold touched).**

* CUDA fast: `cuda_f32_gemm_hit()` marks the camera-head (`cam.`) mul_mats with
  `ggml_prec_set_acc(r, GGML_PREC_F32)`. Patch 0005's rule lets an explicit
  `GGML_PREC_F32` request win over the env-wide `GGML_CUDA_CUBLAS_COMPUTE_TYPE`
  override, so those linears run the exact-F32 cuBLAS path (handle pinned to
  `CUBLAS_DEFAULT_MATH` by `LOOPMAP_CUDA_DISABLE_TF32`). Overrides/arms:
  `LOOPMAP_CUDA_F32_GEMM_PREFIXES` (comma list, `none` = off),
  `LOOPMAP_NO_CUDA_F32_HEAD` (same-binary OFF control). The `agg.` linears keep
  their FP16 accumulation; the camera head is decoded once at the end, so the
  weight conversion is paid once: same-binary `time_cli.py` at 11 fixed passes
  measured 274.0 ms (base) vs 275.3–278.2 ms (camera exact-F32 variants), i.e.
  at most ~1–4 ms and inside the same-session round noise.
* Vulkan fast: `vk_acc32_default_hit()` now defaults to `bb.` **or** `cam.`
  f32acc coopmat (`LOOPMAP_VK_ACC32_PREFIXES` overrides, `none` = off;
  `LOOPMAP_NO_VK_F16_ACC32` is the OFF arm). Cost inside the Vulkan
  round-to-round noise (298–304 ms at 11 passes).
* Both guards check `!opts.f32_accuracy`, so the parity profile's code path is
  unchanged.

**Precision-policy wiring fixed in the same pass.** `src/capi.cpp` now sets
`cuda_f32_accuracy = true, cuda_tf32 = false` independently of the graph
profile, matching the CLI (`src/cli.cpp` sets the same explicitly;
`--cuda-tf32` is the single explicit opt-in) instead of silently running TF32
in the C API fast arm. The accuracy drivers now default torch TF32 **off**:
`scripts/bench_tdx_wai.py` already did, and `scripts/bench_official_eth3d.py`
was switched to the same default (`--torch-tf32` reproduces the historical
timing-recipe arm); both record `torch_tf32` in the sidecar JSON and the
`.md` provenance line.

**Result.** The four fast-profile official ETH3D arms re-run with matched
precision (`--torch-no-tf32`, 2026-12-15 21:03-22:04, final binaries):

| arm | `pose_auc_5` torch / cpp | cpp − torch | max continuous \|diff\| | K_stop equal |
|---|---|---|---|---|
| CUDA f16 | 89.846 / 89.692 | −0.154 | 0.003089 (`pointmaps_inlier`) | 125/130 |
| CUDA q8_0 | 89.846 / 89.846 | 0.000 | 0.004147 (`ray_dirs_err_deg`) | 126/130 |
| Vulkan f16 | 89.846 / 89.692 | −0.154 | 0.003710 (`ray_dirs_err_deg`) | 126/130 |
| Vulkan q8_0 | 89.846 / 90.154 | +0.308 | 0.009175 (`ray_dirs_err_deg`) | 125/130 |

All four arms are within 0.31 points of the matched torch arm (net 0–2 sets
of the 130; per-set AUC is quantised to 20 points, so 8–11 sets flip in each
arm but the net is −1, 0, −1, +2 sets). The continuous metrics agree to
0.003–0.004 except Vulkan q8_0 `ray_dirs_err_deg` 0.0092. K_stop differs on
4–5 sets, by ±1 pass except set 55 where the C++ q8_0 runs to the 32-pass cap
(torch 18) and the f16 arms stop at 19. Gate fast after the fix: **21/21
PASS** (no threshold touched); `test_capi` passes on the tiny GGUF and on the
real `loopmap-f16.gguf` with `cuda fast` / `vulkan fast` (optional
`[device] [parity|fast]` arguments). The earlier 2026-12-15 01:xx official table and the
`tier_attribution.md` q8_0 rows (86.462-torch TF32-on, camera-head F16) were
the historical record of those sessions (all 130-set 2-view files were
deleted in the 2026-12-17 cleanup); the matched table above is the current
reading.

### q5_K: the tier's two extra passes, not its kernels

> Record of a removed tier: its support was deleted on 2026-12-14, so these
> numbers cannot be re-run without re-adding it. Kept as the evidence behind
> the decision.

q5_K is in the speed model as of 2026-12-14. What it costs per pass is settled
first: **all 459 quantized tensors of `loopmap-q5_K.gguf` match the F16 dequant
prefixes** (`bb.,agg.,cam.,fusion.` + `ne0 >= 64` + `.weight`), so zero of them
stay on a native integer path — the CLI logs `cuda dequant staging: 459 of 459
quantized tensors -> F16` and `vulkan dequant staging: 459 of 459 ...`. At run
time the tier therefore executes the *same* cuBLAS F16 / coopmat GEMMs as f16
and q8_0. Measured with both arms pinned to 11 passes
(`--max-steps 11`, `bench_latency_*_fast_fixed11.json`):

| arm | C++ ms @ 11 passes | ratio |
|---|---|---|
| CUDA f16 | 254.8 | 1.218x |
| CUDA q8_0 | 257.2 | 1.204x |
| **CUDA q5_K** | **255.0** | **1.214x** |
| Vulkan f16 | 289.2 | 1.074x |
| Vulkan q8_0 | 289.7 | 1.071x |
| **Vulkan q5_K** | **288.1** | **1.077x** |

At equal work the tier is inside 0.4 % of the other two on both backends — i.e.
q5_K costs nothing per pass.

What moves the default-rule total is the stopping decision. On the speed-bench
frames q5_K needs **13** passes where f16, q8_0 and the f32 reference need 11,
on both backends and under **both** kernel profiles (parity as well as fast), so
it is not an artefact of the F16 staging. It is the tier: hand torch the tier's
own dequantized weights and it stops at 13 too
(`quant_tier_probe_q5_K.json`: torch f32 11, torch+q5_K 13, C++ 13, signal max
rel 5.9e-2 against q5_K's own 1.7 signal tolerance). The tier-matched speed arm —
torch running those same weights, so both sides execute 13 passes — gives the
fair number for the tier: **1.217x (CUDA) / 1.074x (Vulkan)**, the same ratio the
f16 / q8_0 arms get. **So: q5_K's implementation is as fast as the other two
tiers; the 0.913x on Vulkan under the default rule is the price of two extra
passes that the tier's own rounding demands.**

Two things this does NOT say, kept honest:

* the gate frames do not expose the flip at all — on them q5_K's `K_stop`
  equals f16 / q8_0 in every mode (adaptive 8, fixed / firing 4) on all three
  backends and both profiles, which is why the matrix is 30/30. **The K_stop
  layer is input-dependent**, and one frame set is not enough to claim a tier
  never moves the stopping decision.
* no implementation lever can close the gap: the extra passes come from the
  weights, and every profile that could run them (C++ parity, C++ fast, torch f32
  with the same weights) agrees on 13.

All six previously reported arms were re-measured in the same session, so the
tables above are one window on one code state; the older numbers (252.0 / 252.0
/ 286.6 / 285.2 ms, then 253.4 / 254.0 / 296.4 / 287.2 / 288.5 / 337.7 ms) were
0.2-1.3 % faster in absolute terms and are superseded.

**`loopmap-q5_K.gguf` was deleted by another session at 2026-12-14 21:13**
(`models/MODEL_CARDS.md` now lists it under "Removed"), and this session then
removed the tier's support from the converter, the gate, the benchmarks and the
charts. Nothing here was reverted, and the q5_K rows above are a record of what
was measured while the file existed; reproducing them needs the outtype added
back to `scripts/convert_loopmap_to_gguf.py` first.

### q5_K on the official ETH3D bench: the accuracy is NOT aligned

> Record of a removed tier: its support was deleted on 2026-12-14, so these
> numbers cannot be re-run without re-adding it. Kept as the evidence behind
> the decision.

q5_K's speed is settled above; its accuracy is not, and the measurement says so
plainly. Same protocol as the four shipped arms — 130 sets × 2 views, 512×336,
seed 777, the FAST profile (`--cpp-fast`, i.e. the configuration the speed table
measures), against the official bf16 torch arm. (This table is the 2026-12-14
pre-alignment record; the shipped tiers were re-measured 2026-12-15 in "The
rest of the five-part gate" below.)

| arm | `pose_auc_5` torch / cpp | cpp − torch | max abs continuous diff |
|---|---|---|---|
| CUDA f16 (landed) | 86.462 / 86.462 | 0.000 | 1.03e-2 (`ray_dirs_err_deg`) |
| CUDA q8_0 (landed) | 86.462 / 86.923 | +0.462 | 4.8e-3 |
| **CUDA q5_K** | 86.462 / **81.231** | **−5.231** | **4.59e-2** (`ray_dirs_err_deg`) |
| Vulkan f16 (landed) | 86.462 / 86.615 | +0.154 | 2.6e-3 |
| Vulkan q8_0 (landed) | 86.462 / 86.308 | −0.154 | 4.4e-3 |
| **Vulkan q5_K** | 86.462 / **81.077** | **−5.385** | **4.14e-2** (`ray_dirs_err_deg`) |

**q5_K is not at the accuracy of the other two tiers**: it gives up 5.2-5.4
points of `pose_auc_5` and moves `ray_dirs_err_deg` by ~4.5e-2, where f16 and
q8_0 stay inside 0.5 points and 1e-2. The two backends agree with each other to
0.15 points, so this is the tier, not a backend.

**Where the 5 points come from — measured, not argued.** The same tier on the
PARITY profile is *worse*, not better: CUDA q5_K parity `pose_auc_5` **74.000**
(diff 12.462, `bench_official_eth3d_cuda_q5_K_parity.md`). The parity profile
leaves the q5_K weights native, so ggml-cuda's MMQ path quantizes the
ACTIVATION to q8_1 on top of the weight — the same second rounding that
motivated the F16 staging for q8_0 in the first place. The fast profile's F16
staging is therefore worth **+7.2 points** to q5_K, and the 5.2 points that
remain are the tier's own weight error, amplified by an aggregator that runs K
times. Nothing is left to fix in the C++ — see the tier attribution below,
which measures that directly instead of inferring it from the gate.

**What the 30/30 gate does not say.** The q5_K cells pass because their
tolerances are calibrated at ~3x that tier's own nine-cell floor (points 7.0,
pose_enc 2.0, signal 1.7). The gate is a regression gate for the tier, not an
accuracy claim, and a 5-point end-to-end AUC loss sits comfortably inside
tolerances that wide. q5_K should be read as "the K tier that does not flip
K_stop on the gate frames, at 861 MB", not as a drop-in for f16's accuracy.

**Provenance, because the bench's data source changed during this session.**
Another session replaced `third_party/mapanything-src` with a vendored copy
(`scripts/vendor/mapanything_min`) and rewrote `scripts/bench_official_eth3d.py`
at 15:37; the vendored sampling was corrected at 16:09-16:15. The torch
reference arm moved with it (86.462 → 89.846 → back to 86.462), which is why two
intermediate q5_K runs were discarded rather than landed. The final state is
verified equivalent to the landed evidence: a fresh CUDA f16 fast run on it
reproduces `bench_official_eth3d_cuda_f16.md` to every printed digit
(`pose_auc_5` 86.462 / 86.462, `ray_dirs_err_deg` diff 1.0273e-2), so the six
rows above are one code state.

### Tier attribution: the gap is the tier, not the C++

> **Current reading (2026-12-15 evening, `tier_attribution.md` "Current revision").**
> With torch TF32 off and the camera-head exact-F32 fix (the "Camera-head
> exact-F32 fix (2026-12-15 evening)" section above): torch f32-weights
> `pose_auc_5` 89.846; CUDA f16 89.692, Vulkan f16 89.692, CUDA q8_0 89.846,
> Vulkan q8_0 90.154. The re-run tier-matched q8_0 arms hand torch the
> dequantized q8_0 weights and return 90.000 on both backends: CUDA
> implementation −0.154 (one set), tier +0.154, total 0.000, K_stop 125/130;
> Vulkan implementation +0.154, tier +0.154, total +0.308, K_stop 124/130.
> Continuous metrics agree to ≤ 4.9e-3 (CUDA) / ≤ 9.9e-3 (Vulkan) on
> `ray_dirs_err_deg` and ≤ 1e-3 elsewhere; evidence
> `bench_official_eth3d_{cuda,vulkan}_q8_0{,_tiermatched}.md`.
>
> **Everything below this note is the 2026-12-15 01:49–02:51 historical record
> (torch TF32 on, camera head F16, torch reference 86.462).** Its f16/q8_0
> rows are superseded; its q5_K rows remain the removed-tier record.

The six-arm table above compares a quantized C++ model against an **f32** torch
model, so it cannot say whether a gap is the tier's rounding or something the
C++ does differently. The **tier-matched arm** settles it: torch is handed
exactly the weights the C++ tier loads (the dequantized tensors read back from
`loopmap-<tier>.gguf`), same bf16 autocast, same TF32, same stopping rule
(`bench_official_eth3d.py --torch-tier-gguf`). Then

```
cpp − torch(f32)  =  (cpp − torch(tier))  +  (torch(tier) − torch(f32))
                     \__ implementation __/     \__ the tier's rounding __/
```

`pose_auc_5`, 130 sets × 2 views, 512×336, seed 777:

| arm | torch arm | torch | cpp | implementation | tier | total | K_stop equal |
|---|---|---|---|---|---|---|---|
| **CUDA q8_0** | tier weights | 86.923 | 86.923 | **0.000** | +0.462 | +0.462 | 126/130 |
| **Vulkan q8_0** | tier weights | 86.923 | 87.538 | **+0.615** | +0.462 | +1.077 | 125/130 |
| **CUDA q5_K** | tier weights | 80.923 | 81.231 | **+0.308** | **−5.538** | −5.231 | 127/130 |
| **Vulkan q5_K** | tier weights | 80.923 | 81.077 | **+0.154** | **−5.538** | −5.385 | 127/130 |
| CUDA q5_K, FP32 accumulation | tier weights | 80.923 | 82.000 | +1.077 | −5.538 | −4.462 | 127/130 |
| CUDA q5_K, true-F32 | tier weights | 80.923 | 81.538 | +0.615 | −5.538 | −4.923 | 127/130 |
| Vulkan q8_0, parity | tier weights | 86.923 | 86.923 | 0.000 | +0.462 | +0.462 | 126/130 |

**The implementation term is zero or positive on every shipped arm.** CUDA q8_0
reproduces the tier-matched torch arm to every printed digit
(`86.923077 / 86.923077`, continuous metrics inside 1.5e-3), so the +0.462 it
shows against the f32 reference is the tier's own rounding and is a **gain**.
Vulkan q8_0 lands **+0.615 above** its tier-matched arm on the 2026-12-15
re-run (it was −0.615 before the fast-profile alignment). q5_K's 5.2-5.4 point
loss is likewise the tier: torch loses 5.538 points the moment it is handed
those weights, and the C++ then lands **above** it.

**The ±0.615 Vulkan q8_0 swing is metric resolution, not precision.** With 2
views the per-set AUC is quantised to 20 points, so one set crossing the
5-degree threshold moves the 130-set mean by 0.154; 0.615 is four such sets.
The continuous metrics do not order the arms the same way (`ray_dirs_err_deg`
diff is 5.7e-3 on fast vs 3.6e-3 on the parity arm that lands exactly on the
ceiling), so this is threshold placement, not precision. Per-set evidence:
`bench_official_eth3d_vulkan_q8_0_tiermatched.sets.json` and
`..._vulkan_q8_0_parity.sets.json`.

**Weight-space budget** (`scripts/weight_error_budget.py`, Frobenius-relative
to the f32 checkpoint, ggml's own C dequantizer):

| tier | quantized tensors | tier rounding | F16 staging adds | ratio | dequant cross-check |
|---|---|---|---|---|---|
| q8_0 | 459 | 5.811e-3 | 2.064e-4 | **0.0355** | `max\|gguf-py − ggml\| = 0` |
| q5_K | 459 | 3.806e-2 | 2.073e-4 | **0.0054** | `max\|gguf-py − ggml\| = 0` |

The F16 staging adds 0.54 % (q5_K) / 3.6 % (q8_0) of the tier's own weight
error, the error is uniform across modules (`agg` 3.73e-2, `bb` 3.88e-2, `cam`
3.60e-2, `fusion` 2.58e-2 for q5_K, no outlier tensor), every quantized tensor
has `ne0 >= 1024` so all 459 take the staging path, and gguf-py's independent
numpy dequantizer agrees with ggml's C routine **bit for bit**. Nothing in the
implementation accounts for a 5-point loss.

**Levers measured against the tier ceiling, and what they bought:**
FP32 accumulation (`LOOPMAP_F16_GEMM_ACC32=1`) 81.231 → 82.000 (+0.77) at
1.019x instead of 1.218x; true-F32 everywhere (F32-staged weights, F32 GEMM,
F32 attention, `LOOPMAP_CUDA_DISABLE_TF32=1`) 81.538 (+0.31). Both land *above*
the tier-matched torch arm and neither gets near the f32 reference. **No
implementation change closes the q5_K gap, and none was made**: the C++ is
already at its tier's ceiling.

**Cross-validation.** A fresh CUDA f16 fast run on this code state reproduces
the landed row to every printed digit (`bench_official_eth3d_cuda_f16_xval.md`:
86.461538 / 86.461538, `ray_dirs_err_deg` diff 1.0273e-2), and the tier-matched
torch arm returned 80.923077 in all four q5_K runs and 86.923077 in all three
q8_0 runs. Full write-up: the historical 130-set tier-attribution files
(`tier_attribution.{md,json}`) were deleted in the 2026-12-17 cleanup; the
removed-tier record is in `../../models/MODEL_CARDS.md`.

**Measurement configuration (timing vs accuracy).** The **timing** torch arm
runs the official timing configuration: bf16 autocast **and** TF32 for the FP32
ops, i.e. `loopmap-benchmark-memory --tf32`
(`loopmap/cli/benchmark_memory.py:72-74`, "enable CUDA matmul and cuDNN TF32
(used for README timings)"). Until 2026-12-14 `bench_latency.py` set only the
autocast, so the earlier table was measured against a torch arm that was not in
the official configuration. `bench_torch_loopmap.py` now has `enable_tf32()`
(default ON, `--no-tf32` opts out) and `bench_latency.py` records `torch_tf32`
in every JSON. **Accuracy** comparisons use the opposite default: torch
TF32 **off** (torch's own default `allow_tf32=false`, and matching the C++
cuBLAS handle pinned to exact F32 by `LOOPMAP_CUDA_DISABLE_TF32`). The earlier
accuracy scripts took TF32 on from the timing recipe by mistake; on the 130
ETH3D sets that moved torch `pose_auc_5` from 89.846 to 86.462 (28 per-set
flips) and was the larger half of the apparent C++ gap. `bench_tdx_wai.py` and
`bench_official_eth3d.py` now default torch TF32 off (`--torch-tf32` opts in
for reproducing the old timing-recipe arm) and record the flag.

**How much that mattered, measured rather than assumed.** Same-session
interleaved A/B of the torch arm alone (3 rounds, min-of-5, S=2 @ 336×512):
TF32 on 307.95 / 308.38 / 309.05 ms, TF32 off 311.03 / 311.04 / 312.26 ms —
TF32 wins 3/3 rounds and is worth **1.0 %** (min ratio off/on 1.0100, median
1.0086). An earlier estimate of 2–4 % was wrong for this workload: the model
runs under bf16 autocast, so few FP32 matmuls are left for TF32 to accelerate.
The old table was therefore optimistic by about 1 %, not 2–4 %.

**Why the CUDA arms moved so much (1.140x → 1.218x).** The previous table's
CUDA numbers were measured on a `build-cuda` binary that predated the
strided-Q/K/V change, so they did not contain it; Vulkan's did. The current
table is one code state on all six arms.

**The window was checked, not assumed.** The GPU is shared with an unrelated
display stack on this box, so every session ran under a sampler that recorded
utilisation, memory and the compute-process list once a second for the whole
run. In the 19-arm session (651 samples over 678 s) the only pid outside the
benchmark's own child range was the NX display process (4158, 500 MiB), no
foreign compute process appeared, 15 samples had no benchmark child at all, and
utilisation fell to 9 % in them. A second watcher sampled the same fields every
2 s for the whole attribution session and logged every write under the
repository: the only writes were this work's own. The stale gdb-driven tiny
model CLI on this box (pid 2889984, 0.0 % CPU, no GPU memory) is parked, not
running, and does not touch the GPU.
`benchmarks/results/bench_latency_{cuda,vulkan}_{f16,q8_0,q5_K}_fast{,_fixed11,_tiermatched}.json`
and `bench_latency_vulkan_q8_0_parity.json` are the evidence files.

### Strided Q/K/V: the first verification of it on CPU and CUDA was vacuous

The change was first reported as "bit-identical on all three backends". That
claim was only ever real on Vulkan. `build-cpu` and `build-cuda` still held
12-13 objects and did not contain the `LOOPMAP_NO_FA_STRIDED` switch at all, so
running them with and without the variable executed the same code and compared
equal trivially. Re-verified properly on 12-14 after rebuilding all three
backends (S=2 @ 336×512, real f16 checkpoint, fast profile, adaptive stopping):

| comparison | cpu | cuda | vulkan |
|---|---|---|---|
| new vs `LOOPMAP_NO_FA_STRIDED=1` | byte-identical | byte-identical | byte-identical |
| new vs the pre-change binary | byte-identical | byte-identical | byte-identical |
| `K_stop` | 11 | 11 | 11 |

All five output tensors (`pose_enc`, `depth`, `points`, `c2w`, `intrinsics`)
match bit for bit in every cell. The second row is what makes the earlier
evidence still valid: the TDX run and the pre-12-14 benches used the older
`build-cuda`, and its output is identical to the current binary's.

Where the time went, in the order the profile said it would:

| lever | result |
|---|---|
| `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16` + F16-native weight staging | CUDA f16 970.8 → 406.5 ms. ggml 1.2.0 derives the cuBLAS compute type from `src0`'s type and the f16 tier widens its weights to F32 at staging, so every linear silently ran the TF32 s1688gemm while torch runs bf16 on tensor cores. Both knobs are needed: the compute type alone is 460.8 ms, F16 staging alone is 1016.8 ms. |
| patch 0009 (CUDA norm block size) | CUDA f16 419.9 → 336.5 ms, q8_0 410.2 → 328.1 ms. Bit-exact (launch shape only). |
| patch 0010 (Vulkan norm block + split-K) | Vulkan NORM 9534 → 2396 us per pass; f16 567.0 → 466.1 ms. Bit-exact. |
| fused q/k/v (`qkv_fusion()`) | Vulkan 425.5 → 400.1 ms. |
| pre-halved rope tables (`rope_half()`) | CUDA 342.7 → 331.0 ms. |
| Vulkan quantized tiers dequantized to F16 | Vulkan q8_0 439.6 → 410.3 ms. |
| patch 0011 (Vulkan `NORM→MUL→ADD` fusion) | Vulkan f16 358.7 → 332.5 ms. Upstream Vulkan has no norm fusion at all, so every LayerNorm cost three full passes (192 MUL + 192 ADD per refine pass). Bit-exact against `GGML_VK_DISABLE_FUSION=1`. |
| patch 0012 (Vulkan split-K **factor** 2x → 4x) | Vulkan f16 304.5 → 282.7 ms, q8_0 304.4 → 283.5 ms. Patch 0010 picked the factor 2 without measuring it: 88 tiles on 128 cores is 1.375 waves at 2x, so the last wave is 27 % empty; 4x is 2.75 waves. fc2 (`m=1024 n=1378 k=4096`) 48.76 → 37.49 ms. Profile 1.042x (4/4 rounds), end-to-end interleaved 1.037x by min / 1.033x by median (6/6 rounds). **Not bit-exact** — split-K changes the summation order: 1.5e-6 / 2.7e-6 absolute under the parity profile, 2e-3 – 6e-2 under the fp16-accumulating fast profile. `K_stop` is 11 on both. Gate matrix re-run: parity 30/30, fast 24/30 with the same six failing cells. |
| strided Q/K/V into `ggml_flash_attn_ext` (no `permute`+`cont`) | Vulkan refine profile, same binary, controlled: CONT 3520 → 1296 dispatches and 22.74 → 8.72 ms, and the FA kernels themselves get faster (global 40.69 → 36.84 ms, frame 25.92 → 24.60 ms) because they read through strides instead of a fresh copy; refine total 344.94 → 329.44 ms = **1.047x** on the profile. End-to-end interleaved: 5/5 rounds won, 1.032x. `ggml_flash_attn_ext` only asserts `ggml_is_contiguous_rows(q)` plus `q->nb[1..3] % 16 == 0`, so the copy was never required. Arms: `LOOPMAP_NO_FA_STRIDED`, `LOOPMAP_NO_V_STRIDED` (V zero-copy off). |
| `ggml_rope_multi(VISION)` (`rope_native()`) | Vulkan 332.5 → 322.7 ms, CUDA 331 → 310 ms. Nine dispatches per rope call collapse to one; encode graph 2148 → 1236 nodes, refine 3467 → 2747. Verified on CPU against the table rope: depth maxdiff 1.4e-6. |
| LayerScale folded into the projection (`ls_fold()`) | Vulkan 322.7 → 304.5 ms. Deletes 96 multiplies per pass and makes `GEMM + bias` / `+ residual` two consecutive same-shape ADDs, which `ggml_vk_fuse_multi_add` collapses into one `MULTI_ADD` (48 per pass). **Vulkan only** — on CUDA the fold overflows, and not in the accumulator: `ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>` writes its result through an F16 temporary unless `prefer_f32_output` is set, which on cc 8.9 it is not, so the output is capped at 65504 while the fold multiplies it by a gamma of up to 51.3x. Worth only 0.9 % on CUDA, so it is off there. |
| CUDA quantized tiers dequantized to F16 at staging (`LOOPMAP_CUDA_F16_DEQUANT_PREFIXES`) | For ACCURACY, not speed. ggml-cuda's MMQ path quantizes the activation to q8_1 as well as the weight, so the q8_0 fast profile took a second rounding the parity profile does not: official bench `pose_auc_5` 80.77 vs torch 86.46 (historical TF32-on arm). Staging the weight as F16 routes the GEMM to the same cuBLAS F16 path the f16 tier uses: `pose_auc_5` 86.92 (diff 0.46) in that session; after the evening TF32-off/camera-head fix the q8_0 CUDA arm lands **89.846 vs torch 89.846** (`bench_official_eth3d_cuda_q8_0.md`). Cost on the final binaries: none measurable on CUDA (q8_0 270.6 ms vs f16 270.4 ms). |

Measured and rejected, with the reason: an F16 **activation** island
(`LOOPMAP_F16_ACT`, 506.7 vs 419.9 ms — `ggml_mul_mat`'s dst is always F32 and
`ggml_norm` is F32-only, so it costs 5808 casts against 3168); K/V rounded to
F16 before flash attention (`LOOPMAP_KV_F16`, slower on CUDA and inside the
noise on Vulkan); lowering the split-K **threshold** from k>=2048 to
k>=1024 so the proj GEMM gets split too (477.7 vs 466.1 ms — note this is a
different lever from patch 0012, which keeps the k>=2048 threshold and only
raises the factor);
flash-attn split-K (inside the noise); F16 weights with a **TF32** compute type
(`GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` + `LOOPMAP_F16NATIVE_PREFIXES`, gate-clean
but 659.1 ms = 0.470x); FP32 accumulation on **Vulkan**
(`LOOPMAP_VK_F16_ACC32`, 375.5 ms = 0.823x and it does not even fix the f16
gate cells).

## P2 — memory-efficient schedule (done)

Implemented in `src/loopmap_graph.cpp` against
`loopmap/models/memory_efficient_inference.py`:

* encode / fusion / frame blocks over chunks of **whole frames**
  (`chunk_tokens // Nagg` frames per chunk);
* global block in two phases: every token's normalized K/V first, then at most
  `chunk_tokens` queries at a time (attention, proj, ls1, residual, MLP, ls2,
  written back in place);
* register blocks still see every camera/register token at once;
* `retained_outputs`: `dense` (4 taps, all rows), `camera` (the final cached
  layer's camera/register rows only — the dense head is not run), `none` (no
  taps, no decode);
* host offload above `host_offload_above_patches`: x_0, the latent and the
  dense taps live in host memory and move to the device one frame chunk at a
  time; the stopping signal is then reduced on the host (same formula, so it
  matches the in-graph signal to rounding).

Evidence:

* `test_schedule_equivalence` (tiny f32): chunked vs plain pose 1.1e-8 /
  depth 1.2e-7 / points 2.4e-7 / signals 1.5e-8; chunked+offload identical;
  `retained_outputs=camera` reproduces the pose and keeps no depth;
  `retained_outputs=none` decodes no pass.
* real checkpoint, f16, S=2 @ 336×512, CPU, `chunk_tokens=512` (2 frame chunks,
  3 query chunks) with and without offload: **bit-identical** to the plain
  schedule (pose_enc / depth / c2w / intrinsics / points max_abs = 0).
* long sequence: **S=200 @ 336×512 on CUDA**, `chunk_tokens=8192` +
  `--host-offload-above-patches 0`: 1013 graphs, pool 1.58 GB, inference 59.3 s
  (encode 4.2 s, refine 51.2 s, decode 3.8 s), 17656 MiB peak GPU memory. The
  plain schedule OOMs at S=200 with **both** the parity and the fast profile,
  so the acceptance case ("plain OOMs, chunked runs") holds. torch
  `MemoryEfficientInference` at the same size: 25.6 s, 18858 MiB peak.
* two-sided table (`benchmarks/results/bench_memory.md`): C++ is slower
  than torch at every size measured (8/32/64 views) and uses more device memory
  at equal chunk size — the C++ inventory keeps its state in f32 and its
  static gallocr pool does not reuse memory as aggressively as torch's
  allocator.

Known limits, measured not assumed:

* the python default `chunk_tokens=65536` is 96 frames of DINOv3 activations
  per encoder chunk, which OOMs on 24 GB at 336×512; `8192` (12 frames) fits.
  The C++ chunk size therefore has to be chosen per resolution, unlike the
  python default.
* the K/V projection of a global block is not chunked (the plan's wording:
  "先投影+归一化全量 K/V"); its activations scale with the total token count.
* `retained_outputs=none` decodes nothing, so the CLI reports "no decoded pass"
  — that is the option doing its job, not a failure.

## P3 — sequence-parallel (done)

Implemented in `src/loopmap_graph.cpp` against
`loopmap/models/sequence_parallel_inference.py`: contiguous view split (earlier
ranks take the remainder), one backend + weight buffer + graph inventory per
rank, per-view work local, and exchanges only where views mix — global-block
K/V (per (owner, head) contiguous views), register-block and camera-head
gathers, local dense decode with the decoded maps gathered, and a stopping
signal reduced per rank and combined with the GLOBAL token counts.

Evidence:

* `test_schedule_equivalence`: the `sp(P=2)` arm now runs and matches P=1 to
  pose 1.1e-8 / depth 1.2e-7 / points 2.4e-7 on the tiny model.
* tiny, **P=3 over 3 views** vs P=1: pose 1.9e-8, depth 1.2e-7, points 2.4e-7,
  intrinsics exact.
* real f16 checkpoint, S=2 @ 336×512, **CPU P=2 vs P=1: bit-identical**
  (pose_enc / depth / c2w / intrinsics / points max_abs = 0, signals equal).
* real f16 checkpoint, **two backends on one RTX 4090** (P=2) vs single-backend
  CUDA: pose 4.8e-4, depth 6.5e-4, intrinsics 4.0e-3 (1.5e-5 rel), `K_stop`
  identical, deterministic across runs. That is inside the f16 gate floors and
  at the same level as the chunked-vs-plain difference on CUDA (the chunked
  schedule uses flash attention, the plain parity profile does not).
* the protocol is verified by construction too: disabling the K/V exchange or
  the register exchange moves the result by ~1.0 / ~0.25 in depth, i.e. the
  collectives are load-bearing.

Not measured: multi-GPU scaling (this box has one GPU), so the plan's
"缩放性能与显存门禁挂起至有第二张 GPU" stands.

Two limits of `test_schedule_equivalence` on the GPU backends, both re-measured
after the P1 patch stack and both **pre-existing** (they reproduce with every
patch control arm set to OFF, so they are not a patch regression):

* **CUDA + tiny model + `sp(P=2)` aborts** in `ggml-cuda/fattn.cu:926` (a shape
  constraint of the CUDA flash-attention kernel on the tiny model's head
  geometry). The *real* checkpoint runs the same path fine
  (`--sequence-parallel 2`, CUDA, `K_stop=11`, 11 executed steps), and the CPU
  SP arm is bit-level equal to P=1, so the protocol itself is verified; what is
  not verified is the tiny model's SP shape on CUDA.
* **Vulkan + `sp(P=2)` measures pose 1.9e-4 / depth 6.0e-4 / intrinsics 6.0e-3**
  against P=1, i.e. above the 1e-4 tolerance that test uses. That is the same
  magnitude as the CUDA two-backend result recorded above (4.8e-4 / 6.5e-4) —
  cross-backend f16 noise, not an SP protocol error. The test tolerance is
  calibrated on CPU and is too tight for a GPU SP arm; it was NOT widened to
  make the arm pass.

## P1 — ggml patch stack on v1.2.0 (done)

Thirteen levers (the original twelve `0001`…`0012` plus the 2026-12-16
`fa-f32acc` F32 VKQ flash-attention lever), each with a documented control arm
or measured A/B, shipped in **3 backend rollup files**
(`loopmap-ggml-cpu.patch`, `loopmap-ggml-cuda.patch`,
`loopmap-ggml-vulkan.patch`; the former per-lever files were folded into them
and removed) plus the non-lever `loopmap-ggml-alloc.patch` (shared-pool
per-chunk size query + explicit reserve). `bash scripts/verify_ggml_patch_stack.sh`
→ **`RESULT: PASS`** (4/4 applied, zero skipped, replay byte-identical to the
worktree, reverse back to pristine HEAD). Full table, A/B numbers and the
not-ported list: [`patches.md`](patches.md).

Same-binary A/B (`scripts/bench_patches.py`, S=2 @ 336x512, real f16, min-of-5;
this script/`patches_ab.json` covers the 7 S=2 plain-schedule levers 0002–0008 —
0001/0009/0010–0012 are in `patches.md`, and `fa-f32acc` is measured on the
long-sequence ME protocol by `bench_fa_f32acc_ab.py`):
the eight MVR ports are **bit-exact** and none moves `K_stop`. 0002 (conv_transpose
`k==s` direct gather) is the only real win among them at **1.041x**; 0003 / 0006 /
0007 measure neutral (0.992x / 1.003x / 1.004x) and 0004 / 0005 were inert in
that pre-alignment configuration because their code paths were not reached —
both proven by patch 0008's per-node profile and by ggml's own mul_mat dispatch,
not assumed. (0005 is **load-bearing on the fast profile since 2026-12-15**: its
ACC32 extension is what keeps the CUDA fast f16 cells gate-clean, see
"Fast-profile alignment" above.)
MVR 0013 (CPU conv_transpose GEMM) is **superseded**: 1.2.0 already implements
that op as a batched GEMM, so the patch no longer has a target.

Patches 0009 / 0010 / 0011 were written for LoopMap after the profile above said
the GEMMs were only half the problem. 0009 and 0010 change only the launch shape
(both bit-exact, 1.248x / 1.216x on their backends). 0011 fuses the Vulkan
`NORM → MUL → ADD` chain (1.079x); it carries `precise` qualifiers because the
fused variant is a separate SPIR-V module and the driver's contraction decisions
would otherwise differ, which is what makes fused and unfused bit-identical.

## The rest of the five-part gate (done)

| item | evidence |
|---|---|
| official ETH3D dense-n-view bench, both runtimes (retired) | `bench_official_eth3d.md` (deleted in the 2026-12-17 cleanup): 130 sets x 2 views, 512x336, seed 777, both sides f32; the 7 continuous metrics agree to <= 4.7e-4, `pose_auc_5` differs by 0.15 points. The plan's criterion is "both sides differ by < 1e-2": **the seven continuous metrics meet it, `pose_auc_5` does not** — it is a thresholded metric (a pose counts only if it is within 5 degrees), so one scene flipping across the threshold moves it by 0.15 points. `metric_scale_abs_rel` is N/A because LoopMap has no metric-scale head. Recorded as measured, not smoothed. |
| paper protocol (arXiv:2612.10865) | **Full 23-dataset paper aggregate not reproducible from public artifacts** (exact view selection unpublished; only 3 of 23 datasets have official MapAnything WAI test data). **Aligned check (2026-12-16, post-fix rerun of all seven TDX files with provenance)**: upstream-bit-identical WAI preprocessing for TAv2 WB (512x512/cov0.25/mask+percentile), ScanNet++ v2 (512x336/cov0.25/rendered_depth+nan_to_num) and ETH3D (512x336/cov0.025); the 10 paper count slots 2–128 are enumerated with the >=1/3-scene rule over all downloaded scenes (ETH3D 13, TAv2 WB 3, ScanNet++ 1; ETH3D skips 48/64/96/128 and records them in JSON `skipped_views`); adaptive 2–32, fixed K=4 and full 2–128 fixed K=1 runs with torch vs C++ CUDA/Vulkan. Still 1 paired set per (scene,count) and 23 datasets unavailable; the CUDA long-sequence flash-attn residual is fixed by the F32 VKQ accumulator (`fa-f32acc`), and the Vulkan ME global block follows `fa_acc32()` (F32 score/softmax shader; fp16 output accumulator stays `FLOAT_TYPE`) — see "Paper TDX large-scene dataset check (2026-12-16)" below. |
| real-scene reconstruction comparison | `recon_comparison.md` + `benchmarks/charts/recon_{depth,pointcloud}_comparison.png`: ETH3D `courtyard`, window [5,0], 512x336, avg_dis scale-aligned. AbsRel 0.007278 (torch) / 0.007247 (cpp), fscore 0.983082 / 0.982983, pose diff 0.0236 deg / 0.000333 m (the old `recon_metrics_comparison.png` from the retired 130-set table was deleted in the 2026-12-17 cleanup) |
| official ETH3D bench, **FAST profile** (the configuration the speed claim uses) | `bench_official_eth3d_{cuda,vulkan}_{f16,q8_0}.md` (130-set files deleted in the 2026-12-17 cleanup), produced with `--cpp-fast` so the C++ arm runs `--no-f32-accuracy`, i.e. the SAME profile `bench_latency.py` measures. 130 sets × 2 views, 512×336, seed 777, against the official bf16 torch arm with **TF32 off** (the accuracy default). Final 2026-12-15 evening run (camera-head exact-F32 fix): `pose_auc_5` torch **89.846** vs cpp **89.692 (CUDA f16) / 89.846 (CUDA q8_0) / 89.692 (Vulkan f16) / 90.154 (Vulkan q8_0)** — differences −0.154 / 0.000 / −0.154 / +0.308 points; max continuous |diff| 0.0041 (CUDA q8_0 `ray_dirs_err_deg`), 0.0031 (CUDA f16 inlier), 0.0037 (Vulkan f16 `ray_dirs_err_deg`), 0.0092 (Vulkan q8_0 `ray_dirs_err_deg`); K_stop equal 125/130, 126/130, 126/130, 125/130. The earlier 2026-12-15 01:49-02:25 table (torch 86.462 with TF32 on vs cpp 86.615 / 86.923 / 86.308 / 87.538, K_stop 124/123/123/122) was the pre-camera-head-fix / TF32-on record and is superseded; see "Camera-head exact-F32 fix (2026-12-15 evening)". Without `--cpp-fast` the script measures the PARITY profile, which is a different configuration and must not be quoted against the speed table |
| two-sided speed | Interleaved arms, S=2 @ 336x512, min-of-N x rounds, clocks sampled (`bench_latency*.json`, session 2026-12-15 22:56-23:01 on the final camera-head-fixed binaries; GPU guard: only NX display pid 4158 before/after). The requirement is "faster than the official pytorch-cuda arm" on **both** GPU backends and **both** shipped tiers, against the **official bf16 autocast** path (`loopmap/models/loopmap.py:552` — what `LoopMap.forward` actually runs on CUDA). The current two-protocol table is in "What was tried for speed" above. Adaptive: CUDA f16 1.144x, CUDA q8_0 1.142x, Vulkan f16 1.064x, Vulkan q8_0 1.059x; pinned to 11 passes: 1.142x / 1.141x / 1.063x / 1.057x, with 11 passes on both arms in every cell. **CPU: 27625.6 ms vs torch CPU 22328.1 ms = 0.808x** (torch has no Vulkan backend, so the Vulkan arm is measured against torch on CUDA; CPU torch is f32 math either way). CPU is recorded, not in the requirement. |
| fast-profile gate cells, shipped default | **21/21 PASS on the fast profile**, final run 2026-12-17T22:29:35+08:00 (tiny row honors `LOOPMAP_GATE_FAST`; evidence in `gate_fast/gate_matrix.md`, binaries cpu `23603af9…` / cuda `ce6dacd4…` / vulkan `b269f450…`). CUDA runs exact attention with FP32 GEMMs on the encoder blocks (24 blocks, once per inference), FP32 accumulation on the once-per-inference linears, keeps `agg.` on FP16 accumulation and runs the camera head (`cam.`) on exact F32 since the evening fix; Vulkan enables the f32acc coopmat pipeline for encoder (`bb.`) and camera-head (`cam.`) linears plus the f32acc flash score/softmax shader (the fp16 output accumulator remains `O_TYPE=FLOAT_TYPE`). No threshold was touched. Alternatives measured and rejected on speed: CUDA full F32 accumulation + exact attention everywhere 647 ms (0.48x); Vulkan f32acc on every linear 353 ms (0.87x); F16 weights with TF32 compute 659 ms (0.47x). Full table, the correction of the earlier ACC32 note and the camera-head root cause are in "Fast-profile alignment" / "Camera-head exact-F32 fix" above |
| gate matrix after P1/P2/P3 | 21 cells over the shipped set, re-run on all three backends with the **rebuilt** final binaries: **21/21 PASS** (the nine historical q5_K rows were deleted in the 2026-12-17 cleanup) |
| quantized-tier gate, tier-matched reference | `gate_quant_tier_matched.md`: **9/9 PASS** on the fresh landed q8_0 run (2026-12-15 22:35, final binaries; K_stop equal in all 9); the historical 18-row run with the removed q5_K rows was deleted in the 2026-12-17 cleanup. A fresh run defaults to `--tiers q8_0` |
| **multi-scene reconstruction alignment + replay GUI** | `recon_alignment.md` / `.json`: 13 ETH3D scenes × 6 views, torch vs `cpp-f16-cuda` / `cpp-q8_0-cuda` / `cpp-f16-vulkan` / `cpp-q8_0-vulkan`, every depth and cloud metric plus the direct arm-vs-arm rows and both arms' `K_stop` per scene. Viewer site: `benchmarks/recon_site` (one GLB per arm and per decoded pass). One click from a fresh clone: `../run_loopmap_recon.sh` |
| per-stage alignment (plan P0.3) | `stage_alignment.md`: **125/125 PASS** across token / rope / cached / camera / depth, 10 tensors bit-identical, every element count matching |
| paper TDX large-scene dataset check (aligned 2026-12-16, all sweeps re-run post-fix with provenance) | Official MapAnything WAI data (`facebook/map-anything-benchmarking`), all downloaded scenes through the paper count-slot 2–128 protocol and >=1/3-scene rule: ETH3D 13 scenes (14–76 frames, qualifies 2–32 = 66 sets/arm; 48/64/96/128 recorded in JSON `skipped_views`), TAv2 WB 3 scenes (DesertGasStation/OldScandinavia/PolarSciFi 226/718/532, all 10 counts = 30 sets/arm), ScanNet++ v2 1 scene (`95b9971d01`, 541, all 10 counts = 10 sets/arm); zero arm failures. Dataset preprocessing is bit-identical to upstream WAI classes (single-sample max diff 0.0 on images/depth/pose/intrinsics/pts3d/valid_mask/mask/flags). **Adaptive 2–32 (post-fix):** ScanNet++ K_stop 5/6 CUDA, 5/6 Vulkan, aggregate AUC@5 diff 0.124/0.014; TAv2 K_stop 14/18 both, aggregate AUC@5 diff 1.431/1.536 (OldScandinavia adaptive sensitivity). **Fixed K=4 (post-fix):** K 18/18 and 6/6; aggregate AUC@5 diff TAv2 0.022/0.008, ScanNet++ 0.036/0.001. **Full 2–128 fixed K=1 (post-fix):** TAv2 aggregate AUC@5 diff 0.003/0.269, ScanNet++ 0.032/0.017, ETH3D 0.184/0.032; zero failures. The CUDA long-sequence ME-flash drift is fixed by the F32 VKQ accumulator (`fa-f32acc`); Vulkan ME global follows `fa_acc32()` (score/softmax shader; fp16 output accumulator stays `FLOAT_TYPE`). Full tables and honest limits below. |

## Reconstruction alignment and the one-click replay GUI

`scripts/recon_alignment_loopmap.py` runs the official pytorch-cuda arm
(`LoopMap.forward`'s own bf16 autocast) and the C++ CLI on the real ETH3D WAI
test scenes, scores **every** reconstruction metric the repo already uses
(`recon_lib.py`), and exports the result as a replayable three.js site.
13 scenes × 6 views at 512×336, top-covisibility windows, C++ arms on the
shipped fast profile, ~3.5 min wall. Aggregate over the 13 scenes
(`recon_alignment.md`, per-scene numbers in `.json`):

| metric | torch | cpp-f16-cuda | cpp-q8_0-cuda | cpp-f16-vulkan | cpp-q8_0-vulkan |
|---|---|---|---|---|---|
| AbsRel | 0.008359 | 0.008385 | 0.008312 | 0.008432 | 0.008391 |
| SqRel | 0.008075 | 0.008233 | 0.008043 | 0.008304 | 0.008135 |
| RMSE | 0.040484 | 0.040959 | 0.040504 | 0.041076 | 0.040627 |
| RMSE-log | 0.021836 | 0.021861 | 0.021894 | 0.021901 | 0.021924 |
| d1 | 0.998184 | 0.998184 | 0.998187 | 0.998194 | 0.998182 |
| d2 | 0.999086 | 0.999096 | 0.999083 | 0.999095 | 0.999078 |
| d3 | 0.999563 | 0.999569 | 0.999563 | 0.999564 | 0.999563 |
| accuracy | 0.005481 | 0.005497 | 0.005462 | 0.005478 | 0.005461 |
| completeness | 0.150480 | 0.151687 | 0.151187 | 0.151802 | 0.151389 |
| chamfer | 0.077981 | 0.078592 | 0.078324 | 0.078640 | 0.078425 |
| fscore | 0.919082 | 0.918800 | 0.918862 | 0.919330 | 0.919177 |
| depth AbsRel vs torch | - | 0.000766 | 0.000847 | 0.000821 | 0.000806 |
| depth RMSE vs torch | - | 0.004231 | 0.003733 | 0.004167 | 0.003597 |
| cloud accuracy vs torch | - | 0.002740 | 0.002781 | 0.002785 | 0.002767 |
| cloud completeness vs torch | - | 0.115679 | 0.115468 | 0.115763 | 0.115464 |
| cloud chamfer vs torch | - | 0.059209 | 0.059125 | 0.059274 | 0.059115 |
| rotation vs torch (deg) | - | 0.026589 | 0.082431 | 0.023210 | 0.081726 |
| translation vs torch (m) | - | 0.001057 | 0.002101 | 0.001027 | 0.002097 |

Re-run 2026-12-15 22:09-22:13 on the camera-head-fixed final binaries (the
previous table was the pre-camera-head-fix default; only the rotation and
translation vs-torch rows moved). Against ground truth every C++ arm is within
7.3e-5 depth AbsRel of the torch arm and within 2.8e-4 fscore (CUDA f16); the
Vulkan arms moved closer to torch than before. The direct arm-vs-arm rows say
the same thing without ground truth in the loop: depth AbsRel ≤ 8.5e-4, cloud
chamfer ≤ 5.9e-2 in the scene's own scale, rotation ≤ 0.082 deg, translation
≤ 2.1e-3 m.

**`K_stop` is the one place the two runtimes part company**, exactly as the
gate already records for the official bench:

| arm | scenes with the same `K_stop` as torch |
|---|---|
| cpp-f16-cuda | 12 / 13 |
| cpp-q8_0-cuda | 10 / 13 |
| cpp-f16-vulkan | 12 / 13 |
| cpp-q8_0-vulkan | 11 / 13 |

`meadow` stops one pass earlier (5 → 4) on all four arms; q8_0 CUDA also moves
`electro` (5 → 4) and `kicker` (6 → 7); q8_0 Vulkan also moves `kicker`
(6 → 7). In all cases that scene's reconstruction metrics barely move — this is
the same input-dependent step function described in "No K-quant tier is supported"
above, not a precision collapse, and no tolerance was widened to hide it. Charts:
`benchmarks/charts/recon_align_{depth,cloud}_courtyard.png`.

The replay GUI reuses the repo's own viewer
(`loopmap/utils/viewer.html` + `loopmap.utils.visualization.reconstruction_scene`),
so there is no Gradio and no extra dependency: one GLB per arm and per decoded
pass, a step slider and Play, and pages that flip between torch and a C++ arm.
Site: `benchmarks/recon_site/{index,compare,replay_torch,replay_cpp-f16-cuda}.html`
with `glb/*.glb` (33 MB, git-ignored).

One click from a fresh clone:

```bash
./run_loopmap_recon.sh          # env → submodules → build → models → data → recon → GUI
./run_loopmap_recon.sh --check  # print the plan, execute nothing
```

Every stage is idempotent (skipped when its output already exists) and can be
skipped by hand (`--skip-env`, `--skip-submodules`, `--skip-build`,
`--skip-model`, `--skip-data`, `--skip-recon`, `--no-serve`). The script
creates `.venv-loopmap-recon` only when the current python lacks torch / gguf /
trimesh / imageio / matplotlib, derives the torch wheel index from `nvcc`, and
falls back to a CPU reference arm with a warning when the installed torch has no
CUDA.


## Paper TDX large-scene dataset check (aligned 2026-12-16)

The paper's TDX benchmark uses 23 datasets over the view counts
2,4,8,16,24,32,48,64,96,128. MapAnything's official benchmark release
(`facebook/map-anything-benchmarking`) publishes WAI-format test data for three
of them: ETH3D, ScanNet++ v2 and TartanAir v2 WB. This check now covers every
downloaded scene of those families at every paper view count:

* ETH3D: 13/13 downloaded scenes (14–76 frames); paper view-count rule
  qualifies 2–32 (66 scene/count pairs), skips 48–128;
* TAv2 WB: 3 of 5 hosted scene zips (DesertGasStation 226, OldScandinavia 718,
  PolarSciFi 532 frames); all 10 counts qualify;
* ScanNet++ v2: 1 of 30 hosted scene zips (`95b9971d01`, 541 frames); all 10
  counts qualify.

All arms get the exact same paired frames: official torch `LoopMap.forward`
(bf16 autocast, TF32 off), C++ CUDA and C++ Vulkan (`loopmap-cli`, tier
`loopmap-f16.gguf`, fast profile). Driver: `scripts/bench_tdx_wai.py`.

**Upstream dataset pipeline alignment.** The WAI dataset classes were
previously approximated; `WAIUnorderedDataset` now reproduces the upstream
MapAnything per-view pipeline exactly:

* TartanAir v2 WB (`TartanAirV2WBWAI`): 512x512 (`512_1_00_ar`),
  covisibility_thres 0.25, modality `depth` + `pred_mask/moge2`; depth
  nan_to_num, 95th-percentile outlier zeroing, non-ambiguous mask applied to
  the GT depth and carried through crop/resize (nearest), `is_synthetic=True`;
* ScanNet++ v2 (`ScanNetPPWAI`): 512x336, covisibility_thres 0.25, modality
  `rendered_depth`, depth nan_to_num;
* ETH3D (`ETH3DWAI`): 512x336 (`512_1_52_ar`), covisibility_thres 0.025,
  modality `depth`, no depth post-processing.

The TAv2 `pred_mask/moge2` binary-mask loader was added to
`scripts/vendor/mapanything_min/wai_min.py`. Single-sample comparisons against
the upstream classes in `/tmp/mvr_ref_pristine` (EXR reader monkeypatched)
give max abs diff **0.0** on images, depthmap, camera_pose, camera_intrinsics,
pts3d, valid_mask, non_ambiguous_mask and flags for all three datasets.

**Paper view-count rule (Appendix L).** The benchmark evaluates
`2,4,8,16,24,32,48,64,96,128` and skips a count when fewer than `1/3` of the
dataset's benchmark scenes have enough frames (`--min-scene-fraction`, default
1/3); skipped counts are recorded in the markdown/JSON (`skipped_views`).
ETH3D's scenes have 14–76 frames, so it evaluates 2–32 and skips 48–128 (the
paper's ETH3D Max. NN = 32 note); TAv2 WB and ScanNet++ evaluate all 10 counts.
`--scenes all` intersects the scene-list metadata with downloaded scene dirs
and reports missing scenes. The precision-policy/camera-head fixes recorded in
the previous revision of this section still apply (torch TF32 off by default,
explicit `--torch-tf32` opt-in, C API fast pins `cuda_tf32=false`).

**Protocol limits (honest).** Still not the full 23-dataset paper aggregate:

* the paper's exact view-selection algorithm is unpublished (the View
  selection subsection is empty in the published HTML); the official
  MapAnything random-walk covisibility sampler (seed 777) is used;
* 1 paired set per (scene,count) pair was run, not 14 (ETH3D's paper count is
  66 pairs x 14 = 924 image sets);
* the remaining 2 hosted TAv2 WB zips (17–19 GB each) and 29 hosted ScanNet++
  v2 zips were not downloaded (HuggingFace unreachable at run time; 260 GB
  free disk);
* the other 20 TDX datasets have no official MapAnything WAI benchmark release
  and need original-source downloads + the upstream `wai_processing`
  conversion.

Absolute TAv2 numbers are lower than the paper's TAv2 table because the sampled
wide-baseline sets are hard; this is a paired implementation check over the
complete view-count protocol on the available official data, not a paper-number
reproduction. `metric_scale_abs_rel` is N/A on both sides (LoopMap has no
metric-scale head).

### ScanNet++ v2, adaptive stopping (scene 95b9971d01; 6 sets)

`bench_tdx_scannetpp_matched.md` — upstream-aligned 512x336 / cov 0.25 /
rendered_depth + nan_to_num, torch bf16 autocast, TF32 **off**, default adaptive
stopping, vs C++ fast, post-fix rerun with provenance (2026-12-16):

| metric | torch | cpp-cuda | cpp-vulkan | \|cuda − torch\| | \|vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 90.4461 | 90.0633 | 90.0211 | 0.3828 | 0.4250 |
| pose_auc_5 | 95.1522 | 95.0286 | 95.1661 | 0.1236 | 0.0139 |
| pose_auc_30 | 99.0008 | 99.0717 | 99.0946 | 0.0709 | 0.0938 |
| pose_ate_rmse | 0.0027 | 0.0027 | 0.0027 | 0.0000 | 0.0000 |
| ray_dirs_err_deg | 0.1115 | 0.1107 | 0.1140 | 0.0009 | 0.0025 |
| depth_abs_rel | 0.0110 | 0.0110 | 0.0110 | 0.0001 | 0.0000 |
| depth_inlier_thres_103 | 0.9360 | 0.9349 | 0.9337 | 0.0011 | 0.0023 |
| pointmaps_abs_rel | 0.0150 | 0.0150 | 0.0151 | 0.0001 | 0.0001 |
| pointmaps_inlier_thres_103 | 0.9377 | 0.9369 | 0.9362 | 0.0009 | 0.0015 |

**`K_stop` is 5/6 equal for CUDA and 5/6 for Vulkan** (torch mean 11.500,
both C++ arms 11.333; the single -1 on both is the 24-view set: 18 vs 19).
Per view count 2/4/8/16/24/32 = 4/4/4/6/18/32 for both C++ arms; the 32-view
set runs to the cap on all arms. Aggregate dense metrics are within 1e-4
AbsRel (depth and pointmaps) and 0.0023 inliers; aggregate `pose_auc_5` is
within 0.12 points. Per-view max diffs: depth 0.0004, pointmaps 0.0003,
ray 0.0053/0.0129, `pose_auc_5` 0.52/0.71 (24-view threshold flip). The
pre-alignment file (`bench_tdx_scannetpp.md`, cov 0.025, no nan_to_num, TF32
on) is marked superseded.

### TartanAir v2 WB, adaptive stopping (3 scenes × 6 view counts = 18 sets)

`bench_tdx_tav2_wb_matched.md` — upstream-aligned 512x512 / cov 0.25 / depth +
TAv2 percentile+mask pipeline, same arms and TF32-off policy, default adaptive
stopping, post-fix rerun with provenance (2026-12-16):

| metric | torch | cpp-cuda | cpp-vulkan | \|cuda − torch\| | \|vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 73.4949 | 73.2779 | 73.8266 | 0.2170 | 0.3318 |
| pose_auc_5 | 86.2384 | 84.8072 | 84.7023 | 1.4312 | 1.5361 |
| pose_auc_30 | 90.8729 | 89.5721 | 89.5265 | 1.3008 | 1.3464 |
| pose_ate_rmse | 0.0408 | 0.0524 | 0.0504 | 0.0116 | 0.0096 |
| ray_dirs_err_deg | 0.2344 | 0.2266 | 0.2263 | 0.0078 | 0.0081 |
| depth_abs_rel | 0.0546 | 0.0804 | 0.0752 | 0.0258 | 0.0206 |
| depth_inlier_thres_103 | 0.6013 | 0.5894 | 0.5955 | 0.0119 | 0.0058 |
| pointmaps_abs_rel | 0.0975 | 0.1555 | 0.1547 | 0.0581 | 0.0573 |
| pointmaps_inlier_thres_103 | 0.6537 | 0.6328 | 0.6391 | 0.0209 | 0.0146 |

`K_stop` equal to torch: **14/18** (CUDA; `{-1:3, 0:14, +7:1}`) and **14/18**
(Vulkan; `{-7:1, -1:2, 0:14, +7:1}`); means 22.000 torch, 22.222 CUDA, 21.889
Vulkan. Per-view K_stop: 2 views all [27,5,5]; 4 views torch [7,32,5], CUDA
[6,32,5], Vulkan [6,25,5]; 8 views torch [14,32,7], CUDA [13,32,7], Vulkan
[14,32,7]; 16 views all 32; 24 views torch [32,25,13], CUDA/Vulkan [32,32,12];
32 views all 32. The residual adaptive difference is concentrated on the hard
OldScandinavia samples (16/24-view K_stop and threshold flips); the aligned
fixed-K=4 run below is the clean implementation check. The former
pre-alignment files (`bench_tdx_tav2_wb.*`, `bench_tdx_tav2_wb_f32ref.*`) are
marked superseded.

### Fixed K=4, aligned (TAv2 WB 18 sets; ScanNet++ 6 sets)

Fixed iterations are the clean implementation check (no stopping-rule
interaction). `bench_tdx_tav2_wb_fixed4.md` and
`bench_tdx_scannetpp_fixed4.md` use the aligned dataset pipeline, torch bf16
(TF32 off) vs C++ fast, post-fix rerun with provenance (2026-12-16):

| metric | TAv2 torch | TAv2 cuda | TAv2 vulkan | SN++ torch | SN++ cuda | SN++ vulkan |
|---|---|---|---|---|---|---|
| pose_auc_1 | 73.6950 | 73.0844 | 73.2664 | 90.9009 | 90.6299 | 90.2090 |
| pose_auc_5 | 83.6862 | 83.6640 | 83.6782 | 95.3532 | 95.3174 | 95.3523 |
| pose_auc_30 | 87.7817 | 87.8250 | 87.7917 | 99.0403 | 99.1250 | 99.1328 |
| pose_ate_rmse | 0.0661 | 0.0652 | 0.0658 | 0.0026 | 0.0026 | 0.0027 |
| ray_dirs_err_deg | 0.2596 | 0.2599 | 0.2626 | 0.1105 | 0.1106 | 0.1140 |
| depth_abs_rel | 0.1313 | 0.1190 | 0.1191 | 0.0110 | 0.0110 | 0.0111 |
| depth_inlier_thres_103 | 0.5775 | 0.5826 | 0.5831 | 0.9344 | 0.9333 | 0.9318 |
| pointmaps_abs_rel | 0.2298 | 0.2280 | 0.2309 | 0.0150 | 0.0152 | 0.0152 |
| pointmaps_inlier_thres_103 | 0.6178 | 0.6181 | 0.6197 | 0.9356 | 0.9347 | 0.9340 |

`K_stop` is fixed 4 on every set for every arm (18/18 TAv2, 6/6 ScanNet++).
TAv2 aggregate `pose_auc_5` diff is 0.02/0.01 points, `pointmaps_abs_rel`
0.0017/0.0011, `depth_abs_rel` 0.0124/0.0123 (the hard OldScandinavia samples
dominate per-view absolute metrics; neither runtime reconstructs them well).
ScanNet++ aggregate `pose_auc_5` diff is 0.036/0.001 points, dense AbsRel
≤0.0002 (per-view max depth 0.0004 / pointmaps 0.0003). The pre-alignment
`bench_tdx_tav2_wb_fixed4_f32ref.*` file is marked superseded.

### Full 2–128 view-count fixed K=1 sweeps

`bench_tdx_{tav2_wb,scannetpp,eth3d}_views2_128_k1.md` — torch bf16 (TF32
off) vs C++ fast CUDA/Vulkan, fixed 1 pass, memory-efficient schedule for
>=16 views, host offload above 65536 patches; the sweep enumerates the 10
paper count slots 2–128 through the >=1/3-scene rule. TAv2 WB (30 sets/arm)
and ScanNet++ (10) qualify all 10 counts; ETH3D's 13 scenes (14–76 frames)
qualify only 2–32 (66 pairs), while 48/64/96/128 are recorded in
`skipped_views` and not scored. All seven result files were re-run post-fix
with provenance (2026-12-16); zero failures on every scored set.

| dataset (scored sets/arm) | arm | pose_auc_5 | ray_dirs_err_deg | depth_abs_rel | pointmaps_abs_rel | K_stop |
|---|---|---|---|---|---|---|
| TAv2 WB 2–128 (30) | torch | 69.0793 | 0.4675 | 0.0893 | 0.1861 | 1/1 |
| | cpp-cuda | 69.0825 | 0.4645 | 0.0879 | 0.1914 | 30/30 |
| | cpp-vulkan | 69.3480 | 0.4642 | 0.0878 | 0.1917 | 30/30 |
| ScanNet++ 2–128 (10) | torch | 92.9072 | 0.1204 | 0.0101 | 0.0139 | 1/1 |
| | cpp-cuda | 92.8747 | 0.1222 | 0.0102 | 0.0141 | 10/10 |
| | cpp-vulkan | 92.8900 | 0.1237 | 0.0103 | 0.0141 | 10/10 |
| ETH3D 2–32 (66) | torch | 87.1169 | 0.2774 | 0.0178 | 0.0214 | 1/1 |
| | cpp-cuda | 86.9331 | 0.2733 | 0.0177 | 0.0212 | 66/66 |
| | cpp-vulkan | 87.1487 | 0.2726 | 0.0177 | 0.0212 | 66/66 |

**CUDA long-sequence flash-attention residual — root cause and fix (2026-12-16,
later).** The old pre-fix symptom was a CUDA-only drift at long key axes:
ScanNet++ per-view `ray_dirs_err_deg` 0.137/0.214/0.266 at 64/96/128 views vs
0.099/0.100/0.103 torch and 0.098/0.099/0.102 Vulkan; the full 2–128
`pose_auc_5` diff was 0.59 CUDA / 0.02 Vulkan, and TAv2 128 CUDA lost ~2.0
points against torch. A parity-profile rerun matched fast (ScanNet++ 128
`pose_auc_5` 93.49 parity vs 93.58 fast), which ruled out the fast profile and
the harness but did **not** identify the kernel site: both profiles call the
same flash kernel.

Root cause: the ME global block must stay flash (an explicit F32 softmax
materializes O(T·N) scores), and in ggml 1.2.0 the Turing/Ampere/Ada
`fattn-mma-f16` kernel's `T_C_VKQ` is a `half2` tile: `mma.sync ...
f16.f16.f16.f16` accumulates the softmax-weighted V sum, and the online-softmax
rescale is also applied in half, over the whole key axis. At N=133k keys this
is the drift; the F32→F16 Q/K/V conversion is not the dominant term: Vulkan
fast flash keeps F16 K/V and its fp16 shader's output accumulator stays
`FLOAT_TYPE` (f32acc changes score/softmax `ACC_TYPE`), yet tracks torch on
the measured TDX scenes; parity's `GGML_VK_DISABLE_F16` makes the whole
shader float.

Fix: `src/loopmap_graph.cpp` marks the ME global `ggml_flash_attn_ext` output
`GGML_PREC_F32` on CUDA (same-binary OFF arm `LOOPMAP_NO_CUDA_ME_FA_F32ACC`)
and follows `fa_acc32()` on Vulkan (`LOOPMAP_NO_FA_ACC32` /
`LOOPMAP_NO_VK_ME_FA_ACC32` = OFF). The ggml-cuda `fa-f32acc` lever
dispatches float-`T_C_VKQ` variants of the same MMA kernel (64×64, GQA=1,
`Q->ne[1] > 1`, maskless/no sinks/kv_rows/bias, `max_bias=0`,
`logit_softcap=0`, `cc >= Ampere`, query-length ncols1 16/32/64; unsupported
`GGML_PREC_F32` requests warn once and fall back; F16 inputs/flash retained,
F32 shared-memory combine gated on `use_f32acc` so the default AMD HIP float
`T_C_VKQ` keeps the upstream half combine allocation; no O(T·N) score
materialization). Direct kernel regression
`test_fa_f32acc` (new, all three backends): CUDA ON max abs 1.03e-4 vs exact
double, OFF 4.46e-2 (430x); small Q=8/16/17/20/32/33/40/64 cover the ncols1
variants and boundaries, decode Q=1 covers VEC; Vulkan fast ON/OFF 5.28e-3
(fp16 output accumulator, score path only; max diff 3.9e-3); CPU 5.19e-6.

Cost at S=128, 336×512, one pass, same-binary 3 interleaved rounds
(`scripts/bench_fa_f32acc_ab.py`, deterministic synthetic f32 frames; fixed-step
kernel timing is data-independent; `fa_f32acc_ab.json` / `fa_f32acc_vk_ab.json`):
CUDA ON 13.297/13.344 s (min/median) vs OFF 12.914/12.942 s = **+2.96% /
+3.11%** (ON faster 0/3 rounds); Vulkan ME ON 20.163/20.174 s vs OFF
20.332/20.349 s = **−0.83% / −0.86%** (ON faster 3/3; no measurable cost).
ncu profile (`fa_f32acc_profile.json`): f32acc 227 regs/thread, 25,600 B
dynamic shared (shared limit 2 blocks/SM, register limit 2), 0.899 ms, 189.1M
instructions vs default 204 regs/thread, 17,408 B (shared limit 3, register
limit 2), 0.893 ms, 185.7M instructions on the 8192-key test — occupancy is
2 blocks/SM (register-bound) in both, so no low-risk occupancy win remains;
the F32 accumulator instruction/register trade-off is accepted.

Fixed reruns (same frames): ScanNet++ 128 fast CUDA **96.3017 / 0.0997**
(torch 96.1983 / 0.1034; Vulkan 96.3189 / 0.1028), 96 fast CUDA **96.1798 /
0.0989** (torch 96.0965 / 0.1003; Vulkan 96.2281 / 0.0993); 128 parity CUDA
**96.3238 / 0.1015**; TAv2 128 fast CUDA **73.1586 / 0.4931** (torch 72.9462 /
0.4911; Vulkan 73.1266 / 0.4923). Same-binary OFF arms on the same ScanNet++
128 scene: CUDA OFF **93.5802 / 0.2660** (old bug reproduced), Vulkan ME ON
vs OFF **96.3189 / 0.1028** vs **96.3780 / 0.1024** (same-frame A/B; no cost,
tiny AUC/ray deltas). The full 2–128/2–32 K=1 aggregate above now reads TAv2
CUDA/torch 69.0825/69.0793, ScanNet++ 92.8747/92.9072, ETH3D
86.9331/87.1169; gates are 21/21 on both profiles (evidence in `gate/` and
`gate_fast/`) and `test_capi` passes cuda/vulkan fast and parity.

### Files and reproduction

```
scripts/fetch_tav2_wb_wai.py     # TAv2 WB scenes (default 3 of 5 hosted)
scripts/fetch_scannetpp_wai.py   # ScanNet++ scene 95b9971d01 (default 1 of 30)
scripts/bench_tdx_wai.py         # torch/C++ CUDA/C++ Vulkan, all metrics + K_stop;
                                  #  records provenance (UTC time, argv, git heads/dirty,
                                  #  CLI+GGUF sha256, env overrides, control arms)
scripts/bench_fa_f32acc_ab.py    # interleaved ON/OFF long-sequence timing -> fa_f32acc_ab.json / fa_f32acc_vk_ab.json
benchmarks/results/fa_f32acc_profile.json    # ncu kernel resource/occupancy comparison
benchmarks/results/bench_tdx_scannetpp_matched.md/.json       # adaptive 2–32 (rerun post-fix)
benchmarks/results/bench_tdx_tav2_wb_matched.md/.json         # adaptive 2–32 (rerun post-fix)
benchmarks/results/bench_tdx_scannetpp_fixed4.md/.json        # fixed K=4 (rerun post-fix)
benchmarks/results/bench_tdx_tav2_wb_fixed4.md/.json          # fixed K=4 (rerun post-fix)
benchmarks/results/bench_tdx_{tav2_wb,scannetpp,eth3d}_views2_128_k1.md/.json  # rerun post-fix
```

Verification entry points: `build-{cuda,vulkan,cpu}/bin/test_fa_f32acc <device>`,
`build-{cuda,vulkan}/bin/test_capi models/gguf/loopmap-f16.gguf <device> fast`,
`LOOPMAP_GATE_OUT=... bash scripts/e2e_gate_matrix.sh loopmap` and
`LOOPMAP_GATE_FAST=1 ...`, `bash scripts/verify_ggml_patch_stack.sh`,
`python3 scripts/bench_fa_f32acc_ab.py --device cuda|vulkan`. The gate matrix
writes its run timestamp, profile and CLI sha256 into `gate_matrix.md`.

The former pre-alignment files (`bench_tdx_tav2_wb.*`,
`bench_tdx_tav2_wb_f32ref.*`, `bench_tdx_tav2_wb_fixed4_f32ref.*`,
`bench_tdx_scannetpp.*`) are kept as the superseded comparison record and now
carry an in-file SUPERSEDED banner.
