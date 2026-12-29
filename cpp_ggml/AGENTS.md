# Agent guidelines — cpp_ggml (LoopMap on ggml v1.2.0)

The C++ side of LoopMap. The Python package in the repository root stays the
reference implementation: every numeric claim here is measured against it.

## Published artifacts

The shipped GGUFs are on Hugging Face, next to the other reconstruction models
this project is benchmarked against:

> <https://huggingface.co/Asher-1/multi_view_recon/tree/main>

`loopmap-f16.gguf` and `loopmap-q8_0.gguf` are published and byte-identical to
the local ones. `models/gguf/` is gitignored, so a fresh clone has **no** model
files — fetch them (`hf download Asher-1/multi_view_recon loopmap-f16.gguf
loopmap-q8_0.gguf loopmap-tiny-f32.gguf --local-dir models/gguf`) before
running any gate or bench.

`loopmap-tiny-f32.gguf` is a regression fixture, not an accuracy model: random
weights with a different head geometry. It is published so the tiny gate can run
without a torch env, and rebuilds in seconds with
`convert_loopmap_to_gguf.py --tiny`. Its `trunc_normal_` blocks depend on the
torch initializer stream, so the published fixture (built under an older torch)
does not match the current `make_tiny_model()` (root-caused 2026-12-17: the
170 differing tensors are exactly the `trunc_normal_` weights; kaiming/uniform
biases and aggregator weights match). The local fixture was rebuilt from the
current conftest with the converter; if the downloaded copy does not match
your torch's `make_tiny_model()`, rebuild it locally before running the tiny
gate row. The K-quant tiers (q6_K, q5_K) were
removed together with their converter / gate / benchmark support;
`models/MODEL_CARDS.md` records why they are not supported. The retired
130-set 2-view result files, the pre-unification 336x512 latency files,
`tier_attribution.*` and the q5_K evidence cells were deleted in the
2026-12-17 cleanup; sections below that cite them record historical
measurements only. Current accuracy headlines use the TDX-style ETH3D
multi-view protocol (`bench_multiview_fleet.py`, `fleet/README.md`); fleet
latency is `fleet/fleet_latency_unified.json` (MapAnything / Pi3X CUDA /
Vulkan C++ rows use the 2026-12-21 prior-mode latency files). MapAnything
and Pi3X are multimodal: their default comparison arms feed all available
GT priors (MapAnything rays + depth_along_ray + camera poses + metric scale;
Pi3X intrinsics + z-depth + camera poses) via the rebuilt C++ GGUFs/CLI
(`fleet/multiview/{mapanything,pi3x}_all_priors_*.json`); images-only and
GT-intrinsics arms are ablations in `fleet/prior_assisted/*.json`
(`bench_prior_assisted_torch.py`). The C++ multimodal runtime
(MapAnything / Pi3X: `--rays/--intrinsics/--depth/--depth-z/--poses/
--pose-quats/--pose-trans/--is-metric-scale`) emits the official output
contract; only MapAnything and Pi3X have a prior input path, the other
fleet models stay images-only.

## Iron rules

1. **The ggml worktree is the patch set.** Nothing in `third_party/ggml` may be
   edited by hand: every change is a `third_party/ggml-patches/*.patch` applied
   idempotently at configure time. The stack is three backend rollups
   (`loopmap-ggml-cpu.patch`, `loopmap-ggml-cuda.patch`,
   `loopmap-ggml-vulkan.patch`) plus `loopmap-ggml-alloc.patch` (shared
   gallocr per-chunk size query + explicit pool reserve); the former
   per-lever files were folded into them and removed.
   `bash scripts/verify_ggml_patch_stack.sh`
   must print `RESULT: PASS` (pristine export + full replay == worktree,
   reverse-apply returns to pristine, zero skipped patches).
2. **A gate FAIL is a bug until proven otherwise.** Fix the cause; never raise a
   tolerance to make a cell pass. A tolerance may only be set from a tier's own
   measured noise floor, with the measurement recorded next to it.
3. **Parity runs use the `--bin` feed.** stb's resampler is not PIL's BICUBIC.
   `--images` / `loopmap_run_images` default to the upstream `strict` mode
   (C++ port of `loopmap.inference.load_images`: JPEG APP1 / PNG eXIf EXIF
   orientation, first-image long-side grid with round-half-up patch multiples,
   1% aspect-ratio check, no crop/padding; `stretch` allows mixed ratios).
   `balanced` / `max_size` remain explicit legacy MapAnything/VGGT-style
   modes. The only numeric difference from the Python loader on the same grid
   is the stb-vs-PIL resampler (plus EXIF outside JPEG/PNG), so bit-exact
   comparisons still use `--bin` / `loopmap_run_frames`; every landed
   accuracy/speed number feeds `--bin` with frames from the Python loader.
4. **K_stop is discontinuous.** A gate that only compares tensors can miss a
   flipped stopping decision; the three layers in `scripts/cmp_gate_loopmap.py`
   (fixed-K numerics / K_stop equality / per-transition signals) exist for that.
5. **No environment variables for logic.** The C API and the CLI take explicit
   options; the few `LOOPMAP_*` variables that remain are A/B control arms
   (documented at their use site) or ggml's own backend knobs.
6. **A benchmark harness must never score a resource failure as an accuracy
   result.** A CLI that exits non-zero (OOM, a failed graph reserve, a missing
   file) says nothing about the implementation's accuracy. Scoring it with a
   `WORST` dictionary turns an infrastructure fault into a 0.0 / `inf` column
   that reads as a precision collapse — this happened twice on the TDX bench
   (16 views: 154/154 cpp sets OOM'd because the torch arm ran first in the
   same process; 32 views: one set OOM'd and alone dragged `ray_dirs_err_deg`
   from 0.13 to 2.27). `bench_tdx_eth3d.py` therefore runs the cpp arm
   **before** the torch arm (the CLI is a subprocess, so it returns every byte
   to the driver first) and counts a failed sample instead of scoring it; the
   per-view table carries a `scored` column and a `## Failures` section so the
   two arms' denominators stay visible.
7. **A speed arm on an adaptive model must record BOTH arms' pass counts.** A
   tier can need more passes than the reference on some inputs — measured
   2026-12-14 on the q5_K tier that was later removed: on the speed-bench
   frames it ran 13 passes where f16, q8_0 and the f32 reference ran 11, while
   on the gate frames the same tier did not flip at all. A ratio computed from
   totals alone then reports the tier's pass count as an implementation win or
   loss. `bench_latency.py` writes `executed_steps` **and**
   `torch_executed_steps` into every evidence file; the two equal-work
   protocols are `--max-steps N` (pin both arms) and `--torch-tier-gguf <gguf>`
   (torch runs the tier's own dequantized weights).
8. **An accuracy claim about a quantized tier must be split with a tier-matched
   arm.** "this tier loses N points of `pose_auc_5`" says nothing about the C++
   until torch has been handed the same weights. Measured 2026-12-15 evening on
   the official ETH3D bench (130 sets, torch bf16 autocast TF32 off, fast
   profile, camera-head fix): torch f32-weights 89.846, torch running the
   shipped q8_0 weights **90.000**, C++ q8_0 CUDA 89.846 (implementation
   −0.154 = one set, tier +0.154) and Vulkan 90.154 (+0.154 = one set); the
   historical 2026-12-14 TF32-on/camera-F16 run showed f32 86.462, torch+q8_0
   86.923, C++ 86.923 (implementation **0.000** on CUDA). The same split is
   what retired the coarser q5_K tier: torch handed those weights lost 5.538
   points on its own, so there was no implementation-side deficit to fix and
   no reason to ship it. `bench_official_eth3d.py --torch-tier-gguf <gguf>` is
   that arm and writes BOTH arms' per-set `K_stop` to `<out>.sets.json`;
   `scripts/weight_error_budget.py` does the same split in weight space. Read
   `models/MODEL_CARDS.md` (Removed tiers) and
   `benchmarks/results/gate_quant_tier_matched.md` before quoting a tier's
   accuracy, and never "fix" a tier gap by changing a threshold or a profile.
   **Name the profile with the number.** Those +0.308 / +0.154 are the FAST
   profile; under the exact-f32 parity profile q5_K's implementation term is
   **−6.923** (cpp 74.000 against the same tier-matched torch 80.923), because
   the tier inflates the stopping signal and 16 of 130 sets run one pass past
   the 0.2 cutoff into an overshoot.

## Patch table

The ids below are **lever ids**, not file names: they live inside
`loopmap-ggml-cpu.patch` (0007, 0008), `loopmap-ggml-cuda.patch` (0001–0005,
0009, `fa-f32acc`) and `loopmap-ggml-vulkan.patch` (0006, 0010–0012);
`loopmap-ggml-alloc.patch` adds a non-lever allocator helper
(`ggml_gallocr_get_chunk_sizes` / `ggml_gallocr_reserve_chunks`). The names in the first
column are the original per-lever file names (their files were folded into the
rollups and removed). The ids are what the control arms, `patches_ab.json` and
every per-lever number are keyed by, so they survive the rollup unchanged.

| lever | what | why |
|---|---|---|
| `0001-ggml-cuda-tf32-knob.patch` | `src/ggml-cuda/common.cuh`: read `LOOPMAP_CUDA_DISABLE_TF32` at cuBLAS handle creation and select `CUBLAS_DEFAULT_MATH` instead of the pinned `CUBLAS_TF32_TENSOR_OP_MATH` | ggml 1.2.0 **removed** its `GGML_CUDA_DISABLE_TF32` knob and pins every handle to TF32 (10-bit mantissa) while torch defaults to `allow_tf32 = false`. Without this patch CUDA F32 GEMMs are silently not torch-parity. A/B: run the same binary with and without the variable. |
| `0002-ggml-cuda-convt-ks-direct-gather.patch` | `conv2d-transpose.cu`: `k == s` → direct-gather kernel | the DPT head's two `ConvTranspose2d` are both `k == s`; measured **1.041x** end-to-end on CUDA, bit-exact. Arm: `LOOPMAP_NO_CONVT_KS`. |
| `0003-ggml-cuda-im2col-adjacent-iow.patch` | `im2col.cu/.cuh`: 4 adjacent `iow` per block, `s0 == 1` only | ported and bit-exact, but **neutral (0.992x)** at LoopMap's shapes — `IM2COL` is 0.1 % of the node time (patch 0008's profile). Arm: `LOOPMAP_NO_IM2COL_TP4`. |
| `0004-ggml-cuda-convt-gemm-ks2.patch` | `conv2d-transpose.cu/.cuh`: `k == s == 2` as 4 cuBLAS GEMMs | **inert in the shipped configuration**: it needs an F16 kernel and the builder stages conv_transpose weights F32. Both arms identical (1.005x, bit-exact). Arm: `LOOPMAP_NO_CONVT_GEMM`. |
| `0005-ggml-cuda-f16-gemm-fp32-accum.patch` | `ggml-cuda.cu`: `get_compute_type()` on the batched-mul-mat traits, plus the fast-profile extensions: `prefer_f32_output` when accumulating in F32, `GGML_PREC_F32` wins over the `GGML_CUDA_CUBLAS_COMPUTE_TYPE` override, per-dst FP16-accumulate opt-out via a src1 prec F32 marker | now **load-bearing on CUDA f16/q8_0 fast**: `configure_backend_env()` sets `LOOPMAP_F16_GEMM_ACC32=1`, and `lin()` marks the `agg.` linears with src1 prec F32 so the recurrent aggregator keeps the faster FP16 accumulation (`LOOPMAP_CUDA_ACC32_SKIP` overrides the list, `none` = all F32 accum); the `cam.` camera-head linears receive `GGML_PREC_F32` acc (env-exempt exact F32, see the camera-head fix below) and the `agg.,cam.` skip-list marker only applies to `cam.` when the fix is off via `LOOPMAP_NO_CUDA_F32_HEAD`. `LOOPMAP_NO_CUDA_ACC32` / `LOOPMAP_F16_GEMM_ACC32` are the OFF arms; `LOOPMAP_NO_F16_F32OUT` restores the F16 temporary destination. Measured: full F32 accumulation 286 ms vs skip-list 266 ms at 11 passes, both gate-clean. |
| `0006-ggml-vulkan-im2col-adjacent-ow.patch` | `ggml-vulkan.cpp` + `vulkan-shaders/im2col.comp` + **`ggml-vulkan-push-constants.h`** | bit-exact, **neutral (1.003x)** for the same reason as 0003. Arm: `LOOPMAP_VK_NO_IM2COL_TP4`. |
| `0007-ggml-cpu-im2col-row-split.patch` | `ggml-cpu/ops.cpp`: split im2col over output rows instead of IC | bit-exact, **neutral (1.004x)** at LoopMap's shapes. Arm: `LOOPMAP_NO_CPU_IM2COL_ROWSPLIT`. |
| `0008-ggml-cpu-perf-logger.patch` | `ggml-cpu/ggml-cpu.c`: per-node wall-clock logger | the diagnostic that explains the three neutral levers (`MUL_MAT` 57.5 %, `IM2COL` 0.1 %). Costs 4.8 % when on, off by default. Arm: `LOOPMAP_CPU_PERF_LOGGER`. |
| `0009-ggml-cuda-norm-block-size.patch` | `ggml-cuda/norm.cu`: pick the block size from the ROW width instead of from the fused-affine flag | the single largest win of the whole speed work. Upstream gives every fused norm 256 threads, so LoopMap's 64-wide per-head q/k LayerNorm (1056 calls per inference) runs with 192 of 256 threads idle. The kernel is untouched, only the launch shape, so the output is bit-identical. **CUDA f16 419.9 -> 336.5 ms, q8_0 410.2 -> 328.1 ms.** |
| `0010-ggml-vulkan-norm-block-and-splitk.patch` | `norm.comp` (`BLOCK_SIZE` overridable) + `vulkan-shaders-gen.cpp` (64/128/256 variants) + `ggml-vulkan-types.h` + `ggml-vulkan.cpp` (pipeline select by `ne00`; mul-mat split-K for the 88-tile hole; flash-attn split-K probe) | the Vulkan twin of 0009: `NORM` was 9534 us of a 39630 us refine pass with 512 invocations and nine barriers per 64-wide row; it is now 2396 us. The split-K branch covers `m=1024 n=1378 k=4096` (fc2), which is 8 x 11 = 88 tiles against 128 shader cores — past upstream's 2/3 cutoff but far from a full wave. Arms: `LOOPMAP_NO_VK_SPLIT_K`, `LOOPMAP_VK_FA_SPLIT_K` (probe, neutral). |
| `0011-ggml-vulkan-norm-mul-add-fusion.patch` | `norm.comp` (optional fused affine at bindings 2/3, `precise` on the row reduction) + `vulkan-shaders-gen.cpp` (four `norm_f32_mul_add*` variants) + `ggml-vulkan-types.h` + `ggml-vulkan.cpp` (pipeline select, `ggml_vk_norm_fused`, the `NORM_MUL_ADD` fusion pattern) | upstream Vulkan has **no** norm fusion at all (ggml-cuda has one in `fusion.cu`), so every LayerNorm cost three full passes over the tensor — 192 MUL + 192 ADD nodes per refine pass. **Vulkan f16 358.7 -> 332.5 ms.** The `precise` qualifiers (SPIR-V `NoContraction`) are load-bearing: the fused variant is a separate SPIR-V module, and without them the driver's contraction decisions differ, so fused and unfused are not the same number. With them the two are bit-identical (`GGML_VK_DISABLE_FUSION=1` A/B: depth maxdiff 0.0). |
| `0012-ggml-vulkan-split-k-factor.patch` | `ggml-vulkan.cpp`: the split-K **factor** of the 88-tile branch, 2x -> 4x | 0010 picked the factor 2 without measuring it: 88 tiles on 128 cores is 1.375 waves at 2x, so the last wave is 27 % empty; 4x is 2.75 waves. Fixed-step profile (`--no-adaptive --max-steps 11`, 4 interleaved rounds): fc2 `m=1024 n=1378 k=4096` 48.76 -> 37.49 ms, whole refine 283.5 -> 272.5 ms, 4/4 rounds won, **1.042x**; end-to-end interleaved 6/6 rounds, 1.037x by min. **Not bit-exact** — split-K changes the summation order: 1.5e-6 / 2.7e-6 absolute under the parity profile, 2e-3 – 6e-2 under the fp16-accumulating fast profile; `K_stop` 11 on both. Arms: `LOOPMAP_VK_SPLIT_K` (=2 restores the old default), `LOOPMAP_NO_VK_SPLIT_K` (=1). |
| `fa-f32acc` (LoopMap lever inside `loopmap-ggml-cuda.patch`) | `src/ggml-cuda/fattn-mma-f16.cuh`, `fattn.cu`, template instances `ncols1_{16,32,64}-ncols2_1`: `mma_tile_sizes_sel` selects a **float** `T_C_VKQ` tile when `ggml_flash_attn_ext` carries `GGML_PREC_F32`; query-length dispatch picks ncols1 16/32/64; F32 shared-memory combine; dedicated dispatch enum + alloc-size case | the upstream Turing/Ampere/Ada MMA kernel accumulates the softmax-weighted V sum **and its half-precision online-softmax rescale** in FP16 (`mma.sync ... f16.f16.f16.f16`), so long key axes drift even under the parity profile. The ME global block must stay flash (an explicit F32 softmax materializes O(T·N) scores), so the fix is an F32 VKQ accumulator, not exact attention. Dispatch boundary: `GGML_PREC_F32` on `ggml_flash_attn_ext` selects it only for head_dim 64 at Q/K/V, GQA=1, `Q->ne[1] > 1` (single-query decode stays on VEC), mask-free/no sinks/no kv_rows/no bias/no ALiBi/no softcap, Turing MMA available and `cc >= Ampere` (Turing ncols>32 has no device code); unsupported F32 requests warn once and fall back to the default kernel. The extra float shared-memory combine buffer/path is gated on `use_f32acc` so the default AMD HIP float `T_C_VKQ` keeps the upstream half combine layout/allocation. `src/loopmap_graph.cpp` marks the ME global flash output `GGML_PREC_F32` for CUDA; `LOOPMAP_NO_CUDA_ME_FA_F32ACC` is the same-binary OFF arm. Vulkan ME global follows `fa_acc32()` (`LOOPMAP_NO_FA_ACC32`, or `LOOPMAP_NO_VK_ME_FA_ACC32` for ME-only); in fp16 shaders Vulkan f32acc makes the score/softmax `ACC_TYPE` float while the output accumulator `O_TYPE` remains `FLOAT_TYPE` (float16_t), and parity's `GGML_VK_DISABLE_F16` switches the whole shader to float. ScanNet++ 128 target: CUDA **96.302 AUC@5 / 0.0997 ray_dirs_err_deg** vs same-binary OFF **93.580 / 0.2660** (torch 96.198 / 0.1034); cost +2.96%/+3.11% min/median and Vulkan ME A/B in `patches.md` (`fa_f32acc_ab.json`, `fa_f32acc_vk_ab.json`). |
| `w8a16-exact` (inside `loopmap-ggml-cuda.patch` + `loopmap-ggml-vulkan.patch`) | `src/ggml-cuda/ggml-cuda.cu`: `ggml_cuda_mul_mat` checks `LOOPMAP_CUDA_FORCE_CUBLAS` and routes `Q8_0` src0 to `ggml_cuda_mul_mat_cublas` before MMVQ/MMQ; exact W8A16 F32-scale dequant (`loopmap_dequant_q8_0_f32scale`, packed payload), dst-F16 MUL_MAT path (`dst_f16`), Q8_0 included in the FP16-accumulate skip marker, raw-F16 cast absorption + `loopmap_chain_kernel`/`loopmap_bias_gelu`/QKV fusion (`fusion.cu`: chain P1/P2/P3, FC1 bias+GELU+c16 vectorized, QKV norm+rope+bias+V, warp64 head_dim64 kernel, f16_kv K/V output); `softmax.cu` warp-chunked bit-exact kernel; `ggml-cuda.h` device F16-preference query; Vulkan `dequant_q8_0_scale.comp` (16 elements/thread, two 16-byte vector stores) + pipeline | resident W8A16 Q8_0 weights call the F32 per-row scale side tensor (not Q8_0's fp16 block scale) and use the same FP16-accumulate policy as the old staging path: resident vs oldstage is **bit-exact** on CUDA/Vulkan. `LOOPMAP_W8A16_MMQ=1` opts into native MMQ (comparison arm: 293.7 ms vs 198.7 ms exact on fixed-11 S=2 fast), `LOOPMAP_W8A16_CUBLAS=ON` pins exact, `LOOPMAP_W8A16_PACKED=0` / `LOOPMAP_W8A16_DEQUANT_STAGE=1` are A/B controls. Speed knobs: `LOOPMAP_NO_CUDA_F16_LINEAR`, `LOOPMAP_NO_CUDA_F16_RAW`, `LOOPMAP_QKV_WARP_OFF`, `LOOPMAP_NO_GELU_VEC2`, `LOOPMAP_NO_SM_FUSE`, `LOOPMAP_NO_FAST_SOFTMAX` (all verified bit-exact vs OFF). Same-protocol S=2 336x512 fast: C++ upstream-auto **182.4 ms** vs torch upstream default **188.6 ms** (`bench_latency_cuda_f16_upstream.json`, 1.034x; 10 adaptive passes both); fixed 11-pass CLI **198.7 ms** (old 317.4; Vulkan resident 451.9 -> 321.6 ms after vectorizing the exact dequant shader, bit-exact). |

Full table, A/B numbers, the not-ported list and the two facts that contradict
the plan's porting notes: `benchmarks/results/patches.md`.

`src/backend.cpp` sets `LOOPMAP_CUDA_DISABLE_TF32` (not the removed ggml
variable) plus `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` when `cuda_f32_accuracy` is
on, and unsets both for the TF32 arm.

## Speed work (the "faster than the official torch CUDA arm" requirement)

The plan's `>= 1.0x torch` target is met on **all four shipped arms** (CUDA f16 /
q8_0, Vulkan f16 / q8_0) under both protocols. Every number is the same
workload (S=2 @ 336x512) on the final binaries, measured by
`scripts/bench_latency.py`, which interleaves the two arms round by round so a
clock or thermal drift hits both equally. The torch arm runs the **official
timing configuration** — bf16 autocast AND TF32 for the FP32 ops
(`loopmap-benchmark-memory --tf32`); a same-session A/B puts TF32 at 1.0 % on
this workload, so an arm without it would inflate the ratio by about 1 %.

Two protocols, one session (2026-12-15 22:56-23:01 on the final
camera-head-fixed binaries, guard-verified: `nvidia-smi
--query-compute-apps` showed only the NX display pid 4158 before and after the
run); the full tables are in `benchmarks/results/STATUS.md`. Both
arms ran **11 passes** in every cell, so no ratio here hides a tier's pass
count. The tier-matched protocol (`--torch-tier-gguf`) still exists and its
landed f16 / q8_0 numbers from the 20:56 session are kept as the earlier
historical record; they were not re-measured in this session.

| arm | adaptive | pinned to 11 passes |
|---|---|---|
| CUDA f16 | 1.144x (270.4 ms) | 1.142x (270.9) |
| CUDA q8_0 | 1.142x (270.6 ms) | 1.141x (270.8) |
| Vulkan f16 | 1.064x (290.6 ms) | 1.063x (291.0) |
| Vulkan q8_0 | 1.059x (291.8 ms) | 1.057x (292.6) |

These are the 2026-12-15 22:56-23:01 session numbers after the fast-profile
alignment and the camera-head exact-F32 fix landed (see the gate paragraph
below); the alignment-only session measured 1.153x / 1.166x / 1.061x / 1.069x
adaptive at 268.5 / 265.2 / 291.1 / 289.4 ms, and the pre-alignment session
1.224x / 1.220x / 1.078x / 1.080x at 251.7 / 252.8 / 286.2 / 285.6 ms. All
four arms still clear 1.0x with 5.7-14.4 % margin.

The Vulkan **parity** profile is priced too: 1125.3 ms = **0.275x**, a 3.9x cost
— rejected. (It was once the only lever that moved Vulkan q8_0 onto its tier
ceiling; the aligned fast default now lands at 90.154 without it.)

**The removed q5_K tier cost nothing per pass; it cost two passes.** All 459
of its quantized tensors matched the F16 dequant prefixes, so none of them
stayed on a native integer path and at run time it executed the same cuBLAS F16
/ coopmat GEMMs as f16 and q8_0: pinned to 11 passes on both arms it measured
255.0 ms (CUDA) and 288.1 ms (Vulkan) against 254.8 / 289.2 for f16 — inside
0.4 %. What moved its default-rule total was the stopping decision: 13 passes
where the f32 reference needs 11, under both kernel profiles, on both
backends, and with torch running those same weights. No implementation lever
can close that: the extra passes come from the weights, which is why the tier
is gone. Evidence: `models/MODEL_CARDS.md` (Removed tiers) and
`benchmarks/results/gate_quant_tier_matched.md`.

The Vulkan margin is 7-8 %, up from 1.5 % before patch 0012. Re-measured
2026-12-14 with a per-second GPU sampler over the whole run: no foreign compute
process appeared inside any window and utilisation fell to 5 % between rounds.
Evidence: `benchmarks/results/bench_latency_{cuda,vulkan}_{f16,q8_0,q5_K}_fast.json`
plus the `_fixed11` and `_tiermatched` variants (those historical 336x512
files were deleted in the 2026-12-17 cleanup; current fleet latency is
`benchmarks/results/fleet/fleet_latency_unified.json`).

**The accuracy half of the same requirement is measured on the SAME profile.**
`scripts/bench_latency.py` runs the C++ arm with `--no-f32-accuracy`, so the
official ETH3D bench has to as well — `scripts/bench_official_eth3d.py
--cpp-fast` (without it the accuracy numbers describe the parity profile, which
is NOT the configuration the speed table measures). 130 sets x 2 views,
512x336, seed 777, against the official torch bf16 arm with **TF32 off** (torch's
own default and the C++ exact-FP32 cuBLAS policy; the earlier scripts took TF32
on from the timing recipe by mistake and that moved torch `pose_auc_5` from
89.846 to 86.462):

| arm | `pose_auc_5` torch / cpp | max abs metric diff | K_stop equal |
|---|---|---|---|
| CUDA f16 | 89.846 / 89.692 | 3.09e-3 (`pointmaps_inlier_thres_103`) | 125/130 |
| CUDA q8_0 | 89.846 / 89.846 | 4.15e-3 (`ray_dirs_err_deg`) | 126/130 |
| Vulkan f16 | 89.846 / 89.692 | 3.71e-3 (`ray_dirs_err_deg`) | 126/130 |
| Vulkan q8_0 | 89.846 / 90.154 | 9.18e-3 (`ray_dirs_err_deg`) | 125/130 |

Re-run 2026-12-15 21:03-22:04 on the final binaries with the camera-head
exact-F32 fix (below). The 2026-12-15 01:49-02:25 table (torch 86.462 with TF32
on vs cpp 86.615 / 86.923 / 86.308 / 87.538, K_stop 124/123/123/122) is the
pre-camera-head-fix record and is kept as history. All four current arms are
within 0.31 points of torch; per-set AUC is quantised to 20 points for 2 views
(one set = 0.154 on the mean) and 8-11 sets flip in each arm (net -1/0/-1/+2
sets); K_stop differs on 4-5 sets by +/-1 pass except the C++ q8_0 set 55 cap
(32 vs torch 18).

**Camera-head exact-F32 fix (2026-12-15 evening).** Once the torch arm was run
with TF32 off, the C++ fast arms sat ~3.2 points low on `pose_auc_5` (86.615
CUDA f16 / 86.923 CUDA q8_0 / 86.308 Vulkan f16 / 87.538 Vulkan q8_0 vs torch
89.846; the parity C++ arm scored 90.000). Root cause: the fast profile's GEMM
policy downgraded the final camera-head (`cam.*`) linears on both backends —
CUDA's global `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16` applied to them, and
Vulkan's `bb.`-only f32acc coopmat default left them on f16acc. Fix in
`src/loopmap_graph.cpp`: `cuda_f32_gemm_hit()` marks `cam.` mul_mats with
`ggml_prec_set_acc(r, GGML_PREC_F32)` (patch 0005 lets that beat the env-wide
compute-type override, so they run the exact-F32 cuBLAS path; arms
`LOOPMAP_CUDA_F32_GEMM_PREFIXES`, `LOOPMAP_NO_CUDA_F32_HEAD`; ~1-4 ms in
same-binary timing), and `vk_acc32_default_hit()` defaults to `bb.` or `cam.`
f32acc (`LOOPMAP_VK_ACC32_PREFIXES`, `LOOPMAP_NO_VK_F16_ACC32`; inside Vulkan
noise). Both guards check `!opts.f32_accuracy`, so parity is unchanged.
`src/capi.cpp` now pins `cuda_f32_accuracy = true, cuda_tf32 = false` independently
of the graph profile like the CLI (`--cuda-tf32` is the only opt-in), and both
accuracy drivers (`bench_official_eth3d.py`, `bench_tdx_wai.py`) default torch
TF32 off and record `torch_tf32`. Gate fast after the fix: **21/21 PASS** on
the final binaries. `test_capi` now takes `[device] [parity|fast]` (and
`LOOPMAP_TEST_DEVICE`/`LOOPMAP_TEST_FAST`), covers loop continuation
(`loopmap_run_frames_state`/`loopmap_resume_frames`/state file round-trip,
bit-exact vs an uninterrupted loop; the runtime also continues plain,
chunked/offload and SP schedules via `LoopMapState`), and passes on the real
`loopmap-f16.gguf` with `cuda fast` and `vulkan fast`; the other three C++
tests honor `LOOPMAP_TEST_DEVICE` (default CPU; the torch-reference parity
tolerance stays CPU-calibrated and was not widened, and the tiny model's
head geometry still hits ggml-cuda's flash-attn limit on CUDA memory-efficient
runs). The true multi-process `ParallelLoopMapper` path is now exposed by the
CLI as `--num-gpus P` (alias `--sequence-parallel-processes P`): rank 0 spawns
P-1 worker processes of the same binary, each rank owns one backend + weight
copy + view slice, and mixed-view slices travel through the loopback TCP
collectives in `src/sp_comm.{hpp,cpp}` (no NCCL/MPI dependency). `--device
cuda` maps rank r to `cuda:r` (P visible GPUs required), `--device cuda:0`
reuses one device for single-GPU protocol checks, `--device cpu` runs P CPU
processes; `--save-state`/`--resume-state`/`--continue-steps` work on the
rank-0 state. `tests/test_sp_dist.cpp` spawns a worker process and checks
bit-exactness against the in-process schedule; landed checks: CPU tiny P=2/3
max abs diff 0.0 and identical state bytes, real f16 CUDA/Vulkan two-process
runs on one RTX 4090 max abs diff 0.0 vs in-process SP. `--sequence-parallel
P` remains the in-process multi-backend schedule; scaling numbers for P
physical GPUs remain unmeasured on this single-GPU box.
The camera-head fix is why the current official table reads 89.7-90.2 instead
of 86.3-87.5; nothing else in the model changed.

**The removed q5_K tier was not at f16 / q8_0 accuracy, and that was a tier
property — measured, not argued.** It gave up 5.2-5.4 points of `pose_auc_5`
on both backends, and the tier-matched arm settled where the points went
(`benchmarks/results/tier_attribution.md` historical record; that 130-set
file was deleted in the 2026-12-17 cleanup): hand torch those weights
and it scores **80.923**, i.e. it loses the same 5.538 points on its own, while
the C++ came out **above** it. On the PARITY profile the same tier was worse
still (74.000), because the parity profile leaves its weights native and
ggml-cuda's MMQ then quantizes the activation to q8_1 as well. Its gate cells
never contradicted this: those tolerances were calibrated at ~3x the tier's own
nine-cell floor, wide enough to hold a 5-point end-to-end AUC loss. That is
why the tier is gone; `models/MODEL_CARDS.md` keeps the whole record. Those
numbers were measured in the pre-camera-head-fix, TF32-on session (torch
86.462) and remain valid as relative tier evidence.

**q8_0 tier matching.** In the same historical session the tier-matched arms
were CUDA q8_0 `86.923077 / 86.923077` (implementation 0.000, tier +0.462),
Vulkan q8_0 `86.923077 / 87.538462` (+0.615 implementation), and Vulkan parity
`86.923077 / 86.923077` (0.000). The 2026-12-15 evening re-run of the q8_0
tier-matched arms with torch TF32 off and the camera-head fix is recorded in
`benchmarks/results/bench_official_eth3d_{cuda,vulkan}_q8_0_tiermatched.md`
(deleted in the 2026-12-17 cleanup) and `STATUS.md`; the continuous-metric and K_stop comparisons there, not the
old 86.923 headline, are the current tier-ceiling check.

**Large-scene paper-dataset check (aligned 2026-12-16).** The paper's TDX
benchmark uses 23 datasets over view counts
2,4,8,16,24,32,48,64,96,128; MapAnything's official benchmark release
(`facebook/map-anything-benchmarking`) publishes WAI-format test data for three
of them: ETH3D, ScanNet++ v2 and TartanAir v2 WB. `scripts/bench_tdx_wai.py`
now reproduces the upstream WAI dataset classes' preprocessing exactly
(`WAIUnorderedDataset`: TAv2 WB 512x512/cov0.25/depth+`pred_mask/moge2` with
nan_to_num + 95th-percentile zeroing + non-ambiguous mask through crop/resize;
ScanNet++ 512x336/cov0.25/rendered_depth+nan_to_num; ETH3D
512x336/cov0.025/depth; binary mask loader in
`scripts/vendor/mapanything_min/wai_min.py`). Single-sample comparisons against
the upstream classes in `/tmp/mvr_ref_pristine` give max abs diff **0.0** on
images/depth/pose/intrinsics/pts3d/valid_mask/mask/flags for all three.
The paper view-count rule is implemented (`--min-scene-fraction`, default 1/3;
2–128 counts; skipped counts recorded): ETH3D 13/13 scenes qualify 2–32 (66
pairs) and skip 48–128; TAv2 WB 3 of 5 hosted scenes (226/718/532 frames) and
ScanNet++ v2 1 of 30 hosted scene (`95b9971d01`, 541) qualify all 10 counts.
All seven aligned result files were re-run on the post-fix binaries (CUDA
`d29bef95…` / Vulkan `16cf32fc…`) with provenance (2026-12-16 evening; zero
failures); the final review round rebuilt to CPU `c0c33d4d…` / CUDA
`c0201dc6…` / Vulkan `f0aa02af…` (AMD-HIP-only combine gating, atomic warning
wording, equivalent `fa_acc32()` helper reuse on Vulkan ME, test hardening)
and re-verified 21/21 gate on both profiles, four `test_capi` profiles and
`test_fa_f32acc` on all three backends. Adaptive ScanNet++ K_stop 5/6
both C++ arms, aggregate AUC@5 diff 0.124/0.014; TAv2 K_stop 14/18 both,
aggregate AUC@5 diff 1.431/1.536 (OldScandinavia adaptive sensitivity); fixed
K=4 K 18/18 and 6/6, aggregate AUC@5 diff TAv2 0.022/0.008, ScanNet++
0.036/0.001; full 2–128/2–32 K=1 aggregate AUC@5 diff TAv2 0.003/0.269,
ScanNet++ 0.032/0.017, ETH3D 0.184/0.032. The sweep enumerates the 10 paper
count slots through the >=1/3 rules; ETH3D qualifies 2–32 and records
48/64/96/128 in `skipped_views`.
**CUDA long-sequence
residual — root cause found and fixed (2026-12-16, later):** at >=96 views on
ScanNet++/TAv2 the ME global block's `ggml_flash_attn_ext` was not just
rounding F32 Q/K/V to F16. The Turing/Ampere/Ada MMA kernel's VKQ accumulator
is a `half2` tile, so the softmax-weighted V sum and its online-softmax rescale
accumulate in FP16; at N=133k keys that drifts (ScanNet++ 128 old: AUC@5 93.58
fast / 93.49 parity vs torch 96.20, Vulkan 96.38). The parity rerun matched
fast because both profiles run the same kernel, not because the fast profile
was innocent. Vulkan's fast flash keeps F16 K/V and its fp16 shader's output
accumulator stays `FLOAT_TYPE` (float16_t) while `f32acc` changes the
score/softmax `ACC_TYPE`; it tracks torch on the measured TDX scenes, so the
remaining F32→F16 Q/K/V term is not dominant. `src/loopmap_graph.cpp` now marks
the ME global flash output `GGML_PREC_F32` on CUDA (`LOOPMAP_NO_CUDA_ME_FA_F32ACC`
= OFF) and follows `fa_acc32()` on Vulkan (`LOOPMAP_NO_FA_ACC32` /
`LOOPMAP_NO_VK_ME_FA_ACC32` = OFF), while ggml-cuda's `fa-f32acc` lever selects
a float VKQ accumulator with F16 inputs/flash and ncols1 16/32/64 query tiles.
Post-fix reruns: ScanNet++ 128 CUDA **96.302 AUC@5 / 0.0997 ray** (torch
96.198 / 0.1034; Vulkan 96.319 / 0.1028), 96 CUDA **96.180 / 0.0989** (torch
96.097 / 0.1003; Vulkan 96.228 / 0.0993); TAv2 128 CUDA **73.159 AUC@5 /
0.4931** (torch 72.946 / 0.4911; Vulkan 73.127 / 0.4923). The same-binary OFF
arm returns to the old ScanNet++ 128 drift (~93.58 / 0.2660). Direct kernel regression:
`build-cuda/bin/test_fa_f32acc cuda` gives ON 1.03e-4 vs exact double, OFF
4.46e-2 (430x); `scripts/bench_fa_f32acc_ab.py` records the long-sequence
same-binary timing in `benchmarks/results/fa_f32acc_ab.json` and
`fa_f32acc_vk_ab.json`, with ncu resource metrics in `fa_f32acc_profile.json`
and dispatch/profile notes in `patches.md`. Parity-profile 128 evidence is in
`STATUS.md`.
**Still not the paper table:** exact view selection is unpublished, 1 paired
set per (scene,count) was run instead of 14 (ETH3D paper = 924 sets), the other
2 hosted TAv2 WB zips and 29 ScanNet++ zips were not downloaded (HF unreachable;
260 GB free disk), and the other 20 TDX datasets have no official MapAnything
WAI release. `src/capi.cpp` keeps exact-FP32 CUDA GEMM math independent of the
graph profile; `test_capi` passes on tiny and real `loopmap-f16.gguf` `cuda
fast`/`vulkan fast`. Details: `benchmarks/results/STATUS.md`.
Loop continuation (`return_state` / `resume` / `continue_loop`) is exposed via
`LoopMapState`/`run_state`, the C API state functions and CLI
`--save-state`/`--resume-state`/`--continue-steps`.

The internal per-pass gate is **21/21 PASS on both profiles** over the shipped
set: the parity profile (`scripts/e2e_gate_matrix.sh loopmap`) and the fast
profile (`LOOPMAP_GATE_FAST=1`, the configuration `bench_latency.py` and the
official `--cpp-fast` bench measure). The six f16 GPU fast cells used to fail
because the flash kernels round Q/K/V to F16; the shipped fast default now
fixes that at the source (details in `STATUS.md` "Fast-profile alignment"):
CUDA runs exact (mul_mat/softmax) attention with FP32 GEMMs on the 24 encoder
blocks (`exact_attn_here`, ~+13 ms), keeps FP32 accumulation (patch 0005) on
the once-per-inference linears, keeps the recurrent `agg.` linears on FP16
accumulation and runs the camera head (`cam.`) on exact F32 (`cuda_f32_gemm_hit`,
2026-12-15 evening); Vulkan selects the f32acc coopmat pipeline for the encoder
(`bb.`) and camera-head (`cam.`) linears and the f32acc flash score/softmax
shader (`fa_acc32`, ~+5 ms total; the fp16 shader's output accumulator stays
`FLOAT_TYPE`, and parity's `GGML_VK_DISABLE_F16` makes the whole shader float).
No threshold was touched. The ME global flash
block additionally sets `GGML_PREC_F32` (CUDA routes it to the fa-f32acc F32
VKQ-accumulator MMA variant; Vulkan follows `fa_acc32()` for the F32
score/softmax shader); the S=2 gate uses the plain schedule, but the full
matrix was re-run after that change and remains **21/21 on both profiles**
(final 2026-12-17 evening build: parity 22:26:42 / fast 22:29:35,
cpu `23603af9` / cuda `ce6dacd4` / vulkan `b269f450`, schedule gate 24/24
22:23:34; the earlier schedule-pass build ran parity 14:16:55 / fast 14:19:44
with cpu `f3fd1440` / cuda `286ad1da` / vulkan `49c23220`),
and `test_fa_f32acc` covers the 64-dim maskless GQA=1 kernel directly. Measured arms are
documented in `STATUS.md` (full F32 accumulation everywhere: 286 ms CUDA /
353 ms Vulkan; exact attention everywhere: 647 ms — all gate-clean but rejected
on speed).

What actually moved the needle, in the order the profile said it would:

1. **F16 GEMM island** (`f16_gemm()` in `src/loopmap_graph.cpp`). ggml 1.2.0
   derives the cuBLAS compute type from `src0`'s type, and the f16 tier's
   weights are widened to F32 at staging so the tier stays bit-identical to
   f32 — which silently routes every linear to the TF32 s1688gemm while torch
   runs bf16 on tensor cores. Two knobs, and **both are needed**:
   `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16` (set by `configure_backend_env()`) and
   F16-native weight staging (`f16_native_prefixes()`). CUDA f16 970.8 ->
   406.5 ms. `LOOPMAP_F16_GEMM_ACC32` (patch 0005) is used selectively since
   2026-12-15: the once-per-inference linears (encoder, fusion, dense head)
   accumulate in FP32, the recurrent `agg.` linears keep FP16 accumulation,
   the camera head runs exact F32 (`cuda_f32_gemm_hit`, evening fix), and the
   encoder's attention runs exact F32 GEMMs — see the gate paragraph above and
   `STATUS.md`.
2. **patch 0009 / 0010** (norm block size). See the patch table.
3. **Fused q/k/v** (`qkv_fusion()`): three GEMMs of width C become one of width
   3C, built once at staging, never inside a graph. The fused shape is 24 x 11
   tiles against 8 x 11, so it fills a wave the three separate calls never do.
   Vulkan 425.5 -> 400.1 ms; CUDA neutral (its GEMMs were already saturated).
4. **Pre-halved rope tables** (`rope_half()`): `rope_apply` needs only the first
   `dh/2` columns of each row, so staging them directly removes two of the four
   `cont()` calls of every rope call. CUDA 342.7 -> 331.0 ms.
5. **Vulkan quantized tiers dequantized to F16** (`LOOPMAP_VK_DEQUANT_PREFIXES`,
   default `bb.,agg.,cam.,fusion.`): ggml-vulkan's quantized mul_mat runs an
   integer dot product that is 2.8x slower than the coopmat F16 path the f16
   tier gets. Vulkan q8_0 439.6 -> 410.3 ms.
6. **patch 0011** (Vulkan `NORM -> MUL -> ADD` fusion). Upstream Vulkan has no
   norm fusion at all, so every LayerNorm cost three full passes over the
   tensor: 192 MUL + 192 ADD nodes per refine pass. Vulkan 358.7 -> 332.5 ms.
7. **`ggml_rope_multi(GGML_ROPE_TYPE_VISION)`** (`rope_native()`): LoopMap's 2-D
   axial rope IS ggml's VISION rope with sections `{D/4, D/4, 0, 0}` — same
   NEOX pair order, `theta_j = pos * 100^(-2j/n_dims)` reproduces
   `periods_j = 100^(2j/(D/2))`, and the checkpoint's F16-rounded periods ride
   in the `freq_factors` tensor. Nine dispatches collapse to one per rope call
   (encode graph 2148 -> 1236 nodes, refine 3467 -> 2747). Vulkan 332.5 ->
   322.7 ms, CUDA 331 -> 310 ms. Verified on CPU against the table rope:
   depth maxdiff 1.4e-6, c2w 9.4e-7. `LOOPMAP_NO_ROPE_NATIVE` is the A/B arm.
8. **LayerScale folded into the projection weights** (`ls_fold()`): `ls1.gamma`
   / `ls2.gamma` are per-OUTPUT-channel vectors, so `W'[i,j] = W[i,j]*g[j]` and
   `b'[j] = b[j]*g[j]` is exact algebra. That deletes 96 full-tensor multiplies
   per pass AND turns `GEMM + bias` / `+ residual` into two consecutive
   same-shape ADDs, which `ggml_vk_fuse_multi_add` collapses into one
   `MULTI_ADD` dispatch (48 per pass). Vulkan 322.7 -> 304.5 ms. The bias
   operand is a `ggml_view_4d` with the output shape and `nb1=nb2=nb3=0` so it
   passes `ggml_are_same_shape` while still indexing as a broadcast.
   `LOOPMAP_NO_LS_FOLD` is the A/B arm.
   **Vulkan only.** On CUDA the fold overflows, and not in the accumulator:
   `ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>` writes its result through an
   F16 temporary (`dst_temp`, `cu_data_type = CUDA_R_16F`) unless
   `prefer_f32_output` is set, which on cc 8.9 it is not — so every F16-compute
   GEMM output is capped at 65504. Folding multiplies the projection output by
   gamma, and this checkpoint's gammas reach 51.3x, so the folded GEMM goes to
   inf where the unfolded one never does. `LOOPMAP_F16_GEMM_ACC32` does not
   rescue it (FP32 accumulation, F16 output). It cost only 0.9 % on CUDA
   (266.4 -> 268.8 ms), so it is simply off there; `LOOPMAP_CUDA_LS_FOLD`
   re-enables the broken path for the A/B record.
9. **CUDA quantized tiers dequantized to F16 at staging**
   (`LOOPMAP_CUDA_F16_DEQUANT_PREFIXES`, default `bb.,agg.,cam.,fusion.`,
   `LOOPMAP_NO_CUDA_DEQUANT` = off). This one is for ACCURACY, not speed.
   ggml-cuda's MMQ path quantizes the ACTIVATION to q8_1 as well as the weight,
   so the q8_0 tier took a second rounding the parity profile (per-call
   dequant) does not: on the official bench `pose_auc_5` was 80.77 against
   torch's 86.46. Staging the weight as F16 once routes the GEMM to the same
   cuBLAS F16 path the f16 tier uses, with no activation quantization:
   `pose_auc_5` 86.92 (diff 0.46). After the 2026-12-15 alignment the two tiers
   are within 1 % on CUDA (q8_0 270.6 ms vs f16 270.4 ms in the final session),
   so the accuracy buy no longer costs speed either.

Measured and REJECTED, with the reason, because the profile said they should
have worked:

* **F16 activation island** (`LOOPMAP_F16_ACT`): 506.7 ms against 419.9 ms on
  CUDA, 392.9 vs 391.9 on Vulkan. `ggml_mul_mat`'s dst is ALWAYS F32, so each
  of a block's six linears pays a cast OUT, and `ggml_norm` is F32-only, so each
  LayerNorm pays a cast IN and OUT: 5808 casts per inference against the 3168
  the cuBLAS path folds into the GEMM. The bandwidth it saves on add/mul/gelu
  is smaller than the casts cost.
* **K/V rounded to F16 before flash attention** (`LOOPMAP_KV_F16`): slower on
  CUDA (352.9 vs 331.0 ms), and on Vulkan the end-to-end A/B was inside the
  round-to-round noise even though the per-op profile predicted -858 us.
* **split-K on the k=1024 attention GEMMs**: 477.7 vs 466.1 ms — the reduce
  costs more than the extra wave buys.
* **flash-attn split-K** (`LOOPMAP_VK_FA_SPLIT_K`): inside the round-to-round
  noise.

What is left per refine pass (27547 us on Vulkan): GEMMs 13778, flash attention
5614, `NORM_MUL_ADD` 2158, `ADD` 2166, `CONT` 1899, `GELU` 895, `ROPE` 774.
The remaining `ADD`s are the q/k/v and fc1 bias adds, which have no residual to
fuse with; removing them needs a GEMM epilogue bias, i.e. a ggml change across
`ggml.c` and all three backends.

## ggml 1.2.0 API traps hit while porting

* **`ggml_mean()` now reduces only `ne[0]`** (it used to reduce every axis).
  Any "mean over frames/tokens" must be spelled out as `ggml_sum()` + `scale`.
  This silently produces a wrong-shaped tensor rather than an error, and it is
  what the first `stopping_signal` bug was.
* The 0.27 → 1.2.0 churn is large (`ggml.c`, `ggml-cuda.cu`, `norm.cu`,
  `common.cuh`, `ops.cpp`, `ggml-cpu.c`, `ggml-vulkan.cpp` all changed heavily;
  `vulkan-shaders/get_rows_vec.comp` was deleted), so a patch written against
  0.27 has to be re-derived, not rebased. Files that did NOT change and can take
  a hunk as-is: `im2col.cu/.cuh`, `pad.cu`, `conv2d-transpose.cu/.cuh`.
  **`im2col.comp` is NOT one of them** — 1.2.0 has `A_TYPE val = A_TYPE(0);`
  where 0.27.0 had the float-local form, so the MVR 0008 shader hunk does not
  apply (verified by `git apply` failing at `im2col.comp:77`).
* **Vulkan push constants are hand-maintained in 1.2.0**
  (`src/ggml-vulkan/ggml-vulkan-push-constants.h`; 0.27.0 generated them). Adding
  a push constant means editing the `.comp` **and** that header, or the build
  dies with an aggregate-initialisation error on the
  `ggml_vk_op_f32<vk_op_im2col_push_constants>` call.
* **The Vulkan shader header does not depend on the `.comp` files**
  (`add_custom_command(OUTPUT ${_ggml_vk_header} DEPENDS <generator sources>
  vulkan-shaders-gen)`), so a shader-only edit can build against a stale
  `ggml-vulkan-shaders.hpp`. The per-shader `${file}.cpp` rule does depend on the
  `.comp`, which is what regenerates it.
* **CPU `conv_transpose_2d` is already a GEMM in 1.2.0**
  (patch extraction + `ggml_call_mul_mat` + scatter), so MVR's 0013
  `k==s==2` tinyBLAS fast path has no target left and is not ported.
* **A patch regenerated from the live worktree swallows later patches.** Each
  patch must be `git diff <tree before> <tree after>` of ITS OWN step; writing
  `git diff <old tree> <current index>` after later patches are already applied
  produces a patch that contains them, and `verify_ggml_patch_stack.sh` then
  reports the later ones as "already-applied on a clean export".

## LoopMap-specific pitfalls

* **Head counts are per module.** The DINOv3 encoder hardcodes 16 heads, the
  camera trunk hardcodes 16 heads over `2·C` channels, and the aggregator takes
  the checkpoint's `num_heads`. A single `num_heads` builds the wrong graph on
  any model where they differ (the tiny test model is exactly such a case:
  16 / 4 / 16). The GGUF carries all three.
* **The aggregator runs K times.** Anything that rounds per call — quantized
  weights, flash-attention K/V downcasts, TF32 — compounds over the passes, and
  the stopping signal is the RMSE of a *difference* of two nearly-equal latents,
  which amplifies it again. Measured on the gate frames (S=2, 336×512, CPU):
  the f16 tier's signal floor is 2.6e-3 and q8_0 is 1.3e-1 (50×); the two
  removed K-quant tiers reached q6_K 2.6e-1 (100×) and q5_K 5.7e-1 (220×).
  **q6_K flips K_stop on the "firing" gate cell** (the C++ signal at pass 4 is
  0.591 vs torch's 0.467, i.e. above the 0.5 cutoff, so it stops one pass
  later) — that is the gate working, not a gate bug, and it is one of the two
  reasons no K-quant tier is supported. Do not "fix" a K_stop flip by widening
  a tolerance: measure the tier (`probe_quant_tier_torch.py`), then pick the
  tier the measurement supports. Both K-quant tiers were removed together with
  their converter / gate / benchmark support (`models/MODEL_CARDS.md`).
  **"does not flip" is input-dependent, not a property of the tier**: on the
  speed-bench frames the removed q5_K tier needed 13 passes where f16 / q8_0 /
  the f32 reference need 11, and torch flipped the same way when handed those
  weights. One frame set cannot prove a tier never moves the stopping
  decision, which is why iron rule 7 exists.
* **CPU quantized GEMMs also quantize the activation.** `cpu_dequant_prefixes()`
  stages `bb.` and `agg.` as F32 on CPU for that reason (the aggregator is the
  recurrent part); `LOOPMAP_CPU_NATIVE_QUANT=<non-empty>` is the control arm.
* **Persistent state must not live in a gallocr pool.** `x_0`, the latent and
  the four taps are allocated in their own backend buffer and written in-graph
  by `ggml_cpy`; `ggml_gallocr_is_allocated` treats a tensor with data as
  already allocated, so the pool leaves them alone. The state buffer is cleared
  once at build time: pass 1 multiplies the (not yet written) latent by a zero
  gate, and an uninitialised buffer turns that into NaN.
* **Node order is execution order.** The signal subtree reads `st_latent` while
  the write-back overwrites it, so `ggml_build_forward_expand(graph, out_signal)`
  must come before the `ggml_cpy` into `st_latent`.
* **Camera decode mirrors torch exactly**: quaternion order is (x, y, z, w);
  extrinsics are camera-from-world and `c2w` is their rigid inverse; the
  relative transform `inv(c2w_0) @ c2w_i` is applied to **every** view
  (including view 0, which leaves torch's ~1e-9 rounding residue instead of an
  exact identity); pixel centres are at integers.

## Per-stage alignment (plan P0.3)

The end-to-end gate only sees the final tensors. When a cell FAILs and the
question is *which* stage diverged, use the stage dumps:

```bash
LOOPMAP_PY=<python> bash scripts/stage_alignment.sh
# -> benchmarks/results/stage_alignment.{json,md}
```

`build-cpu-dump` is a `LOOPMAP_ENABLE_DUMP=ON` build; `--dump-dir` writes every
intermediate tensor of the three graphs under `encode/`, `refine1/`, `refine2/`
and `decode<k>/`. `scripts/spy_torch_loopmap.py` recomputes the same tensors
with the official torch modules and writes them under the same names **in the
same ggml memory layout** (`ne[0]` fastest), and
`scripts/cmp_stage_alignment.py` compares them element by element.

Two pitfalls that cost time:

* the build-time dump queues are shared by all three graphs, so each graph
  harvests its own list right after it is built (`dump_harvest`); otherwise the
  decode build, which runs last, overwrites the encoder's and the refiner's
  nodes before `run()` ever flushes anything;
* `rope_apply` dumps only its FIRST call per graph (`dbg_rope_calls`), tagged
  `cpp_` for the encoder and `cpp_agg_` for the aggregator, because every block
  calls it and the last write would otherwise win.

The tolerance (`--tol`, default 1e-3 on the `cmp_gate_loopmap.py` 1%-denominator
scale) is ~3x the measured f32 rounding floor of this run, calibrated the same
way the gate floors are. Do not widen it to make a stage pass: a real stage bug
shows up as a whole-tensor mismatch, not as a 1e-6 relative drift.

## Unified schedule alignment (upstream 08f4522 + 7b8a2a7)

**Upstream sync status (2026-12-18, through `7b8a2a7`).** The Python reference
tree is synced to `facebookresearch/loopmap` main `7b8a2a7` (`08f4522` + six
commits: `1e0c48f` SM100 Blackwell Triton k-means `BLOCK_CLUSTERS=64` fix,
behavior-preserving validation refactors `a0824cc`, `75a4c76`, `b5892f3`,
`6db89ea`, and `7b8a2a7` multi-hardware accelerated inference across NVIDIA
CUDA, AMD ROCm, Intel XPU, Apple MPS/MLX, and CPU). `git diff upstream/main --
. ':!cpp_ggml'` contains only the fork integration files (`.gitignore`,
`.gitmodules`, `.vscode/settings.json`, `AGENTS.md`, `README.md`, `ruff.toml`,
`run_loopmap_recon.sh`). The fork main is also synced through `9fc415c`
(2026-12-29): it merges `facebookresearch:main` at `551a64e`, eight
behavior-preserving Python helper extractions (`accelerated/config.py`,
`cli/benchmark_memory.py`, `cli/infer.py`, `sequence_parallel.py`,
`accelerated/schedule.py`, `inference.py`) with no model, CLI, schedule or
numeric change. `1e0c48f` is Triton-only: the C++ host k-means in
`src/sparse_attn.cpp` has no Triton `tl.atomic_add` kernel and needs no change;
`7b8a2a7`'s new `loopmap/mlx/*`, `loopmap/models/accelerated/pytorch_ops.py`,
`loopmap/models/_device.py`, ROCm/XPU Triton gating, compute-dtype matrix,
W8A16 FP16 bias cache, portable PyTorch accelerated path, and
`closed_form_inverse_se3` MPS inverse fix are Python/PyTorch/MLX
implementation details. Its C++-relevant semantic changes are implemented in
`src/schedule.cpp`, `src/backend.cpp`, `src/cli.cpp`, and `src/capi.cpp`:

* **CPU explicit accelerate is allowed.** Upstream 7b8a2a7 resolves explicit
  `balanced|sparse|low_vram` on CPU through its portable PyTorch backend; the
  native ggml accelerated path plays that role in C++ and now succeeds on CPU.
  `accelerate=auto` still resolves `off` on CPU, single-process CPU memory
  `auto` stays `off`, and W8A16 stays off on CPU.
* **Metal unified-memory policy.** Metal is an accelerator with unified memory
  (the native counterpart of upstream MPS). `memory_efficient=auto` keeps
  chunks 65536 (low_vram pairing 16384) and W8A16, but disables host offload
  (`host_offload_above_patches=-1`) for both auto pairings. Explicit memory
  presets and explicit threshold overrides keep their values.
* **Accelerate backend selector (`auto|triton|pytorch`).** New
  `ScheduleOptions::accelerate_backend` / `ResolvedSchedule::accelerate_backend`
  (`--accelerate-backend`, `loopmap_options_set_accelerate_backend`). The
  native runtime has one accelerated implementation, so `auto`/`pytorch`
  resolve to `native` on every backend; `triton` is accepted only on the
  CUDA/Vulkan GPU class and rejected on CPU/Metal (matching upstream's
  CPU/MPS rejection of Triton). Inactive acceleration resolves `off`.
* **Backend profiles and auto selection.** `backend_profile()` classifies
  ggml names into CPU/CUDA/Vulkan/Metal (`accelerator`, `unified_memory`,
  `triton_capable`), and `backend_auto_order()` / `select_auto_backend_kind()`
  define and drive the native auto priority `CUDA -> Metal -> Vulkan -> CPU`
  (upstream `default_device()` priority mapped onto native backends: CUDA ~=
  cuda, Metal on Apple ~= mps, Vulkan = non-NVIDIA GPU / upstream xpu/ROCm
  class, CPU = CPU; MLX is Python-only). These helpers are pure and unit
  tested across all availability combinations.
* **Verification:** Python `pytest -m 'not cuda' -p no:randomly` -> **121
  passed, 33 skipped, 11 deselected** (55.4 s, clean idle rerun); `ruff check`
  and `ruff format --check` clean on `loopmap tests demo scripts`; C++
  `test_schedule_options` PASS (backend profiles/auto order, CPU explicit
  accelerate, Metal unified-memory offload, backend selector), `test_capi`
  tiny CPU PASS (explicit CPU accelerate load + fixed-budget run finite,
  backend=`pytorch` loads, backend=`triton` fails with a diagnostic), CPU
  `test_s2_independence`, `test_schedule_equivalence`, `test_sp_dist`,
  `test_fa_f32acc` PASS; `verify_ggml_patch_stack.sh` PASS. CLI smoke on the
  tiny 64x64 fixture: `--device cpu --accelerate balanced` loads and runs
  bit-identically to plain (`pose_enc/depth/points` max abs diff 0.0);
  `--accelerate-backend triton` exits 1 with the CUDA/Vulkan-class error.
  Pinned third-party versions are unchanged: ggml submodule `v1.2.0`
  (`4b32604`; latest tag `v1.3.0` intentionally pinned; 4-patch stack
  verified), map-anything `3d10cf7`. Gate matrices keep the 2026-12-17
  gate-run binary sha256 values; 7b8a2a7 changes only schedule/CLI/API
  selection, not numerical kernels, so the recorded 21/21 parity, 21/21 fast,
  and 24/24 schedule gates remain valid.

* **Preset resolution is shared and testable.** `src/schedule.cpp` resolves
  `accelerate` (`auto|balanced|sparse|low_vram|off`), `memory_efficient`
  (`auto|on|offload|low_vram|off`), and `accelerate_backend`
  (`auto|triton|pytorch`) for CLI and C API exactly like upstream
  `resolve_accelerated` / `resolve_memory_efficient` / `LoopMapper.__init__`,
  with the C++ native mapping: `auto` acceleration resolves `balanced` on
  every accelerator backend (CUDA/Vulkan/Metal) and `off` on CPU; explicit
  presets are accepted on CPU (native portable path, upstream 7b8a2a7); Metal
  auto memory disables host offload (`-1`) while explicit memory presets keep
  preset values; `auto`/`pytorch` backend selector resolves `native` on all
  backends and `triton` only on CUDA/Vulkan. `sequence_parallel` requires
  memory efficiency. `accelerate` on with `memory_efficient=off` uses the
  single-tile chunked inventory (`chunk_tokens<=0` expands to
  `max(8192, local tokens)`), matching upstream `unchunked_memory_for_tokens`.
  `test_schedule_options` locks the whole matrix down. `RuntimeOptions`
  constructed directly keeps the legacy defaults (`memory_efficient=false`,
  `accelerated=false`, `quantize_weights=false`; `retained_outputs=-1` auto
  is the one default that moved) so old C++ tests stay on the plain graph
  unless they set it.
* **Defaults changed on GPU.** CLI/C API default `accelerate=auto`,
  `memory_efficient=auto` resolves on CUDA/Vulkan to accelerated `balanced` +
  chunked/offload ME + W8A16 (`432` trunk linears via
  `is_w8a16_weight_name`). Historical raw/tier gates and benches must pin
  `--accelerate off --memory-efficient off --no-quantize-weights` (all scripts
  already do). The CLI flag now requires a value (`--memory-efficient on|...`),
  matching upstream argparse. When the resolved geometry fits one frame chunk
  and one query chunk with no offload/sparse/SP, the scheduler uses the plain
  three-graph inventory (`single_tile_plain`; `LOOPMAP_NO_SINGLE_TILE=1`
  forces the chunked arm for A/B). Measured S=2 336x512, 11 passes: 323.5 ms
  plain vs 392.8 ms chunked (`bench_single_tile_cuda.json`). The three explicit
  memory modes are complete: `on` keeps x_0/latent/taps on device, `offload`
  moves them to host, and `low_vram` is the 16,384-token / 250,000-patch preset
  (`benchmarks/results/memory_modes_cuda.md`).
* **W8A16 keeps INT8 resident as Q8_0.** `stage_weights` quantizes per output
  row (`absmax/127`, round-half-even, clamp `[-127,127]`) and fills Q8_0
  blocks with the exact int8 payload (`d = 1` marker) plus a separate **F32
  row-scale tensor** attached through `ggml_mul_mat_ext`. On
  `loopmap-f16.gguf` the 432 trunk weights are 0.963 GB instead of 1.812 GB
  F16; the staged buffer drops 2.915 -> 1.854 GB and the controlled
  `ggml_backend_dev_memory` delta is ~1.06 GB (`scripts/bench_w8a16.py`,
  `benchmarks/results/w8a16_resident_*`). CUDA consumes the F32 scale in
  `loopmap_dequant_q8_0_f32scale*` (`LOOPMAP_CUDA_FORCE_CUBLAS` routes Q8_0
  away from MMQ so activations are not q8_1-quantized); Vulkan consumes it in
  the `dequant_q8_0_scale` shader/pipeline (16 contiguous elements per thread,
  two 16-byte vector stores; fixed-11 resident 451.9 -> 321.6 ms, bit-exact)
  and skips the post-scale pass. The FP16-accumulate skip marker now also
  covers Q8_0 (MMQ arm excluded), so
  resident and old-staging are **bit-exact** on CUDA/Vulkan (all six metrics
  + K_stop; `bench_w8a16.py` fails on any non-zero delta). Clean fixed-11 S=2
  fast resident timing: CUDA 198.7 ms (oldstage 191.5 / noq 187.9 / MMQ 293.7),
  Vulkan 321.6 ms (oldstage 305.2 / noq 305.3). `LOOPMAP_W8A16_MMQ=1` opts
  into native MMQ (still inside the `w8a16` gate tier but no longer
  weight-only; slower than the fused exact path on these frames);
  `LOOPMAP_W8A16_DEQUANT_STAGE=1` restores the old staging arm;
  `LOOPMAP_W8A16_CUBLAS=ON` at configure time pins exact. Parity
  keeps F32 staging as the numeric reference. `ls_fold()` stays off while
  quantizing. Tolerance design, root-cause decomposition and before/after
  evidence: `benchmarks/results/w8a16_tolerance.md`; the W8A16 schedule-gate
  tolerances were recalibrated to ~2x fresh floors and extended with
  scale-normalized `rms_rel`/`max_abs_rel` gates in `cmp_gate_loopmap.py`.
* **Adaptive stopping and retained outputs.** The patch term is the two-stage
  mean (mean per frame, then mean over frames); SP reports per-frame sums and
  divides by the global view count. `retained_outputs=auto` mirrors upstream
  `can_be_endpoint`: taps are captured only on passes that can be an endpoint,
  are in `decode_steps`, or are a resumed last pass; explicit dense/camera/none
  keep the fixed layout. `test_schedule_equivalence` kept the earlier
  chunked/offload/SP bit-identity checks after this change.
* **Sparse global attention** (`src/sparse_attn.cpp`) mirrors upstream
  `sparse_ops.py` on host buffers: per-head query k-means (D²+Gumbel seeding,
  BF16-rounded assignment, 4 Lloyd iterations; warm start 2 iterations on pass
  2 and 1 later), water-filling PPS threshold on a key subsample, exact/tail
  counts per split, safety slots, 24-bit fixed-point systematic sampling,
  Horvitz-Thompson/Hajek tail correction, BF16 Q/K/V/probs/output rounding.
  It uses its own deterministic xoshiro RNG (`seed + layer + 1009*rank`) rather
  than torch's Philox stream: sampled masks differ from torch, so exact K_stop
  is not guaranteed on arbitrary frames even though the gate's three modes
  matched; the `sparse` gate tier (measured over CUDA/Vulkan × profiles × modes
  with budget=0.5, min_sampled_keys=64) is the regression floor. Upstream
  `1e0c48f` caps Triton `BLOCK_CLUSTERS` at 64 on SM100+ to avoid a Triton 3.5
  `tl.atomic_add` miscompile; that is a kernel workaround, not an algorithm
  change (the C++ host k-means computes exact cluster sums and is unaffected).
  Warm-start
  centroids live in `LoopMapState`; state files are v2 (`LMAPST02`) and v1 is
  still readable. In-process SP restores all ranks' sessions, and multi-process
  `--num-gpus` resume now exports/imports each rank's session through the
  SpComm variable-length blob channel, so resume is bit-exact across processes
  too (`test_sp_dist`).
* **Schedule gate.** `scripts/e2e_schedule_gate.sh loopmap` generates torch
  upstream-default (`--upstream-schedule`) and sparse references on CUDA and
  compares them with C++ default auto / sparse on CUDA and Vulkan, parity and
  fast, three modes, using `cmp_gate_loopmap.py --tier w8a16|sparse`
  (`benchmarks/results/gate_schedule/`). It is complementary to the 21-cell
  raw-tier matrix; `bench_torch_loopmap.py` / `bench_latency.py` accept
  `--upstream-schedule` to time the same default schedule on both arms.

## Gate method

```bash
LOOPMAP_PY=<python with torch+gguf+safetensors> bash scripts/e2e_gate_matrix.sh loopmap
LOOPMAP_PY=<python with CUDA torch+triton+gguf+safetensors> bash scripts/e2e_schedule_gate.sh loopmap
```

Reference dumps come from `scripts/dump_torch_loopmap.py` (torch on CPU, i.e.
no bf16 autocast, so the reference is f32). The matrix is
{backend} × {f16, q8_0} × {fixed K=4 / default rule K≤8 / firing rule
cutoff 0.5} plus the tiny model; missing builds or GGUFs are reported as SKIP,
never as PASS. Current status and the measured floors live in
`benchmarks/results/gate/` (21/21 PASS over the shipped set). The schedule
gate adds the upstream-default `w8a16` and forced-`sparse` cells
(`benchmarks/results/gate_schedule/`, 24/24 PASS). The
K-quant tiers (q6_K, q5_K) are not selectable any more: their converter
mapping, `cmp_gate_loopmap.py` tolerance row and gate evidence were deleted
with the tiers (`models/MODEL_CARDS.md`).

**A quantized tier can fail layer 2 against the f32 reference without the C++
being wrong** — the tier's own rounding moves the signal across the cutoff. Two
scripts settle it, and both must be re-run whenever a quantized cell FAILs:

```bash
python3 scripts/probe_quant_tier_torch.py --frames <frames.bin> --S 2 --H 336 \
    --W 512 --cutoff 0.5 --max-steps 8 \
    --cpp-meta /tmp/loopmap-gate/cpp_cpu-q8_0-firing.meta.json
python3 scripts/gate_quant_tier_matched.py --frames <frames.bin> --S 2 \
    --H 336 --W 512        # -> gate_quant_tier_matched.{json,md}
```

They hand the torch model **exactly the weights the C++ tier loads** (the
dequantized tensors read back from the exported GGUF, mapped through the
converter's key mapping in reverse: q/k/v re-fused, `bias_mask` neutralised
because the GGUF bias is already folded). Measured when q6_K was still present:
torch flipped K_stop 4 -> 5 the moment it got the q6_K weights, and the C++
cell agreed with that run (K_stop 5 = 5) — so the flip is the tier, not the
C++. The tier-matched layer's landed run is **9/9 PASS** on the final
binaries (q8_0 cells, 2026-12-15 22:35; the earlier 18-row run that also
carried the removed q5_K rows, like the q6_K rows, was deleted in the
2026-12-17 cleanup), and a fresh run defaults to `--tiers q8_0`. The signal tolerance it
applies is `cmp_gate_loopmap.TOL[tier]["signal"]`, never a new number, and the
f32-reference matrix is kept unchanged alongside it.

## Official ETH3D bench dependencies

`scripts/bench_official_eth3d.py` imports the official sampling + metric code
from `scripts/vendor/mapanything_min`, extracted verbatim from
facebookresearch/map-anything @ **3d10cf7** (Apache-2.0). There is no submodule
any more: `scripts/vendor/THIRD_PARTY_LICENSES.md` lists exactly which upstream
symbols were kept, and `scripts/verify_vendor.py` diffs the whole package
against an upstream checkout (bit-identical metrics / geometry / cropping, and
the rewritten WAI reader against `utils/wai.core` on all 13 local ETH3D scenes).
Run it before trusting any change under `scripts/vendor/`.

Two upstream quirks are carried over deliberately, both in the vendored code
rather than as runtime shims: the EXR reader uses `imageio` (pip `cv2` wheels
have OpenEXR compiled out and fail on these files) and `np.linalg.linalg` is
re-added for numpy >= 2, which that commit's `utils/metrics.align()` still
calls (this env has numpy 2.4).
The data itself is NOT copied: pass `--data-root <...>/eth3d_extracted
--metadata-dir <...>/metadata` (the extracted scenes + the official test scene
list), exactly as the plan's "用环境变量引用，不复制" rule asks.

## Python-side test suite (not ours, but it will bite you)

`python -m pytest -m 'not cuda'` is green in the deterministic order
(`-p no:randomly`: 109 passed, 31 skipped, 3 deselected, 36 s). The repo has
`pytest-randomly` installed, and the order is NOT always safe:
`--randomly-seed=777` fails
`tests/test_sequence_parallel.py::test_cpu_gloo_sequence_parallel_matches_single_rank[3-True-1000000000.0-False]`
(`rank exited with None` — a spawned gloo rank never exits) and then the session
hangs at teardown. It reproduces with that seed and not with seed 12345, and the
Python package / tests are untouched by this C++ work (the plan forbids editing
them), so the rule here is: run the suite with `-p no:randomly`, and do not
"fix" it from `cpp_ggml/`.

## Schedule pitfalls (P2)

* **The GPU default is no longer plain.** `--memory-efficient` with no value
  now errors; `--accelerate auto` + `--memory-efficient auto` on CUDA/Vulkan
  selects accelerated balanced + ME + W8A16. Any new gate/bench script that
  compares against older raw references must pin `--accelerate off
  --memory-efficient off --no-quantize-weights` (or pass `accelerate=off`,
  `memory_efficient=off`, `quantize_weights=False` in the C API).
* **Sparse sessions and state.** `LoopMapState` v2 carries preset fields plus
  per-layer FP32 warm-start centroids; state comparison includes all of them,
  so resuming with a different preset/seed/budget is rejected. Multi-process
  SP resume exchanges each rank's session over SpComm (`send/recv_blob_*`) and
  gathers it back on state export; `test_sp_dist` covers the v2 file round trip
  and a two-rank sparse resume that matches the uninterrupted in-process SP
  run bit-for-bit (pose/depth/points/signals 0.0).
* **Sparse host attention cost.** The C++ engine runs the planner and attention
  on host buffers (downloads Q/K/V, uploads the result per global layer). It is
  numerically aligned with upstream `sparse_ops.py` on the gate frames, but at
  small S it is slower than the dense path; it only triggers above
  `dense_token_threshold` or for the `sparse` preset. The balanced preset uses
  dense global attention on the S=2 gate frames.

* A shared gallocr **frees its pool** whenever a reserve needs a bigger chunk
  (`ggml-alloc.c`: `ggml_vbuffer_free` then re-alloc). Graphs already allocated
  in that pool dangle. Measure every graph with
  `ggml_gallocr_reserve_n_size` (it does not allocate), take the per-chunk
  maxima with `ggml_gallocr_get_chunk_sizes`, reserve one pool with
  `ggml_gallocr_reserve_chunks`, then reserve+allocate each graph. A pure
  max-total graph is NOT enough on backends with a chunk cap (Vulkan's 1 GB
  suballocation block size): the same graph's chunks can be dominated by
  different graphs, and a later reserve frees/reallocs the pool leaving stale
  tensor data pointers (segfault at compute).
* `ggml_gallocr_reserve_n(galloc, graph, node_buffer_ids, leaf_buffer_ids)` is
  the multi-BUFFER form, not a multi-graph form.
* Every static input (`in_gate`, `in_cos_agg`, `uv_dp`, ...) must be created
  before the memory-efficient inventory is built: the ME schedule does not
  build the three plain graphs, so their input contexts do not exist either.
  `build_inputs()` owns all of them now.
* `LoopMapRuntime::run` must not gate on `graph_enc`: the ME schedule builds no
  plain graph.
* The ME chunk size is a memory knob with a hard cliff: `chunk_tokens=65536`
  means 96 frames of DINOv3 activations per encoder chunk and OOMs on 24 GB at
  336x512. 8192 fits. Do not assume the python default is safe in C++.
* Under host offload the stopping signal is reduced on the HOST (the previous
  latent only exists there); it matches the in-graph signal to rounding, not
  bit-for-bit.

## Sequence-parallel pitfalls (P3)

* The **camera/register prefix tokens depend on the GLOBAL view index** (view 0
  uses variant 0, every other view variant 1). A rank must build its encoder
  prefix with `f0 + sp_offset`, not with its local offset — getting this wrong
  silently swaps the first frame's camera token onto another rank and moves the
  whole trajectory by ~1e-2.
* A K/V buffer is `{dh, N, nh, 1}`, so a token range is contiguous **only
  inside one head**. `ggml_backend_tensor_copy` copies a view's whole SPAN
  (gaps included), which would clobber the neighbouring owners' slices: the
  exchange uses one contiguous view per (owner, head).
* `camera_head` reads the member `S`; the sequence-parallel graph builds it
  with `S = sp_global` (the trunk runs on the whole sequence) and restores the
  local count afterwards.
* The stopping signal is reduced per rank and combined on the host with the
  GLOBAL token counts, exactly like the python gathering the per-token RMSEs.
