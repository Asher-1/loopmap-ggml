# ggml patch stack — v1.2.0 port (plan P1)

Submodule: `third_party/ggml` @ `4b32604` (tag `v1.2.0`).
`bash scripts/verify_ggml_patch_stack.sh` → **`RESULT: PASS`** — 4/4 files applied,
zero skipped, replay from HEAD byte-identical to the worktree, reverse-apply
returns to pristine HEAD.

## File layout: three backend rollups (CUDA / Vulkan / CPU)

Only the top level of `third_party/ggml-patches/` is applied — both
`apply_ggml_patches.sh` and `verify_ggml_patch_stack.sh` glob `*.patch`. The
three rollups carry all 13 performance levers plus the `w8a16-exact` routing;
the former per-lever files were folded into
them and removed:

| file | contains | generated as |
|---|---|---|
| `loopmap-ggml-cuda.patch` | levers 0001, 0002, 0003, 0004, 0005, 0009, `fa-f32acc`, `w8a16-exact`, kernel fusion/raw-F16/warp-QKV/GELU-vec2 + warp-chunked softmax | one `git diff HEAD -- include/ggml-cuda.h src/ggml-cuda/` against pristine `4b32604` |
| `loopmap-ggml-vulkan.patch` | levers 0006, 0010, 0011, 0012, W8A16 F32-scale dequant shader (`dequant_q8_0_scale.comp`) | one `git diff HEAD -- src/ggml-vulkan/` against pristine `4b32604` |
| `loopmap-ggml-cpu.patch` | levers 0007, 0008 | one `git diff HEAD -- src/ggml-cpu/` against pristine `4b32604` |
| `loopmap-ggml-alloc.patch` | non-lever helper: `ggml_gallocr_get_chunk_sizes` / `ggml_gallocr_reserve_chunks` in `include/ggml-alloc.h` + `src/ggml-alloc.c` | one `git diff HEAD -- include/ggml-alloc.h src/ggml-alloc.c` against pristine `4b32604` |

The CUDA / Vulkan / CPU file sets are disjoint by directory, and the alloc
patch touches only `ggml-alloc.{h,c}`, so the patches are order-independent and
each reverse-applies on its own. The alloc patch has no performance lever or
env control arm: it adds per-chunk size query + explicit pool reservation so
the shared memory-efficient graph inventory never triggers a gallocr
free/realloc (Vulkan's 1 GB suballocation chunks can have per-chunk maxima
coming from different graphs; stale tensor data pointers caused a compute-time
segfault at 64+ views before this fix).

**Equivalence evidence.** The former 12-file per-lever stack was folded into
the three rollups: `scripts/verify_ggml_patch_stack.sh` replays HEAD + the 3
rollups and requires the result to be byte-identical to the live worktree and
to reverse-apply back to pristine HEAD (`RESULT: PASS`, zero skipped). That
regrouping itself did not change the diff and required no rebuild; the later
`fa-f32acc` source change was rebuilt on all three backends. The gate
matrices record the final review-round hashes (`gate/gate_matrix.md`,
`gate_fast/gate_matrix.md`: cpu `c0c33d4d…`, cuda `c0201dc6…`, vulkan
`f0aa02af…`). The TDX result JSON/MD and the long-sequence `fa_f32acc_ab.json`
/ `fa_f32acc_vk_ab.json` were measured on the immediately preceding post-fix
binaries (cuda `d29bef95…` / vulkan `16cf32fc…`); the final review round only
changed AMD-HIP-only combine gating, atomic warning wording, equivalent
`fa_acc32()` helper reuse in the Vulkan ME branch and test hardening, and was
re-verified on the final hashes by the 21/21 gate on both profiles, the four
`test_capi` profiles and `test_fa_f32acc` on all three backends.

The **lever ids are kept** below because the control arms, the A/B evidence in
`patches_ab.json` and every per-lever number are keyed by them. The rollup
changed the file layout, not the levers: each environment-variable arm is read
from the source, so A/B is **one binary twice**, never two builds. `getenv() !=
nullptr` counts as SET even for an empty string, so the "on" arm must UNSET the
variable. 0009 is the one lever with no knob (its old shape is the upstream
default; A/B by reverting the hunk).

**What `scripts/bench_patches.py` covers and what it does not.** Its `LEVERS`
list and `patches_ab.json` contain only the 7 levers measurable on the S=2
plain-schedule gate frames: `0002`–`0008` (the historical `patches_ab.json` rows
above are that set). The other six of the 13 performance levers are not in that script:
`0001` is a cuBLAS-math-mode knob (two processes, recorded in `STATUS.md`),
`0009` has no runtime knob, `0010`–`0012` are Vulkan shape/launch levers
measured in their own sections above, and `fa-f32acc` requires the
long-sequence memory-efficient global block that S=2 never enters. The latter
is measured same-binary by `scripts/bench_fa_f32acc_ab.py`
(`fa_f32acc_ab.json`, `fa_f32acc_vk_ab.json`; see below).

## The stack (per lever)

| id | file(s) | lever | control arm | ported from |
|---|---|---|---|---|
| 0001 | `ggml-cuda/common.cuh` | TF32 math-mode knob (1.2.0 deleted `GGML_CUDA_DISABLE_TF32` and pins every cuBLAS handle to TF32) | `LOOPMAP_CUDA_DISABLE_TF32` | MVR 0001 (hunk) |
| 0002 | `ggml-cuda/conv2d-transpose.cu` | `k == s` conv_transpose as a direct gather | `LOOPMAP_NO_CONVT_KS` | MVR 0001 (hunk) |
| 0003 | `ggml-cuda/im2col.cu/.cuh` | adjacent-`iow` tiled im2col (`s0 == 1` only) | `LOOPMAP_NO_IM2COL_TP4` | MVR 0006 + the 0.27.0 dispatch hunk of 0014 |
| 0004 | `ggml-cuda/conv2d-transpose.cu/.cuh` | `k == s == 2` conv_transpose as 4 cuBLAS GEMMs (F16 kernel) | `LOOPMAP_NO_CONVT_GEMM` | MVR 0007 |
| 0005 | `ggml-cuda/ggml-cuda.cu` | FP32 accumulation for F16×F16 GEMMs + the 2026-12-15 fast-profile extensions: `prefer_f32_output` (F32 dst, no F16 temporary), `GGML_PREC_F32` is not downgraded by the compute-type env override, per-dst FP16-accumulate opt-out via a src1 prec F32 marker (`LOOPMAP_CUDA_ACC32_SKIP`) | `LOOPMAP_F16_GEMM_ACC32` (OFF: `LOOPMAP_NO_CUDA_ACC32`; F16 dst: `LOOPMAP_NO_F16_F32OUT`) | MVR 0005 |
| 0006 | `ggml-vulkan/ggml-vulkan.cpp`, `vulkan-shaders/im2col.comp`, `ggml-vulkan-push-constants.h` | adjacent-`ow` tiled im2col | `LOOPMAP_VK_NO_IM2COL_TP4` | MVR 0008 |
| 0007 | `ggml-cpu/ops.cpp` | im2col parallelised over output rows instead of IC | `LOOPMAP_NO_CPU_IM2COL_ROWSPLIT` | MVR 0010 |
| 0008 | `ggml-cpu/ggml-cpu.c` | per-node CPU perf logger | `LOOPMAP_CPU_PERF_LOGGER` | MVR 0012 |
| 0009 | `ggml-cuda/norm.cu` | size the fused-norm block to the ROW width instead of to the fused-affine flag | none (the old shape is the upstream default; A/B by reverting the hunk) | new for LoopMap |
| 0010 | `vulkan-shaders/norm.comp`, `vulkan-shaders-gen.cpp`, `ggml-vulkan-types.h`, `ggml-vulkan.cpp` | row-width matched Vulkan norm variants + mul-mat split-K for the 88-tile hole + a flash-attn split-K probe | `LOOPMAP_NO_VK_SPLIT_K`, `LOOPMAP_VK_FA_SPLIT_K` | new for LoopMap |
| 0011 | `vulkan-shaders/norm.comp`, `vulkan-shaders-gen.cpp`, `ggml-vulkan-types.h`, `ggml-vulkan.cpp` | fuse `NORM -> MUL -> ADD` into one dispatch (the Vulkan twin of ggml-cuda's `fusion.cu` pattern), plus `precise` on the row reduction | `GGML_VK_DISABLE_FUSION` | new for LoopMap |
| 0012 | `ggml-vulkan/ggml-vulkan.cpp` | split-K **factor** for the 88-tile hole: 2x -> 4x (1.375 waves -> 2.75 waves) | `LOOPMAP_VK_SPLIT_K` (=2 restores 0011's default), `LOOPMAP_NO_VK_SPLIT_K` (=1) | new for LoopMap |
| `fa-f32acc` | `ggml-cuda/fattn-mma-f16.cuh`, `fattn.cu`, the ncols1_16/32/64-ncols2_1 instances | **F32 VKQ accumulator** variant of the F16 flash-attn MMA kernel, selected by `GGML_PREC_F32` on the dst (64×64, GQA=1, Q->ne[1] > 1, no mask/sinks/kv_rows/bias, max_bias=0, logit_softcap=0, cc >= Ampere); query-length dispatch picks ncols1 16/32/64 (the ncols=8 tile is not instantiated for F32 because the selector requires ncols >= 16; `Q=1` decode stays on VEC); F32 shared-memory combine gated on `use_f32acc` (the default AMD HIP float `T_C_VKQ` keeps the upstream half combine layout and allocation); unsupported F32 requests emit one warning and fall back to the default kernel; the default Turing/Ampere/Ada tile accumulates P·V and the online-softmax rescale in FP16 and drifts on long key axes | `LOOPMAP_NO_CUDA_ME_FA_F32ACC` | new for LoopMap |
| `w8a16-exact` | `ggml-cuda/ggml-cuda.cu` (`ggml_cuda_mul_mat` + `loopmap_dequant_q8_0_f32scale*` + dst-F16 cublas path), `ggml-cuda/fusion.cu` (chain P1/P2/P3, FC1 bias+GELU vec2, QKV norm+rope+bias+V, warp64 QKV, f16_kv K/V, raw-F16 cast absorption), `ggml-cuda/softmax.cu` (warp-chunked bit-exact softmax), `include/ggml-cuda.h` (`ggml_backend_cuda_f16_prefers_f32_output`); Vulkan `dequant_q8_0_scale.comp`/`ggml-vulkan.cpp` | route resident Q8_0 W8A16 weights to `ggml_cuda_mul_mat_cublas` before MMVQ/MMQ and consume the F32 per-row scale side tensor (`fp16(q*scale)`), making resident vs old staging **bit-exact**; include Q8_0 in the FP16-accumulate skip marker; F16 K/V + raw-F16 GEMM outputs are consumed by the fused kernels with bit-exact controls; warp64 QKV/GELU-vec2/warp softmax are bit-exact speed levers. Runtime `LOOPMAP_CUDA_FORCE_CUBLAS` / `LOOPMAP_W8A16_MMQ=1` / configure `LOOPMAP_W8A16_CUBLAS=ON`; speed OFF arms `LOOPMAP_NO_CUDA_F16_LINEAR`, `LOOPMAP_NO_CUDA_F16_RAW`, `LOOPMAP_QKV_WARP_OFF`, `LOOPMAP_NO_GELU_VEC2`, `LOOPMAP_NO_SM_FUSE`, `LOOPMAP_NO_FAST_SOFTMAX` | new for LoopMap |
| W8A16 tolerance + evidence | `scripts/cmp_gate_loopmap.py` (`TOL["w8a16"]` ~2x fresh floors + `TOL_NORM` rms/abs), `scripts/bench_w8a16.py` (zero-tolerance resident/oldstage gate), `scripts/e2e_schedule_gate.sh` | `w8a16` floor/root-cause survey: `benchmarks/results/w8a16_tolerance.md`; final hashes/gates: `gate/`, `gate_fast/`, `gate_schedule/`; same-protocol speed `bench_latency_cuda_f16_upstream.json` 182.4 vs 188.6 ms (1.034x); accuracy `accuracy_cuda_f16_upstream_11pass.json`; vectorized Vulkan exact dequant shader (fixed-11 resident 451.9 -> 321.6 ms, bit-exact) | 2026-12-17 |

## Same-binary A/B (S=2 @ 336×512, real f16 checkpoint, min-of-5, 2 warmup)

> **Historical note (2026-12-15):** the 0005 row below was measured before the
> fast-profile extension (no ACC32 default, no `prefer_f32_output`, no
> skip-list marker). With the 2026-12-15 fast default the patch is load-bearing
> — see `STATUS.md` "Fast-profile alignment (2026-12-15)": full F32
> accumulation 286 ms vs skip-list (`agg.,cam.` FP16 accumulation) 266 ms at 11
> passes, both gate-clean; the OFF arm is `LOOPMAP_NO_CUDA_ACC32`. The evening
> camera-head fix then moves `cam.` off that skip list (exact-F32 acc via
> `cuda_f32_gemm_hit`, default skip list effectively `agg.`; see `STATUS.md`
> "Camera-head exact-F32 fix"); the 266 ms number is the pre-fix fast profile,
> the final-binary latency is the session table in `STATUS.md`.

`benchmarks/results/patches_ab.json` (fast kernels, i.e. the profile the
levers are for).

| patch | backend | tier | OFF ms | ON ms | speedup | outputs | K_stop |
|---|---|---|---|---|---|---|---|
| 0002 conv_transpose `k==s` gather | cuda | f16 | 681.36 | 654.54 | **1.041×** | bit-exact | 11/11 |
| 0003 im2col adjacent-`iow` | cuda | f16 | 656.08 | 661.15 | 0.992× | bit-exact | 11/11 |
| 0004 conv_transpose GEMM | cuda | f16 | 658.49 | 655.50 | 1.005× | bit-exact | 11/11 |
| 0005 F16 GEMM FP32 accum | cuda | q8_0 | 311.88 | 312.65 | 0.998× | bit-exact | 11/11 |
| 0006 vulkan im2col adjacent-`ow` | vulkan | f16 | 546.83 | 544.93 | 1.003× | bit-exact | 11/11 |
| 0007 cpu im2col row split | cpu | f16 | 27444.0 | 27339.6 | 1.004× | bit-exact | 11/11 |
| 0008 cpu per-node perf logger | cpu | f16 | 35154.7 | 36927.9 | 0.952× | bit-exact | 11/11 |

### Long-sequence fa-f32acc / Vulkan ME fa_acc32 A/B

`scripts/bench_fa_f32acc_ab.py` runs the same binary interleaved ON/OFF with
`--max-steps 1 --no-adaptive --no-f32-accuracy --memory-efficient` at S=128,
336×512 (chunk_tokens 8192, host offload 65536; deterministic synthetic f32
frames, fixed-step kernel timing is data-independent). CUDA OFF is
`LOOPMAP_NO_CUDA_ME_FA_F32ACC=1`; Vulkan OFF is
`LOOPMAP_NO_VK_ME_FA_ACC32=1` (leaves the other Vulkan fa_acc32 attention
paths on, isolating the ME global block). Records: `fa_f32acc_ab.json` and
`fa_f32acc_vk_ab.json` (3 interleaved rounds each, env overrides empty,
CLI hashes recorded).

| arm | backend | ON min/median ms | OFF min/median ms | overhead (min/median) |
|---|---|---|---|---|
| `fa-f32acc` | CUDA | 13296.8 / 13344.1 | 12914.5 / 12941.6 | **+2.96% / +3.11%** (ON faster 0/3) |
| Vulkan ME `fa_acc32` | Vulkan | 20162.8 / 20173.8 | 20331.9 / 20348.6 | **−0.83% / −0.86%** (ON faster 3/3; no measurable cost) |

The ncu profile (`fa_f32acc_profile.json`, ncu 2024.3.0) compares the 64×64
ncols=64 kernels: f32acc 227 regs/thread, 25,600 B dynamic shared (shared limit
2 blocks/SM, register limit 2), 0.899 ms, 189.1M instructions vs default 204
regs/thread, 17,408 B (shared limit 3, register limit 2), 0.893 ms, 185.7M
instructions on the 8192-key test — occupancy stays 2 blocks/SM (register-bound
in both), so no low-risk occupancy win is left; the measured cost is the F32
accumulator instruction count/register pressure trade-off, accepted for
numerical correctness.

Read honestly:

* **0002 is the only lever with a real win** (+4.1 % end-to-end). It is the
  `k == s` path of the DPT head's two `ConvTranspose2d` (stride 4 and 2).
* **0003 / 0006 / 0007 are neutral (negative) at LoopMap's shapes.** Not a
  porting defect — patch 0008's per-node profile (below) shows `IM2COL` is
  **0.1 %** of the CPU node time (25 nodes, 102 ms of 78.9 s) and
  `CONV_TRANSPOSE_2D` is **0.1 %** (2 nodes, 60 ms). A lever on 0.1 % of the
  runtime cannot pay for itself. Recorded as measured; the patches stay in the
  stack because they are bit-exact and cost nothing when off, and because they
  are the right lever for a conv-heavy model.
* **0004 is inert in the shipped configuration**: it only fires for an **F16**
  conv_transpose kernel, and the builder stages those weights F32
  (`ggml_conv_transpose_2d` is F32-only in the graph). Both arms therefore run
  the same kernel — hence bit-exact AND 1.005×. Reaching it needs an F16
  staging probe, which is not part of the shipped configuration.
* **0005 is inert for the same kind of reason, and the reason is in ggml's
  dispatch, not in the builder**: `ggml_cuda_mul_mat()` routes a quantized
  `src0` to MMVF / MMF / MMVQ / **MMQ** (`ggml_cuda_should_use_mmq`, ne11 in
  the thousands here) and only falls through to
  `ggml_cuda_mul_mat_cublas()` — the only place the F16 traits are read — when
  none of those apply. On the f16 tier the weights are widened to F32 at
  staging, so the F32 traits run. Bit-exact AND 1.000× is exactly what "never
  reached" looks like.
* **0008 costs 4.8 % when enabled** (it timestamps every node on thread 0). It
  is a diagnostic, not a lever, and it is off by default.

### The three speed patches (0009 / 0010 / 0011) — same-binary A/B, S=2 @ 336×512

These were written for LoopMap after the profile above said the GEMMs were only
half the problem. Each is measured by running ONE binary twice.

| patch | backend | tier | OFF ms | ON ms | speedup | outputs |
|---|---|---|---|---|---|---|
| 0009 CUDA norm block size | cuda | f16 | 419.9 | 336.5 | **1.248×** | bit-exact |
| 0009 CUDA norm block size | cuda | q8_0 | 410.2 | 328.1 | **1.250×** | bit-exact |
| 0010 Vulkan norm block + split-K | vulkan | f16 | 567.0 | 466.1 | **1.216×** | bit-exact |
| 0011 Vulkan `NORM->MUL->ADD` fusion | vulkan | f16 | 358.7 | 332.5 | **1.079×** | bit-exact (see below) |

0009 / 0010 only change the launch shape, so they are bit-exact by construction.
0011 changes the arithmetic *path*: the fused variant is a separate SPIR-V
module, and without `precise` (SPIR-V `NoContraction`) the driver's
multiply-add contraction decisions differ between the fused and the unfused
module, so the two are not the same number. With `precise` on the whole row
reduction (`mean`, `var`, `inv_std` and the affine) the fused and unfused paths
are **bit-identical** — verified by running the same binary with
`GGML_VK_DISABLE_FUSION=1`: depth maxdiff 0.0, c2w maxdiff 0.0, identical
signals. The `precise` qualifiers do move the Vulkan norm's own rounding
relative to the pre-0011 binary (depth maxdiff 5.9e-3, c2w 1.7e-3), which is
why the gate matrix and the official ETH3D bench were re-run on the final
binaries.

### Patch 0012: the split-K factor is measured, not assumed

Patch 0010 gave the 88-tile hole (`m=1024 n=1378` with a 128×128 tile = 8×11
tiles on 128 shader cores) a split-K of 2. The factor itself was never measured:
88 tiles at 2× is 176 tiles = **1.375 waves**, so the last wave is 27 % empty.
At 4× it is 352 tiles = 2.75 waves and the reduce is amortized over 4× the K.

Fixed-step profile (`--no-adaptive --max-steps 11`, `GGML_VK_PERF_LOGGER`, 4
interleaved rounds per arm, one binary):

| split_k | refine 11 passes (ms, per round) | fc2 `m=1024 n=1378 k=4096` | proj `k=1024` |
|---|---|---|---|
| 2 (0011 default) | 284.2 / 284.3 / 283.9 / 283.5 | 48.76 | 19.09 |
| **4 (0012 default)** | 272.6 / 272.5 / 272.8 / 272.5 | **37.49** | 18.74 |
| 5 | 272.5 / 271.8 / 272.4 / 272.8 | 37.43 | 18.68 |

4× beats 2× in **4/4 rounds**, 1.042× on the profile. 5× is inside the noise of
4×, so 4× is the conservative pick. End-to-end interleaved A/B (6 rounds,
min-of-5 per round): **6/6 rounds won, 1.037× by min, 1.033× by median**.

Two measurement traps that had to be closed first, both recorded because they
produce confident wrong answers:

* **Comparing totals under adaptive stopping is meaningless here.** With the
  default stopping rule, turning split-K off flipped `K_stop` from 11 to 5, so
  the "off" arm ran 6 fewer passes and looked 6 % *faster* while being 6 %
  *slower* per pass (29.08 vs 27.31 ms). Every number above is fixed-step.
* **The same binary must be used for both arms.** The factor is an env knob
  (`LOOPMAP_VK_SPLIT_K`), never two builds.

Correctness: `K_stop` is 11 on both arms in both profiles; parity-profile
outputs differ by 1.5e-6 (pose_enc) / 2.7e-6 (depth) absolute, i.e. f32
summation order. Under the fast profile (fp16 accumulation) the same change is
2e-3 – 6e-2 absolute. Gate matrix re-run on the final binary (at the time,
before the K-quant tiers were removed): parity **30/30**, fast **24/30** with
exactly the same six failing f16 GPU cells as before.

### Rejected: split-K for the k=1024 GEMMs (measured 2026-12-14, reverted)

Upstream gates every split-K branch on `k >= 2048`, so on LoopMap's refine
graph only fc2 (`m=1024 n=1378 k=4096`) is ever split; proj
(`m=1024 n=1378 k=1024`, 88 tiles), qkv (`m=3072 n=1378 k=1024`, 264 tiles)
and fc1 (`m=4096 n=1378 k=1024`, 352 tiles) each run one wave.

An earlier probe that lowered the threshold to `k >= 1024` was measured at
factor 2 and rejected, and that rejection was consistent with the wave model:
88 tiles x 2 = 176 tiles = 2 waves of half the K = exactly the unsplit time,
so factor 2 could never have paid. Factor 4 is a different prediction (352
tiles = 2.75 waves -> 3 waves x 1/4 the K = 0.75x), so it was re-measured
rather than assumed.

Fixed-step profile (`--no-adaptive --max-steps 11`, `GGML_VK_PERF_LOGGER`,
3 interleaved rounds, one binary, factor 4 applied to every k in
[1024, 2048)):

| shape | off (ms) | on (ms) | delta |
|---|---|---|---|
| fc1 `m=4096 n=1378 k=1024` | 36.75 | 110.83 | **+74.08** |
| qkv `m=3072 n=1378 k=1024` | 33.45 | 61.13 | **+27.68** |
| proj `m=1024 n=1378 k=1024` | 18.64 | 17.04 | −1.61 |
| refine, 11 passes | 275.07 | 379.58 | **0.72x** |

**The wave model is wrong for these shapes.** The split-K reduce — three
extra partial buffers read plus one write over the whole output, per call —
costs more than the occupancy it buys. Only proj gains, and its 1.61 ms is
0.58 % of the refine total, below this run's own round-to-round spread
(274.38 / 275.07 / 277.83 ms = 1.3 %). A tile-aware rule that split only
shapes with <= 96 tiles would be worth at most ~0.6 %, inside the noise, so
**the knob was reverted and nothing was added to the stack.**

The measurement window was not clean (an unrelated process was using the
GPU), so the absolute ms above are not evidence. The per-shape sign and size
are: fc1 is 3.0x slower and qkv 1.8x slower, far outside any noise, and both
arms were interleaved round by round.

## What patch 0008 buys: the CPU per-node profile

`LOOPMAP_CPU_PERF_LOGGER=1` on the real f16 checkpoint, S=2 @ 336×512, 11
executed steps (25764 nodes):

| op | nodes | ms | share |
|---|---|---|---|
| MUL_MAT | 3378 | 45423.4 | 57.5 % |
| ADD | 7277 | 8328.6 | 10.6 % |
| FLASH_ATTN_EXT | 556 | 6477.2 | 8.2 % |
| MUL | 5613 | 5833.8 | 7.4 % |
| CONT | 4732 | 4707.7 | 6.0 % |
| UNARY | 573 | 3905.4 | 4.9 % |
| NORM | 2175 | 2603.2 | 3.3 % |
| CONCAT | 693 | 686.9 | 0.9 % |
| SUB | 588 | 650.6 | 0.8 % |
| IM2COL | 25 | 102.5 | 0.1 % |
| CONV_TRANSPOSE_2D | 2 | 60.2 | 0.1 % |

(Absolute ms were taken while the gate matrix was using the same box; the
*shares* are the number that matters.)

This is also the answer to "why is the C++ side 0.28–0.45× of torch on CUDA":
the CPU profile says `MUL_MAT` is 57.5 % of the node time, and on CUDA the f16
tier stages its weights **F32**, so those GEMMs run the F32/TF32 cuBLAS path
while torch runs bf16 autocast on tensor cores. No patch in this stack closes
that; it is a builder-side staging decision (the MVR `f16_native_prefixes()`
hook), and the builder's own comment records that an F16-activation variant
measured *slower* on this GPU (176 → 189 ms).

## Deliberately NOT ported, with the reason

| MVR patch | decision |
|---|---|
| 0001 hunks: `ggml_get_rows_typed` + narrow-row grid-stride, Vulkan `get_rows_vec.comp`, CUDA norm/group-norm F16, CUDA GN multi-block, im2col F16 src, cuBLAS direct-F16 dst | **Not reachable from LoopMap.** The graph calls `ggml_get_rows` zero times, `ggml_group_norm` zero times, and every activation is F32 (`ggml_im2col(..., GGML_TYPE_F32)`, `lin()` keeps F32 activations). `vulkan-shaders/get_rows_vec.comp` no longer exists in 1.2.0. |
| 0013 (CPU conv_transpose `k==s==2` tinyBLAS GEMM) | **Superseded by upstream.** In 1.2.0 `ggml_compute_forward_conv_transpose_2d_impl` is *already* a batched patch extraction + `ggml_call_mul_mat` GEMM + scatter; the serial permute + `vec_dot` path the patch targeted is gone, and the patch no longer applies. Its `wsize` companion hunk in `ggml-cpu.c` is equally obsolete. |
| 0004 / 0009 / 0011 (pad-replicate) | Out of scope by the plan: LoopMap has no replicate padding. |
| 0002 / 0003 (pi4 refiner + submconv) | Out of scope by the plan: pi4-only. |
| 0014 / 0015 / 0016 (0.27.0 repoint + GPU node timestamps) | Porting artefacts of the 0.24.0 → 0.27.0 move; nothing to re-point when starting from 1.2.0. |

## Two facts that contradict the plan's porting notes (recorded, not silently fixed)

1. The plan lists `vulkan-shaders/im2col.comp` among the files that are
   "unchanged 0.27 → 1.2.0, patch applies directly". **It is not unchanged**:
   1.2.0 has `A_TYPE val = A_TYPE(0);` where 0.27.0 had the float-local form,
   so MVR 0008's `im2col.comp` hunk does **not** apply and the shader was
   re-derived by hand. The other four files the plan lists
   (`im2col.cu`, `im2col.cuh`, `conv2d-transpose.cu`, `conv2d-transpose.cuh`)
   are byte-identical between 0.27.0 and 1.2.0, as claimed.
2. 1.2.0 keeps the Vulkan push-constant structs in a **hand-maintained**
   `src/ggml-vulkan/ggml-vulkan-push-constants.h` (0.27.0 generated them), so
   adding a push constant means editing the shader **and** that header; the
   build fails with an aggregate-initialisation error otherwise. Patch 0006
   carries both.

## Rebuild / re-verify after touching the stack

```bash
bash scripts/apply_ggml_patches.sh          # idempotent
bash scripts/verify_ggml_patch_stack.sh     # authoritative: RESULT: PASS
cmake --build build-cpu -j && cmake --build build-cuda -j && cmake --build build-vulkan -j
LOOPMAP_PY=... bash scripts/e2e_gate_matrix.sh loopmap   # iron rule: re-run every gate
```
