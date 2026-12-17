# W8A16 tolerance, root-cause and kernel-performance report (2026-12-17)

Scope: the CUDA/Vulkan C++/ggml fast path (W8A16 resident trunk weights),
its numeric contract against the old staging path and against the upstream
PyTorch/Triton default schedule, and the kernel-level speed work needed to
reach it without relaxing any gate.

## 1. What was wrong: the numbers that were hidden by the old tier tolerance

The W8A16 resident path and the old staging-time dequant reference
(`LOOPMAP_W8A16_DEQUANT_STAGE=1`) implement the same per-output-channel INT8
quantization and should produce the same GEMM inputs.  Before the fix,
CUDA fast with 11 fixed passes measured:

| metric | before: max_rel (resident vs oldstage) | before: mean_rel | old `w8a16` TOL |
|---|---:|---:|---:|
| signal | 7.058e-03 | 3.357e-03 | 8.0e-02 |
| pose_enc | 5.392e-03 | 5.822e-04 | 1.1e-01 |
| c2w | 6.121e-02 | 5.658e-03 | 6.5e-01 |
| intrinsics | 9.057e-05 | 8.599e-06 | 1.3e-03 |
| depth | 1.011e-03 | 2.736e-04 | 1.0e-02 |
| points | 1.209e-01 | 1.770e-03 | 1.2e+00 |

Vulkan had the same defect with a slightly different magnitude (c2w 8.18e-2,
points 2.36e-1, signal 1.79e-2 before the fix).  Every row passed the old
tier tolerance (~2.5x a stale floor), which is exactly why the old gate could
not distinguish a legitimate quantization difference from an implementation
bug.

## 2. Root-cause localisation (positive fixes, not tolerance changes)

### 2.1 Quantization scale rounding (first independent cause)

The upstream `W8A16Linear` contract is per-output-channel symmetric INT8:
`scale = absmax / 127` in **float32**, `q = round_half_even(w / scale)` in
`[-127, 127]`, dequantized as `q * scale` in the compute dtype.

The first resident implementation stored the scale only where ggml Q8_0 puts
it: an **fp16 block scale** replicated across the row's 32-wide blocks.  That
rounds every row scale to an 11-bit fp16 value before the GEMM.  Measured
decomposition on `loopmap-f16.gguf`:

* 432 trunk weight rows: quantized-weight RMS relative difference 3.43e-4,
  max 9.77e-4, consistent with one fp16 ULP on the per-row scale;
* single pass, normalized output difference: RMS 2.6e-4, max 2.6e-4;
* with the gate's 1% denominator floor, max_rel amplifies a near-zero
  component (c2w view-0 identity residue, quaternion components, points that
  project through the origin) by up to ~100x, producing the 5e-3 ... 1.2e-1
  rows above.  The underlying perturbation was nevertheless real and not
  acceptable for a same-format reference path.

Fix: the resident Q8_0 tensor now stores only the exact int8 payload
(`d = 1`, 34-byte blocks kept for layout compatibility), and a separate
**F32 per-output-row scale tensor** is created beside it.  `lin()` passes that
scale through `ggml_mul_mat_ext(..., scale_a, ...)`.  The CUDA dequant kernel
reads the F32 scale and writes `fp16(q * scale_f32)`; the Vulkan backend has a
matching `dequant_q8_0_scale.comp` shader/pipeline that consumes binding 2's
F32 scale and disables the post-scale pass.  Its first version mirrored
upstream's scalar 16-bit stores and cost 451.9 ms on the fixed-11 Vulkan run;
rewriting it to convert 16 contiguous elements per thread with two 16-byte
vector stores (`packHalf2x16`) restored **321.6 ms** (the pre-exact 321.9 ms
level) with identical bits.  The MMQ comparison arm keeps the
Q8_0 block layout (it is a separate q8_1-activation arm, not the weight-only
reference).

### 2.2 Accumulation-policy mismatch (second independent cause)

After fixing the F32 scale, a residual resident-vs-oldstage difference
remained.  `lin()` sets a CUDA `GGML_PREC_F32` src1 marker on the `agg.,cam.`
skip linears to force FP16 accumulation in cuBLAS (patch 0005).  The marker
check in `ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>` tested only
`src0 == GGML_TYPE_F16`; the resident weights are `GGML_TYPE_Q8_0` and were
missed, so the resident path stayed on ACC32 while the F16-staged reference
used FP16 accumulate.  The marker now covers Q8_0 too (excluding the MMQ
speed arm), so both paths execute the identical cuBLAS compute type and
alpha/beta.

After both fixes the resident and old-staging paths are **bit-identical** on
CUDA and Vulkan: all six metrics have max_rel = mean_rel = rms_rel =
max_abs_rel = 0.0 and bit_exact = yes at 11 fixed passes and at K=1, with
identical K_stop/executed steps.  The result is enforced by a new hard gate
in `scripts/bench_w8a16.py` (zero tolerance; a non-zero delta fails the
script).

Per-kernel K/V F16 fusion and the raw-F16 linear output described in section
6 were each verified bit-exact against the pre-change baseline, so they did
not introduce a trade-off in exchange for speed.

## 3. Survey: how ggml/llama.cpp, CUDA/Vulkan and PyTorch/Triton set error gates

The tolerance design below follows the common practice across these
ecosystems: **separate exactness invariants from cross-implementation
regression floors, and calibrate the latter from a measured noise floor with
roughly 2-3x headroom.**

* **ggml / llama.cpp.** Quantization quality is judged with distributional
  metrics (perplexity delta, KL divergence against the F16 model) and
  per-quant-type calibration; Q8_0 is treated as near-lossless and reference
  comparisons are run against the same dequantization format.  ggml's own
  format is block-wise (Q8_0: 32 int8 + fp16 block scale), whereas upstream
  LoopMap W8A16 is per-output-channel with an F32 scale; keeping the exact
  F32 scale is therefore the only way to make the resident representation
  match the upstream contract.  See llama.cpp `docs/quantization.md` /
  `tools/quantize`, the `llama-perplexity` KL-divergence workflow, and
  `ggml/src/ggml-quants.c` (`block_q8_0`):
  <https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h>,
  <https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md>.
* **PyTorch.** `torch.testing.assert_close` uses
  `|a-b| <= atol + rtol*|b|` with dtype defaults (fp32 rtol 1.3e-6 / atol
  1e-5, fp16 rtol 1e-3 / atol 1e-5, bf16 rtol 1.6e-2 / atol 1e-5), and its
  documentation explicitly recommends `partial(assert_close, rtol=0, atol=0)`
  for exact equality checks.  This supports both: normalized/absolute error
  bounds in addition to a relative one, and a zero-tolerance gate when two
  paths are supposed to be the same arithmetic.
  <https://pytorch.org/docs/stable/testing.html>
* **CUDA / Triton.** Precision is a property of the configured compute type:
  cuBLAS `CUBLAS_COMPUTE_16F` vs `CUBLAS_COMPUTE_32F`, `CUBLAS_TF32_TENSOR_OP_MATH`,
  and Triton `tl.dot(input_precision=...)` (default `tf32` for f32 inputs;
  FP16/BF16 inputs have their own accumulator behavior).  A mismatch in
  compute type is a deterministic rounding difference and must be measured or
  eliminated, not hidden in a loose tolerance.  The same is true in Vulkan
  cooperative-matrix paths (`KHR_coopmat`/`NV_coopmat2` fp16 vs fp32
  accumulators).  See cuBLAS `cublasGemmEx` compute-type docs and Triton
  `triton.language.dot`:
  <https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex>,
  <https://triton-lang.org/main/python-api/generated/triton.language.dot.html>,
  <https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_cooperative_matrix.html>.
* **Gate margin.** In all of these projects regression gates sit a small
  multiple (typically 2-3x) above a measured deterministic noise floor; the
  margin covers compiler/driver reordering, not a different quantization
  contract.  A floor that is itself large because two arms run different
  schedules/precisions is a cross-implementation regression floor, not a
  license for an implementation defect.

## 4. Measured floors and the new W8A16 tolerance scheme

The raw-tier gate (`scripts/e2e_gate_matrix.sh`) keeps its existing f32 / f16
/ q8_0 rows.  The upstream-schedule W8A16 tier is measured over
CUDA/Vulkan x {parity, fast} x {fixed4, adaptive8, firing}
(`scripts/e2e_schedule_gate.sh`).  The previous table used stale floor values
and ~2.5x headroom.  Re-measured floors:

| metric | max_rel floor (1% denom) | old TOL | new TOL | new/floor | rms_rel floor | new rms TOL | max_abs/scale floor | new abs TOL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| signal | 3.133e-02 | 8.0e-02 | 6.3e-02 | 2.01x | 1.287e-02 | 2.6e-02 | 1.472e-02 | 3.0e-02 |
| pose_enc | 5.312e-02 | 1.1e-01 | 1.1e-01 | 2.07x | 4.822e-03 | 9.7e-03 | 6.376e-03 | 1.3e-02 |
| c2w | 2.482e-01 | 6.5e-01 | 6.5e-01 | 2.62x* | 1.983e-03 | 4.0e-03 | 5.094e-03 | 1.1e-02 |
| intrinsics | 5.898e-04 | 1.3e-03 | 1.2e-03 | 2.03x | 2.535e-04 | 5.1e-04 | 5.891e-04 | 1.2e-03 |
| depth | 3.470e-03 | 1.0e-02 | 7.0e-03 | 2.02x | 1.813e-03 | 3.7e-03 | 3.349e-03 | 6.8e-03 |
| points | 4.371e-01 | 1.2e+00 | 8.8e-01 | 2.01x | 2.895e-03 | 5.8e-03 | 5.491e-03 | 1.1e-02 |

`*` c2w max_rel keeps 6.5e-1 because a fixed **11-pass** run reaches 5.90e-1
on the near-zero rotation residue; the 1% denominator floor makes max_rel
unsuitable for further tightening there.  The new scale-normalized metrics
(`rms_rel = ||ref-cpp||_2 / ||ref||_2` and
`max_abs_rel = max|ref-cpp| / max|ref|`) do not have that near-zero
denominator and gate the same 11-pass run at 2.65e-3 / 6.26e-3, inside
4.0e-3 / 1.1e-2 with ~1.5-1.8x margin.

Design rules and trade-offs:

1. **Two levels of checks.** Same-implementation invariants (resident vs
   old-staging) use zero tolerance (bit-exact).  Cross-implementation floors
   (C++ fast upstream-auto vs PyTorch/Triton upstream default) use the
   measured floor with **2x headroom** (2.0-2.1x for all metrics except c2w's
   denominator-floor exception above), down from 2.5x / stale values.
2. **Primary metrics are scale-normalized.** `max_rel` with a 1% denominator
   floor is retained for continuity with the historical gate, but `rms_rel`
   and `max_abs_rel` are added for the W8A16 tier (`TOL_NORM` in
   `scripts/cmp_gate_loopmap.py`) so a perturbation of a near-zero component
   cannot be capped at 100x the tensor scale.  All 24 upstream-schedule cells
   (CUDA/Vulkan x parity/fast x auto/sparse x 3 modes) pass with these gates.
3. **Exact K_stop.** Layer-2 of `cmp_gate_loopmap.py` still requires exact
   `stop_step` / `stopped` / `executed_steps`; the adaptive rule can flip
   discontinuously, so numeric-only tolerance would be insufficient.
4. **Why not tighter than 2x:** the floor is dominated by legitimate
   PyTorch/Triton bf16/FP16 reference differences (weights bf16-rounded on the
   torch arm, FP16/FP32 compute mode on the C++ arm) and by the 11-pass
   recurrence accumulation; 1.0x would fail on any compiler/driver reorder.
   The new normalized bounds cut the effective acceptance window by ~100x
   relative to the old max_rel-only table (e.g. depth 3.5e-3 rms / 6.8e-3 abs
   instead of 1.0e-2 max_rel), while the zero-tolerance resident gate catches
   the class of bug that the old table missed.

## 5. Before / after evidence (resident vs old staging, fast, 11 passes)

CUDA (`benchmarks/results/w8a16_resident_cuda.{json,md}`) and Vulkan
(`w8a16_resident_vulkan.{json,md}`):

| metric | before max_rel | after max_rel | after mean_rel | after rms_rel | after max_abs_rel | bit_exact |
|---|---:|---:|---:|---:|---:|---|
| signal | 7.058e-03 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |
| pose_enc | 5.392e-03 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |
| c2w | 6.121e-02 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |
| intrinsics | 9.057e-05 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |
| depth | 1.011e-03 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |
| points | 1.209e-01 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |

(Vulkan before values: signal 1.793e-02, pose 1.104e-02, c2w 8.181e-02,
intrinsics 2.747e-04, depth 1.494e-03, points 2.359e-01; after: all 0.0 and
bit_exact=yes.)  Weight-buffer saving is unchanged at 1.058 GB (1.857 vs
2.915 GB); the controlled single-pass device-free delta is +1.059 GB on CUDA
and +1.056 GB on Vulkan.  Clean fixed-11 S=2 fast timings: CUDA resident
198.7 ms vs oldstage 191.5 / noq 187.9 / MMQ 293.7 ms; Vulkan resident
321.6 ms vs oldstage 305.2 / noq 305.3 ms (the vectorized exact dequant shader
brought Vulkan resident from 451.9 ms back to the old 321.9 ms level while
keeping every output bit-identical).

Regression wiring:

* `scripts/bench_w8a16.py` now records `max_rel`, `mean_rel`, `rms_rel`,
  `max_abs_rel` and `bit_exact` for all six metrics and fails with
  `RESULT: FAIL` unless resident vs old-staging is bit-exact and K_stop
  matches; `LOOPMAP_W8A16_MMQ=1` remains a separately reported comparison arm.
* `scripts/cmp_gate_loopmap.py` carries the tightened `TOL["w8a16"]` and the
  new `TOL_NORM["w8a16"]` rms/abs gates; `scripts/e2e_schedule_gate.sh` rerun
  is 24/24 PASS (all cells in `benchmarks/results/gate_schedule/`).
* Raw-tier `scripts/e2e_gate_matrix.sh` is 21/21 PASS on both parity
  (`benchmarks/results/gate/`) and fast (`gate_fast/`), including CPU, CUDA
  and Vulkan.
* C++ contract tests (`test_capi` tiny parity/fast, `test_fa_f32acc`,
  `test_s2_independence`, `test_schedule_options`, `test_schedule_equivalence`
  CPU/Vulkan) pass; the pre-existing CUDA tiny-model `test_schedule_equivalence`
  intrinsics deviation (recorded in `STATUS.md`) reproduces with every new
  control arm off and is unchanged.

## 6. Kernel-level speed work (same accuracy, bit-exact controls)

All of the following were validated against the previous output on CUDA fast
and parity: every pass metric is 0.0 max abs difference (bit-exact), and all
control env knobs restore the old path.

| optimization | what it removes / fuses | control arm |
|---|---|---|
| F16 K/V written by the fused QKV normalize+rope kernel (`f16_kv`) | two F32->F16 CPY kernels per attention block plus the in-flash F32 K/V conversion; K/V storage halved | `LOOPMAP_NO_CUDA_F16_LINEAR` (disables the F16 linear island) |
| Raw-F16 GEMM output + explicit F32 cast node | cuBLAS writes the F16 GEMM result directly (`dst_f16` in `ggml_cuda_mul_mat_cublas_impl`), and the chain/GELU/QKV fused kernels consume F16 in-register; no F16 temp + conversion kernel, no F32 raw tensor traffic | `LOOPMAP_NO_CUDA_F16_RAW=1` |
| QKV bias ADD fused into the QKV kernel (real `warp64` and grouped kernels) | one 3C x tokens F32 read/write pass per attention block | legacy matcher remains as fallback |
| Warp-per-token `head_dim=64` QKV normalize+rope kernel | block barriers/shared memory; lane owns (lane, lane+32) pair so LayerNorm XOR reduction and rope pair order stay bit-exact | `LOOPMAP_QKV_WARP_OFF=1` |
| Vectorized FC1 bias+GELU (half2/float2, 2D grid, no modulo) | scalar modulo/loads; still writes F16 output directly | `LOOPMAP_NO_GELU_VEC2=1` |
| Attention scale folded into `ggml_soft_max_ext` | the standalone F32 scale pass over the encoder score tensor | `LOOPMAP_NO_SM_FUSE=1` |
| Warp-chunked CUDA softmax (`256 < ncols <= 1024`) | 1024-thread rows with 347 idle threads; 256-thread kernel reproduces the same 32-chunk XOR reduction order | `LOOPMAP_NO_FAST_SOFTMAX=1` |
| Vectorized Vulkan exact dequant (`dequant_q8_0_scale`: 16 elements/thread, two 16-byte vector stores) | coalesced 32-byte stores replace upstream-style scalar 16-bit stores in the per-call Q8_0->F16 dequant; fixed-11 resident 451.9 -> 321.6 ms, bit-exact | always on (numeric output identical to the scalar version) |

Earlier levers from the same workstream (packed int8 resident weights, block
chain P1/P2/P3/FC1 fusion, F16 linear inputs for norm/GELU outputs, QKV
grouping) remain in place and are covered by the same bit-exact checks.

Measured end-to-end (S=2, 336x512, same benchmark protocol on both arms):

* **Before this round:** C++ upstream-auto fast = 315.7 ms vs torch upstream
  default (bf16/Triton) = 220.6 ms -> 0.699x (fixed 11-pass frame in
  `bench_latency_cuda_f16_upstream.json` history / STATUS).
* **Fixed 11-pass fast CLI (quick best-of-5):** 317.4 ms (old resident
  evidence) -> 230.2 ms (start of this round) -> **198.7 ms** final
  (1.60x vs the old resident evidence; all outputs bit-identical to the
  start-of-round fast baseline).
* **Official interleaved `scripts/bench_latency.py --upstream-schedule
  --no-f32-accuracy`** (python3.12 / torch 2.13.0+cu130, rounds=3, repeats=5,
  warmup=2, both arms adaptive 10 passes): C++ **182.4 ms** vs torch
  **188.6 ms** best, **1.034x**
  (`benchmarks/results/bench_latency_cuda_f16_upstream.json`), 10 passes on
  both arms (adaptive stopping matches: executed_steps [10,10,10] both).
  Clean GPU-free rerun rounds: C++ [182.4, 182.5, 182.5] ms, torch [190.3,
  188.6, 189.7] ms.

### Same-workload accuracy vs upstream PyTorch/Triton default

Fixed 11 passes, same generated frames, C++ upstream-auto fast vs torch
`LoopMapper(accelerate='auto', memory_efficient='auto')`
(`benchmarks/results/accuracy_cuda_f16_upstream_11pass.json`):

| metric | max_rel | rms_rel | max_abs_rel | gates |
|---|---:|---:|---:|---|
| signal | 4.610e-02 | 1.437e-02 | 1.168e-02 | PASS |
| pose_enc | 3.204e-02 | 2.487e-03 | 3.160e-03 | PASS |
| c2w | 5.896e-01 | 2.648e-03 | 6.264e-03 | PASS (max_rel uses the 0.65 11-pass exception; rms/abs ~1.5-1.8x margin) |
| intrinsics | 4.620e-04 | 2.472e-04 | 4.620e-04 | PASS |
| depth | 4.336e-03 | 1.920e-03 | 4.196e-03 | PASS |
| points | 5.697e-01 | 3.746e-03 | 7.663e-03 | PASS |

K_stop/executed steps match (11/11, stopped=false).
