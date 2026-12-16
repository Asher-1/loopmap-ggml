# LoopMap GGUF model cards

Every number in this file is a landed artifact under
[`../benchmarks/results/`](../benchmarks/results/); nothing is
inferred, extrapolated or averaged across sessions. Charts are in
[`../benchmarks/charts/`](../benchmarks/charts/) and are linked
inline. The measurement box is 32 cores / 94 GB RAM / one RTX 4090 (no second
GPU), ggml v1.2.0, commit `4b32604`; the 2026-12-16 00:11 build
produced the re-run gate matrices and the loop-continuation state API/CLI
was rebuilt on top of it at 00:39-00:43 (CPU / CUDA / Vulkan; model graph
numerics unchanged since 00:11), after the camera-head exact-F32 fix and the
upstream `load_images` preprocessing alignment; the 2026-12-15 fast-profile
alignment and camera-head defaults are compiled in.

How to read the three columns of evidence:

| layer | question it answers | where |
|---|---|---|
| gate matrix | does C++ equal torch on the same weights, per backend × mode × tier | `gate/`, `gate_fast/` |
| tier-matched | is a gap the *tier* or the *implementation* | `*_tiermatched.md`, `tier_attribution.md` |
| official bench | does it hold up on real data end to end | `bench_official_eth3d_*.md`, `bench_latency_*.json` |

---

## Shipped set

| file | size | tensors | role | status |
|---|---|---|---|---|
| `loopmap-f16.gguf` | 2.295 GB | 1638 (1148 F32 + 490 F16) | default tier | **shipped** |
| `loopmap-q8_0.gguf` | 1.319 GB | 1638 (1179 F32 + 459 Q8_0) | 8-bit tier | **shipped** |
| `loopmap-tiny-f32.gguf` | 0.118 GB | 758 (all F32) | graph / loop regression only | **shipped, not an accuracy model** |

### Where to get them

All three shipped files are published on Hugging Face, in the same multi-model
GGUF repo that holds the other reconstruction models this project is benchmarked
against:

> <https://huggingface.co/Asher-1/multi_view_recon/tree/main>

| file on Hugging Face | size | matches local |
|---|---|---|
| `loopmap-f16.gguf` | 2.295 GB | byte-identical to `models/gguf/loopmap-f16.gguf` |
| `loopmap-q8_0.gguf` | 1.319 GB | byte-identical to `models/gguf/loopmap-q8_0.gguf` |
| `loopmap-tiny-f32.gguf` | 0.118 GB | byte-identical to `models/gguf/loopmap-tiny-f32.gguf` |

```bash
# huggingface_hub >= 0.30 (the older binary is `huggingface-cli download`)
hf download Asher-1/multi_view_recon \
    loopmap-f16.gguf loopmap-q8_0.gguf loopmap-tiny-f32.gguf \
    --local-dir models/gguf
```

or, from Python:

```python
from huggingface_hub import hf_hub_download

hf_hub_download(
    "Asher-1/multi_view_recon", "loopmap-f16.gguf", local_dir="models/gguf"
)
```

`loopmap-tiny-f32.gguf` is a **regression fixture, not an accuracy model**: random
weights with a different head geometry that only exercise the graph and the loop.
It is published so the tiny gate can run without a torch env; rebuild it in
seconds instead if you prefer:

```bash
python scripts/convert_loopmap_to_gguf.py --tiny \
    models/gguf/loopmap-tiny-f32.gguf --outtype f32
```

That repo also carries `dust3r-*`, `mapanything-*`, `moge2-*`, `moge3-*`,
`pi3-*`, `pi3x-*`, `pi4-*` and `vggt-*` GGUFs. They belong to other models —
download them by name if you want them, but do not drop them into
`models/gguf/`, where every script resolves `loopmap-<tier>.gguf` by convention.

## Removed

| file | size | why |
|---|---|---|
| `loopmap-q5_K.gguf` | 0.902 GB | −5.5 points fast / −12.5 parity, and 17 % slower than `q8_0` — [see below](#loopmap-q5_kgguf--not-supported) |
| `loopmap-q6_K.gguf` | 1.05 GB | flips `K_stop` in `firing` on all three backends — [see below](#loopmap-q6_kgguf--not-supported) |
| `loopmap-f32.gguf` | 4.27 GB | zero consumers, bit-equivalent to the checkpoint, re-exportable |
| `loopmap-tiny-q5_K.gguf` | 0.110 GB | zero consumers |

`loopmap-f32.gguf` is still re-exportable with
`scripts/convert_loopmap_to_gguf.py`. The K-quant tiers are not: their support
was deleted from the exporter, `cmp_gate_loopmap.py` and every benchmark arm,
not just their GGUF files.

---

## `loopmap-f16.gguf` — shipped, default tier

The reference tier. Its tolerances in `scripts/cmp_gate_loopmap.py` are the
tightest in the set, calibrated on the parity profile where it is bit-exact.

**Gate matrix** — 9/9 PASS on both profiles (parity and fast).

The fast profile used to fail all six f16 GPU cells
(`cuda-f16-{fixed,adaptive,firing}`, `vulkan-f16-{fixed,adaptive,firing}`):
the flash-attention kernels round Q/K/V to F16 (18× the parity error on the
encoder attention), and on CUDA the F16-accumulation GEMMs compound that
across the recurrent passes. The shipped fast default fixes the source, not
the thresholds (`STATUS.md`, "Fast-profile alignment" / "Camera-head exact-F32
fix"): on CUDA the 24 encoder blocks run exact (mul_mat/softmax) attention with
FP32 GEMMs, the once-per-inference linears keep FP32 accumulation (patch
0005), the recurrent `agg.` linears stay on FP16 accumulation and the camera
head (`cam.`) runs exact F32 (`cuda_f32_gemm_hit`); on Vulkan the encoder and
camera-head linears (coopmat, `bb.`/`cam.`) and flash attention accumulate in
FP32. **No threshold was changed.** The cost is +4 to +17 ms (see the latency
table); the rejected alternatives are priced in `STATUS.md` (full F32
accumulation everywhere: 286 ms CUDA / 353 ms Vulkan; full exact attention on
CUDA: 647 ms).

![gate matrix](../benchmarks/charts/gate_matrix_heatmap.png)

![gate profiles](../benchmarks/charts/gate_profile_compare.png)

**Official ETH3D dense-n-view** (130 sets × 2 views, 512×336, seed 777,
torch bf16 autocast with **TF32 off**, fast profile `--cpp-fast`):

| arm | torch | cpp | \|diff\| | K_stop equal |
|---|---|---|---|---|
| CUDA | 89.846 | 89.692 | 0.154 | 125/130 |
| Vulkan | 89.846 | 89.692 | 0.154 | 126/130 |

`pose_auc_5` (2026-12-15 21:03-22:04 re-run on the camera-head-fixed binaries).
All seven continuous metrics agree to ≤ 3.7e-3 (CUDA max 3.09e-3 on
`pointmaps_inlier_thres_103`, Vulkan max 3.71e-3 on `ray_dirs_err_deg`). The
historical 2026-12-15 01:49-02:25 table (torch 86.462 with TF32 on vs cpp
86.615 / 86.308) and the 2026-12-14 xval record
(`bench_official_eth3d_cuda_f16_xval.md`, 86.462 / 86.462, max diff 1.03e-2)
belong to the pre-camera-head-fix defaults and are kept as history.

**Latency** (2026-12-15 22:56-23:01 session, same binary, interleaved arms, fast profile):

| arm | cpp ms | torch ms | passes | ratio |
|---|---|---|---|---|
| CUDA adaptive | 270.44 | 309.26 | 11 / 11 | 1.144× |
| CUDA `--max-steps 11` | 270.92 | 309.39 | 11 / 11 | 1.142× |
| Vulkan adaptive | 290.62 | 309.16 | 11 / 11 | 1.064× |
| Vulkan `--max-steps 11` | 291.01 | 309.20 | 11 / 11 | 1.063× |

![latency arms](../benchmarks/charts/latency_arms.png)

---

## `loopmap-q8_0.gguf` — shipped, 8-bit tier

The best trade in the set: 57.5 % of the f16 size, no measurable accuracy
cost, no speed cost.

**Gate matrix** — 9/9 PASS on both profiles.

**Official ETH3D** (130 sets × 2 views, 512×336, seed 777, torch bf16 autocast
with **TF32 off**, fast profile `--cpp-fast`):

| arm | torch | cpp | \|diff\| | K_stop equal |
|---|---|---|---|---|
| CUDA | 89.846 | 89.846 | 0.000 | 126/130 |
| Vulkan | 89.846 | 90.154 | 0.308 | 125/130 |
| **CUDA, tier-matched** | 90.000 | 89.846 | 0.154 | 125/130 |
| **Vulkan, tier-matched** | 90.000 | 90.154 | 0.154 | 124/130 |

Re-run 2026-12-15 21:03–22:54 on the camera-head-fixed binaries
(`bench_official_eth3d_{cuda,vulkan}_q8_0.md`,
`bench_official_eth3d_{cuda,vulkan}_q8_0_tiermatched.md`). The tier-matched arm
hands torch the same dequantized `loopmap-q8_0.gguf` weights (torch returns
90.000 on both backends). With 2 views the per-set AUC is quantised to 20
points, so one set = 0.154 on the 130-set mean: CUDA is one set below its
tier-matched arm, Vulkan one set above, and the tier's own rounding is +0.154
(one set gain). Continuous metrics agree to ≤ 4.9e-3 (CUDA) / ≤ 9.9e-3
(Vulkan) on `ray_dirs_err_deg`, and ≤ 1e-3 on the other six (pointmaps AbsRel
0.0002 / 0.0001). The historical 2026-12-15 01:49–02:51 rows (torch 86.462 with
TF32 on / camera head F16: CUDA 86.923, Vulkan 87.538, tier-matched 86.923 and
parity 86.923) remain in `tier_attribution.md` as the pre-fix record; the +0.462
CUDA gain they showed against the f32 reference was the tier's own rounding.

**Weight-space error budget** (`weight_error_budget_q8_0.json`): tier error
5.81e-3 global relative; F16 staging adds only 2.07e-4 (3.6 % of the tier's
own); `gguf-py` and the ggml dequantizer agree **bit-for-bit** on every sampled
tensor.

**Latency**:

| arm | cpp ms | torch ms | passes | ratio |
|---|---|---|---|---|
| CUDA adaptive | 270.61 | 309.10 | 11 / 11 | 1.142× |
| CUDA `--max-steps 11` | 270.77 | 309.05 | 11 / 11 | 1.141× |
| Vulkan adaptive | 291.84 | 309.16 | 11 / 11 | 1.059× |
| Vulkan `--max-steps 11` | 292.62 | 309.27 | 11 / 11 | 1.057× |

![tier pareto](../benchmarks/charts/tier_pareto.png)

![tier attribution](../benchmarks/charts/tier_attribution.png)

---

## `loopmap-tiny-f32.gguf` — shipped, not an accuracy model

Random weights and a **different head geometry** from the release checkpoint
(`patch 16 / embed 64 / depth 4 / heads 4` vs the release
`patch 16 / embed 1024 / depth 24 / heads 16`). It exists to verify the graph
and the refinement loop, not to say anything about accuracy.

- Gate matrix: 3/3 PASS, CPU only, 64×64, S=2, all three modes.
- Referenced by `scripts/e2e_gate_matrix.sh` (tiny row) and
  `scripts/stage_alignment.sh` (default GGUF), and by the C++ tests.
- Rebuildable in seconds: `scripts/convert_loopmap_to_gguf.py --tiny`.

Do not read any accuracy number off this file.

---

## `loopmap-q5_K.gguf` — not supported

Removed 2026-12-14. It is the smallest K-quant tier and it is **not worth
shipping**: it has neither an accuracy nor a speed advantage over `q8_0`.
> **Historical measurement policy:** all numbers in this section were measured
> in the 2026-12-14/15 sessions with torch TF32 on and the camera head on F16
> (f32-weights torch reference 86.462). The relative tier conclusions stand;
> the current matched-policy shipped-arm numbers are in the f16 / q8_0
> sections above and `tier_attribution.md` "Current revision".

> **Support was deleted, not just the file.** The converter no longer maps this
> outtype, `cmp_gate_loopmap.py` has no tolerance row for it, the gate matrix
> and every benchmark arm default to `f16` / `q8_0` only, and no chart or
> script references it. Everything below is the landed evidence of why, kept
> as a record: it cannot be re-run without re-adding the tier.

### 1. It overshoots under the parity profile — −6.9 points on top of the tier's own

q5_K inflates the stopping signal. Under the exact-f32 parity profile that
pushes 16 of 130 sets one pass past the cutoff, into territory where the
refinement has already converged and the extra pass moves the pose away from
the answer:

| arm | cpp passes | cpp `pose_auc_5` | vs tier-matched torch |
|---|---|---|---|
| q5_K **parity** (exact f32, TF32 off) | **623** | **74.000** | **−6.923** |
| q5_K fast (TF32 + F16 GEMM) | 608 | 81.231 | +0.308 |
| q5_K fast + FP32 accumulation | 606 | 82.000 | +1.077 |

On those 16 sets the pass-3 signal sits at **0.201–0.236** against a cutoff of
**0.2**; f16 lands at 0.15–0.19 on the same sets. A 130-set audit gives a
last-pass signal median of 0.166 for q5_K/parity against f16's 0.144 — the tier
inflates the signal by 15–25 % and lands a large share of sets on the cutoff.

The fast profile does not show it: TF32's 10-bit mantissa compresses the
`z_k − z_{k−1}` difference the signal is the RMSE of, pulling the pass-3 signal
back under the cutoff (median 0.142, vs f16's 0.144). The gate matrix never sees
it either — q5_K passes 9/9 on both profiles, because its per-tier tolerances
are set at 3× its own noise floor.

**Both readings are deterministic and both reproduce.** `q5_K/parity` returns
623 passes and 74.000 on four independent runs, identical on 130/130 sets every
time; `fast + FP32 accumulation` returns 606. An earlier revision of this file
claimed q5_K was irreproducible because two landed tables disagreed (74.000 vs
81.538). That was wrong: the 81.538 table's provenance says `profile = parity`
but its C++ arm matches `fast + LOOPMAP_F16_GEMM_ACC32=1` on **130/130 sets**,
so it is a mislabelled fast arm, not a second parity answer.

![q5_K protocols](../benchmarks/charts/q5_K_protocols.png)

### 2. No accuracy advantage — −5.538 points, and it is the tier's own

| arm | torch | cpp | impl | tier | `K_stop` equal |
|---|---|---|---|---|---|
| CUDA q5_K, tier-matched, fast | 80.923 | 81.231 | +0.308 | **−5.538** | 127/130 |
| Vulkan q5_K, tier-matched, fast | 80.923 | 81.077 | +0.154 | **−5.538** | 127/130 |
| CUDA q5_K, tier-matched, **parity** | 80.923 | 74.000 | **−6.923** | **−5.538** | 115/130 |
| CUDA q8_0, tier-matched, fast | 86.923 | 86.923 | +0.000 | +0.462 | 125/130 |

Hand torch the q5_K weights and it loses 5.538 points **on its own** — that part
is the tier, and no amount of implementation work removes it. On the fast
profile the C++ then comes out +0.308 *above* that arm, i.e. no
implementation-side deficit; under parity the implementation term is −6.923
instead, for the reason in item 1. Weight-space budget
(`weight_error_budget_q5_K.json`): tier error 3.81e-2 — **6.6× q8_0's 5.81e-3** —
while F16 staging adds only 2.07e-4, and the two independent dequantizers agree
bit-for-bit.

### 3. No speed advantage — it runs 13 passes where the others run 11

| arm | cpp ms | passes | ratio vs torch |
|---|---|---|---|
| CUDA q5_K adaptive | 296.44 | **13** | 1.042× |
| CUDA f16 adaptive | 253.35 | 11 | 1.218× |
| CUDA q8_0 adaptive | 253.96 | 11 | 1.212× |
| **Vulkan q5_K adaptive** | 337.65 | **13** | **0.916× — slower than torch** |
| Vulkan q8_0 adaptive | 288.51 | 11 | 1.076× |

The kernels are *not* the problem: at equal pass count
(`--max-steps 11`) q5_K is 256.46 ms against f16's 255.57 and q8_0's 255.48 —
within 0.35 %. The entire 17 % penalty is the two extra passes. The tier-matched
speed arm confirms it is the tier: torch handed the q5_K weights also runs 13
passes (362.84 ms, cpp 297.91 ms, 1.218× — the same ratio f16 gets).

### 4. The trade is not worth it

| | q8_0 | q5_K |
|---|---|---|
| size | 1.319 GB | 0.902 GB (−32 %) |
| `pose_auc_5` (fast, CUDA) | 86.923 | 81.231 |
| `pose_auc_5` (parity, CUDA) | 86.615 | **74.000** |
| loss vs f32 reference (fast) | +0.462 | −5.231 |
| CUDA latency | 253.96 ms @ 11 | 296.44 ms @ 13 (+17 %) |
| Vulkan latency | 288.51 ms @ 11 | 337.65 ms @ 13 (+17 %) |

q5_K saves 0.42 GB and pays for it with 5.5 points of accuracy on the fast
profile, 12.5 points on the parity profile, and 17 % of latency. It is **not
shipped**, and the GGUF is removed from `models/gguf/`.

> Latency rows in this section were measured 2026-12-14, before the 2026-12-15
> fast-profile alignment default (the tier's own numbers stand; current-binary
> latency is in the two shipped-tier tables above). The tier's own −5.538
> points and the two extra passes are not fixable — they
> are the tier's rounding, proven by the tier-matched arm and the weight-space
> budget. The −6.923 parity overshoot in item 1 is implementation-side and
> could in principle be tuned, but tuning it would not make q5_K competitive
> with q8_0 either.

---

## `loopmap-q6_K.gguf` — not supported

Removed 2026-12-15. **Support was deleted, not just the file**, exactly like
`q5_K`: the converter no longer maps the `q6_K` outtype, `cmp_gate_loopmap.py`
has no tolerance row for it, the gate matrix / benchmarks / charts / launcher
default to `f16` / `q8_0` only, and its gate cells and probe evidence were
deleted with it. Do not re-add or re-test it: reproducing any number would
require re-adding the outtype and its gate row first.

- **Why it is not supported:** `q6_K` fails layer 2 (`K_stop` equality) in the
  `firing` mode on all three backends. Its rounding moves the pass-4 stopping
  signal above the 0.5 cutoff (C++ 0.591 vs the f32 torch reference 0.467), so
  the loop stops at pass 5 instead of pass 4. Tier-matched probing proved this
  is the tier's own property, not a C++ defect: torch flips `K_stop` 4 → 5 the
  moment it is handed the same dequantized weights.
- **No accuracy or size argument either:** q6_K's numerical error is *larger*
  than `q8_0`'s (signals worst 2.72e-1 vs 1.10e-1), because `q8_0` spends 8 bits
  per weight while `q6_K` spends about 6.5.

---

## Cross-cutting evidence

![tier error vs tolerance](../benchmarks/charts/tier_error_vs_tol.png)

![gate metrics grid](../benchmarks/charts/gate_metrics_grid.png)

![tier matched signals](../benchmarks/charts/tier_matched_signals.png)

![official ETH3D arms](../benchmarks/charts/official_eth3d_arms.png)

![evidence coverage](../benchmarks/charts/evidence_coverage.png)

![memory scaling](../benchmarks/charts/memory_scaling.png)

![stage alignment](../benchmarks/charts/stage_alignment.png)

![TDX multiview](../benchmarks/charts/tdx_multiview.png)

![patch levers A/B](../benchmarks/charts/patch_levers_ab.png)

![latency torch vs cpp](../benchmarks/charts/latency_torch_vs_cpp.png)

### Reading caveats that apply to every table above

- **`K_stop` is input-dependent.** A tier can agree with the reference on one
  frame set and disagree on another. q5_K agrees with f16/q8_0 on the gate
  frames (adaptive 8, fixed/firing 4) and needs 13 passes instead of 11 on the
  latency frames. Never generalise "this tier does not flip" from a single
  frame set — quote the pass counts with every speed number.
- **Threshold metrics have a resolution floor.** `pose_auc_5` is quantized to
  multiples of 20 per set, so one set crossing 5° moves a 130-set mean by
  0.154. Convert any sub-point difference into "how many sets flipped" and
  check that the continuous metrics order the arms the same way before calling
  it precision.
- **Per-tier tolerances are regression gates, not equivalence claims.** Each is
  set at roughly 3× that tier's own measured nine-cell noise floor; q5_K's
  floors (points 7.0, pose_enc 2.0) are far wider than q8_0's, which is why it
  can pass 9/9 and still lose 5.5 points on real data.
- **Absolute milliseconds are not comparable across sessions.** Only the
  same-session interleaved arms are; `latency_arms.png` stamps each bar with
  its session date for exactly this reason.

### Where the numbers come from

| claim | file |
|---|---|
| gate verdicts | `gate/*.json`, `gate_fast/*.json` |
| official ETH3D | `bench_official_eth3d_{cuda,vulkan}_*.md` + `*.sets.json` |
| paper TDX large-scene check (aligned) | adaptive 2–32: `bench_tdx_tav2_wb_matched.md/.json`, `bench_tdx_scannetpp_matched.md/.json`; fixed K=4: `bench_tdx_{tav2_wb,scannetpp}_fixed4.md/.json`; full paper counts 2–128 fixed K=1: `bench_tdx_{tav2_wb,scannetpp,eth3d}_views2_128_k1.md/.json` (pre-alignment `*_f32ref` / old files are marked SUPERSEDED) |
| latency | `bench_latency_{cuda,vulkan}_*.json` |
| tier vs implementation | `tier_attribution.md` / `.json` |
| weight error | `weight_error_budget_{q8_0,q5_K}.json` |
| memory schedule | `bench_memory.md` / `.json` |
| roll-up | `REPORT.md`, `STATUS.md` |
