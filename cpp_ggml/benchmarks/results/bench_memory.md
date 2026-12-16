# LoopMap — memory-efficient schedule: memory and latency

336x512, max_steps=2 (fixed K, no adaptive stopping), f16 GGUF, cuda.
Frames are a synthetic repetition of a real 2-view capture (this measures memory and time, not accuracy).

| views | arm | status | inference ms | peak GPU MiB (nvidia-smi) |
|---|---|---|---|---|
| 8 | cpp-plain | ok | 1403.7 | 14989 |
| 8 | cpp-plain-fast | ok | 781.3 | 13150 |
| 8 | cpp-me | ok | 938.4 | 12624 |
| 8 | cpp-me-offload | ok | 988.4 | 12624 |
| 8 | torch-plain | ok | 480.1 | 6932 |
| 8 | torch-me | ok | 288.2 | 7634 |
| 32 | cpp-plain | OOM | - | 12478 |
| 32 | cpp-plain-fast | ok | 3858.2 | 19330 |
| 32 | cpp-me | ok | 4599.7 | 17263 |
| 32 | cpp-me-offload | ok | 4808.4 | 17262 |
| 32 | torch-plain | ok | 1552.5 | 9334 |
| 32 | torch-me | ok | 1668.1 | 9682 |
| 64 | cpp-plain | OOM | - | 12121 |
| 64 | cpp-plain-fast | OOM | - | 12120 |
| 64 | cpp-me | ok | 11175.4 | 23205 |
| 64 | cpp-me-offload | ok | 11632.6 | 23202 |
| 64 | torch-plain | ok | 4050.1 | 12247 |
| 64 | torch-me | ok | 4282.2 | 12939 |
| 200 | cpp-plain | OOM | - | 14081 |
| 200 | cpp-plain-fast | OOM | - | 14081 |
| 200 | cpp-me | OOM | - | 14081 |
| 200 | cpp-me-offload | OOM | - | 14081 |
| 200 | torch-plain | ok | 24986.2 | 23610 |
| 200 | torch-me | ok | 25633.4 | 18858 |

Raw records: `bench_memory.json` next to this file.

## The S=200 row needs a smaller chunk

Every S=200 C++ arm above OOMs, including the chunked ones — but only because
this run used the python default `chunk_tokens=65536`, i.e. **96 frames of
DINOv3 activations per encoder chunk**, which does not fit on 24 GB at
336x512. With `chunk_tokens=8192` (12 frames per chunk) plus host offload the
same sequence runs:

| views | arm | status | inference ms | peak GPU MiB (nvidia-smi) |
|---|---|---|---|---|
| 200 | cpp-me-offload (chunk 8192) | ok | 59300.7 | 17656 |

(the plain schedule still OOMs at S=200 with both the parity and the fast
profile; torch-me at the same size is 25633.4 ms / 18858 MiB, torch-plain
24986.2 ms / 23610 MiB). The C++ schedule is ~2.3x slower than torch-me here
and uses slightly less device memory, but it is the only C++ configuration
that survives 200 views.
