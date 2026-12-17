# Multi-process sparse resume evidence

Command:

```bash
./build-cpu/bin/test_sp_dist models/gguf/loopmap-tiny-f32.gguf \
    /tmp/tiny_ref_now.frames.bin 2 64 64 cpu
```

The test spawns a real second process (`--worker 1 2 ... sparse`), runs a
two-pass fresh `run_dist`, saves `LoopMapState` through the v2 file codec,
loads it, and resumes to pass 4. The worker restores its own sparse k-means
session from the SpComm blob exchange; rank 0 gathers both sessions back.

Measured output (`sparse_resume_dist.log`):

```text
multi-process: pose 0.000e+00 c2w 0.000e+00 intr 0.000e+00 depth 0.000e+00 points 0.000e+00 signals 0.000e+00
in-process sparse sp: K_stop=4 executed=4 signals=3
sparse resume dist: pose 0.000e+00 depth 0.000e+00 points 0.000e+00 signals 0.000e+00 sessions=2
ALL TESTS PASSED
```

- sparse final pass: bit-identical to the uninterrupted in-process sparse SP
  reference (pose / depth / points / signals all 0.0)
- `loaded.sparse_sessions.size() == 2` and every rank's per-layer centroid
  vector was non-empty before the file round trip
- the same result is reproduced by `test_sp_dist` on CUDA and Vulkan with the
  tiny model (two processes sharing one GPU; both `pose/depth/points/signals
  0.0`, `sessions=2`). The CPU run is the canonical CI check because it needs
  no GPU visibility.
- binaries: CPU `c9bf7261…`, CUDA `df5489d3…`, Vulkan `61c2cb08…` (final
  2026-12-17 build; full gate hashes in `gate/gate_matrix.md`).
