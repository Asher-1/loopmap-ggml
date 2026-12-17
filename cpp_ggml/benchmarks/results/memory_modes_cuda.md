# Memory-efficient modes on CUDA (on / offload / low_vram)

Command shape (S=2, 336x512, real f16 checkpoint, fast profile, one pass,
`LOOPMAP_NO_SINGLE_TILE=1` forces the chunked inventory so the mode itself is
observable; `low_vram` additionally overrides the offload threshold to 0 to
exercise its host path on this small geometry):

```bash
LOOPMAP_NO_SINGLE_TILE=1 build-cuda/bin/loopmap-cli \
  --model models/gguf/loopmap-f16.gguf --bin <frames> --H 336 --W 512 --S 2 \
  --device cuda --memory-efficient {on|offload|low_vram} \
  --max-steps 1 --no-adaptive --no-f32-accuracy
```

Observed log lines:

```text
on:       memory=on (chunk=65536, offload>-1)       ... offload=device  (81 graphs)
offload:  memory=offload (chunk=65536, offload>0)    ... offload=host    (79 graphs)
low_vram: memory=low_vram (chunk=16384, offload>0)   ... offload=host    (79 graphs)
```

All three return 0 and build the same shared-pool inventory (the two offload
modes omit the device-tap graph). `on` keeps x_0/the latent/taps on device;
`offload` moves them to host; `low_vram` is the upstream 16,384-token /
250,000-patch preset (the override above only makes the host path visible on
this small gate geometry). `low_vram`/`offload` share the same tile code, and
the runtime test `test_schedule_equivalence` covers the chunked and host-offload
state paths bit-identically.
