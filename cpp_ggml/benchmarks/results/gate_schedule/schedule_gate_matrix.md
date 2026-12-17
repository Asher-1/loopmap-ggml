# LoopMap ggml upstream-schedule gate matrix

run: 2026-12-17T22:23:34+08:00
geometry: S=2, 336x512; modes: fixed (K=4, cutoff 0),
adaptive (default rule, max 8), firing (cutoff 0.5).
kinds: auto = upstream LoopMapper defaults (accelerate=auto -> balanced,
memory_efficient=auto, W8A16 trunk weights) vs C++ default auto; sparse =
accelerate=sparse with sparse_budget=0.5, min_sampled_keys=64,
dense_token_threshold=0.
tiers: auto -> `w8a16`, sparse -> `sparse` (scripts/cmp_gate_loopmap.py).

binaries:
- cuda: `ce6dacd47afbba1edb917c502a97270d3e7b072b0c39f27a09fe4d268ae1fa68`
- vulkan: `b269f4503ad9bd8b23c3a7def0fdcec13290df88300d48415025fc1e28253267`

| backend | kind | profile | mode | result |
|---|---|---|---|---|
| cuda | auto | parity | fixed | PASS |
| cuda | auto | parity | adaptive | PASS |
| cuda | auto | parity | firing | PASS |
| cuda | auto | fast | fixed | PASS |
| cuda | auto | fast | adaptive | PASS |
| cuda | auto | fast | firing | PASS |
| cuda | sparse | parity | fixed | PASS |
| cuda | sparse | parity | adaptive | PASS |
| cuda | sparse | parity | firing | PASS |
| cuda | sparse | fast | fixed | PASS |
| cuda | sparse | fast | adaptive | PASS |
| cuda | sparse | fast | firing | PASS |
| vulkan | auto | parity | fixed | PASS |
| vulkan | auto | parity | adaptive | PASS |
| vulkan | auto | parity | firing | PASS |
| vulkan | auto | fast | fixed | PASS |
| vulkan | auto | fast | adaptive | PASS |
| vulkan | auto | fast | firing | PASS |
| vulkan | sparse | parity | fixed | PASS |
| vulkan | sparse | parity | adaptive | PASS |
| vulkan | sparse | parity | firing | PASS |
| vulkan | sparse | fast | fixed | PASS |
| vulkan | sparse | fast | adaptive | PASS |
| vulkan | sparse | fast | firing | PASS |
