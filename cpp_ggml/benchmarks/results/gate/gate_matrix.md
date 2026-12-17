# LoopMap ggml gate matrix

run: 2026-12-17T22:26:42+08:00
profile: parity (LOOPMAP_GATE_FAST=unset)
geometry: S=2, 336x512; modes: fixed (K=4, cutoff 0),
adaptive (default rule, max 8), firing (cutoff 0.5).

binaries:
- cpu: `23603af94f1faa02d2326c9c7e013e6a695c09b92fcacc83f8cee88e1f0e15ba`
- cuda: `ce6dacd47afbba1edb917c502a97270d3e7b072b0c39f27a09fe4d268ae1fa68`
- vulkan: `b269f4503ad9bd8b23c3a7def0fdcec13290df88300d48415025fc1e28253267`

| backend | tier | mode | result |
|---|---|---|---|
| cpu | f16 | fixed | PASS |
| cpu | f16 | adaptive | PASS |
| cpu | f16 | firing | PASS |
| cpu | q8_0 | fixed | PASS |
| cpu | q8_0 | adaptive | PASS |
| cpu | q8_0 | firing | PASS |
| cuda | f16 | fixed | PASS |
| cuda | f16 | adaptive | PASS |
| cuda | f16 | firing | PASS |
| cuda | q8_0 | fixed | PASS |
| cuda | q8_0 | adaptive | PASS |
| cuda | q8_0 | firing | PASS |
| vulkan | f16 | fixed | PASS |
| vulkan | f16 | adaptive | PASS |
| vulkan | f16 | firing | PASS |
| vulkan | q8_0 | fixed | PASS |
| vulkan | q8_0 | adaptive | PASS |
| vulkan | q8_0 | firing | PASS |
| cpu | tiny-f32 | fixed | PASS |
| cpu | tiny-f32 | adaptive | PASS |
| cpu | tiny-f32 | firing | PASS |
