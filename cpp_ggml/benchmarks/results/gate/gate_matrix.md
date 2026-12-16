# LoopMap ggml gate matrix

run: 2026-12-16T21:29:25+08:00
profile: parity (LOOPMAP_GATE_FAST=unset)
geometry: S=2, 336x512; modes: fixed (K=4, cutoff 0),
adaptive (default rule, max 8), firing (cutoff 0.5).

binaries:
- cpu: `c0c33d4d970111ee73a6ee1d2c989afd02f904297d4b52b402631231a44ba8f9`
- cuda: `c0201dc6bacdf35996c2de00b746213e9a16fe307925a99caa04fb1eb84543cd`
- vulkan: `f0aa02af032b893e3477970db713c5fe13beb63cef3979bb2d62abb0c887cbaa`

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
