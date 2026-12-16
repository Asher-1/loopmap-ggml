# Quantized-tier gate, tier-matched reference

The three-layer gate compares the quantized cells against the **f32**
torch reference, so a tier can fail layer 2 (K_stop equality) purely
because its own rounding moved the signal across the cutoff. This
layer compares the same C++ cells against torch running the **same**
dequantized GGUF weights — the apples-to-apples comparison.

Result: **18/18 PASS** (the signal tolerance is each tier's own `cmp_gate_loopmap.TOL` value, never a new number). The `q5_K` rows are historical evidence of a removed tier (models/MODEL_CARDS.md); the `q6_K` rows were removed with that tier.

| tier | mode | backend | ref K_stop | cpp K_stop | equal | signal max rel | signal tol | verdict |
|---|---|---|---|---|---|---|---|---|
| q8_0 | fixed | cpu | 4 | 4 | yes | 3.129e-02 | 3.0e-01 | PASS |
| q8_0 | fixed | cuda | 4 | 4 | yes | 3.129e-02 | 3.0e-01 | PASS |
| q8_0 | fixed | vulkan | 4 | 4 | yes | 3.129e-02 | 3.0e-01 | PASS |
| q8_0 | adaptive | cpu | 8 | 8 | yes | 4.015e-02 | 3.0e-01 | PASS |
| q8_0 | adaptive | cuda | 8 | 8 | yes | 4.016e-02 | 3.0e-01 | PASS |
| q8_0 | adaptive | vulkan | 8 | 8 | yes | 4.014e-02 | 3.0e-01 | PASS |
| q8_0 | firing | cpu | 4 | 4 | yes | 3.129e-02 | 3.0e-01 | PASS |
| q8_0 | firing | cuda | 4 | 4 | yes | 3.129e-02 | 3.0e-01 | PASS |
| q8_0 | firing | vulkan | 4 | 4 | yes | 3.129e-02 | 3.0e-01 | PASS |
| q5_K | fixed | cpu | 4 | 4 | yes | 5.466e-02 | 1.7e+00 | PASS |
| q5_K | fixed | cuda | 4 | 4 | yes | 1.468e-02 | 1.7e+00 | PASS |
| q5_K | fixed | vulkan | 4 | 4 | yes | 4.020e-02 | 1.7e+00 | PASS |
| q5_K | adaptive | cpu | 8 | 8 | yes | 1.924e-01 | 1.7e+00 | PASS |
| q5_K | adaptive | cuda | 8 | 8 | yes | 9.250e-02 | 1.7e+00 | PASS |
| q5_K | adaptive | vulkan | 8 | 8 | yes | 4.376e-02 | 1.7e+00 | PASS |
| q5_K | firing | cpu | 4 | 4 | yes | 5.466e-02 | 1.7e+00 | PASS |
| q5_K | firing | cuda | 4 | 4 | yes | 1.468e-02 | 1.7e+00 | PASS |
| q5_K | firing | vulkan | 4 | 4 | yes | 4.020e-02 | 1.7e+00 | PASS |
