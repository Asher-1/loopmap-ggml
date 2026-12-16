# Quantized-tier gate, tier-matched reference

The three-layer gate compares the quantized cells against the **f32**
torch reference, so a tier can fail layer 2 (K_stop equality) purely
because its own rounding moved the signal across the cutoff. This
layer compares the same C++ cells against torch running the **same**
dequantized GGUF weights — the apples-to-apples comparison.

Result: **9/9 PASS** (the signal tolerance is each tier's own `cmp_gate_loopmap.TOL` value, never a new number).

| tier | mode | backend | ref K_stop | cpp K_stop | equal | signal max rel | signal tol | verdict |
|---|---|---|---|---|---|---|---|---|
| q8_0 | fixed | cpu | 4 | 4 | yes | 2.894e-02 | 3.0e-01 | PASS |
| q8_0 | fixed | cuda | 4 | 4 | yes | 2.863e-02 | 3.0e-01 | PASS |
| q8_0 | fixed | vulkan | 4 | 4 | yes | 3.323e-02 | 3.0e-01 | PASS |
| q8_0 | adaptive | cpu | 8 | 8 | yes | 4.332e-02 | 3.0e-01 | PASS |
| q8_0 | adaptive | cuda | 8 | 8 | yes | 3.867e-02 | 3.0e-01 | PASS |
| q8_0 | adaptive | vulkan | 8 | 8 | yes | 3.910e-02 | 3.0e-01 | PASS |
| q8_0 | firing | cpu | 4 | 4 | yes | 2.894e-02 | 3.0e-01 | PASS |
| q8_0 | firing | cuda | 4 | 4 | yes | 2.863e-02 | 3.0e-01 | PASS |
| q8_0 | firing | vulkan | 4 | 4 | yes | 3.323e-02 | 3.0e-01 | PASS |
