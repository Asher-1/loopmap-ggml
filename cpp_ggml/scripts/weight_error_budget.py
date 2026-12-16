#!/usr/bin/env python3
"""Weight-space error budget for a quantized tier (CPU only, no GPU).

Answers a question the end-to-end metrics cannot: of the error the C++ tier
actually runs, how much is the TIER's own rounding and how much is added by the
implementation on top of it?

Three numbers per quantized tensor, all Frobenius-relative:

  tier   || W - dequant(quant(W)) || / || W ||
         the tier's own rounding — the only thing a better implementation
         cannot remove
  f16    || dequant - f16(dequant) || / || dequant ||
         what the C++ F16 dequant staging adds when it stores the dequantized
         weight as F16 (LOOPMAP_{CUDA_F16,VK}_DEQUANT_PREFIXES)
  total  || W - f16(dequant(quant(W))) || / || W ||
         what the C++ fast profile actually multiplies with

`dequant` is ggml's OWN C dequantizer (libggml-base.so, the same routine the
C++ staging calls), and gguf-py's independent numpy dequantizer is
cross-checked against it on a sample: a disagreement between the two would be
an implementation-side defect that a tier-matched torch arm — which reads the
GGUF through gguf-py — cannot see.

Usage:
  python3 scripts/weight_error_budget.py q8_0 [--sample 4] [--top 15]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

CPP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CPP / "scripts"))

import gguf  # noqa: E402
from probe_quant_tier_torch import build_fwd_map  # noqa: E402

LIB = ctypes.CDLL(str(CPP / "build-cpu/lib/libggml-base.so"))

# tier -> (C dequantizer, block elements, block bytes). Only the shipped
# quantized tier is supported; the K-quant tiers were removed
# (models/MODEL_CARDS.md).
DQ = {
    "q8_0": ("dequantize_row_q8_0", 32, 34),
}


def _dequantizer(name):
    f = getattr(LIB, name)
    f.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
    ]
    f.restype = None
    return f


def ggml_dequant(raw_u8, rows, cols, tier):
    """ggml's own row dequantizer, one row at a time."""
    name, blck, tsize = DQ[tier]
    f = _dequantizer(name)
    raw = np.ascontiguousarray(raw_u8).reshape(rows, cols // blck * tsize)
    out = np.empty((rows, cols), dtype=np.float32)
    for r in range(rows):
        f(
            raw[r].ctypes.data_as(ctypes.c_void_p),
            out[r].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cols,
        )
    return out


def ref_slice(sd, torch_key, part):
    """The f32 checkpoint tensor behind a GGUF key, in converter layout."""
    t = sd[torch_key]
    if torch_key.endswith(".attn.qkv.bias"):
        mk = torch_key + "_mask"
        if mk in sd:
            t = t * sd[mk].to(t.dtype)
    if part is None:
        return t.float().numpy()
    rows = t.shape[0] // 3
    sl = {
        "q": slice(0, rows),
        "k": slice(rows, 2 * rows),
        "v": slice(2 * rows, 3 * rows),
    }[part]
    return t[sl].float().numpy()


def rel(a, b):
    """||a - b||_F / ||b||_F"""
    nb = float(np.linalg.norm(b))
    return 0.0 if nb == 0.0 else float(np.linalg.norm(a - b)) / nb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tier", choices=list(DQ))
    ap.add_argument("--sample", type=int, default=4)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument(
        "--out",
        default="",
        help="default: benchmarks/results/weight_error_budget_<tier>.json",
    )
    args = ap.parse_args()

    t0 = time.time()
    sd = load_file(
        str(CPP / "models/pytorch/loopmap/model.safetensors"), device="cpu"
    )
    fwd = build_fwd_map(sd.keys())
    path = CPP / f"models/gguf/loopmap-{args.tier}.gguf"
    if not path.exists():
        raise SystemExit(f"{path} is missing; export the tier first")
    r = gguf.GGUFReader(str(path))
    qtype = gguf.GGMLQuantizationType[args.tier.upper()]

    inv: dict[str, int] = {}
    for t in r.tensors:
        inv[t.tensor_type.name] = inv.get(t.tensor_type.name, 0) + 1
    print(f"type inventory: {inv}", flush=True)

    rows_out = []
    cross = []
    num_t = den_t = num_s = den_s = 0.0
    n_q = 0
    for t in r.tensors:
        if t.tensor_type != qtype:
            continue
        if t.name not in fwd:
            print("  !! quantized tensor not in the forward map:", t.name)
            continue
        torch_key, part = fwd[t.name]
        ref = ref_slice(sd, torch_key, part)
        R, C = ref.shape
        dq = ggml_dequant(t.data, R, C, args.tier)
        dq16 = dq.astype(np.float16).astype(np.float32)
        num_t += float(np.linalg.norm(dq - ref)) ** 2
        den_t += float(np.linalg.norm(ref)) ** 2
        num_s += float(np.linalg.norm(dq16 - dq)) ** 2
        den_s += float(np.linalg.norm(dq)) ** 2
        rows_out.append(
            {
                "name": t.name,
                "shape": [int(R), int(C)],
                "elems": int(R) * int(C),
                "rel_tier": rel(dq, ref),
                "rel_f16stage": rel(dq16, dq),
                "rel_total": rel(dq16, ref),
                "max_abs_tier": float(np.abs(dq - ref).max()),
                "ref_absmax": float(np.abs(ref).max()),
            }
        )
        n_q += 1
        if len(cross) < args.sample:
            npy = gguf.dequantize(np.asarray(t.data), t.tensor_type)
            npy = npy.astype(np.float32).reshape(R, C)
            d = float(np.abs(npy - dq).max())
            cross.append({"name": t.name, "max_abs_ggufpy_vs_ggml": d})
            print(f"  cross-check {t.name}: max|ggufpy - ggml| = {d:.3e}")

    rows_out.sort(key=lambda x: -x["rel_tier"])
    g_tier = float(np.sqrt(num_t / den_t))
    g_f16 = float(np.sqrt(num_s / den_s))
    agg: dict[str, list] = {}
    for x in rows_out:
        p = x["name"].split(".")[0]
        a = agg.setdefault(p, [0.0, 0, 0])
        a[0] += x["rel_tier"] ** 2 * x["elems"]
        a[1] += int(x["elems"])
        a[2] += 1

    print(f"\n{n_q} quantized tensors in {time.time() - t0:.1f}s")
    print(f"GLOBAL tier  rel = {g_tier:.6e}")
    print(f"GLOBAL f16st rel = {g_f16:.6e}  (of the dequantized weights)")
    print(f"ratio f16st/tier = {g_f16 / g_tier:.4f}")
    print(f"\nworst {args.top} by tier error:")
    for x in rows_out[: args.top]:
        print(
            f"  {x['name']:52s} {str(x['shape']):14s} "
            f"tier={x['rel_tier']:.4e} f16={x['rel_f16stage']:.2e} "
            f"tot={x['rel_total']:.4e}"
        )
    print("\nper-prefix RMS of rel_tier (element-weighted):")
    for p, (s, n, c) in sorted(agg.items()):
        print(f"  {p:10s} n={c:4d} elems={n:12d} rms={np.sqrt(s / n):.4e}")

    out = Path(
        args.out
        or CPP / "benchmarks/results" / f"weight_error_budget_{args.tier}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "tier": args.tier,
                "gguf": str(path),
                "n_quantized": n_q,
                "type_inventory": inv,
                "global_rel_tier": g_tier,
                "global_rel_f16stage": g_f16,
                "ratio_f16stage_over_tier": g_f16 / g_tier,
                "cross_check_ggufpy_vs_ggml": cross,
                "per_prefix_rms_rel_tier": {
                    p: float(np.sqrt(s / n)) for p, (s, n, c) in agg.items()
                },
                "per_prefix_counts": {p: c for p, (s, n, c) in agg.items()},
                "tensors": rows_out,
            },
            indent=2,
        )
        + "\n"
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
