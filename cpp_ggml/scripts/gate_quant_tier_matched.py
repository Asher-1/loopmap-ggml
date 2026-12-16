#!/usr/bin/env python3
"""Tier-matched gate layer for the quantized tiers (plan P0.5, layer 2 fix).

The three-layer gate compares the C++ quantized (`q8_0`) cells against the
**f32** torch reference, so a quantized tier can fail layer 2 (K_stop equality)
purely because the tier's own rounding moved the stopping signal across the
cutoff — which says nothing about the C++ implementation.
`probe_quant_tier_torch.py` proves that: torch flips K_stop the moment it is
handed the very weights the C++ tier uses.

This script turns that proof into a gate: for every quantized tier it builds the
torch model on the **dequantized weights read back from the exported GGUF** (the
exact bytes the C++ loads), runs the three gate rules, and compares the C++
cells against THAT reference — K_stop must be equal and the per-pass signals
must sit inside the gate's own signal tolerance. Nothing is re-thresholded: the
tolerance is `cmp_gate_loopmap.TOL[tier]["signal"]`, i.e. the very number the
f32-reference gate applies to that tier.

Writes `benchmarks/results/gate_quant_tier_matched.{json,md}`.

Usage:
  python3 scripts/gate_quant_tier_matched.py \
      --frames /tmp/loopmap-gate/ref_firing.frames.bin --S 2 --H 336 --W 512
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

CPP = Path(__file__).resolve().parent.parent
REPO = CPP.parent
for p in (str(REPO), str(CPP / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import gguf  # noqa: E402
from cmp_gate_loopmap import TOL  # noqa: E402
from convert_loopmap_to_gguf import rename_key  # noqa: E402

from loopmap.models import LoopMap  # noqa: E402
from loopmap.models.adaptive_stopping import (  # noqa: E402
    AdaptiveStoppingConfig,  # noqa: E402
)

BACKENDS = ["cpu", "cuda", "vulkan"]
# the three gate modes, spelled exactly as e2e_gate_matrix.sh spells them
MODES = {
    "fixed": dict(cutoff=0.0, max_steps=4),
    "adaptive": dict(cutoff=0.2, max_steps=8),
    "firing": dict(cutoff=0.5, max_steps=8),
}


# The signal tolerance is NOT a constant: it is the tier's own value from
# `cmp_gate_loopmap.TOL`, the table the f32-reference gate uses, so this layer
# never re-thresholds anything (a near-zero difference of two nearly equal
# latents is why those values are wide by construction).
def signal_tol(tier: str) -> float:
    return float(TOL[tier]["signal"])


def build_fwd_map(keys):
    fwd = {}
    for k in keys:
        if k.endswith(".attn.qkv.bias_mask"):
            continue
        if k.endswith(".attn.qkv.weight") or k.endswith(".attn.qkv.bias"):
            base, tail = k.rsplit(".qkv.", 1)
            for part in ("q", "k", "v"):
                fwd[rename_key(f"{base}.{part}.{tail}")] = (k, part)
        else:
            fwd[rename_key(k)] = (k, None)
    return fwd


def load_gguf_tensors(path):
    r = gguf.GGUFReader(str(path))
    out = {}
    for t in r.tensors:
        data = np.asarray(t.data)
        if t.tensor_type in (
            gguf.GGMLQuantizationType.F32,
            gguf.GGMLQuantizationType.F16,
        ):
            val = data.astype(np.float32)
        else:
            val = gguf.dequantize(data, t.tensor_type).astype(np.float32)
        out[t.name] = val
    return out


def build_model_with_tier(ckpt, gguf_path):
    model = LoopMap.from_checkpoint(ckpt)
    sd = model.state_dict()
    fwd = build_fwd_map(sd.keys())
    gt = load_gguf_tensors(gguf_path)
    new, fused = {}, {}
    for mapped, (torch_key, part) in fwd.items():
        if mapped not in gt:
            continue
        shape = (
            sd[torch_key].shape
            if part is None
            else (sd[torch_key].shape[0] // 3, *sd[torch_key].shape[1:])
        )
        val = torch.from_numpy(gt[mapped]).reshape(shape)
        if part is None:
            new[torch_key] = val.to(sd[torch_key].dtype)
        else:
            fused.setdefault(torch_key, {})[part] = val
    for torch_key, parts in fused.items():
        new[torch_key] = torch.cat([parts["q"], parts["k"], parts["v"]], 0).to(
            sd[torch_key].dtype
        )
    for k in sd:
        if k.endswith(".attn.qkv.bias_mask"):
            new[k] = torch.ones_like(sd[k])
    for k, v in sd.items():
        if k not in new:
            new[k] = v
    miss, unexp = model.load_state_dict(new, strict=False)
    if miss or unexp:
        raise RuntimeError(
            f"state_dict mismatch: missing={miss[:4]} unexpected={unexp[:4]}"
        )
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--S", type=int, default=2)
    ap.add_argument("--H", type=int, default=336)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument(
        "--ckpt", default=str(CPP / "models/pytorch/loopmap/model.safetensors")
    )
    ap.add_argument(
        "--tiers",
        default="q8_0",
        help="only the shipped quantized tier (q8_0); the K-quant tiers were "
        "removed with their converter support (models/MODEL_CARDS.md)",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--gate-dir",
        default="/tmp/loopmap-gate",
        help="where the last gate run left its cpp_<cell>.meta.json",
    )
    ap.add_argument(
        "--out",
        default=str(CPP / "benchmarks/results/gate_quant_tier_matched.json"),
    )
    args = ap.parse_args()

    frames = np.fromfile(args.frames, dtype=np.float32).reshape(
        args.S, 3, args.H, args.W
    )
    imgs = torch.from_numpy(frames).unsqueeze(0).to(args.device)
    gate_dir = Path(args.gate_dir)

    rows = []
    for tier in args.tiers.split(","):
        if tier not in TOL:
            raise SystemExit(
                f"tier {tier!r} has no tolerance row: the K-quant tiers were "
                "removed with their support (models/MODEL_CARDS.md)"
            )
        gguf_path = CPP / f"models/gguf/loopmap-{tier}.gguf"
        if not gguf_path.exists():
            print(f"[skip] {tier}: {gguf_path} missing")
            continue
        model = build_model_with_tier(args.ckpt, gguf_path)
        model = model.to(args.device).eval().requires_grad_(False)
        tol = signal_tol(tier)
        for mode, cfg in MODES.items():
            stopping = AdaptiveStoppingConfig(
                cutoff=cfg["cutoff"], patience=1, max_steps=cfg["max_steps"]
            )
            with torch.inference_mode():
                out = model(imgs, stopping, ())
            ref_k = int(out.stop_steps[0])
            ref_sig = [float(x) for x in out.signals.reshape(-1).tolist()]
            for backend in BACKENDS:
                meta = gate_dir / f"cpp_{backend}-{tier}-{mode}.meta.json"
                if not meta.exists():
                    rows.append(
                        {
                            "tier": tier,
                            "mode": mode,
                            "backend": backend,
                            "status": "no cpp cell",
                        }
                    )
                    continue
                cm = json.loads(meta.read_text())
                csig = [float(x) for x in cm["signals"]]
                n = min(len(csig), len(ref_sig))
                rel = max(
                    (
                        abs(csig[i] - ref_sig[i]) / max(abs(ref_sig[i]), 1e-9)
                        for i in range(n)
                    ),
                    default=0.0,
                )
                k_eq = int(cm["stop_step"]) == ref_k
                rows.append(
                    {
                        "tier": tier,
                        "mode": mode,
                        "backend": backend,
                        "status": "ok",
                        "ref_k_stop": ref_k,
                        "cpp_k_stop": int(cm["stop_step"]),
                        "k_stop_equal": k_eq,
                        "signal_max_rel": rel,
                        "signal_tol": tol,
                        "ref_signals": ref_sig,
                        "cpp_signals": csig,
                        "pass": bool(k_eq and rel <= tol),
                    }
                )
                print(
                    f"{tier:5s} {mode:8s} {backend:6s} "
                    f"ref K={ref_k} cpp K={cm['stop_step']} "
                    f"equal={k_eq} signal_rel={rel:.3e} tol={tol:.1e} "
                    f"{'PASS' if (k_eq and rel <= tol) else 'FAIL'}"
                )
        del model
        torch.cuda.empty_cache()

    n_ok = [r for r in rows if r.get("status") == "ok"]
    summary = {
        "geometry": {"S": args.S, "H": args.H, "W": args.W},
        "reference": "torch running the dequantized weights of the same GGUF",
        "cells": len(n_ok),
        "pass": sum(1 for r in n_ok if r["pass"]),
        "fail": sum(1 for r in n_ok if not r["pass"]),
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")

    md = [
        "# Quantized-tier gate, tier-matched reference",
        "",
        "The three-layer gate compares the quantized cells against the **f32**",
        "torch reference, so a tier can fail layer 2 (K_stop equality) purely",
        "because its own rounding moved the signal across the cutoff. This",
        "layer compares the same C++ cells against torch running the **same**",
        "dequantized GGUF weights — the apples-to-apples comparison.",
        "",
        f"Result: **{summary['pass']}/{summary['cells']} PASS** "
        "(the signal tolerance is each tier's own `cmp_gate_loopmap.TOL` "
        "value, never a new number).",
        "",
        "| tier | mode | backend | ref K_stop | cpp K_stop | equal | "
        "signal max rel | signal tol | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.get("status") != "ok":
            md.append(
                f"| {r['tier']} | {r['mode']} | {r['backend']} | - | - | "
                f"- | - | - | {r['status']} |"
            )
            continue
        md.append(
            f"| {r['tier']} | {r['mode']} | {r['backend']} | "
            f"{r['ref_k_stop']} | {r['cpp_k_stop']} | "
            f"{'yes' if r['k_stop_equal'] else 'NO'} | "
            f"{r['signal_max_rel']:.3e} | {r['signal_tol']:.1e} | "
            f"{'PASS' if r['pass'] else 'FAIL'} |"
        )
    Path(args.out).with_suffix(".md").write_text("\n".join(md) + "\n")
    print(f"{summary['pass']}/{summary['cells']} PASS -> {args.out}")


if __name__ == "__main__":
    main()
