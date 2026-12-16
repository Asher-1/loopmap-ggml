#!/usr/bin/env python3
"""Is a quantized tier's K_stop flip a C++ defect, or inherent to the tier?

A quantized gate cell can fail the layer-2 criterion (K_stop equality)
against the **f32** torch reference because the tier's own rounding moved the
signal across the cutoff. That is a comparison between a **quantized** C++
model and an **f32** torch model, so the flip can be either (a) the tier's own
rounding error or (b) a defect in the C++ path for that tier.

This script settles it by giving the **torch** model exactly the weights the
C++ tier uses — the dequantized tensors read back from the exported
`loopmap-<tier>.gguf`, mapped through the converter's own key mapping in reverse
(q/k/v re-fused, `bias_mask` neutralised because the GGUF bias is already
folded) — and running the same stopping rule. If torch then also stops one
pass later, the flip is inherent to the tier and there is nothing to fix in
the C++.

The tier is taken from `--gguf`'s file name and every result key is named
after it, so a probe of one tier cannot produce a file that claims another.
The original user of this probe was the removed `q6_K` tier (its rounding
flips K_stop in firing on all three backends); that tier's support and
evidence were deleted with it, see models/MODEL_CARDS.md.

Usage:
  python3 scripts/probe_quant_tier_torch.py \
      --frames /tmp/loopmap-gate/ref_adaptive.frames.bin --S 2 --H 336 --W 512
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
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(CPP / "scripts") not in sys.path:
    sys.path.insert(0, str(CPP / "scripts"))

import gguf  # noqa: E402
from convert_loopmap_to_gguf import rename_key  # noqa: E402

from loopmap.models import LoopMap  # noqa: E402
from loopmap.models.adaptive_stopping import (  # noqa: E402
    AdaptiveStoppingConfig,  # noqa: E402
)


def build_fwd_map(keys):
    """torch key -> (mapped GGUF key, part) exactly as the converter writes."""
    fwd = {}
    for k in keys:
        if k.endswith(".attn.qkv.bias_mask"):
            continue  # dropped by apply_k_bias_mask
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
        if (
            t.tensor_type == gguf.GGMLQuantizationType.F32
            or t.tensor_type == gguf.GGMLQuantizationType.F16
        ):
            val = data.astype(np.float32)
        else:
            val = gguf.dequantize(data, t.tensor_type).astype(np.float32)
        out[t.name] = val
    return out


def apply_gguf_tier_weights(model, gguf_path):
    """Load the tier's own dequantized weights into a torch LoopMap (CPU).

    The reverse of the converter's key mapping: q/k/v are re-fused and the
    `bias_mask` is neutralised because the GGUF bias is already folded. Shared
    with `bench_torch_loopmap.load_model`, so the tier-matched SPEED arm runs
    exactly the weights the tier-matched ACCURACY gate runs.

    Returns (model, info); info carries the mapping counts so a caller can
    refuse to measure an arm whose mapping is not clean.
    """
    sd = model.state_dict()
    fwd = build_fwd_map(sd.keys())
    gt = load_gguf_tensors(gguf_path)

    new, fused, missing = {}, {}, []
    for mapped, (torch_key, part) in fwd.items():
        if mapped not in gt:
            missing.append(mapped)
            continue
        val = torch.from_numpy(gt[mapped]).reshape(
            sd[torch_key].shape
            if part is None
            else (sd[torch_key].shape[0] // 3, *sd[torch_key].shape[1:])
        )
        if part is None:
            new[torch_key] = val.to(sd[torch_key].dtype)
        else:
            fused.setdefault(torch_key, {})[part] = val
    for torch_key, parts in fused.items():
        new[torch_key] = torch.cat([parts["q"], parts["k"], parts["v"]], 0).to(
            sd[torch_key].dtype
        )
    # the GGUF bias is ALREADY multiplied by the mask, so neutralise the mask
    for k in sd:
        if k.endswith(".attn.qkv.bias_mask"):
            new[k] = torch.ones_like(sd[k])
    # anything the converter does not write keeps its f32 value
    for k, v in sd.items():
        if k not in new:
            new[k] = v

    miss, unexp = model.load_state_dict(new, strict=False)
    info = {
        "tensors": len(new),
        "missing": list(miss),
        "unexpected": list(unexp),
        "gguf_keys_not_mapped": missing,
    }
    return model, info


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
        "--gguf",
        default=str(CPP / "models/gguf/loopmap-q8_0.gguf"),
        help="the tier's GGUF, handed to torch verbatim. The K-quant tiers "
        "were removed with their converter support (models/MODEL_CARDS.md), "
        "so the default is the shipped 8-bit tier.",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--cutoff",
        type=float,
        default=None,
        help="stopping cutoff; None = the model's own default "
        "rule. The failing gate cell uses 0.5 with "
        "--max-steps 8.",
    )
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument(
        "--cpp-meta",
        default="",
        help="a C++ gate cell's .meta.json to compare the signals "
        "against (e.g. /tmp/loopmap-gate/cpp_cpu-q8_0-"
        "firing.meta.json)",
    )
    ap.add_argument(
        "--out",
        default=str(CPP / "benchmarks/results/quant_tier_probe.json"),
    )
    args = ap.parse_args()

    # The tier is whatever `--gguf` points at; every result key below is named
    # after it so a probe of one tier cannot land a file that claims another.
    tier = Path(args.gguf).stem.replace("loopmap-", "") or "tier"

    if not Path(args.gguf).exists():
        # Name the tier that was actually asked for: the removed K-quant tiers
        # were dropped for different reasons, and a hard-coded line would
        # misdescribe any other probe.
        why = {
            "q6_K": "its rounding flips K_stop in the firing mode on all three "
            "backends, so it was never shipped",
        }.get(tier, "it is not one of the shipped tiers")
        if tier in ("f32", "f16", "q8_0"):
            fix = (
                "  python3 scripts/convert_loopmap_to_gguf.py "
                "models/pytorch/loopmap/model.safetensors "
                f"models/gguf/loopmap-{tier}.gguf --outtype {tier}"
            )
        else:
            fix = (
                "  that tier's support was removed from the converter; its "
                "landed evidence is in benchmarks/results/"
                "tier_attribution.md and models/MODEL_CARDS.md"
            )
        raise SystemExit(
            f"{args.gguf} is missing. The {tier} tier was dropped and its "
            f"GGUF deleted: {why}. To reproduce that evidence:\n{fix}"
        )

    frames = np.fromfile(args.frames, dtype=np.float32).reshape(
        args.S, 3, args.H, args.W
    )
    imgs = torch.from_numpy(frames).unsqueeze(0).to(args.device)
    stopping = None
    if args.cutoff is not None or args.max_steps is not None:
        stopping = AdaptiveStoppingConfig(
            cutoff=args.cutoff if args.cutoff is not None else 0.2,
            patience=args.patience,
            max_steps=args.max_steps if args.max_steps is not None else 32,
        )

    def run(tag):
        model = LoopMap.from_checkpoint(args.ckpt).to(args.device).eval()
        model.requires_grad_(False)
        with torch.inference_mode():
            out = model(imgs, stopping, ())
        sig = [float(x) for x in out.signals.reshape(-1).tolist()]
        res = {
            "tag": tag,
            "stop_steps": list(out.stop_steps),
            "executed_steps": int(out.executed_steps),
            "signals": sig,
        }
        print(
            f"{tag}: stop_steps={res['stop_steps']} "
            f"executed={res['executed_steps']} "
            f"signals={[round(s, 4) for s in sig]}"
        )
        return res

    base = run("torch f32 (the gate reference)")

    # ---- now the SAME weights the C++ tier uses, run by torch ----
    model = LoopMap.from_checkpoint(args.ckpt)
    model, info = apply_gguf_tier_weights(model, args.gguf)
    miss, unexp, missing = (
        info["missing"],
        info["unexpected"],
        info["gguf_keys_not_mapped"],
    )
    print(
        f"state_dict: {info['tensors']} tensors, missing={len(miss)}, "
        f"unexpected={len(unexp)}, gguf keys not mapped={len(missing)}"
    )
    if miss:
        print("  missing:", miss[:6])
    if unexp:
        print("  unexpected:", unexp[:6])
    if missing:
        print("  unmapped gguf names:", missing[:6])

    model = model.to(args.device).eval()
    model.requires_grad_(False)
    with torch.inference_mode():
        out = model(imgs, stopping, ())
    sig = [float(x) for x in out.signals.reshape(-1).tolist()]
    quant = {
        "tag": f"torch + the {tier} weights the C++ tier uses",
        "stop_steps": list(out.stop_steps),
        "executed_steps": int(out.executed_steps),
        "signals": sig,
    }
    print(
        f"{quant['tag']}: stop_steps={quant['stop_steps']} "
        f"executed={quant['executed_steps']} "
        f"signals={[round(s, 4) for s in sig]}"
    )

    res = {
        "geometry": {"S": args.S, "H": args.H, "W": args.W},
        "tier": tier,
        "gguf": args.gguf,
        "stopping": None
        if stopping is None
        else {
            "cutoff": stopping.cutoff,
            "patience": stopping.patience,
            "max_steps": stopping.max_steps,
        },
        "torch_f32": base,
        f"torch_with_{tier}_weights": quant,
        "k_stop_equal": base["stop_steps"] == quant["stop_steps"],
        "note": f"if torch itself flips K_stop once it is given the {tier} "
        "weights, the gate FAIL is the tier's own rounding error and "
        "not a C++ defect",
    }
    if args.cpp_meta:
        cm = json.loads(Path(args.cpp_meta).read_text())
        cs = [float(x) for x in cm["signals"]]
        n = min(len(cs), len(sig))
        rel = [abs(cs[i] - sig[i]) / max(abs(sig[i]), 1e-9) for i in range(n)]
        res["cpp_cell"] = {
            "meta": args.cpp_meta,
            "stop_step": cm["stop_step"],
            "executed_steps": cm["executed_steps"],
            "signals": cs,
        }
        res[f"cpp_vs_torch_{tier}_signal_max_rel"] = max(rel) if rel else None
        res[f"cpp_vs_torch_{tier}_k_stop_equal"] = (
            cm["stop_step"] == quant["stop_steps"][0]
        )
        print(
            f"C++ cell {Path(args.cpp_meta).name}: K_stop="
            f"{cm['stop_step']} vs torch+{tier} {quant['stop_steps'][0]} "
            f"(equal={res[f'cpp_vs_torch_{tier}_k_stop_equal']}), "
            f"signal max rel="
            f"{res[f'cpp_vs_torch_{tier}_signal_max_rel']:.3e}"
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print("K_stop equal:", res["k_stop_equal"], "-> wrote", args.out)


if __name__ == "__main__":
    main()
