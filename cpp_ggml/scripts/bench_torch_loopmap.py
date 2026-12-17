#!/usr/bin/env python3
"""Torch-side latency of the official LoopMap loop (the reference arm).

Measures the same workload the C++ CLI runs: fixed frames, the default
stopping rule, min-of-N after W warmups, CUDA events around the loop.

Usage:
  python3 scripts/bench_torch_loopmap.py --frames frames.bin --H 336 --W 512 \
      --S 2 --repeats 5 --warmup 2 [--f32] [--max-steps 0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loopmap.models import LoopMap  # noqa: E402
from loopmap.models.adaptive_stopping import (  # noqa: E402
    AdaptiveStoppingConfig,  # noqa: E402
)


def enable_tf32(enabled: bool = True) -> dict:
    """Reproduce the official timing configuration.

    `loopmap-benchmark-memory --tf32` ("enable CUDA matmul and cuDNN TF32 (used
    for README timings)") sets exactly these two flags, and the paper's timing
    protocol is "BF16 autocast with TF32 enabled for FP32 ops". torch defaults
    to `allow_tf32 = False`, so a timing arm that only turns on bf16 autocast is
    NOT the official configuration and makes any C++/torch ratio look better
    than it is. Returns the state actually set, for the evidence file.
    """
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled
    return {
        "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn": bool(torch.backends.cudnn.allow_tf32),
    }


def load_model(
    ckpt: str,
    device: str,
    f32: bool,
    tier_gguf: str = "",
    upstream_schedule: bool = False,
) -> LoopMap:
    """The reference arm, optionally running a tier's OWN weights.

    `tier_gguf` makes this the tier-matched arm: torch loads the dequantized
    tensors of `loopmap-<tier>.gguf`, so both sides do the same work per pass.
    Without it a quantized tier that flips K_stop (measured 2026-12-14 on a
    dropped K-quant tier: 13 passes where the f32 reference runs 11) would be
    compared against a torch arm that ran a different number of passes.

    `upstream_schedule` wraps the model in the upstream `LoopMapper` defaults
    (accelerate="auto", memory_efficient="auto": balanced accelerated global
    attention, chunked/offload ME schedule and W8A16 INT8 trunk weights on
    CUDA with Triton), i.e. the 08f4522 default inference path.
    """
    if upstream_schedule and tier_gguf:
        raise ValueError(
            "--upstream-schedule and --torch-tier-gguf cannot be combined"
        )
    if upstream_schedule and f32:
        raise ValueError(
            "--upstream-schedule uses the official BF16/Triton path and "
            "cannot be combined with --f32"
        )
    model = LoopMap.from_checkpoint(ckpt)
    if tier_gguf:
        import sys as _sys

        _here = str(Path(__file__).resolve().parent)
        if _here not in _sys.path:
            _sys.path.insert(0, _here)
        from probe_quant_tier_torch import apply_gguf_tier_weights

        model, info = apply_gguf_tier_weights(model, tier_gguf)
        if info["missing"] or info["unexpected"]:
            raise RuntimeError(
                f"tier weight mapping is not clean, refusing to measure: {info}"
            )
    if upstream_schedule:
        from loopmap.inference import LoopMapper

        mapper = LoopMapper(
            model,
            device,
            accelerate="auto",
            memory_efficient="auto",
        )
        model = mapper.model
    else:
        model = model.to(device).eval()
        model.requires_grad_(False)
    if f32:

        class _NoAutocast:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return None

            def __exit__(self, *a):
                return False

        torch.autocast = lambda *a, **k: _NoAutocast()
    return model


def measure(
    model: LoopMap,
    images: torch.Tensor,
    repeats: int,
    warmup: int,
    max_steps: int,
) -> dict:
    stopping = (
        AdaptiveStoppingConfig(max_steps=max_steps) if max_steps else None
    )
    cuda = images.is_cuda
    times = []
    steps = 0
    with torch.inference_mode():
        for _ in range(warmup):
            model(images, stopping, ())
        if cuda:
            torch.cuda.synchronize()
        for _ in range(repeats):
            if cuda:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                out = model(images, stopping, ())
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
            else:
                t0 = time.perf_counter()
                out = model(images, stopping, ())
                times.append((time.perf_counter() - t0) * 1e3)
            steps = int(out.executed_steps)
    return {
        "best_ms": float(min(times)),
        "median_ms": float(np.median(times)),
        "all_ms": [float(t) for t in times],
        "executed_steps": steps,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument(
        "--ckpt",
        default=str(
            REPO_ROOT / "cpp_ggml/models/pytorch/loopmap/model.safetensors"
        ),
    )
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--W", type=int, required=True)
    ap.add_argument("--S", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument(
        "--f32", action="store_true", help="disable the official bf16 autocast"
    )
    ap.add_argument(
        "--no-tf32",
        action="store_true",
        help="leave torch's default allow_tf32=False. The default is the "
        "official timing config (--tf32), because a timing arm without it "
        "inflates the C++/torch ratio.",
    )
    ap.add_argument(
        "--upstream-schedule",
        action="store_true",
        help="wrap the model in LoopMapper defaults (accelerate=auto, "
        "memory_efficient=auto -> W8A16 + accelerated/ME on CUDA), the "
        "upstream 08f4522 default inference path",
    )
    args = ap.parse_args()

    frames = np.fromfile(args.frames, dtype=np.float32)
    frames = frames.reshape(args.S, 3, args.H, args.W)
    images = torch.from_numpy(frames).unsqueeze(0).to(args.device)

    tf32 = enable_tf32(not args.no_tf32)
    model = load_model(
        args.ckpt,
        args.device,
        args.f32,
        upstream_schedule=args.upstream_schedule,
    )
    res = measure(model, images, args.repeats, args.warmup, args.max_steps)
    res["device"] = args.device
    res["f32"] = bool(args.f32)
    res["tf32"] = tf32
    res["upstream_schedule"] = bool(args.upstream_schedule)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
