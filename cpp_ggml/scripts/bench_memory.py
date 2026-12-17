#!/usr/bin/env python3
"""Two-sided memory/latency table for the memory-efficient schedule (P2).

For every view count in `--views` this runs, on the SAME frames:

  cpp-plain        the three plain graphs (f32-accuracy parity profile)
  cpp-plain-fast   the three plain graphs with the fast kernels
  cpp-me           the chunked schedule, state on the device
  cpp-me-offload   the chunked schedule, x_0 / latent / taps on the host
  torch-plain      LoopMap.forward
  torch-me         MemoryEfficientInference (the python schedule this mirrors)

and records wall time, the peak GPU memory of the process (nvidia-smi, so both
runtimes are measured the same way) and torch's own max_memory_allocated. An
arm that dies (OOM) is reported as OOM with its exit code, never as a number.

The frames are a synthetic repetition of a real 2-view capture: this measures
memory and time, not accuracy, so the repetition is deliberate and documented.

Usage:
  python3 scripts/bench_memory.py --frames-src /tmp/lm/real_ref.frames.bin \
      --views 8,32,64,200 --max-steps 2 --device cuda \
      --out benchmarks/results/bench_memory.md
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

CPP = Path(__file__).resolve().parent.parent
REPO = CPP.parent
sys.path.insert(0, str(REPO))

from loopmap.models import LoopMap  # noqa: E402
from loopmap.models.adaptive_stopping import (  # noqa: E402
    AdaptiveStoppingConfig,  # noqa: E402
)
from loopmap.models.memory_efficient_inference import (  # noqa: E402
    MemoryEfficientInference,
)


def sample_gpu_mib(stop: threading.Event, out: list, device: int) -> None:
    while not stop.is_set():
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={device}",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            out.append(int(r.stdout.strip().splitlines()[0]))
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.05)


def run_cpp(args, frames_bin: str, S: int, extra: list, prefix: str) -> dict:
    cmd = [
        args.cli,
        "--model",
        args.gguf,
        "--bin",
        frames_bin,
        "--H",
        str(args.H),
        "--W",
        str(args.W),
        "--S",
        str(S),
        "--device",
        args.device,
        "--out-prefix",
        prefix,
        "--max-steps",
        str(args.max_steps),
        "--no-adaptive",
    ] + extra
    samples: list[int] = []
    stop = threading.Event()
    th = threading.Thread(target=sample_gpu_mib, args=(stop, samples, args.gpu))
    th.start()
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    stop.set()
    th.join()
    peak = max(samples) if samples else None
    if proc.returncode != 0:
        tail = (proc.stderr or "")[-300:].replace("\n", " ")
        oom = (
            "out of memory" in (proc.stderr or "").lower()
            or "cuda error" in (proc.stderr or "").lower()
        )
        return {
            "status": "OOM" if oom else "FAIL",
            "ms": None,
            "peak_mib": peak,
            "detail": tail,
        }
    meta = json.loads(Path(f"{prefix}.meta.json").read_text())
    return {
        "status": "ok",
        "ms": float(meta["timing_ms"]["inference_total"]),
        "peak_mib": peak,
        "steps": int(meta["executed_steps"]),
    }


def run_torch(args, model: LoopMap, images: torch.Tensor, me: bool) -> dict:
    if me:
        model.memory_efficient_inference = MemoryEfficientInference(
            chunk_tokens=args.chunk_tokens,
            host_offload_above_patches=(0 if args.torch_offload else None),
        )
    else:
        model.memory_efficient_inference = None
    stopping = AdaptiveStoppingConfig(max_steps=args.max_steps, cutoff=0.0)
    samples: list[int] = []
    stop = threading.Event()
    th = threading.Thread(target=sample_gpu_mib, args=(stop, samples, args.gpu))
    th.start()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.inference_mode():
            t0 = time.perf_counter()
            model(images, stopping, ())
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1e3
        status, detail = "ok", ""
    except torch.cuda.OutOfMemoryError as exc:  # noqa: PERF203
        dt, status, detail = None, "OOM", str(exc)[:200]
    except RuntimeError as exc:  # noqa: PERF203
        dt, status, detail = None, "FAIL", str(exc)[:200]
    stop.set()
    th.join()
    return {
        "status": status,
        "ms": dt,
        "peak_mib": max(samples) if samples else None,
        "torch_max_alloc_mib": torch.cuda.max_memory_allocated() / 1024 / 1024,
        "detail": detail,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--frames-src",
        required=True,
        help="a (S0,3,H,W) f32 bin; it is repeated to build S views",
    )
    ap.add_argument("--views", default="8,32,64,200")
    ap.add_argument("--H", type=int, default=336)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--src-views", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=2)
    ap.add_argument("--chunk-tokens", type=int, default=65536)
    ap.add_argument("--torch-offload", action="store_true")
    ap.add_argument("--cli", default=str(CPP / "build-cuda/bin/loopmap-cli"))
    ap.add_argument("--gguf", default=str(CPP / "models/gguf/loopmap-f16.gguf"))
    ap.add_argument(
        "--ckpt", default=str(CPP / "models/pytorch/loopmap/model.safetensors")
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--skip-torch", action="store_true")
    ap.add_argument(
        "--out", default=str(CPP / "benchmarks/results/bench_memory.md")
    )
    args = ap.parse_args()

    src = np.fromfile(args.frames_src, dtype=np.float32)
    src = src.reshape(args.src_views, 3, args.H, args.W)
    views = [int(v) for v in args.views.split(",")]

    model = None
    if not args.skip_torch:
        model = LoopMap.from_checkpoint(args.ckpt).to(args.device).eval()
        model.requires_grad_(False)

    rows = []
    with tempfile.TemporaryDirectory() as td:
        for S in views:
            reps = int(np.ceil(S / args.src_views))
            frames = np.concatenate([src] * reps, axis=0)[:S]
            frames = np.ascontiguousarray(frames, dtype=np.float32)
            fbin = f"{td}/frames_{S}.bin"
            frames.tofile(fbin)
            images = torch.from_numpy(frames).unsqueeze(0).to(args.device)

            arms = {
                "cpp-plain": [
                    "--accelerate",
                    "off",
                    "--memory-efficient",
                    "off",
                    "--no-quantize-weights",
                ],
                "cpp-plain-fast": [
                    "--accelerate",
                    "off",
                    "--memory-efficient",
                    "off",
                    "--no-quantize-weights",
                    "--no-f32-accuracy",
                ],
                "cpp-me": [
                    "--accelerate",
                    "off",
                    "--memory-efficient",
                    "on",
                    "--no-quantize-weights",
                    "--chunk-tokens",
                    str(args.chunk_tokens),
                ],
                "cpp-me-offload": [
                    "--accelerate",
                    "off",
                    "--memory-efficient",
                    "on",
                    "--no-quantize-weights",
                    "--chunk-tokens",
                    str(args.chunk_tokens),
                    "--host-offload-above-patches",
                    "0",
                ],
            }
            for name, extra in arms.items():
                r = run_cpp(args, fbin, S, extra, f"{td}/{name}_{S}")
                r["arm"], r["S"] = name, S
                rows.append(r)
                print(
                    f"  S={S:4d} {name:16s} {r['status']:5s} "
                    f"ms={r['ms'] if r['ms'] is None else round(r['ms'], 1)} "
                    f"peak={r['peak_mib']}"
                )
            if model is not None:
                for name, me in (("torch-plain", False), ("torch-me", True)):
                    r = run_torch(args, model, images, me)
                    r["arm"], r["S"] = name, S
                    rows.append(r)
                    print(
                        f"  S={S:4d} {name:16s} {r['status']:5s} "
                        f"ms={r['ms'] if r['ms'] is None else round(r['ms'], 1)} "  # noqa: E501
                        f"peak={r['peak_mib']} "
                        f"alloc={r.get('torch_max_alloc_mib')}"
                    )
            del images
            torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# LoopMap — memory-efficient schedule: memory and latency",
        "",
        f"{args.H}x{args.W}, max_steps={args.max_steps} (fixed K, no adaptive "
        "stopping), f16 GGUF, " + args.device + ".",
        "Frames are a synthetic repetition of a real 2-view capture (this "
        "measures memory and time, not accuracy).",
        "",
        "| views | arm | status | inference ms | peak GPU MiB (nvidia-smi) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        ms = "-" if r["ms"] is None else f"{r['ms']:.1f}"
        pk = "-" if r["peak_mib"] is None else f"{r['peak_mib']}"
        lines.append(f"| {r['S']} | {r['arm']} | {r['status']} | {ms} | {pk} |")
    lines.append("")
    lines.append("Raw records: `bench_memory.json` next to this file.")
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
