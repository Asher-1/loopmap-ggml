#!/usr/bin/env python3
"""Two-sided LoopMap latency: the C++ CLI vs the official torch loop.

Same workload on both sides (fixed frames, the default stopping rule), min-of-N
after W warmups, and the two arms are INTERLEAVED round by round so a clock or
thermal drift cannot favour one side. GPU clocks are locked when the box allows
it (`nvidia-smi -lgc`); the script records whether the lock succeeded and the
observed SM clock range either way.

The C++ arm is measured inside one process (`--warmup` / `--repeats`, the CLI
writes `inference_total_best` into `<prefix>.meta.json`), so GGUF load and
graph build are excluded exactly like the torch arm excludes model load.

Usage:
  python3 scripts/bench_latency.py --frames frames.bin --H 336 --W 512 --S 2 \
      --cli build-cuda/bin/loopmap-cli --gguf models/gguf/loopmap-f16.gguf \
      --device cuda --rounds 3 --repeats 5 --warmup 2 \
      --out benchmarks/results/bench_latency.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_torch_loopmap as bt  # noqa: E402

CPP = Path(__file__).resolve().parent.parent
REPO = CPP.parent


def lock_clocks() -> dict:
    """Best-effort GPU clock lock; reports what actually happened."""
    info = {"locked": False, "detail": ""}
    try:
        sm = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=clocks.max.sm",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if sm:
            r = subprocess.run(
                ["nvidia-smi", "-lgc", sm.splitlines()[0]],
                capture_output=True,
                text=True,
            )
            info["locked"] = r.returncode == 0
            info["detail"] = (r.stdout + r.stderr).strip()[:200]
    except Exception as exc:  # noqa: BLE001
        info["detail"] = str(exc)[:200]
    return info


def sample_clock() -> int | None:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def cpp_best_ms(
    cli: str,
    gguf: str,
    frames: str,
    S: int,
    H: int,
    W: int,
    device: str,
    repeats: int,
    warmup: int,
    max_steps: int,
    f32: bool,
    upstream_schedule: bool = False,
) -> tuple[float, int]:
    with tempfile.TemporaryDirectory() as td:
        prefix = f"{td}/out"
        cmd = [
            cli,
            "--model",
            gguf,
            "--bin",
            frames,
            "--H",
            str(H),
            "--W",
            str(W),
            "--S",
            str(S),
            "--device",
            device,
            "--out-prefix",
            prefix,
            "--repeats",
            str(repeats),
            "--warmup",
            str(warmup),
        ]
        if upstream_schedule:
            # Upstream 08f4522 default path: accelerate=auto (balanced on GPU)
            # + memory_efficient=auto (chunked/offload + W8A16 on GPU).
            cmd += ["--accelerate", "auto", "--memory-efficient", "auto"]
        else:
            # This benchmark measures the plain unquantized dense schedule
            # (the torch arm is a raw LoopMap.forward); keep the CLI on the
            # same path instead of the new upstream auto GPU presets.
            cmd += [
                "--accelerate",
                "off",
                "--memory-efficient",
                "off",
                "--no-quantize-weights",
            ]
        if max_steps:
            cmd += ["--max-steps", str(max_steps)]
        if not f32:
            cmd += ["--no-f32-accuracy"]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CLI failed:\n{proc.stderr[-800:]}")
        meta = json.loads(Path(f"{prefix}.meta.json").read_text())
        t = meta["timing_ms"]
        best = t.get("inference_total_best", t["inference_total"])
        return float(best), int(meta["executed_steps"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument(
        "--ckpt", default=str(CPP / "models/pytorch/loopmap/model.safetensors")
    )
    ap.add_argument("--cli", default=str(CPP / "build-cuda/bin/loopmap-cli"))
    ap.add_argument("--gguf", default=str(CPP / "models/gguf/loopmap-f16.gguf"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--H", type=int, default=336)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--S", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument(
        "--no-f32-accuracy",
        action="store_true",
        help="C++ arm uses the fast kernels instead of the parity "
        "profile (torch stays on its official bf16 path)",
    )
    ap.add_argument(
        "--torch-device",
        default=None,
        help="device for the torch arm; defaults to cuda when --device is "
        "cuda or vulkan (torch has no Vulkan backend, so the Vulkan arm is "
        "measured against torch on CUDA) and to cpu otherwise",
    )
    ap.add_argument(
        "--out",
        default=str(CPP / "benchmarks/results/bench_latency.json"),
    )
    ap.add_argument(
        "--torch-f32",
        action="store_true",
        help="run the torch arm WITHOUT the official bf16 "
        "autocast, i.e. the precision-matched comparison for "
        "the C++ parity profile",
    )
    ap.add_argument(
        "--torch-no-tf32",
        action="store_true",
        help="leave torch's default allow_tf32=False for the torch arm. The "
        "DEFAULT is the official timing config (matmul + cuDNN TF32, i.e. "
        "`loopmap-benchmark-memory --tf32`): a timing arm without it is not "
        "the configuration the official numbers were taken in, and it "
        "inflates the C++/torch ratio.",
    )
    ap.add_argument(
        "--torch-tier-gguf",
        default="",
        help="run the TORCH arm on this tier's own dequantized weights, i.e. "
        "the tier-matched arm. A quantized tier can flip K_stop (measured on "
        "a dropped K-quant tier: 13 passes where the f32 reference runs 11), "
        "so without this the two arms would not have done the same work and "
        "the ratio would describe the tier's pass count rather than the "
        "implementation.",
    )
    ap.add_argument(
        "--upstream-schedule",
        action="store_true",
        help="measure the upstream 08f4522 default schedule on both arms: "
        "torch LoopMapper(accelerate='auto', memory_efficient='auto') and "
        "the C++ CLI's default auto resolution (accelerated balanced + ME "
        "+ W8A16 on GPU) instead of the raw unquantized dense schedule",
    )
    args = ap.parse_args()

    clocks = lock_clocks()
    torch_device = args.torch_device or (
        "cuda" if args.device in ("cuda", "vulkan") else "cpu"
    )
    frames = np.fromfile(args.frames, dtype=np.float32)
    frames = frames.reshape(args.S, 3, args.H, args.W)
    images = torch.from_numpy(frames).unsqueeze(0).to(torch_device)

    # Official timing configuration: bf16 autocast (unless --torch-f32) AND
    # TF32 for the FP32 ops. Recorded in the evidence file either way.
    torch_tf32 = bt.enable_tf32(not args.torch_no_tf32)
    model = bt.load_model(
        args.ckpt,
        torch_device,
        f32=args.torch_f32,
        tier_gguf=args.torch_tier_gguf,
        upstream_schedule=args.upstream_schedule,
    )

    cpp_rounds, torch_rounds, steps = [], [], []
    torch_steps = []
    clock_samples = []
    for r in range(args.rounds):
        # INTERLEAVED: one C++ round, then one torch round, so any drift hits
        # both arms equally.
        c_ms, c_steps = cpp_best_ms(
            args.cli,
            args.gguf,
            args.frames,
            args.S,
            args.H,
            args.W,
            args.device,
            args.repeats,
            args.warmup,
            args.max_steps,
            not args.no_f32_accuracy,
            upstream_schedule=args.upstream_schedule,
        )
        cpp_rounds.append(c_ms)
        steps.append(c_steps)
        clock_samples.append(sample_clock())
        t = bt.measure(model, images, args.repeats, args.warmup, args.max_steps)
        torch_rounds.append(t["best_ms"])
        torch_steps.append(t["executed_steps"])
        clock_samples.append(sample_clock())
        print(
            f"  round {r + 1}/{args.rounds}: cpp {c_ms:.1f} ms "
            f"({c_steps} passes) | torch {t['best_ms']:.1f} ms "
            f"({t['executed_steps']} passes)"
        )

    cpp_best = float(min(cpp_rounds))
    torch_best = float(min(torch_rounds))
    result = {
        "geometry": {"S": args.S, "H": args.H, "W": args.W},
        "device": args.device,
        "torch_device": torch_device,
        "gguf": args.gguf,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "rounds": args.rounds,
        "cpp_f32_accuracy": not args.no_f32_accuracy,
        "upstream_schedule": bool(args.upstream_schedule),
        "cpp_schedule": (
            "upstream-auto" if args.upstream_schedule else "raw-off"
        ),
        "torch_autocast": "none (f32)" if args.torch_f32 else "bf16 (official)",
        "torch_tf32": torch_tf32,
        "torch_tier_gguf": args.torch_tier_gguf or None,
        "executed_steps": steps,
        # The torch arm's pass count is recorded for the same reason: on an
        # adaptive-stopping model a tier can flip K_stop (measured 2026-12-14
        # on a dropped K-quant tier: 13 passes where f16 / q8_0 / the f32
        # reference run 11), and an evidence file that only carries the C++
        # pass count cannot show whether the two arms did the same work.
        "torch_executed_steps": torch_steps,
        "cpp_ms": {"best": cpp_best, "rounds": cpp_rounds},
        "torch_ms": {"best": torch_best, "rounds": torch_rounds},
        "speedup_vs_torch": torch_best / cpp_best if cpp_best > 0 else None,
        "clocks": clocks,
        "sm_clock_samples_mhz": [c for c in clock_samples if c is not None],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "device",
                    "torch_device",
                    "cpp_ms",
                    "torch_ms",
                    "speedup_vs_torch",
                    "executed_steps",
                    "torch_executed_steps",
                )
            },
            indent=2,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
