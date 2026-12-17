#!/usr/bin/env python3
"""Same-binary A/B for the CUDA `fa-f32acc` / Vulkan ME fa_acc32 arms.

The loopmap ME global attention fix is selected at graph build time
(`src/loopmap_graph.cpp`); these control arms isolate it without a second
build:

  CUDA   : LOOPMAP_NO_CUDA_ME_FA_F32ACC=1        (OFF: upstream F16 VKQ MMA)
  Vulkan : LOOPMAP_NO_VK_ME_FA_ACC32=1          (OFF: ME global stays f16acc)

The script runs the fast-profile CLI with `--max-steps 1 --no-adaptive
--no-f32-accuracy --memory-efficient` on S=128 frames (the long-sequence ME
protocol) and alternates ON/OFF each round. When `--frames` is omitted a
deterministic synthetic (S, 3, H, W) f32 frame file is generated; fixed-step
kernel timing is data-independent, and the exact frames file is recorded in
the output JSON for provenance.

Usage:
  python3 scripts/bench_fa_f32acc_ab.py --device cuda \
      --out benchmarks/results/fa_f32acc_ab.json
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

CPP = Path(__file__).resolve().parent.parent
REPO = CPP.parent

CONTROL_ENV = {
    "cuda": "LOOPMAP_NO_CUDA_ME_FA_F32ACC",
    "vulkan": "LOOPMAP_NO_VK_ME_FA_ACC32",
}


def sha256_file(path: Path):
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(path: Path):
    try:
        rev = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        st = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return {
            "head": rev.stdout.strip() if rev.returncode == 0 else None,
            "dirty": bool(st.stdout.strip()) if st.returncode == 0 else None,
        }
    except Exception:  # noqa: BLE001
        return {"head": None, "dirty": None}


def make_synthetic_frames(path: Path, S: int, H: int, W: int) -> None:
    rng = np.random.default_rng(20261216)
    frames = rng.random((S, 3, H, W), dtype=np.float32)
    frames.tofile(path)


def run_arm(
    cli,
    model,
    frames,
    S,
    H,
    W,
    device,
    args,
    off: bool,
    prefix: Path,
    extra_env: str,
):
    env = dict(os.environ)
    env.pop(extra_env, None)
    if off:
        env[extra_env] = "1"
    cmd = [
        str(cli),
        "--model",
        str(model),
        "--bin",
        str(frames),
        "--H",
        str(H),
        "--W",
        str(W),
        "--S",
        str(S),
        "--device",
        device,
        "--out-prefix",
        str(prefix),
        "--warmup",
        "0",
        "--repeats",
        "1",
        "--max-steps",
        str(args.steps),
        "--no-adaptive",
        "--no-f32-accuracy",
        "--accelerate",
        "off",
        "--no-quantize-weights",
        "--memory-efficient",
        "on",
        "--chunk-tokens",
        str(args.chunk_tokens),
        "--host-offload-above-patches",
        str(args.host_offload_above_patches),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI failed ({' '.join(cmd)}):\n{proc.stderr[-1500:]}"
        )
    meta = json.loads(Path(f"{prefix}.meta.json").read_text())
    return float(meta["timing_ms"]["inference_total"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("cuda", "vulkan"), default="cuda")
    ap.add_argument("--cli", default="")
    ap.add_argument(
        "--model", default=str(CPP / "models/gguf/loopmap-f16.gguf")
    )
    ap.add_argument("--frames", default="")
    ap.add_argument("--S", type=int, default=128)
    ap.add_argument("--H", type=int, default=336)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--chunk-tokens", type=int, default=8192)
    ap.add_argument("--host-offload-above-patches", type=int, default=65536)
    ap.add_argument(
        "--out", default=str(CPP / "benchmarks/results/fa_f32acc_ab.json")
    )
    args = ap.parse_args()
    if args.rounds < 1:
        raise SystemExit("--rounds must be >= 1")

    cli = (
        Path(args.cli)
        if args.cli
        else CPP / f"build-{args.device}/bin/loopmap-cli"
    )
    model = Path(args.model)
    if not cli.is_file():
        raise SystemExit(f"missing CLI: {cli}")
    if not model.is_file():
        raise SystemExit(f"missing model: {model}")
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds"
    )
    extra_env = CONTROL_ENV[args.device]
    env_snapshot = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(("LOOPMAP_", "GGML_"))
    }
    stamps = []

    with tempfile.TemporaryDirectory(prefix="loopmap_fa_ab_") as td:
        td_path = Path(td)
        if args.frames:
            frames = Path(args.frames)
            if not frames.is_file():
                raise SystemExit(f"missing frames: {frames}")
            frames_origin = "provided"
            frames_hash = sha256_file(frames)
        else:
            frames = td_path / "frames.bin"
            make_synthetic_frames(frames, args.S, args.H, args.W)
            frames_origin = "synthetic numpy default_rng(20261216) f32 [0,1)"
            frames_hash = None

        rounds = []
        for r in range(args.rounds):
            round_entry = {"round": r, "arms": {}}
            order = ("on", "off") if r % 2 == 0 else ("off", "on")
            for arm in order:
                t0 = time.monotonic()
                ms = run_arm(
                    cli,
                    model,
                    frames,
                    args.S,
                    args.H,
                    args.W,
                    args.device,
                    args,
                    off=(arm == "off"),
                    prefix=td_path / f"r{r}_{arm}",
                    extra_env=extra_env,
                )
                wall = (time.monotonic() - t0) * 1000.0
                round_entry["arms"][arm] = {
                    "inference_total_ms": ms,
                    "wall_ms": wall,
                }
                print(
                    f"round {r + 1}/{args.rounds} {arm}: "
                    f"{ms:.1f} ms (wall {wall:.1f} ms)",
                    flush=True,
                )
            rounds.append(round_entry)
            stamps.append(round_entry)

    on_ms = [r["arms"]["on"]["inference_total_ms"] for r in rounds]
    off_ms = [r["arms"]["off"]["inference_total_ms"] for r in rounds]
    on_min, off_min = min(on_ms), min(off_ms)
    on_med, off_med = statistics.median(on_ms), statistics.median(off_ms)
    summary = {
        "on_ms": {
            "min": on_min,
            "median": on_med,
            "mean": statistics.mean(on_ms),
        },
        "off_ms": {
            "min": off_min,
            "median": off_med,
            "mean": statistics.mean(off_ms),
        },
        "overhead_percent_min": 100.0 * (on_min / off_min - 1.0),
        "overhead_percent_median": 100.0 * (on_med / off_med - 1.0),
        "slowdown_x_min": on_min / off_min,
        "on_faster_rounds": sum(
            1 for a, b in zip(on_ms, off_ms, strict=True) if a < b
        ),
        "rounds": args.rounds,
    }
    payload = {
        "timestamp_utc": started_utc,
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "argv": sys.argv,
        "device": args.device,
        "profile": "fast (--no-f32-accuracy)",
        "control_env": extra_env,
        "control_arm_on_state": "unset",
        "control_arm_off_state": "=1",
        "geometry": {"S": args.S, "H": args.H, "W": args.W},
        "passes": args.steps,
        "memory_efficient": {
            "chunk_tokens": args.chunk_tokens,
            "host_offload_above_patches": args.host_offload_above_patches,
        },
        "frames": {
            "origin": frames_origin,
            "path": str(args.frames) if args.frames else None,
            "sha256": frames_hash,
        },
        "binary": {"path": str(cli), "sha256": sha256_file(cli)},
        "model": {"path": str(model), "sha256": sha256_file(model)},
        "repo_git": git_info(REPO),
        "ggml_git": git_info(CPP / "third_party" / "ggml"),
        "env_overrides": env_snapshot,
        "rounds": rounds,
        "summary": summary,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        "summary: on min/med "
        f"{on_min:.1f}/{on_med:.1f} ms, off min/med "
        f"{off_min:.1f}/{off_med:.1f} ms, "
        f"overhead {summary['overhead_percent_min']:+.2f}% (min) / "
        f"{summary['overhead_percent_median']:+.2f}% (median)"
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
