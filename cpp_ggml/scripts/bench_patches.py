#!/usr/bin/env python3
"""Same-binary A/B for the ggml patch stack (plan P1 acceptance).

Every patch in `third_party/ggml-patches/` carries an environment-variable
control arm, so each lever is measured by running ONE binary twice — never two
builds. For each lever this script records

  * the best-of-N `inference_total` of the ON and the OFF arm,
  * the max abs difference of every output tensor between the two arms
    (bit-exactness is a claim that has to be measured, not asserted),
  * the K_stop of both arms (the LoopMap stopping rule must not move).

`getenv() != nullptr` counts as SET even for an empty string, so the OFF arm
sets the variable to "1" and the ON arm REMOVES it from the child environment.

Coverage: this script measures the 7 env-controlled levers in `LEVERS`
(0002-0008) on the S=2 plain-schedule gate frames. The other levers of the
13-lever stack are documented in `benchmarks/results/patches.md`: 0001 / 0009 /
0010-0012 are measured separately there (0009 has no runtime knob), and
`fa-f32acc` requires the long-sequence memory-efficient global block (see
`scripts/bench_fa_f32acc_ab.py` and `fa_f32acc_ab.json`).

Usage (run from cpp_ggml/):
  python3 scripts/bench_patches.py --frames /tmp/lm/real_ref.frames.bin \
      --H 336 --W 512 --S 2 --out benchmarks/results/patches_ab.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

CPP = Path(__file__).resolve().parent.parent

# (id, short name, backend, tier, env var, which arm sets it)
#   "off" -> the control arm SETS the variable (the patch's NO_* knob)
#   "on"  -> the patched arm SETS the variable (the opt-in knob)
# Scope: only the 7 levers measurable with that protocol (0002-0008);
# 0001/0009/0010-0012 live in patches.md and fa-f32acc is a long-sequence
# memory-efficient lever measured by scripts/bench_fa_f32acc_ab.py.
LEVERS = [
    (
        "0002",
        "cuda conv_transpose k==s direct gather",
        "cuda",
        "f16",
        "LOOPMAP_NO_CONVT_KS",
        "off",
    ),
    (
        "0003",
        "cuda im2col adjacent-iow tile",
        "cuda",
        "f16",
        "LOOPMAP_NO_IM2COL_TP4",
        "off",
    ),
    (
        "0004",
        "cuda conv_transpose k==s==2 cuBLAS GEMM",
        "cuda",
        "f16",
        "LOOPMAP_NO_CONVT_GEMM",
        "off",
    ),
    (
        "0005",
        "cuda F16 GEMM FP32 accumulate",
        "cuda",
        "q8_0",
        "LOOPMAP_F16_GEMM_ACC32",
        "on",
    ),
    (
        "0006",
        "vulkan im2col adjacent-ow tile",
        "vulkan",
        "f16",
        "LOOPMAP_VK_NO_IM2COL_TP4",
        "off",
    ),
    (
        "0007",
        "cpu im2col output-row split",
        "cpu",
        "f16",
        "LOOPMAP_NO_CPU_IM2COL_ROWSPLIT",
        "off",
    ),
    (
        "0008",
        "cpu per-node perf logger",
        "cpu",
        "f16",
        "LOOPMAP_CPU_PERF_LOGGER",
        "on",
    ),
]

OUT_SUFFIX = [
    ".pose_enc.bin",
    ".depth.bin",
    ".c2w.bin",
    ".intrinsics.bin",
    ".points.bin",
]


def run_arm(
    cli, gguf, frames, S, H, W, device, repeats, warmup, env, prefix, extra
):
    e = dict(os.environ)
    e.pop("LOOPMAP_NO_CONVT_KS", None)
    e.pop("LOOPMAP_NO_IM2COL_TP4", None)
    e.pop("LOOPMAP_NO_CONVT_GEMM", None)
    e.pop("LOOPMAP_F16_GEMM_ACC32", None)
    e.pop("LOOPMAP_VK_NO_IM2COL_TP4", None)
    e.pop("LOOPMAP_NO_CPU_IM2COL_ROWSPLIT", None)
    e.pop("LOOPMAP_CPU_PERF_LOGGER", None)
    e.update(env)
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
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
        "--accelerate",
        "off",
        "--memory-efficient",
        "off",
        "--no-quantize-weights",
    ] + extra
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=e,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI failed ({' '.join(cmd)}):\n{proc.stderr[-1500:]}"
        )
    meta = json.loads(Path(f"{prefix}.meta.json").read_text())
    return meta, proc.stderr


def max_abs_diff(a_prefix, b_prefix):
    out = {}
    for suf in OUT_SUFFIX:
        pa, pb = Path(a_prefix + suf), Path(b_prefix + suf)
        if not pa.exists() or not pb.exists():
            continue
        a = np.fromfile(pa, dtype=np.float32)
        b = np.fromfile(pb, dtype=np.float32)
        if a.shape != b.shape:
            out[suf] = float("inf")
            continue
        out[suf] = float(np.max(np.abs(a - b))) if a.size else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--H", type=int, default=336)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--S", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="0 = the model's own adaptive rule",
    )
    ap.add_argument(
        "--f32-accuracy",
        action="store_true",
        help="keep the parity kernels (default: fast kernels, "
        "which is what the levers are for)",
    )
    ap.add_argument("--only", default="", help="comma separated patch ids")
    ap.add_argument(
        "--out", default=str(CPP / "benchmarks/results/patches_ab.json")
    )
    args = ap.parse_args()

    only = {x for x in args.only.split(",") if x}
    extra = [] if args.f32_accuracy else ["--no-f32-accuracy"]
    if args.max_steps:
        extra += ["--max-steps", str(args.max_steps)]

    rows = []
    with tempfile.TemporaryDirectory() as td:
        for pid, name, device, tier, var, setter in LEVERS:
            if only and pid not in only:
                continue
            cli = str(CPP / f"build-{device}/bin/loopmap-cli")
            gguf = str(CPP / f"models/gguf/loopmap-{tier}.gguf")
            if not Path(gguf).exists():
                print(f"[skip] {pid} {tier}: {gguf} missing")
                continue
            on_env = {var: "1"} if setter == "on" else {}
            off_env = {var: "1"} if setter == "off" else {}
            arms = {}
            for arm, env in (("on", on_env), ("off", off_env)):
                prefix = f"{td}/{pid}_{tier}_{arm}"
                meta, err = run_arm(
                    cli,
                    gguf,
                    args.frames,
                    args.S,
                    args.H,
                    args.W,
                    device,
                    args.repeats,
                    args.warmup,
                    env,
                    prefix,
                    extra,
                )
                arms[arm] = {
                    "prefix": prefix,
                    "best_ms": meta["timing_ms"].get(
                        "inference_total_best",
                        meta["timing_ms"]["inference_total"],
                    ),
                    "k_stop": meta["stop_step"],
                    "executed_steps": meta["executed_steps"],
                    "signals": meta["signals"],
                    "stderr_lines": len(err.splitlines()),
                }
            diffs = max_abs_diff(arms["on"]["prefix"], arms["off"]["prefix"])
            on_ms, off_ms = arms["on"]["best_ms"], arms["off"]["best_ms"]
            row = {
                "patch": pid,
                "name": name,
                "backend": device,
                "tier": tier,
                "env_var": var,
                "setter": setter,
                "on_ms": on_ms,
                "off_ms": off_ms,
                "speedup": off_ms / on_ms if on_ms else float("nan"),
                "k_stop_on": arms["on"]["k_stop"],
                "k_stop_off": arms["off"]["k_stop"],
                "max_abs_diff": diffs,
                "bit_exact": bool(diffs) and max(diffs.values()) == 0.0,
                "geometry": {"S": args.S, "H": args.H, "W": args.W},
                "repeats": args.repeats,
                "warmup": args.warmup,
                "f32_accuracy": args.f32_accuracy,
            }
            rows.append(row)
            print(
                f"{pid} {device:6s} {tier:5s} {name:44s} "
                f"on {on_ms:9.2f} ms | off {off_ms:9.2f} ms | "
                f"{row['speedup']:.3f}x | K {row['k_stop_on']}/"
                f"{row['k_stop_off']} | "
                f"{'bit-exact' if row['bit_exact'] else 'differs'} "
                f"{max(diffs.values()) if diffs else float('nan'):.3e}"
            )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
