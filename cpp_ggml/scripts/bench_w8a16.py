#!/usr/bin/env python3
"""W8A16 resident-weight evidence: memory, speed and numeric A/B.

Runs the same CLI geometry in four arms (fast profile, fixed 11 passes):

  resident  default auto schedule -> Q8_0 INT8-resident trunk weights
  oldstage  LOOPMAP_W8A16_DEQUANT_STAGE=1 -> the pre-resident staging path
  noq       --no-quantize-weights -> unquantized F16 trunk (memory ceiling)
  mmq       LOOPMAP_W8A16_MMQ=1 -> native CUDA Q8_0 MMQ (comparison arm)

The resident arm's device_free_bytes - noq's device_free_bytes is the realized
VRAM saving (ggml_backend_dev_memory sampled after graph construction), and
its difference from oldstage is the W8A16 numeric change.  The script records
max_rel / mean_rel / rms_rel / max_abs_rel and bit_exact for all six metrics;
the resident-vs-oldstage gate requires bit-exact equality and matching K_stop.

Usage:
  python scripts/bench_w8a16.py --device cuda \
      --gguf models/gguf/loopmap-f16.gguf \
      --frames /tmp/frames336x512.bin \
      --out benchmarks/results/w8a16_resident_cuda.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmp_gate_loopmap import METRICS, err_stats  # noqa: E402

METRIC_ORDER = ("signal",) + METRICS


def run_arm(
    cli: Path,
    gguf: str,
    frames: str,
    device: str,
    prefix: Path,
    extra_env: dict[str, str] | None,
    extra_args: list[str],
    *,
    max_steps: int = 11,
    repeats: int = 3,
    warmup: int = 1,
) -> dict:
    env = os.environ.copy()
    for key in (
        "LOOPMAP_W8A16_DEQUANT_STAGE",
        "LOOPMAP_W8A16_MMQ",
        "LOOPMAP_CUDA_FORCE_CUBLAS",
    ):
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    cmd = [
        str(cli),
        "--model",
        gguf,
        "--bin",
        frames,
        "--H",
        "336",
        "--W",
        "512",
        "--S",
        "2",
        "--device",
        device,
        "--out-prefix",
        str(prefix),
        "--max-steps",
        str(max_steps),
        "--no-adaptive",
        "--no-f32-accuracy",
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
        *extra_args,
    ]
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
    meta = json.loads(Path(f"{prefix}.meta.json").read_text())
    return meta


def load_pass(prefix: Path, step: int, name: str) -> np.ndarray:
    path = Path(f"{prefix}.pass{step}.{name}.bin")
    return np.fromfile(path, dtype=np.float32)


def compare(ref: dict, cpp: dict, step: int) -> dict[str, dict]:
    out: dict[str, dict] = {}
    sr = np.asarray(ref["signals"], dtype=np.float32)
    sc = np.asarray(cpp["signals"], dtype=np.float32)
    if sr.shape == sc.shape:
        mx, mean, rms, max_abs = err_stats(sr, sc)
        out["signal"] = {
            "max_rel": float(mx),
            "mean_rel": float(mean),
            "rms_rel": float(rms),
            "max_abs_rel": float(max_abs),
            "bit_exact": bool(
                np.array_equal(sr.view(np.uint32), sc.view(np.uint32))
            ),
        }
    else:
        out["signal"] = {
            "max_rel": float("inf"),
            "mean_rel": float("inf"),
            "rms_rel": float("inf"),
            "max_abs_rel": float("inf"),
            "bit_exact": False,
        }
    for name in METRICS:
        a = load_pass(ref["_prefix"], step, name)
        b = load_pass(cpp["_prefix"], step, name)
        mx, mean, rms, max_abs = err_stats(a, b)
        out[name] = {
            "max_rel": float(mx),
            "mean_rel": float(mean),
            "rms_rel": float(rms),
            "max_abs_rel": float(max_abs),
            "bit_exact": bool(
                a.shape == b.shape
                and np.array_equal(a.view(np.uint32), b.view(np.uint32))
            ),
        }
    return out


def summarize(label: str, meta: dict) -> dict:
    used = meta.get("device_total_bytes", 0) - meta.get("device_free_bytes", 0)
    return {
        "weights_buffer_bytes": meta.get("weights_buffer_bytes", 0),
        "w8a16_resident_bytes": meta.get("w8a16_resident_bytes", 0),
        "w8a16_f16_bytes": meta.get("w8a16_f16_bytes", 0),
        "device_free_bytes": meta.get("device_free_bytes", 0),
        "device_used_bytes": used,
        "inference_total_best_ms": meta.get("timing_ms", {}).get(
            "inference_total_best"
        ),
        "executed_steps": meta.get("executed_steps"),
        "label": label,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default="build-cuda/bin/loopmap-cli")
    ap.add_argument("--gguf", default="models/gguf/loopmap-f16.gguf")
    ap.add_argument("--frames", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "vulkan"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cli = Path(args.cli)
    out_path = Path(args.out)
    tmp = Path(tempfile.mkdtemp(prefix="loopmap-w8a16-"))
    arms: dict[str, dict] = {}
    specs = {
        "resident": ({}, []),
        "oldstage": ({"LOOPMAP_W8A16_DEQUANT_STAGE": "1"}, []),
        # LayerScale folding is a Vulkan fast-path optimization that is disabled
        # while W8A16 is active. Disable it here too so the unquantized arm is a
        # size ceiling for the quantization, not a different graph.
        "noq": ({"LOOPMAP_NO_LS_FOLD": "1"}, ["--no-quantize-weights"]),
    }
    if args.device == "cuda":
        specs["mmq"] = ({"LOOPMAP_W8A16_MMQ": "1"}, [])

    for name, (env, extra) in specs.items():
        prefix = tmp / name
        print(f"== {name}", flush=True)
        meta = run_arm(
            cli, args.gguf, args.frames, args.device, prefix, env, extra
        )
        meta["_prefix"] = prefix
        arms[name] = meta

    step = int(arms["resident"]["stop_step"])
    result = {
        "device": args.device,
        "gguf": args.gguf,
        "frames": args.frames,
        "fixed_passes": step,
        "arms": {k: summarize(k, v) for k, v in arms.items()},
        "numeric_vs_oldstage": compare(
            arms["oldstage"], arms["resident"], step
        ),
    }
    if "mmq" in arms:
        result["numeric_vs_mmq"] = compare(arms["mmq"], arms["resident"], step)

    # The device-wide free-memory sample also sees other processes. Re-run the
    # resident/noq pair with a single pass, back to back, and report the
    # controlled delta alongside the deterministic weight-buffer delta.
    mem: dict[str, dict] = {}
    for name, (env, extra) in (
        ("resident", ({}, [])),
        ("noq", ({"LOOPMAP_NO_LS_FOLD": "1"}, ["--no-quantize-weights"])),
    ):
        prefix = tmp / f"mem_{name}"
        meta = run_arm(
            cli,
            args.gguf,
            args.frames,
            args.device,
            prefix,
            env,
            extra,
            max_steps=1,
            repeats=1,
            warmup=0,
        )
        mem[name] = meta
    result["controlled_memory"] = {
        "resident_free_bytes": mem["resident"]["device_free_bytes"],
        "noq_free_bytes": mem["noq"]["device_free_bytes"],
        "device_free_saving_bytes": (
            mem["resident"]["device_free_bytes"]
            - mem["noq"]["device_free_bytes"]
        ),
        "weights_buffer_saving_bytes": (
            mem["noq"]["weights_buffer_bytes"]
            - mem["resident"]["weights_buffer_bytes"]
        ),
    }

    resident = result["arms"]["resident"]
    noq = result["arms"]["noq"]
    result["w8a16_saving_vs_noq"] = {
        "weights_buffer_bytes": (
            noq["weights_buffer_bytes"] - resident["weights_buffer_bytes"]
        ),
        "device_used_bytes": (
            noq["device_used_bytes"] - resident["device_used_bytes"]
        ),
        "resident_fraction": (
            resident["weights_buffer_bytes"] / noq["weights_buffer_bytes"]
            if noq["weights_buffer_bytes"]
            else None
        ),
    }
    result["speed"] = {
        k: v["inference_total_best_ms"] for k, v in result["arms"].items()
    }
    # W8A16 intra-implementation invariant: the INT8-resident path and the
    # staging-time dequant reference encode the same q*scale weights and run
    # the same GEMM path, so they must agree bit-for-bit.  A non-zero delta
    # here is a scale/accumulation bug (the old fp16 block-scale and Q8_0
    # accumulate-skip bugs produced c2w 6.1e-2 / points 1.2e-1 before they
    # were fixed); never relax this to a tier tolerance.
    arms_meta = [arms["resident"], arms["oldstage"]]
    k_stop_equal = all(
        a[key] == b[key]
        for key in ("stop_step", "stopped", "executed_steps")
        for a, b in ((arms_meta[0], arms_meta[1]),)
    )
    oldstage_exact = all(
        row["bit_exact"] for row in result["numeric_vs_oldstage"].values()
    )
    result["resident_oldstage_gate"] = {
        "tolerance": "bit-exact (max_rel == 0, all six metrics + K_stop)",
        "numeric_bit_exact": bool(oldstage_exact),
        "k_stop_equal": bool(k_stop_equal),
        "pass": bool(oldstage_exact and k_stop_equal),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    md = out_path.with_suffix(".md")
    lines = [
        f"# W8A16 resident evidence ({args.device})",
        "",
        f"- geometry: S=2, 336x512, fixed {step} passes, fast profile",
        f"- gguf: `{args.gguf}`",
        "",
        "| arm | weight buffer GB | W8A16 INT8 GB | device used GB | best ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, a in result["arms"].items():
        lines.append(
            f"| {name} | {a['weights_buffer_bytes'] / 1e9:.3f} | "
            f"{a['w8a16_resident_bytes'] / 1e9:.3f} | "
            f"{a['device_used_bytes'] / 1e9:.3f} | "
            f"{a['inference_total_best_ms']:.1f} |"
        )
    controlled = result["controlled_memory"]
    free_gb = controlled["device_free_saving_bytes"] / 1e9
    buf_gb = controlled["weights_buffer_saving_bytes"] / 1e9
    saving_gb = result["w8a16_saving_vs_noq"]["weights_buffer_bytes"] / 1e9
    lines += [
        "",
        "Controlled single-pass memory run (back-to-back, same process state): "
        f"device free +**{free_gb:.3f} GB** "
        f"(weight buffer +{buf_gb:.3f} GB).",
        "",
        "Main arms (11 passes) vs `--no-quantize-weights`: "
        f"**{saving_gb:.3f} GB** "
        "weight-buffer saving; the device-used column also sees other GPU "
        "processes and is not used as the memory claim.",
        "",
        "| metric | resident vs old staging max_rel | mean_rel | "
        "rms_rel | max_abs_rel | bit_exact |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for metric in METRIC_ORDER:
        row = result["numeric_vs_oldstage"][metric]
        lines.append(
            f"| {metric} | {row['max_rel']:.3e} | {row['mean_rel']:.3e} | "
            f"{row['rms_rel']:.3e} | {row['max_abs_rel']:.3e} | "
            f"{'yes' if row['bit_exact'] else 'NO'} |"
        )
    gate = result["resident_oldstage_gate"]
    lines += [
        "",
        f"Resident-vs-old-staging gate: **"
        f"{'PASS' if gate['pass'] else 'FAIL'}** "
        f"(required {gate['tolerance']}; "
        f"numeric_bit_exact={gate['numeric_bit_exact']}, "
        f"k_stop_equal={gate['k_stop_equal']}).",
    ]
    if "numeric_vs_mmq" in result:
        lines += [
            "",
            "| metric | MMQ vs exact max_rel | mean_rel |",
            "|---|---:|---:|",
        ]
        for metric in METRIC_ORDER:
            row = result["numeric_vs_mmq"][metric]
            lines.append(
                f"| {metric} | {row['max_rel']:.3e} | {row['mean_rel']:.3e} |"
            )
    md.write_text("\n".join(lines) + "\n")
    print(json.dumps(result["w8a16_saving_vs_noq"], indent=2))
    print(f"wrote {out_path} and {md}")
    if not gate["pass"]:
        print("RESULT: FAIL (resident W8A16 is not bit-exact with old staging)")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
