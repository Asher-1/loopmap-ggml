#!/usr/bin/env python3
"""Unified same-session fleet latency for all 8 models.

Protocol (the fleet's steady-state square S=2 convention):
  - same two input frames for every model: /tmp/frames512.bin for the
    patch-16 models (vggt-omega / pi4 / dust3r / LoopMap) and the same pair
    resized to 518x518 (/tmp/frames518_from512.bin) for the patch-14 models
    (pi3x / mapanything / pi3 / vggt-1b). The old 518 file had two identical
    views; this script derives 518 from the canonical 512 pair instead.
  - C++ arms: f16 + shipped K tier on CUDA and Vulkan (warmup 3 + repeats
    10), CPU f16 + q8_0 (warmup 1 + repeats 3), one CLI process per arm with
    steady-state inference P50 (lower median; load / graph build excluded).
  - torch arm: one model per subprocess, common fp32 policy for the chart
    (no autocast, TF32 off, model-internal autocast islands disabled too)
    on the same frames; LoopMap also runs its official bf16 autocast + TF32
    recipe. Dust3r is pair-wise: its torch arm times one pair forward (the
    same work as one CLI call), not the two-pass evaluation wrapper.
  - all arms are measured sequentially in one session while holding the GPU
    at boost clock; provenance (CLI/GGUF hashes, frames sha256, clocks) is
    written into the output JSON.

Modes:
  python3 scripts/bench_fleet_latency_unified.py --mode cpp \
      --out benchmarks/results/fleet/fleet_latency_unified.json
  python3 scripts/bench_fleet_latency_unified.py --mode torch --model pi3x \
      --policy fp32 --out /tmp/torch_pi3x.json
  # then --mode merge collects the cpp JSON + per-model torch JSONs

The reference models live in the sibling MultiViewRecon checkout
(`--mvr-root`, default `../../MultiViewRecon` from cpp_ggml).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

CPP = Path(__file__).resolve().parent.parent
DEFAULT_MVR = CPP.parent.parent / "MultiViewRecon"

MODELS = {
    "vggt-omega": {
        "arch": "vggt_omega",
        "res": 512,
        "stem": "vggt-omega-1b-512",
        "k": "q6_K",
        "family": "vggt",
    },
    "pi4": {
        "arch": "pi4",
        "res": 512,
        "stem": "pi4",
        "k": "q8_0",
        "family": "pi",
    },
    "pi3x": {
        "arch": "pi3x",
        "res": 518,
        "stem": "pi3x",
        "k": "q6_K",
        "family": "pi",
    },
    "mapanything": {
        "arch": "mapanything",
        "res": 518,
        "stem": "mapanything",
        "k": "q5_K",
        "family": "pi",
    },
    "pi3": {
        "arch": "pi3",
        "res": 518,
        "stem": "pi3",
        "k": "q5_K",
        "family": "pi",
    },
    "vggt-1b": {
        "arch": "vggt",
        "res": 518,
        "stem": "vggt-1b",
        "k": "q8_0",
        "family": "vggt",
    },
    "dust3r": {
        "arch": "dust3r",
        "res": 512,
        "stem": "dust3r",
        "k": "q6_K",
        "family": "dust3r",
    },
    "loopmap": {
        "arch": "loopmap",
        "res": 512,
        "stem": "loopmap",
        "k": "q8_0",
        "family": "loopmap",
    },
}

FRAMES = {
    512: Path("/tmp/frames512.bin"),
    518: Path("/tmp/frames518_from512.bin"),
}


def sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fleet_median(values: list[float]) -> float:
    v = sorted(values)
    return float(v[(len(v) - 1) // 2])


def nvidia_query() -> dict:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,"
                "clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        name, util, used, total, clk = [
            x.strip() for x in out.splitlines()[0].split(",")
        ]
        return {
            "gpu": name,
            "utilization_pct": float(util),
            "memory_used_mib": float(used),
            "memory_total_mib": float(total),
            "sm_clock_mhz": float(clk),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def gpu_boost(min_clock_mhz: float = 2400.0) -> dict:
    info = nvidia_query()
    for _ in range(12):
        if info.get("sm_clock_mhz", 0.0) >= min_clock_mhz:
            return info
        if torch.cuda.is_available():
            a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
            out = torch.empty_like(a)
            for _ in range(30):
                torch.mm(a, a.t(), out=out)
            torch.cuda.synchronize()
        info = nvidia_query()
    return info


def ensure_518_frames() -> None:
    """Derive 518x518 from the canonical 512 pair (same two frames)."""
    p512 = FRAMES[512]
    p518 = FRAMES[518]
    if p518.exists() and p518.stat().st_size == 2 * 3 * 518 * 518 * 4:
        return
    a = np.fromfile(p512, dtype=np.float32).reshape(2, 3, 512, 512)
    t = torch.from_numpy(a)
    b = (
        torch.nn.functional.interpolate(
            t, size=(518, 518), mode="bilinear", align_corners=False
        )
        .clamp(0, 1)
        .contiguous()
        .numpy()
    )
    b.tofile(p518)


def model_gguf(mvr: Path, name: str, tier: str) -> Path:
    if name == "loopmap":
        return CPP / "models/gguf" / f"loopmap-{tier}.gguf"
    return mvr / "models/gguf" / f"{MODELS[name]['stem']}-{tier}.gguf"


def model_cli(mvr: Path, name: str, device: str) -> Path:
    if name == "loopmap":
        return CPP / f"build-{device.lower()}/bin/loopmap-cli"
    return mvr / f"build-{device.lower()}/bin/vggt-cli"


def run_cpp_arm(
    cli: Path,
    gguf: Path,
    frames: Path,
    res: int,
    device: str,
    warmup: int,
    repeats: int,
    is_loopmap: bool,
) -> dict:
    with tempfile.TemporaryDirectory() as td:
        prefix = str(Path(td) / "out")
        cmd = [
            str(cli),
            "--model",
            str(gguf),
            "--bin",
            str(frames),
            "--H",
            str(res),
            "--W",
            str(res),
            "--S",
            "2",
            "--out-prefix",
            prefix,
            "--timing",
            "--warmup",
            str(warmup),
            "--repeats",
            str(repeats),
        ]
        if is_loopmap:
            cmd += [
                "--device",
                device.lower(),
                "--no-f32-accuracy",
                "--accelerate",
                "off",
                "--memory-efficient",
                "off",
                "--no-quantize-weights",
            ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CLI failed:\n{proc.stderr[-1200:]}")
        meta = json.loads((Path(prefix).with_suffix(".meta.json")).read_text())
    t = meta["timing_ms"]
    raw_samples = meta.get("iterations_ms", t.get("iterations_ms"))
    if raw_samples is not None:
        samples = [float(x) for x in raw_samples]
    else:
        samples = [float(t.get("inference_total", t.get("inference_p50", 0.0)))]
    p50 = float(
        t.get(
            "inference_total_p50",
            t.get("inference_p50", t.get("inference_total", 0.0)),
        )
    )
    if not samples:
        samples = [p50]
    if p50 <= 0:
        p50 = fleet_median(samples)
    return {
        "p50_ms": p50,
        "fleet_median_ms": fleet_median(samples),
        "samples_ms": samples,
        "min_ms": min(samples),
        "mean_ms": float(np.mean(samples)),
        "backend": meta.get("backend"),
        "warmup": warmup,
        "repeats": repeats,
        **{
            k: meta[k]
            for k in ("executed_steps", "stop_step", "stopped")
            if k in meta
        },
    }


def measure_cpp(args) -> None:
    mvr = Path(args.mvr_root)
    ensure_518_frames()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "protocol": {
            "shape": "512x512 for patch-16 (vggt-omega/pi4/dust3r/LoopMap); "
            "518x518 for patch-14 (pi3x/mapanything/pi3/vggt-1b)",
            "S": 2,
            "gpu_warmup": 3,
            "gpu_repeats": 10,
            "cpu_warmup": 1,
            "cpu_repeats": 3,
            "statistic": "steady-state inference P50 (lower median; load and "
            "graph build excluded, one process per arm)",
            "frames": {
                "512": {
                    "path": str(FRAMES[512]),
                    "sha256": sha256(FRAMES[512]),
                },
                "518": {
                    "path": str(FRAMES[518]),
                    "sha256": sha256(FRAMES[518]),
                    "note": "derived from the same two frames as 512 by "
                    "bilinear resize to 518x518; the old /tmp/frames518.bin "
                    "had identical duplicated views and is not used",
                },
            },
            "cpp_profiles": {
                "loopmap": "fast (--no-f32-accuracy), accelerate off, "
                "memory-efficient off, no-quantize-weights",
                "reference": "vggt-cli default (the fleet latency profile)",
            },
        },
        "session": {
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "gpu_start": nvidia_query(),
        },
        "clis": {},
        "ggufs": {},
        "models": {},
    }
    names = [n.strip() for n in args.models.split(",") if n.strip()] or list(
        MODELS
    )
    for name in names:
        spec = MODELS[name]
        res = spec["res"]
        frames = FRAMES[res]
        m = result["models"].setdefault(
            name, {"res": f"{res}x{res}", "cpp": {}}
        )
        tiers = [("f16", "f16"), ("K", spec["k"])]
        for tier_label, tier in tiers:
            gguf = model_gguf(mvr, name, tier)
            result["ggufs"][f"{name}:{tier_label}"] = {
                "path": str(gguf),
                "sha256": sha256(gguf),
            }
            for device in ("CUDA", "Vulkan", "CPU"):
                if args.skip_cpu and device == "CPU":
                    continue
                if args.skip_gpu and device != "CPU":
                    continue
                if device == "CPU" and tier not in ("f16", "q8_0"):
                    continue
                cli = model_cli(mvr, name, device)
                key = f"{name}:{device}:{tier_label}"
                result["clis"][key] = {
                    "path": str(cli),
                    "sha256": sha256(cli),
                }
                warmup, repeats = (1, 3) if device == "CPU" else (3, 10)
                before = gpu_boost() if device != "CPU" else {}
                print(
                    f"== {name} {device} {tier_label} ({tier}) ==",
                    flush=True,
                )
                arm = run_cpp_arm(
                    cli,
                    gguf,
                    frames,
                    res,
                    device,
                    warmup,
                    repeats,
                    name == "loopmap",
                )
                if device != "CPU":
                    arm["sm_clock_before_mhz"] = before.get("sm_clock_mhz")
                    arm["sm_clock_after_mhz"] = nvidia_query().get(
                        "sm_clock_mhz"
                    )
                m["cpp"].setdefault(device, {})[tier] = arm
                print(
                    f"    p50 {arm['p50_ms']:.2f} ms  median "
                    f"{arm['fleet_median_ms']:.2f}  samples "
                    f"{[round(x, 2) for x in arm['samples_ms']]}",
                    flush=True,
                )
                out.write_text(json.dumps(result, indent=2) + "\n")
        # CPU q8_0 arm (separate from the shipped K tier for K!=q8_0 models)
        if not args.skip_cpu and not args.skip_gpu:
            pass
        if not args.skip_cpu:
            tier = "q8_0"
            gguf = model_gguf(mvr, name, tier)
            result["ggufs"].setdefault(
                f"{name}:{tier}",
                {"path": str(gguf), "sha256": sha256(gguf)},
            )
            cli = model_cli(mvr, name, "CPU")
            result["clis"].setdefault(
                f"{name}:CPU:{tier}",
                {"path": str(cli), "sha256": sha256(cli)},
            )
            if tier not in m["cpp"].get("CPU", {}):
                print(f"== {name} CPU q8_0 ==", flush=True)
                arm = run_cpp_arm(
                    cli, gguf, frames, res, "CPU", 1, 3, name == "loopmap"
                )
                m["cpp"].setdefault("CPU", {})[tier] = arm
                print(f"    p50 {arm['p50_ms']:.1f} ms", flush=True)
                out.write_text(json.dumps(result, indent=2) + "\n")
    result["session"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    result["session"]["gpu_end"] = nvidia_query()
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", out)


def measure_torch(args) -> None:
    mvr = Path(args.mvr_root)
    if not hasattr(np.linalg, "linalg"):
        np.linalg.linalg = np.linalg
    import importlib.util

    sys.path.insert(0, str(CPP / "scripts"))
    spec_mod = importlib.util.spec_from_file_location(
        "mvr_boe_latency",
        str(mvr / "scripts" / "bench_official_eth3d.py"),
    )
    mvr_boe = importlib.util.module_from_spec(spec_mod)
    sys.path.insert(0, str(CPP / "scripts" / "vendor"))
    spec_mod.loader.exec_module(mvr_boe)

    name = args.model
    assert name in MODELS, name
    res = MODELS[name]["res"]
    frames = FRAMES[res]
    a = np.fromfile(frames, dtype=np.float32).reshape(2, 3, res, res)
    imgs = torch.from_numpy(a).cuda()
    batch = [
        {"img": imgs[i : i + 1].contiguous(), "data_norm_type": ["identity"]}
        for i in range(2)
    ]
    torch.manual_seed(777)
    np.random.seed(777)

    policy = args.policy
    if policy == "fp32":
        # Truly common fp32 policy across ALL models: disable model-internal
        # autocast islands (VGGT-Omega / Pi4 / LoopMap) as well as TF32.
        torch.autocast = lambda *a, **k: contextlib.nullcontext()
        torch.cuda.amp.autocast = lambda *a, **k: contextlib.nullcontext()
    if name == "loopmap":
        sys.path.insert(0, str(CPP.parent))
        from bench_official_eth3d import LoopMapTorchWrapper

        w = LoopMapTorchWrapper(
            str(CPP / "models/pytorch/loopmap/model.safetensors"),
            f32=(policy == "fp32"),
            max_steps=0,
        )
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if name == "vggt-omega":
            w = (
                mvr_boe.VGGTOmegaWrapper(
                    "vggt_omega",
                    False,
                    str(mvr / "models/pytorch/vggt-omega/vggt_omega_1b_512.pt"),
                )
                .cuda()
                .eval()
            )
        elif name == "pi4":
            w = mvr_boe.Pi4LocalWrapper(
                str(mvr / "models/pytorch/pi4/model.safetensors")
            )
        elif name == "pi3x":
            w = mvr_boe.Pi3XLocalWrapper(str(mvr / "models/pytorch/pi3x"))
        elif name == "pi3":
            w = mvr_boe.Pi3LocalWrapper(str(mvr / "models/pytorch/pi3"))
        elif name == "mapanything":
            w = mvr_boe.MapAnythingLocalWrapper(
                str(mvr / "models/pytorch/mapanything")
            )
        elif name == "vggt-1b":
            w = mvr_boe.VGGTOriginalWrapper(
                str(mvr / "third_party/vggt-src"),
                str(mvr / "models/pytorch/vggt1b/model.pt"),
            )
        elif name == "dust3r":
            w = mvr_boe.Dust3rLocalWrapper(str(mvr / "models/pytorch/dust3r"))
        else:
            raise ValueError(name)
        if hasattr(w, "eval"):
            w.eval()
        if hasattr(w, "requires_grad_"):
            w.requires_grad_(False)
    if name == "loopmap" and policy == "official":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if name == "dust3r":
        # Pair-wise model: time ONE pair forward (the same work as one CLI
        # call); the evaluation wrapper's two-pass pose assembly is not part
        # of the fleet latency protocol.
        model = w.model
        imgs_d = (
            torch.stack([v["img"] for v in batch], dim=1).cuda() * 2.0 - 1.0
        )
        v0, v1 = imgs_d[:, 0], imgs_d[:, 1]
        shape = torch.tensor([[res, res]], device="cuda")

        def call():
            return model(
                dict(img=v0, true_shape=shape, instance="a"),
                dict(img=v1, true_shape=shape, instance="b"),
            )

    else:

        def call():
            return w(batch)

    gpu_boost()
    with torch.no_grad():
        for _ in range(3):
            out = call()
            del out
        torch.cuda.synchronize()
        samples = []
        for _ in range(10):
            st = torch.cuda.Event(enable_timing=True)
            en = torch.cuda.Event(enable_timing=True)
            st.record()
            out = call()
            en.record()
            torch.cuda.synchronize()
            samples.append(float(st.elapsed_time(en)))
            del out
    result = {
        "model": name,
        "policy": policy,
        "res": f"{res}x{res}",
        "frames": {
            "path": str(frames),
            "sha256": sha256(frames),
        },
        "p50_ms": fleet_median(samples),
        "samples_ms": samples,
        "mean_ms": float(np.mean(samples)),
        "session": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": nvidia_query(),
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def merge(args) -> None:
    base = json.loads(Path(args.cpp_json).read_text())
    torch_sessions = {}
    for name, _spec in MODELS.items():
        if name not in base["models"]:
            continue
        for policy in ("fp32", "official"):
            p = Path(args.torch_dir) / f"{name}_{policy}.json"
            if p.exists():
                data = json.loads(p.read_text())
                base["models"][name].setdefault("torch", {})[policy] = data
                torch_sessions[f"{name}:{policy}"] = data.get("session")
    base.setdefault("protocol", {})["torch_policy"] = (
        "common fp32 CUDA baseline: no autocast (model-internal autocast "
        "islands disabled too), TF32 off, same frames; LoopMap official "
        "bf16 autocast + TF32 is recorded separately; dust3r is timed as one "
        "pair forward matching one CLI call"
    )
    base.setdefault("session", {})["torch_sessions"] = torch_sessions
    Path(args.out).write_text(json.dumps(base, indent=2) + "\n")
    print("wrote", args.out)


def add_steps(args) -> None:
    """Record executed_steps / stop_step for existing arms; p50 unchanged."""
    mvr = Path(args.mvr_root)
    out = Path(args.out)
    base = json.loads(out.read_text())
    names = [n.strip() for n in args.models.split(",") if n.strip()] or [
        "loopmap"
    ]
    for name in names:
        spec = MODELS[name]
        res = spec["res"]
        m = base["models"][name]
        for dev, tiers in m["cpp"].items():
            for tier in list(tiers):
                cli = model_cli(mvr, name, dev)
                gguf = model_gguf(mvr, name, tier)
                print(f"== steps {name} {dev} {tier} ==", flush=True)
                arm = run_cpp_arm(
                    cli, gguf, FRAMES[res], res, dev, 0, 1, name == "loopmap"
                )
                for k in ("executed_steps", "stop_step", "stopped"):
                    if k in arm:
                        tiers[tier][k] = arm[k]
                print(
                    "   ",
                    {
                        k: tiers[tier].get(k)
                        for k in ("executed_steps", "stop_step", "stopped")
                    },
                    flush=True,
                )
                out.write_text(json.dumps(base, indent=2) + "\n")
    base.setdefault("session", {})["steps_verified"] = time.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    out.write_text(json.dumps(base, indent=2) + "\n")
    print("wrote", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode", choices=["cpp", "torch", "merge", "steps"], required=True
    )
    ap.add_argument("--mvr-root", default=str(DEFAULT_MVR))
    ap.add_argument("--models", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--policy", choices=["fp32", "official"], default="fp32")
    ap.add_argument("--skip-cpu", action="store_true")
    ap.add_argument("--skip-gpu", action="store_true")
    ap.add_argument("--cpp-json", default="")
    ap.add_argument("--torch-dir", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "cpp":
        measure_cpp(args)
    elif args.mode == "torch":
        measure_torch(args)
    elif args.mode == "steps":
        add_steps(args)
    else:
        merge(args)


if __name__ == "__main__":
    main()
