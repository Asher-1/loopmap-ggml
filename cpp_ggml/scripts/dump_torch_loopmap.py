#!/usr/bin/env python3
"""Dump the official torch LoopMap reference for the C++ parity gates.

Writes the exact same artifact set the C++ CLI writes, so `cmp_gate_loopmap.py`
can compare them file by file:

    <prefix>.frames.bin           (S,3,H,W) f32 in [0,1]  -> the CLI's --bin
    <prefix>.pass<K>.{pose_enc,c2w,intrinsics,depth,points}.bin
    <prefix>.{pose_enc,c2w,intrinsics,depth,points}.bin    (K_stop aliases)
    <prefix>.meta.json      (stop_step / stopped / executed_steps / signals)

Usage:
  python3 scripts/dump_torch_loopmap.py --tiny --S 2 --H 64 --W 64 \
      --max-steps 4 --no-adaptive --out /tmp/ref
  python3 scripts/dump_torch_loopmap.py --checkpoint models/pytorch/loopmap \
      --S 2 --H 336 --W 512 --out /tmp/ref

`--no-adaptive` fixes the budget (exactly --max-steps passes), matching the
CLI's `--no-adaptive`; otherwise the latent-token RMSE rule decides K_stop.
`--decode-steps` mirrors the CLI flag.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loopmap.inference import (  # noqa: E402
    LoopMapper,
    decode_cameras_and_points,
)
from loopmap.models import LoopMap  # noqa: E402
from loopmap.models.adaptive_stopping import (  # noqa: E402
    AdaptiveStoppingConfig,  # noqa: E402
)


def make_images(S: int, H: int, W: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(S, 3, H, W, generator=g, dtype=torch.float32)


def save(path: Path, array) -> None:
    np.ascontiguousarray(array, dtype=np.float32).tofile(path)


def write_pass(prefix: Path, step: int, rec) -> None:
    base = prefix.parent / f"{prefix.name}.pass{step}"
    save(Path(f"{base}.pose_enc.bin"), rec["pose_enc"])
    save(Path(f"{base}.c2w.bin"), rec["camera_to_world"])
    save(Path(f"{base}.intrinsics.bin"), rec["intrinsics"])
    save(Path(f"{base}.depth.bin"), rec["depth"])
    save(Path(f"{base}.points.bin"), rec["points"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="path to the checkpoint file or its directory",
    )
    ap.add_argument(
        "--tiny",
        action="store_true",
        help="use the repo's tiny random test model",
    )
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--S", type=int, default=2)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--W", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-steps", type=int, default=32)
    ap.add_argument("--cutoff", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--no-adaptive", action="store_true")
    ap.add_argument(
        "--decode-steps",
        default="",
        help="comma separated extra passes to decode",
    )
    ap.add_argument(
        "--upstream-schedule",
        action="store_true",
        help="wrap the model in LoopMapper with upstream defaults "
        "(accelerate=auto, memory_efficient=auto -> W8A16 + chunked/offload "
        "on CUDA), matching the 08f4522 default path",
    )
    ap.add_argument(
        "--accelerate",
        default="",
        choices=["", "auto", "balanced", "sparse", "low_vram", "off"],
        help="per-schedule accelerate preset (implies --upstream-schedule)",
    )
    ap.add_argument(
        "--memory-efficient",
        default="",
        choices=["", "auto", "on", "offload", "low_vram", "off"],
        help="per-schedule memory preset (implies --upstream-schedule)",
    )
    ap.add_argument(
        "--no-quantize-weights",
        action="store_true",
        help="disable default W8A16 trunk weight quantization",
    )
    ap.add_argument(
        "--sparse-budget",
        type=float,
        default=None,
        help="explicit AcceleratedInference.budget override",
    )
    ap.add_argument(
        "--min-sampled-keys",
        type=int,
        default=None,
        help="explicit AcceleratedInference.min_sampled_keys override",
    )
    ap.add_argument(
        "--dense-token-threshold",
        type=int,
        default=None,
        help="explicit AcceleratedInference.dense_token_threshold override",
    )
    ap.add_argument(
        "--accelerate-seed",
        type=int,
        default=None,
        help="explicit AcceleratedInference.seed override",
    )
    ap.add_argument(
        "--no-warm-start-kmeans",
        action="store_true",
        help="disable AcceleratedInference warm_start_kmeans",
    )
    args = ap.parse_args()

    if args.tiny:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "loopmap_conftest", REPO_ROOT / "tests" / "conftest.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.make_tiny_model()
    else:
        if not args.checkpoint:
            raise SystemExit("--checkpoint or --tiny required")
        checkpoint = Path(args.checkpoint)
        if checkpoint.is_dir():
            checkpoint = checkpoint / "model.safetensors"
        model = LoopMap.from_checkpoint(str(checkpoint))

    model = model.to(args.device).eval().requires_grad_(False)
    images = make_images(args.S, args.H, args.W, args.seed).to(args.device)

    use_schedule = bool(
        args.upstream_schedule
        or args.accelerate
        or args.memory_efficient
        or args.no_quantize_weights
        or args.sparse_budget is not None
        or args.min_sampled_keys is not None
        or args.dense_token_threshold is not None
        or args.accelerate_seed is not None
        or args.no_warm_start_kmeans
    )
    schedule_meta: dict = {"schedule": "raw"}
    if use_schedule:
        acc: object = args.accelerate or "auto"
        if (
            args.sparse_budget is not None
            or args.min_sampled_keys is not None
            or args.dense_token_threshold is not None
            or args.accelerate_seed is not None
            or args.no_warm_start_kmeans
        ):
            from loopmap import AcceleratedInference

            preset = args.accelerate or "balanced"
            if preset in ("auto", ""):
                preset = "balanced"
            if preset == "off":
                raise SystemExit(
                    "explicit accelerate field overrides need a non-off preset"
                )
            base = AcceleratedInference.from_preset(preset)
            assert base is not None
            overrides: dict = {}
            if args.sparse_budget is not None:
                overrides["budget"] = args.sparse_budget
            if args.min_sampled_keys is not None:
                overrides["min_sampled_keys"] = args.min_sampled_keys
            if args.dense_token_threshold is not None:
                overrides["dense_token_threshold"] = args.dense_token_threshold
            if args.accelerate_seed is not None:
                overrides["seed"] = args.accelerate_seed
            if args.no_warm_start_kmeans:
                overrides["warm_start_kmeans"] = False
            import dataclasses

            acc = dataclasses.replace(base, **overrides)
        mem_name = args.memory_efficient or "auto"
        if args.no_quantize_weights:
            mem: object = (
                {"quantize_weights": False}
                if mem_name == "auto"
                else {"preset": mem_name, "quantize_weights": False}
            )
        else:
            mem = mem_name
        mapper = LoopMapper(model, device=args.device, accelerate=acc,
                            memory_efficient=mem)
        model = mapper.model
        schedule_meta = {
            "schedule": "upstream",
            "accelerate": (
                mapper.accelerated_inference.preset
                if mapper.accelerated_inference is not None
                else "off"
            ),
            "memory_efficient": (
                mapper.memory_efficient_inference is not None
            ),
            "quantize_weights": bool(
                mapper.memory_efficient_inference is not None
                and mapper.memory_efficient_inference.quantize_weights
            ),
        }

    decode_steps = [int(x) for x in args.decode_steps.split(",") if x.strip()]
    # cutoff = 0 never fires (the signal is non-negative), i.e. exactly
    # max_steps passes — the same fixed budget the CLI's --no-adaptive uses.
    stopping = AdaptiveStoppingConfig(
        cutoff=0.0 if args.no_adaptive else args.cutoff,
        patience=args.patience,
        max_steps=args.max_steps,
    )
    with torch.inference_mode():
        output = model(images[None], stopping, decode_steps)

    prefix = Path(args.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    save(Path(f"{prefix}.frames.bin"), images.cpu().numpy())

    endpoints = {int(k): v for k, v in output.decoded.items()}
    endpoints[int(output.stop_steps[0])] = (output.pose_enc, output.depth)
    passes = []
    for step, (pose, depth) in sorted(endpoints.items()):
        c2w, intr, points = decode_cameras_and_points(pose, depth)
        base = f"{prefix}.pass{step}"
        save(Path(f"{base}.pose_enc.bin"), pose[0].float().cpu().numpy())
        save(Path(f"{base}.c2w.bin"), c2w[0].cpu().numpy())
        save(Path(f"{base}.intrinsics.bin"), intr[0].cpu().numpy())
        save(Path(f"{base}.depth.bin"), depth[0].float().cpu().numpy())
        save(Path(f"{base}.points.bin"), points[0].cpu().numpy())
        passes.append(step)
        if step == int(output.stop_steps[0]):
            for name, arr in (
                ("pose_enc", pose[0].float().cpu().numpy()),
                ("c2w", c2w[0].cpu().numpy()),
                ("intrinsics", intr[0].cpu().numpy()),
                ("depth", depth[0].float().cpu().numpy()),
                ("points", points[0].cpu().numpy()),
            ):
                save(Path(f"{prefix}.{name}.bin"), arr)

    meta = {
        "stop_step": int(output.stop_steps[0]),
        "stopped": bool(output.stopped[0]),
        "executed_steps": int(output.executed_steps),
        "passes": passes,
        "signals": [float(x) for x in output.signals[:, 0].tolist()],
        **schedule_meta,
    }
    Path(f"{prefix}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
