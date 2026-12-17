#!/usr/bin/env python3
"""PyTorch counterpart of bench_multiview_fleet.py for the TDX-style ETH3D
multi-view protocol.

This regenerates the landed 66-set per-set PyTorch JSONs under
`benchmarks/results/fleet/pytorch_check/` with the exact same dataset
sampler, prediction contract and metric function as the C++ fleet script.
Metrics are always computed with TF32 off (the relative-pose bmm is TF32
sensitive at 2 views); the official model forward precision policy (bf16
autocast for VGGT-Omega, official bf16/TF32 for LoopMap) is kept.

Usage:
  python3 scripts/bench_pytorch_multiview.py --arch loopmap \
      --out benchmarks/results/fleet/pytorch_check/\
loopmap_tdx_eth3d_66sets_tf32on.json
  python3 scripts/bench_pytorch_multiview.py --arch vggt-omega \
      --out benchmarks/results/fleet/pytorch_check/\
vggt_omega_tdx_eth3d_66sets_tf32on.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

CPP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CPP.parent))
sys.path.insert(0, str(CPP / "scripts"))
sys.path.insert(0, str(CPP / "scripts" / "vendor"))

from bench_multiview_fleet import (  # noqa: E402
    IGNORE,
    make_loader,
    metric_row,
    scene_frame_counts,
)

METRICS = [
    "pointmaps_abs_rel",
    "pointmaps_inlier_thres_103",
    "depth_abs_rel",
    "depth_inlier_thres_103",
    "ray_dirs_err_deg",
    "pose_ate_rmse",
    "pose_auc_1",
    "pose_auc_5",
    "pose_auc_30",
]


def make_wrapper(args):
    if args.arch == "loopmap":
        from bench_official_eth3d import LoopMapTorchWrapper

        return LoopMapTorchWrapper(
            str(CPP / "models/pytorch/loopmap/model.safetensors"), False, 0
        )
    mvr = Path(args.mvr_root)
    spec = importlib.util.spec_from_file_location(
        "mvr_boe_torch_mv", str(mvr / "scripts" / "bench_official_eth3d.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return (
        mod.VGGTOmegaWrapper(
            "vggt_omega",
            False,
            str(mvr / "models/pytorch/vggt-omega/vggt_omega_1b_512.pt"),
        )
        .cuda()
        .eval()
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["loopmap", "vggt-omega"], required=True)
    ap.add_argument("--resolution", default="512x336")
    ap.add_argument(
        "--data-root",
        default=str(CPP / "data" / "map-anything-benchmarking" / "eth3d"),
    )
    ap.add_argument(
        "--metadata-dir",
        default=str(CPP / "data" / "map-anything-benchmarking" / "metadata"),
    )
    ap.add_argument("--views", default="2,4,8,16,24,32")
    ap.add_argument("--sets-per-pair", type=int, default=1)
    ap.add_argument("--max-sets", type=int, default=0)
    ap.add_argument(
        "--mvr-root", default=str(CPP.parent.parent / "MultiViewRecon")
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(777)
    np.random.seed(777)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    W, H = (int(x) for x in args.resolution.split("x"))
    views = [int(v) for v in args.views.split(",") if v]
    data_root = Path(args.data_root)
    counts = scene_frame_counts(data_root)
    all_scenes = sorted(counts)
    wrapper = make_wrapper(args)
    from loopmap.models.memory_efficient_inference import (
        MemoryEfficientInference,
    )

    per_view = {}
    t_start = time.time()
    for nv in views:
        scenes = [s for s in all_scenes if counts[s] >= nv]
        if len(scenes) * 3 < len(all_scenes):
            print(f"  {nv} views: skipped")
            continue
        if args.arch == "loopmap":
            if nv == 32:
                wrapper.model.memory_efficient_inference = (
                    MemoryEfficientInference.from_preset("low_vram")
                )
            elif nv == 24:
                wrapper.model.memory_efficient_inference = (
                    MemoryEfficientInference()
                )
            else:
                wrapper.model.memory_efficient_inference = None
        loader = make_loader(args, nv, scenes)
        rows = []
        t0 = time.time()
        for it, batch in enumerate(loader):
            if args.max_sets and it >= args.max_sets:
                break
            for view in batch:
                view["idx"] = view["idx"][2:]
            for view in batch:
                for k in list(view.keys()):
                    if k not in IGNORE:
                        view[k] = view[k].cuda(non_blocking=True)
            with torch.no_grad():
                preds = wrapper(batch)
                row = metric_row(batch, preds, nv)
            rows.append({k: row[k] for k in METRICS})
            del preds, row
            torch.cuda.empty_cache()
        mean = {
            m: float(np.mean([r[m] for r in rows]))
            for m in METRICS
            if all(r.get(m) is not None and np.isfinite(r[m]) for r in rows)
        }
        per_view[str(nv)] = {"sets": len(rows), "rows": rows, "mean": mean}
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        partial_final = {
            m: float(
                np.mean(
                    [d["mean"][m] for d in per_view.values() if m in d["mean"]]
                )
            )
            for m in METRICS
            if any(m in d["mean"] for d in per_view.values())
        }
        out.write_text(
            json.dumps(
                {
                    "model": args.arch,
                    "final": partial_final,
                    "per_view": per_view,
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"  {nv} views: {len(rows)} sets, "
            f"AUC@5 {mean.get('pose_auc_5', float('nan')):.2f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )

    final = {
        m: float(
            np.mean([d["mean"][m] for d in per_view.values() if m in d["mean"]])
        )
        for m in METRICS
        if any(m in d["mean"] for d in per_view.values())
    }
    result = {"model": args.arch, "final": final, "per_view": per_view}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out} in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
