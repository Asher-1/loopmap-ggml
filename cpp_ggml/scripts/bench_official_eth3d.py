#!/usr/bin/env python3
"""Official MapAnything ETH3D dense-n-view benchmark, both runtimes, LoopMap.

Note: this 130-set 2-view legacy harness is kept as a utility only (shared
prediction/metric helpers and optional parity audits); its result tables were
removed. Headline model-quality accuracy is measured on the TDX-style ETH3D
multi-view protocols (`bench_tdx_eth3d.py`, `bench_multiview_fleet.py`).

Walks the OFFICIAL path, not a reimplementation:

  - dataset:  mapanything_min.eth3d.ETH3DWAI with the official test
              hyper-parameters (seed=777, num_views=2, covisibility_thres=0.025,
              resolution 512_1_52_ar = 512x336, transform='imgnorm'), i.e. the
              official random-walk covisibility sampling, 10 sets per scene
              (ResizedDataset to 130 sets);
  - torch:    loopmap.inference.LoopMapper.loop on the same [0,1] frames;
  - C++:      cpp_ggml's loopmap-cli on the very same frames (--bin), same
              stopping rule;
  - metrics:  get_all_info_for_metric_computation + the metric functions of
              benchmarking/dense_n_view/benchmark.py -> the official 8 metrics.

LoopMap has no confidence head and no metric-scale head, so `conf` is ones and
`metric_scale_abs_rel` is reported as N/A (the official wrapper's other seven
metrics do not read either).

Usage:
  python3 scripts/bench_official_eth3d.py \
      --data-root <...>/eth3d --metadata-dir <...>/metadata \
      --cli build-cuda/bin/loopmap-cli --gguf models/gguf/loopmap-f16.gguf \
      [--num-sets 130] [--out .../results/bench_official_eth3d.md]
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

CPP = Path(__file__).resolve().parent.parent
REPO = CPP.parent
# The official sampling + metric code is vendored under
# `scripts/vendor/mapanything_min` (extracted verbatim from
# facebookresearch/map-anything @ 3d10cf7, Apache-2.0). It is self-contained:
# no submodule, no `mapanything` import, and it carries the numpy >= 2
# `np.linalg.linalg` patch its own `metrics.align()` needs.

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CPP / "scripts" / "vendor"))
sys.path.insert(0, str(CPP / "scripts"))

from mapanything_min.benchmark_metrics import (  # noqa: E402
    get_all_info_for_metric_computation,
)
from mapanything_min.easy_dataset import ResizedDataset  # noqa: E402
from mapanything_min.eth3d import ETH3DWAI  # noqa: E402

from loopmap.models import LoopMap  # noqa: E402
from loopmap.utils.camera import (  # noqa: E402
    closed_form_inverse_se3,  # noqa: E402
    encoding_to_camera,  # noqa: E402
)

METRICS = [
    "metric_scale_abs_rel",
    "pointmaps_abs_rel",
    "pointmaps_inlier_thres_103",
    "z_depth_abs_rel",
    "z_depth_inlier_thres_103",
    "ray_dirs_err_deg",
    "pose_ate_rmse",
    "pose_auc_5",
    # extension columns (not part of the official 8, reported for diagnostics
    # and for the fleet chart parity with the MultiViewRecon benchmark):
    # mean relative rotation / camera-center error in view0's frame, and the
    # rotation AUC@30 counterpart — computed exactly like MultiViewRecon's
    # bench_official_eth3d.py (rot_err_deg = rr.mean(), center_err =
    # tt.mean(), rot_auc_30 = calculate_auc_np(..., 30)[0] * 100)
    "rot_err_deg",
    "center_err",
    "rot_auc_30",
]


def mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) -> quaternions (..., 4) in (x, y, z, w).

    Uses the same branch-selecting PyTorch3D conversion as the MapAnything /
    VGGT-Omega helpers. A trace-only sqrt formula is inaccurate near 180-degree
    rotations (w = 0), where the sign of the quaternion axis is lost.
    """
    from mapanything_min.metrics import mat_to_quat as _impl

    return _impl(R)


def make_dataset(args):
    res = tuple(int(x) for x in args.resolution.split("x"))
    base = ETH3DWAI(
        resolution=res,  # official 512_1_52_ar = (512, 336)
        principal_point_centered=False,
        seed=777,  # official test seed
        transform="imgnorm",
        data_norm_type="identity",
        ROOT=str(args.data_root),
        dataset_metadata_dir=str(args.metadata_dir),
        variable_num_views=False,
        num_views=args.num_views,
        covisibility_thres=0.025,
    )
    return ResizedDataset(args.num_sets, base)


def format_contract(pose_enc, depth, H, W):
    """The MapAnything prediction contract both runtimes share: pose_enc
    (B,S,9) + z-depth -> per-view dicts. LoopMap predicts no confidence, so
    `conf` is ones (the official metrics used here never read it)."""
    from mapanything_min.geometry import (
        convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap,
        convert_z_depth_to_depth_along_ray,
        depthmap_to_camera_frame,
        get_rays_in_camera_frame,
    )

    extrinsics, intrinsics = encoding_to_camera(pose_enc, (H, W))
    out = []
    for v in range(pose_enc.shape[1]):
        world_from_camera = closed_form_inverse_se3(extrinsics[:, v])
        K = intrinsics[:, v]
        depth_z = depth[:, v]
        pts3d_cam, _ = depthmap_to_camera_frame(depth_z, K)
        depth_along_ray = convert_z_depth_to_depth_along_ray(
            depth_z, K
        ).unsqueeze(-1)
        _, ray_dirs = get_rays_in_camera_frame(
            K, H, W, normalize_to_unit_sphere=True
        )
        cam_trans = world_from_camera[..., :3, 3]
        cam_quats = mat_to_quat(world_from_camera[..., :3, :3])
        pts3d = convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(
            ray_dirs, depth_along_ray, cam_trans, cam_quats
        )
        out.append(
            {
                "pts3d": pts3d,
                "pts3d_cam": pts3d_cam,
                "ray_directions": ray_dirs,
                "depth_along_ray": depth_along_ray,
                "cam_trans": cam_trans,
                "cam_quats": cam_quats,
                "conf": torch.ones_like(depth_z),
            }
        )
    return out


class LoopMapTorchWrapper:
    """Official torch side: `LoopMap.forward` with the default stopping rule
    (cutoff 0.2, patience 1, max 32 passes), decoding K_stop only.

    `f32=True` disables torch.autocast process-wide, which is what the
    official CUDA path would otherwise use (the image encoder hardcodes a bf16
    autocast on CUDA). The default keeps the official bf16 behaviour; the
    f32 arm exists so the two sides can be compared at the same precision.
    """

    def __init__(
        self,
        ckpt,
        f32: bool,
        max_steps: int = 0,
        memory_efficient: bool = False,
        tier_gguf: str = "",
        fixed_steps: bool = False,
    ):
        self.fixed_steps = fixed_steps
        self.model = LoopMap.from_checkpoint(ckpt)
        self.tier_gguf = tier_gguf
        if tier_gguf:
            # The TIER-MATCHED arm: torch is handed exactly the weights the C++
            # tier loads (the dequantized tensors of the tier's own GGUF), so
            # the difference between this arm and the f32 reference is the
            # tier's own rounding and nothing else. Everything else about the
            # arm — bf16 autocast, TF32, the stopping rule — is unchanged.
            from probe_quant_tier_torch import apply_gguf_tier_weights

            self.model, info = apply_gguf_tier_weights(self.model, tier_gguf)
            if info["missing"] or info["unexpected"]:
                raise RuntimeError(
                    "tier weight mapping is not clean, refusing to measure: "
                    f"{info}"
                )
        self.model = self.model.cuda().eval()
        self.model.requires_grad_(False)
        self.max_steps = max_steps
        self.last_stop = None
        if memory_efficient:
            # Same chunked schedule the cpp CLI's --memory-efficient runs, so
            # the two arms stay on one numerical path at view counts where the
            # plain schedule does not fit on the card.
            from loopmap.models.memory_efficient_inference import (
                MemoryEfficientInference,
            )

            self.model.memory_efficient_inference = MemoryEfficientInference(
                quantize_weights=False
            )
        if f32:

            class _NoAutocast:
                def __init__(self, *a, **k):
                    pass

                def __enter__(self):
                    return None

                def __exit__(self, *a):
                    return False

            torch.autocast = lambda *a, **k: _NoAutocast()

    @torch.no_grad()
    def __call__(self, batch):
        from loopmap.models.adaptive_stopping import AdaptiveStoppingConfig

        imgs = torch.stack([v["img"] for v in batch], dim=1).cuda()
        _, _, _, H, W = imgs.shape
        stopping = (
            AdaptiveStoppingConfig(
                max_steps=self.max_steps,
                cutoff=0.0 if self.fixed_steps else 0.2,
            )
            if self.max_steps
            else None
        )
        output = self.model(imgs, stopping, ())
        sig = output.signals
        self.last_stop = {
            "executed_steps": int(output.executed_steps),
            "stop_steps": [int(x) for x in output.stop_steps],
            "signals": [
                float(x) for x in sig.detach().float().cpu().reshape(-1)
            ],
        }
        return format_contract(
            output.pose_enc.float(), output.depth.float(), H, W
        )


def cpp_predictions(views, args):
    imgs = torch.stack([v["img"] for v in views], dim=1)  # (B,S,3,H,W)
    _, S, _, H, W = imgs.shape
    with tempfile.TemporaryDirectory() as td:
        frames = imgs[0].cpu().contiguous().numpy()
        frames.tofile(f"{td}/frames.bin")
        prefix = f"{td}/out"
        cmd = [
            args.cli,
            "--model",
            args.gguf,
            "--bin",
            f"{td}/frames.bin",
            "--H",
            str(H),
            "--W",
            str(W),
            "--S",
            str(S),
            "--out-prefix",
            prefix,
            "--device",
            args.device,
        ]
        if args.max_steps:
            cmd += ["--max-steps", str(args.max_steps)]
        if args.cpp_fast:
            cmd += ["--no-f32-accuracy"]
        if args.device.lower().startswith("cuda") and getattr(
            args, "torch_tf32", False
        ):
            cmd += ["--cuda-tf32"]
        cmd += ["--accelerate", "off", "--no-quantize-weights"]
        if getattr(args, "cpp_memory_efficient", False):
            cmd += ["--memory-efficient", "on"]
        else:
            cmd += ["--memory-efficient", "off"]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CLI failed:\n{proc.stderr[-800:]}")
        pose_enc = (
            torch.from_numpy(
                np.fromfile(f"{prefix}.pose_enc.bin", dtype=np.float32).reshape(
                    S, 9
                )
            )
            .unsqueeze(0)
            .cuda()
        )
        depth = (
            torch.from_numpy(
                np.fromfile(f"{prefix}.depth.bin", dtype=np.float32).reshape(
                    S, H, W
                )
            )
            .unsqueeze(0)
            .cuda()
        )
        # The stopping decision is part of the result on an adaptive model: a
        # tier that stops one pass earlier or later changes every metric, so
        # each set's K_stop is recorded for BOTH arms and compared per set.
        stop_path = Path(f"{prefix}.stop.json")
        stop = json.loads(stop_path.read_text()) if stop_path.exists() else {}
    return format_contract(pose_enc, depth, H, W), {
        "executed_steps": int(stop.get("executed_steps", 0)),
        "stop_steps": [int(x) for x in stop.get("passes", [])],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arch",
        default="loopmap",
        choices=["loopmap"],
        help="the official protocol is arch-parameterised; this "
        "repository only ships the LoopMap implementation, "
        "so anything else is rejected rather than silently "
        "running the wrong model",
    )
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--metadata-dir", required=True)
    ap.add_argument("--cli", default=str(CPP / "build-cuda/bin/loopmap-cli"))
    ap.add_argument("--gguf", default=str(CPP / "models/gguf/loopmap-f16.gguf"))
    ap.add_argument(
        "--ckpt", default=str(CPP / "models/pytorch/loopmap/model.safetensors")
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resolution", default="512x336")
    ap.add_argument("--num-views", type=int, default=2)
    ap.add_argument("--num-sets", type=int, default=130)
    ap.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="0 = the model's default rule (max 32 passes)",
    )
    ap.add_argument(
        "--torch-f32",
        action="store_true",
        help="disable the official bf16 autocast on the torch "
        "side so both runtimes are f32",
    )
    ap.add_argument(
        "--torch-tf32",
        dest="torch_tf32",
        action="store_true",
        help="allow TF32 for torch FP32 matmuls. Off by default: torch's "
        "own default is allow_tf32=false and the C++ arms pin the cuBLAS "
        "handle to exact FP32 (LOOPMAP_CUDA_DISABLE_TF32), so TF32 on is a "
        "harness mismatch for accuracy (it moved pose_auc_5 by ~3 points on "
        "130 sets). Pass this only to reproduce the historical timing-recipe "
        "arm.",
    )
    ap.add_argument(
        "--torch-no-tf32",
        dest="torch_tf32",
        action="store_false",
    )
    ap.set_defaults(torch_tf32=False)
    ap.add_argument("--skip-torch", action="store_true")
    ap.add_argument("--skip-cpp", action="store_true")
    ap.add_argument(
        "--torch-tier-gguf",
        default="",
        help="TIER-MATCHED arm: hand the torch model the dequantized "
        "tensors of this GGUF, i.e. exactly the weights the C++ tier "
        "loads. The gap to an f32-weights torch arm is then the tier's "
        "own rounding, and the gap to the C++ arm is the C++'s own "
        "implementation error. Same bf16 autocast, TF32 policy and "
        "stopping rule as every other torch arm",
    )
    ap.add_argument(
        "--cpp-fast",
        action="store_true",
        help="run the C++ arm with --no-f32-accuracy, i.e. the SAME "
        "kernel profile scripts/bench_latency.py measures. Without "
        "this the C++ arm runs the default parity profile, so the "
        "accuracy and the speed numbers would describe two "
        "different configurations",
    )
    ap.add_argument(
        "--out",
        default=str(CPP / "benchmarks/results/bench_official_eth3d.md"),
    )
    args = ap.parse_args()

    torch.manual_seed(777)
    np.random.seed(777)

    # Upstream `mapanything.datasets` flipped TF32 on at import time (a
    # module-level side effect of `mapanything.models.mapanything.model`). The
    # vendored package deliberately carries no global side effects, so the
    # benchmark states the precision policy itself: torch TF32 is off by
    # default (torch's own default, matching the C++ cuBLAS handle pinned to
    # exact F32 by LOOPMAP_CUDA_DISABLE_TF32). TF32 on moved torch pose_auc_5
    # from 89.846 to 86.462 on the 130-set bench while the continuous metrics
    # barely changed; --torch-tf32 restores the timing-recipe arm and the flag
    # is recorded in the sidecar JSON and markdown provenance.
    torch.backends.cuda.matmul.allow_tf32 = bool(args.torch_tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.torch_tf32)

    dataset = make_dataset(args)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=2
    )
    loader.dataset.set_epoch(0)
    print(
        f"official ETH3D protocol: {len(loader)} sets x {args.num_views} "
        f"views, {args.resolution}, seed 777"
    )

    torch_model = (
        None
        if args.skip_torch
        else LoopMapTorchWrapper(
            args.ckpt,
            args.torch_f32,
            args.max_steps,
            tier_gguf=args.torch_tier_gguf,
        )
    )

    from mapanything_min.metrics import (  # noqa: E402
        calculate_auc_np,
        evaluate_ate,
        l2_distance_of_unit_ray_directions_to_angular_error,
        m_rel_ae,
        se3_to_relative_pose_error,
        thresh_inliers,
    )

    sources = ([] if args.skip_torch else ["torch"]) + (
        [] if args.skip_cpp else ["cpp"]
    )
    agg = {src: {m: [] for m in METRICS} for src in sources}
    stops = {src: [] for src in sources}
    per_set = []

    for it, batch in enumerate(loader):
        n_views = len(batch)
        for view in batch:
            view["idx"] = view["idx"][2:]
        ignore = {
            "depthmap",
            "dataset",
            "label",
            "instance",
            "idx",
            "true_shape",
            "rng",
            "data_norm_type",
        }
        for view in batch:
            for k in list(view.keys()):
                if k not in ignore:
                    view[k] = view[k].cuda(non_blocking=True)

        preds_by_src = {}
        if torch_model is not None:
            with torch.no_grad():
                preds_by_src["torch"] = torch_model(batch)
            stops["torch"].append(torch_model.last_stop["executed_steps"])
        if not args.skip_cpp:
            preds_by_src["cpp"], cpp_stop = cpp_predictions(batch, args)
            stops["cpp"].append(cpp_stop["executed_steps"])
        row = {"set": it}
        row.update({f"kstop_{s}": stops[s][-1] for s in sources})

        for src, preds in preds_by_src.items():
            gt_info, pr_info, valid_masks = get_all_info_for_metric_computation(
                batch, preds
            )
            vals = {
                m: []
                for m in (
                    "pointmaps_abs_rel",
                    "pointmaps_inlier_thres_103",
                    "z_depth_abs_rel",
                    "z_depth_inlier_thres_103",
                    "ray_dirs_err_deg",
                )
            }
            gt_poses, pr_poses = [], []
            for v in range(n_views):
                vm = valid_masks[v][0].numpy()
                vals["pointmaps_abs_rel"].append(
                    m_rel_ae(
                        gt_info["pts3d"][v][0].numpy(),
                        pr_info["pts3d"][v][0].numpy(),
                        vm,
                    )
                )
                vals["pointmaps_inlier_thres_103"].append(
                    thresh_inliers(
                        gt=gt_info["pts3d"][v][0].numpy(),
                        pred=pr_info["pts3d"][v][0].numpy(),
                        mask=vm,
                        thresh=1.03,
                    )
                )
                vals["z_depth_abs_rel"].append(
                    m_rel_ae(
                        gt_info["z_depths"][v][0].numpy(),
                        pr_info["z_depths"][v][0].numpy(),
                        vm,
                    )
                )
                vals["z_depth_inlier_thres_103"].append(
                    thresh_inliers(
                        gt=gt_info["z_depths"][v][0].numpy(),
                        pred=pr_info["z_depths"][v][0].numpy(),
                        mask=vm,
                        thresh=1.03,
                    )
                )
                l2 = torch.norm(
                    gt_info["ray_directions"][v][0]
                    - pr_info["ray_directions"][v][0],
                    dim=-1,
                )
                vals["ray_dirs_err_deg"].append(
                    float(
                        l2_distance_of_unit_ray_directions_to_angular_error(
                            l2
                        ).mean()
                    )
                )
                gt_poses.append(gt_info["poses"][v][0])
                pr_poses.append(pr_info["poses"][v][0])
            ate = evaluate_ate(gt_traj=gt_poses, est_traj=pr_poses)
            gt_s = torch.stack(gt_poses)
            pr_s = torch.stack(pr_poses)
            rr, tt = se3_to_relative_pose_error(pr_s, gt_s, n_views)
            auc5 = (
                calculate_auc_np(
                    rr.cpu().numpy(), tt.cpu().numpy(), max_threshold=5
                )[0]
                * 100.0
            )
            auc30 = (
                calculate_auc_np(
                    rr.cpu().numpy(), tt.cpu().numpy(), max_threshold=30
                )[0]
                * 100.0
            )
            for m in (
                "pointmaps_abs_rel",
                "pointmaps_inlier_thres_103",
                "z_depth_abs_rel",
                "z_depth_inlier_thres_103",
                "ray_dirs_err_deg",
            ):
                agg[src][m].append(float(np.mean(vals[m])))
            agg[src]["pose_ate_rmse"].append(float(ate))
            agg[src]["pose_auc_5"].append(float(auc5))
            agg[src]["rot_err_deg"].append(float(rr.mean().cpu()))
            agg[src]["center_err"].append(float(tt.mean().cpu()))
            agg[src]["rot_auc_30"].append(float(auc30))
            row[f"auc5_{src}"] = float(auc5)
            row[f"rot_err_{src}"] = float(rr.mean().cpu())
        per_set.append(row)
        if (it + 1) % 10 == 0:
            print(f"  {it + 1}/{len(loader)} sets")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        src: {
            m: (float(np.mean(v)) if v else None) for m, v in agg[src].items()
        }
        for src in sources
    }
    # ---- stopping decisions, per set and in aggregate -------------------
    stop_txt = ""
    if len(sources) == 2:
        eq = sum(
            1
            for a, b in zip(stops["torch"], stops["cpp"], strict=False)
            if a == b
        )
        stop_txt = (
            f"\nK_stop per set: torch mean "
            f"{np.mean(stops['torch']):.3f} "
            f"({min(stops['torch'])}-{max(stops['torch'])}), cpp mean "
            f"{np.mean(stops['cpp']):.3f} "
            f"({min(stops['cpp'])}-{max(stops['cpp'])}); equal on "
            f"{eq}/{len(stops['torch'])} sets.\n"
        )
    elif sources:
        s0 = sources[0]
        stop_txt = (
            f"\nK_stop per set: {s0} mean {np.mean(stops[s0]):.3f} "
            f"({min(stops[s0])}-{max(stops[s0])}).\n"
        )
    torch_prec = "none (f32)" if args.torch_f32 else "bf16 autocast"
    prov_parts = []
    if not args.skip_torch:
        prov_parts.append(
            "torch weights = "
            + (args.torch_tier_gguf or "f32 checkpoint")
            + f"; torch precision = {torch_prec}, TF32 "
            + ("on" if args.torch_tf32 else "off")
        )
    if not args.skip_cpp:
        prov_parts.append(
            f"cpp = {args.gguf} on {args.device}, profile = "
            + ("fast (--no-f32-accuracy)" if args.cpp_fast else "parity")
        )
    prov = "\nProvenance: " + "; ".join(prov_parts) + ".\n"
    has_diff = len(sources) == 2
    header = (
        "| metric | "
        + " | ".join(sources)
        + (" | |diff| |" if has_diff else " |")
    )
    sep = "|" + "---|" * (len(sources) + 1 + int(has_diff))
    md_rows = []
    for m in METRICS:
        cells = [
            "N/A" if summary[s][m] is None else f"{summary[s][m]:.6f}"
            for s in sources
        ]
        if has_diff:
            cells.append(
                f"{abs(summary['torch'][m] - summary['cpp'][m]):.6f}"
                if summary["torch"][m] is not None
                and summary["cpp"][m] is not None
                else "N/A"
            )
        md_rows.append(f"| {m} | " + " | ".join(cells) + " |")
    out.write_text(
        "# LoopMap — official ETH3D dense-n-view benchmark\n\n"
        f"{len(loader)} sets x {args.num_views} views, {args.resolution}, "
        "seed 777 (official random-walk covisibility sampling).\n\n"
        + header
        + "\n"
        + sep
        + "\n"
        + "\n".join(md_rows)
        + "\n"
        + stop_txt
        + prov
    )
    # per-set sidecar: the stopping decision of every set, both arms
    side = out.with_suffix(".sets.json")
    side.write_text(
        json.dumps(
            {
                "torch_tier_gguf": args.torch_tier_gguf,
                "cpp_gguf": args.gguf,
                "device": args.device,
                "cpp_fast": bool(args.cpp_fast),
                "num_sets": len(loader),
                "torch_tf32": bool(args.torch_tf32),
                "stops": stops,
                "per_set": per_set,
            },
            indent=2,
        )
        + "\n"
    )
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out} and {side}")
    for src in sources:
        print(src, {k: v for k, v in summary[src].items() if v is not None})


if __name__ == "__main__":
    main()
