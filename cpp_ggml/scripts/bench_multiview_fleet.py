#!/usr/bin/env python3
"""TDX-style ETH3D multi-view accuracy for one fleet model and tier.

This evaluates the C++ GGUF arm of any LoopMap or reference model on the
paper's multi-view ETH3D sampler (official MapAnything ETH3DWAI random-walk
covisibility sampling, seed 777, covisibility_thres 0.025) instead of the
legacy 2-view MapAnything slice.  View counts are evaluated one by one on
the scenes that actually have enough frames, 1 set per (scene, count) pair
by default (66 sets for 2-32 views; the fleet uses 2,4,8,16 = 50 sets), and
the paper aggregation averages sets inside a view count and then averages
the view counts with equal weight.

Why the fleet script stops at 16 views for the reference models: the
patch-14 reference CLIs (pi3x / mapanything / vggt-1b) need >24 GB at
24/32 views with their plain graph (measured 17.4 / 30.6 GiB on a 24 GB
RTX 4090), while LoopMap's chunked schedule fits.  The official 2-32 view
LoopMap table is reported separately in benchmarks/results/bench_tdx_*.

Both C++ CLIs implement the same `<frames.bin> <out_prefix>` --bin-list
protocol, so one process per view count keeps the model loaded while it
evaluates every set of that count.

The retired 130-set 2-view tables were deleted in the 2026-12-17 cleanup;
they had been parity evidence, not a model-quality comparison for LoopMap
(see benchmarks/results/fleet/pytorch_official_check.md).

MapAnything and Pi3X are multimodal: when the C++ CLI and rebuilt GGUFs
carry the official geometric-input encoders, their default comparison arms
feed every available ETH3D GT prior via the bin-list tokens:
  mapanything: rays= depth= pose_quats= pose_trans= metric=1
               (rays + depth_along_ray + camera pose quats/trans + metric)
  pi3x:        intrinsics= depth= poses= metric=1
               (pixel intrinsics + z-depth depthmap + camera_pose 4x4)
Pass `--prior-mode none` for the images-only ablation. Other models ignore
`--prior-mode` (they only have images).

Metrics are the paper's dense-geometry/pose set plus the fleet's rotation,
center and metric-scale diagnostics:
  pose_auc_1, pose_auc_5, pose_auc_30, pose_ate_rmse, ray_dirs_err_deg,
  depth_abs_rel, depth_inlier_thres_103, pointmaps_abs_rel,
  pointmaps_inlier_thres_103, rot_err_deg, center_err, rot_auc_30,
  metric_scale_abs_rel (reference proxy where the model is not metric).

Usage:
  python3 scripts/bench_multiview_fleet.py --arch loopmap \
      --cli build-cuda/bin/loopmap-cli --gguf models/gguf/loopmap-f16.gguf \
      --resolution 512x336 --views 2,4,8,16 --out <result.json>
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

CPP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CPP / "scripts" / "vendor"))
sys.path.insert(0, str(CPP / "scripts"))

from bench_official_eth3d import format_contract, mat_to_quat  # noqa: E402
from mapanything_min.benchmark_metrics import (  # noqa: E402
    get_all_info_for_metric_computation,
)
from mapanything_min.easy_dataset import ResizedDataset  # noqa: E402
from mapanything_min.eth3d import ETH3DWAI  # noqa: E402
from mapanything_min.metrics import (  # noqa: E402
    calculate_auc_np,
    evaluate_ate,
    l2_distance_of_unit_ray_directions_to_angular_error,
    m_rel_ae,
    se3_to_relative_pose_error,
    thresh_inliers,
)

METRICS = [
    "pose_auc_1",
    "pose_auc_5",
    "pose_auc_30",
    "pose_ate_rmse",
    "ray_dirs_err_deg",
    "depth_abs_rel",
    "depth_inlier_thres_103",
    "pointmaps_abs_rel",
    "pointmaps_inlier_thres_103",
    "rot_err_deg",
    "center_err",
    "rot_auc_30",
    "metric_scale_abs_rel",
]

IGNORE = {
    "depthmap",
    "dataset",
    "label",
    "instance",
    "idx",
    "true_shape",
    "rng",
    "data_norm_type",
}


def scene_frame_counts(data_root: Path) -> dict[str, int]:
    out = {}
    for p in sorted(data_root.iterdir()):
        meta_p = p / "scene_meta.json"
        if p.is_dir() and meta_p.exists():
            meta = json.loads(meta_p.read_text())
            out[p.name] = len(meta["frames"])
    return out


def make_loader(args, nv: int, scenes: list[str]):
    W, H = (int(x) for x in args.resolution.split("x"))
    base = ETH3DWAI(
        resolution=(W, H),
        principal_point_centered=False,
        seed=777,
        transform="imgnorm",
        data_norm_type="identity",
        ROOT=str(args.data_root),
        dataset_metadata_dir=str(args.metadata_dir),
        variable_num_views=False,
        num_views=nv,
        covisibility_thres=0.025,
    )
    base.scenes = list(scenes)
    base.num_of_scenes = len(base.scenes)
    ds = ResizedDataset(args.sets_per_pair * len(scenes), base)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=2
    )
    loader.dataset.set_epoch(0)
    return loader


def _read(prefix: str, suffix: str, shape, dtype=np.float32):
    return torch.from_numpy(
        np.fromfile(f"{prefix}.{suffix}", dtype=dtype).reshape(shape)
    )


def _pi_family_preds(arch: str, prefix: str, S: int, H: int, W: int):
    ext = _read(prefix, "pose.bin", (S, 4, 4)).unsqueeze(0).cuda()
    cam_trans = ext[..., :3, 3]
    cam_quats = mat_to_quat(ext[..., :3, :3])
    conf = _read(prefix, "conf.bin", (S, H, W, 1)).unsqueeze(0).cuda()
    if arch == "mapanything":
        # New official-contract CLI outputs: .ray_directions.bin,
        # .depth_along_ray.bin, .local_points.bin (= pts3d_cam). Fall back to
        # the historical images-only layout (local_points=rays, depth=dal).
        if (
            Path(f"{prefix}.ray_directions.bin").exists()
            and Path(f"{prefix}.depth_along_ray.bin").exists()
        ):
            rays = (
                _read(prefix, "ray_directions.bin", (S, H, W, 3))
                .unsqueeze(0)
                .cuda()
            )
            dal = (
                _read(prefix, "depth_along_ray.bin", (S, H, W))
                .unsqueeze(0)
                .unsqueeze(-1)
                .cuda()
            )
            if Path(f"{prefix}.local_points.bin").exists():
                pts3d_cam = (
                    _read(prefix, "local_points.bin", (S, H, W, 3))
                    .unsqueeze(0)
                    .cuda()
                )
            else:
                pts3d_cam = rays * dal
        else:
            rays = (
                _read(prefix, "local_points.bin", (S, H, W, 3))
                .unsqueeze(0)
                .cuda()
            )
            dal = (
                _read(prefix, "depth.bin", (S, H, W))
                .unsqueeze(0)
                .unsqueeze(-1)
                .cuda()
            )
            pts3d_cam = rays * dal
        pts = _read(prefix, "points.bin", (S, H, W, 3)).unsqueeze(0).cuda()
        scale = float(_read(prefix, "scale.bin", (1,))[0])
        msf = torch.full((1,), scale, dtype=torch.float32, device="cuda")
        return [
            {
                "pts3d": pts[:, v],
                "pts3d_cam": pts3d_cam[:, v],
                "ray_directions": rays[:, v],
                "depth_along_ray": dal[:, v],
                "cam_trans": cam_trans[:, v],
                "cam_quats": cam_quats[:, v],
                "conf": conf[:, v],
                "metric_scaling_factor": msf,
            }
            for v in range(S)
        ]
    lp = _read(prefix, "local_points.bin", (S, H, W, 3)).unsqueeze(0).cuda()
    pts = _read(prefix, "points.bin", (S, H, W, 3)).unsqueeze(0).cuda()
    dal = torch.norm(lp, dim=-1, keepdim=True)
    ray_path = Path(f"{prefix}.ray_directions.bin")
    if arch == "pi3x" and ray_path.exists():
        # official pi3x output contract: rays is the model's ray head
        # (`preds["rays"]`), emitted explicitly by the CLI
        rays = (
            _read(prefix, "ray_directions.bin", (S, H, W, 3))
            .unsqueeze(0)
            .cuda()
        )
    else:
        rays = lp / dal.clamp_min(1e-12)
    scale_path = Path(f"{prefix}.scale.bin")
    scale = (
        float(_read(prefix, "scale.bin", (1,))[0])
        if arch in ("pi3x", "pi4") and scale_path.exists()
        else None
    )
    msf = (
        torch.full((1,), scale, dtype=torch.float32, device="cuda")
        if scale is not None
        else None
    )
    return [
        {
            "pts3d": pts[:, v],
            "pts3d_cam": lp[:, v],
            "ray_directions": rays[:, v],
            "depth_along_ray": dal[:, v],
            "cam_trans": cam_trans[:, v],
            "cam_quats": cam_quats[:, v],
            "conf": conf[:, v],
            **({"metric_scaling_factor": msf} if msf is not None else {}),
        }
        for v in range(S)
    ]


def load_preds(arch: str, prefix: str, S: int, H: int, W: int):
    if arch in ("loopmap", "vggt", "vggt_omega"):
        if arch == "loopmap":
            pose = _read(prefix, "pose_enc.bin", (S, 9)).unsqueeze(0).cuda()
        else:
            pose = _read(prefix, "pose.bin", (S, 9)).unsqueeze(0).cuda()
        depth = _read(prefix, "depth.bin", (S, H, W)).unsqueeze(0).cuda()
        preds = format_contract(pose, depth, H, W)
        stop_p = Path(f"{prefix}.stop.json")
        stop = json.loads(stop_p.read_text()) if stop_p.exists() else None
        return preds, stop
    return _pi_family_preds(arch, prefix, S, H, W), None


def _write_prior_files(
    td: Path, it: int, batch, nv: int, H: int, W: int, arch: str
):
    """Write all available GT priors for mapanything / pi3x; return tokens."""

    def stacked(key):
        return (
            torch.stack([v[key] for v in batch], dim=1)[0].contiguous().numpy()
        )

    if arch == "pi3x":
        intr = stacked("camera_intrinsics").astype(np.float32)
        dep = stacked("depthmap")
        if dep.ndim == 4 and dep.shape[-1] == 1:
            dep = dep[..., 0]
        dep = dep.astype(np.float32)
        poses = stacked("camera_pose").astype(np.float32)
        assert intr.size == nv * 9, (intr.size, nv * 9)
        assert dep.size == nv * H * W, (dep.size, nv * H * W)
        assert poses.size == nv * 16, (poses.size, nv * 16)
        paths = {}
        for suffix, arr in (
            ("intrinsics", intr),
            ("depth", dep),
            ("poses", poses),
        ):
            p = td / f"set{it}.{suffix}.bin"
            arr.tofile(p)
            paths[suffix] = str(p)
        return [
            f"intrinsics={paths['intrinsics']}",
            f"depth={paths['depth']}",
            f"poses={paths['poses']}",
            "metric=1",
        ]

    def flat(key):
        return torch.cat([v[key].reshape(-1) for v in batch]).float()

    rays = flat("ray_directions_cam").contiguous().numpy()
    depth = flat("depth_along_ray").contiguous().numpy()
    quats = flat("camera_pose_quats").contiguous().numpy()
    trans = flat("camera_pose_trans").contiguous().numpy()
    assert rays.size == nv * H * W * 3, (rays.size, nv * H * W * 3)
    assert depth.size == nv * H * W, (depth.size, nv * H * W)
    assert quats.size == nv * 4, (quats.size, nv * 4)
    assert trans.size == nv * 3, (trans.size, nv * 3)
    paths = {}
    for suffix, arr in (
        ("rays", rays),
        ("depth", depth),
        ("quats", quats),
        ("trans", trans),
    ):
        p = td / f"set{it}.{suffix}.bin"
        arr.tofile(p)
        paths[suffix] = str(p)
    return [
        f"rays={paths['rays']}",
        f"depth={paths['depth']}",
        f"pose_quats={paths['quats']}",
        f"pose_trans={paths['trans']}",
        "metric=1",
    ]


def _metric_row_impl(batch, preds, n_views: int) -> dict:
    gt_info, pr_info, valid_masks = get_all_info_for_metric_computation(
        batch, preds
    )
    vals = {
        k: []
        for k in (
            "pointmaps_abs_rel",
            "pointmaps_inlier_thres_103",
            "depth_abs_rel",
            "depth_inlier_thres_103",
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
        vals["depth_abs_rel"].append(
            m_rel_ae(
                gt_info["z_depths"][v][0].numpy(),
                pr_info["z_depths"][v][0].numpy(),
                vm,
            )
        )
        vals["depth_inlier_thres_103"].append(
            thresh_inliers(
                gt=gt_info["z_depths"][v][0].numpy(),
                pred=pr_info["z_depths"][v][0].numpy(),
                mask=vm,
                thresh=1.03,
            )
        )
        l2 = torch.norm(
            gt_info["ray_directions"][v][0] - pr_info["ray_directions"][v][0],
            dim=-1,
        )
        vals["ray_dirs_err_deg"].append(
            float(
                l2_distance_of_unit_ray_directions_to_angular_error(l2).mean()
            )
        )
        gt_poses.append(gt_info["poses"][v][0])
        pr_poses.append(pr_info["poses"][v][0])
    ate = float(evaluate_ate(gt_traj=gt_poses, est_traj=pr_poses))
    rr, tt = se3_to_relative_pose_error(
        torch.stack(pr_poses), torch.stack(gt_poses), n_views
    )
    rr_np = rr.cpu().numpy()
    tt_np = tt.cpu().numpy()
    out = {k: float(np.mean(v)) for k, v in vals.items()}
    out["pose_ate_rmse"] = ate
    out["pose_auc_1"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=1)[0] * 100
    )
    out["pose_auc_5"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=5)[0] * 100
    )
    out["pose_auc_30"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=30)[0] * 100
    )
    out["rot_err_deg"] = float(rr.mean().cpu())
    out["center_err"] = float(tt.mean().cpu())
    out["rot_auc_30"] = out["pose_auc_30"]
    out["metric_scale_abs_rel"] = None
    if (
        gt_info["metric_scale"] is not None
        and pr_info["metric_scale"] is not None
        and len(gt_info["metric_scale"]) > 0
    ):
        gtn = float(gt_info["metric_scale"][0])
        prn = float(pr_info["metric_scale"][0])
        if gtn > 0:
            out["metric_scale_abs_rel"] = abs(prn - gtn) / gtn
    return out


def metric_row(batch, preds, n_views: int) -> dict:
    """Compute metrics with TF32 off.

    The relative-pose bmm is sensitive to TF32's 10-bit mantissa (at 2 views
    it moved rot_err by up to 1.3 deg and flipped AUC 20-point bins), so the
    metric computation must run in exact FP32 regardless of the model
    forward precision policy.
    """
    prev_m = torch.backends.cuda.matmul.allow_tf32
    prev_c = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        return _metric_row_impl(batch, preds, n_views)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_m
        torch.backends.cudnn.allow_tf32 = prev_c


def cli_bin_list(args, arch: str, list_path: Path, S: int, H: int, W: int):
    cmd = [
        args.cli,
        "--model",
        args.gguf,
        "--bin-list",
        str(list_path),
        "--H",
        str(H),
        "--W",
        str(W),
        "--S",
        str(S),
    ]
    if arch == "loopmap":
        cmd += [
            "--device",
            "cuda",
            "--no-f32-accuracy",
            "--accelerate",
            "off",
            "--no-quantize-weights",
            "--memory-efficient",
            "off",
        ]
    t0 = time.time()
    p = __import__("subprocess").run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if p.returncode != 0:
        raise RuntimeError(
            f"CLI failed ({' '.join(cmd[:4])}):\\n{p.stderr[-1500:]}"
        )
    return time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--resolution", default="512x336")
    ap.add_argument(
        "--data-root",
        default=str(CPP / "data" / "map-anything-benchmarking" / "eth3d"),
    )
    ap.add_argument(
        "--metadata-dir",
        default=str(CPP / "data" / "map-anything-benchmarking" / "metadata"),
    )
    ap.add_argument("--views", default="2,4,8,16")
    ap.add_argument("--sets-per-pair", type=int, default=1)
    ap.add_argument("--max-sets", type=int, default=0)
    ap.add_argument(
        "--prior-mode",
        choices=["all_priors", "none"],
        default=None,
        help="mapanything / pi3x: all_priors (default; every available GT "
        "prior) or none (images-only ablation); other models only accept "
        "none",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    prior_mode = args.prior_mode or (
        "all_priors" if args.arch in ("mapanything", "pi3x") else "none"
    )
    if prior_mode != "none" and args.arch not in ("mapanything", "pi3x"):
        raise SystemExit(
            f"--prior-mode {prior_mode} is only defined for mapanything/pi3x"
        )
    args.prior_mode = prior_mode

    torch.manual_seed(777)
    np.random.seed(777)
    W, H = (int(x) for x in args.resolution.split("x"))
    data_root = Path(args.data_root)
    counts = scene_frame_counts(data_root)
    all_scenes = sorted(counts)
    views = [int(v) for v in args.views.split(",") if v]
    per_view = {}
    kstops = []
    t0 = time.time()
    for nv in views:
        scenes = [s for s in all_scenes if counts[s] >= nv]
        if len(scenes) * 3 < len(all_scenes):
            print(f"  {nv} views: skipped (fewer than 1/3 scenes qualify)")
            continue
        loader = make_loader(args, nv, scenes)
        batches = []
        with tempfile.TemporaryDirectory() as td:
            list_path = Path(td) / "list.txt"
            lines = []
            for it, batch in enumerate(loader):
                if args.max_sets and it >= args.max_sets:
                    break
                frames = (
                    torch.stack([v["img"] for v in batch], dim=1)[0]
                    .contiguous()
                    .numpy()
                )
                bin_path = Path(td) / f"set{it}.bin"
                frames.tofile(bin_path)
                prefix = str(Path(td) / f"out{it}")
                tokens = (
                    _write_prior_files(Path(td), it, batch, nv, H, W, args.arch)
                    if prior_mode == "all_priors"
                    else []
                )
                extra = (" " + " ".join(tokens)) if tokens else ""
                lines.append(f"{bin_path} {prefix}{extra}\n")
                batches.append((it, batch, prefix))
            list_path.write_text("".join(lines))
            dt = cli_bin_list(args, args.arch, list_path, nv, H, W)
            print(
                f"  {nv} views: {len(batches)} sets, CLI {dt:.1f}s",
                flush=True,
            )
            rows = []
            for it, batch, prefix in batches:
                for view in batch:
                    view["idx"] = view["idx"][2:]
                for view in batch:
                    for k in list(view.keys()):
                        if k not in IGNORE:
                            view[k] = view[k].cuda(non_blocking=True)
                preds, stop = load_preds(args.arch, prefix, nv, H, W)
                if stop is not None:
                    kstops.append(int(stop.get("executed_steps", 0)))
                row = {"set": it}
                row.update(metric_row(batch, preds, nv))
                row["scene"] = str(batch[0]["instance"][0])
                rows.append(row)
                del preds
                torch.cuda.empty_cache()
            del batches
            torch.cuda.empty_cache()
        mean = {}
        for m in METRICS:
            vals = [
                r[m] for r in rows if r.get(m) is not None and np.isfinite(r[m])
            ]
            if vals:
                mean[m] = float(np.mean(vals))
        per_view[str(nv)] = {
            "sets": len(rows),
            "mean": mean,
            "rows": rows,
        }
        print(
            f"  {nv} views done: AUC@5 "
            f"{mean.get('pose_auc_5', float('nan')):.2f}"
            f" depth {mean.get('depth_abs_rel', float('nan')):.4f}"
            f" pointmaps {mean.get('pointmaps_abs_rel', float('nan')):.4f}",
            flush=True,
        )
    final = {}
    for m in METRICS:
        vals = [d["mean"][m] for d in per_view.values() if m in d["mean"]]
        if vals:
            final[m] = float(np.mean(vals))
    result = {
        "arch": args.arch,
        "gguf": args.gguf,
        "prior_mode": prior_mode,
        "resolution": args.resolution,
        "views": views,
        "sets_per_pair": args.sets_per_pair,
        "max_sets": args.max_sets,
        "final": final,
        "per_view": per_view,
        "kstop": (
            {
                "n": len(kstops),
                "mean": float(np.mean(kstops)),
                "median": float(np.median(kstops)),
                "min": int(min(kstops)),
                "max": int(max(kstops)),
            }
            if kstops
            else None
        ),
        "elapsed_s": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(
        json.dumps(
            {
                "arch": args.arch,
                "gguf": Path(args.gguf).name,
                "final": {k: round(v, 5) for k, v in final.items()},
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
