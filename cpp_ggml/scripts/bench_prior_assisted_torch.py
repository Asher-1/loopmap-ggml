#!/usr/bin/env python3
"""Prior-assisted check for the multimodal fleet models (MapAnything / Pi3X).

MapAnything and Pi3X are unified multi-modal models: besides images they
accept geometric conditions (camera intrinsics / ray directions, depth,
camera poses). This script measures the official PyTorch arms on the
identical TDX-style ETH3D multi-view sampler:

  - images_only       : official images_only / no geometric inputs
                        (MapAnything geometric_input_config overall_prob=0,
                        dropout_prob=1, all priors 0)
  - intrinsics_prior  : official calibrated_sfm task, GT camera intrinsics
                        supplied as rays (MapAnything ray_directions_cam) or
                        intrinsics matrices (Pi3X `intrinsics=K`)
  - all_priors        : official checkpoint-default multimodal config
                        (overall=1, dropout=0, ray=1, depth=1, cam=1,
                        sparse_depth=0) fed every available ETH3D GT prior:
                        MapAnything ray_directions_cam, depth_along_ray,
                        camera_pose_quats/trans and is_metric_scale=True;
                        Pi3X intrinsics=K, depths=depthmap (z-depth) and
                        poses=camera_pose 4x4

Only MapAnything and Pi3X accept a GT-intrinsics condition; the other fleet
models have no such input path. The MapAnything and Pi3X images-only /
intrinsics / all-priors arms are kept as separate modes with identical
sampler and metric code (TF32 off in metric_row); all_priors is the default
comparison arm for both prior-capable models because their official
checkpoint configs / forward accept the full multimodal inputs.

Protocol matches scripts/bench_multiview_fleet.py and
MultiViewRecon/scripts/bench_multiview_torch.py: official MapAnything ETH3DWAI
random-walk covisibility sampler (seed 777, covisibility 0.025), views
2/4/8/16, 1 set per (scene, count) pair = 50 sets (13/13/13/11), 518x336
(patch-14), equal weight per view count, the same official metric code with
TF32 off inside metric_row(). MapAnything's import enables TF32 for the model
forward (its official policy); metrics always force TF32 off.

Usage:
  python3 scripts/bench_prior_assisted_torch.py --arch mapanything \
      --mode all_priors \
      --out benchmarks/results/fleet/prior_assisted/mapanything_all_priors.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

CPP = Path(__file__).resolve().parent.parent
DEFAULT_MVR = CPP.parent.parent / "MultiViewRecon"
DEFAULT_DATA = CPP / "data" / "map-anything-benchmarking" / "eth3d"
DEFAULT_META = CPP / "data" / "map-anything-benchmarking" / "metadata"

MODELS = {
    "mapanything": {
        "ckpt": "models/pytorch/mapanything",
        "res": "518x336",
    },
    "pi3x": {
        "ckpt": "models/pytorch/pi3x",
        "res": "518x336",
    },
}


def load_mvr_modules(mvr: Path):
    """Import the shared sampler/metric code from the sibling checkout."""
    ma_src = mvr / "third_party" / "mapanything-src"
    for p in (
        mvr / "scripts",
        ma_src,
        mvr / "third_party" / "vggt-omega-src",
        ma_src / "benchmarking" / "dense_n_view",
        mvr / "third_party" / "pi3-src",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import bench_multiview_torch as bmt
    from mapanything.datasets.base.easy_dataset import ResizedDataset
    from mapanything.datasets.wai.eth3d import ETH3DWAI

    return bmt, ETH3DWAI, ResizedDataset


def make_loader(bmt, eth3d, resized, args, nv: int, scenes: list[str]):
    w, h = (int(x) for x in args.resolution.split("x"))
    base = eth3d(
        resolution=(w, h),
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
    ds = resized(args.sets_per_pair * len(scenes), base)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=2
    )
    loader.dataset.set_epoch(0)
    return loader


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


def prep_batch(batch_in):
    batch = list(batch_in)
    for view in batch:
        view["idx"] = view["idx"][2:]
    for view in batch:
        for k in list(view.keys()):
            if k not in IGNORE:
                view[k] = view[k].cuda(non_blocking=True)
    return batch


class MapAnythingPrior:
    """Official MapAnything forward: images-only / calibrated_sfm / all."""

    def __init__(self, ckpt: Path):
        from mapanything.models.mapanything.model import MapAnything

        self.model = MapAnything.from_pretrained(str(ckpt)).cuda().eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(
            1, 3, 1, 1
        )
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(
            1, 3, 1, 1
        )
        self._base_cfg = dict(self.model.geometric_input_config)

    def _set_task(self, mode: str) -> None:
        cfg = dict(self._base_cfg)
        if mode in ("intrinsics_prior", "all_priors"):
            # official calibrated_sfm / checkpoint-default multimodal config
            cfg.update(
                overall_prob=1.0,
                dropout_prob=0.0,
                ray_dirs_prob=1.0,
                depth_prob=1.0 if mode == "all_priors" else 0.0,
                cam_prob=1.0 if mode == "all_priors" else 0.0,
                sparse_depth_prob=0.0,
                depth_scale_norm_all_prob=0.0,
                pose_scale_norm_all_prob=0.0,
            )
        else:
            # configs/model/task/images_only.yaml
            cfg.update(
                overall_prob=0.0,
                dropout_prob=1.0,
                ray_dirs_prob=0.0,
                depth_prob=0.0,
                cam_prob=0.0,
                sparse_depth_prob=0.0,
                depth_scale_norm_all_prob=0.0,
                pose_scale_norm_all_prob=0.0,
            )
        self.model.geometric_input_config.clear()
        self.model.geometric_input_config.update(cfg)

    @torch.no_grad()
    def __call__(self, batch, mode: str):
        prior = mode != "images_only"
        self._set_task(mode)
        imgs = torch.stack([v["img"] for v in batch], dim=1).cuda()
        imgs = (imgs - self.mean) / self.std
        s = imgs.shape[1]
        views = []
        for v in range(s):
            d = {"img": imgs[:, v], "data_norm_type": ["dinov2"]}
            if prior:
                d["ray_directions_cam"] = batch[v]["ray_directions_cam"]
            if mode == "all_priors":
                for k in (
                    "depth_along_ray",
                    "camera_pose_quats",
                    "camera_pose_trans",
                    "is_metric_scale",
                ):
                    val = batch[v][k]
                    if isinstance(val, np.ndarray):
                        val = torch.from_numpy(val)
                    if not torch.is_tensor(val):
                        val = torch.tensor([val])
                    d[k] = val.cuda(non_blocking=True)
            views.append(d)
        res = self.model(views)
        keys = (
            "pts3d",
            "pts3d_cam",
            "ray_directions",
            "depth_along_ray",
            "cam_trans",
            "cam_quats",
            "conf",
            "metric_scaling_factor",
            "non_ambiguous_mask",
            "non_ambiguous_mask_logits",
        )
        return [{k: res[v][k] for k in keys} for v in range(s)]


class Pi3XPrior:
    """Official Pi3X forward for images_only / intrinsics_prior / all."""

    def __init__(self, ckpt: Path):
        from pi3.models.pi3x import Pi3X
        from vggt_omega.utils.rotation import mat_to_quat

        self.model = Pi3X.from_pretrained(str(ckpt)).cuda().eval()
        self._mat_to_quat = mat_to_quat

    @torch.no_grad()
    def __call__(self, batch, mode: str):
        imgs = torch.stack([v["img"] for v in batch], dim=1).cuda()
        kwargs = {}
        if mode in ("intrinsics_prior", "all_priors"):
            kwargs["intrinsics"] = torch.stack(
                [v["camera_intrinsics"] for v in batch], dim=1
            ).cuda()
        if mode == "all_priors":
            kwargs["depths"] = torch.stack(
                [v["depthmap"][..., 0] for v in batch], dim=1
            ).cuda()
            kwargs["poses"] = torch.stack(
                [v["camera_pose"] for v in batch], dim=1
            ).cuda()
        preds = self.model(imgs, **kwargs)
        ext = preds["camera_poses"]
        cam_trans = ext[..., :3, 3]
        cam_quats = self._mat_to_quat(ext[..., :3, :3])
        pts3d_cam = preds["local_points"]
        dal = torch.norm(pts3d_cam, dim=-1, keepdim=True)
        rays = preds["rays"]
        msf = preds["metric"].float().reshape(1).cuda()
        n_views = ext.shape[1]
        return [
            {
                "pts3d": preds["points"][:, v],
                "pts3d_cam": pts3d_cam[:, v],
                "ray_directions": rays[:, v],
                "depth_along_ray": dal[:, v],
                "cam_trans": cam_trans[:, v],
                "cam_quats": cam_quats[:, v],
                "conf": preds["conf"][:, v],
                "metric_scaling_factor": msf,
            }
            for v in range(n_views)
        ]


def run_arm(args, out: Path) -> None:
    bmt, eth3d, resized = load_mvr_modules(Path(args.mvr_root))
    torch.manual_seed(777)
    np.random.seed(777)
    count_root = Path(args.data_root)
    counts = bmt.scene_frame_counts(count_root)
    all_scenes = sorted(counts)
    views = [int(v) for v in args.views.split(",") if v]
    override = (
        args.mapanything_ckpt if args.arch == "mapanything" else args.pi3x_ckpt
    )
    ckpt = (
        Path(override)
        if override
        else Path(args.mvr_root) / MODELS[args.arch]["ckpt"]
    )
    model = (
        MapAnythingPrior(ckpt)
        if args.arch == "mapanything"
        else Pi3XPrior(ckpt)
    )
    prior = args.mode != "images_only"
    per_view = {}
    t_start = time.time()
    for nv in views:
        scenes = [s for s in all_scenes if counts[s] >= nv]
        loader = make_loader(bmt, eth3d, resized, args, nv, scenes)
        rows = []
        t0 = time.time()
        for it, raw in enumerate(loader):
            if args.max_sets and it >= args.max_sets:
                break
            batch = prep_batch(raw)
            preds = model(batch, args.mode)
            row = {"set": it, "scene": str(batch[0]["instance"][0])}
            row.update(bmt.metric_row(batch, preds, nv))
            rows.append(row)
            print(
                f"{args.arch} {args.mode} {nv}v set {it} ({row['scene']}): "
                f"AUC@5 {row['pose_auc_5']:.1f} "
                f"ATE {row['pose_ate_rmse']:.4f} "
                f"pm {row['pointmaps_abs_rel']:.4f} "
                f"d {row['depth_abs_rel']:.4f}",
                flush=True,
            )
            del preds
            torch.cuda.empty_cache()
        mean = {}
        for m in bmt.METRICS:
            vals = [
                r[m] for r in rows if r.get(m) is not None and np.isfinite(r[m])
            ]
            if vals:
                mean[m] = float(np.mean(vals))
        per_view[str(nv)] = {"sets": len(rows), "mean": mean, "rows": rows}
        print(
            f"{args.arch} {args.mode} {nv}v done in {time.time() - t0:.1f}s: "
            + json.dumps({k: round(v, 4) for k, v in mean.items()}),
            flush=True,
        )
    final = {}
    for m in bmt.METRICS:
        vals = [d["mean"][m] for d in per_view.values() if m in d["mean"]]
        if vals:
            final[m] = float(np.mean(vals))
    result = {
        "arch": args.arch,
        "arm": "torch_official",
        "mode": args.mode,
        "prior": (
            "GT rays + GT depth_along_ray + GT camera_pose_quats/trans + "
            "is_metric_scale=True (checkpoint-default multimodal config; "
            "official infer/forward path)"
            if args.mode == "all_priors" and args.arch == "mapanything"
            else "GT intrinsics=K + depths=depthmap (z-depth) + "
            "poses=camera_pose 4x4 (official Pi3X forward multimodal "
            "conditions)"
            if args.mode == "all_priors"
            else "gt_intrinsics -> ray_directions_cam "
            "(official calibrated_sfm task)"
            if prior and args.arch == "mapanything"
            else "gt_intrinsics -> intrinsics=K (official calibrated_sfm task)"
            if prior
            else "none (images only; official images_only task)"
        ),
        "ckpt": str(ckpt),
        "protocol": (
            "TDX-style ETH3D multi-view; seed 777; covisibility 0.025; "
            "1 set/scene/count (50 sets)"
        ),
        "resolution": args.resolution,
        "views": views,
        "sets_per_pair": args.sets_per_pair,
        "max_sets": args.max_sets,
        "final": final,
        "per_view": per_view,
        "kstop": None,
        "elapsed_s": time.time() - t_start,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(
        f"WROTE {out} final="
        + json.dumps({k: round(v, 5) for k, v in final.items()}),
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(MODELS), required=True)
    ap.add_argument(
        "--mode",
        choices=["images_only", "intrinsics_prior", "all_priors"],
        required=True,
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--mvr-root",
        default=str(DEFAULT_MVR),
        help="sibling MultiViewRecon checkout (sampler/metric code, "
        "third_party sources, PyTorch checkpoints)",
    )
    ap.add_argument("--data-root", default=str(DEFAULT_DATA))
    ap.add_argument("--metadata-dir", default=str(DEFAULT_META))
    ap.add_argument("--mapanything-ckpt", default=None)
    ap.add_argument("--pi3x-ckpt", default=None)
    ap.add_argument("--resolution", default=None)
    ap.add_argument("--views", default="2,4,8,16")
    ap.add_argument("--sets-per-pair", type=int, default=1)
    ap.add_argument("--max-sets", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "all_priors" and args.arch not in (
        "mapanything",
        "pi3x",
    ):
        raise SystemExit(
            "--mode all_priors is defined for mapanything and pi3x only"
        )
    if args.resolution is None:
        args.resolution = MODELS[args.arch]["res"]
    run_arm(args, Path(args.out))


if __name__ == "__main__":
    main()
