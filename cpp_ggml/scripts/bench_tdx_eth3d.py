#!/usr/bin/env python3
"""TDX-style ETH3D multi-view benchmark: C++ gguf vs official torch vs COLMAP.

Why this exists
---------------
`bench_official_eth3d.py` measures a single 2-view configuration, which is
not the protocol the LoopMap paper reports ETH3D under. The paper's TDX
benchmark (arXiv:2612.10865, Tab. 15 / Tab. 34) uses

    ETH3D: 13 scenes, unordered profile, dense GT, max 32 views,
           924 image sets of 2-32 views

and its view-count rule (Appendix L) is "a profile uses every count at which
at least a third of the dataset's benchmark scenes have enough frames", over
the counts 2, 4, 8, 16, 24, 32, 48, 64, 96, 128. The ETH3D WAI scenes here
have 14-76 frames, so the counts that qualify are exactly 2, 4, 8, 16, 24, 32
— which is where the paper's "Max. NN = 32" for ETH3D comes from. Those counts
over the qualifying scenes give 13+13+13+11+10+6 = 66 (scene, count) pairs,
and 66 x 14 = 924 image sets, i.e. 14 sets per pair reproduces the paper's
image-set count exactly.

WHAT IS NOT REPRODUCED: the paper's "View selection" subsection is empty in
the published HTML, so the exact sampler is unknown. This script uses the
official MapAnything `ETH3DWAI` random-walk covisibility sampler with the
official test hyper-parameters (seed 777, covisibility_thres 0.025,
512x336, transform='imgnorm'). The composition matches the paper; the
individual image sets may not.

Arms
----
  torch   the official `LoopMap.forward` (bf16 autocast, default stopping)
  cpp     the cpp_ggml CLI on the identical frames
  colmap  COLMAP (pycolmap) on the identical images — poses only, since a
          sparse SfM pipeline predicts no dense depth / point map (the paper
          leaves those cells empty for COLMAP as well)

Aggregation follows the paper: per view count the sets are averaged, then
the view counts are averaged with equal weight (ETH3D has a single profile).

Usage:
  python3 scripts/fetch_eth3d_wai.py           # once
  python3 scripts/bench_tdx_eth3d.py --arms torch,cpp,colmap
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
REPO = CPP.parent
# Vendored under `scripts/vendor/mapanything_min` (verbatim from
# facebookresearch/map-anything @ 3d10cf7, Apache-2.0); no submodule.

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CPP / "scripts" / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_official_eth3d import (  # noqa: E402
    LoopMapTorchWrapper,
    cpp_predictions,
    mat_to_quat,
)
from mapanything_min.benchmark_metrics import (  # noqa: E402
    get_all_info_for_metric_computation,
)
from mapanything_min.easy_dataset import ResizedDataset  # noqa: E402
from mapanything_min.eth3d import ETH3DWAI  # noqa: E402
from mapanything_min.geometry import (  # noqa: E402
    geotrf,
    inv,
    normalize_multiple_pointclouds,
    quaternion_to_rotation_matrix,
)
from mapanything_min.metrics import (  # noqa: E402
    calculate_auc_np,
    evaluate_ate,
    l2_distance_of_unit_ray_directions_to_angular_error,
    m_rel_ae,
    se3_to_relative_pose_error,
    thresh_inliers,
)

# The paper's ETH3D columns (Tab. 1 layout reused by Tab. 34).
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
]

# Published ETH3D rows (arXiv:2612.10865, Tab. 34). Shown next to ours so the
# reader can see how far the two protocols are apart; they are NOT the same
# benchmark and must not be read as a reproduction check.
PAPER_ETH3D = {
    "COLMAP": [17.3, 47.5, 80.0, 2.74, 5.23, None, None, None, None],
    "COLMAP (full res.)": [
        21.4,
        53.4,
        82.8,
        2.64,
        4.97,
        None,
        None,
        None,
        None,
    ],
    "GLOMAP": [22.1, 57.1, 86.3, 1.35, 2.71, None, None, None, None],
    "VGGT-Omega": [24.7, 82.0, 97.0, 0.35, 0.49, 1.3, 94.0, 1.7, 91.6],
    "LoopMap (adaptive)": [63.5, 91.5, 98.5, 0.15, 0.17, 1.0, 94.4, 1.2, 93.9],
}

VIEW_COUNTS = (2, 4, 8, 16, 24, 32)
SETS_PER_PAIR = 14


# --------------------------------------------------------------- dataset


def scene_frame_counts(data_root: Path, scenes) -> dict[str, int]:
    out = {}
    for s in scenes:
        meta = json.loads((data_root / s / "scene_meta.json").read_text())
        out[s] = len(meta["frames"])
    return out


def make_dataset(args, num_views: int, scenes):
    res = tuple(int(x) for x in args.resolution.split("x"))
    base = ETH3DWAI(
        resolution=res,
        principal_point_centered=False,
        seed=777,
        transform="imgnorm",
        data_norm_type="identity",
        ROOT=str(args.data_root),
        dataset_metadata_dir=str(args.metadata_dir),
        variable_num_views=False,
        num_views=num_views,
        covisibility_thres=0.025,
    )
    # Restrict to the scenes that actually have this many frames: the
    # official sampler would otherwise repeat views with replacement, which
    # is a different (degenerate) benchmark.
    base.scenes = list(scenes)
    base.num_of_scenes = len(base.scenes)
    return ResizedDataset(args.sets_per_pair * len(scenes), base)


# ---------------------------------------------------------------- COLMAP


def _camera_K(cam):
    """pycolmap camera -> 3x3 pinhole K (ignoring distortion)."""
    p = list(cam.params)
    m = str(cam.model)
    if m in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        f, cx, cy = p[0], p[1], p[2]
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
    if m in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    raise ValueError(f"unsupported COLMAP camera model {m}")


def _scene_image_map(data_root: Path, scene: str) -> dict[str, str]:
    meta = json.loads((data_root / scene / "scene_meta.json").read_text())
    return {f["frame_name"]: f["image"] for f in meta["frames"]}


def colmap_predictions(
    views,
    data_root: Path,
    workdir: Path,
    max_image_size: int,
    min_model_size: int,
):
    """Run COLMAP on the ORIGINAL full-resolution images. (preds | None, info)

    Three deliberate choices, all recorded in the output:

    * COLMAP runs on the original images, not on the 512x336 benchmark crop.
      At 512x336 the incremental mapper cannot find an initial pair on these
      scenes at all ("Failed to create any sparse model"), which is why the
      paper carries a separate "COLMAP (full res.)" row next to the default
      one. Feeding COLMAP the benchmark crop would have produced an
      all-zero baseline, which would flatter LoopMap.
    * `min_model_size` is lowered from COLMAP's default of 10. That default
      makes COLMAP discard EVERY reconstruction with fewer than 10 registered
      images, so on the 2/4/8-view image sets of this protocol it would score
      0.0 by construction rather than because it failed. This is the one
      COLMAP default that has to change for the baseline to exist at all.
    * Only the pose cells are filled. A sparse SfM pipeline predicts no dense
      depth / point map (the paper leaves those cells empty for COLMAP too),
      and the ray-direction error would have to compare COLMAP's full-res
      intrinsics against the benchmark crop's, which is not the same camera.
    """
    import pycolmap

    def _one(x):
        # the DataLoader collates the python strings into length-1 lists
        return x[0] if isinstance(x, (list, tuple)) else x

    scene = _one(views[0]["label"])
    img_map = _scene_image_map(data_root, scene)
    img_dir = workdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for i, v in enumerate(views):
        frame_name = Path(str(_one(v["instance"]))).name
        src = data_root / scene / img_map[frame_name]
        name = f"{i:04d}{src.suffix}"
        (img_dir / name).symlink_to(src.resolve())
        names.append(name)
    S = len(names)

    opts = pycolmap.FeatureExtractionOptions()
    opts.max_image_size = max_image_size
    db = workdir / "database.db"
    sparse = workdir / "sparse"
    pycolmap.extract_features(
        database_path=str(db),
        image_path=str(img_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
        extraction_options=opts,
    )
    pycolmap.match_exhaustive(database_path=str(db))
    map_opts = pycolmap.IncrementalPipelineOptions()
    map_opts.min_model_size = min_model_size
    recs = pycolmap.incremental_mapping(
        database_path=str(db),
        image_path=str(img_dir),
        output_path=str(sparse),
        options=map_opts,
    )
    if not recs:
        return None, {"registered": 0, "points": 0}

    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    by_name = {im.name: im for im in rec.images.values() if im.has_pose}
    reg_mask = [n in by_name for n in names]
    registered = sum(reg_mask)
    info = {
        "registered": registered,
        "total": S,
        "points": int(rec.num_points3D()),
    }
    if registered < 2:
        return None, info

    # camera-to-world from COLMAP's world-to-camera
    c2w = []
    for n in names:
        if n not in by_name:
            c2w.append(None)
            continue
        im = by_name[n]
        rig = im.cam_from_world
        if callable(rig):
            rig = rig()  # pycolmap 4 exposes it as a method
        R = np.asarray(rig.rotation.matrix(), dtype=np.float64)
        t = np.asarray(rig.translation, dtype=np.float64)
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R.T
        M[:3, 3] = -R.T @ t
        c2w.append(M)

    # Scale normalisation for ATE (the official ATE is Horn WITHOUT scale,
    # so both sides must be brought to a comparable scale first). The dense
    # arms use the mean distance of their dense points from view 0's camera;
    # COLMAP's analogue is the mean distance of its sparse points.
    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    if len(pts) == 0:
        return None, info
    anchor = c2w[reg_mask.index(True)]
    dis = np.linalg.norm(pts - anchor[:3, 3], axis=1).mean()

    preds = []
    for i in range(S):
        if c2w[i] is None:
            preds.append({"cam_trans": None, "cam_quats": None})
            continue
        M = torch.from_numpy(c2w[i]).float().unsqueeze(0).cuda()
        preds.append(
            {
                "cam_trans": M[..., :3, 3] / float(dis),
                "cam_quats": mat_to_quat(M[..., :3, :3]),
            }
        )
    return preds, info


# --------------------------------------------------------------- metrics


def pose_only_metrics(batch, preds, n_views):
    """Pose metrics for an arm with no dense geometry (COLMAP).

    The official ATE is Horn WITHOUT scale, so both sides have to be brought
    to a comparable scale first. The dense arms use the mean distance of
    their own points from view 0's camera (`norm_mode="avg_dis"`); COLMAP's
    analogue is the mean distance of its SPARSE points from that camera,
    which `colmap_predictions` already applied to `cam_trans`. The GT side
    uses the official `normalize_multiple_pointclouds` on the GT points, so
    both sides follow the same rule.

    Unregistered views: the paper scores "a sample on which a method returns
    no prediction" with the worst value of each metric, and defers partial
    registrations to "the unregistered-view rule of Appendix K", which is
    not published. Approximation used here: every PAIR that involves an
    unregistered view gets the worst possible error (180 deg), so a partial
    reconstruction is penalised in proportion to how much it missed, and ATE
    is computed over the registered views only.

    `ray_dirs_err_deg` is deliberately NOT computed here: COLMAP runs on the
    original images, so its intrinsics describe a different camera than the
    512x336 benchmark crop the GT ray directions come from.
    """
    gt_in_cam0 = [
        geotrf(inv(batch[0]["camera_pose"]), batch[v]["pts3d"])
        for v in range(n_views)
    ]
    gt_norm = normalize_multiple_pointclouds(
        gt_in_cam0,
        [batch[v]["valid_mask"] for v in range(n_views)],
        "avg_dis",
        ret_factor=True,
    )[-1]

    reg = [preds[v]["cam_trans"] is not None for v in range(n_views)]
    gt_poses, pr_poses = [], []
    for v in range(n_views):
        g = batch[v]["camera_pose"][0].double().clone()
        g[:3, 3] = g[:3, 3] / gt_norm[0, 0, 0].double()
        gt_poses.append(g)
        if not reg[v]:
            pr_poses.append(None)
            continue
        M = torch.eye(
            4, dtype=torch.float64, device=preds[v]["cam_trans"].device
        )
        M[:3, :3] = quaternion_to_rotation_matrix(
            preds[v]["cam_quats"].double()
        )[0]
        M[:3, 3] = preds[v]["cam_trans"][0].double()
        pr_poses.append(M)

    # registered views only for ATE (an unregistered view has no pose)
    idx = [v for v in range(n_views) if reg[v]]
    g0 = torch.linalg.inv(gt_poses[idx[0]])
    p0 = torch.linalg.inv(pr_poses[idx[0]])
    gt_s = torch.stack([g0 @ gt_poses[v] for v in idx])
    pr_s = torch.stack([p0 @ pr_poses[v] for v in idx])
    ate = float(evaluate_ate(gt_traj=list(gt_s), est_traj=list(pr_s)))

    # all pairs, but an unregistered view makes its pairs worst. The global
    # reference frame cancels in the pairwise relative poses, so both stacks
    # only need the same anchor.
    anchor_gt = torch.linalg.inv(gt_poses[idx[0]])
    anchor_pr = torch.linalg.inv(pr_poses[idx[0]])
    gt_full = torch.stack([anchor_gt @ gt_poses[v] for v in range(n_views)])
    pr_full = torch.stack(
        [
            anchor_pr @ pr_poses[v]
            if reg[v]
            else torch.eye(4, dtype=torch.float64, device=gt_full.device)
            for v in range(n_views)
        ]
    )
    rr, tt = se3_to_relative_pose_error(pr_full, gt_full, n_views)
    rr = rr.cpu().numpy()
    tt = tt.cpu().numpy()
    combos = torch.combinations(
        torch.arange(n_views), 2, with_replacement=False
    ).numpy()
    bad = np.array(
        [(not reg[i]) or (not reg[j]) for i, j in combos], dtype=bool
    )
    rr[bad] = 180.0
    tt[bad] = 180.0
    return {
        "pose_ate_rmse": ate,
        "pose_auc_1": float(calculate_auc_np(rr, tt, max_threshold=1)[0] * 100),
        "pose_auc_5": float(calculate_auc_np(rr, tt, max_threshold=5)[0] * 100),
        "pose_auc_30": float(
            calculate_auc_np(rr, tt, max_threshold=30)[0] * 100
        ),
    }


def _dense_metrics_impl(batch, preds, n_views):
    """The official metric path (shared with bench_official_eth3d.py)."""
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
    rr = rr.cpu().numpy()
    tt = tt.cpu().numpy()
    out = {k: float(np.mean(v)) for k, v in vals.items()}
    out["pose_ate_rmse"] = ate
    out["pose_auc_1"] = float(
        calculate_auc_np(rr, tt, max_threshold=1)[0] * 100
    )
    out["pose_auc_5"] = float(
        calculate_auc_np(rr, tt, max_threshold=5)[0] * 100
    )
    out["pose_auc_30"] = float(
        calculate_auc_np(rr, tt, max_threshold=30)[0] * 100
    )
    return out


def dense_metrics(batch, preds, n_views):
    """Metric path with TF32 off (metric bmm must be exact FP32)."""
    prev_m = torch.backends.cuda.matmul.allow_tf32
    prev_c = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        return _dense_metrics_impl(batch, preds, n_views)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_m
        torch.backends.cudnn.allow_tf32 = prev_c


WORST = {
    "pose_auc_1": 0.0,
    "pose_auc_5": 0.0,
    "pose_auc_30": 0.0,
    # ATE has no finite "worst value", so a sample with no prediction is
    # excluded from the ATE mean and counted in the failure column instead.
    "pose_ate_rmse": None,
    "ray_dirs_err_deg": 180.0,
    "depth_abs_rel": float("inf"),
    "depth_inlier_thres_103": 0.0,
    "pointmaps_abs_rel": float("inf"),
    "pointmaps_inlier_thres_103": 0.0,
}


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-root",
        default=str(CPP / "data" / "map-anything-benchmarking" / "eth3d"),
    )
    ap.add_argument(
        "--metadata-dir",
        default=str(CPP / "data" / "map-anything-benchmarking" / "metadata"),
    )
    ap.add_argument("--cli", default=str(CPP / "build-cuda/bin/loopmap-cli"))
    ap.add_argument("--gguf", default=str(CPP / "models/gguf/loopmap-f16.gguf"))
    ap.add_argument(
        "--ckpt", default=str(CPP / "models/pytorch/loopmap/model.safetensors")
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resolution", default="512x336")
    ap.add_argument("--views", default=",".join(str(v) for v in VIEW_COUNTS))
    ap.add_argument("--sets-per-pair", type=int, default=SETS_PER_PAIR)
    ap.add_argument(
        "--max-sets", type=int, default=0, help="0 = all (pilot knob)"
    )
    ap.add_argument("--arms", default="torch,cpp,colmap")
    ap.add_argument(
        "--colmap-max-image-size",
        type=int,
        default=3200,
        help="COLMAP SIFT max_image_size (its own default); lower it to "
        "trade baseline quality for runtime",
    )
    ap.add_argument(
        "--colmap-min-model-size",
        type=int,
        default=2,
        help="COLMAP's default is 10, which discards every reconstruction "
        "with fewer than 10 images and would score 0.0 by construction on "
        "the 2/4/8-view image sets of this protocol",
    )
    ap.add_argument(
        "--cpp-fast",
        action="store_true",
        help="C++ arm runs --no-f32-accuracy (the speed profile)",
    )
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument(
        "--me-views",
        default="24,32",
        help="view counts where BOTH arms run the chunked memory-efficient "
        "schedule. The plain cpp schedule needs 17.4 GB at 24 views and "
        "30.6 GB at 32 views (measured), which does not fit a 24 GB card, so "
        "those counts have no plain cpp arm at all; running torch plain there "
        "would compare two different schedules. 16 views still fits plain.",
    )
    ap.add_argument(
        "--out",
        default=str(CPP / "benchmarks/results/bench_tdx_eth3d.md"),
    )
    args = ap.parse_args()

    torch.manual_seed(777)
    np.random.seed(777)

    # Upstream `mapanything.datasets` flipped TF32 on at import time (a
    # module-level side effect of `mapanything.models.mapanything.model`), and
    # every landed ETH3D number under benchmarks/results was produced
    # with it on. The vendored package deliberately carries no global side
    # effects, so the benchmark states the precision policy itself; without
    # this the torch arm silently drops to `highest` and pose_auc_5 moves by
    # ~3 points while the continuous metrics barely change.
    torch.backends.cuda.matmul.allow_tf32 = True
    arms = [a for a in args.arms.split(",") if a]
    view_counts = [int(v) for v in args.views.split(",") if v]

    data_root = Path(args.data_root)
    all_scenes = sorted(p.name for p in data_root.iterdir() if p.is_dir())
    counts = scene_frame_counts(data_root, all_scenes)
    print(
        f"{len(all_scenes)} scenes, frames {min(counts.values())}"
        f"-{max(counts.values())}"
    )

    torch_model = (
        LoopMapTorchWrapper(args.ckpt, False, args.max_steps)
        if "torch" in arms
        else None
    )
    me_views = {int(v) for v in args.me_views.split(",") if v}

    per_view: dict[int, dict[str, list[dict]]] = {}
    meta: dict[str, dict] = {"views": {}}

    for nv in view_counts:
        # Both arms switch schedule together: within one view count the two
        # arms must run the same arithmetic, or the comparison is between
        # schedules rather than between implementations.
        use_me = nv in me_views
        args.cpp_memory_efficient = use_me
        if torch_model is not None:
            from loopmap.models.memory_efficient_inference import (
                MemoryEfficientInference,
            )

            torch_model.model.memory_efficient_inference = (
                MemoryEfficientInference() if use_me else None
            )
        scenes = [s for s in all_scenes if counts[s] >= nv]
        n_pairs = len(scenes)
        if n_pairs * 3 < len(all_scenes):
            print(f"  {nv} views: only {n_pairs} scenes qualify, skipping")
            continue
        ds = make_dataset(args, nv, scenes)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=1, shuffle=False, num_workers=2
        )
        loader.dataset.set_epoch(0)
        total = (
            len(loader)
            if not args.max_sets
            else min(len(loader), args.max_sets)
        )
        print(
            f"  {nv} views: {n_pairs} scenes x {args.sets_per_pair} sets "
            f"= {len(loader)} sets (running {total})",
            flush=True,
        )

        acc = {a: [] for a in arms}
        n_fail = {a: 0 for a in arms}
        t0 = time.time()
        for it, batch in enumerate(loader):
            if it >= total:
                break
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

            # The cpp arm runs FIRST. It is a separate process, so it exits
            # and hands every byte back to the driver before torch allocates
            # anything for this set. Running it second let the torch arm's
            # activations plus the caching allocator's reserved blocks push
            # the CLI's gallocr reserve over the card: measured 2026-12-14 as
            # a cudaMalloc OOM at 32 views even with del + empty_cache().
            if "cpp" in arms:
                try:
                    # cpp_predictions also returns the per-set stopping
                    # decision; the TDX table does not use it.
                    preds, _cpp_stop = cpp_predictions(batch, args)
                    acc["cpp"].append(dense_metrics(batch, preds, n_views))
                except Exception as exc:  # noqa: BLE001
                    print(f"    cpp FAILED on set {it}: {exc}", flush=True)
                    # A resource failure is not an accuracy result. Appending
                    # WORST here is exactly what made an OOM read as a 0.0
                    # score. The sample is dropped from this arm's mean and
                    # counted in the failures table instead, so the two arms'
                    # denominators stay visible.
                    n_fail["cpp"] += 1
            if torch_model is not None:
                with torch.no_grad():
                    preds = torch_model(batch)
                acc["torch"].append(dense_metrics(batch, preds, n_views))
                del preds
                torch.cuda.empty_cache()
            if "colmap" in arms:
                with tempfile.TemporaryDirectory() as td:
                    preds, info = colmap_predictions(
                        batch,
                        data_root,
                        Path(td),
                        args.colmap_max_image_size,
                        args.colmap_min_model_size,
                    )
                if preds is None:
                    acc["colmap"].append(dict(WORST))
                    n_fail["colmap"] += 1
                else:
                    m = pose_only_metrics(batch, preds, n_views)
                    for k in (
                        "ray_dirs_err_deg",
                        "depth_abs_rel",
                        "depth_inlier_thres_103",
                        "pointmaps_abs_rel",
                        "pointmaps_inlier_thres_103",
                    ):
                        m[k] = None
                    acc["colmap"].append(m)
            if (it + 1) % 10 == 0:
                el = time.time() - t0
                print(
                    f"    {it + 1}/{total} sets ({el / (it + 1):.1f} s/set)",
                    flush=True,
                )

        per_view[nv] = acc
        meta["views"][str(nv)] = {
            "scenes": scenes,
            "sets": total,
            "failures": n_fail,
        }
        print(
            f"  {nv} views done in {time.time() - t0:.0f}s, failures {n_fail}",
            flush=True,
        )

    # paper aggregation: average the sets inside a view count, then average
    # the view counts with equal weight
    final: dict[str, dict[str, float]] = {}
    for arm in arms:
        per_metric: dict[str, list[float]] = {}
        for acc in per_view.values():
            rows = acc[arm]
            if not rows:
                continue
            for m in METRICS:
                vals = [r[m] for r in rows if r.get(m) is not None]
                if not vals:
                    continue
                finite = [v for v in vals if np.isfinite(v)]
                per_metric.setdefault(m, []).append(
                    float(np.mean(finite)) if finite else None
                )
        final[arm] = {
            m: float(np.mean([x for x in v if x is not None]))
            for m, v in per_metric.items()
            if any(x is not None for x in v)
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# LoopMap — TDX-style ETH3D multi-view benchmark",
        "",
        f"view counts {view_counts}, {args.sets_per_pair} sets per "
        "(scene, count) pair, 512x336, seed 777, official MapAnything "
        "random-walk covisibility sampling.",
        "",
        "Aggregation follows the paper: sets are averaged inside a view "
        "count, then the view counts are averaged with equal weight.",
        "",
        "| metric | " + " | ".join(arms) + " |",
        "|" + "---|" * (len(arms) + 1),
    ]
    for m in METRICS:
        cells = []
        for a in arms:
            v = final.get(a, {}).get(m)
            cells.append("–" if v is None else f"{v:.4f}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Published ETH3D rows (arXiv:2612.10865, Tab. 34) — NOT the same "
        "protocol",
        "",
        "The paper's ETH3D rows use 924 image sets of 2-32 views; the "
        "composition is reproduced here (66 scene x count pairs x 14 sets = "
        "924) but the paper's view-selection algorithm is not published, so "
        "the individual image sets may differ. Read these as context, not "
        "as a reproduction target.",
        "",
        "| method | " + " | ".join(METRICS) + " |",
        "|" + "---|" * (len(METRICS) + 1),
    ]
    for name, row in PAPER_ETH3D.items():
        cells = ["–" if v is None else f"{v}" for v in row]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Per view count",
        "",
    ]
    used_me = sorted(me_views & set(per_view))
    if used_me:
        lines += [
            f"View counts {used_me} run the chunked memory-efficient schedule "
            "on BOTH arms (marked `arm*`): the plain cpp schedule needs "
            "17.4 GB at 24 views and 30.6 GB at 32 views, which does not fit "
            "a 24 GB card, so those counts have no plain cpp arm. torch runs "
            "the same schedule there, otherwise the comparison would be "
            "between schedules rather than between implementations. The cpp "
            "memory-efficient path does not use the fused qkv GEMM (it "
            "computes only the q or the k/v it needs per phase), so it is not "
            "bit-identical to the plain path; the difference is f32 "
            "summation-order scale under the parity profile and larger under "
            "the fp16-accumulating fast profile.",
            "",
        ]
    lines += [
        "| views | scenes | sets | arm | scored | "
        + " | ".join(METRICS)
        + " |",
        "|" + "---|" * (len(METRICS) + 5),
    ]
    for nv, acc in per_view.items():
        info = meta["views"][str(nv)]
        for arm in arms:
            rows = acc[arm]
            cells = []
            for m in METRICS:
                vals = [r[m] for r in rows if r.get(m) is not None]
                cells.append("–" if not vals else f"{float(np.mean(vals)):.4f}")
            tag = arm + ("*" if nv in me_views else "")
            lines.append(
                f"| {nv} | {len(info['scenes'])} | {info['sets']} | {tag} | "
                f"{len(rows)} | " + " | ".join(cells) + " |"
            )
    failed = {
        nv: {a: c for a, c in info["failures"].items() if c}
        for nv, info in meta["views"].items()
        if any(info["failures"].values())
    }
    if failed:
        lines += [
            "",
            "## Failures",
            "",
            "A sample that failed for a RESOURCE reason (CLI non-zero exit, "
            "e.g. `cudaMalloc` OOM during the graph reserve) is NOT scored as "
            "the worst possible accuracy. It is dropped from that arm's mean "
            "and counted here, which is why `scored` can be smaller than "
            "`sets`.",
            "",
            "| views | arm | failures |",
            "|---|---|---|",
        ]
        for nv, d in failed.items():
            for a, c in d.items():
                lines.append(f"| {nv} | {a} | {c} |")
    out.write_text("\n".join(lines) + "\n")
    (out.parent / (out.stem + ".json")).write_text(
        json.dumps({"final": final, "meta": meta}, indent=2) + "\n"
    )
    print(f"wrote {out}")
    for arm in arms:
        print(arm, {k: round(v, 4) for k, v in final.get(arm, {}).items()})


if __name__ == "__main__":
    main()
