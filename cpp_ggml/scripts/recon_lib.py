#!/usr/bin/env python3
"""Self-contained WAI I/O, reconstruction metrics and comparison charts.

This module used to be imported from the sibling MultiViewRecon checkout
(`MultiViewRecon/scripts/eval_cpp_cli.py` and
`MultiViewRecon/scripts/compare_reconstruction_pi3x.py`), which made the
reconstruction comparison in this repository impossible to run without that
external repository. The functions below are vendored from those two files
(same maths, same thresholds, same plot layout) so that
`scripts/compare_reconstruction_loopmap.py` depends only on this repository,
`scripts/vendor/mapanything_min` and PyPI packages.

Everything here is deliberately free of any model code: it only reads WAI
scenes, scores depth / point clouds and draws the figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import PIL.Image

# ------------------------------------------------------------------ WAI I/O


def load_wai_scene(scene_root):
    """scene_meta.json + the pairwise covisibility matrix of one WAI scene."""
    scene_root = Path(scene_root)
    meta = json.loads((scene_root / "scene_meta.json").read_text())
    frames = meta["frames"]
    cov_path = (
        scene_root
        / "covisibility"
        / "v0"
        / f"pairwise_covisibility--{len(frames)}x{len(frames)}.npy"
    )
    cov = np.load(cov_path) if cov_path.exists() else np.eye(len(frames))
    return meta, cov


def top_covisibility_window(cov, n):
    """Deterministic window: the view with the highest total covisibility
    plus its (n-1) most covisible partners."""
    totals = cov.sum(axis=1)
    anchor = int(np.argmax(totals))
    scores = cov[anchor].copy()
    scores[anchor] = -1
    partners = np.argsort(-scores)[: n - 1]
    return [anchor] + list(partners)


def load_wai_view(scene_root, frame):
    """One WAI frame -> (uint8 HxWx3 image, float32 depth, K, c2w)."""
    scene_root = Path(scene_root)
    img = np.asarray(PIL.Image.open(scene_root / frame["image"]).convert("RGB"))
    depth = np.asarray(
        iio.imread(scene_root / frame["depth"]), dtype=np.float32
    )
    K = np.array(
        [
            [frame["fl_x"], 0, frame["cx"]],
            [0, frame["fl_y"], frame["cy"]],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )
    pose = np.array(frame["transform_matrix"], dtype=np.float32)  # c2w
    return img, depth, K, pose


def unproject_depth(depth, K):
    """z-depth + pinhole intrinsics -> camera-frame point map (HxWx3)."""
    H, W = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    yy, xx = np.mgrid[0:H, 0:W]
    return np.stack(
        [(xx - cx) / fx * depth, (yy - cy) / fy * depth, depth], axis=-1
    )


# --------------------------------------------------------------- metrics


def depth_metrics(gt, pred, mask):
    """Standard monocular depth metrics on the valid mask."""
    m = mask & (gt > 1e-3)
    if m.sum() == 0:
        return {
            k: np.nan
            for k in ("AbsRel", "SqRel", "RMSE", "RMSE-log", "d1", "d2", "d3")
        }
    g, p = gt[m], pred[m]
    thresh = np.maximum(g / p, p / g)
    return {
        "AbsRel": float(np.mean(np.abs(p - g) / g)),
        "SqRel": float(np.mean((p - g) ** 2 / g)),
        "RMSE": float(np.sqrt(np.mean((p - g) ** 2))),
        "RMSE-log": float(np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2))),
        "d1": float(np.mean(thresh < 1.25)),
        "d2": float(np.mean(thresh < 1.25**2)),
        "d3": float(np.mean(thresh < 1.25**3)),
    }


def cloud_metrics(gt_pts, pred_pts, mask, fscore_thresh=0.05):
    """Camera-frame Chamfer family (accuracy / completeness / chamfer /
    fscore). One shared implementation feeds every runtime, which is what
    makes the columns comparable."""
    try:
        from scipy.spatial import cKDTree
    except ImportError:  # pragma: no cover - scipy is a hard dep in practice
        return {
            k: np.nan for k in ("chamfer", "accuracy", "completeness", "fscore")
        }
    g = gt_pts.reshape(-1, 3)[mask.reshape(-1)]
    p = pred_pts.reshape(-1, 3)
    if len(g) == 0 or len(p) == 0:
        return {
            k: np.nan for k in ("chamfer", "accuracy", "completeness", "fscore")
        }
    rng = np.random.default_rng(0)
    gs = g[rng.choice(len(g), min(len(g), 65536), False)]
    ps = p[rng.choice(len(p), min(len(p), 65536), False)]
    d_gp, _ = cKDTree(ps).query(gs, k=1)
    d_pg, _ = cKDTree(gs).query(ps, k=1)
    acc, comp = float(np.mean(d_gp)), float(np.mean(d_pg))
    return {
        "accuracy": acc,
        "completeness": comp,
        "chamfer": 0.5 * (acc + comp),
        "fscore": float(
            np.mean(d_gp < fscore_thresh) * 0.5
            + np.mean(d_pg < fscore_thresh) * 0.5
        ),
    }


# ---------------------------------------------------------------- charts


def chart_depth(imgs, gt, preds, valids, out):
    """Input / GT depth / per-runtime depth + |err| panels."""
    import matplotlib.pyplot as plt

    names = list(preds.keys())
    S = len(imgs)
    fig, axes = plt.subplots(
        1 + len(names),
        2 * S,
        figsize=(3.2 * 2 * S, 2.5 * (1 + len(names))),
        squeeze=False,
    )
    vmin, vmax = np.percentile(gt[0][valids[0]], [2, 98])
    for j in range(S):
        axes[0][j].imshow(imgs[j] / 255.0)
        axes[0][j].set_title(f"input v{j}", fontsize=10)
        axes[0][j].axis("off")
        ax = axes[0][S + j]
        im = ax.imshow(
            np.where(valids[j], gt[j], np.nan),
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(f"GT depth v{j}", fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
    for r, name in enumerate(names, start=1):
        d = preds[name]
        for j in range(S):
            ax = axes[r][j]
            ax.imshow(d[j], cmap="magma", vmin=vmin, vmax=vmax)
            ax.set_title(f"{name} depth v{j}", fontsize=10)
            ax.axis("off")
            err = np.abs(d[j] - gt[j]) / np.maximum(gt[j], 1e-6)
            ax = axes[r][S + j]
            im = ax.imshow(
                np.where(valids[j], np.clip(err, 0, 0.25), np.nan),
                cmap="turbo",
                vmin=0,
                vmax=0.25,
            )
            ax.set_title(f"{name} |err| v{j}", fontsize=10)
            ax.axis("off")
            if r == 1:
                fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def _cloud_panel(ax, pts, rgb, lims, title):
    lo, hi = lims
    ax.scatter(pts[:, 0], pts[:, 1], s=0.9, linewidths=0, c=np.clip(rgb, 0, 1))
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)


def chart_cloud(clouds, title_sub, out):
    """clouds: {name: [(pts, rgb), ...]} — front view (x,y) and top view
    (x,z) per runtime, in the view-0 frame."""
    import matplotlib.pyplot as plt

    names = list(clouds.keys())
    allpts = np.concatenate([p for n in names for p, _ in clouds[n]])
    zmax = np.percentile(allpts[:, 2], 98)
    lo = np.percentile(allpts[:, :2], 1, axis=0) - 1.0
    hi = np.percentile(allpts[:, :2], 99, axis=0) + 1.0
    lims = (lo, hi)
    fig, axes = plt.subplots(
        2, len(names), figsize=(3.4 * len(names), 7.6), squeeze=False
    )
    for k, name in enumerate(names):
        for s, (pts, rgb) in enumerate(clouds[name]):
            keep = pts[:, 2] <= zmax
            _cloud_panel(
                axes[0][k],
                pts[keep][:, [0, 1]],
                rgb[keep],
                lims,
                name if s == 0 else "",
            )
            ax = axes[1][k]
            ax.scatter(
                pts[keep][:, 0],
                pts[keep][:, 2],
                s=0.9,
                linewidths=0,
                c=np.clip(rgb[keep], 0, 1),
            )
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(0, zmax)
            ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.axis("off")
            if s == 0:
                ax.set_title(f"{name}\ntop view (x, z↓)", fontsize=10)
    fig.suptitle(
        f"reconstruction — view0-frame colored point clouds ({title_sub})",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def chart_metrics(official, out, title=None):
    """official: {metric: {src: value}} from an official-protocol md table."""
    import matplotlib.pyplot as plt

    groups = [
        ("AbsRel (log)", ["z_depth_abs_rel", "pointmaps_abs_rel"], "log"),
        (
            "inlier@1.03 (x100)",
            ["z_depth_inlier_thres_103", "pointmaps_inlier_thres_103"],
            "linear",
        ),
        ("Pose AUC@5 / ATE", ["pose_auc_5", "pose_ate_rmse"], "log"),
        ("ray dir err (deg)", ["ray_dirs_err_deg"], "log"),
    ]
    srcs = list(dict.fromkeys(s for m in official.values() for s in m))
    colors = {"torch": "#1f77b4", "cpp": "#ff7f0e"}
    fig, axes = plt.subplots(1, len(groups), figsize=(4.4 * len(groups), 4.4))
    for ax, (gtitle, keys, yscale) in zip(axes, groups, strict=True):
        x = 0.0
        for ki, key in enumerate(keys):
            width = 0.8 / max(len(srcs), 1)
            for si, src in enumerate(srcs):
                v = official.get(key, {}).get(src)
                if v is None:
                    continue
                ax.bar(
                    x + si * width,
                    max(v, 1e-6),
                    width,
                    label=src if ki == 0 else None,
                    color=colors.get(src, "#777"),
                )
                ax.annotate(
                    f"{v:.4g}",
                    (x + si * width, max(v, 1e-6)),
                    textcoords="offset points",
                    xytext=(0, 3),
                    ha="center",
                    fontsize=6,
                    rotation=90,
                )
            x += 1.0
        ax.set_xticks([])
        ax.set_title(gtitle, fontsize=10)
        ax.set_yscale(yscale)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        title or "official ETH3D dense-n-view protocol: torch vs cpp",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
