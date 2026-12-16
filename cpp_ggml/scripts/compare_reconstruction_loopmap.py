#!/usr/bin/env python3
"""LoopMap end-to-end reconstruction comparison on REAL ETH3D data.

The official LoopMap torch loop on one side and the cpp_ggml CLI on the other,
scored with the vendored WAI I/O + depth/cloud metrics in `recon_lib.py` (the
functions used to be imported from a sibling MultiViewRecon checkout, which
made this script unrunnable without that repository).

LoopMap contract: `pose_enc` (S,9) = t(3) | quat xyzw (4) | FoV (2), and a
z-depth map per view. The C++ CLI writes `.depth.bin` plus `.c2w.bin`
(camera-to-world RELATIVE TO VIEW 0, OpenCV axes); the torch side is decoded
with `loopmap.utils.camera` and made relative to view 0 the same way.

Usage (a CUDA-torch env):
  python3 scripts/fetch_eth3d_wai.py          # once, fetches the data
  python3 scripts/compare_reconstruction_loopmap.py \
      --scene courtyard --window 5,0
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402

CPP = Path(__file__).resolve().parent.parent
REPO = CPP.parent
DEFAULT_DATA_ROOT = CPP / "data" / "map-anything-benchmarking" / "eth3d"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CPP / "scripts" / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mapanything_min.cropping import crop_resize_if_necessary  # noqa: E402
from recon_lib import (  # noqa: E402
    chart_cloud,
    chart_depth,
    chart_metrics,
    cloud_metrics,
    depth_metrics,
    load_wai_scene,
    load_wai_view,
    unproject_depth,
)

from loopmap.models import LoopMap  # noqa: E402
from loopmap.utils.camera import (  # noqa: E402
    closed_form_inverse_se3,  # noqa: E402
    encoding_to_camera,  # noqa: E402
)


def relative_c2w(pose_enc: torch.Tensor, H: int, W: int) -> np.ndarray:
    """pose_enc (S,9) -> c2w (S,4,4) relative to view 0 (the C++ contract)."""
    extr, _ = encoding_to_camera(pose_enc.unsqueeze(0), (H, W))
    c2w = closed_form_inverse_se3(extr[0]).double().cpu().numpy()
    inv0 = np.linalg.inv(c2w[0])
    return np.stack([inv0 @ m for m in c2w])


def run_torch_loopmap(ckpt: str, imgs_f: np.ndarray, device: str):
    model = LoopMap.from_checkpoint(ckpt).to(device).eval()
    model.requires_grad_(False)
    imgs = torch.from_numpy(imgs_f).unsqueeze(0).to(device)
    with torch.inference_mode():
        out = model(imgs, None, ())
    pose = out.pose_enc[0].float().cpu()
    depth = out.depth[0].float().cpu().numpy()
    S, _, H, W = imgs_f.shape
    return depth, relative_c2w(pose, H, W)


def run_cpp_loopmap(cli: str, gguf: str, imgs_f: np.ndarray, device: str):
    S, _, H, W = imgs_f.shape
    with tempfile.TemporaryDirectory() as td:
        frames = f"{td}/frames.bin"
        imgs_f.astype(np.float32).tofile(frames)
        prefix = f"{td}/out"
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
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CLI failed:\n{proc.stderr[-800:]}")
        depth = np.fromfile(f"{prefix}.depth.bin", dtype=np.float32).reshape(
            S, H, W
        )
        c2w = (
            np.fromfile(f"{prefix}.c2w.bin", dtype=np.float32)
            .reshape(S, 4, 4)
            .astype(np.float64)
        )
    return depth, c2w


def rot_trans_diff(c2w_a: np.ndarray, c2w_b: np.ndarray):
    out = []
    for A, B in zip(c2w_a, c2w_b, strict=True):
        R = A[:3, :3].T @ B[:3, :3]
        ang = float(
            np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
        )
        out.append((ang, float(np.linalg.norm(A[:3, 3] - B[:3, 3]))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-root",
        default=str(DEFAULT_DATA_ROOT),
        help="directory holding the WAI scenes (scripts/fetch_eth3d_wai.py)",
    )
    ap.add_argument("--scene", default="courtyard")
    ap.add_argument(
        "--window",
        default="5,0",
        help="comma separated frame indices (the plan's courtyard "
        "window); empty = the top-covisibility window",
    )
    ap.add_argument("--resolution", type=int, nargs=2, default=[512, 336])
    ap.add_argument("--cli", default=str(CPP / "build-cuda/bin/loopmap-cli"))
    ap.add_argument("--gguf", default=str(CPP / "models/gguf/loopmap-f16.gguf"))
    ap.add_argument(
        "--ckpt", default=str(CPP / "models/pytorch/loopmap/model.safetensors")
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default=str(CPP / "benchmarks/charts"))
    ap.add_argument("--results-dir", default=str(CPP / "benchmarks/results"))
    args = ap.parse_args()

    RW, RH = args.resolution
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_root = Path(args.data_root) / args.scene
    meta, cov = load_wai_scene(scene_root)
    frames = meta["frames"]
    if args.window:
        window = [int(x) for x in args.window.split(",")]
    else:
        from recon_lib import top_covisibility_window  # noqa: PLC0415

        window = top_covisibility_window(cov, 2)
    print(f"scene={args.scene} window={window} of {len(frames)} frames")

    imgs, depths, Ks, valids, poses = [], [], [], [], []
    for idx in window:
        img, depth, K, pose = load_wai_view(scene_root, frames[idx])
        img, depth, K = crop_resize_if_necessary(
            image=img,
            resolution=(RW, RH),
            depthmap=depth,
            intrinsics=K,
            additional_quantities=None,
        )
        imgs.append(np.asarray(img))
        depths.append(depth)
        Ks.append(K)
        valids.append(depth > 1e-3)
        poses.append(np.asarray(pose, dtype=np.float64))
    S = len(imgs)
    imgs_f = (
        np.stack([np.transpose(im, (2, 0, 1)) for im in imgs]).astype(
            np.float32
        )
        / 255.0
    )

    print("inference: torch loopmap ...")
    depth_t, c2w_t = run_torch_loopmap(args.ckpt, imgs_f, args.device)
    print("inference: cpp loopmap ...")
    depth_c, c2w_c = run_cpp_loopmap(args.cli, args.gguf, imgs_f, args.device)

    preds = {"torch": depth_t, "cpp": depth_c}
    poses_all = {"torch": c2w_t, "cpp": c2w_c}

    # ---- avg_dis scale alignment (the established repo protocol) ----
    def avg_dis_factor(pts_list, valids):
        return float(
            np.mean(
                [
                    np.linalg.norm(
                        p.reshape(-1, 3)[v.reshape(-1)], axis=1
                    ).mean()
                    for p, v in zip(pts_list, valids, strict=True)
                ]
            )
        )

    gt_pts = [unproject_depth(depths[i], Ks[i]) for i in range(S)]
    gt_factor = avg_dis_factor(gt_pts, valids)
    aligned, factors = {}, {}
    for name, d in preds.items():
        pts = [unproject_depth(d[i], Ks[i]) for i in range(S)]
        f = avg_dis_factor(pts, valids)
        factors[name] = f
        aligned[name] = d * (gt_factor / f)

    chart_depth(
        imgs, depths, aligned, valids, out_dir / "recon_depth_comparison.png"
    )

    def cloud_view0(depth, factor, c2w):
        out = []
        for i in range(S):
            T = c2w[i]
            pc = (unproject_depth(depth[i], Ks[i]) / factor).reshape(-1, 3)
            pw = pc @ T[:3, :3].T + T[:3, 3]
            out.append(
                (pw, imgs[i].reshape(-1, 3) / 255.0, valids[i].reshape(-1))
            )
        pts = np.concatenate([o[0] for o in out])
        rgb = np.concatenate([o[1] for o in out])
        msk = np.concatenate([o[2] for o in out])
        return pts[msk], rgb[msk]

    clouds = {
        "GT": [
            cloud_view0(
                depths,
                gt_factor,
                np.stack([np.linalg.inv(poses[0]) @ p for p in poses]),
            )
        ]
    }
    for name in preds:
        clouds[name] = [
            cloud_view0(aligned[name], factors[name], poses_all[name])
        ]
    chart_cloud(
        clouds,
        f"{args.scene}, {S} views",
        out_dir / "recon_pointcloud_comparison.png",
    )

    rows = {}
    for name, d in aligned.items():
        rr = []
        for i in range(S):
            dm = depth_metrics(
                depths[i] / gt_factor, d[i] / gt_factor, valids[i]
            )
            cm = cloud_metrics(
                gt_pts[i] / gt_factor,
                unproject_depth(preds[name][i], Ks[i]) / factors[name],
                valids[i],
            )
            rr.append({**dm, **cm})
        rows[name] = {k: float(np.nanmean([r[k] for r in rr])) for k in rr[0]}
        if name != "torch":
            rd = rot_trans_diff(c2w_t, poses_all[name])
            rows[name]["rot_deg"] = float(np.mean([r for r, _ in rd]))
            rows[name]["trans_m"] = float(np.mean([t for _, t in rd]))

    keys = [
        "AbsRel",
        "SqRel",
        "RMSE",
        "RMSE-log",
        "d1",
        "accuracy",
        "completeness",
        "chamfer",
        "fscore",
        "rot_deg",
        "trans_m",
    ]

    # the official-bench metrics chart (the third comparison figure): the
    # official md is this repo's own table, so parse it here instead of
    # MultiViewRecon's parse_official_md (which expects its column layout)
    official_md = Path(args.results_dir) / "bench_official_eth3d.md"
    if official_md.exists():
        official: dict[str, dict[str, float]] = {}
        header: list[str] = []
        for line in official_md.read_text().splitlines():
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if cells and cells[0] == "metric":
                header = [c for c in cells[1:] if c in ("torch", "cpp")]
            elif header and len(cells) >= len(header) + 1:
                try:
                    vals = [float(v) for v in cells[1 : 1 + len(header)]]
                except ValueError:
                    continue
                official[cells[0]] = dict(zip(header, vals, strict=False))
        if official:
            chart_metrics(
                official,
                out_dir / "recon_metrics_comparison.png",
                title=(
                    "official ETH3D dense-n-view protocol: "
                    "torch bf16 vs cpp gguf"
                ),
            )

    lines = [
        f"# loopmap reconstruction comparison — scene `{args.scene}`, "
        f"window {window}, {RW}x{RH}",
        "",
        "depth = z-depth, scale-aligned to the GT avg_dis factor (repo "
        "protocol); pose diff = cpp vs torch (mean over views, view-0 "
        "frame).",
        "",
        "| metric | " + " | ".join(rows.keys()) + " |",
        "|" + "--------|" * (len(rows) + 1),
    ]
    for k in keys:
        lines.append(
            f"| {k} | "
            + " | ".join(f"{rows[n].get(k, float('nan')):.6f}" for n in rows)
            + " |"
        )
    (Path(args.results_dir) / "recon_comparison.md").write_text(
        "\n".join(lines) + "\n"
    )
    print("\n".join(lines))
    print(
        "charts written:",
        *[p.name for p in sorted(out_dir.glob("recon_*"))],
        sep="\n  ",
    )


if __name__ == "__main__":
    main()
