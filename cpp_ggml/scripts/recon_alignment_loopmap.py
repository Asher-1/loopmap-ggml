#!/usr/bin/env python3
"""End-to-end reconstruction alignment: official pytorch-cuda vs the C++ CLI.

The official torch loop on one side, `loopmap-cli` on the other, on the real
ETH3D WAI test scenes (`scripts/fetch_eth3d_wai.py`). Three things are
produced:

1. every reconstruction accuracy metric the repo already scores with
   (`recon_lib.py`: AbsRel / SqRel / RMSE / RMSE-log / d1-d3 on depth,
   accuracy / completeness / chamfer / fscore on the point cloud) for BOTH
   arms against the scene's ground truth, plus the direct arm-vs-arm numbers
   (depth, cloud and pose) that say whether the two runtimes agree end to end;
2. a GLB + viewer site built from the repo's own `loopmap.utils.viewer.html`
   (three.js, one GLB per step, step slider + Play), so a reconstruction can
   be replayed pass by pass and flipped between torch and each C++ arm;
3. `<out>/recon_alignment.md` + `.json` (aggregate and per scene).

The C++ arms run FIRST and in their own processes: a spawned CLI that has to
allocate its graph while the torch arm still holds the caching allocator's
blocks fails with OOM, which a naive harness would score as a precision
collapse (see AGENTS.md iron rule 6).

Usage:
  python3 scripts/fetch_eth3d_wai.py                      # once
  python3 scripts/recon_alignment_loopmap.py --serve
"""

from __future__ import annotations

import argparse
import http.server
import json
import shutil
import subprocess
import sys
import tempfile
import threading
from functools import partial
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
    cloud_metrics,
    depth_metrics,
    load_wai_scene,
    load_wai_view,
    top_covisibility_window,
    unproject_depth,
)

from loopmap.models import LoopMap  # noqa: E402
from loopmap.models.adaptive_stopping import (  # noqa: E402
    AdaptiveStoppingConfig,
)
from loopmap.utils.camera import (  # noqa: E402
    closed_form_inverse_se3,
    encoding_to_camera,
)
from loopmap.utils.visualization import reconstruction_scene  # noqa: E402

DEPTH_KEYS = ("AbsRel", "SqRel", "RMSE", "RMSE-log", "d1", "d2", "d3")
CLOUD_KEYS = ("accuracy", "completeness", "chamfer", "fscore")
VS_TORCH_KEYS = (
    "depth_absrel_vs_torch",
    "depth_rmse_vs_torch",
    "cloud_accuracy_vs_torch",
    "cloud_completeness_vs_torch",
    "cloud_chamfer_vs_torch",
    "rot_deg",
    "trans_m",
)
# --------------------------------------------------------------- scene prep


def prepare_scene(scene_root: Path, views: int, RW: int, RH: int) -> dict:
    """One WAI scene -> the frames the CLI eats plus its ground truth."""
    meta, cov = load_wai_scene(scene_root)
    frames = meta["frames"]
    window = top_covisibility_window(cov, views)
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
    imgs_f = (
        np.stack([np.transpose(im, (2, 0, 1)) for im in imgs]).astype(
            np.float32
        )
        / 255.0
    )
    return {
        "name": scene_root.name,
        "window": [int(i) for i in window],
        "imgs": imgs,
        "imgs_f": imgs_f,
        "depths": depths,
        "Ks": Ks,
        "valids": valids,
        "poses": poses,
    }


def avg_dis_factor(pts_list, valids) -> float:
    return float(
        np.mean(
            [
                np.linalg.norm(p.reshape(-1, 3)[v.reshape(-1)], axis=1).mean()
                for p, v in zip(pts_list, valids, strict=True)
            ]
        )
    )


def relative_c2w(pose_enc: torch.Tensor, H: int, W: int):
    """pose_enc (S,9) -> (c2w relative to view 0, intrinsics (S,3,3))."""
    extr, intr = encoding_to_camera(pose_enc.unsqueeze(0), (H, W))
    c2w = closed_form_inverse_se3(extr[0]).double().cpu().numpy()
    inv0 = np.linalg.inv(c2w[0])
    return (
        np.stack([inv0 @ m for m in c2w]),
        intr[0].double().cpu().numpy(),
    )


# ------------------------------------------------------------------- arms


def run_torch_arm(
    ckpt: str, scenes: list[dict], device: str, decode_steps, max_steps: int
) -> dict:
    """The official pytorch-cuda arm (LoopMap.forward's own bf16 autocast)."""
    model = LoopMap.from_checkpoint(ckpt).to(device).eval()
    model.requires_grad_(False)
    stopping = AdaptiveStoppingConfig(max_steps=max_steps)
    out_by_scene = {}
    for sc in scenes:
        S, _, H, W = sc["imgs_f"].shape
        imgs = torch.from_numpy(sc["imgs_f"]).unsqueeze(0).to(device)
        with torch.inference_mode():
            out = model(imgs, stopping, tuple(decode_steps))
        passes = {}
        k_stop = int(out.stop_steps[0])
        passes[k_stop] = (
            out.pose_enc[0].float().cpu(),
            out.depth[0].float().cpu().numpy(),
        )
        for k, (pose, depth) in out.decoded.items():
            passes[int(k)] = (
                pose[0].float().cpu(),
                depth[0].float().cpu().numpy(),
            )
        out_by_scene[sc["name"]] = {
            "k_stop": k_stop,
            "executed_steps": int(out.executed_steps),
            "passes": passes,
        }
        print(f"  torch {sc['name']}: K_stop={k_stop}")
    del model
    torch.cuda.empty_cache()
    return out_by_scene


def run_cpp_arm(
    cli: str,
    gguf: str,
    device: str,
    scenes: list[dict],
    work: Path,
    arm: str,
    decode_steps,
    max_steps: int,
    fast: bool,
) -> dict:
    """One CLI process for every scene (`--bin-list`), so the graphs are
    built once instead of once per scene."""
    S, _, H, W = scenes[0]["imgs_f"].shape
    lines, prefixes = [], {}
    for sc in scenes:
        bin_path = work / f"{sc['name']}.frames.bin"
        if not bin_path.exists():
            sc["imgs_f"].astype(np.float32).tofile(bin_path)
        prefix = work / f"{sc['name']}.{arm}"
        prefixes[sc["name"]] = prefix
        lines.append(f"{bin_path} {prefix}")
    list_file = work / f"{arm}.list.txt"
    list_file.write_text("\n".join(lines) + "\n")
    cmd = [
        cli,
        "--model",
        gguf,
        "--bin-list",
        str(list_file),
        "--H",
        str(H),
        "--W",
        str(W),
        "--S",
        str(S),
        "--device",
        device,
        "--max-steps",
        str(max_steps),
    ]
    if decode_steps:
        cmd += ["--decode-steps", ",".join(str(k) for k in decode_steps)]
    if fast:
        cmd += ["--no-f32-accuracy"]
    # Keep the plain unquantized schedule this alignment was measured on;
    # GPU presets default to auto acceleration + W8A16 in upstream 08f4522.
    cmd += [
        "--accelerate",
        "off",
        "--memory-efficient",
        "off",
        "--no-quantize-weights",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed ({arm}):\n{proc.stderr[-1200:]}")
    out_by_scene = {}
    for sc in scenes:
        prefix = prefixes[sc["name"]]
        meta = json.loads(Path(f"{prefix}.meta.json").read_text())
        passes = {}
        for k in meta["passes"]:
            depth = np.fromfile(f"{prefix}.pass{k}.depth.bin", dtype=np.float32)
            c2w = np.fromfile(f"{prefix}.pass{k}.c2w.bin", dtype=np.float32)
            intr = np.fromfile(
                f"{prefix}.pass{k}.intrinsics.bin", dtype=np.float32
            )
            passes[int(k)] = (
                c2w.reshape(S, 4, 4).astype(np.float64),
                intr.reshape(S, 3, 3).astype(np.float64),
                depth.reshape(S, H, W),
            )
        out_by_scene[sc["name"]] = {
            "k_stop": int(meta["stop_step"]),
            "executed_steps": int(meta["executed_steps"]),
            "passes": passes,
        }
        print(f"  {arm} {sc['name']}: K_stop={meta['stop_step']}")
    return out_by_scene


# ---------------------------------------------------------------- metrics


def arm_vs_gt(
    depth, scene, gt_pts, gt_factor
) -> tuple[dict, float, np.ndarray]:
    """The repo's scale-aligned protocol: avg_dis factor, then depth + cloud."""
    Ks, valids = scene["Ks"], scene["valids"]
    pts = [unproject_depth(depth[i], Ks[i]) for i in range(len(depth))]
    factor = avg_dis_factor(pts, valids)
    aligned = depth * (gt_factor / factor)
    rows = []
    for i in range(len(depth)):
        dm = depth_metrics(
            scene["depths"][i] / gt_factor, aligned[i] / gt_factor, valids[i]
        )
        cm = cloud_metrics(
            gt_pts[i] / gt_factor,
            unproject_depth(depth[i], Ks[i]) / factor,
            valids[i],
        )
        rows.append({**dm, **cm})
    agg = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    return agg, factor, aligned


def arm_vs_arm(depth_a, c2w_a, depth_b, c2w_b, scene, fa, fb) -> dict:
    """Direct end-to-end agreement: A (cpp) against B (torch).

    Both depths are the RAW predictions; dividing each by its own avg_dis
    factor puts them in the ground truth's scale, exactly like the
    against-GT rows, so the two kinds of rows are comparable.
    """
    Ks, valids = scene["Ks"], scene["valids"]
    rows = []
    for i in range(len(depth_a)):
        dm = depth_metrics(depth_b[i] / fb, depth_a[i] / fa, valids[i])
        cm = cloud_metrics(
            unproject_depth(depth_b[i], Ks[i]) / fb,
            unproject_depth(depth_a[i], Ks[i]) / fa,
            valids[i],
        )
        rows.append(
            {
                "depth_absrel_vs_torch": dm["AbsRel"],
                "depth_rmse_vs_torch": dm["RMSE"],
                "cloud_accuracy_vs_torch": cm["accuracy"],
                "cloud_completeness_vs_torch": cm["completeness"],
                "cloud_chamfer_vs_torch": cm["chamfer"],
            }
        )
    out = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    rots, trans = [], []
    for A, B in zip(c2w_a, c2w_b, strict=True):
        R = A[:3, :3].T @ B[:3, :3]
        rots.append(
            float(
                np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1, 1)))
            )
        )
        trans.append(float(np.linalg.norm(A[:3, 3] - B[:3, 3])))
    out["rot_deg"] = float(np.mean(rots))
    out["trans_m"] = float(np.mean(trans))
    return out


# ------------------------------------------------------------------- site


def cloud_view0(depth, factor, c2w, scene, stride: int):
    """Points / colors in the view-0 frame, subsampled by ``stride``."""
    pts, rgb, msk = [], [], []
    for i in range(len(depth)):
        T = c2w[i]
        pc = (unproject_depth(depth[i], scene["Ks"][i]) / factor).reshape(-1, 3)
        pw = pc @ T[:3, :3].T + T[:3, 3]
        pts.append(pw)
        rgb.append(scene["imgs"][i].reshape(-1, 3))
        msk.append(scene["valids"][i].reshape(-1))
    pts = np.concatenate(pts)
    rgb = np.concatenate(rgb)
    msk = np.concatenate(msk)
    pts, rgb = pts[msk], rgb[msk]
    if stride > 1:
        pts, rgb = pts[::stride], rgb[::stride]
    return pts, rgb.astype(np.float32) / 255.0


def export_glb(path: Path, points, colors, c2w, intr, size_hw, center, scale):
    scene = reconstruction_scene(
        points,
        (np.clip(colors, 0, 1) * 255).round().astype(np.uint8),
        camera_to_world=c2w,
        intrinsics=intr,
        size_hw=size_hw,
        camera_scale=scale,
        center=center,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(path))


def write_viewer(path: Path, steps: list[dict], initial: int) -> None:
    template = (REPO / "loopmap" / "utils" / "viewer.html").read_text(
        encoding="utf-8"
    )
    html = template.replace("__STEPS__", json.dumps(steps)).replace(
        "__INITIAL__", str(initial)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def write_index(path: Path, links: list[tuple[str, str]], summary: str) -> None:
    rows = "\n".join(
        f'<li><a href="{href}">{label}</a></li>' for label, href in links
    )
    body = summary.replace("&", "&amp;").replace("<", "&lt;")
    path.write_text(
        "<!doctype html><meta charset='utf-8'>"
        "<title>LoopMap reconstruction replay</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;"
        "max-width:60rem}li{margin:.4rem 0}"
        "pre{background:#f6f6f6;padding:1rem;overflow:auto}</style>"
        f"<h1>LoopMap reconstruction replay</h1><ul>{rows}</ul>"
        f"<pre>{body}</pre>",
        encoding="utf-8",
    )


def serve(site: Path, port: int) -> None:
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"viewer: http://127.0.0.1:{port}/index.html  (Ctrl-C to stop)")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        while True:
            thread.join(1.0)
    except KeyboardInterrupt:
        server.shutdown()


# ------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument(
        "--scenes",
        default="all",
        help="comma separated scene names, or 'all' for every fetched scene",
    )
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--resolution", type=int, nargs=2, default=[512, 336])
    ap.add_argument(
        "--ckpt", default=str(CPP / "models/pytorch/loopmap/model.safetensors")
    )
    ap.add_argument("--tiers", default="f16,q8_0")
    ap.add_argument("--backends", default="cuda,vulkan")
    ap.add_argument(
        "--cli-cuda", default=str(CPP / "build-cuda/bin/loopmap-cli")
    )
    ap.add_argument(
        "--cli-vulkan", default=str(CPP / "build-vulkan/bin/loopmap-cli")
    )
    ap.add_argument("--torch-device", default="cuda")
    ap.add_argument("--max-steps", type=int, default=32)
    ap.add_argument("--decode-steps", default="1,2,4")
    ap.add_argument(
        "--parity",
        action="store_true",
        help="run the C++ arms on the exact-f32 parity profile instead of "
        "the shipped fast profile",
    )
    ap.add_argument("--gui-scene", default="")
    ap.add_argument("--gui-stride", type=int, default=2)
    ap.add_argument(
        "--replay-arms",
        default="torch,cpp-f16-cuda",
        help="arms that get a pass-by-pass replay page",
    )
    ap.add_argument(
        "--out-dir",
        default=str(CPP / "benchmarks/results"),
        help="where recon_alignment.md / .json are written",
    )
    ap.add_argument("--site-dir", default=str(CPP / "benchmarks/recon_site"))
    ap.add_argument("--charts-dir", default=str(CPP / "benchmarks/charts"))
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    RW, RH = args.resolution
    data_root = Path(args.data_root)
    if not (data_root).is_dir():
        raise SystemExit(
            f"no data at {data_root}; run: python3 scripts/fetch_eth3d_wai.py"
        )
    names = sorted(p.name for p in data_root.iterdir() if p.is_dir())
    if args.scenes != "all":
        wanted = [s.strip() for s in args.scenes.split(",") if s.strip()]
        missing = [s for s in wanted if s not in names]
        if missing:
            raise SystemExit(f"unknown scene(s): {missing}; have {names}")
        names = wanted

    print(f"preparing {len(names)} scene(s) at {RW}x{RH}, {args.views} views")
    scenes = [prepare_scene(data_root / n, args.views, RW, RH) for n in names]
    for sc in scenes:
        S, _, H, W = sc["imgs_f"].shape
        print(f"  {sc['name']}: window {sc['window']} -> ({S},{H},{W})")
    shapes = {sc["imgs_f"].shape for sc in scenes}
    if len(shapes) != 1:
        raise SystemExit(
            f"scenes do not share one shape, --bin-list needs one: {shapes}"
        )
    S, _, H, W = scenes[0]["imgs_f"].shape

    decode_steps = [int(x) for x in args.decode_steps.split(",") if x.strip()]
    decode_steps = [k for k in decode_steps if 1 <= k <= args.max_steps]

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    cli_of = {"cuda": args.cli_cuda, "vulkan": args.cli_vulkan}
    arms = []
    for backend in backends:
        cli = cli_of.get(backend)
        if not cli or not Path(cli).is_file():
            print(f"skip {backend}: no CLI at {cli}")
            continue
        for tier in tiers:
            gguf = CPP / "models" / "gguf" / f"loopmap-{tier}.gguf"
            if not gguf.is_file():
                print(f"skip {tier}/{backend}: no GGUF at {gguf}")
                continue
            arms.append((f"cpp-{tier}-{backend}", cli, str(gguf), backend))

    work = Path(tempfile.mkdtemp(prefix="loopmap-recon-"))
    try:
        # C++ arms first, in their own processes (see the module docstring).
        cpp_out = {}
        for name, cli, gguf, backend in arms:
            print(f"inference: {name} ...")
            cpp_out[name] = run_cpp_arm(
                cli,
                gguf,
                backend,
                scenes,
                work,
                name,
                decode_steps,
                args.max_steps,
                fast=not args.parity,
            )
        print("inference: torch (pytorch-cuda, official bf16 autocast) ...")
        torch_out = run_torch_arm(
            args.ckpt, scenes, args.torch_device, decode_steps, args.max_steps
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)

    # ---- metrics
    per_scene, agg = {}, {}
    for sc in scenes:
        name = sc["name"]
        gt_pts = [
            unproject_depth(sc["depths"][i], sc["Ks"][i]) for i in range(S)
        ]
        gt_factor = avg_dis_factor(gt_pts, sc["valids"])
        k_t = torch_out[name]["k_stop"]
        depth_t = torch_out[name]["passes"][k_t][1]
        c2w_t, intr_t = relative_c2w(torch_out[name]["passes"][k_t][0], H, W)
        m_t, f_t, aligned_t = arm_vs_gt(depth_t, sc, gt_pts, gt_factor)
        row = {"torch": {**m_t, "k_stop": k_t}}
        for arm, out in cpp_out.items():
            k_c = out[name]["k_stop"]
            c2w_c, intr_c, depth_c = out[name]["passes"][k_c]
            m_c, f_c, aligned_c = arm_vs_gt(depth_c, sc, gt_pts, gt_factor)
            row[arm] = {
                **m_c,
                **arm_vs_arm(depth_c, c2w_c, depth_t, c2w_t, sc, f_c, f_t),
                "k_stop": k_c,
                "k_stop_equal": int(k_c == k_t),
            }
        per_scene[name] = row

    for arm in ["torch", *cpp_out]:
        rows = [per_scene[n][arm] for n in per_scene if arm in per_scene[n]]
        if not rows:
            continue
        agg[arm] = {
            k: float(np.nanmean([r[k] for r in rows if k in r]))
            for k in {k for r in rows for k in r}
        }
        agg[arm]["k_stop_equal_scenes"] = float(
            sum(int(r.get("k_stop_equal", 1)) for r in rows)
        )

    # ---- charts (new names: the historical recon_* figures stay untouched)
    charts_dir = Path(args.charts_dir)
    charts_dir.mkdir(parents=True, exist_ok=True)
    gui_scene = args.gui_scene or scenes[0]["name"]
    gs = next(sc for sc in scenes if sc["name"] == gui_scene)
    gt_pts = [unproject_depth(gs["depths"][i], gs["Ks"][i]) for i in range(S)]
    gt_factor = avg_dis_factor(gt_pts, gs["valids"])
    aligned_gui = {}
    clouds = {
        "GT": [
            cloud_view0(
                gs["depths"],
                gt_factor,
                np.stack(
                    [np.linalg.inv(gs["poses"][0]) @ p for p in gs["poses"]]
                ),
                gs,
                args.gui_stride,
            )
        ]
    }
    k_t = torch_out[gui_scene]["k_stop"]
    depth_t = torch_out[gui_scene]["passes"][k_t][1]
    c2w_t, intr_t = relative_c2w(torch_out[gui_scene]["passes"][k_t][0], H, W)
    m_t, f_t, aligned_t = arm_vs_gt(depth_t, gs, gt_pts, gt_factor)
    aligned_gui["torch"] = aligned_t
    clouds["torch"] = [cloud_view0(aligned_t, f_t, c2w_t, gs, args.gui_stride)]
    gui_arms = {"torch": {"c2w": c2w_t, "intr": intr_t, "factor": f_t}}
    for arm, out in cpp_out.items():
        k_c = out[gui_scene]["k_stop"]
        c2w_c, intr_c, depth_c = out[gui_scene]["passes"][k_c]
        _, f_c, aligned_c = arm_vs_gt(depth_c, gs, gt_pts, gt_factor)
        aligned_gui[arm] = aligned_c
        clouds[arm] = [cloud_view0(aligned_c, f_c, c2w_c, gs, args.gui_stride)]
        gui_arms[arm] = {"c2w": c2w_c, "intr": intr_c, "factor": f_c}
    chart_depth(
        gs["imgs"],
        gs["depths"],
        aligned_gui,
        gs["valids"],
        charts_dir / f"recon_align_depth_{gui_scene}.png",
    )
    chart_cloud(
        clouds,
        f"{gui_scene}, {S} views",
        charts_dir / f"recon_align_cloud_{gui_scene}.png",
    )

    # ---- GLB site
    site = Path(args.site_dir)
    if site.exists():
        shutil.rmtree(site)
    site.mkdir(parents=True, exist_ok=True)
    gt_cloud = clouds["GT"][0]
    center = np.median(gt_cloud[0], axis=0)
    extent = float(
        np.percentile(np.linalg.norm(gt_cloud[0] - center, axis=1), 90)
    )
    cam_scale = 0.05 * max(extent, 1e-6) * 2
    size_hw = (H, W)

    links, replay_arms = (
        [],
        [a.strip() for a in args.replay_arms.split(",") if a.strip()],
    )
    compare_steps = []
    export_glb(
        site / "glb" / "gt.glb",
        gt_cloud[0],
        gt_cloud[1],
        np.stack([np.linalg.inv(gs["poses"][0]) @ p for p in gs["poses"]]),
        np.stack(gs["Ks"]),
        size_hw,
        center,
        cam_scale,
    )
    compare_steps.append(
        {"step": 0, "label": "ground truth", "url": "glb/gt.glb"}
    )
    for arm, info in gui_arms.items():
        pts, rgb = clouds[arm][0]
        export_glb(
            site / "glb" / f"{arm}.glb",
            pts,
            rgb,
            info["c2w"],
            info["intr"],
            size_hw,
            center,
            cam_scale,
        )
        compare_steps.append({"step": 1, "label": arm, "url": f"glb/{arm}.glb"})
    write_viewer(site / "compare.html", compare_steps, 1)
    links.append(("torch vs every C++ arm (K_stop)", "compare.html"))

    for arm in replay_arms:
        if arm == "torch":
            passes = torch_out[gui_scene]["passes"]
            steps = []
            for k in sorted(passes):
                c2w, intr = relative_c2w(passes[k][0], H, W)
                _, f_k, aligned_k = arm_vs_gt(
                    passes[k][1], gs, gt_pts, gt_factor
                )
                pts, rgb = cloud_view0(aligned_k, f_k, c2w, gs, args.gui_stride)
                name = f"torch_K{k}.glb"
                export_glb(
                    site / "glb" / name,
                    pts,
                    rgb,
                    c2w,
                    intr,
                    size_hw,
                    center,
                    cam_scale,
                )
                steps.append(
                    {"step": k, "label": f"torch K={k}", "url": f"glb/{name}"}
                )
            write_viewer(site / f"replay_{arm}.html", steps, len(steps) - 1)
            links.append((f"{arm}: pass-by-pass replay", f"replay_{arm}.html"))
        elif arm in cpp_out:
            passes = cpp_out[arm][gui_scene]["passes"]
            steps = []
            for k in sorted(passes):
                c2w, intr, depth = passes[k]
                _, f_k, aligned_k = arm_vs_gt(depth, gs, gt_pts, gt_factor)
                pts, rgb = cloud_view0(aligned_k, f_k, c2w, gs, args.gui_stride)
                name = f"{arm}_K{k}.glb"
                export_glb(
                    site / "glb" / name,
                    pts,
                    rgb,
                    c2w,
                    intr,
                    size_hw,
                    center,
                    cam_scale,
                )
                steps.append(
                    {"step": k, "label": f"{arm} K={k}", "url": f"glb/{name}"}
                )
            write_viewer(site / f"replay_{arm}.html", steps, len(steps) - 1)
            links.append((f"{arm}: pass-by-pass replay", f"replay_{arm}.html"))

    # ---- evidence
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = [*DEPTH_KEYS, *CLOUD_KEYS, *VS_TORCH_KEYS]
    lines = [
        "# Reconstruction alignment: official pytorch-cuda vs the C++ CLI",
        "",
        f"ETH3D WAI, {len(scenes)} scene(s), {args.views} views per scene at "
        f"{RW}x{RH}, top-covisibility windows. C++ arms on the "
        f"{'parity' if args.parity else 'fast'} profile; torch on "
        f"`LoopMap.forward`'s own bf16 autocast. Depth and cloud metrics are "
        "scale-aligned with the repo's avg_dis protocol and scored against "
        "the scene's ground truth; the `*_vs_torch` rows are the direct "
        "arm-vs-arm agreement.",
        "",
        "| metric | " + " | ".join(["torch", *cpp_out]) + " |",
        "|" + "--------|" * (len(cpp_out) + 2),
    ]
    for k in keys:
        cells = []
        for arm in ["torch", *cpp_out]:
            if arm == "torch" and k in VS_TORCH_KEYS:
                cells.append("-")
                continue
            cells.append(f"{agg[arm].get(k, float('nan')):.6f}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| arm | K_stop equal (scenes) | of |",
        "|---|---|---|",
    ]
    for arm in cpp_out:
        eq = int(agg[arm]["k_stop_equal_scenes"])
        lines.append(f"| {arm} | {eq} | {len(scenes)} |")
    worst = {
        k: max(agg[a].get(k, 0.0) for a in cpp_out) if cpp_out else float("nan")
        for k in VS_TORCH_KEYS
    }
    lines += [
        "",
        f"Worst arm-vs-torch agreement over the {len(scenes)} scene(s): "
        f"depth AbsRel {worst['depth_absrel_vs_torch']:.2e}, cloud chamfer "
        f"{worst['cloud_chamfer_vs_torch']:.2e}, rotation "
        f"{worst['rot_deg']:.4f} deg, translation "
        f"{worst['trans_m']:.2e} m (in the scene's own scale).",
        "",
        f"Per-scene numbers: `recon_alignment.json`. Viewer site: `{site}`.",
        "",
    ]
    (out_dir / "recon_alignment.md").write_text("\n".join(lines) + "\n")
    (out_dir / "recon_alignment.json").write_text(
        json.dumps(
            {
                "scenes": names,
                "views": args.views,
                "resolution": [RW, RH],
                "decode_steps": decode_steps,
                "parity_profile": bool(args.parity),
                "aggregate": agg,
                "per_scene": per_scene,
            },
            indent=2,
        )
        + "\n"
    )
    print("\n".join(lines))
    write_index(site / "index.html", links, "\n".join(lines))
    print(f"wrote {out_dir / 'recon_alignment.md'} and {site}")
    if args.serve:
        serve(site, args.port)


if __name__ == "__main__":
    main()
