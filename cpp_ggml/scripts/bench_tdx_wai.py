#!/usr/bin/env python3
"""TDX-style multi-view benchmark on any unordered dense-GT WAI dataset.

The LoopMap paper (arXiv:2612.10865) evaluates on TDX: 23 datasets of
unordered/video/rig image collections, 2-128 views, dense-GT metrics on the
12 dense datasets. `facebook/map-anything-benchmarking` hosts the WAI-format
test data for three of them: ETH3D, ScanNet++ v2 and TartanAir v2 WB (555 GB
total in the upstream repo; the other 20 paper datasets have no official
MapAnything WAI benchmark release, so they need their own original-source
download + the upstream `wai_processing` conversion pipeline). This script
runs the official pytorch-cuda arm (`LoopMap.forward`, bf16 autocast,
matmul TF32 off by default — `--torch-tf32` opts into the timing recipe —
default adaptive stopping) and one or more C++ arms (`loopmap-cli` on CUDA
and/or Vulkan) on the *same* sampled image sets and reports every
reconstruction metric plus the per-set stopping iteration:

    pose_auc_1 / pose_auc_5 / pose_auc_30 / pose_ate_rmse / ray_dirs_err_deg
    depth_abs_rel / depth_inlier_thres_103
    pointmaps_abs_rel / pointmaps_inlier_thres_103
    K_stop (executed_steps) per set for every arm

Dataset processing mirrors the upstream MapAnything WAI classes rather than a
generic approximation:

* ETH3D (`ETH3DWAI`): resolution 512x336 (`512_1_52_ar`),
  covisibility_thres 0.025, modality `depth`.
* ScanNet++ v2 (`ScanNetPPWAI`): resolution 512x336, covisibility_thres 0.25,
  modality `rendered_depth`, depth nan_to_num.
* TartanAir v2 WB (`TartanAirV2WBWAI`): resolution 512x512 (`512_1_00_ar`),
  covisibility_thres 0.25, modality `depth` + `pred_mask/moge2`; depth
  nan_to_num, 95th-percentile outlier zeroing, non-ambiguous mask applied to
  the GT depth and carried through the crop/resize.

The paper's view-count rule (bench_tdx_eth3d.py Appendix L) is also applied
by default: a count is evaluated when at least a third of the dataset's
benchmark scenes have enough frames, over counts 2,4,8,16,24,32,48,64,96,128.
`metric_scale_abs_rel` is N/A on both sides: LoopMap has no metric-scale head.

`bench_tdx_eth3d.py` remains the ETH3D-specific historical script (COLMAP arm,
merged tables); this script is the generic WAI path with multiple C++ arms
(CUDA + Vulkan), configurable memory-efficient chunking and full K_stop
capture.

Usage:
  python3 scripts/fetch_tav2_wb_wai.py          # once (downloads + extracts)
  python3 scripts/bench_tdx_wai.py \
      --dataset tav2_wb --data-root data/map-anything-benchmarking/tav2_wb \
      --metadata-dir data/map-anything-benchmarking/metadata \
      --arms torch,cpp-cuda,cpp-vulkan --cpp-fast
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

CPP = Path(__file__).resolve().parent.parent
REPO = CPP.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CPP / "scripts" / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_official_eth3d import (  # noqa: E402
    LoopMapTorchWrapper,
    format_contract,
)
from bench_tdx_eth3d import METRICS, dense_metrics  # noqa: E402
from mapanything_min.easy_dataset import ResizedDataset  # noqa: E402
from mapanything_min.eth3d import ETH3DWAI  # noqa: E402
from mapanything_min.wai_min import load_data, load_frame  # noqa: E402

VIEW_COUNTS = (2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
SETS_PER_PAIR = 1

# Dataset defaults mirror the upstream MapAnything benchmark configs
# (`configs/dataset/{eth3d,scannetpp,tav2_wb}_wai/test/default.yaml` and
# `configs/dataset/benchmark_512_eth3d_snpp_tav2.yaml`) and the upstream
# dataset classes (`mapanything/datasets/wai/*.py`).
DATASET_PROFILES = {
    "eth3d": {
        "kind": "eth3d",
        "scene_list": "eth3d_scene_list_test.npy",
        "resolution": "512x336",  # 512_1_52_ar = (512, 336)
        "covisibility_thres": 0.025,
        "depth_modality": "depth",
        "dataset_name": "ETH3D",
        "is_synthetic": False,
    },
    "scannetppv2": {
        "kind": "scannetppv2",
        "scene_list": "scannetppv2_scene_list_test.npy",
        "resolution": "512x336",
        "covisibility_thres": 0.25,
        "depth_modality": "rendered_depth",
        "dataset_name": "ScanNetPP",
        "is_synthetic": False,
    },
    "tav2_wb": {
        "kind": "tav2_wb",
        "scene_list": "tav2_wb_scene_list_test.npy",
        "resolution": "512x512",  # 512_1_00_ar = (512, 512)
        "covisibility_thres": 0.25,
        "depth_modality": "depth",
        "dataset_name": "TartanAirV2WB",
        "is_synthetic": True,
    },
}
DEFAULT_PROFILE = {
    "kind": "eth3d",
    "scene_list": "",
    "resolution": "512x336",
    "covisibility_thres": 0.025,
    "depth_modality": "depth",
    "dataset_name": "",
    "is_synthetic": False,
}


# --------------------------------------------------------------- dataset


class WAIUnorderedDataset(ETH3DWAI):
    """Upstream unordered WAI dataset semantics with a configurable scene list.

    `_load_data` loads the dataset's test scene list; `_get_views` branches to
    the upstream ETH3DWAI / ScanNetPPWAI / TartanAirV2WBWAI per-view pipeline
    (depth modality, nan_to_num, TAv2 percentile outlier zeroing + moge2 mask
    applied to the GT depth and resized with the frames, dataset flag names).
    """

    def __init__(
        self,
        *args,
        scene_list_name: str,
        dataset_kind: str = "eth3d",
        depth_modality: str = "depth",
        dataset_name: str = "",
        is_synthetic: bool = False,
        **kwargs,
    ):
        self._scene_list_name = scene_list_name
        self._dataset_kind = dataset_kind
        self._depth_modality = depth_modality
        self._dataset_name = dataset_name
        super().__init__(*args, **kwargs)
        self.is_metric_scale = True
        self.is_synthetic = bool(is_synthetic)

    def _load_data(self):
        split_metadata_path = os.path.join(
            self.dataset_metadata_dir,
            self.split,
            self._scene_list_name,
        )
        split_scene_list = np.load(split_metadata_path, allow_pickle=True)
        if not self.sample_specific_scene:
            self.scenes = list(split_scene_list)
        else:
            self.scenes = [self.specific_scene_name]
        self.num_of_scenes = len(self.scenes)

    def _get_views(self, sampled_idx, num_views_to_sample, resolution):
        scene_index = sampled_idx
        scene_name = self.scenes[scene_index]
        scene_root = os.path.join(self.ROOT, scene_name)
        scene_meta = load_data(
            os.path.join(scene_root, "scene_meta.json"), "scene_meta"
        )
        scene_file_names = list(scene_meta["frame_names"].keys())
        num_views_in_scene = len(scene_file_names)
        covisibility_map_dir = os.path.join(scene_root, "covisibility", "v0")
        covisibility_map_name = next(
            f for f in os.listdir(covisibility_map_dir) if f.endswith(".npy")
        )
        covisibility_map_path = os.path.join(
            covisibility_map_dir, covisibility_map_name
        )
        pairwise_covisibility = load_data(covisibility_map_path, "mmap")
        view_indices = self._sample_view_indices(
            num_views_to_sample, num_views_in_scene, pairwise_covisibility
        )
        is_tav2 = self._dataset_kind == "tav2_wb"
        views = []
        for view_index in view_indices:
            view_file_name = scene_file_names[view_index]
            modalities = ["image", self._depth_modality]
            if is_tav2:
                modalities.append("pred_mask/moge2")
            view_data = load_frame(
                scene_root,
                view_file_name,
                modalities=modalities,
                scene_meta=scene_meta,
            )
            image = view_data["image"].permute(1, 2, 0).numpy()
            image = (image * 255).astype(np.uint8)
            depthmap = (
                view_data[self._depth_modality].numpy().astype(np.float32)
            )
            intrinsics = view_data["intrinsics"].numpy().astype(np.float32)
            c2w_pose = view_data["extrinsics"].numpy().astype(np.float32)
            # TAv2: outlier depth caused by transparent windows + non-ambiguous
            # mask (pred_mask/moge2), exactly as upstream TartanAirV2WBWAI.
            if is_tav2:
                import cv2

                depthmap = np.nan_to_num(
                    depthmap, nan=0.0, posinf=0.0, neginf=0.0
                )
                percentile_depth = np.percentile(depthmap, 95)
                depthmap[depthmap > percentile_depth] = 0
                non_ambiguous_mask = (
                    view_data["pred_mask/moge2"].numpy().astype(int)
                )
                non_ambiguous_mask = cv2.resize(
                    non_ambiguous_mask,
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                depthmap = np.where(non_ambiguous_mask, depthmap, 0)
                image, depthmap, intrinsics, extra = (
                    self._crop_resize_if_necessary(
                        image=image,
                        resolution=resolution,
                        depthmap=depthmap,
                        intrinsics=intrinsics,
                        additional_quantities=[non_ambiguous_mask],
                    )
                )
                non_ambiguous_mask = extra[0]
            else:
                # ScanNet++WAI: neutralise non-finite depth; ETH3D leaves the
                # EXR values untouched (upstream ETH3DWAI).
                if self._dataset_kind == "scannetppv2":
                    depthmap = np.nan_to_num(
                        depthmap, nan=0.0, posinf=0.0, neginf=0.0
                    )
                image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    image=image,
                    resolution=resolution,
                    depthmap=depthmap,
                    intrinsics=intrinsics,
                    additional_quantities=None,
                )
            view = dict(
                img=image,
                depthmap=depthmap,
                camera_pose=c2w_pose,
                camera_intrinsics=intrinsics,
                dataset=self._dataset_name or self.ROOT,
                label=scene_name,
                instance=os.path.join("images", str(view_file_name)),
            )
            if is_tav2:
                view["non_ambiguous_mask"] = non_ambiguous_mask
            views.append(view)
        return views


def scene_frame_counts(data_root: Path, scenes) -> dict[str, int]:
    out = {}
    for s in scenes:
        meta = json.loads((data_root / s / "scene_meta.json").read_text())
        out[s] = len(meta["frames"])
    return out


def make_dataset(args, num_views: int, scenes):
    res = tuple(int(x) for x in args.resolution.split("x"))
    base = WAIUnorderedDataset(
        scene_list_name=args.scene_list_name,
        dataset_kind=args.dataset_kind,
        depth_modality=args.depth_modality,
        dataset_name=args.dataset_name,
        is_synthetic=args.dataset_is_synthetic,
        resolution=res,
        principal_point_centered=False,
        seed=777,
        transform="imgnorm",
        data_norm_type="identity",
        ROOT=str(args.data_root),
        dataset_metadata_dir=str(args.metadata_dir),
        variable_num_views=False,
        num_views=num_views,
        covisibility_thres=args.covisibility_thres,
    )
    # Restrict to the scenes that actually have this many frames: the
    # official sampler would otherwise repeat views with replacement.
    base.scenes = list(scenes)
    base.num_of_scenes = len(base.scenes)
    return ResizedDataset(args.sets_per_pair * len(scenes), base)


# -------------------------------------------------------------------- arms


def cpp_arm_predictions(views, arm: dict, args):
    """Run one C++ arm (CLI + device) on the exact frames of `views`."""
    imgs = torch.stack([v["img"] for v in views], dim=1)  # (B,S,3,H,W)
    _, S, _, H, W = imgs.shape
    with tempfile.TemporaryDirectory() as td:
        frames = imgs[0].cpu().contiguous().numpy()
        frames.tofile(f"{td}/frames.bin")
        prefix = f"{td}/out"
        cmd = [
            arm["cli"],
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
            arm["device"],
        ]
        if args.max_steps:
            cmd += ["--max-steps", str(args.max_steps)]
        if getattr(args, "no_adaptive", False):
            cmd += ["--no-adaptive"]
        if args.cpp_fast:
            cmd += ["--no-f32-accuracy"]
        # Keep the CUDA FP32-op precision policy matched to the torch arm:
        # --cuda-tf32 is the C++ opt-in, and the C++ default is TF32 off.
        if arm["device"] == "cuda" and getattr(args, "torch_tf32", False):
            cmd += ["--cuda-tf32"]
        cmd += ["--accelerate", "off", "--no-quantize-weights"]
        if getattr(args, "cpp_memory_efficient", False):
            cmd += [
                "--memory-efficient",
                "on",
                "--chunk-tokens",
                str(args.chunk_tokens),
            ]
            if args.host_offload_above_patches >= 0:
                cmd += [
                    "--host-offload-above-patches",
                    str(args.host_offload_above_patches),
                ]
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
            raise RuntimeError(
                f"{arm['name']} CLI failed (rc={proc.returncode}):\n"
                f"{proc.stderr[-1200:]}"
            )
        # Keep C++ arm predictions on the host: dense_metrics runs on CPU,
        # and leaving the parent process with no live CUDA allocations keeps
        # the Vulkan arm's device budget free at 64-128 views.
        pose_enc = torch.from_numpy(
            np.fromfile(f"{prefix}.pose_enc.bin", dtype=np.float32).reshape(
                S, 9
            )
        ).unsqueeze(0)
        depth = torch.from_numpy(
            np.fromfile(f"{prefix}.depth.bin", dtype=np.float32).reshape(
                S, H, W
            )
        ).unsqueeze(0)
        stop_path = Path(f"{prefix}.stop.json")
        stop = json.loads(stop_path.read_text()) if stop_path.exists() else {}
    return format_contract(pose_enc, depth, H, W), {
        "executed_steps": int(stop.get("executed_steps", 0)),
        "stop_steps": [int(x) for x in stop.get("passes", [])],
        "signals": [float(x) for x in stop.get("signals", [])],
    }


def configure_schedule(torch_model, args, use_me: bool):
    if torch_model is None:
        return
    if use_me:
        from loopmap.models.memory_efficient_inference import (
            MemoryEfficientInference,
        )

        torch_model.model.memory_efficient_inference = MemoryEfficientInference(
            chunk_tokens=args.chunk_tokens,
            host_offload_above_patches=(
                None
                if args.host_offload_above_patches < 0
                else args.host_offload_above_patches
            ),
            quantize_weights=False,
        )
    else:
        torch_model.model.memory_efficient_inference = None


# ------------------------------------------------------------------ report


def arm_summary(rows, arm):
    ok_rows = [r for r in rows if r["metrics"][arm] is not None]
    out = {"metrics": {}, "kstop": None}
    if not ok_rows:
        return out
    for m in METRICS:
        vals = [
            r["metrics"][arm][m]
            for r in ok_rows
            if r["metrics"][arm][m] is not None
        ]
        finite = [v for v in vals if np.isfinite(v)]
        out["metrics"][m] = float(np.mean(finite)) if finite else None
    stops = [r["kstop"][arm] for r in ok_rows if r["kstop"][arm] is not None]
    if stops:
        out["kstop"] = {
            "mean": float(np.mean(stops)),
            "median": float(statistics.median(stops)),
            "min": int(min(stops)),
            "max": int(max(stops)),
            "n": len(stops),
        }
    return out


def aggregate_views(per_view, arm):
    """Paper aggregation: average sets per view count, then view counts."""
    per_metric = {}
    for nv in sorted(per_view):
        s = arm_summary(per_view[nv]["rows"], arm)
        for m, v in s["metrics"].items():
            if v is not None:
                per_metric.setdefault(m, []).append(v)
    return {
        m: float(np.mean(v))
        for m, v in per_metric.items()
        if any(x is not None for x in v)
    }


def kstop_summary_across_views(per_view, arms):
    """Overall stopping statistics pooled over every scored set."""
    out = {}
    for arm in arms:
        stops = []
        for nv in sorted(per_view):
            for r in per_view[nv]["rows"]:
                if (
                    r["metrics"][arm] is not None
                    and r["kstop"][arm] is not None
                ):
                    stops.append(r["kstop"][arm])
        if not stops:
            continue
        entry = {
            "mean": float(np.mean(stops)),
            "median": float(statistics.median(stops)),
            "min": int(min(stops)),
            "max": int(max(stops)),
            "n": len(stops),
        }
        if "torch" in arms and arm != "torch":
            pairs = [
                (r["kstop"]["torch"], r["kstop"][arm])
                for nv in sorted(per_view)
                for r in per_view[nv]["rows"]
                if r["metrics"]["torch"] is not None
                and r["metrics"][arm] is not None
                and r["kstop"]["torch"] is not None
                and r["kstop"][arm] is not None
            ]
            diffs = [b - a for a, b in pairs]
            entry["equal_vs_torch"] = sum(1 for d in diffs if d == 0)
            entry["n_vs_torch"] = len(diffs)
            entry["diff_hist"] = {
                str(k): int(v)
                for k, v in sorted(
                    ((k, diffs.count(k)) for k in set(diffs)),
                    key=lambda kv: kv[0],
                )
            }
        out[arm] = entry
    return out


def sha256_file(path: Path):
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_provenance(path: Path):
    head = dirty = None
    try:
        rev = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if rev.returncode == 0:
            head = rev.stdout.strip()
        st = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    return {"head": head, "dirty": dirty}


def collect_provenance(args, cpp_arms):
    env = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(("LOOPMAP_", "GGML_"))
    }
    binaries = {}
    for name, arm in sorted(cpp_arms.items()):
        cli = Path(arm["cli"])
        binaries[name] = {
            "path": str(cli),
            "device": arm["device"],
            "sha256": sha256_file(cli),
        }
    gguf = Path(args.gguf)
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
            "torch": torch.__version__,
        },
        "repo_git": git_provenance(REPO),
        "ggml_git": git_provenance(CPP / "third_party" / "ggml"),
        "gguf": {"path": str(gguf), "sha256": sha256_file(gguf)},
        "cpp_binaries": binaries,
        "env": env,
        "control_arms": {
            "cuda_me_fa_f32acc": (
                os.environ.get("LOOPMAP_NO_CUDA_ME_FA_F32ACC") is None
            ),
            "vk_me_fa_acc32": (
                os.environ.get("LOOPMAP_NO_FA_ACC32") is None
                and os.environ.get("LOOPMAP_NO_VK_ME_FA_ACC32") is None
            ),
        },
    }


def write_markdown(
    args, arms, per_view, final, ks_final, failures, out, provenance=None
):
    arms_cols = list(arms)
    if "torch" in arms:
        arms_cols += [f"\\|{a} − torch\\|" for a in arms if a != "torch"]
    pipeline_note = {
        "eth3d": "upstream ETH3DWAI semantics (depth modality, no nan_to_num)",
        "scannetppv2": "upstream ScanNetPPWAI semantics (rendered_depth, "
        "nan_to_num)",
        "tav2_wb": "upstream TartanAirV2WBWAI semantics (depth + "
        "pred_mask/moge2, nan_to_num + 95th-percentile outlier zeroing, "
        "non-ambiguous mask applied to GT depth and carried through "
        "crop/resize)",
    }.get(
        args.dataset_kind,
        "upstream WAI class semantics for this dataset profile",
    )
    lines = [
        f"# LoopMap — TDX-style {args.dataset} multi-view benchmark",
        "",
        f"Dataset: `{args.dataset}` ({', '.join(args.scenes)}), dense GT, "
        f"resolution {args.resolution}, official MapAnything random-walk "
        f"covisibility sampling (seed 777, covisibility_thres "
        f"{args.covisibility_thres:g}, transform imgnorm); dataset pipeline "
        f"`{args.dataset_kind}` ({pipeline_note}).",
        "",
        f"View counts {args.views}, {args.sets_per_pair} set(s) per "
        f"(scene, count) pair; paper view-count rule: >= "
        f"{args.min_scene_fraction:g} of scenes must have enough frames. "
        "Aggregation follows the paper: sets are averaged inside a view "
        "count, then the view counts are averaged with equal weight.",
        "",
        "Arms: torch = `LoopMap.forward` ("
        + ("f32, autocast disabled" if args.torch_f32 else "bf16 autocast")
        + f", matmul TF32 {'on' if args.torch_tf32 else 'off'}, "
        + ("fixed steps" if args.no_adaptive else "default adaptive stopping")
        + "); C++ = `loopmap-cli` on the identical frames, profile = "
        + (
            "fast (--no-f32-accuracy)"
            if args.cpp_fast
            else "parity (exact f32)"
        ),
        f"tier = `{Path(args.gguf).name}`, stopping = "
        + (
            f"fixed {args.max_steps} passes (--no-adaptive)"
            if args.no_adaptive
            else "default (cutoff 0.2, patience 1, max 32 passes)"
        )
        + f", memory-efficient = view counts {sorted(args.me_views)} "
        f"(chunk_tokens {args.chunk_tokens}, "
        f"host_offload_above_patches {args.host_offload_above_patches}; both "
        "arms switch schedule together).",
        "",
        "## Aggregate (paper-style, equal weight per view count)",
        "",
        "| metric | " + " | ".join(arms_cols) + " |",
        "|" + "---|" * (1 + len(arms_cols)),
    ]
    for m in METRICS:
        cells = []
        for a in arms:
            v = final.get(a, {}).get(m)
            cells.append("–" if v is None else f"{v:.4f}")
        if "torch" in arms:
            for a in arms:
                if a == "torch":
                    continue
                vt = final.get("torch", {}).get(m)
                va = final.get(a, {}).get(m)
                cells.append(
                    "–" if vt is None or va is None else f"{abs(va - vt):.4f}"
                )
        lines.append(f"| {m} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "`metric_scale_abs_rel` is N/A on both sides: LoopMap has no "
        "metric-scale head. All seven continuous metrics and the three "
        "pose-AUC thresholds above are the paper's dense-geometry / pose "
        "metric set.",
        "",
        "## K_stop (iteration count, pooled over all scored sets)",
        "",
        "| arm | n | mean | median | min–max | equal to torch | "
        "diff histogram |",
        "|---|---|---|---|---|---|---|",
    ]
    for a in arms:
        e = ks_final.get(a)
        if not e:
            continue
        eq = (
            f"{e['equal_vs_torch']}/{e['n_vs_torch']}"
            if "equal_vs_torch" in e
            else "–"
        )
        hist = json.dumps(e.get("diff_hist", {}), separators=(",", ":"))
        lines.append(
            f"| {a} | {e['n']} | {e['mean']:.3f} | {e['median']:.1f} | "
            f"{e['min']}–{e['max']} | {eq} | {hist if a != 'torch' else '–'} |"
        )

    lines += [
        "",
        "## Per view count",
        "",
        "| views | arm | scored | failures | "
        + " | ".join(METRICS)
        + " | K_stop mean | K_stop equal to torch |",
        "|" + "---|" * (4 + len(METRICS) + 2),
    ]
    for nv in sorted(per_view):
        pv = per_view[nv]
        torch_stops = [
            r["kstop"].get("torch")
            for r in pv["rows"]
            if r["metrics"].get("torch") is not None
            and r["kstop"].get("torch") is not None
        ]
        for a in arms:
            s = arm_summary(pv["rows"], a)
            scored = sum(1 for r in pv["rows"] if r["metrics"][a] is not None)
            cells = [str(nv), a, str(scored), str(failures[str(nv)][a])]
            for m in METRICS:
                v = s["metrics"].get(m)
                cells.append("–" if v is None else f"{v:.4f}")
            cells.append(
                "–" if s["kstop"] is None else f"{s['kstop']['mean']:.2f}"
            )
            if a == "torch":
                eq_cell = "–"
            else:
                stops = [
                    r["kstop"][a]
                    for r in pv["rows"]
                    if r["metrics"][a] is not None and r["kstop"][a] is not None
                ]
                if stops and torch_stops and len(stops) == len(torch_stops):
                    n_eq = sum(
                        1
                        for x, y in zip(torch_stops, stops, strict=True)
                        if x == y
                    )
                    eq_cell = f"{n_eq}/{len(stops)}"
                else:
                    eq_cell = "–"
            cells.append(eq_cell)
            lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "Provenance: per-set metrics and K_stop live in the companion JSON "
        "(`.json`). The source data is the official MapAnything benchmarking "
        "HuggingFace dataset (`facebook/map-anything-benchmarking`), WAI "
        "format, processed with the upstream dataset pipeline for this "
        "dataset; the paper's exact view-selection algorithm and the WAI "
        "benchmark releases for the other 20 TDX datasets are not published, "
        "so individual image sets and the 23-dataset aggregate cannot be "
        "reproduced from this repo alone. Every arm receives the exact same "
        "paired frames for each set.",
    ]
    if provenance:
        head = (provenance.get("repo_git") or {}).get("head") or "unknown"
        bins = (
            ", ".join(
                f"{name}=`{Path(info['path']).name}`"
                + (
                    f" sha256 `{info['sha256'][:12]}`"
                    if info.get("sha256")
                    else " sha256 unavailable"
                )
                for name, info in sorted(
                    provenance.get("cpp_binaries", {}).items()
                )
            )
            or "none"
        )
        gguf_info = provenance.get("gguf") or {}
        gguf_hash = gguf_info.get("sha256")
        env = provenance.get("env") or {}
        env_txt = (
            ", ".join(f"`{k}={v}`" for k, v in env.items()) if env else "none"
        )
        arms_txt = ", ".join(
            f"{k}={v}"
            for k, v in sorted((provenance.get("control_arms") or {}).items())
        )
        lines += [
            "",
            f"Run provenance: {provenance.get('timestamp_utc')}; git HEAD "
            f"`{head[:12]}` (dirty="
            f"{provenance.get('repo_git', {}).get('dirty')} repo, ggml="
            f"{provenance.get('ggml_git', {}).get('dirty')}); "
            f"C++ {bins}; GGUF `{Path(gguf_info.get('path', '')).name}` "
            + (
                f"sha256 `{gguf_hash[:12]}`"
                if gguf_hash
                else "sha256 unavailable"
            )
            + f"; env overrides: {env_txt}; control arms: {arms_txt}.",
        ]
    skipped = getattr(args, "skipped_views", None) or {}
    if skipped:
        lines += [
            "",
            "Skipped view counts (paper rule): "
            + ", ".join(
                f"{k} ({v['reason']})" for k, v in sorted(skipped.items())
            ),
        ]
    out.write_text("\n".join(lines) + "\n")


# -------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eth3d")
    ap.add_argument(
        "--data-root",
        default=str(CPP / "data" / "map-anything-benchmarking" / "eth3d"),
    )
    ap.add_argument(
        "--metadata-dir",
        default=str(CPP / "data" / "map-anything-benchmarking" / "metadata"),
    )
    ap.add_argument(
        "--scene-list-name",
        default="",
        help="metadata/test/<name>.npy; default from the dataset profile",
    )
    ap.add_argument("--scenes", default="all")
    ap.add_argument(
        "--dataset-kind",
        default="",
        help="upstream dataset pipeline: eth3d | scannetppv2 | tav2_wb "
        "(default from --dataset)",
    )
    ap.add_argument(
        "--depth-modality",
        default="",
        help="WAI frame modality holding dense GT depth; default from the "
        "dataset profile (ScanNet++ v2 uses rendered_depth)",
    )
    ap.add_argument(
        "--resolution",
        default="",
        help="WxH; default from the upstream MapAnything dataset profile "
        "(ETH3D/ScanNet++ 512x336, TAv2-WB 512x512)",
    )
    ap.add_argument(
        "--covisibility-thres",
        type=float,
        default=-1.0,
        help="covisibility threshold; default from the dataset profile "
        "(ETH3D 0.025, ScanNet++/TAv2 0.25)",
    )
    ap.add_argument(
        "--min-scene-fraction",
        type=float,
        default=1.0 / 3.0,
        help="paper view-count rule: evaluate a view count only when at least "
        "this fraction of benchmark scenes have enough frames (0 disables)",
    )
    ap.add_argument("--views", default=",".join(str(v) for v in VIEW_COUNTS))
    ap.add_argument("--sets-per-pair", type=int, default=SETS_PER_PAIR)
    ap.add_argument("--max-sets", type=int, default=0)
    ap.add_argument(
        "--ckpt", default=str(CPP / "models/pytorch/loopmap/model.safetensors")
    )
    ap.add_argument("--gguf", default=str(CPP / "models/gguf/loopmap-f16.gguf"))
    ap.add_argument(
        "--cuda-cli", default=str(CPP / "build-cuda/bin/loopmap-cli")
    )
    ap.add_argument(
        "--vulkan-cli", default=str(CPP / "build-vulkan/bin/loopmap-cli")
    )
    ap.add_argument("--arms", default="torch,cpp-cuda,cpp-vulkan")
    ap.add_argument("--cpp-fast", action="store_true")
    ap.add_argument(
        "--torch-f32",
        action="store_true",
        help="disable torch bf16 autocast (f32 reference arm)",
    )
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument(
        "--no-adaptive",
        action="store_true",
        help="fixed --max-steps passes on both arms (C++ --no-adaptive; "
        "torch AdaptiveStoppingConfig(cutoff=0))",
    )
    ap.add_argument(
        "--torch-tf32",
        dest="torch_tf32",
        action="store_true",
        default=False,
        help="allow TF32 for torch FP32 matmuls (the timing recipe). Default "
        "is OFF, matching the paper's FP32 ops, torch's own default and the "
        "C++ fast/parity policy.",
    )
    ap.add_argument(
        "--torch-no-tf32",
        dest="torch_tf32",
        action="store_false",
    )
    ap.add_argument(
        "--me-views",
        default="16,24,32,48,64,96,128",
        help="view counts where BOTH arms run the chunked memory-efficient "
        "schedule (same chunk_tokens on both sides)",
    )
    ap.add_argument("--chunk-tokens", type=int, default=8192)
    ap.add_argument(
        "--host-offload-above-patches",
        type=int,
        default=-1,
        help="-1 = off (both arms); >=0 enables offload above this patch "
        "count on both sides",
    )
    ap.add_argument(
        "--out",
        default=str(CPP / "benchmarks/results/bench_tdx_wai.md"),
    )
    args = ap.parse_args()

    if args.max_steps < 0:
        raise SystemExit("--max-steps must be >= 0")
    if args.no_adaptive and args.max_steps < 1:
        raise SystemExit(
            "--no-adaptive requires --max-steps N >= 1: with max_steps 0 the "
            "torch arm would keep default adaptive stopping while the C++ "
            "--no-adaptive arm runs the fixed default budget"
        )

    torch.manual_seed(777)
    np.random.seed(777)
    torch.backends.cuda.matmul.allow_tf32 = bool(args.torch_tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.torch_tf32)

    prof = dict(DATASET_PROFILES.get(args.dataset, DEFAULT_PROFILE))
    args.dataset_kind = args.dataset_kind or prof["kind"]
    args.dataset_name = prof.get("dataset_name", "")
    args.dataset_is_synthetic = bool(prof.get("is_synthetic", False))
    args.depth_modality = args.depth_modality or prof["depth_modality"]
    args.resolution = args.resolution or prof["resolution"]
    if args.covisibility_thres < 0:
        args.covisibility_thres = prof["covisibility_thres"]
    if args.min_scene_fraction < 0:
        raise SystemExit("--min-scene-fraction must be >= 0")
    if args.sets_per_pair < 1:
        raise SystemExit("--sets-per-pair must be >= 1")

    arms_requested = [a for a in args.arms.split(",") if a]
    view_counts = [int(v) for v in args.views.split(",") if v]
    args.me_views = {int(v) for v in args.me_views.split(",") if v}
    data_root = Path(args.data_root)
    args.scene_list_name = (
        args.scene_list_name
        or prof["scene_list"]
        or f"{args.dataset}_scene_list_test.npy"
    )
    if args.scenes == "all":
        dirs = sorted(
            p.name
            for p in data_root.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )
        scene_list_path = (
            Path(args.metadata_dir) / "test" / args.scene_list_name
        )
        if scene_list_path.exists():
            official = [
                str(x) for x in np.load(scene_list_path, allow_pickle=True)
            ]
            present = set(dirs)
            all_scenes = [s for s in official if s in present]
            missing = [s for s in official if s not in present]
            if missing:
                print(
                    f"note: {len(missing)} of {len(official)} official "
                    f"scene(s) in {scene_list_path.name} are not downloaded: "
                    + ", ".join(missing[:8])
                    + (" ..." if len(missing) > 8 else ""),
                    flush=True,
                )
        else:
            all_scenes = dirs
    else:
        all_scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    if not all_scenes:
        raise SystemExit("no scenes found")
    counts = scene_frame_counts(data_root, all_scenes)
    print(
        f"{len(all_scenes)} scenes, frames {min(counts.values())}-"
        f"{max(counts.values())}: "
        + ", ".join(f"{s}={counts[s]}" for s in all_scenes),
        flush=True,
    )

    arms = []
    for a in arms_requested:
        if a == "torch":
            arms.append("torch")
        elif a in ("cpp", "cpp-cuda"):
            arms.append("cpp-cuda")
        elif a == "cpp-vulkan":
            arms.append("cpp-vulkan")
        else:
            raise SystemExit(f"unknown arm {a}")
    cpp_arms = {}
    if "cpp-cuda" in arms:
        cpp_arms["cpp-cuda"] = {
            "name": "cpp-cuda",
            "cli": args.cuda_cli,
            "device": "cuda",
        }
    if "cpp-vulkan" in arms:
        cpp_arms["cpp-vulkan"] = {
            "name": "cpp-vulkan",
            "cli": args.vulkan_cli,
            "device": "vulkan",
        }
    for arm in cpp_arms.values():
        if not Path(arm["cli"]).is_file():
            raise SystemExit(f"missing CLI: {arm['cli']}")

    torch_model = (
        LoopMapTorchWrapper(
            args.ckpt,
            bool(args.torch_f32),
            args.max_steps,
            fixed_steps=bool(args.no_adaptive),
        )
        if "torch" in arms
        else None
    )
    if torch_model is not None:
        # Keep the GPU free while the out-of-process C++ arms run: the torch
        # model stays on the host between its own forward passes.
        torch_model.model.cpu()
        torch.cuda.empty_cache()

    per_view: dict[int, dict] = {}
    failures: dict[str, dict[str, int]] = {}
    skipped_views: dict[str, dict] = {}
    args.scenes = all_scenes
    min_scenes = max(1, math.ceil(args.min_scene_fraction * len(all_scenes)))

    for nv in view_counts:
        use_me = nv in args.me_views
        args.cpp_memory_efficient = use_me
        configure_schedule(torch_model, args, use_me)
        scenes = [s for s in all_scenes if counts[s] >= nv]
        if not scenes:
            print(f"  {nv} views: no scene has enough frames, skipping")
            skipped_views[str(nv)] = {"reason": "no scene has enough frames"}
            continue
        if len(scenes) < min_scenes:
            print(
                f"  {nv} views: only {len(scenes)}/{len(all_scenes)} scenes "
                f"have enough frames (< {args.min_scene_fraction:g} rule -> "
                f"{min_scenes}); skipping"
            )
            skipped_views[str(nv)] = {
                "reason": "fewer than min-scene-fraction of scenes",
                "scenes_with_enough_frames": len(scenes),
                "min_scenes": min_scenes,
            }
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
            f"  {nv} views: {len(scenes)} scenes x {args.sets_per_pair} sets "
            f"= {len(loader)} sets (running {total}), "
            f"schedule={'ME' if use_me else 'plain'}",
            flush=True,
        )
        rows = []
        n_fail = {a: 0 for a in arms}
        t0 = time.time()
        for it, batch in enumerate(loader):
            if it >= total:
                break
            n_views = len(batch)
            scene = batch[0].get("label")
            if isinstance(scene, (list, tuple)):
                scene = scene[0]
            instances = [
                str(v["instance"][0])
                if isinstance(v.get("instance"), (list, tuple))
                else str(v.get("instance"))
                for v in batch
            ]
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
            batch_keys = []
            for view in batch:
                for k in list(view.keys()):
                    if k not in ignore:
                        batch_keys.append((view, k))

            row = {
                "set": it,
                "scene": str(scene),
                "instances": instances,
                "metrics": {a: None for a in arms},
                "kstop": {a: None for a in arms},
                "signals": {a: None for a in arms},
                "error": {},
            }

            # C++ arms first: their processes exit and release the device
            # before torch allocates anything for this set.
            for a in arms:
                if a not in cpp_arms:
                    continue
                try:
                    preds, stop = cpp_arm_predictions(batch, cpp_arms[a], args)
                    row["metrics"][a] = dense_metrics(batch, preds, n_views)
                    row["kstop"][a] = stop["executed_steps"]
                    row["stop_steps"] = row.get("stop_steps", {})
                    row["stop_steps"][a] = stop["stop_steps"]
                    row["signals"][a] = stop.get("signals", [])
                    del preds
                except Exception as exc:  # noqa: BLE001
                    print(f"    {a} FAILED on set {it}: {exc}", flush=True)
                    row["error"][a] = str(exc)[-400:]
                    n_fail[a] += 1
            if torch_model is not None:
                torch_model.model.cuda()
                for view, k in batch_keys:
                    view[k] = view[k].cuda(non_blocking=True)
                try:
                    with torch.no_grad():
                        preds = torch_model(batch)
                    row["metrics"]["torch"] = dense_metrics(
                        batch, preds, n_views
                    )
                    row["kstop"]["torch"] = torch_model.last_stop[
                        "executed_steps"
                    ]
                    row["stop_steps"] = row.get("stop_steps", {})
                    row["stop_steps"]["torch"] = torch_model.last_stop[
                        "stop_steps"
                    ]
                    row["signals"]["torch"] = torch_model.last_stop.get(
                        "signals", []
                    )
                    del preds
                except Exception as exc:  # noqa: BLE001
                    print(f"    torch FAILED on set {it}: {exc}", flush=True)
                    row["error"]["torch"] = str(exc)[-400:]
                    n_fail["torch"] += 1
                finally:
                    torch_model.model.cpu()
                    for view, k in batch_keys:
                        view[k] = view[k].cpu()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            rows.append(row)
            stop_txt = " ".join(
                f"{a}={row['kstop'][a]}" for a in arms if row["kstop"][a] != 0
            )
            print(
                f"    [{it + 1}/{total}] {scene} S={n_views} {stop_txt} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
        per_view[nv] = {
            "scenes": scenes,
            "sets": total,
            "schedule": "memory-efficient" if use_me else "plain",
            "rows": rows,
        }
        failures[str(nv)] = n_fail
        print(
            f"  {nv} views done in {time.time() - t0:.0f}s, failures {n_fail}",
            flush=True,
        )

    final = {a: aggregate_views(per_view, a) for a in arms}
    ks_final = kstop_summary_across_views(per_view, arms)
    args.skipped_views = skipped_views
    provenance = collect_provenance(args, cpp_arms)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_markdown(
        args, arms, per_view, final, ks_final, failures, out, provenance
    )
    payload = {
        "dataset": args.dataset,
        "dataset_kind": args.dataset_kind,
        "covisibility_thres": args.covisibility_thres,
        "min_scene_fraction": args.min_scene_fraction,
        "skipped_views": skipped_views,
        "data_root": str(data_root),
        "scenes": all_scenes,
        "frame_counts": counts,
        "resolution": args.resolution,
        "views": view_counts,
        "sets_per_pair": args.sets_per_pair,
        "arms": arms,
        "gguf": args.gguf,
        "cpp_fast": bool(args.cpp_fast),
        "torch_f32": bool(args.torch_f32),
        "torch_tf32": bool(args.torch_tf32),
        "no_adaptive": bool(args.no_adaptive),
        "max_steps": args.max_steps,
        "me_views": sorted(args.me_views),
        "chunk_tokens": args.chunk_tokens,
        "host_offload_above_patches": args.host_offload_above_patches,
        "aggregation": (
            "sets averaged inside each view count, then view counts averaged "
            "with equal weight (paper protocol)"
        ),
        "provenance": provenance,
        "final": final,
        "kstop_final": ks_final,
        "failures": failures,
        "per_view": {
            str(nv): {
                "scenes": pv["scenes"],
                "sets": pv["sets"],
                "schedule": pv["schedule"],
                "rows": pv["rows"],
            }
            for nv, pv in per_view.items()
        },
    }
    json_out = out.with_suffix(".json")
    json_out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out} and {json_out}")


if __name__ == "__main__":
    main()
