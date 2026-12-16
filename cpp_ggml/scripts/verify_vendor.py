#!/usr/bin/env python3
"""Prove `scripts/vendor/mapanything_min` is a drop-in for the submodule.

Runs these checks and prints one verdict:

  surface               every symbol the benchmark scripts import exists in the
                        vendored package
  metrics / geometry /  every vendored function vs upstream, on random inputs,
  cropping              bit-for-bit
  image_normalizations  the inlined uniception table vs the installed package
  wai_min               the rewritten WAI reader vs upstream `utils.wai.core`
                        on the real ETH3D scenes (scene_meta / mmap / frame)

Only `surface` survives the submodule's removal. The rest need
`third_party/mapanything-src` to still be checked out, because they diff
against it; once it is gone this script says so instead of half-running.

Usage:
  python3 scripts/verify_vendor.py [--data-root .../eth3d] [--frames 3]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

CPP = Path(__file__).resolve().parent.parent
SRC = Path(
    os.environ.get(
        "LOOPMAP_MAPANYTHING_SRC", str(CPP / "third_party" / "mapanything-src")
    )
)
sys.path.insert(0, str(CPP / "scripts" / "vendor"))
sys.path.insert(0, str(SRC))

FAILURES: list[str] = []

# Exactly what the four consumers import; nothing else is vendored.
SURFACE = {
    "metrics": [
        "calculate_auc_np",
        "evaluate_ate",
        "l2_distance_of_unit_ray_directions_to_angular_error",
        "m_rel_ae",
        "se3_to_relative_pose_error",
        "thresh_inliers",
    ],
    "geometry": [
        "convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap",
        "convert_z_depth_to_depth_along_ray",
        "depthmap_to_camera_frame",
        "geotrf",
        "get_rays_in_camera_frame",
        "inv",
        "normalize_multiple_pointclouds",
        "quaternion_to_rotation_matrix",
    ],
    "cropping": ["crop_resize_if_necessary"],
    "easy_dataset": ["ResizedDataset"],
    "eth3d": ["ETH3DWAI"],
    "benchmark_metrics": ["get_all_info_for_metric_computation"],
    "wai_min": ["load_data", "load_frame"],
}


def check(name: str, ok: bool, detail: str = "") -> None:
    tail = f"  {detail}" if detail else ""
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{tail}")
    if not ok:
        FAILURES.append(name)


def same(a, b) -> bool:
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return (
            a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
        )
    return type(a) is type(b) and a == b


def same_result(a, b) -> bool:
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(
            same(x, y) for x, y in zip(a, b, strict=True)
        )
    return same(a, b)


def same_dict(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    return all(same(a[k], b[k]) for k in a)


def check_surface() -> None:
    print("surface (what the benchmark scripts import)")
    import importlib

    for mod, names in SURFACE.items():
        try:
            m = importlib.import_module(f"mapanything_min.{mod}")
        except Exception as e:  # noqa: BLE001
            check(f"import {mod}", False, f"{type(e).__name__}: {e}")
            continue
        missing = [n for n in names if not hasattr(m, n)]
        check(f"{mod}: {len(names)} symbols", not missing, f"missing {missing}")


def _inputs():
    g = torch.Generator().manual_seed(0)
    rng = np.random.default_rng(0)
    n = 4096
    gt_np = rng.random((n, 3)).astype(np.float32) * 4 + 0.1
    noise = rng.standard_normal((n, 3)).astype(np.float32)
    pred_np = gt_np * (1 + 0.05 * noise)
    mask_np = rng.random(n) > 0.2
    norm = torch.nn.functional.normalize
    quats = norm(torch.randn(64, 4, generator=g), dim=-1)
    rot = norm(torch.randn(16, 3, 3, generator=g), dim=-1)
    se3 = torch.eye(4).repeat(8, 1, 1) + 0.01 * torch.randn(
        8, 4, 4, generator=g
    )
    se3[:, 3] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    return {
        "gt_np": gt_np,
        "pred_np": pred_np,
        "mask_np": mask_np,
        "quats": quats,
        "rot": rot,
        "se3": se3,
        "traj": [
            torch.eye(4) + 0.01 * torch.randn(4, 4, generator=g)
            for _ in range(12)
        ],
        "r_err": np.abs(rng.standard_normal(512)) * 30,
        "t_err": np.abs(rng.standard_normal(512)) * 30,
        "half": torch.rand(64, generator=g) * 0.5,
        "pts": [torch.randn(2, 8, 16, 3, generator=g) for _ in range(3)],
        "masks": [torch.rand(2, 8, 16, generator=g) > 0.3 for _ in range(3)],
        "img": (rng.random((97, 131, 3)) * 255).astype(np.uint8),
        "depth": (rng.random((97, 131)) * 10).astype(np.float32),
        "K": np.array(
            [[120.0, 0.0, 65.0], [0.0, 118.0, 48.0], [0.0, 0.0, 1.0]]
        ),
        "K_b": torch.tensor(
            [[[120.0, 0.0, 12.0], [0.0, 118.0, 8.0], [0.0, 0.0, 1.0]]]
        ),
        "depth_b": torch.rand(1, 16, 24, generator=g) * 5 + 0.5,
        "rays": torch.nn.functional.normalize(
            torch.randn(1, 16, 24, 3, generator=g), dim=-1
        ),
    }


def check_metrics() -> None:
    print("metrics (vendored vs upstream, random inputs)")
    import mapanything.utils.metrics as up
    from mapanything_min import metrics as mine

    d = _inputs()
    cases = [
        (
            "thresh_inliers",
            lambda m: m.thresh_inliers(d["gt_np"], d["pred_np"], 1.03),
        ),
        (
            "thresh_inliers+mask",
            lambda m: m.thresh_inliers(
                d["gt_np"], d["pred_np"], 1.03, d["mask_np"]
            ),
        ),
        ("m_rel_ae", lambda m: m.m_rel_ae(d["gt_np"], d["pred_np"])),
        (
            "m_rel_ae+mask",
            lambda m: m.m_rel_ae(d["gt_np"], d["pred_np"], d["mask_np"]),
        ),
        (
            "valid_mean",
            lambda m: m.valid_mean(d["gt_np"][:, 0], d["mask_np"]),
        ),
        (
            "l2_rays_to_angular_error",
            lambda m: m.l2_distance_of_unit_ray_directions_to_angular_error(
                d["half"]
            ),
        ),
        ("mat_to_quat", lambda m: m.mat_to_quat(d["rot"])),
        (
            "standardize_quaternion",
            lambda m: m.standardize_quaternion(d["quats"].clone()),
        ),
        ("build_pair_index", lambda m: m.build_pair_index(7, 2)),
        ("evaluate_ate", lambda m: m.evaluate_ate(d["traj"], d["traj"])),
        (
            "calculate_auc_np",
            lambda m: m.calculate_auc_np(d["r_err"], d["t_err"], 30),
        ),
        (
            "rotation_angle",
            lambda m: m.rotation_angle(d["rot"], d["rot"], 16),
        ),
        (
            "translation_angle",
            lambda m: m.translation_angle(
                d["se3"][:, :3, 3], d["se3"][:, :3, 3] * 1.1, 8
            ),
        ),
        (
            "closed_form_inverse_se3",
            lambda m: m.closed_form_inverse_se3(d["se3"]),
        ),
        (
            "se3_to_relative_pose_error",
            lambda m: m.se3_to_relative_pose_error(d["se3"], d["se3"], 8),
        ),
    ]
    for name, fn in cases:
        try:
            a, b = fn(up), fn(mine)
        except Exception as e:  # noqa: BLE001
            check(name, False, f"{type(e).__name__}: {e}")
            continue
        check(name, same_result(a, b))


def check_geometry() -> None:
    print("geometry (vendored vs upstream, random inputs)")
    import mapanything.utils.geometry as up
    from mapanything_min import geometry as mine

    d = _inputs()
    # too long to spell inline; `format_contract` calls it by this name
    ray_to_pts = "convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap"
    cases = [
        ("inv", lambda m: m.inv(d["se3"])),
        ("geotrf", lambda m: m.geotrf(d["se3"][0], d["pts"][0].reshape(-1, 3))),
        (
            "quaternion_to_rotation_matrix",
            lambda m: m.quaternion_to_rotation_matrix(d["quats"]),
        ),
        (
            "normalize_multiple_pointclouds",
            lambda m: m.normalize_multiple_pointclouds(
                d["pts"], None, "avg_dis"
            ),
        ),
        (
            "normalize_multiple_pointclouds+masks",
            lambda m: m.normalize_multiple_pointclouds(
                d["pts"], d["masks"], "avg_dis"
            ),
        ),
        (
            "normalize_multiple_pointclouds+factor",
            lambda m: m.normalize_multiple_pointclouds(
                d["pts"], None, "avg_dis", True
            ),
        ),
        (
            "transform_pose_using_quats_and_trans_2_to_1",
            lambda m: m.transform_pose_using_quats_and_trans_2_to_1(
                d["quats"][:4],
                d["se3"][:4, :3, 3],
                d["quats"][4:8],
                d["se3"][4:8, :3, 3],
            ),
        ),
        # the four `format_contract` helpers, called the way the benchmark
        # script calls them
        (
            "depthmap_to_camera_frame",
            lambda m: m.depthmap_to_camera_frame(d["depth_b"], d["K_b"]),
        ),
        (
            "convert_z_depth_to_depth_along_ray",
            lambda m: m.convert_z_depth_to_depth_along_ray(
                d["depth_b"], d["K_b"]
            ),
        ),
        (
            "get_rays_in_camera_frame",
            lambda m: m.get_rays_in_camera_frame(
                d["K_b"], 16, 24, normalize_to_unit_sphere=True
            ),
        ),
        (
            "ray_dirs_depth_quats_to_pointmap",
            lambda m: getattr(m, ray_to_pts)(
                d["rays"],
                d["depth_b"].unsqueeze(-1),
                d["se3"][0, :3, 3],
                d["quats"][0],
            ),
        ),
    ]
    for name, fn in cases:
        try:
            a, b = fn(up), fn(mine)
        except Exception as e:  # noqa: BLE001
            check(name, False, f"{type(e).__name__}: {e}")
            continue
        check(name, same_result(a, b))


def check_cropping() -> None:
    print("cropping (vendored vs upstream, random inputs)")
    import mapanything.utils.cropping as up
    from mapanything_min import cropping as mine

    d = _inputs()
    cases = [
        (
            "crop_resize_if_necessary",
            lambda m: m.crop_resize_if_necessary(
                d["img"], (64, 96), d["depth"], d["K"], None
            ),
        ),
        (
            "camera_matrix_of_crop",
            lambda m: m.camera_matrix_of_crop(d["K"], (97, 131), (64, 96)),
        ),
        (
            "bbox_from_intrinsics_in_out",
            lambda m: m.bbox_from_intrinsics_in_out(
                d["K"], d["K"] * 0.8, (64, 96)
            ),
        ),
    ]
    for name, fn in cases:
        try:
            a, b = fn(up), fn(mine)
        except Exception as e:  # noqa: BLE001
            check(name, False, f"{type(e).__name__}: {e}")
            continue
        check(name, same_result(a, b))


def check_normalizations() -> None:
    print("image_normalizations (inlined vs uniception)")
    from mapanything_min.image_normalizations import (
        IMAGE_NORMALIZATION_DICT as mine,
    )
    from uniception.models.encoders.image_normalizations import (
        IMAGE_NORMALIZATION_DICT as up,
    )

    check("same keys", list(mine) == list(up))
    bad = [
        k
        for k in up
        if k not in mine
        or not torch.equal(mine[k].mean, up[k].mean)
        or not torch.equal(mine[k].std, up[k].std)
        or mine[k].mean.dtype != up[k].mean.dtype
    ]
    check("bit-identical mean/std/dtype", not bad, f"mismatched: {bad}")


def check_wai(data_root: Path, frames: int) -> None:
    print(f"wai_min (rewritten vs upstream, {data_root})")
    import mapanything.utils.wai.io as up_io
    from mapanything.utils.wai import core as up
    from mapanything_min import wai_min as mine

    # upstream reads EXR with cv2, whose wheel has OpenEXR compiled out; the
    # benchmark scripts have always patched it to imageio, so compare like with
    # like by patching upstream the same way.
    def _read_exr_imageio(fname, fmt="torch"):
        import imageio.v3 as iio

        data = iio.imread(str(fname)).astype(np.float32)
        return torch.from_numpy(data) if fmt == "torch" else data

    up_io._read_exr = _read_exr_imageio

    scenes = sorted(p.parent for p in data_root.glob("*/scene_meta.json"))
    if not scenes:
        check("scenes found", False, str(data_root))
        return
    check("scenes found", True, f"{len(scenes)} scenes")

    for scene in scenes:
        tag = scene.name
        meta_path = scene / "scene_meta.json"
        try:
            meta_up = up.load_data(meta_path, "scene_meta")
            meta_mine = mine.load_data(meta_path, "scene_meta")
        except Exception as e:  # noqa: BLE001
            check(f"{tag} scene_meta", False, f"{type(e).__name__}: {e}")
            continue
        check(f"{tag} scene_meta", same_dict(meta_up, meta_mine))

        npy = sorted((scene / "covisibility" / "v0").glob("*.npy"))
        if npy:
            try:
                a = np.asarray(up.load_data(npy[0], "mmap"))
                b = np.asarray(mine.load_data(npy[0], "mmap"))
                check(f"{tag} mmap", same(a, b), f"shape={a.shape}")
            except Exception as e:  # noqa: BLE001
                check(f"{tag} mmap", False, f"{type(e).__name__}: {e}")

        names = list(meta_up["frame_names"])
        idx = np.linspace(0, len(names) - 1, frames).astype(int)
        picks = [names[i] for i in idx]
        for name in picks:
            try:
                mods = ["image", "depth"]
                fa = up.load_frame(
                    scene, name, modalities=mods, scene_meta=meta_up
                )
                fb = mine.load_frame(
                    scene, name, modalities=mods, scene_meta=meta_mine
                )
            except Exception as e:  # noqa: BLE001
                check(f"{tag}/{name} frame", False, f"{type(e).__name__}: {e}")
                continue
            check(f"{tag}/{name} frame", same_dict(fa, fb))

        try:
            for fmt in ("torch", "np"):
                check(
                    f"{tag} intrinsics {fmt}",
                    same(
                        up.get_intrinsics(meta_up, names[0], fmt=fmt),
                        mine.get_intrinsics(meta_mine, names[0], fmt=fmt),
                    ),
                )
                check(
                    f"{tag} extrinsics {fmt}",
                    same(
                        up.get_extrinsics(meta_up, names[0], fmt=fmt),
                        mine.get_extrinsics(meta_mine, names[0], fmt=fmt),
                    ),
                )
            check(
                f"{tag} get_frame_index",
                same(
                    up.get_frame_index(meta_up, names[3]),
                    mine.get_frame_index(meta_mine, names[3]),
                ),
            )
        except Exception as e:  # noqa: BLE001
            check(f"{tag} camera accessors", False, f"{type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-root",
        type=Path,
        default=CPP / "data" / "map-anything-benchmarking" / "eth3d",
    )
    ap.add_argument("--frames", type=int, default=3, help="frames per scene")
    ap.add_argument("--skip-wai", action="store_true")
    args = ap.parse_args()

    check_surface()

    if not SRC.exists():
        print(
            f"\nupstream checkout not found at {SRC}\n"
            "the vendored package is the source of truth now, so there is "
            "nothing left to diff against; the remaining checks only run "
            "while the submodule is still checked out."
        )
        return 1 if FAILURES else 0

    check_metrics()
    check_geometry()
    check_cropping()
    check_normalizations()
    if not args.skip_wai:
        check_wai(args.data_root, args.frames)

    print()
    if FAILURES:
        print(f"RESULT: FAIL ({len(FAILURES)}): {FAILURES}")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
