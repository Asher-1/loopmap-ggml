#!/usr/bin/env python3
"""Fetch TartanAir v2 WB WAI scenes (paper TDX dataset) from Hugging Face.

`facebook/map-anything-benchmarking` hosts the WAI-format benchmarking data
for ETH3D, ScanNet++ v2 and TartanAir v2 WB. This downloads selected
`tav2_wb/<Scene>.zip` archives (default: the three scenes under 2 GB:
DesertGasStation, PolarSciFi, OldScandinavia), extracts them into the WAI
layout and writes the scene list the benchmark loader expects
(`metadata/test/tav2_wb_scene_list_test.npy`).

Usage:
  python3 scripts/fetch_tav2_wb_wai.py
  python3 scripts/fetch_tav2_wb_wai.py --scenes all
"""

from __future__ import annotations

import argparse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

HF_REPO_ID = "facebook/map-anything-benchmarking"
CPP = Path(__file__).resolve().parent.parent
DEFAULT_SCENES = ["DesertGasStation", "PolarSciFi", "OldScandinavia"]


def extract(zip_path: Path, target_root: Path) -> None:
    # zips are flat per scene (Scene/...), extracted under the parent so the
    # result is <out>/tav2_wb/<Scene>/...
    target = target_root / zip_path.parent.name
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--output-dir",
        default=str(CPP / "data" / "map-anything-benchmarking"),
        help="where the dataset is downloaded and extracted",
    )
    ap.add_argument(
        "--scenes",
        default=",".join(DEFAULT_SCENES),
        help="comma separated scene names, or 'all' for every tav2_wb zip",
    )
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument(
        "--keep-zips",
        action="store_true",
        help="keep the downloaded scene zips after extraction",
    )
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.scenes == "all":
        patterns = ["tav2_wb/*.zip", "README.md"]
    else:
        names = [s.strip() for s in args.scenes.split(",") if s.strip()]
        patterns = [f"tav2_wb/{n}.zip" for n in names] + ["README.md"]

    snapshot_download(
        HF_REPO_ID,
        repo_type="dataset",
        local_dir=str(out),
        allow_patterns=patterns,
        max_workers=args.num_workers,
    )
    zips = sorted((out / "tav2_wb").glob("*.zip"))
    print(f"extracting {len(zips)} scene archives")
    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        list(ex.map(lambda z: extract(z, out), zips))
    if not args.keep_zips:
        for z in zips:
            z.unlink()

    scenes = sorted(p.name for p in (out / "tav2_wb").iterdir() if p.is_dir())
    meta_dir = out / "metadata" / "test"
    meta_dir.mkdir(parents=True, exist_ok=True)
    np.save(
        meta_dir / "tav2_wb_scene_list_test.npy",
        np.array(scenes, dtype=object),
    )
    print(f"done: {len(scenes)} scenes under {out / 'tav2_wb'}")
    print("  " + ", ".join(scenes))
    print(f"metadata written: {meta_dir / 'tav2_wb_scene_list_test.npy'}")


if __name__ == "__main__":
    main()
