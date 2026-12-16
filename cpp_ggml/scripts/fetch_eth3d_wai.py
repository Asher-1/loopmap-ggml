#!/usr/bin/env python3
"""Fetch the official MapAnything ETH3D benchmarking data (WAI format).

The reconstruction comparison and the multi-view benchmark used to read the
ETH3D WAI scenes straight out of a sibling MultiViewRecon checkout, which
made them impossible to run without that external repository. This script
downloads the same data into a directory this repository owns.

It is a thin wrapper over the official
`data_processing/download_and_extract_benchmarking_data.py`: that script calls
`snapshot_download` on the whole `facebook/map-anything-benchmarking`
dataset repo (ETH3D + ScanNet++V2 + TartanAirV2-WB), while here only the 13
ETH3D scene zips are fetched, because ETH3D is the dataset the LoopMap gates
and benchmarks use. Nothing about the data itself differs.

Usage:
  python3 scripts/fetch_eth3d_wai.py                 # default location
  python3 scripts/fetch_eth3d_wai.py --output-dir /data/eth3d_wai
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


def extract(zip_path: Path, target_root: Path) -> None:
    # The zips are flat per scene (courtyard.zip -> courtyard/...), so the
    # target is the parent of the `eth3d/` directory the zips live in.
    target = target_root / zip_path.parent.name
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--output-dir",
        default=str(CPP / "data" / "map-anything-benchmarking"),
        help="where the zips are downloaded and extracted",
    )
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument(
        "--keep-zips",
        action="store_true",
        help="keep the .zip files after extraction",
    )
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"downloading eth3d/* from {HF_REPO_ID} -> {out}")
    snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        local_dir=str(out),
        allow_patterns=["eth3d/*.zip", "README.md"],
        max_workers=args.num_workers,
    )

    zips = sorted(out.rglob("*.zip"))
    print(f"extracting {len(zips)} scene archives")
    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        list(ex.map(lambda z: extract(z, out), zips))

    if not args.keep_zips:
        for z in zips:
            z.unlink()

    scenes = sorted(p.name for p in (out / "eth3d").iterdir() if p.is_dir())

    # The dataset loader also needs `<metadata>/test/eth3d_scene_list_test.npy`.
    # That file is not part of the HuggingFace benchmarking repo (the official
    # configs point `mapanything_dataset_metadata_dir` at an internal path); it
    # is nothing but the sorted list of scene directory names, so it is
    # regenerated here from what was actually extracted instead of being
    # copied out of another repository's data directory.
    meta_dir = out / "metadata" / "test"
    meta_dir.mkdir(parents=True, exist_ok=True)
    np.save(
        meta_dir / "eth3d_scene_list_test.npy", np.array(scenes, dtype=object)
    )

    print(f"done: {len(scenes)} scenes under {out / 'eth3d'}")
    print("  " + ", ".join(scenes))
    print(f"metadata written: {meta_dir / 'eth3d_scene_list_test.npy'}")


if __name__ == "__main__":
    main()
