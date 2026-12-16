"""Minimal WAI reader for the ETH3D benchmark path.

Replaces ``mapanything.utils.wai.{core,io,camera,ops}`` (2093 lines upstream)
with only what ``ETH3DWAI._get_views`` actually reads:

    load_data(path, "scene_meta")   -> dict with a `frame_names` index
    load_data(path, "mmap")         -> np.memmap, shape parsed from the name
    load_frame(root, name,
               modalities=["image", "depth"]) -> extrinsics / intrinsics /
                                                 image / depth

Every ETH3D scene in ``data/map-anything-benchmarking/eth3d`` is PINHOLE with
exactly the ``image`` / ``depth`` frame modalities and one ``mmap`` scene
modality, so those four formats are all that is implemented. Everything else
upstream supports raises instead of silently returning something different:

    video modalities, interpolated (float) frame keys, regex modality
    patterns, OPENCV / OPENCV_FISHEYE cameras, yaml scene metas,
    numpy / ptz / sft / mesh / labeled_* / normals formats. Binary masks
    (the TAv2/ScanNet++ `pred_mask/moge2` modality) are supported and match
    upstream `_load_binary_mask` (PIL mode 1/L -> HxW bool).

``scripts/verify_wai_min.py`` diffs every function here against the upstream
implementation on the local ETH3D checkout; it must report bit-identical
output before this file is trusted.

Two deliberate choices, both matching what the landed benchmarks already did:

* EXR is read with imageio. Upstream uses cv2, whose pip wheel has OpenEXR
  compiled out (``OpenEXR codec is disabled``), so every benchmark script
  monkey-patched ``_read_exr`` to imageio before running. That patch is now
  the implementation rather than a runtime hack.
* JSON is read with orjson when it is importable, exactly like upstream's
  ``_load_readable_structured``, so parsed floats stay bit-identical.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision.io import decode_image

try:  # upstream prefers orjson; keep the same parser so floats match
    import orjson
except ImportError:  # pragma: no cover - exercised only without orjson
    orjson = None

DISTORTION_PARAM_KEYS = ["k1", "k2", "k3", "k4", "p1", "p2"]
_REGEX_CHARS = ".|*+?()[]{}^$\\"


def _read_exr(fname: str | Path, fmt: str = "torch", **kwargs: Any):
    """Read an EXR through imageio (see the module docstring)."""
    import imageio.v3 as iio

    data = iio.imread(str(fname)).astype(np.float32)
    if fmt == "torch":
        return torch.from_numpy(data)
    if fmt == "np":
        return data
    raise NotImplementedError(f"fmt not supported: {fmt}")


def _load_readable_structured(fname: str | Path, **kwargs: Any):
    """Upstream ``_load_readable_structured``, JSON branch only."""
    fname = Path(fname)
    if not fname.exists():
        raise FileNotFoundError(f"File does not exist: {fname}")
    if fname.suffix == ".json":
        with open(fname, mode="rb") as f:
            if orjson:
                return orjson.loads(f.read())
            return json.load(f)
    raise NotImplementedError(f"Readable format not supported: {fname.suffix}")


def _load_image(fname: str | Path, fmt: str = "torch", resize=None, **kwargs):
    if resize is None and fmt == "torch":
        return decode_image(str(fname)).float() / 255.0

    from PIL import Image

    with open(fname, "rb") as f:
        pil_image = Image.open(f)
        pil_image.load()
        if pil_image.mode not in ["RGB", "RGBA"]:
            raise OSError(
                f"Expected a RGB or RGBA image in {fname}, but instead found "
                f"an image with mode {pil_image.mode}"
            )
        if resize is not None:
            pil_image = pil_image.resize(resize)
        if fmt == "torch":
            arr = np.array(pil_image)
            return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        if fmt == "np":
            return np.array(pil_image, dtype=np.float32) / 255.0
        if fmt == "pil":
            return pil_image
    raise NotImplementedError(f"Image format not supported: {fmt}")


def _load_binary_mask(
    fname: str | Path,
    fmt: str = "torch",
    resize: tuple[int, int] | None = None,
    **kwargs,
):
    """Binary mask PNG (mode 1 or L) -> HxW bool tensor/array / PIL."""
    if fmt not in ["pil", "np", "torch"]:
        raise NotImplementedError(f"Image format not supported: {fmt}")
    from PIL import Image

    with open(fname, "rb") as f:
        pil_image = Image.open(f)
        pil_image.load()
        if pil_image.mode == "L":
            pil_image = pil_image.convert("1")
        elif pil_image.mode != "1":
            raise OSError(
                f"Expected a binary or grayscale image in {fname}, but "
                f"instead found an image with mode {pil_image.mode}"
            )
        if resize is not None:
            pil_image = pil_image.resize(resize)
        if fmt == "pil":
            return pil_image
        mask = np.array(pil_image, copy=True)
        return mask if fmt == "np" else torch.from_numpy(mask)


def _load_depth(fname: str | Path, fmt: str = "torch", **kwargs):
    data = _read_exr(fname, fmt)
    if fmt != "PIL" and data.ndim != 2:
        raise ValueError(
            f"Depth image needs to be 2D, but loaded: {data.shape}"
        )
    return data


def _load_mmap(fname: str | Path, **kwargs):
    """Memory-mapped float32 array; the shape is encoded in the file name."""
    shape_string = Path(Path(fname).name.split("--")[1]).stem
    shape = tuple(int(dim) for dim in shape_string.replace(",", "x").split("x"))
    with open(fname, "rb") as fid:
        return np.memmap(
            fid, dtype=np.float32, mode="r", shape=shape, offset=128
        )


def _load_scene_meta(fname: str | Path, **kwargs):
    scene_meta = _load_readable_structured(fname)
    # create the frame_name -> frame_idx mapping for efficient lookup
    scene_meta["frame_names"] = {
        frame["frame_name"]: frame_idx
        for frame_idx, frame in enumerate(scene_meta["frames"])
    }
    return scene_meta


_LOADERS = {
    "readable": _load_readable_structured,
    "scalar": _read_exr,
    "image": _load_image,
    "binary": _load_binary_mask,
    "depth": _load_depth,
    "mmap": _load_mmap,
    "scene_meta": _load_scene_meta,
}

# Upstream infers these six from the suffix; the rest of its table (numpy,
# ptz, sft, mesh, labeled_*) is not vendored here and raises instead.
_SUFFIX_FORMATS = {
    ".json": "readable",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".exr": "scalar",
}


def load_data(fname: str | Path, format_type: str | None = None, **kwargs: Any):
    if format_type is None:
        format_type = _SUFFIX_FORMATS.get(Path(fname).suffix)
        if format_type is None:
            raise ValueError(f"Cannot infer format for {fname}")
    try:
        loader = _LOADERS[format_type]
    except KeyError as e:
        raise NotImplementedError(
            f"Format not supported by the vendored WAI reader: {format_type}"
        ) from e
    return loader(fname, **kwargs)


def get_frame_index(scene_meta: dict[str, Any], frame_key: int | str) -> int:
    if isinstance(frame_key, str):
        try:
            return scene_meta["frame_names"][frame_key]
        except KeyError as err:
            raise KeyError(
                f"Frame name not found: {frame_key} - Please verify "
                f"scene_meta.json of scene: "
                f"{scene_meta['dataset_name']}/{scene_meta['scene_name']}"
            ) from err
    if isinstance(frame_key, int):
        return frame_key
    raise NotImplementedError(
        f"interpolated / video frames are not read by the ETH3D path: "
        f"{frame_key!r} ({type(frame_key)})"
    )


def get_frame(
    scene_meta: dict[str, Any], frame_key: int | str
) -> dict[str, Any]:
    frame = scene_meta["frames"][get_frame_index(scene_meta, frame_key)]
    frame["_is_interpolated"] = False
    return frame


def get_extrinsics(
    scene_meta: dict[str, Any], frame_key: int | str, fmt="torch"
):
    frame = get_frame(scene_meta, frame_key)
    if "transform_matrix" not in frame:
        return None
    if fmt == "torch":
        return torch.tensor(frame["transform_matrix"]).reshape(4, 4).float()
    if fmt == "np":
        return np.array(frame["transform_matrix"]).reshape(4, 4)
    return frame["transform_matrix"]


def get_intrinsics(
    scene_meta: dict[str, Any], frame_key: int | str, fmt="torch"
):
    frame = get_frame(scene_meta, frame_key)
    camera_model = frame.get("camera_model", scene_meta.get("camera_model"))
    if camera_model != "PINHOLE":
        raise ValueError("Only PINHOLE camera model supported")
    if any(
        (frame.get(coeff, 0) != 0) or (scene_meta.get(coeff, 0) != 0)
        for coeff in DISTORTION_PARAM_KEYS
    ):
        raise ValueError(
            "Pinhole camera does not support radial/tangential distortion -> "
            "Undistort first"
        )
    camera_coeffs = {}
    for coeff in ["fl_x", "fl_y", "cx", "cy"]:
        camera_coeffs[coeff] = frame.get(coeff, scene_meta.get(coeff))
        if camera_coeffs[coeff] is None:
            raise ValueError(f"Missing required camera parameter: {coeff}")
    intrinsics = [
        [camera_coeffs["fl_x"], 0.0, camera_coeffs["cx"]],
        [0.0, camera_coeffs["fl_y"], camera_coeffs["cy"]],
        [0.0, 0.0, 1.0],
    ]
    if fmt == "torch":
        return torch.tensor(intrinsics)
    if fmt == "np":
        return np.array(intrinsics)
    return intrinsics


def load_modality(
    scene_root: Path | str,
    modality_meta: dict[str, Any],
    modality: str,
    frame: dict[str, Any] | None = None,
    fmt: str = "torch",
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    # support for nested modalities like "pred_depth/metric3dv2"
    current = modality_meta
    for key in modality.split("/"):
        try:
            current = current[key]
        except KeyError as err:
            raise KeyError(
                f"Modality '{err.args[0]}' not found in modalities metadata. "
                f"Please verify the scene_meta.json and the provided "
                f"modalities "
                f"in {scene_root}."
            ) from err
    if "format" not in current:
        # nested modality, return last by default
        current = current[next(reversed(current.keys()))]
    modality_format = current["format"]
    if "video" in modality_format:
        raise NotImplementedError(
            f"video modalities are not read by the ETH3D path: "
            f"{modality_format}"
        )
    modality_path = [v for k, v in current.items() if k != "format"][0]
    fname = frame.get(modality_path, None) if frame else modality_path
    if fname is not None:
        results[modality] = load_data(
            Path(scene_root, fname),
            modality_format,
            frame_key=frame["frame_name"] if frame else None,
            fmt=fmt,
        )
        if frame:
            results[f"{modality}_fname"] = frame[modality_path]
    return results


def load_frame(
    scene_root: Path | str,
    frame_key: int | str,
    modalities: str | list[str] | None = None,
    scene_meta: dict[str, Any] | None = None,
    load_intrinsics: bool = True,
    load_extrinsics: bool = True,
    fmt: str = "torch",
    interpolate: bool = False,
) -> dict[str, Any]:
    scene_root = Path(scene_root)
    if scene_meta is None:
        scene_meta = _load_scene_meta(scene_root / "scene_meta.json")
    frame = get_frame(scene_meta, frame_key)
    # compact, standardized frame representation
    wai_frame: dict[str, Any] = {}
    if load_extrinsics:
        extrinsics = get_extrinsics(scene_meta, frame_key, fmt=fmt)
        if extrinsics is not None:
            wai_frame["extrinsics"] = extrinsics
    if load_intrinsics:
        camera_model = frame.get("camera_model", scene_meta.get("camera_model"))
        wai_frame["camera_model"] = camera_model
        if camera_model != "PINHOLE":
            raise NotImplementedError(
                f"Camera model not supported: {camera_model}"
            )
        wai_frame["intrinsics"] = get_intrinsics(scene_meta, frame_key, fmt=fmt)
    wai_frame["w"] = frame.get("w", scene_meta.get("w"))
    wai_frame["h"] = frame.get("h", scene_meta.get("h"))
    wai_frame["frame_name"] = frame["frame_name"]
    wai_frame["frame_idx"] = get_frame_index(scene_meta, frame_key)
    wai_frame["_is_interpolated"] = frame["_is_interpolated"]

    if modalities is not None:
        if isinstance(modalities, str):
            modalities = [modalities]
        for modality in modalities:
            if any(char in modality for char in _REGEX_CHARS):
                raise NotImplementedError(
                    f"regex modality patterns are not read by the ETH3D path: "
                    f"{modality}"
                )
            wai_frame.update(
                load_modality(
                    scene_root,
                    scene_meta["frame_modalities"],
                    modality,
                    frame,
                    fmt,
                )
            )
    return wai_frame
