# Image normalization constants inlined from uniception 0.1.7
# (https://github.com/NVlabs/UniCeption), BSD-3-Clause.
# Copyright (c) 2024, AirLab Stacks.
# See ../THIRD_PARTY_LICENSES.md.
#
# Upstream exposes these as `uniception.models.encoders.image_normalizations
# .IMAGE_NORMALIZATION_DICT`; `mapanything.datasets.base.base_dataset` is the
# only consumer in this repo and it reads nothing but `.mean` / `.std`.
# Values are copied from the installed 0.1.7 tables, so every tensor here is
# bit-identical to the upstream one (checked by verify_vendor.py).

from __future__ import annotations

from typing import NamedTuple

import torch


class ImageNormalization(NamedTuple):
    """The only two fields `BaseDataset` reads off an upstream entry."""

    mean: torch.Tensor
    std: torch.Tensor


def _norm(mean: list[float], std: list[float]) -> ImageNormalization:
    return ImageNormalization(
        mean=torch.tensor(mean, dtype=torch.float32),
        std=torch.tensor(std, dtype=torch.float32),
    )


_IMAGENET = _norm([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
_HALF = _norm([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
_UNIT = _norm([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
_RAFT = _norm([0.0, 0.0, 0.0], [1.0 / 255.0] * 3)

IMAGE_NORMALIZATION_DICT = {
    "dummy": _UNIT,
    "croco": _IMAGENET,
    "dust3r": _HALF,
    "dune": _IMAGENET,
    "dinov2": _IMAGENET,
    "dinov3": _IMAGENET,
    "perception_encoder": _HALF,
    "identity": _UNIT,
    "patch_embedder": _IMAGENET,
    "radio": _UNIT,
    "sea_raft": _RAFT,
    "unimatch": _RAFT,
    "roma": _IMAGENET,
    "cosmos": _norm([0.0, 0.0, 0.0], [0.5, 0.5, 0.5]),
    "pixio": _IMAGENET,
}
