"""Self-contained subset of ``facebookresearch/map-anything`` @ 3d10cf7.

This package replaces the ``cpp_ggml/third_party/mapanything-src`` submodule.
It contains only the symbols the four benchmark scripts under
``cpp_ggml/scripts/`` actually call, extracted verbatim (Apache-2.0, see
``../THIRD_PARTY_LICENSES.md``), plus one small reader written for this repo
(``wai_min``) and one inlined constant table (``image_normalizations``).

What lives where
----------------
``metrics``               16 metric functions (upstream ``utils/metrics.py``)
``geometry``              15 geometry helpers (upstream ``utils/geometry.py``)
``cropping``              5 crop/resize helpers (upstream ``utils/cropping.py``)
``misc`` / ``warnings``   1 helper each (upstream ``utils/{misc,warnings}.py``)
``batched_sampler``       2 samplers + ``round_by`` (upstream ``base/``)
``easy_dataset``          ``EasyDataset`` / ``ResizedDataset`` / ... (upstream)
``base_dataset``          ``BaseDataset`` (upstream ``base/base_dataset.py``)
``eth3d``                 ``ETH3DWAI`` (upstream ``datasets/wai/eth3d.py``)
``benchmark_metrics``     ``get_all_info_for_metric_computation`` (upstream
                          ``benchmarking/dense_n_view/benchmark.py``)
``wai_min``               NOT upstream: a ~260-line WAI reader that replaces
                          the 2093-line ``utils/wai/{core,io,camera,ops}`` stack
``image_normalizations``  NOT upstream: the uniception normalization table

Nothing here imports ``mapanything`` or ``uniception``.
"""

from __future__ import annotations

import numpy as np

# numpy >= 2 removed `np.linalg.linalg`, which the pinned upstream commit still
# calls in `metrics.align()`. Upstream is a read-only submodule, so the old
# scripts patched numpy in their own process before importing it; now that the
# code lives here the patch belongs with the code that needs it.
if not hasattr(np.linalg, "linalg"):
    np.linalg.linalg = np.linalg  # type: ignore[attr-defined]

__all__ = [
    "base_dataset",
    "batched_sampler",
    "benchmark_metrics",
    "cropping",
    "easy_dataset",
    "eth3d",
    "geometry",
    "image_normalizations",
    "metrics",
    "misc",
    "wai_min",
    "warnings",
]
