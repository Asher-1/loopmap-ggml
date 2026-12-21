<div align="center">

<img src="assets/logo.png#gh-light-mode-only" width="380" alt="LoopMap">
<img src="assets/logo_dark.png#gh-dark-mode-only" width="380" alt="LoopMap">

<h3>Structure-from-Motion by Looping a Feedforward Transformer</h3>

<a href="https://facebookresearch.github.io/loopmap/assets/loopmap.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper (PDF)"></a>
<a href="https://arxiv.org/abs/2612.10865"><img src="https://img.shields.io/badge/arXiv-2612.10865-b31b1b" alt="arXiv:2612.10865"></a>
<a href="https://facebookresearch.github.io/loopmap/"><img src="https://img.shields.io/badge/Project_Page-LoopMap-007ec6" alt="Project Page"></a>
<a href="https://huggingface.co/facebook/loopmap"><img src="https://img.shields.io/badge/Hugging_Face-Weights-orange" alt="Hugging Face Weights"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-FAIR_Noncommercial-80b918" alt="License: FAIR Noncommercial Research"></a>

<p>
  <a href="https://lpanaf.github.io/">Linfei Pan</a><sup>1</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=484sccEAAAAJ">Samuel Rota Bulò</a><sup>1</sup> &nbsp;
  <a href="https://nik-v9.github.io/">Nikhil Keetha</a><sup>1,2</sup> &nbsp;
  <a href="https://www.linkedin.com/in/duncan-zauss/">Duncan Zauss</a><sup>1</sup> &nbsp;
  <a href="https://infinity1096.github.io/">Yuchen Zhang</a><sup>2</sup>
  <br>
  <a href="https://scholar.google.com/citations?user=I-t1ZrYAAAAJ">Manuel Lopez-Antequera</a><sup>1</sup> &nbsp;
  <a href="https://phogzone.com/">Peter Hedman</a><sup>1</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=CxbDDRMAAAAJ">Peter Kontschieder</a><sup>1</sup> &nbsp;
  <a href="https://demuc.de/">Johannes Schönberger</a><sup>1</sup>
</p>

<sup>1</sup>Meta Reality Labs &nbsp;&nbsp; <sup>2</sup>Carnegie Mellon University

</div>

<p align="center">
  <img src="assets/highlights.png#gh-light-mode-only" width="100%" alt="LoopMap beats every optimization-based and feedforward baseline across TDX, long sequences, dense geometry, and SLAM">
  <img src="assets/highlights_dark.png#gh-dark-mode-only" width="100%" alt="LoopMap beats every optimization-based and feedforward baseline across TDX, long sequences, dense geometry, and SLAM">
</p>

<p align="center">
  <img src="assets/teaser_kitti.gif" width="100%" alt="LoopMap refining the KITTI 00 trajectory over loop iterations">
  <br>
  <sub><b>Iterative refinement in latent space.</b> KITTI 00, 1,024 frames: every loop iteration <i>K</i> corrects the previous
  estimate, first globally (like motion averaging), then locally (like bundle adjustment). Pose AUC@5° rises from 4.1 at
  <i>K</i> = 1 to 71.2 at <i>K</i> = 12; a single pass of VGGT-Ω reaches 0.3.</sub>
</p>

---

## Overview

Feedforward reconstruction models predict cameras and geometry in a single pass, so they cannot refine their
estimate, and their accuracy drops on harder view graphs. **LoopMap** loops a pretrained feedforward model,
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega), adding depth at test time by reusing its weights: every
iteration fuses the previous iteration's latent tokens with the image encodings, which are re-injected as an anchor,
and lets the model correct its own estimate.

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="LoopMap pipeline: encode, fuse, aggregate, decode">
</p>

- **Loops a feedforward transformer.** Encode the images once, then repeat *fuse → aggregate* with the same
  weights; decode cameras and depth whenever you need them.
- **Adaptive stopping.** The loop stops once the latent tokens settle, so easy inputs take a few iterations and hard ones take more.
- **Accurate.** LoopMap outperforms all feedforward and optimization-based baselines in camera and geometry
  accuracy across 23 datasets on average, with margins that grow on hard view graphs and long sequences.

---

## Installation

```bash
micromamba create -n loopmap -c conda-forge python=3.12 -y
micromamba activate loopmap
# Install PyTorch for your system (https://pytorch.org/get-started/locally/), then:
python -m pip install .
```

Add `.[demo]` for the Gradio app, `.[mlx]` for native Apple Silicon MLX inference on macOS, or `.[dev,colmap-test]` for development and tests. LoopMap supports accelerated inference across **NVIDIA CUDA** (SM70+), **AMD ROCm**, **Intel XPU**, **Apple Silicon** (`mps` and native `mlx`), and **CPU** — see [docs/installation.md](docs/installation.md) and [docs/api.md](docs/api.md#acceleration-memory-schedules-and-devices) for platform details, offline wheelhouses, and release checks.

<a id="checkpoint"></a>
## Checkpoint

Load the pretrained weights directly from [Hugging Face (`facebook/loopmap`)](https://huggingface.co/facebook/loopmap)
(after accepting the FAIR Noncommercial Research License and logging in with `hf auth login`):

```python
from loopmap import LoopMap

model = LoopMap.from_pretrained("facebook/loopmap", device="cuda")
```

For offline or CLI use, download the repository (`hf download facebook/loopmap --local-dir ./loopmap_ckpt`) or load a local `.safetensors` state dict directly:

```python
model = LoopMap.from_checkpoint("./loopmap_ckpt/model.safetensors", device="cuda")
```

---

## Quick Start

```python
from pathlib import Path

from loopmap import LoopMapper, load_images

mapper = LoopMapper.from_pretrained("facebook/loopmap", device="cuda")
# Or from a local checkpoint file:
# mapper = LoopMapper.from_checkpoint("loopmap.safetensors", device="cuda")
# (V, 3, H, W) images with a 512-pixel long side:
images = load_images(sorted(Path("frames").glob("*.jpg")))

# Adaptive stopping: the primary result is K_stop, the iteration where the
# stopping rule fires. Accelerated inference and chunked memory management are
# enabled automatically on CUDA/ROCm, Intel XPU, and Apple Silicon MPS/MLX
# (accelerate="auto", memory_efficient="auto").
result = mapper.loop(images).primary
result.camera_to_world, result.intrinsics
result.depth, result.points

# Several iterations of one loop:
looped = mapper.loop(images, max_steps=16, decode_steps=[1, 4, 16])
looped.stop_step, looped.primary.depth, looped.reconstructions[4].depth

# A fixed number of iterations:
result = mapper.loop(images, max_steps=8, adaptive_stopping=False).primary
```

`LoopMapper` runs under `torch.inference_mode()`, so no context manager is needed. Poses are camera-to-world in OpenCV
axes (+X right, +Y down, +Z forward), relative to the first view and up to a global scale; depth is z-depth in the same
scale. See the [inference API](docs/api.md) for resize transforms, output shapes, checkpoint verification,
and how to continue a loop after it has stopped.

### Acceleration & Memory Presets

`LoopMapper` exposes two consistent schedule options (`accelerate` and `memory_efficient`, both defaulting to `"auto"`),
which can be set on the mapper or overridden per `.loop(...)` call:

```python
# Default ("auto"): fused Triton kernels + hybrid dense/sparse global attention
# ("balanced": dense up to 53,248 tokens, >= 2,560 sampled keys above) + chunked memory:
mapper = LoopMapper.from_pretrained("facebook/loopmap", device="cuda")

# 16-24 GB consumer GPUs (automatically pairs smaller chunks & earlier host offload):
mapper = LoopMapper.from_pretrained("facebook/loopmap", accelerate="low_vram")

# Pure 1% sampled global attention at all lengths, or unaccelerated dense LoopMap:
sparse_res = mapper.loop(images, accelerate="sparse").primary
dense_res = mapper.loop(images, accelerate="off", memory_efficient="on").primary
```

On a multi-GPU host, sequence-parallel inference splits one sequence's views across `P` GPUs (any `P >= 2`, with no
head-count divisibility requirement), running accelerated fused kernels and hybrid dense/sparse global attention across
all `P` GPUs by default (`accelerate="auto"`, `memory_efficient="auto"`):

```python
from loopmap import ParallelLoopMapper

with ParallelLoopMapper.from_checkpoint("loopmap.safetensors", num_gpus=4) as sp:
    result = sp.loop(images).primary
```

All inference CLIs (`loopmap-infer`, `loopmap-demo`, `demo/demo_slam.py`, and `loopmap-benchmark-memory`) auto-detect
the best available accelerator (`cuda` / ROCm, `xpu`, `mps`, or `cpu`, plus `--device mlx` on Apple Silicon with `.[mlx]`)
and accept `--accelerate {auto,balanced,sparse,low_vram,off}`, `--memory-efficient {auto,on,offload,low_vram,off}`, and `--num-gpus P`.
Inside an existing `torchrun` process group, pass `sequence_parallel=True` to `LoopMapper.loop`.
See [API](docs/api.md) and [model contracts](docs/model.md) for details.

---

## Runtime and GPU Memory

With `accelerate="auto"` and `memory_efficient="auto"` (enabled by default on `LoopMapper` and `ParallelLoopMapper`), LoopMap uses fused Triton LayerNorm/RoPE/MLP kernels, hybrid dense / [ASAP3R](https://asap3r.github.io/) importance-sampled global attention, and per-channel INT8 trunk weight quantization (`W8A16`, cutting resident GPU weights from 4.27 GiB to **1.81 GiB** with negligible accuracy impact), achieving up to **13.6×** faster inference at 500 frames on a single GPU and scaling to 100 frames in **7.9 GiB**, 1,000 frames in **22.1 GiB**, and 2,000 frames within **41.8 GiB** VRAM (or 500 frames in **11.9 GiB** under `accelerate="low_vram"`).

### Single-GPU acceleration (`624×416` inputs, 4 iterations, BF16 autocast + TF32, NVIDIA A100 80 GB)

| Mode | 1 frame | 16 frames | 100 frames | 500 frames | 1000 frames | 2000 frames |
|---|---|---|---|---|---|---|
| Plain (`accelerate="off", memory_efficient="off"`) | 4.45 GiB / 0.3 s | 6.02 GiB / 1.8 s | 12.62 GiB / 27.9 s | 45.95 GiB / 562.2 s | OOM | OOM |
| **Accelerated (`auto` / `balanced`, default)** | **1.99 GiB / 0.4 s** | **3.54 GiB / 1.2 s** | **7.90 GiB / 6.8 s** | **31.51 GiB / 41.3 s** | **22.05 GiB / 205.1 s** | **41.84 GiB / 539.0 s** |
| Accelerated (`low_vram`) | 1.99 GiB / 0.4 s | 3.54 GiB / 1.3 s | 7.83 GiB / 6.9 s | 11.87 GiB / 99.5 s | 21.90 GiB / 216.9 s | 40.4 GiB / 537 s |

### Unaccelerated dense schedules (`624×416` inputs, 4 iterations, BF16 autocast + TF32, NVIDIA H200 141 GB)

| Mode | 10 frames | 100 frames | 500 frames | 1000 frames | 2000 frames |
|---|---|---|---|---|---|
| Plain (`accelerate="off", memory_efficient="off"`) | 5.54 GiB / 0.62 s | 12.61 GiB / 11.1 s | 45.94 GiB / 222 s | 87.61 GiB / 899 s | OOM |
| Memory-efficient (`accelerate="off", memory_efficient="on"`) | 5.58 GiB / 0.68 s | 12.04 GiB / 11.8 s | 32.48 GiB / 216 s | 57.43 GiB / 835 s | 107.33 GiB / 3371 s |
| Memory-efficient + offload (`accelerate="off", memory_efficient="offload"`) | 5.19 GiB / 1.86 s | 8.25 GiB / 23.7 s | 13.04 GiB / 279 s | 18.31 GiB / 968 s | 28.85 GiB / 3605 s |

Peak GPU memory covers weights (**1.81 GiB** with default W8A16 trunk weight quantization, or 4.27 GiB under `Plain`) through decoded outputs and is independent of iteration count. On end-to-end keyframe SLAM sequences on a single NVIDIA H100 (96 GB), the default `balanced` schedule delivers a **4.5× mean (2.7× median)** speedup over dense LoopMap with negligible accuracy change (`-0.39` ATE AUC@5cm points across 226 sequences) and completes long trajectories on 1 GPU that otherwise require multi-GPU sequence parallelism. The same accelerated Triton path runs natively on AMD ROCm GPUs (e.g., **0.4 s / 2.7 s / 19.5 s** for 16 / 100 / 500 frames on AMD Instinct MI350X), while Apple Silicon (`mps` / `mlx`) and non-Triton devices use the portable ASAP3R PyTorch or MLX backends.
See [docs/benchmarks.md](docs/benchmarks.md) for the full 1–2,000-frame tables, cross-platform measurements, accuracy retention details, and `loopmap-benchmark-memory` reproduction commands.

---

## C++ ggml benchmark comparison charts

The pure-C++ ggml runtime in [`cpp_ggml/`](cpp_ggml/) is evaluated against VGGT-Ω and the six other reference feedforward models on the **TDX-style ETH3D multi-view protocol** (official MapAnything ETH3DWAI random-walk sampler, seed 777; views 2/4/8/16, 50 sets, equal weight per view count; C++ f16 and shipped K tier). MapAnything and Pi3X are unified multi-modal models: their **default comparison rows feed all available ETH3D GT priors** (MapAnything: rays + depth_along_ray + camera pose quats/trans + metric scale, official checkpoint-default config; Pi3X: intrinsics + z-depth + camera poses) through the rebuilt C++ multimodal GGUFs/CLI; their images-only and GT-intrinsics arms are ablations, while the remaining models have no prior input path and run images-only. The retired 130-set 2-view tables were removed. Full protocol, per-set JSONs, official paper Table 34/TDX comparisons and per-tier tables are in [cpp_ggml/models/MODEL_CARDS.md](cpp_ggml/models/MODEL_CARDS.md) and [cpp_ggml/benchmarks/charts/fleet/fleet_summary.md](cpp_ggml/benchmarks/charts/fleet/fleet_summary.md).

| Model (C++ f16) | pointmaps AbsRel | z-depth AbsRel | ATE | AUC@5 | rot° |
|---|---|---|---|---|---|
| **LoopMap** | 0.0162 | 0.0128 | **0.0040** | 91.8 | 0.277 |
| VGGT-Ω | 0.0252 | 0.0165 | 0.0075 | 82.7 | 0.618 |
| pi4 | 0.0302 | 0.0230 | 0.0102 | 76.6 | 0.782 |
| pi3x (all GT priors) | **0.0117** | **0.0062** | 0.0043 | 88.5 | 0.407 |
| vggt-1b | 0.0436 | 0.0365 | 0.0196 | 61.0 | 1.288 |
| pi3 | 0.0558 | 0.0448 | 0.0290 | 61.8 | 1.020 |
| mapanything (all GT priors) | 0.0489 | 0.0433 | 0.0092 | **98.3** | **0.236** |
| dust3r | — (pairwise only, S=2) | — | — | — | — |

`loopmap-q8_0` tracks f16 within noise: pointmaps 0.0166, z-depth 0.0130, ATE 0.0039, AUC@5 91.8, rot 0.294°. LoopMap is scale-free by design, so `metric_scale_abs_rel` is N/A (no metric-scale head). By default MapAnything and Pi3X feed all available GT priors (oracle-prior arms): MapAnything reaches AUC@5 98.3, ATE 0.0092, z-depth 0.0433, pointmaps 0.0489, rot 0.236° and metric_scale 0.036; Pi3X reaches pointmaps 0.0117, z-depth 0.0062, ATE 0.0043, AUC@5 88.5, rot 0.407° and metric_scale 0.2165. Among default rows MapAnything leads pose AUC/rot/metric-scale, Pi3X leads dense depth/pointmaps, and LoopMap images-only leads ATE and ray error; LoopMap remains the strongest images-only model. Their images-only ablations are model behaviour on that ablation, not a harness bug (official PyTorch images-only reproduces the C++ rows: MapAnything AUC@5 55.39 vs 55.4, Pi3X 71.74 vs 71.3), and GT camera intrinsics alone lift MapAnything to AUC@5 67.5 and Pi3X to 87.0. The C++ integration supports the same optional priors (rebuilt multimodal MapAnything/Pi3X GGUFs, `--rays/--intrinsics/--depth/--depth-z/--poses/--pose-quats/--pose-trans/--is-metric-scale` or bin-list tokens) and emits the official multi-output contract (`.ray_directions.bin`, `.local_points.bin` = pts3d_cam, `.depth_along_ray.bin`, `.depth_z.bin`, `.depth.bin` = camera-frame z, `.intrinsics.bin`, `.conf.bin`, `.mask.bin` = sigmoid, `.non_ambiguous_mask.bin`, `.non_ambiguous_mask_logits.bin`, plus pose/points/scale); only MapAnything and Pi3X accept geometric priors, the other models stay images-only.

**Multi-view accuracy vs latency.** TDX-style ETH3D multi-view accuracy (2/4/8/16 views, 50 sets, C++ f16; rings = shipped K tier) against the unified same-session CUDA P50 latency at the steady-state S=2 square convention (512×512 patch-16 / 518×518 patch-14; not an accuracy metric). MapAnything and Pi3X default accuracy points use all available GT priors and their 2026-12-21 prior-mode CUDA latencies. LoopMap has the lowest ATE and ray error (and is the strongest images-only model); Pi3X all-prior leads z-depth/pointmaps; MapAnything all-prior leads pose AUC/rot/metric-scale (the metric-scale panel is N/A for scale-free LoopMap).

![Fleet multi-view accuracy vs latency](cpp_ggml/benchmarks/charts/fleet/accuracy_vs_latency.png)

**Multi-view view-count curves.** f16 metrics across 2/4/8/16 views: LoopMap's margin over VGGT-Ω and the other images-only feedforward baselines grows with view count, the regime the official paper reports; a single 2-view slice hides it. MapAnything and Pi3X default curves use all available GT priors (MapAnything leads pose AUC/rot/metric-scale; Pi3X leads dense depth/pointmaps; LoopMap images-only leads ATE/ray).

![Fleet multi-view view-count curves](cpp_ggml/benchmarks/charts/fleet/multiview_views_vs_metrics.png)

**Multimodal prior-assisted protocol (MapAnything / Pi3X with GT priors).** MapAnything / Pi3X arms: solid = images-only, dashed = + GT intrinsics (official `calibrated_sfm`), dotted = all available GT priors (**default comparison arm for both**; MapAnything rays + depth_along_ray + camera poses + metric scale; Pi3X intrinsics + z-depth + camera poses); faint = LoopMap / VGGT-Ω C++ f16 images-only reference. Only MapAnything and Pi3X accept geometric priors; the other fleet models have no prior input path. C++ MapAnything/Pi3X (`vggt-cli` + rebuilt GGUFs) consume the same optional prior files and emit the official multi-output contract; the prior-assisted curves are official PyTorch with the same sampler and TF32-off metric code. Full numbers: [cpp_ggml/benchmarks/charts/fleet/fleet_summary.md](cpp_ggml/benchmarks/charts/fleet/fleet_summary.md).

![Fleet multimodal prior-assisted](cpp_ggml/benchmarks/charts/fleet/prior_assisted_multimodal.png)

**LoopMap multi-view torch vs C++ reproducibility.** Official PyTorch LoopMap (66-set TDX reproduction, exact-FP32 metric path) against C++ CUDA f16 and q8_0 fast profile over 2/4/8/16 views. Authoritative C++↔PyTorch parity = the aligned 4/8/16-view curves and the 924-set 2–32-view merged multi-view table (`cpp_ggml/benchmarks/results/bench_tdx_eth3d_merged.md`); 2-view is reference only: 12/13 sets match exactly and the single differing set `DSC_0634` is one 20-point AUC@5 bin (C++ f16/q8_0 80 vs torch 60), while its continuous metrics agree closely (ATE 0.00193 vs 0.00204, ray 0.363° vs 0.375°, depth 0.0111 vs 0.0112, pointmaps 0.0142 vs 0.0144). The 2-view mean is C++ 83.08 vs torch 81.54; 2-view AUC@5 is not claimed to be identical.

![LoopMap multi-view torch vs C++](cpp_ggml/benchmarks/charts/multiview_eth3d.png)

**Quantization Pareto and speedup.** Multi-view accuracy against GGUF size (LoopMap is scale-free, so the metric-scale panel is intentionally N/A), and fleet speedup against the same-session common torch fp32 CUDA baseline for every model (LoopMap's official bf16 autocast + TF32 baseline is recorded separately in the summary).

![Fleet size vs accuracy](cpp_ggml/benchmarks/charts/fleet/size_vs_accuracy.png)

![Fleet speedup vs torch](cpp_ggml/benchmarks/charts/fleet/speedup_vs_torch.png)

---

## Demos

- **Interactive web demo (Gradio):** drop images or a video, step through decoded passes in the 3D viewer, run keyframe SLAM, and export NPZ, GLB, COLMAP binary, or TUM trajectories:
  ```bash
  python -m pip install -e ".[demo]"
  python demo/demo_gradio.py --checkpoint loopmap.safetensors --port 7860
  ```
- **Command line:** `loopmap-demo` (multi-pass NPZ + PLY), `loopmap-infer` (images or video to NPZ/PLY), `loopmap-export-colmap` (COLMAP binary ZIP), and `python demo/demo_slam.py` (offline keyframe SLAM).

See [demo/README.md](demo/README.md) for full usage, options, NPZ/PLY/COLMAP export formats, and keyframe SLAM details.

---

## Pure C++ reconstruction, one click

`cpp_ggml/` holds a standalone C++ runtime for this checkpoint on ggml v1.2.0
(no Python at inference time). From a fresh clone:

```bash
./run_loopmap_recon.sh            # environment -> build -> models -> data ->
                                  # reconstruction alignment -> replay GUI
./run_loopmap_recon.sh --check    # print the plan, run nothing
```

It provisions a Python environment only if the current one lacks torch,
fetches the ggml submodule and verifies the patch stack, builds the CUDA and
Vulkan CLIs, downloads the two shipped GGUFs (`loopmap-f16.gguf`,
`loopmap-q8_0.gguf`) and the official checkpoint plus the 13 ETH3D WAI test
scenes, and then reconstructs them with both the official pytorch-cuda arm and
the C++ CLI. Every reconstruction metric is written to
`cpp_ggml/benchmarks/results/recon_alignment.md`, and the point clouds
are exported as GLB into a three.js viewer you can replay pass by pass and
flip between runtimes at `http://127.0.0.1:8000/index.html`.

Details, iron rules and the gate method: [`cpp_ggml/AGENTS.md`](cpp_ggml/AGENTS.md).

---

## License

LoopMap is released under the FAIR Noncommercial Research License; see [LICENSE](LICENSE).

## Citation

```bibtex
@misc{pan2026loopmap,
  title         = {Structure-from-Motion by Looping a Feedforward Transformer},
  author        = {Pan, Linfei and Rota Bul{\`o}, Samuel and Keetha, Nikhil and Zauss, Duncan and Zhang, Yuchen and
                   Lopez-Antequera, Manuel and Hedman, Peter and Kontschieder, Peter and Sch{\"o}nberger, Johannes},
  year          = {2026},
  eprint        = {2612.10865},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## Acknowledgments

LoopMap builds on [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) and its
[DINOv3](https://github.com/facebookresearch/dinov3) image encoder, [ASAP3R](https://asap3r.github.io/) for clustered
importance-sampled global attention in accelerated inference, and VGGT's sky segmentation in the demos.
