#!/usr/bin/env python3
"""Convert the LoopMap checkpoint (.safetensors) to GGUF for loopmap_ggml.

Usage:
  python3 scripts/convert_loopmap_to_gguf.py \
      models/pytorch/loopmap/model.safetensors \
      models/gguf/loopmap-f16.gguf --outtype f16

  # a tiny random model (tests/conftest.py::make_tiny_model) for fast gates
  python3 scripts/convert_loopmap_to_gguf.py --tiny \
      models/gguf/loopmap-tiny-f32.gguf --outtype f32

All three shipped files (f16, q8_0, and the tiny regression fixture) are
already exported and published, so converting is only needed for a re-export
(or to rebuild the tiny fixture):

  https://huggingface.co/Asher-1/multi_view_recon/tree/main

  hf download Asher-1/multi_view_recon \
      loopmap-f16.gguf loopmap-q8_0.gguf loopmap-tiny-f32.gguf \
      --local-dir models/gguf

Only `f32`, `f16` and `q8_0` are supported outtypes. The K-quant tiers
(q6_K, q5_K) were removed on purpose: their support was deleted here, not just
their GGUF files (models/MODEL_CARDS.md records why).

See models/MODEL_CARDS.md for what each tier is and every metric measured
against it.

Key map (torch state dict -> builder names):
  image_encoder.patch_embed.*      -> bb.*
  aggregator.frame_blocks.N.*      -> agg.frame.N.*
  aggregator.inter_frame_blocks.N.*-> agg.inter.N.*
  aggregator.rope_embed.periods    -> agg.rope_periods
  camera_token / register_token    -> agg.cam_token / agg.reg_token
  camera_head.*                    -> cam.*
  dense_head.*                     -> dp.*
  token_fusion.*                   -> fusion.*

Checkpoint-specific handling:
  * LinearKMaskedBias: every `*.attn.qkv.bias_mask` multiplies the qkv bias
    (LoopMap zeroes the whole mask, i.e. no q/k/v bias at all). The mask is
    folded into the bias and dropped, so the C++ graph sees a plain Linear.
  * the packed qkv Linear is split into q/k/v so the graph needs no strided
    views over the projection output.
  * `dense_head.proj_conf.*` is DROPPED: LoopMap.from_checkpoint drops the
    untrained confidence head, and the C++ dense head does not build it.
  * `image_encoder.patch_embed.mask_token` is DROPPED: training-only.

GGUF dimension convention: gguf-py reverses the numpy shape when writing, so
a torch Linear weight {out, in} lands as ggml ne {in, out} and a Conv2d kernel
{OC, IC, KH, KW} as ne {KW, KH, IC, OC} — exactly what the ggml ops expect.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFWriter, quants
from safetensors.torch import load_file

QK8_0 = 32

QTYPES = {
    "q8_0": GGMLQuantizationType.Q8_0,
}

FILE_TYPE = {"f32": 0, "f16": 1, "q8_0": 8}

# Dropped on purpose (see the module docstring).
DROP_PREFIXES = (
    "dense_head.proj_conf.",
    "image_encoder.patch_embed.mask_token",
)


def rename_key(k: str) -> str:
    """Map torch parameter names to the loopmap_ggml GGUF names."""
    if k.startswith("image_encoder.patch_embed."):
        return "bb." + k[len("image_encoder.patch_embed.") :]
    if k.startswith("aggregator.frame_blocks."):
        rest = k[len("aggregator.frame_blocks.") :]
        idx, tail = rest.split(".", 1)
        return f"agg.frame.{idx}.{tail}"
    if k.startswith("aggregator.inter_frame_blocks."):
        rest = k[len("aggregator.inter_frame_blocks.") :]
        idx, tail = rest.split(".", 1)
        return f"agg.inter.{idx}.{tail}"
    if k == "aggregator.rope_embed.periods":
        return "agg.rope_periods"
    if k == "camera_token":
        return "agg.cam_token"
    if k == "register_token":
        return "agg.reg_token"
    if k.startswith("camera_head."):
        return "cam." + k[len("camera_head.") :]
    if k.startswith("dense_head."):
        return "dp." + k[len("dense_head.") :]
    if k.startswith("token_fusion."):
        return "fusion." + k[len("token_fusion.") :]
    return k


def apply_k_bias_mask(sd: dict) -> dict:
    """Fold LinearKMaskedBias masks into the biases; drop the masks."""
    out = {}
    masks = {k for k in sd if k.endswith(".attn.qkv.bias_mask")}
    for k, v in sd.items():
        if k in masks:
            continue
        if k.endswith(".attn.qkv.bias"):
            mask_key = k + "_mask"
            if mask_key in sd:
                v = v * sd[mask_key].to(v.dtype)
        out[k] = v
    return out


def split_qkv(sd: dict) -> dict:
    """Split every packed `*.attn.qkv.*` into `*.attn.{q,k,v}.*`."""
    out = {}
    for k, v in sd.items():
        if k.endswith(".attn.qkv.weight") and v.dim() == 2:
            p = k[: -len("qkv.weight")]
            rows = v.shape[0] // 3
            for name, r in (("q", 0), ("k", 1), ("v", 2)):
                out[f"{p}{name}.weight"] = v[r * rows : (r + 1) * rows].clone()
        elif k.endswith(".attn.qkv.bias"):
            p = k[: -len("qkv.bias")]
            rows = v.shape[0] // 3
            for name, r in (("q", 0), ("k", 1), ("v", 2)):
                out[f"{p}{name}.bias"] = v[r * rows : (r + 1) * rows].clone()
        else:
            out[k] = v
    return out


def load_tiny_state_dict(repo_root: Path):
    """The repo's own tiny random model (tests/conftest.py).

    Returns (state_dict, config, cam_num_heads). The camera-head trunk
    hardcodes 16 heads and leaves no trace in the state dict, so it can only
    be read off the module tree.
    """
    # `loopmap` is the in-tree python package (not installed in this env), so
    # make the repo root importable before conftest imports it.
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    spec = importlib.util.spec_from_file_location(
        "loopmap_conftest", repo_root / "tests" / "conftest.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.make_tiny_model()
    cfg = dict(mod.TINY_MODEL_CONFIG)
    cam_heads = int(model.camera_head.trunk[0].attn.num_heads)
    return model.state_dict(), cfg, cam_heads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("output")
    ap.add_argument("--outtype", default="f16", choices=list(FILE_TYPE.keys()))
    ap.add_argument(
        "--tiny",
        action="store_true",
        help="convert the repo's tiny random test model instead "
        "of a checkpoint file",
    )
    ap.add_argument(
        "--config",
        default=None,
        help="config.json next to the checkpoint (default: "
        "<checkpoint dir>/config.json when present)",
    )
    ap.add_argument("--image-resolution", type=int, default=512)
    ap.add_argument(
        "--cam-num-heads",
        type=int,
        default=16,
        help="camera-head trunk heads (CameraHead hardcodes 16; "
        "only needed when converting a checkpoint whose head "
        "count differs)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print the mapping without writing the GGUF",
    )
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent

    if args.tiny:
        sd, cfg, cam_num_heads = load_tiny_state_dict(repo_root)
        name = "loopmap-tiny"
        image_resolution = args.image_resolution
        print("converting the tiny test model (tests/conftest.py)")
    else:
        if not args.checkpoint:
            raise SystemExit("checkpoint path required (or pass --tiny)")
        ckpt = Path(args.checkpoint)
        print(f"loading {ckpt} ...")
        sd = load_file(str(ckpt), device="cpu")
        cfg_path = (
            Path(args.config) if args.config else ckpt.parent / "config.json"
        )
        cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
        name = "loopmap"
        image_resolution = args.image_resolution
        cam_num_heads = args.cam_num_heads

    sd = {
        k: v
        for k, v in sd.items()
        if not any(k.startswith(p) for p in DROP_PREFIXES)
    }
    sd = apply_k_bias_mask(sd)
    sd = split_qkv(sd)
    print(f"{len(sd)} tensors after qkv split / mask folding / drops")

    mapped = {rename_key(k): v for k, v in sd.items()}

    # ---- architecture facts: the GGUF must be self-describing ----
    patch_size = int(cfg.get("patch_size", 16))
    embed_dim = int(mapped["agg.reg_token"].shape[3])
    num_register_tokens = int(mapped["agg.reg_token"].shape[2])
    aa_depth = 1 + max(
        int(k.split(".")[2]) for k in mapped if k.startswith("agg.frame.")
    )
    depth = 1 + max(
        int(k.split(".")[2]) for k in mapped if k.startswith("bb.blocks.")
    )
    num_heads = embed_dim // int(
        mapped["agg.frame.0.attn.q_norm.weight"].shape[0]
    )
    # The encoder's head count is NOT in the config (DINOv3 hardcodes 16), but
    # its rope periods buffer has exactly D_head/4 entries, so the head dim —
    # and with it the head count — is recoverable from the weights.
    bb_head_dim = 4 * int(mapped["bb.rope_embed.periods"].shape[0])
    assert embed_dim % bb_head_dim == 0, (embed_dim, bb_head_dim)
    bb_num_heads = embed_dim // bb_head_dim
    trunk_depth = 1 + max(
        int(k.split(".")[2]) for k in mapped if k.startswith("cam.trunk.")
    )
    dpt_features = int(mapped["dp.scratch.layer1_rn.weight"].shape[0])
    cached_layer_idx = [
        int(i) for i in cfg.get("cached_layer_indices", [4, 11, 17, 23])
    ]
    register_attn_block_idx = [
        int(i)
        for i in cfg.get("register_attention_block_indices", [2, 6, 9, 14, 20])
    ]

    assert len(cached_layer_idx) == 4, cached_layer_idx
    assert cached_layer_idx[-1] == aa_depth - 1, (cached_layer_idx, aa_depth)
    assert (
        num_heads * int(mapped["agg.frame.0.attn.q_norm.weight"].shape[0])
        == embed_dim
    )

    print(
        f"patch={patch_size} embed_dim={embed_dim} heads(enc/agg/cam)="
        f"{bb_num_heads}/{num_heads}/{cam_num_heads} "
        f"enc_depth={depth} agg_depth={aa_depth} "
        f"num_register_tokens={num_register_tokens} trunk={trunk_depth} "
        f"dpt_features={dpt_features} taps={cached_layer_idx} "
        f"reg_blocks={register_attn_block_idx}"
    )

    if args.dry_run:
        for k in sorted(mapped):
            v = mapped[k]
            print(f"{k:64s} {tuple(v.shape)} {v.dtype}")
        return

    w = GGUFWriter(args.output, arch="loopmap")
    w.add_string("general.name", name)
    w.add_string("loopmap.dtype", args.outtype)
    w.add_uint32("loopmap.patch_size", patch_size)
    w.add_uint32("loopmap.embed_dim", embed_dim)
    w.add_uint32("loopmap.depth", depth)
    w.add_uint32("loopmap.aa_depth", aa_depth)
    w.add_uint32("loopmap.num_heads", num_heads)
    w.add_uint32("loopmap.bb_num_heads", bb_num_heads)
    w.add_uint32("loopmap.cam_num_heads", cam_num_heads)
    w.add_uint32("loopmap.num_register_tokens", num_register_tokens)
    w.add_uint32("loopmap.trunk_depth", trunk_depth)
    w.add_uint32("loopmap.dpt_features", dpt_features)
    w.add_uint32("loopmap.image_resolution", image_resolution)
    w.add_array("loopmap.cached_layer_idx", cached_layer_idx)
    w.add_array("loopmap.register_attn_block_idx", register_attn_block_idx)
    w.add_array("loopmap.img_mean", [0.485, 0.456, 0.406])
    w.add_array("loopmap.img_std", [0.229, 0.224, 0.225])

    n_q = 0
    for name_ in sorted(mapped):
        t = mapped[name_].to(torch.float32).contiguous().numpy()
        is_linear_weight = name_.endswith(".weight") and t.ndim == 2
        if args.outtype in QTYPES and is_linear_weight:
            if t.shape[1] % QK8_0 != 0:
                print(
                    f"warning: {name_}: K={t.shape[1]} not divisible "
                    f"by {QK8_0}; keeping f32"
                )
                w.add_tensor(name_, t)
                continue
            qt = QTYPES[args.outtype]
            raw = quants.quantize(t, qt)
            w.add_tensor(name_, raw, raw_shape=raw.shape, raw_dtype=qt)
            n_q += 1
        elif (
            args.outtype == "f16" and name_.endswith(".weight") and t.ndim >= 2
        ):
            # f16 only for *.weight tensors (2-D Linear matrices and 4-D conv
            # kernels). Everything else — biases, norms, gammas, 4-D token
            # parameters (cam/register/cls/storage), rope periods — stays f32
            # so graph arithmetic never mixes dtypes.
            w.add_tensor(name_, t.astype(np.float16))
        else:
            w.add_tensor(name_, t)

    print(f"quantized matrices: {n_q}")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
