#!/usr/bin/env python3
"""Per-stage torch reference for the C++ stage dumps (plan P0.3).

`loopmap-cli --dump-dir` (a `LOOPMAP_ENABLE_DUMP=ON` build) writes every
intermediate tensor the three graphs compute. This script recomputes the same
tensors with the official torch modules and writes them **under the same
subdirectory, with the same file name and in the same ggml memory layout**, so
`cmp_stage_alignment.py` can compare them element by element.

The five stage families the plan names are all covered:

| family | files |
|---|---|
| token | `encode/cpp_conv4`, `encode/cpp_tokens0` |
| rope | `cpp_rope_{cos,sin}_bb` (root), `encode/cpp_rope_x` and |
|      | `_x1c/_x2c/_c1c/_s1c/_a2d/_b2d`, `refine*/cpp_agg_*` |
| cached | `encode/cpp_blk{0,1,3,7,11,15,19,23}`, `encode/cpp_b0_*`, |
|        | `refine*/cpp_{fused,agg_in,tap0..3,znew,signal}` |
| camera | `decode*/cpp_cam_{norm,trunk0..3,trunknorm,tok,raw}` |
| depth | `decode*/cpp_dpt{0..3}_{ln,proj,uv,resize,rn}`, |
|       | `decode*/cpp_dpt_{fused_uv,logits}`, |
|       | `decode*/vg_dp_ref4_rcu_{c1,c2}` |

ggml layout: a tensor with `ne = {n0,n1,n2,n3}` is stored with `n0` fastest, so
a torch tensor of logical shape `(n3,n2,n1,n0)` is written as-is. Every `save`
call below therefore permutes to that order first.

The RoPE tables are rebuilt exactly as `build_rope_rows` does (axial
`[Ah|Aw|Ah|Aw]`, prefix rows = identity, f64 angles cast to f32), because the
C++ deliberately reads `periods` from the checkpoint rather than recomputing
them.

Usage:
  python3 scripts/spy_torch_loopmap.py --tiny \
      --frames /tmp/loopmap-gate/tiny_ref_fixed.frames.bin \
      --S 2 --H 64 --W 64 --max-steps 2 --out /tmp/lm/stage_torch
  python3 scripts/spy_torch_loopmap.py --checkpoint models/pytorch/loopmap \
      --frames <ref>.frames.bin --S 2 --H 336 --W 512 --max-steps 2 --out ...
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loopmap.models import LoopMap  # noqa: E402
from loopmap.models.adaptive_stopping import (  # noqa: E402
    latent_stopping_signal,
)

# the encoder blocks the C++ dumps (backbone() in loopmap_graph.cpp)
BLK_DUMP = (0, 1, 3, 7, 11, 15, 19, 23)


def save(path: Path, arr) -> None:
    """Write a tensor already in ggml linear order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(
        np.asarray(arr.detach().cpu() if torch.is_tensor(arr) else arr),
        dtype=np.float32,
    ).tofile(path)


def build_rope_rows(
    hp: int, wp: int, d_head: int, prefix: int, is_sin: bool, periods
) -> np.ndarray:
    """`build_rope_rows` in loopmap_graph.cpp, bit for bit (f64 -> f32)."""
    grid = hp * wp
    n_tok = prefix + grid
    d4 = d_head // 4
    out = np.zeros((n_tok, d_head), np.float32)
    if not is_sin:
        out[:] = 1.0
    max_hw = max(hp, wp)
    per = np.asarray(periods, dtype=np.float64)
    for h in range(hp):
        for w in range(wp):
            ch = 2.0 * ((h + 0.5) / max_hw) - 1.0
            cw = 2.0 * ((w + 0.5) / max_hw) - 1.0
            row = out[prefix + h * wp + w]
            for j in range(d4):
                ah = 2.0 * math.pi * ch / per[j]
                aw = 2.0 * math.pi * cw / per[j]
                for k, val in enumerate((ah, aw, ah, aw)):
                    row[j + k * d4] = (
                        np.float32(math.sin(val))
                        if is_sin
                        else np.float32(math.cos(val))
                    )
    return out


def expand_rows(rows: np.ndarray, n_tok: int, d_head: int, nh: int, s: int):
    """`expand_rows`: {dh, nh, T, S} with d fastest, then h, t, s."""
    out = np.zeros((s, n_tok, nh, d_head), np.float32)
    for si in range(s):
        out[si, :, :, :] = rows[:n_tok, None, :]
    return out


def rope_internals(x, cos_rows, sin_rows, d_head: int):
    """x: (S, nh, T, dh) -> the seven tensors `rope_apply` dumps, in ggml order.

    ggml flattens {dh, nh, T, S} to {dh, R} with R = nh*T*S, so the torch
    tensor is first permuted to (S, T, nh, dh); the two halves are then
    contiguous views over ne0.
    """
    xt = x.permute(0, 2, 1, 3).contiguous()  # (S, T, nh, dh)
    half = d_head // 2
    x1 = xt[..., :half]
    x2 = xt[..., half:]
    c1 = cos_rows[..., :half]
    s1 = sin_rows[..., :half]
    a = x1 * c1 - x2 * s1
    b = x2 * c1 + x1 * s1
    return xt, x1, x2, c1, s1, a, b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--frames", required=True, help="the CLI's --bin file")
    ap.add_argument("--out", required=True, help="dump root")
    ap.add_argument("--S", type=int, default=2)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--W", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-steps", type=int, default=2)
    args = ap.parse_args()

    if args.tiny:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "loopmap_conftest", REPO_ROOT / "tests" / "conftest.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.make_tiny_model()
    else:
        if not args.checkpoint:
            raise SystemExit("--checkpoint or --tiny required")
        model = LoopMap.from_checkpoint(args.checkpoint)
    model = model.to(args.device).eval().requires_grad_(False)

    s, h, w = args.S, args.H, args.W
    frames = np.fromfile(args.frames, dtype=np.float32).reshape(s, 3, h, w)
    images = torch.from_numpy(frames).unsqueeze(0).to(args.device)
    out = Path(args.out)
    written: list[str] = []

    def put(rel: str, arr) -> None:
        save(out / rel, arr)
        written.append(rel)

    # ------------------------------------------------------------------ encode
    enc = model.image_encoder
    pe = enc.patch_embed
    normalized = (images - enc._image_mean) / enc._image_std
    normalized = normalized.reshape(s, 3, h, w)
    x = pe.patch_embed(normalized)  # (S, Hp, Wp, C)
    hp, wp = x.shape[1], x.shape[2]
    x = x.flatten(1, 2)  # (S, P, C)
    put("encode/cpp_conv4.bin", x)  # ggml {C, P, S}

    nh_bb = pe.blocks[0].attn.num_heads
    c_bb = x.shape[-1]
    dh_bb = c_bb // nh_bb
    nbb = 1 + int(pe.n_storage_tokens) + hp * wp
    rope_mod = pe.rope_embed
    periods_bb = rope_mod.periods.detach().cpu().numpy()
    cos_rows = build_rope_rows(
        hp, wp, dh_bb, 1 + int(pe.n_storage_tokens), False, periods_bb
    )
    sin_rows = build_rope_rows(
        hp, wp, dh_bb, 1 + int(pe.n_storage_tokens), True, periods_bb
    )
    cos_tab = expand_rows(cos_rows, nbb, dh_bb, nh_bb, s)
    sin_tab = expand_rows(sin_rows, nbb, dh_bb, nh_bb, s)
    put("cpp_rope_cos_bb.bin", cos_tab)  # ggml {dh, nh, Nbb, S}
    put("cpp_rope_sin_bb.bin", sin_tab)

    cls = pe.cls_token.expand(s, -1, -1)
    stor = pe.storage_tokens.expand(s, -1, -1)
    tokens = torch.cat([cls, stor, x], dim=1)  # (S, Nbb, C)
    put("encode/cpp_tokens0.bin", tokens)  # ggml {C, Nbb, S}

    # block 0 internals (attention() / block() in loopmap_graph.cpp)
    blk0 = pe.blocks[0]
    n1 = blk0.norm1(tokens)
    put("encode/cpp_b0_norm1.bin", n1)  # ggml {C, T, B}
    attn0 = blk0.attn
    qkv = attn0.qkv(n1)
    n_tok = qkv.shape[1]
    qkv_r = qkv.reshape(s, n_tok, 3, nh_bb, dh_bb)
    q, k, v = torch.unbind(qkv_r, 2)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (S, nh, T, dh)
    put("encode/cpp_b0_qraw.bin", qkv_r[:, :, 0].reshape(s, n_tok, c_bb))
    put("encode/cpp_b0_vraw.bin", qkv_r[:, :, 2].reshape(s, n_tok, c_bb))

    cos_t = torch.from_numpy(cos_tab).to(q.device)
    sin_t = torch.from_numpy(sin_tab).to(q.device)
    xt, x1, x2, c1, s1, a2d, b2d = rope_internals(q, cos_t, sin_t, dh_bb)
    for nm, arr in (
        ("cpp_rope_x", xt),
        ("cpp_x1c", x1),
        ("cpp_x2c", x2),
        ("cpp_c1c", c1),
        ("cpp_s1c", s1),
        ("cpp_a2d", a2d),
        ("cpp_b2d", b2d),
    ):
        put(f"encode/{nm}.bin", arr)
    q_roped = torch.cat([a2d, b2d], dim=-1).permute(0, 2, 1, 3).contiguous()
    # ggml permutes to {dh, T, nh, B} -> torch (S, nh, T, dh) is already that
    # order once flattened (d fastest, then t, h, s)
    q_perm = q_roped
    _, _, _, _, _, ka, kb = rope_internals(k, cos_t, sin_t, dh_bb)
    k_perm = torch.cat([ka, kb], dim=-1).permute(0, 2, 1, 3).contiguous()
    put("encode/cpp_b0_qperm.bin", q_perm)
    put("encode/cpp_b0_kperm.bin", k_perm)
    put("encode/cpp_b0_vperm.bin", v.contiguous())

    sdpa = torch.nn.functional.scaled_dot_product_attention(q_perm, k_perm, v)
    attn_core = sdpa.transpose(1, 2).reshape(s, n_tok, c_bb)
    put("encode/cpp_b0_fattn.bin", attn_core)  # ggml {dim, T, B}
    proj = attn0.proj(attn_core)
    put("encode/cpp_b0_proj.bin", proj)
    mid = tokens + blk0.ls1(proj)
    put("encode/cpp_b0_mid.bin", mid)
    n2 = blk0.norm2(mid)
    put("encode/cpp_b0_n2.bin", n2)
    f1 = blk0.mlp.fc1(n2)
    put("encode/cpp_b0_f1.bin", f1)
    put("encode/cpp_b0_ge.bin", torch.nn.functional.gelu(f1))

    rope_list = [
        (
            torch.from_numpy(sin_rows).to(q.device),
            torch.from_numpy(cos_rows).to(q.device),
        )
    ]
    x_list = [tokens]
    for i, blk in enumerate(pe.blocks):
        x_list = blk(x_list, rope_list)
        if i in BLK_DUMP:
            put(f"encode/cpp_blk{i}.bin", x_list[0])
    del rope_list

    patches = pe.norm(x_list[0])[:, int(pe.n_storage_tokens) + 1 :]
    # ----------------------------------------------------------------- x_0
    special = model.special_tokens(1, s)
    x0 = torch.cat([special, patches], dim=1).unflatten(0, (1, s))
    patch_grid_hw = (hp, wp)
    pts = model.patch_token_start

    # --------------------------------------------------------------- refine
    agg = model.aggregator
    nh_agg = agg.frame_blocks[0].attn.num_heads
    c_agg = model.embed_dim
    dh_agg = c_agg // nh_agg
    nagg = x0.shape[2]
    periods_agg = agg.rope_embed.periods.detach().cpu().numpy()
    cos_a = expand_rows(
        build_rope_rows(hp, wp, dh_agg, pts, False, periods_agg),
        nagg,
        dh_agg,
        nh_agg,
        s,
    )
    sin_a = expand_rows(
        build_rope_rows(hp, wp, dh_agg, pts, True, periods_agg),
        nagg,
        dh_agg,
        nh_agg,
        s,
    )
    cos_at = torch.from_numpy(cos_a).to(x0.device)
    sin_at = torch.from_numpy(sin_a).to(x0.device)

    latent = torch.zeros_like(x0)
    for step in range(1, args.max_steps + 1):
        sub = f"refine{step}"
        with torch.autocast(device_type=args.device, enabled=False):
            fused = model.token_fusion(
                torch.cat([x0.float(), latent.float()], dim=-1)
            )
        agg_in = x0 if step == 1 else fused
        put(f"{sub}/cpp_fused.bin", fused[0])  # ggml {C, Nagg, S}
        put(f"{sub}/cpp_agg_in.bin", agg_in[0])

        # aggregator frame block 0 rope internals
        flat = agg_in.reshape(s, nagg, c_agg)
        fb0 = agg.frame_blocks[0]
        h0 = fb0.norm1(flat)
        qkv_a = fb0.attn.qkv(h0).reshape(s, nagg, 3, nh_agg, dh_agg)
        qa, ka, va = (t.transpose(1, 2) for t in torch.unbind(qkv_a, 2))
        qa = fb0.attn.q_norm(qa)
        ka = fb0.attn.k_norm(ka)
        del va
        axt, ax1, ax2, ac1, as1, aa, ab = rope_internals(
            qa, cos_at, sin_at, dh_agg
        )
        for nm, arr in (
            ("cpp_agg_rope_x", axt),
            ("cpp_agg_x1c", ax1),
            ("cpp_agg_x2c", ax2),
            ("cpp_agg_c1c", ac1),
            ("cpp_agg_s1c", as1),
            ("cpp_agg_a2d", aa),
            ("cpp_agg_b2d", ab),
        ):
            put(f"{sub}/{nm}.bin", arr)

        outputs = agg(agg_in, patch_grid_hw)
        cached = [o for o in outputs if o is not None]
        for i, tap in enumerate(cached):
            put(f"{sub}/cpp_tap{i}.bin", tap[0])  # ggml {2C, Nagg, S}
        z_new = cached[-1][..., c_agg:]  # (1, S, T, C)
        put(f"{sub}/cpp_znew.bin", z_new[0])
        signal = latent_stopping_signal(latent, z_new, pts)
        put(f"{sub}/cpp_signal.bin", signal.reshape(-1))

        # ----------------------------------------------------------- decode
        dsub = f"decode{step}"
        ch = model.camera_head
        cam_tokens = cached[-1][:, :, :pts]
        cam_norm = ch.token_norm(cam_tokens)
        put(f"{dsub}/cpp_cam_norm.bin", cam_norm[0].reshape(s * pts, -1))
        camreg = cam_norm.reshape(1, s * pts, -1)
        for k, blk in enumerate(ch.trunk):
            camreg = blk(camreg, None)
            put(f"{dsub}/cpp_cam_trunk{k}.bin", camreg[0])
        camreg = camreg.reshape(1, s, pts, -1)
        put(f"{dsub}/cpp_cam_trunknorm.bin", ch.trunk_norm(camreg)[0])
        cam_tok = ch.trunk_norm(camreg[:, :, 0])
        put(f"{dsub}/cpp_cam_tok.bin", cam_tok[0])  # ggml {D2, S, 1}
        raw = ch.camera_branch(cam_tok)
        put(f"{dsub}/cpp_cam_raw.bin", raw[0])

        dh = model.dense_head
        d2 = dh.norm.normalized_shape[0]
        feats, rns = [], []
        for i, layer_idx in enumerate(dh.intermediate_layer_idx):
            tk = outputs[layer_idx]
            ln_out = dh.norm(tk)
            # the C++ slices the patch rows [Ncr, Nagg) before the 1x1 project
            ln_patch = ln_out[:, :, pts:, :]
            put(f"{dsub}/cpp_dpt{i}_ln.bin", ln_patch[0])  # ggml {D2, P, S}
            proj_in = ln_patch.permute(0, 1, 3, 2).reshape(s, d2, hp, wp)
            proj = dh.projects[i](proj_in)
            put(
                f"{dsub}/cpp_dpt{i}_proj.bin",
                proj.permute(0, 2, 3, 1).reshape(s, hp * wp, -1),
            )
            uv = dh._apply_pos_embed(proj, w, h)
            put(f"{dsub}/cpp_dpt{i}_uv.bin", uv)  # ggml {Wp, Hp, oc, S}
            rs = dh.resize_layers[i](uv)
            put(f"{dsub}/cpp_dpt{i}_resize.bin", rs)
            rn = getattr(dh.scratch, f"layer{i + 1}_rn")(rs)
            put(f"{dsub}/cpp_dpt{i}_rn.bin", rn)
            feats.append(rs)
            rns.append(rn)

        # refinenet4's resConfUnit2 internals (`vg_dp_ref4_rcu_c1/_c2`)
        rcu = dh.scratch.refinenet4.resConfUnit2
        r_in = rns[3]
        r1 = rcu.conv1(rcu.activation(r_in))
        put(f"{dsub}/vg_dp_ref4_rcu_c1.bin", r1)
        r2 = rcu.conv2(rcu.activation(r1))
        put(f"{dsub}/vg_dp_ref4_rcu_c2.bin", r2)

        fused_feat = dh.scratch_forward(feats)
        fused_uv = dh._apply_pos_embed(fused_feat, w, h)
        put(f"{dsub}/cpp_dpt_fused_uv.bin", fused_uv)
        logits = dh.proj(fused_uv)
        put(f"{dsub}/cpp_dpt_logits.bin", logits)

        latent = z_new

    (out / "spy_manifest.json").write_text(
        json.dumps({"files": sorted(written), "S": s, "H": h, "W": w}, indent=2)
        + "\n"
    )
    print(f"wrote {len(written)} stage tensors -> {out}")


if __name__ == "__main__":
    main()
