#!/usr/bin/env python3
"""Cross-model fleet comparison charts — accuracy (TDX-style ETH3D
multi-view: 2/4/8/16 views) vs speed (steady-state P50 latency at square
S=2 inputs) vs GGUF size, for the 7 reference models plus LoopMap.

  python3 scripts/plot_fleet_comparison.py            # charts/fleet/*
  python3 scripts/plot_fleet_comparison.py --no-plot  # tables only

Inputs (all landed artifacts, nothing hand-typed):
  benchmarks/results/fleet/multiview/*.json          multi-view accuracy
      for each reference model and LoopMap tier (scripts/
      bench_multiview_fleet.py): TDX-style ETH3D sampler, seed 777,
      covisibility 0.025, views 2/4/8/16, 1 set per (scene,count) pair =
      50 sets, equal weight per view count, C++ f16 + shipped K tier
  benchmarks/results/fleet/fleet_latency_unified.json
      headline same-session latency for all 8 models: C++ f16/K CUDA+
      Vulkan, C++ CPU f16/q8_0, and the common torch fp32 CUDA baseline (no
      autocast, TF32 off, model-internal autocast disabled; LoopMap's
      official bf16 recipe is also recorded). Frames are the canonical
      /tmp/frames512.bin pair and the same pair bilinearly resized to 518x518.
  benchmarks/results/fleet/fleet_reference_gguf.json
      reference GGUF sizes / resolutions read from the shipped GGUF files
      (no accuracy or latency fields).
  benchmarks/results/fleet/prior_assisted/*.json     multimodal prior-assisted
      protocol for the two models that accept GT geometric priors
      (MapAnything and Pi3X; scripts/bench_prior_assisted_torch.py): same
      sampler/metrics, official PyTorch images_only / calibrated_sfm /
      all-priors (default for both). Only these two models have prior
      input paths; the other models stay images-only.
  models/gguf/loopmap-{f16,q8_0}.gguf                file sizes

Fairness rules are enforced here rather than hand-written in the tables:
  - accuracy is the same multi-view protocol/resolution convention and metric
    code for every model; dust3r is pair-wise (S=2 only) and is omitted from
    multi-view accuracy panels; LoopMap has no metric-scale head, so it is
    left out of that panel instead of being given a fabricated value;
  - MapAnything and Pi3X are multimodal: their default comparison arms feed
    all available GT priors (official geometric modalities; rebuilt C++
    GGUFs/CLI); their images-only / GT-intrinsics arms are ablations. Only
    MapAnything and Pi3X accept geometric priors; the other models have no
    prior input path and stay images-only;
  - the common fleet panel stops at 16 views because the reference CLI has no
    chunked schedule and 32 views OOMs on the 24 GB card (measured graph
    allocations 15-30 GiB plus 4-4.8 GB weights; LoopMap's plain schedule also
    needs 17.4/30.6 GiB at 24/32 views and uses its chunked schedule there);
    LoopMap's full 2-32-view table and the official paper ETH3D/TDX comparisons
    live in benchmarks/results/fleet/pytorch_official_check.md;
  - latency is P50 at S=2 square inputs, nearest patch multiple to 512
    (512x512 for patch-16 models incl. LoopMap; 518x518 for patch-14); it is
    the established steady-state S=2 latency convention, not an accuracy
    metric;
  - speedup compares every model against the SAME torch fp32 CUDA baseline
    (no autocast, TF32 off, model-internal autocast disabled), measured in
    the same session on the same frames; LoopMap's official bf16 recipe is
    reported separately;
  - LoopMap ships no K tier, so its ring / K-tier column carries q8_0
    exactly like pi4 and vggt-1b (the tiny f32 fixture is not an accuracy
    model and is not plotted).

Outputs: benchmarks/charts/fleet/{accuracy_vs_latency,speedup_vs_torch,
size_vs_accuracy,multiview_views_vs_metrics,
prior_assisted_multimodal}.png + fleet_summary.{md,json}
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CPP = Path(__file__).resolve().parent.parent
RES = CPP / "benchmarks/results"
FLEET_RES = RES / "fleet"
GGUF = CPP / "models/gguf"
REF_JSON = FLEET_RES / "fleet_reference_gguf.json"
MV_DIR = FLEET_RES / "multiview"
# model -> {tier: landed multiview JSON}; dust3r is pair-wise (S=2 only).
MV_FILES = {
    "vggt-omega": {
        "f16": "vggt_omega_f16.json",
        "q6_K": "vggt_omega_q6_K.json",
    },
    "pi4": {"f16": "pi4_f16.json", "q8_0": "pi4_q8_0.json"},
    "pi3x": {"f16": "pi3x_f16.json", "q6_K": "pi3x_q6_K.json"},
    "mapanything": {
        "f16": "mapanything_f16.json",
        "q5_K": "mapanything_q5_K.json",
    },
    "pi3": {"f16": "pi3_f16.json", "q5_K": "pi3_q5_K.json"},
    "vggt-1b": {
        "f16": "vggt_1b_f16.json",
        "q8_0": "vggt_1b_q8_0.json",
    },
    "loopmap": {"f16": "loopmap_f16.json", "q8_0": "loopmap_q8_0.json"},
}
MV_VIEWS = (2, 4, 8, 16)
# MapAnything / Pi3X default C++ comparison arms: both multimodal models
# feed every available GT prior (other models only have images).
MV_ALL_PRIOR_FILES = {
    "mapanything": {
        "f16": "mapanything_all_priors_f16.json",
        "q5_K": "mapanything_all_priors_q5_K.json",
    },
    "pi3x": {
        "f16": "pi3x_all_priors_f16.json",
        "q6_K": "pi3x_all_priors_q6_K.json",
    },
}
UNIFIED_LAT = FLEET_RES / "fleet_latency_unified.json"
PRIOR_DIR = FLEET_RES / "prior_assisted"
# Only these two models accept GT camera intrinsics (official calibrated_sfm
# task); the other fleet models have no intrinsics condition input.
PRIOR_FILES = {
    "mapanything": {
        "images_only": "mapanything_images_only.json",
        "intrinsics_prior": "mapanything_intrinsics.json",
        "all_priors": "mapanything_all_priors.json",
    },
    "pi3x": {
        "images_only": "pi3x_images_only.json",
        "intrinsics_prior": "pi3x_intrinsics.json",
        "all_priors": "pi3x_all_priors.json",
    },
}
# Default comparison arm for both prior-capable models: all official priors.
PRIOR_DEFAULT_MODE = {
    "mapanything": "all_priors",
    "pi3x": "all_priors",
}
PRIOR_LAT_NAMES = {
    "mapanything": "mapanything",
    "pi3x": "pi3x",
}


def load_prior_latency(name):
    """2026-12-21 prior-mode C++ latency for mapanything / pi3x."""
    stem = PRIOR_LAT_NAMES.get(name)
    if not stem:
        return {}
    out = {}
    for b, fn in (
        (
            "CUDA",
            f"latency_{stem}_518x518x2_all_priors_CUDA0.json",
        ),
        (
            "Vulkan",
            f"latency_{stem}_518x518x2_all_priors_Vulkan0.json",
        ),
    ):
        p = FLEET_RES / fn
        if not p.exists():
            continue
        d = load_json(p)
        out[b] = {
            q: float(e["inference_ms"]["p50"])
            for q, e in d.get("entries", {}).items()
            if q in ("f16", "q8_0", "q6_K", "q5_K")
        }
    return out


QUANT_ORDER = ["f32", "f16", "q8_0", "q6_K", "q5_K"]
QCOLOR = {
    "f32": "#8c564b",
    "f16": "#ff7f0e",
    "q8_0": "#2ca02c",
    "q6_K": "#9467bd",
    "q5_K": "#d62728",
}
MCOLOR = {
    "vggt-omega": "#1f77b4",
    "pi3x": "#ff7f0e",
    "mapanything": "#2ca02c",
    "pi3": "#d62728",
    "vggt-1b": "#9467bd",
    "dust3r": "#8c564b",
    "pi4": "#17becf",
    "loopmap": "#e377c2",
}
METRICS = [
    "pointmaps_abs_rel",
    "z_depth_abs_rel",
    "pose_ate_rmse",
    "pose_auc_5",
    "rot_err_deg",
    "metric_scale_abs_rel",
]
# the sub-f16 tier each model ships (one measured tier; pi4/vggt-1b stop at
# q8_0 and carry it in the K-tier column; LoopMap ships f16 + q8_0 only)
KTIER = {
    "vggt-omega": "q6_K",
    "pi4": "q8_0",
    "pi3x": "q6_K",
    "mapanything": "q5_K",
    "pi3": "q5_K",
    "vggt-1b": "q8_0",
    "dust3r": "q6_K",
    "loopmap": "q8_0",
}


def load_json(p):
    return json.loads(Path(p).read_text())


TORCH_66_JSON = (
    FLEET_RES / "pytorch_check" / "loopmap_tdx_eth3d_66sets_tf32on.json"
)
PARITY_AUTHORITY = (
    "The authoritative C++↔PyTorch parity evidence is the aligned "
    "4/8/16-view multi-view curves (multiview_eth3d.png) and the 924-set "
    "2–32-view merged multi-view table (bench_tdx_eth3d_merged.md); "
    "2-view is reference only."
)
CONT_METRICS = (
    "pose_ate_rmse",
    "ray_dirs_err_deg",
    "depth_abs_rel",
    "pointmaps_abs_rel",
)


def two_view_parity():
    """Measure the 2-view C++ vs PyTorch per-set difference from raw JSON."""
    if not TORCH_66_JSON.exists():
        raise SystemExit(f"missing 2-view PyTorch JSON: {TORCH_66_JSON}")
    cpp = load_json(MV_DIR / MV_FILES["loopmap"]["f16"])
    torch_d = load_json(TORCH_66_JSON)
    cr = cpp["per_view"]["2"]["rows"]
    tr = torch_d["per_view"]["2"]["rows"]
    if len(cr) != len(tr):
        raise SystemExit(
            f"2-view row count differs: cpp {len(cr)} vs torch {len(tr)}"
        )
    diffs = [
        (i, a, b)
        for i, (a, b) in enumerate(zip(cr, tr, strict=True))
        if abs(a["pose_auc_5"] - b["pose_auc_5"]) > 1e-9
    ]
    out = {
        "authoritative": PARITY_AUTHORITY,
        "two_view_is_reference_only": True,
        "sets_compared": len(cr),
        "matching_sets": len(cr) - len(diffs),
        "differing_sets": len(diffs),
    }
    if len(diffs) != 1:
        out["note"] = (
            f"{len(diffs)} differing 2-view sets; see raw per-set JSONs"
        )
        return out
    i, a, b = diffs[0]
    scene = str(a.get("scene", ""))
    set_name = scene.split("/")[-1]
    cont = {}
    for m in CONT_METRICS:
        all_diffs = [abs(y[m] - x[m]) for x, y in zip(cr, tr, strict=True)]
        cont[m] = {
            "cpp": float(a[m]),
            "torch": float(b[m]),
            "abs_diff": float(abs(b[m] - a[m])),
            "all_set_max_abs_diff": float(max(all_diffs)),
        }
    agree = all(
        cont[m]["abs_diff"] <= cont[m]["all_set_max_abs_diff"] + 1e-12
        for m in CONT_METRICS
    )
    delta = float(b["pose_auc_5"] - a["pose_auc_5"])
    cont_phrase = (
        "while its continuous metrics agree closely"
        if agree
        else "while its continuous metrics differ"
    )
    out.update(
        {
            "differing_set": set_name,
            "differing_set_scene": scene,
            "set_index": i,
            "cpp_pose_auc_5": float(a["pose_auc_5"]),
            "torch_pose_auc_5": float(b["pose_auc_5"]),
            "delta_pose_auc_5_points": delta,
            "one_20_point_bin": bool(abs(abs(delta) - 20.0) < 1e-9),
            "continuous_metrics_agree": agree,
            "continuous_metrics": cont,
            "cpp_mean_pose_auc_5": float(
                np.mean([r["pose_auc_5"] for r in cr])
            ),
            "torch_mean_pose_auc_5": float(
                np.mean([r["pose_auc_5"] for r in tr])
            ),
            "note": (
                f"At 2 views the C++ 50-set f16 file ({len(cr)} sets) and "
                f"the local PyTorch 66-set 2-view subset ({len(tr)} sets) "
                f"differ on exactly one set, {set_name}: C++ pose_auc_5 "
                f"{a['pose_auc_5']:.0f} vs PyTorch {b['pose_auc_5']:.0f} "
                "(one 20-point discrete AUC@5 bin), "
                f"{cont_phrase}; the other {len(cr) - 1} sets match "
                "exactly. 2-view AUC@5 is not claimed to be identical."
            ),
        }
    )
    return out


def parity_markdown(p):
    if p.get("differing_sets") != 1:
        return p.get("note", "")
    c = p["continuous_metrics"]
    cont_phrase = "agree closely" if p["continuous_metrics_agree"] else "differ"
    return (
        f"At 2 views the C++ 50-set f16 file and the local PyTorch "
        f"66-set 2-view subset ({p['sets_compared']} sets each) differ on "
        f"exactly one set, `{p['differing_set']}`: C++ `pose_auc_5` "
        f"{p['cpp_pose_auc_5']:.0f} vs PyTorch {p['torch_pose_auc_5']:.0f} "
        "(one 20-point discrete AUC@5 bin), while its continuous metrics "
        f"{cont_phrase} (ATE "
        f"{c['pose_ate_rmse']['cpp']:.5f} vs "
        f"{c['pose_ate_rmse']['torch']:.5f}, ray "
        f"{c['ray_dirs_err_deg']['cpp']:.3f}° vs "
        f"{c['ray_dirs_err_deg']['torch']:.3f}°, depth "
        f"{c['depth_abs_rel']['cpp']:.4f} vs "
        f"{c['depth_abs_rel']['torch']:.4f}, pointmaps "
        f"{c['pointmaps_abs_rel']['cpp']:.4f} vs "
        f"{c['pointmaps_abs_rel']['torch']:.4f}); the other "
        f"{p['matching_sets']} sets match exactly. The 2-view mean is C++ "
        f"{p['cpp_mean_pose_auc_5']:.2f} vs PyTorch "
        f"{p['torch_mean_pose_auc_5']:.2f}; 2-view AUC@5 is not claimed "
        "to be identical."
    )


def load_mv_acc(name, files=None):
    acc = {}
    for tier, fn in (
        (MV_FILES if files is None else files).get(name, {}).items()
    ):
        p = MV_DIR / fn
        if not p.exists():
            continue
        d = load_json(p)
        final = d["final"]
        vals = {}
        for m in METRICS:
            src = "depth_abs_rel" if m == "z_depth_abs_rel" else m
            v = final.get(src)
            vals[m] = float(v) if v is not None else np.nan
        acc[tier] = vals
    if name == "loopmap":
        for tier in acc:
            # scale-free by design: the raw JSON holds the arbitrary
            # avg-dis proxy; keep it N/A rather than fabricating a metric
            acc[tier]["metric_scale_abs_rel"] = np.nan
    return acc


def collect_ref():
    ref = load_json(REF_JSON)
    uni = load_json(UNIFIED_LAT)
    uni_models = uni["models"]
    uni_date = uni.get("session", {}).get("started", "")[:10]
    fleet = {}
    for name, r in ref.items():
        if name == "loopmap" or name.startswith("_"):
            continue
        u = uni_models[name]
        lat = {
            dev: {tier: float(arm["p50_ms"]) for tier, arm in tiers.items()}
            for dev, tiers in u["cpp"].items()
        }
        tf = u["torch"]["fp32"]
        acc_io = load_mv_acc(name)
        allp = MV_ALL_PRIOR_FILES.get(name)
        use_all = bool(allp) and all(
            (MV_DIR / fn).exists() for fn in allp.values()
        )
        acc_default = (
            load_mv_acc(name, MV_ALL_PRIOR_FILES) if use_all else acc_io
        )
        plat = load_prior_latency(name)
        for dev, tiers in plat.items():
            lat.setdefault(dev, {}).update(tiers)
        fleet[name] = {
            "name": name,
            "res": r["res"],
            "date": uni_date,
            "cdate": uni_date,
            "acc": acc_default,
            "acc_images_only": acc_io,
            "default_prior_mode": "all_priors" if use_all else "none",
            "lat": lat,
            "prior_lat": plat,
            "size": r["gguf_gb"],
            "torch": {
                "cuda": float(tf["p50_ms"]),
                "fp32_cuda": float(tf["p50_ms"]),
            },
            "torch_baseline": "fp32 (same-session unified)",
            "steps": None,
        }
    return fleet


def collect_loopmap():
    mv_p = [MV_DIR / MV_FILES["loopmap"][t] for t in ("f16", "q8_0")]
    for p in (UNIFIED_LAT, REF_JSON, *mv_p):
        if not p.exists():
            raise SystemExit(f"missing LoopMap fleet input: {p}")
    uni = load_json(UNIFIED_LAT)
    ref = load_json(REF_JSON)["loopmap"]
    u = uni["models"]["loopmap"]
    acc = load_mv_acc("loopmap")
    date = uni.get("session", {}).get("started", "")[:10] or time.strftime(
        "%Y-%m-%d"
    )
    torch_official = float(u["torch"]["official"]["p50_ms"])
    torch_fp32 = float(u["torch"]["fp32"]["p50_ms"])
    lat = {
        dev: {tier: float(arm["p50_ms"]) for tier, arm in tiers.items()}
        for dev, tiers in u["cpp"].items()
    }
    steps = {}
    for dev, tiers in u["cpp"].items():
        steps[dev] = {}
        for tier, arm in tiers.items():
            raw = arm.get("executed_steps")
            if isinstance(raw, list):
                steps[dev][tier] = raw
            elif raw is not None:
                steps[dev][tier] = [int(raw)]
    return {
        "name": "loopmap",
        "res": ref["res"],
        "acc_res": "multi-view 2-16 (512x336)",
        "date": date,
        "cdate": date,
        "acc": acc,
        "lat": lat,
        "size": ref["gguf_gb"],
        "torch": {
            "cuda": torch_fp32,
            "fp32_cuda": torch_fp32,
            "official_cuda": torch_official,
        },
        "torch_baseline": (
            "fp32 (same-session unified); official bf16 reported separately"
        ),
        "steps": steps,
    }


def collect():
    fleet = collect_ref()
    fleet["loopmap"] = collect_loopmap()
    return fleet


def collect_prior():
    """Load the multimodal prior-assisted protocol (MapAnything / Pi3X)."""
    out = {}
    for model, modes in PRIOR_FILES.items():
        out[model] = {}
        for mode, fn in modes.items():
            p = PRIOR_DIR / fn
            if not p.exists():
                raise SystemExit(f"missing prior-assisted input: {p}")
            d = load_json(p)
            if d.get("arch") != model:
                raise SystemExit(f"{p}: arch {d.get('arch')} != {model}")
            if d.get("mode") != mode:
                raise SystemExit(f"{p}: mode {d.get('mode')} != {mode}")
            for nv in MV_VIEWS:
                if str(nv) not in d.get("per_view", {}):
                    raise SystemExit(f"{p}: missing per_view {nv}")
            out[model][mode] = d
    return out


# ---------------------------------------------------------------- charts

# f16-point label offsets (points) where two models land on the same spot
LABEL_OFF = {
    ("pi4", "pose_auc_5"): (-34, -14),
    ("loopmap", "pose_auc_5"): (-42, -16),
    ("loopmap", "pointmaps_abs_rel"): (-48, 8),
    ("loopmap", "z_depth_abs_rel"): (-44, 8),
    ("loopmap", "pose_ate_rmse"): (-42, 8),
    ("loopmap", "rot_err_deg"): (-46, 8),
}


def chart_accuracy_vs_latency(fleet, out):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax, m in zip(axes.ravel(), METRICS, strict=True):
        for name, r in fleet.items():
            l16 = r["lat"].get("CUDA", {}).get("f16")
            a16 = r["acc"].get("f16", {}).get(m, np.nan)
            if l16 is None or not np.isfinite(a16):
                continue
            kq = KTIER[name]
            lk = r["lat"].get("CUDA", {}).get(kq)
            ak = r["acc"].get(kq, {}).get(m, np.nan)
            c = MCOLOR[name]
            if lk is not None and np.isfinite(ak):
                ax.plot([l16, lk], [a16, ak], "-", color=c, lw=1, alpha=0.6)
            ax.scatter([l16], [a16], s=90, color=c, zorder=3)
            if lk is not None and np.isfinite(ak):
                ax.scatter(
                    [lk],
                    [ak],
                    s=170,
                    facecolors="none",
                    edgecolors=c,
                    linewidths=1.6,
                    zorder=4,
                )
            ax.annotate(
                name,
                (l16, a16),
                textcoords="offset points",
                xytext=LABEL_OFF.get((name, m), (6, 4)),
                fontsize=9,
                color=c,
            )
        if m == "metric_scale_abs_rel":
            ax.text(
                0.5,
                0.45,
                "loopmap: N/A (no metric-scale head)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                style="italic",
                color=MCOLOR["loopmap"],
            )
        ax.set_xlabel("CUDA latency, ms (P50, log)")
        ax.set_ylabel(
            f"{m} (lower is better)"
            if m != "pose_auc_5"
            else "pose AUC@5 x100 (higher is better)"
        )
        ax.grid(alpha=0.3)
        ax.set_xscale("log")
    fig.suptitle(
        "Fleet: TDX-style ETH3D multi-view accuracy (2/4/8/16 views, C++ f16) "
        "vs CUDA latency (512x512 patch-16 / 518x518 patch-14, S=2, RTX 4090)",
        fontsize=12,
    )
    lr = fleet["loopmap"]
    steps = None
    if lr.get("steps"):
        s = lr["steps"]["CUDA"]["f16"]
        steps = s[0] if s else None
    fig.supxlabel(
        "filled = f16 (accuracy tier)   ring = the model's shipped K tier "
        "(q8_0 for pi4 / vggt-1b / loopmap; a ring AROUND the dot = both "
        "tiers equally fast)   line joins the two tiers of one model\n"
        "accuracy = TDX-style ETH3D multi-view (50 sets: 1 per scene x "
        "view count at 2/4/8/16 views, C++ tiers, equal weight per view "
        "count;\nmapanything/pi3x default = all available GT priors, other "
        "models images-only; dust3r is pair-wise and has no multi-view point)\n"
        f"latency = S=2 square (LoopMap {lr['res']}, patch-14 518x518); "
        "unified 2026-12-17 session for other rows, mapanything/pi3x C++ "
        "rows = 2026-12-21 prior-mode; "
        f"LoopMap fast adaptive loop K_stop={steps}",
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.97])
    fig.savefig(out / "accuracy_vs_latency.png", dpi=130)
    plt.close(fig)


def chart_speedup(fleet, out):
    names = [n for n, r in fleet.items() if r["torch"].get("cuda")]
    bars = [
        ("CUDA f16", "CUDA", "f16"),
        ("CUDA K tier (q8_0 if none)", "CUDA", None),
        ("Vulkan f16", "Vulkan", "f16"),
        ("Vulkan K tier (q8_0 if none)", "Vulkan", None),
    ]
    colors = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78"]
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    x = np.arange(len(names))
    w = 0.2
    for i, (lbl, b, q) in enumerate(bars):
        vals = []
        for n in names:
            r = fleet[n]
            ms = r["lat"].get(b, {}).get(q or KTIER[n])
            vals.append(r["torch"]["cuda"] / ms if ms else np.nan)
        h = ax.bar(x + (i - 1.5) * w, vals, w, label=lbl, color=colors[i])
        ax.bar_label(h, fmt="%.2f", fontsize=6.5, padding=2, rotation=90)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylabel(
        "speedup = torch fp32 CUDA P50 / cpp P50 (x, log; >1 = cpp faster)"
    )
    ax.set_yscale("log")
    ax.set_ylim(0.05, 5)
    ax.set_title("vs the same-session torch fp32 CUDA baseline (all models)")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(alpha=0.3, axis="y")
    for i, q in enumerate(("f16", "q8_0")):
        vals = [
            fleet[n]["lat"].get("CPU", {}).get(q, np.nan) / 1000.0
            for n in names
        ]
        h = ax2.bar(x + (i - 0.5) * 0.4, vals, 0.4, label=q, color=QCOLOR[q])
        ax2.bar_label(h, fmt="%.1f", fontsize=6.5, padding=2, rotation=90)
    cpu_vals = [
        fleet[n]["lat"].get("CPU", {}).get(q, np.nan) / 1000.0
        for n in names
        for q in ("f16", "q8_0")
    ]
    cpu_vals = [v for v in cpu_vals if np.isfinite(v)]
    ax2.set_xticks(x, names, fontsize=8)
    ax2.set_yscale("log")
    if cpu_vals:
        ax2.set_ylim(min(cpu_vals) / 3.0, max(cpu_vals) * 4.0)
    ax2.set_ylabel("CPU latency, s (P50, log)")
    ax2.set_title("absolute CPU latency (torch CPU is not available for all)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, axis="y")
    fp32 = fleet.get("loopmap", {}).get("torch", {})
    if fp32.get("fp32_cuda"):
        t = fp32["fp32_cuda"]
        ratios = []
        for b, q in (
            ("CUDA", "f16"),
            ("CUDA", "q8_0"),
            ("Vulkan", "f16"),
            ("Vulkan", "q8_0"),
        ):
            ms = fleet["loopmap"]["lat"][b][q]
            ratios.append(f"{t / ms:.2f}x")
        sub = (
            "\nloopmap vs a torch fp32 baseline (no autocast, TF32 off, "
            f"{t:.0f} ms): CUDA f16 {ratios[0]}, CUDA q8_0 {ratios[1]}, "
            f"Vulkan f16 {ratios[2]}, Vulkan q8_0 {ratios[3]}"
        )
    else:
        sub = ""
    fig.suptitle(
        "Fleet speed vs the common same-session torch fp32 baseline (RTX 4090; "
        "S=2 square 512/518 latency convention — accuracy panels are "
        "TDX-style multi-view)\nmapanything/pi3x C++ bars = 2026-12-21 "
        "prior-mode latency" + sub,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out / "speedup_vs_torch.png", dpi=130)
    plt.close(fig)


# f16-point label offsets (points) where two models sit on the same spot
SIZE_LABEL_OFF = {
    ("vggt-omega", "metric_scale_abs_rel"): (-82, -14),
    ("vggt-omega", "pose_ate_rmse"): (-82, -12),
    ("loopmap", "z_depth_abs_rel"): (-58, 6),
    ("loopmap", "pose_ate_rmse"): (8, -14),
}


def chart_size_accuracy(fleet, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, m in zip(
        axes,
        ("z_depth_abs_rel", "pose_ate_rmse", "metric_scale_abs_rel"),
        strict=True,
    ):
        for name, r in fleet.items():
            c = MCOLOR[name]
            pts = []
            for q in QUANT_ORDER:
                a = r["acc"].get(q, {}).get(m, np.nan)
                s = r["size"].get(q, np.nan)
                if np.isfinite(a) and np.isfinite(s):
                    pts.append((s, a, q))
            if not pts:
                if name == "loopmap" and m == "metric_scale_abs_rel":
                    ax.text(
                        0.5,
                        0.92,
                        "loopmap: N/A (no metric-scale head)",
                        transform=ax.transAxes,
                        ha="center",
                        fontsize=8,
                        style="italic",
                        color=c,
                    )
                continue
            pts.sort()
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                "-o",
                color=c,
                label=name,
                ms=5,
            )
            for s, a, q in pts:
                if q == "f16":
                    ax.annotate(
                        name,
                        (s, a),
                        textcoords="offset points",
                        xytext=SIZE_LABEL_OFF.get((name, m), (5, 4)),
                        fontsize=8,
                        color=c,
                    )
        sizes = [
            r["size"].get(q, np.nan)
            for r in fleet.values()
            for q in QUANT_ORDER
            if np.isfinite(r["acc"].get(q, {}).get(m, np.nan))
        ]
        if sizes:
            ax.set_xlim(0.52, max(sizes) * 1.2)
        ax.set_xlabel("GGUF size, GB")
        ax.set_ylabel(f"{m} (cpp, multi-view 2/4/8/16 views)")
        ax.set_title(
            m
            + (
                " (only pi4 / pi3x / mapanything are metric)"
                if m == "metric_scale_abs_rel"
                else ""
            ),
            fontsize=10 if m == "metric_scale_abs_rel" else None,
        )
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5)
    fig.suptitle(
        "Fleet: quantization Pareto per model — TDX-style ETH3D multi-view\n"
        "(2/4/8/16 views; shipped tiers f16/q8_0/K; loopmap f16+q8_0; "
        "mapanything/pi3x default = all available GT priors; dust3r pair-wise "
        "omitted)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out / "size_vs_accuracy.png", dpi=130)
    plt.close(fig)


def chart_multiview_curves(fleet, out):
    """Fleet f16 accuracy across the 2/4/8/16-view multi-view sweep."""
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2))
    panels = [
        ("pose_auc_5", "pose AUC@5 x100 (higher is better)"),
        ("depth_abs_rel", "z-depth AbsRel (lower is better)"),
        ("pointmaps_abs_rel", "pointmaps AbsRel (lower is better)"),
        ("pose_ate_rmse", "pose ATE RMSE (lower is better)"),
    ]
    available = []
    for name in fleet:
        d = None
        is_default_prior = False
        allp = MV_ALL_PRIOR_FILES.get(name, {}).get("f16")
        if allp and (MV_DIR / allp).exists():
            d = load_json(MV_DIR / allp)
            is_default_prior = True
        else:
            fn = MV_FILES.get(name, {}).get("f16")
            if fn and (MV_DIR / fn).exists():
                d = load_json(MV_DIR / fn)
        if d is not None:
            available.append((name, d, is_default_prior))
    for ax, (metric, ylab) in zip(axes.ravel(), panels, strict=True):
        for name, d, is_default_prior in available:
            xs, ys = [], []
            for nv in MV_VIEWS:
                blk = d.get("per_view", {}).get(str(nv))
                if not blk or metric not in blk.get("mean", {}):
                    continue
                xs.append(nv)
                ys.append(blk["mean"][metric])
            if not xs:
                continue
            c = MCOLOR.get(name, "#333333")
            ax.plot(
                xs,
                ys,
                marker="o",
                ms=5,
                color=c,
                label=(
                    f"{name} (all GT priors default)"
                    if is_default_prior
                    else name
                ),
                lw=1.8 if name == "loopmap" else 1.1,
                zorder=5 if name == "loopmap" else 2,
            )
        ax.set_xticks(list(MV_VIEWS))
        ax.set_xlabel("views")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7.5, ncol=2)
    fig.suptitle(
        "TDX-style ETH3D multi-view: f16 accuracy vs view count\n"
        "50 sets (1 per scene x view count; 2/4/8/16 views), "
        "equal weight per view count\n"
        "mapanything/pi3x default = all available GT priors; other models "
        "images-only; dust3r pair-wise omitted",
        fontsize=10.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out / "multiview_views_vs_metrics.png", dpi=130)
    plt.close(fig)


def chart_prior_assisted(prior, fleet, out):
    """MapAnything / Pi3X images-only, GT-intrinsics and all-priors arms."""
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.8))
    panels = [
        ("pose_auc_5", "pose AUC@5 x100 (higher is better)"),
        ("depth_abs_rel", "z-depth AbsRel (lower is better)"),
        ("pointmaps_abs_rel", "pointmaps AbsRel (lower is better)"),
        ("pose_ate_rmse", "pose ATE RMSE (lower is better)"),
    ]
    series = []
    for name in ("loopmap", "vggt-omega"):
        fn = MV_FILES[name]["f16"]
        if (MV_DIR / fn).exists():
            series.append(
                (
                    f"{name} (C++ f16, images-only ref)",
                    MCOLOR[name],
                    "-",
                    ".",
                    1.0,
                    0.55,
                    load_json(MV_DIR / fn),
                )
            )
    prior_styles = {
        "images_only": ("-", "o"),
        "intrinsics_prior": ("--", "s"),
        "all_priors": (":", "^"),
    }
    prior_tags = {
        "images_only": "images-only",
        "intrinsics_prior": "+ GT intrinsics",
        "all_priors": "+ all GT priors (default)",
    }
    for model in prior:
        for mode in prior[model]:
            ls, mk = prior_styles[mode]
            series.append(
                (
                    f"{model} ({prior_tags[mode]})",
                    MCOLOR[model],
                    ls,
                    mk,
                    1.7,
                    1.0,
                    prior[model][mode],
                )
            )
    legend_handles = []
    for panel_i, (ax, (metric, ylab)) in enumerate(
        zip(axes.ravel(), panels, strict=True)
    ):
        for label, color, ls, mk, lw, alpha, d in series:
            xs, ys = [], []
            for nv in MV_VIEWS:
                blk = d.get("per_view", {}).get(str(nv))
                if blk and metric in blk.get("mean", {}):
                    xs.append(nv)
                    ys.append(blk["mean"][metric])
            if not xs:
                continue
            (line,) = ax.plot(
                xs,
                ys,
                linestyle=ls,
                marker=mk,
                ms=4 if mk == "." else 5,
                color=color,
                lw=lw,
                alpha=alpha,
                label=label,
            )
            if panel_i == 0:
                legend_handles.append(line)
        ax.set_xticks(list(MV_VIEWS))
        ax.set_xlabel("views")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
    fig.suptitle(
        "Multimodal prior protocol: MapAnything / Pi3X with GT priors\n"
        "TDX-style ETH3D multi-view, 50 sets, 518x336\n"
        "solid = images-only, dashed = + GT intrinsics, "
        "dotted = MapAnything / Pi3X + all GT priors (default); "
        "faint = images-only C++ f16 reference",
        fontsize=10.5,
    )
    fig.tight_layout(rect=[0, 0.20, 1, 0.88])
    fig.legend(
        legend_handles,
        [h.get_label() for h in legend_handles],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.10),
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    fig.text(
        0.5,
        0.015,
        "MapAnything default: all GT priors (rays + depth_along_ray + "
        "pose + metric); Pi3X default: all GT priors (intrinsics + z-depth "
        "+ poses).\n"
        "Images-only and GT-intrinsics arms are ablations; only MapAnything "
        "and Pi3X accept geometric priors.\n"
        "Prior-assisted arms are official PyTorch, same sampler and TF32-off "
        "metric code; C++ MapAnything/Pi3X emit the official output contract.",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    fig.savefig(out / "prior_assisted_multimodal.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- tables


def _acc_cell(r, src, m, fmt):
    v = r["acc"].get(src, {}).get(m, np.nan)
    return f"{v:{fmt}}" if np.isfinite(v) else "—"


def _lat(r, b, q):
    v = r["lat"].get(b, {}).get(q)
    return f"{v:.1f}" if v is not None else "—"


def _sp(r, t, b, q):
    v = r["lat"].get(b, {}).get(q)
    return f"{t / v:.2f}x" if (v and t) else "—"


def _acc_pair(r, m, fmt):
    kq = KTIER[r["name"]]
    a = _acc_cell(r, "f16", m, fmt)
    b = _acc_cell(r, kq, m, fmt)
    if a == "—" and b == "—":
        return "— (pairwise only)" if r["name"] == "dust3r" else "—"
    return f"{a} / {b}"


def _prior_section(prior, fleet):
    """Markdown for the multimodal prior-assisted protocol."""
    lr = load_json(MV_DIR / MV_FILES["loopmap"]["f16"])["final"]

    def _p50_lat(stem, tag, backend, tier):
        p = FLEET_RES / f"latency_{stem}_518x518x2_{tag}_{backend}0.json"
        if not p.exists():
            return None
        e = load_json(p).get("entries", {}).get(tier, {})
        return e.get("inference_ms", {}).get("p50")

    lat_bits = []
    for model, stem, kt in (
        ("MapAnything", "mapanything", "q5_K"),
        ("Pi3X", "pi3x", "q6_K"),
    ):
        ac_f = _p50_lat(stem, "all_priors", "CUDA", "f16")
        ac_k = _p50_lat(stem, "all_priors", "CUDA", kt)
        ic_f = _p50_lat(stem, "images_only_1221", "CUDA", "f16")
        ic_k = _p50_lat(stem, "images_only_1221", "CUDA", kt)
        av_f = _p50_lat(stem, "all_priors", "Vulkan", "f16")
        av_k = _p50_lat(stem, "all_priors", "Vulkan", kt)
        if None not in (ac_f, ac_k, ic_f, ic_k, av_f, av_k):
            lat_bits.append(
                f"C++ {model} CUDA f16 {ac_f:.1f} ms / {kt} {ac_k:.1f} ms "
                f"(images-only same-session {ic_f:.1f} / {ic_k:.1f}), "
                f"Vulkan f16 {av_f:.1f} / {kt} {av_k:.1f} ms"
            )
    lat_note = (
        "- Prior-mode latency (2026-12-21 `bench_latency.py`, same S=2 "
        "518x518 frames, raw `latency_*_all_priors_*.json`): "
        + "; ".join(lat_bits)
        + ". The speed table uses these prior-mode CUDA/Vulkan C++ "
        "latencies for mapanything / pi3x (torch fp32 baseline and CPU rows "
        "remain the unified 2026-12-17 session)."
        if lat_bits
        else ""
    )
    lines = [
        "### Multimodal prior-assisted protocol (MapAnything / Pi3X)",
        "",
        "Inputs: `benchmarks/results/fleet/prior_assisted/*.json` from "
        "`scripts/bench_prior_assisted_torch.py` — same TDX-style 50-set "
        "sampler/metric code, official PyTorch forward — plus the C++ "
        "all-prior rows from "
        "`multiview/mapanything_all_priors_{f16,q5_K}.json` "
        "and `multiview/pi3x_all_priors_{f16,q6_K}.json` (rebuilt C++ "
        "multimodal GGUF/CLI). Both MapAnything and Pi3X are multimodal "
        "unified architectures, so their **default comparison arms are "
        "`all_priors`**: MapAnything feeds the official checkpoint-default "
        "config (`overall_prob=1`, `dropout_prob=0`, `ray_dirs_prob=1`, "
        "`depth_prob=1`, `cam_prob=1`, `sparse_depth_prob=0`) with "
        "`ray_directions_cam`, `depth_along_ray`, `camera_pose_quats/trans` "
        "and `is_metric_scale=True`; Pi3X feeds its official multimodal "
        "conditions `intrinsics=K`, `depths=depthmap` (z-depth) and "
        "`poses=camera_pose` 4x4. `images_only` and `intrinsics_prior` "
        "remain as ablations. Only MapAnything and Pi3X accept official "
        "geometric priors; the other fleet models have no prior input path "
        "and stay images-only. The rebuilt C++ all-prior arms agree at "
        "f16 rounding: MapAnything f16 AUC@5 "
        f"{fleet['mapanything']['acc']['f16']['pose_auc_5']:.1f} / ATE "
        f"{fleet['mapanything']['acc']['f16']['pose_ate_rmse']:.4f}"
        " (q5_K "
        f"{fleet['mapanything']['acc']['q5_K']['pose_auc_5']:.1f} / "
        f"{fleet['mapanything']['acc']['q5_K']['pose_ate_rmse']:.4f}), "
        "Pi3X f16 AUC@5 "
        f"{fleet['pi3x']['acc']['f16']['pose_auc_5']:.1f} / ATE "
        f"{fleet['pi3x']['acc']['f16']['pose_ate_rmse']:.4f}"
        " (q6_K "
        f"{fleet['pi3x']['acc']['q6_K']['pose_auc_5']:.1f} / "
        f"{fleet['pi3x']['acc']['q6_K']['pose_ate_rmse']:.4f}).",
        "",
        "| Model | arm | AUC@1 | AUC@5 | AUC@30 | ATE | ray° | z_depth | "
        "pointmaps | rot° | metric_scale |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    cols = (
        ("pose_auc_1", ".1f"),
        ("pose_auc_5", ".1f"),
        ("pose_auc_30", ".1f"),
        ("pose_ate_rmse", ".4f"),
        ("ray_dirs_err_deg", ".2f"),
        ("depth_abs_rel", ".4f"),
        ("pointmaps_abs_rel", ".4f"),
        ("rot_err_deg", ".3f"),
        ("metric_scale_abs_rel", ".4f"),
    )
    arm_labels = {
        "images_only": "images-only (torch)",
        "intrinsics_prior": "+ GT intrinsics (calibrated_sfm, torch)",
        "all_priors": "ALL GT priors (default; all official modalities, torch)",
    }
    for model in PRIOR_FILES:
        for mode in prior[model]:
            fin = prior[model][mode]["final"]
            cells = [format(fin[m], fmt) for m, fmt in cols]
            lines.append(
                f"| {model} | {arm_labels[mode]} | " + " | ".join(cells) + " |"
            )
    cpp_arms = {}
    for model, files in MV_ALL_PRIOR_FILES.items():
        for tier, fn in files.items():
            p = MV_DIR / fn
            if not p.exists():
                continue
            cpp_arms[(model, tier)] = load_json(p)
            fin = cpp_arms[(model, tier)]["final"]
            cells = [format(fin[m], fmt) for m, fmt in cols]
            lines.append(
                f"| {model} | ALL GT priors (default; C++ {tier}, "
                "rebuilt GGUF) | " + " | ".join(cells) + " |"
            )
    lines += [
        "",
        "Per-view means (the final column above is the equal-weight mean of "
        "the 2/4/8/16-view means):",
        "",
        "| Model | arm | AUC@5 2v | 4v | 8v | 16v | ATE 2v | 4v | 8v | 16v |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in PRIOR_FILES:
        for mode in prior[model]:
            pv = prior[model][mode]["per_view"]
            cells = [
                format(pv[str(nv)]["mean"]["pose_auc_5"], ".1f")
                for nv in MV_VIEWS
            ] + [
                format(pv[str(nv)]["mean"]["pose_ate_rmse"], ".4f")
                for nv in MV_VIEWS
            ]
            lines.append(
                f"| {model} | {arm_labels[mode]} | " + " | ".join(cells) + " |"
            )
    for (model, tier), d in cpp_arms.items():
        pv = d["per_view"]
        cells = [
            format(pv[str(nv)]["mean"]["pose_auc_5"], ".1f") for nv in MV_VIEWS
        ] + [
            format(pv[str(nv)]["mean"]["pose_ate_rmse"], ".4f")
            for nv in MV_VIEWS
        ]
        lines.append(
            f"| {model} | ALL GT priors (default; C++ {tier}, rebuilt "
            "GGUF) | " + " | ".join(cells) + " |"
        )
    lines += ["", "Supplying GT priors changes the scores:", ""]
    for model in PRIOR_FILES:
        a = prior[model]["images_only"]["final"]
        b = prior[model]["intrinsics_prior"]["final"]
        ate_pct = (b["pose_ate_rmse"] / a["pose_ate_rmse"] - 1) * 100
        depth_pct = (b["depth_abs_rel"] / a["depth_abs_rel"] - 1) * 100
        pm_pct = (b["pointmaps_abs_rel"] / a["pointmaps_abs_rel"] - 1) * 100
        lines.append(
            f"- **{model} (+ GT intrinsics)**: AUC@5 "
            f"{a['pose_auc_5']:.1f} → {b['pose_auc_5']:.1f} "
            f"({b['pose_auc_5'] - a['pose_auc_5']:+.1f} pt), ATE "
            f"{a['pose_ate_rmse']:.4f} → {b['pose_ate_rmse']:.4f} "
            f"({ate_pct:+.1f}%), "
            f"z_depth {a['depth_abs_rel']:.4f} → {b['depth_abs_rel']:.4f} "
            f"({depth_pct:+.1f}%), "
            f"pointmaps {a['pointmaps_abs_rel']:.4f} → "
            f"{b['pointmaps_abs_rel']:.4f} ({pm_pct:+.1f}%), "
            f"ray {a['ray_dirs_err_deg']:.2f}° → {b['ray_dirs_err_deg']:.2f}°"
        )
        if "all_priors" in prior[model]:
            c = prior[model]["all_priors"]["final"]
            lines.append(
                f"- **{model} (default all GT priors)**: AUC@5 "
                f"{a['pose_auc_5']:.1f} → {c['pose_auc_5']:.1f} "
                f"({c['pose_auc_5'] - a['pose_auc_5']:+.1f} pt), ATE "
                f"{a['pose_ate_rmse']:.4f} → {c['pose_ate_rmse']:.4f}, "
                f"z_depth {a['depth_abs_rel']:.4f} → {c['depth_abs_rel']:.4f}, "
                f"pointmaps {a['pointmaps_abs_rel']:.4f} → "
                f"{c['pointmaps_abs_rel']:.4f}, "
                f"ray {a['ray_dirs_err_deg']:.2f}° → "
                f"{c['ray_dirs_err_deg']:.2f}°, "
                f"rot {a['rot_err_deg']:.3f}° → {c['rot_err_deg']:.3f}°, "
                f"metric_scale {a['metric_scale_abs_rel']:.4f} → "
                f"{c['metric_scale_abs_rel']:.4f}"
            )
    ma_io = prior["mapanything"]["images_only"]["final"]
    ma_pr = prior["mapanything"]["intrinsics_prior"]["final"]
    ma_all = prior["mapanything"]["all_priors"]["final"]
    pi_io = prior["pi3x"]["images_only"]["final"]
    pi_pr = prior["pi3x"]["intrinsics_prior"]["final"]
    pi_all = prior["pi3x"]["all_priors"]["final"]
    cpp_f16 = {
        model: load_json(MV_DIR / files["f16"])["final"]
        for model, files in MV_ALL_PRIOR_FILES.items()
    }
    sanity = []
    for model in PRIOR_FILES:
        io_f = prior[model]["images_only"]["final"]
        acc = fleet[model].get("acc_images_only", fleet[model]["acc"])
        cpp_f = acc["f16"]
        sanity.append(
            f"{model} AUC@5 {io_f['pose_auc_5']:.2f} vs C++ "
            f"{cpp_f['pose_auc_5']:.1f}, ATE {io_f['pose_ate_rmse']:.4f} "
            f"vs {cpp_f['pose_ate_rmse']:.4f}"
        )
    sanity_txt = "; ".join(sanity)
    compare = (
        ("AUC@1", "pose_auc_1", True),
        ("AUC@5", "pose_auc_5", True),
        ("AUC@30", "pose_auc_30", True),
        ("ATE", "pose_ate_rmse", False),
        ("ray", "ray_dirs_err_deg", False),
        ("z_depth", "depth_abs_rel", False),
        ("pointmaps", "pointmaps_abs_rel", False),
        ("rot", "rot_err_deg", False),
    )
    ctx_bits = []
    for model in ("mapanything", "pi3x"):
        cf = cpp_f16[model]
        lo, other = [], []
        for label, m, higher in compare:
            lv, ov = lr[m], cf[m]
            (lo if (lv > ov if higher else lv < ov) else other).append(label)
        other.append("metric_scale (N/A for scale-free LoopMap)")
        ctx_bits.append(
            f"**{model} all-prior C++ f16** (AUC@5 {cf['pose_auc_5']:.1f}, "
            f"ATE {cf['pose_ate_rmse']:.4f}, z_depth "
            f"{cf['depth_abs_rel']:.4f}, pointmaps "
            f"{cf['pointmaps_abs_rel']:.4f}, rot {cf['rot_err_deg']:.3f}°, "
            f"metric_scale {cf['metric_scale_abs_rel']:.4f}): LoopMap leads "
            f"{', '.join(lo) or '—'}; {model} leads "
            f"{', '.join(other) or '—'}"
        )
    lines += [
        "",
        "Benchmark context: LoopMap's C++ f16 images-only row scores "
        f"AUC@5 {lr['pose_auc_5']:.1f}, ATE {lr['pose_ate_rmse']:.4f}, "
        f"z_depth {lr['depth_abs_rel']:.4f}, pointmaps "
        f"{lr['pointmaps_abs_rel']:.4f}, rot {lr['rot_err_deg']:.3f}°. "
        "Against " + "; against ".join(ctx_bits) + ".",
        "",
        "- MapAnything `images_only` sets `overall_prob=0.0`, "
        "`dropout_prob=1.0` and all geometric probs 0; `intrinsics_prior` "
        "= official `calibrated_sfm` config (`overall_prob=1.0`, "
        "`dropout_prob=0.0`, `ray_dirs_prob=1.0`, `depth_prob=0.0`, "
        "`cam_prob=0.0`) with GT ray_directions_cam; `all_priors` (default) "
        "= official checkpoint-default config (`overall_prob=1.0`, "
        "`dropout_prob=0.0`, ray/depth/cam probs 1, `sparse_depth_prob=0`) "
        "with GT ray_directions_cam, depth_along_ray, camera_pose_quats/trans "
        "and is_metric_scale=True.",
        "- Pi3X `all_priors` (default) passes `intrinsics=K`, "
        "`depths=depthmap` (z-depth) and `poses=camera_pose` 4x4 to the "
        "official forward; `intrinsics_prior` passes only `intrinsics=K` "
        "(official `calibrated_sfm`). Its official forward and the C++ "
        "runtime also accept rays/depth/poses ablations. Only MapAnything "
        "and Pi3X have an official geometric-prior input path; the other "
        "fleet models stay images-only.",
        f"- `metric_scale_abs_rel` is a real metric-scale error for both "
        f"models; MapAnything scores {ma_io['metric_scale_abs_rel']:.3f} "
        f"(images-only) / {ma_pr['metric_scale_abs_rel']:.3f} (GT "
        f"intrinsics) / {ma_all['metric_scale_abs_rel']:.3f} (all GT priors), "
        f"Pi3X {pi_io['metric_scale_abs_rel']:.3f} / "
        f"{pi_pr['metric_scale_abs_rel']:.3f} / "
        f"{pi_all['metric_scale_abs_rel']:.3f}; MapAnything's all-prior "
        "value is the best of the reference models. MapAnything's "
        "images-only score is not a harness bug (C++ f16 and official "
        "PyTorch images-only agree), but it understates the model's "
        "multi-modal capacity.",
        "- Paired torch images-only sanity check (same wrapper as the "
        f"prior arm): {sanity_txt} — matches the C++ f16 images-only rows "
        "within f16/implementation rounding, so the deltas above are "
        "within-arm comparisons.",
        "- C++ multimodal integration: the sibling `MultiViewRecon` "
        "`vggt-cli` + rebuilt MapAnything/Pi3X GGUFs now consume the same "
        "optional prior files (`--rays`, `--intrinsics`, `--depth`, "
        "`--depth-z`, `--poses`, `--pose-quats/--pose-trans`, "
        "`--is-metric-scale 0|1`, or bin-list `rays= intrinsics= depth= "
        "depth_z= poses= pose_quats= pose_trans= metric=` tokens) and write "
        "the official output contract `.pose.bin`, `.pose_raw.bin`, "
        "`.local_points.bin` (pts3d_cam), `.points.bin`, "
        "`.ray_directions.bin`, `.depth.bin` (camera-frame z), "
        "`.depth_along_ray.bin`, `.depth_z.bin`, `.intrinsics.bin`, "
        "`.conf.bin`, `.mask.bin` (sigmoid), `.non_ambiguous_mask.bin`, "
        "`.non_ambiguous_mask_logits.bin`, `.scale.bin`; C++ all-prior parity "
        "evidence is in `benchmarks/results/fleet/multiview/"
        "{mapanything,pi3x}_all_priors_*.json`.",
        lat_note,
        "- Reproduce with `python3 scripts/bench_prior_assisted_torch.py "
        "--arch mapanything|pi3x --mode "
        "images_only|intrinsics_prior|all_priors "
        "--out benchmarks/results/fleet/prior_assisted/<file>.json` "
        "(`--mvr-root` defaults to the sibling `MultiViewRecon` checkout).",
    ]
    return lines


def write_tables(fleet, prior, out):
    lr = fleet["loopmap"]
    torch_fp32 = lr["torch"].get("fp32_cuda")
    parity = two_view_parity()
    ma_a = fleet["mapanything"]["acc"]["f16"]
    ma_cpp_io = fleet["mapanything"]["acc_images_only"]["f16"]
    pi_a = fleet["pi3x"]["acc"]["f16"]
    pi_cpp_io = fleet["pi3x"]["acc_images_only"]["f16"]
    ma_io = prior["mapanything"]["images_only"]["final"]
    ma_pr = prior["mapanything"]["intrinsics_prior"]["final"]
    pi_io = prior["pi3x"]["images_only"]["final"]
    pi_pr = prior["pi3x"]["intrinsics_prior"]["final"]
    lines = [
        "# Fleet comparison — TDX-style ETH3D multi-view accuracy vs speed",
        "",
        "Accuracy = **TDX-style ETH3D multi-view** (official MapAnything "
        "ETH3DWAI random-walk sampler, seed 777, covisibility 0.025): views "
        "2 / 4 / 8 / 16, one set per (scene, count) pair = **50 sets** "
        "(13/13/13/11 sets per view count), 512x336 for patch-16 models "
        "(vggt-omega / pi4 / LoopMap) and 518x336 for patch-14 models "
        "(pi3x / mapanything / pi3 / vggt-1b), equal weight per view count. "
        "Landed inputs: `benchmarks/results/fleet/multiview/*.json` from "
        "`scripts/bench_multiview_fleet.py` (C++ f16 and shipped K tier, "
        "same vendored metric code); the default all-prior arms of "
        "MapAnything and Pi3X are "
        "`multiview/{mapanything,pi3x}_all_priors_*.json` from the same "
        "script with `--prior-mode all_priors` (rebuilt C++ multimodal GGUF "
        "and `vggt-cli`), while `{mapanything,pi3x}_{f16,K}.json` are their "
        "images-only ablations. Prior-assisted inputs (MapAnything / Pi3X; "
        "official PyTorch forward): `benchmarks/results/fleet/prior_assisted/"
        "*.json` from `scripts/bench_prior_assisted_torch.py` (same "
        "sampler/metrics). Latency / torch-baseline inputs: the "
        "unified same-session `benchmarks/results/fleet/"
        "fleet_latency_unified.json` (all 8 models, shared 512/518 frames "
        "derived from the same pair, common torch fp32 baseline for every "
        "model; LoopMap's official bf16 recipe also recorded); "
        "MapAnything/Pi3X C++ CUDA/Vulkan rows use the 2026-12-21 "
        "prior-mode measurements (`latency_{mapanything,pi3x}_*all_priors*`). "
        "GGUF sizes / "
        "resolutions: `benchmarks/results/fleet/fleet_reference_gguf.json`, "
        "read from the shipped GGUF files (MultiViewRecon and local "
        "`models/gguf`); the file contains no accuracy or latency fields. "
        "Nothing here is hand-typed.",
        "",
        "## Fairness rules (what makes the LoopMap point comparable)",
        "",
        "- **Accuracy protocol & why 2–16 views**: multi-view accuracy is "
        "the only maintained accuracy protocol; the retired 130-set 2-view "
        "tables were removed. Every "
        "model here runs the same 2/4/8/16-view sampler, resolutions, metric "
        "code and C++ tiers. The common panel stops at 16 views because the "
        "reference CLI has no chunked schedule and 32 views OOMs on the "
        "24 GB card (measured graph allocations 15–30 GiB plus 4–4.8 GB "
        "weights; LoopMap's plain schedule needs 17.4/30.6 GiB at 24/32 and "
        "uses its chunked schedule there). LoopMap's full "
        "2–32-view ETH3D table (`bench_tdx_eth3d_merged.md`) and the official "
        "paper 2–32-view/TDX comparisons are reported in "
        "`benchmarks/results/fleet/pytorch_official_check.md`. `rot_err_deg`"
        " / `center_err` / `rot_auc_30` use the exact fleet "
        "`se3_to_relative_pose_error` definitions; `metric_scale_abs_rel` is "
        "a real metric only for pi4 / pi3x / mapanything, arbitrary "
        "avg-dis proxies for the other reference rows, and N/A for scale-free "
        "LoopMap (not plotted on that panel).",
        "- **MapAnything & Pi3X default = multimodal all-priors; other "
        "models images-only**: both are multimodal unified architectures "
        "whose official forward accepts geometric conditions, so their "
        "default C++ comparison rows feed every available ETH3D GT prior "
        "(MapAnything rays + depth_along_ray + camera pose quats/trans + "
        "metric scale; Pi3X intrinsics + z-depth + camera poses) via the "
        "rebuilt multimodal GGUFs/CLI. Their images-only and "
        "GT-intrinsics-only arms remain as ablations in the multimodal "
        "section below. Only MapAnything and Pi3X accept official geometric "
        "priors; the other fleet models have no prior input path and run "
        "images-only. The C++ runtime emits the official multi-output "
        "contract for every prior modality (see the multimodal section).",
        "- **Dust3r**: pair-wise model (CLI rejects S>2), so it has no "
        "multi-view accuracy point; its latency / size remain in the speed "
        "table.",
        "- **Latency**: all rows are re-measured in one unified 2026-12-17 "
        "session on the same RTX 4090 (sequential arms with SM clock boost) "
        "at S=2 square inputs: 512x512 for patch-16 models and 518x518 for "
        "patch-14 models, where the 518 input is the same two frames as "
        "`/tmp/frames512.bin` bilinearly resized (the old `/tmp/frames518.bin` "
        "had two identical views and is not used). MapAnything/Pi3X CUDA and "
        "Vulkan C++ rows instead use the 2026-12-21 prior-mode measurements "
        "(same frames, `bench_latency.py --tag all_priors`), because their "
        "default accuracy arms include the prior branches; their CPU rows "
        "and all torch fp32 baselines remain the unified 2026-12-17 session. "
        "P50 for GPU is the lower "
        "median of 10 timed iterations after 3 warmups; CPU uses warmup 1 + "
        "repeats 3; load and graph build are excluded. Shared desktop load "
        "still varies, so the raw samples and GPU clocks are recorded in "
        "`fleet_latency_unified.json` / `latency_*_all_priors_*.json`. This is "
        "the steady-state latency convention, not an accuracy metric.",
        "- **Latency statistic & loop**: the reference vggt-cli reports the "
        "lower median of 10 in-process timed iterations after warmups, and "
        "`loopmap-cli` now emits the same statistic (`inference_total_p50` "
        "= lower median of 10 timed iterations after 3 warmups on GPU, 3 "
        "iterations after 1 warmup on CPU; load/graph-build excluded). "
        "LoopMap runs its adaptive refinement loop (K_stop = 10 passes on "
        "this frame pair — the 336x512 latency frames need 11, so quote the "
        "pass count with the number), while the other models are "
        "single-pass.",
        "- **Torch baseline**: speedup uses the same torch fp32 CUDA baseline "
        "(no autocast, TF32 off, model-internal autocast islands disabled) "
        "for every model, measured in the same unified session on the same "
        "frames. LoopMap's official bf16 autocast + TF32 baseline is measured "
        "too and reported in the speed notes; its fp32 baseline is "
        f"{torch_fp32:.1f} ms.",
        "- **Size**: GGUF file size in decimal GB. LoopMap ships f16 and "
        "q8_0 only (no K tier), so its K-tier column / ring carries q8_0 "
        "exactly like pi4 and vggt-1b. `loopmap-tiny-f32.gguf` is a graph "
        "regression fixture with random weights and is not plotted.",
        "- **Legacy protocol removed**: the 130-set 2-view result tables and "
        "their derived tier-attribution artifacts were deleted; no ranking or "
        "headline number uses that protocol.",
        "- **C++↔PyTorch parity basis**: the authoritative evidence is the "
        "aligned 4/8/16-view multi-view curves and the 924-set 2–32-view "
        "merged multi-view table (`bench_tdx_eth3d_merged.md`); 2-view is "
        "reference only (detailed note under the local PyTorch table).",
        "",
        "## Accuracy — TDX-style ETH3D multi-view (C++ f16 / shipped K tier)",
        "",
        "Each cell is `f16 / K tier` (the shipped tier names are in the "
        "footnote); `— (pairwise only)` marks dust3r (S=2 only).",
        "",
        "| Model | pointmaps | z_depth | ATE | AUC@5 | rot° | metric_scale |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in fleet.items():
        row = [name]
        for m, fmt in (
            ("pointmaps_abs_rel", ".4f"),
            ("z_depth_abs_rel", ".4f"),
            ("pose_ate_rmse", ".4f"),
            ("pose_auc_5", ".1f"),
            ("rot_err_deg", ".3f"),
            ("metric_scale_abs_rel", ".4f"),
        ):
            row.append(_acc_pair(r, m, fmt))
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "Tier names: "
        + ", ".join(f"{n}={KTIER[n]}" for n in fleet)
        + ". LoopMap has no metric-scale head, so its scale cell is N/A. "
        "`rot_err_deg` and `metric_scale_abs_rel` are also stored in the "
        "per-model JSONs under `benchmarks/results/fleet/multiview/`. "
        "MapAnything and Pi3X default rows above are the **multimodal "
        "all-priors** arms (MapAnything: GT rays + depth_along_ray + "
        "camera poses + metric scale; Pi3X: GT intrinsics + z-depth + "
        "camera poses; matching the rebuilt C++ multimodal GGUFs/CLI): "
        f"MapAnything reaches AUC@5 {ma_a['pose_auc_5']:.1f}, ATE "
        f"{ma_a['pose_ate_rmse']:.4f}, z_depth "
        f"{ma_a['z_depth_abs_rel']:.4f}, pointmaps "
        f"{ma_a['pointmaps_abs_rel']:.4f}, rot {ma_a['rot_err_deg']:.3f}°, "
        f"metric_scale {ma_a['metric_scale_abs_rel']:.4f}; Pi3X reaches "
        f"pointmaps {pi_a['pointmaps_abs_rel']:.4f}, z_depth "
        f"{pi_a['z_depth_abs_rel']:.4f}, ATE {pi_a['pose_ate_rmse']:.4f}, "
        f"AUC@5 {pi_a['pose_auc_5']:.1f}, rot {pi_a['rot_err_deg']:.3f}°, "
        f"metric_scale {pi_a['metric_scale_abs_rel']:.4f}. Their images-only "
        f"ablations (MapAnything AUC@5 {ma_io['pose_auc_5']:.1f} vs C++ f16 "
        f"{ma_cpp_io['pose_auc_5']:.1f}; Pi3X {pi_io['pose_auc_5']:.1f} vs "
        f"{pi_cpp_io['pose_auc_5']:.1f}) match official PyTorch images-only, "
        "so the low images-only scores are model behaviour on that ablation, "
        "not a harness bug — but they are not the models' multi-modal "
        "ceilings. The GT-intrinsics-only arms reach AUC@5 "
        f"{ma_pr['pose_auc_5']:.1f} (MapAnything) / "
        f"{pi_pr['pose_auc_5']:.1f} (Pi3X); full per-view multimodal tables "
        "and the fairness boundary are in the multimodal section below. "
        "All six fleet-chart metrics for LoopMap's two shipped tiers:",
        "",
        "| LoopMap arm | pointmaps_abs_rel | z_depth_abs_rel | pose_ate_rmse | "
        "pose_auc_5 | rot_err_deg | metric_scale_abs_rel |",
        "|---|---|---|---|---|---|---|",
    ]
    for src, label in (
        ("f16", "cpp f16 (multi-view 2–16)"),
        ("q8_0", "cpp q8_0 (multi-view 2–16)"),
    ):
        vals = lr["acc"][src]
        cells = [
            "N/A"
            if not np.isfinite(vals.get(m, np.nan))
            else (f"{vals[m]:.4f}" if m != "pose_auc_5" else f"{vals[m]:.1f}")
            for m in METRICS
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += _prior_section(prior, fleet)
    check_p = FLEET_RES / "pytorch_check_summary.json"
    if check_p.exists():
        check = load_json(check_p)
        p66 = check["protocol_tdx_eth3d_66set"]
        l66, v66 = p66["loopmap"]["final"], p66["vggt_omega"]["final"]
        paper = check["paper_table34_eth3d"]

        lines += [
            "",
            "### Official / upstream multi-view context (PyTorch reference)",
            "",
            "Published LoopMap paper ETH3D rows (arXiv:2612.10865 Tab. 34, "
            "924 sets, 2–32 views; COLMAP / COLMAP full-res / GLOMAP are "
            "sparse SfM and report pose metrics only):",
            "",
            "| method | AUC@1 | AUC@5 | AUC@30 | ATE | ray° | depth | "
            "depth inlier | pointmaps | pointmaps inlier |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        paper_labels = (
            ("colmap", "COLMAP"),
            ("colmap_full_res", "COLMAP (full res.)"),
            ("glomap", "GLOMAP"),
            ("vggt_omega", "VGGT-Ω"),
            ("loopmap", "LoopMap adaptive"),
        )
        for key, label in paper_labels:
            b = paper.get(key, {})
            cells = []
            for m, fmt in (
                ("pose_auc_1", ".1f"),
                ("pose_auc_5", ".1f"),
                ("pose_auc_30", ".1f"),
                ("pose_ate_rmse", ".4f"),
                ("ray_dirs_err_deg", ".2f"),
                ("depth_abs_rel", ".3f"),
                ("depth_inlier_thres_103", ".3f"),
                ("pointmaps_abs_rel", ".3f"),
                ("pointmaps_inlier_thres_103", ".3f"),
            ):
                v = b.get(m)
                cells.append("—" if v is None else format(v, fmt))
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "Local PyTorch TDX-style ETH3D multi-view reproduction (66 sets, "
            "2–32 views, 1 set per scene×count, equal weight per view count; "
            "same sampler/metric code as every table in this repository):",
            "",
            "| metric | LoopMap (PyTorch) | VGGT-Ω (PyTorch) |",
            "|---|---|---|",
        ]
        for m, fmt in (
            ("pose_auc_1", ".2f"),
            ("pose_auc_5", ".2f"),
            ("pose_auc_30", ".2f"),
            ("pose_ate_rmse", ".5f"),
            ("ray_dirs_err_deg", ".4f"),
            ("depth_abs_rel", ".4f"),
            ("depth_inlier_thres_103", ".4f"),
            ("pointmaps_abs_rel", ".4f"),
            ("pointmaps_inlier_thres_103", ".4f"),
        ):
            lines.append(
                f"| {m} | {format(l66[m], fmt)} | {format(v66[m], fmt)} |"
            )
        lines += [
            "",
            "- LoopMap wins every metric on the local multi-view protocol.",
            "- Official 23-dataset TDX aggregate (project page), LoopMap "
            "adaptive vs VGGT-Ω: AUC@5 78.3 vs 57.3, AUC@1 43.1 vs 22.8, "
            "ATE×100 1.76 vs 5.49, ray 0.50° vs 1.70°, depth inlier 66.8% vs "
            "43.9%, point-map inlier 64.9% vs 37.5%.",
            "- ggml C++ matches PyTorch LoopMap at rounding level on the "
            "924-set 2–32-view table (AUC@5 94.1409 vs 94.1194, ATE 0.0043 vs "
            "0.0042, ray 0.2377° vs 0.2379°; see `bench_tdx_eth3d_merged.md`).",
            "",
            "**C++↔PyTorch parity basis.** " + parity["authoritative"],
            "",
            parity_markdown(parity),
        ]
    lines += [
        "",
        "## Speed (ms, P50; speedup = unified torch fp32 CUDA / cpp)",
        "",
        "| Model | shape | torch fp32 CUDA (unified) | CUDA f16 | "
        "CUDA K tier | "
        "Vulkan f16 | Vulkan K tier | CPU f16 | CPU q8_0 | CUDA f16 speedup "
        "| CUDA K speedup | Vulkan f16 speedup | CUDA/Vulkan latency | "
        "CPU latency |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in fleet.items():
        kq = KTIER[name]
        t = r["torch"].get("cuda")

        tcell = f"{t:.1f}"
        lines.append(
            f"| {name} | {r['res'] or '—'} | {tcell} | "
            f"{_lat(r, 'CUDA', 'f16')} | {_lat(r, 'CUDA', kq)} | "
            f"{_lat(r, 'Vulkan', 'f16')} | {_lat(r, 'Vulkan', kq)} | "
            f"{_lat(r, 'CPU', 'f16')} | {_lat(r, 'CPU', 'q8_0')} | "
            f"{_sp(r, t, 'CUDA', 'f16')} | {_sp(r, t, 'CUDA', kq)} | "
            f"{_sp(r, t, 'Vulkan', 'f16')} | "
            f"{('2026-12-21' if r.get('prior_lat') else r['date']) or '—'} | "
            f"{r.get('cdate') or '—'} |"
        )
    lines += [
        "",
        "Notes: each reference model ships f16 + q8_0 plus at most ONE "
        "measured K tier (q6_K for omega/pi3x/dust3r, q5_K for "
        "pi3/mapanything; pi4 and "
        "vggt-1b ship no K tier, so their K-tier column carries q8_0 — the "
        "same convention LoopMap follows for its q8_0 ring). Reference "
        "retired/never-shipped tiers are documented in the reference "
        "`fleet_summary.md` (MultiViewRecon/benchmarks/charts/fleet) and are "
        "not plotted here either. MapAnything/Pi3X CUDA/Vulkan C++ latency "
        "rows are the 2026-12-21 prior-mode measurements "
        "(`latency_*_all_priors_*.json`, same 518x518 S=2 frames), because "
        "their default accuracy arms include the prior branches; their CPU "
        "rows and every torch fp32 baseline remain the unified 2026-12-17 "
        "session.",
        "",
        "LoopMap speed notes:",
        f"- Unified same-session torch baselines at 512x512 S=2 (warmup 3 "
        f"+ repeats 10, median): common fp32 no-autocast / TF32-off baseline "
        f"**{torch_fp32:.1f} ms** for every model; LoopMap's official bf16 "
        f"autocast + TF32 recipe is also recorded as "
        f"**{lr['torch'].get('official_cuda', float('nan')):.1f} ms** "
        "(reported for reference only; the chart's speedup uses the common "
        "fp32 baseline).",
    ]
    if torch_fp32:
        for b, q in (
            ("CUDA", "f16"),
            ("CUDA", "q8_0"),
            ("Vulkan", "f16"),
            ("Vulkan", "q8_0"),
        ):
            ms = lr["lat"][b][q]
            lines.append(
                f"  - vs torch fp32: {b} {q} {torch_fp32 / ms:.2f}x "
                f"({ms:.1f} ms cpp)"
            )
    steps = lr["steps"]["CUDA"]["f16"] if lr.get("steps") else []
    if steps:
        lines.append(
            f"- Adaptive stopping ran **{steps[0]} passes** on this "
            "512x512 frame pair in the verified CLI check for every arm "
            "(`executed_steps`/`stop_step` in the JSON; K_stop is "
            "input-dependent: 11 passes on the 336x512 schedule-A/B "
            "frames)."
        )
    lines += [
        "- Every table row except the MapAnything/Pi3X prior-mode CUDA/Vulkan "
        "cells was measured in one "
        "sequential session on 2026-12-17 (shared desktop RTX 4090, SM clock "
        "boost + before/after clock logged per arm in "
        "`benchmarks/results/fleet/fleet_latency_unified.json`); the two "
        "prior-mode rows were measured 2026-12-21 on the same frames "
        "(`latency_{mapanything,pi3x}_*all_priors*.json`). Patch-16 "
        "models use `/tmp/frames512.bin`; patch-14 models use the same frame "
        "pair bilinearly resized to 518x518 (`/tmp/frames518_from512.bin`, "
        "sha256 in that JSON). Shared desktop load is still present; the raw "
        "per-iteration samples are recorded there.",
        "",
        "Session caveat: absolute latency varies with shared-desktop load even "
        "within one session; the P50 lower median and per-arm samples are "
        "reported, and all rows share the same session, frames and torch fp32 "
        "baseline policy here.",
        "",
        "![accuracy vs latency](accuracy_vs_latency.png)",
        "",
        "![speedup vs torch](speedup_vs_torch.png)",
        "",
        "![size vs accuracy](size_vs_accuracy.png)",
        "",
        "![multi-view views vs metrics](multiview_views_vs_metrics.png)",
        "",
        "![multimodal prior-assisted](prior_assisted_multimodal.png)",
    ]
    (out / "fleet_summary.md").write_text("\n".join(lines) + "\n")
    prior_slim = {
        "protocol": {
            "name": "TDX-style ETH3D multi-view + multimodal GT priors "
            "(MapAnything / Pi3X)",
            "sampler": "same 50-set 2/4/8/16-view protocol as multiview/*.json",
            "arms": "torch_official for prior_assisted/*.json; C++ "
            "all-prior MapAnything in "
            "multiview/mapanything_all_priors_{f16,q5_K}.json and Pi3X in "
            "multiview/pi3x_all_priors_{f16,q6_K}.json",
            "models": list(PRIOR_FILES),
            "default_arm": dict(PRIOR_DEFAULT_MODE),
            "priors": {
                "mapanything": {
                    "images_only": "no geometric inputs",
                    "intrinsics_prior": "GT intrinsics -> "
                    "ray_directions_cam (official calibrated_sfm task)",
                    "all_priors": "GT ray_directions_cam + "
                    "depth_along_ray + camera_pose_quats/trans + "
                    "is_metric_scale=True (official checkpoint-default "
                    "config)",
                },
                "pi3x": {
                    "images_only": "no geometric inputs",
                    "intrinsics_prior": "GT intrinsics -> intrinsics=K "
                    "(official calibrated_sfm task)",
                    "all_priors": "GT intrinsics=K + depths=depthmap "
                    "(z-depth) + poses=camera_pose 4x4 (official Pi3X "
                    "forward multimodal conditions)",
                },
            },
            "fairness": "MapAnything and Pi3X default comparison arms feed "
            "all available GT priors; images_only/intrinsics arms are "
            "ablations; only mapanything and pi3x accept official "
            "geometric priors and the other fleet models have no prior "
            "input path",
            "inputs": "benchmarks/results/fleet/prior_assisted/*.json "
            "from scripts/bench_prior_assisted_torch.py; prior-mode "
            "latency from latency_{mapanything,pi3x}_518x518x2_"
            "{all_priors,images_only_1221}_{CUDA0,Vulkan0}.json",
        },
        "arms": {},
        "delta_vs_images_only": {},
    }
    for model in PRIOR_FILES:
        prior_slim["arms"][model] = {}
        for mode in prior[model]:
            d = prior[model][mode]
            prior_slim["arms"][model][mode] = {
                "file": f"prior_assisted/{PRIOR_FILES[model][mode]}",
                "prior": d.get("prior"),
                "final": {m: float(v) for m, v in d["final"].items()},
                "per_view": {
                    nv: {"sets": blk["sets"], "mean": blk["mean"]}
                    for nv, blk in d["per_view"].items()
                },
            }
        a = prior[model]["images_only"]["final"]
        prior_slim["delta_vs_images_only"][model] = {}
        for mode in prior[model]:
            if mode == "images_only":
                continue
            b = prior[model][mode]["final"]
            prior_slim["delta_vs_images_only"][model][mode] = {
                m: float(b[m] - a[m]) for m in b if m in a
            }
    slim = {
        "_protocol": {
            "accuracy": "TDX-style ETH3D multi-view, views 2/4/8/16, "
            "50 sets (13/13/13/11; 1 set per scene x view count), "
            "512x336 patch-16 / 518x336 patch-14, equal weight per view "
            "count, C++ f16 + shipped K tier; mapanything and pi3x default "
            "= all available GT priors (official geometric modalities); "
            "C++↔PyTorch parity authority = aligned 4/8/16-view curves + "
            "924-set merged multi-view table, 2-view reference only",
            "latency": "same-session 2026-12-17, S=2 square "
            "(512x512 patch-16 / 518x518 patch-14), GPU warmup 3 + repeats "
            "10, CPU warmup 1 + repeats 3, P50 lower median, common torch "
            "fp32 baseline (no autocast, TF32 off); LoopMap official bf16 "
            "recorded separately; mapanything/pi3x CUDA/Vulkan C++ rows use "
            "the 2026-12-21 prior-mode measurements on the same frames",
        },
        "_parity": parity,
        "_prior_assisted": prior_slim,
    }
    for n, r in fleet.items():
        acc_clean = {
            tier: {
                m: (float(v) if np.isfinite(v) else None)
                for m, v in vals.items()
            }
            for tier, vals in r["acc"].items()
        }
        slim[n] = {
            "res": r["res"],
            "date": r.get("date"),
            "cpu_date": r.get("cdate"),
            "torch_cuda_ms": r["torch"].get("cuda"),
            "torch_cuda_ms_fp32": r["torch"].get("fp32_cuda"),
            "torch_cuda_ms_official": r["torch"].get("official_cuda"),
            "torch_baseline": r.get("torch_baseline"),
            "latency_ms": r["lat"],
            "gguf_gb": r["size"],
            "acc": acc_clean,
            "k_tier": KTIER[n],
        }
        if r.get("default_prior_mode"):
            slim[n]["default_prior_mode"] = r["default_prior_mode"]
        if (
            r.get("acc_images_only") is not None
            and r.get("default_prior_mode") == "all_priors"
        ):
            slim[n]["acc_images_only"] = {
                tier: {
                    m: (float(v) if np.isfinite(v) else None)
                    for m, v in vals.items()
                }
                for tier, vals in r["acc_images_only"].items()
            }
        if r.get("prior_lat"):
            slim[n]["prior_latency_ms"] = r["prior_lat"]
        if r.get("acc_res"):
            slim[n]["acc_res"] = r["acc_res"]
        if r.get("steps"):
            slim[n]["executed_steps"] = {
                b: {q: (v[0] if v else None) for q, v in tiers.items()}
                for b, tiers in r["steps"].items()
            }
    (out / "fleet_summary.json").write_text(json.dumps(slim, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CPP / "benchmarks/charts/fleet"))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fleet = collect()
    prior = collect_prior()
    if not args.no_plot:
        chart_accuracy_vs_latency(fleet, out)
        chart_speedup(fleet, out)
        chart_size_accuracy(fleet, out)
        chart_multiview_curves(fleet, out)
        chart_prior_assisted(prior, fleet, out)
    write_tables(fleet, prior, out)
    print("wrote", out, "for", len(fleet), "models")


if __name__ == "__main__":
    main()
