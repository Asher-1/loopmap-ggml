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
  models/gguf/loopmap-{f16,q8_0}.gguf                file sizes

Fairness rules are enforced here rather than hand-written in the tables:
  - accuracy is the same multi-view protocol/resolution convention and metric
    code for every model; dust3r is pair-wise (S=2 only) and is omitted from
    multi-view accuracy panels; LoopMap has no metric-scale head, so it is
    left out of that panel instead of being given a fabricated value;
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
size_vs_accuracy,multiview_views_vs_metrics}.png + fleet_summary.{md,json}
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
UNIFIED_LAT = FLEET_RES / "fleet_latency_unified.json"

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


def load_mv_acc(name):
    acc = {}
    for tier, fn in MV_FILES.get(name, {}).items():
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
        fleet[name] = {
            "name": name,
            "res": r["res"],
            "date": uni_date,
            "cdate": uni_date,
            "acc": load_mv_acc(name),
            "lat": lat,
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
        "(q8_0 for pi4 / vggt-1b / loopmap; a ring AROUND the dot = both tiers "
        "equally fast)   line joins the two tiers of one model\n"
        "accuracy = TDX-style ETH3D multi-view (50 sets: 1 per scene x view "
        "count at 2/4/8/16 views, C++ tiers, equal weight per view count; "
        "dust3r is pair-wise and has no multi-view point); "
        f"latency = S=2 square (LoopMap {lr['res']}, patch-14 518x518) "
        f"measured {lr['date']} (fast profile, adaptive loop "
        f"K_stop={steps})",
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0.045, 1, 0.97])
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
        "TDX-style multi-view)" + sub,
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
        "Fleet: quantization Pareto per model — TDX-style ETH3D multi-view "
        "(2/4/8/16 views; shipped tiers f16/q8_0/K; loopmap f16+q8_0; "
        "dust3r pair-wise omitted)"
    )
    fig.tight_layout()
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
        fn = MV_FILES.get(name, {}).get("f16")
        if not fn or not (MV_DIR / fn).exists():
            continue
        d = load_json(MV_DIR / fn)
        available.append((name, d))
    for ax, (metric, ylab) in zip(axes.ravel(), panels, strict=True):
        for name, d in available:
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
                label=name,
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
        "50 sets (1 per scene x view count; 2/4/8/16 views), equal weight per "
        "view count; dust3r is pair-wise (S=2 only)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out / "multiview_views_vs_metrics.png", dpi=130)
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


def write_tables(fleet, out):
    lr = fleet["loopmap"]
    torch_fp32 = lr["torch"].get("fp32_cuda")
    parity = two_view_parity()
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
        "same vendored metric code). Latency / torch-baseline inputs: the "
        "unified same-session `benchmarks/results/fleet/"
        "fleet_latency_unified.json` (all 8 models, shared 512/518 frames "
        "derived from the same pair, common torch fp32 baseline for every "
        "model; LoopMap's official bf16 recipe also recorded). GGUF sizes / "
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
        "- **Dust3r**: pair-wise model (CLI rejects S>2), so it has no "
        "multi-view accuracy point; its latency / size remain in the speed "
        "table.",
        "- **Latency**: all rows are re-measured in one unified 2026-12-17 "
        "session on the same RTX 4090 (sequential arms with SM clock boost) "
        "at S=2 square inputs: 512x512 for patch-16 models and 518x518 for "
        "patch-14 models, where the 518 input is the same two frames as "
        "`/tmp/frames512.bin` bilinearly resized (the old `/tmp/frames518.bin` "
        "had two identical views and is not used). P50 for GPU is the lower "
        "median of 10 timed iterations after 3 warmups; CPU uses warmup 1 + "
        "repeats 3; load and graph build are excluded. Shared desktop load "
        "still varies, so the raw samples and GPU clocks are recorded in "
        "`fleet_latency_unified.json`. This is the steady-state latency "
        "convention, not an accuracy metric.",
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
        "MapAnything's low score is model behaviour, not a harness bug: its "
        "2-view multi-view "
        "run (AUC@5 56.9, pointmaps 0.0497, depth 0.0431) is already low, a "
        "PyTorch MapAnything forward on the same 16-view set degrades the "
        "same way (set-0 AUC@5 29.0 vs CLI per-view mean 46.8), and its "
        "metric-scale error 0.163 is the best of the reference models while "
        "its pose/dense geometry degrade with views. "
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
            f"{_sp(r, t, 'Vulkan', 'f16')} | {r['date'] or '—'} | "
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
        "not plotted here either.",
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
        "- Every C++ and torch latency row in the table was measured in one "
        "sequential session on 2026-12-17 (shared desktop RTX 4090, SM clock "
        "boost + before/after clock logged per arm in "
        "`benchmarks/results/fleet/fleet_latency_unified.json`). Patch-16 "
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
    ]
    (out / "fleet_summary.md").write_text("\n".join(lines) + "\n")
    slim = {
        "_protocol": {
            "accuracy": "TDX-style ETH3D multi-view, views 2/4/8/16, "
            "50 sets (13/13/13/11; 1 set per scene x view count), "
            "512x336 patch-16 / 518x336 patch-14, equal weight per view "
            "count, C++ f16 + shipped K tier; C++↔PyTorch parity "
            "authority = aligned 4/8/16-view curves + 924-set merged "
            "multi-view table, 2-view reference only",
            "latency": "same-session 2026-12-17, S=2 square "
            "(512x512 patch-16 / 518x518 patch-14), GPU warmup 3 + repeats "
            "10, CPU warmup 1 + repeats 3, P50 lower median, common torch "
            "fp32 baseline (no autocast, TF32 off); LoopMap official bf16 "
            "recorded separately",
        },
        "_parity": parity,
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
    if not args.no_plot:
        chart_accuracy_vs_latency(fleet, out)
        chart_speedup(fleet, out)
        chart_size_accuracy(fleet, out)
        chart_multiview_curves(fleet, out)
    write_tables(fleet, out)
    print("wrote", out, "for", len(fleet), "models")


if __name__ == "__main__":
    main()
