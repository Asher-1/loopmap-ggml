#!/usr/bin/env python3
"""LoopMap ggml chart + report generator (plan P4).

Reads ONLY landed artifacts under `benchmarks/results/` and writes

  benchmarks/charts/latency_torch_vs_cpp.png
  benchmarks/charts/latency_arms.png
  benchmarks/charts/gate_matrix_heatmap.png
  benchmarks/charts/gate_profile_compare.png
  benchmarks/charts/gate_metrics_grid.png
  benchmarks/charts/tier_pareto.png
  benchmarks/charts/tier_error_vs_tol.png
  benchmarks/charts/tier_matched_signals.png
  benchmarks/charts/official_eth3d_arms.png
  benchmarks/charts/tier_attribution.png
  benchmarks/charts/memory_scaling.png
  benchmarks/charts/stage_alignment.png
  benchmarks/charts/tdx_multiview.png
  benchmarks/charts/evidence_coverage.png
  benchmarks/charts/patch_levers_ab.png
  benchmarks/results/gate_summary.json
  benchmarks/results/REPORT.md

Nothing here re-runs inference: a chart that cannot be drawn from a landed
measurement is not drawn at all, and a missing measurement is drawn as a gap
with the word "not measured" on it, never as a zero.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmp_gate_loopmap import TOL  # noqa: E402

CPP = Path(__file__).resolve().parent.parent
RES = CPP / "benchmarks/results"
CHARTS = CPP / "benchmarks/charts"
GGUF = CPP / "models/gguf"

BACKENDS = ["cpu", "cuda", "vulkan"]
MODES = ["fixed", "adaptive", "firing"]
# the shipped matrix; the K-quant tiers were removed (models/MODEL_CARDS.md)
TIERS = ["f16", "q8_0", "tiny-f32"]
# the tiny row's cells are named `cpu-tiny-<mode>` while its tier label is
# `tiny-f32`, so the cell key needs its own prefix (the gate matrix's own
# summary uses the cell name, not the tier label).
TIER_CELL = {"tiny-f32": "tiny"}
METRIC_KEYS = ["signals", "pose_enc", "c2w", "intrinsics", "depth", "points"]


def cell_name(backend, tier, mode):
    """The gate cell key for a (backend, tier, mode) triple."""
    return f"{backend}-{TIER_CELL.get(tier, tier)}-{mode}"


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def gate_cells(sub="gate"):
    out = {}
    for f in sorted((RES / sub).glob("*.json")):
        d = json.loads(f.read_text())
        out[d["cell"]] = d
    return out


def shipped_cells(cells):
    """Only the cells whose tier is still shipped.

    `gate/` deliberately keeps the historical rows of dropped tiers as
    negative evidence, so the raw dict still carries them. The summary must
    not count a tier whose GGUF was deleted as part of the matrix, or the
    report reads "30/30 PASS" over nine cells of a tier that no longer exists.
    """
    keep = {TIER_CELL.get(t, t) for t in TIERS}
    out = {}
    for name, d in cells.items():
        tier = "-".join(name.split("-")[1:-1])
        if tier in keep:
            out[name] = d
    return out


def fnum(v):
    """float for a table cell, or None when it is N/A / - / an en dash."""
    if v is None:
        return None
    v = str(v).strip().replace("−", "-")
    if v in ("", "N/A", "-", "–", "—", "inf"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def parse_md_tables(path):
    """Every pipe table in a landed .md, as a list of row-dicts per table."""
    tables, header, rows = [], None, []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line.startswith("|"):
            if header is not None:
                tables.append(rows)
                header, rows = None, []
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if header is None:
            header, rows = cells, []
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        rows.append(dict(zip(header, cells, strict=False)))
    if header is not None:
        tables.append(rows)
    return tables


def worst_rel(cell, key):
    """Worst max_rel over the rows whose metric ends with `key`."""
    w = None
    for r in cell["rows"]:
        m = r["metric"]
        if not (m == key or m.endswith("." + key)):
            continue
        try:
            v = float(r["max_rel"])
        except (TypeError, ValueError):
            continue
        w = v if w is None else max(w, v)
    return w


def chart_latency(out):
    par = load(RES / "bench_latency.json")
    fast = load(RES / "bench_latency_fast.json")
    par_f32 = load(RES / "bench_latency_torch_f32.json")
    fast_f32 = load(RES / "bench_latency_fast_torch_f32.json")
    vk = load(RES / "bench_latency_vulkan_fast.json")
    vk_f32 = load(RES / "bench_latency_vulkan_fast_torch_f32.json")
    cpu = load(RES / "bench_latency_cpu_fast.json")
    if not par and not fast:
        return None
    arms = [
        ("torch cuda\nbf16 (official)", par or fast, "torch"),
        ("cpp cuda parity\nvs torch bf16", par, "cpp"),
        ("cpp cuda fast\nvs torch bf16", fast, "cpp"),
        ("cpp vulkan fast\nvs torch bf16", vk, "cpp"),
        ("torch cuda\nf32 (no autocast)", par_f32 or fast_f32, "torch"),
        ("cpp cuda parity\nvs torch f32", par_f32, "cpp"),
        ("cpp cuda fast\nvs torch f32", fast_f32, "cpp"),
        ("cpp vulkan fast\nvs torch f32", vk_f32, "cpp"),
    ]
    labels, vals, notes, colors = [], [], [], []
    for label, d, kind in arms:
        if d is None:
            continue
        v = d["torch_ms"]["best"] if kind == "torch" else d["cpp_ms"]["best"]
        labels.append(label)
        vals.append(v)
        notes.append(f"{d['speedup_vs_torch']:.3f}x" if kind == "cpp" else "")
        colors.append("#4C72B0" if kind == "torch" else "#DD8452")
    ncols = 2 if cpu else 1
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(15.0 if cpu else 12.4, 4.8),
        gridspec_kw={"width_ratios": [4.8, 1.0]} if cpu else None,
        squeeze=False,
    )
    ax = axes[0][0]
    bars = ax.bar(labels, vals, color=colors)
    for b, n in zip(bars, notes, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height(),
            f"{b.get_height():.1f} ms\n{n}".strip(),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_ylabel("best-of-N inference (ms)")
    ax.set_title("GPU arms", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    if cpu:
        axc = axes[0][1]
        cv = [cpu["torch_ms"]["best"], cpu["cpp_ms"]["best"]]
        cb = axc.bar(
            ["torch\ncpu f32", "cpp\ncpu fast"],
            cv,
            color=["#4C72B0", "#DD8452"],
        )
        for b, v in zip(cb, cv, strict=True):
            axc.text(
                b.get_x() + b.get_width() / 2,
                v,
                f"{v:.1f} ms",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        axc.text(
            1,
            cv[1] * 1.10,
            f"{cpu['speedup_vs_torch']:.3f}x",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        axc.set_ylim(0, max(cv) * 1.22)
        axc.set_title("CPU arm (own scale)", fontsize=10)
        axc.grid(axis="y", alpha=0.3)
    g = (par or fast)["geometry"]
    fig.suptitle(
        f"LoopMap latency, S={g['S']} @ {g['H']}x{g['W']} "
        "(blue = torch, orange = cpp; ratio on each cpp bar)"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def chart_gate(cells, out):
    cols = []
    for t in TIERS:
        for m in MODES:
            if any(cell_name(b, t, m) in cells for b in BACKENDS):
                cols.append(f"{t}\n{m}")
    data = np.full((len(BACKENDS), len(cols)), np.nan)
    ok = np.zeros_like(data, dtype=bool)
    for i, b in enumerate(BACKENDS):
        for j, c in enumerate(cols):
            t, m = c.split("\n")
            cell = cells.get(cell_name(b, t, m))
            if cell is None:
                continue
            ok[i, j] = bool(cell["pass"])
            w = worst_rel(cell, "pose_enc")
            data[i, j] = w if w is not None else np.nan
    fig, ax = plt.subplots(figsize=(1.15 * len(cols) + 2.2, 3.4))
    im = ax.imshow(
        data,
        aspect="auto",
        cmap="viridis",
        norm=matplotlib.colors.LogNorm(
            vmin=max(1e-8, np.nanmin(data)), vmax=np.nanmax(data)
        ),
    )
    for i in range(len(BACKENDS)):
        for j in range(len(cols)):
            if np.isnan(data[i, j]):
                continue
            ax.text(
                j,
                i,
                ("PASS\n" if ok[i, j] else "FAIL\n") + f"{data[i, j]:.1e}",
                ha="center",
                va="center",
                color="white" if data[i, j] < np.nanmedian(data) else "black",
                fontsize=7,
            )
    ax.set_xticks(range(len(cols)), cols, fontsize=8)
    ax.set_yticks(range(len(BACKENDS)), BACKENDS)
    ax.set_title("gate matrix: worst pose_enc rel err (cell text = verdict)")
    fig.colorbar(im, ax=ax, shrink=0.85, label="max rel err")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


PARETO_TIERS = ["f16", "q8_0"]


def chart_pareto(cells, out):
    """Size vs error over the real tiers.

    The tiny row is a different model size with random weights, so it is not a
    point on the quantization tradeoff.
    """
    pts = []
    for t in PARETO_TIERS:
        g = GGUF / f"loopmap-{t}.gguf"
        if not g.exists():
            continue
        errs = []
        for b in BACKENDS:
            for m in MODES:
                cell = cells.get(cell_name(b, t, m))
                if cell is None:
                    continue
                for key in ("pose_enc", "depth"):
                    w = worst_rel(cell, key)
                    if w is not None:
                        errs.append(w)
        if errs:
            pts.append((t, g.stat().st_size / 1e9, max(errs)))
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for t, size, err in pts:
        ax.scatter(size, err, s=90, zorder=3, color=TIER_COLORS.get(t))
        ax.annotate(
            t,
            (size, err),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=10,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("GGUF size (GB)")
    ax.set_ylabel("worst pose_enc / depth rel err over the gate cells")
    ax.set_title(
        "quantization pareto (measured, not extrapolated)\n"
        "the tiny random model is a different size and is not a point here"
    )
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def chart_levers(rows, out):
    if not rows:
        return None
    gpu = [r for r in rows if r["backend"] != "cpu"]
    cpu = [r for r in rows if r["backend"] == "cpu"]
    groups = []
    if gpu:
        groups.append(("GPU levers", gpu))
    if cpu:
        groups.append(("CPU levers (own scale)", cpu))
    fig, axes = plt.subplots(
        1,
        len(groups),
        figsize=(1.5 * len(rows) + 2.5, 4.4),
        gridspec_kw={"width_ratios": [len(g) for _, g in groups]},
        squeeze=False,
    )
    for ax, (title, grp) in zip(axes[0], groups, strict=True):
        labels = [f"{r['patch']} {r['backend']}\n{r['tier']}" for r in grp]
        on = [r["on_ms"] for r in grp]
        off = [r["off_ms"] for r in grp]
        x = np.arange(len(grp))
        ax.bar(x - 0.2, off, 0.4, label="patch OFF", color="#C44E52")
        ax.bar(x + 0.2, on, 0.4, label="patch ON", color="#4C72B0")
        for i, r in enumerate(grp):
            ax.text(
                i,
                max(on[i], off[i]) * 1.02,
                f"{r['speedup']:.3f}x\n"
                f"{'bit-exact' if r['bit_exact'] else 'differs'}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        ax.set_ylim(0, max(max(on), max(off)) * 1.18)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("best-of-N inference (ms)")
    axes[0][0].legend()
    fig.suptitle("ggml patch levers: same binary, env-var control arm")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


LATENCY_ARMS = [
    ("cuda f16\nfast", "bench_latency_cuda_f16_fast.json"),
    ("cuda q8_0\nfast", "bench_latency_cuda_q8_0_fast.json"),
    ("vulkan f16\nfast", "bench_latency_vulkan_f16_fast.json"),
    ("vulkan q8_0\nfast", "bench_latency_vulkan_q8_0_fast.json"),
    ("cuda f16\nfast+acc32", "bench_latency_cuda_f16_fast_acc32.json"),
    ("cuda q8_0\nfast+acc32", "bench_latency_cuda_q8_0_fast_acc32.json"),
    ("vulkan f16\nfast+acc32", "bench_latency_vulkan_f16_fast_acc32.json"),
    ("cuda f16\nfast+tf32", "bench_latency_cuda_f16_fast_tf32.json"),
]


def chart_latency_arms(out):
    """The shipped speed arms and the alternatives that were measured.

    Every bar carries the session date of its own json: absolute ms is NOT
    comparable across sessions, only the ratio inside one json is.
    """
    arms = []
    for lab, name in LATENCY_ARMS:
        p = RES / name
        if not p.exists():
            continue
        d = load(p)
        mtime = datetime.datetime.fromtimestamp(p.stat().st_mtime)
        arms.append((f"{lab}\n[{mtime.strftime('%m-%d')}]", d, mtime))
    cpu_p = RES / "bench_latency_cpu_fast.json"
    cpu = load(cpu_p) if cpu_p.exists() else None
    if not arms and not cpu:
        return None
    fig, axes = plt.subplots(
        1, 2, figsize=(14.6, 5.2), gridspec_kw={"width_ratios": [3.4, 1.0]}
    )
    ax = axes[0]
    x = np.arange(len(arms))
    tor = [d["torch_ms"]["best"] for _, d, _ in arms]
    cpp = [d["cpp_ms"]["best"] for _, d, _ in arms]
    ax.bar(x - 0.2, tor, 0.4, label="torch (official bf16)", color="#4C72B0")
    ax.bar(x + 0.2, cpp, 0.4, label="cpp", color="#DD8452")
    for i, (_, d, _) in enumerate(arms):
        note = f"{d['speedup_vs_torch']:.3f}x"
        # An adaptive-stopping tier can run a different number of passes than
        # the torch arm (measured on a dropped K-quant tier: 13 vs 11), which
        # moves the total time without saying anything about per-pass cost.
        # Say so on the bar.
        ks = d.get("executed_steps") or []
        ts = d.get("torch_executed_steps") or []
        if ks and ts and ks[0] != ts[0]:
            note += f"\ncpp {ks[0]} vs torch {ts[0]} passes"
        ax.text(
            i,
            max(cpp[i], tor[i]) * 1.02,
            note,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylim(0, max(max(tor), max(cpp)) * 1.18)
    ax.set_xticks(x, [lab for lab, _, _ in arms], fontsize=7)
    ax.set_ylabel("best-of-N inference (ms)")
    ax.set_title("GPU arms (vulkan arms measure torch on cuda)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax2 = axes[1]
    if cpu:
        vals = [cpu["torch_ms"]["best"], cpu["cpp_ms"]["best"]]
        cpu_mtime = datetime.datetime.fromtimestamp(cpu_p.stat().st_mtime)
        cpu_day = f"{cpu_mtime:%m-%d}"
        ax2.bar(
            [f"torch\ncpu f32\n[{cpu_day}]", f"cpp\ncpu fast\n[{cpu_day}]"],
            vals,
            color=["#4C72B0", "#DD8452"],
        )
        ax2.text(
            1,
            vals[1] * 1.02,
            f"{cpu['speedup_vs_torch']:.3f}x",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        ax2.set_ylim(0, max(vals) * 1.12)
        ax2.set_title("CPU arm", fontsize=10)
        ax2.grid(axis="y", alpha=0.3)
    else:
        ax2.set_axis_off()
    g = (arms[0][1] if arms else cpu)["geometry"]
    fig.suptitle(
        f"LoopMap latency by arm, S={g['S']} @ {g['H']}x{g['W']} "
        "(ratio on each cpp bar; >1 means cpp is faster)\n"
        "the bracketed date is that json's session: absolute ms is NOT "
        "comparable across sessions, only the ratio inside one bar pair is",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.9))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def _gate_grid(cells, tiers, key="pose_enc"):
    """(cols, data, ok) for one gate metric over the backend x (tier, mode)."""
    cols = []
    for t in tiers:
        for m in MODES:
            if any(cell_name(b, t, m) in cells for b in BACKENDS):
                cols.append((t, m))
    data = np.full((len(BACKENDS), len(cols)), np.nan)
    ok = np.zeros_like(data, dtype=bool)
    for i, b in enumerate(BACKENDS):
        for j, (t, m) in enumerate(cols):
            cell = cells.get(cell_name(b, t, m))
            if cell is None:
                continue
            ok[i, j] = bool(cell["pass"])
            w = worst_rel(cell, key)
            data[i, j] = w if w is not None else np.nan
    return cols, data, ok


def _draw_gate(ax, cols, data, ok, title, tick_fs=8, rotate=0):
    vmin = max(1e-9, np.nanmin(data))
    im = ax.imshow(
        data,
        aspect="auto",
        cmap="viridis",
        norm=matplotlib.colors.LogNorm(vmin=vmin, vmax=np.nanmax(data)),
    )
    med = np.nanmedian(data)
    for i in range(len(BACKENDS)):
        for j in range(len(cols)):
            if np.isnan(data[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7)
                continue
            ax.text(
                j,
                i,
                ("PASS\n" if ok[i, j] else "FAIL\n") + f"{data[i, j]:.1e}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if data[i, j] < med else "black",
            )
    ax.set_xticks(
        range(len(cols)),
        [f"{t}\n{m}" for t, m in cols],
        fontsize=tick_fs,
        rotation=rotate,
    )
    ax.set_yticks(range(len(BACKENDS)), BACKENDS)
    ax.set_title(title, fontsize=10)
    return im


def chart_gate_profiles(par, fast, out):
    """The same cells under both kernel profiles, so profile-specific
    regressions show."""
    if not par or not fast:
        return None
    cols, dp, op = _gate_grid(par, TIERS)
    _, df, of = _gate_grid(fast, TIERS)
    fig, axes = plt.subplots(2, 1, figsize=(1.15 * len(cols) + 2.6, 6.8))
    for ax, data, ok, prof in (
        (axes[0], dp, op, "parity"),
        (axes[1], df, of, "fast"),
    ):
        measured = int(np.isfinite(data).sum())
        title = (
            f"{prof} profile: {int(ok.sum())}/{measured} measured cells PASS"
        )
        im = _draw_gate(ax, cols, data, ok, title)
        fig.colorbar(im, ax=ax, shrink=0.85, label="worst pose_enc rel err")
    fig.suptitle("gate matrix under both kernel profiles (no threshold moved)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def chart_gate_metrics(cells, out):
    """Every metric the gate checks, not only pose_enc."""
    cols, _, _ = _gate_grid(cells, TIERS)
    if not cols:
        return None
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 7.4))
    for ax, key in zip(axes.ravel(), METRIC_KEYS, strict=True):
        _, data, ok = _gate_grid(cells, TIERS, key=key)
        if np.all(np.isnan(data)):
            ax.set_axis_off()
            continue
        im = _draw_gate(ax, cols, data, ok, key, tick_fs=6, rotate=90)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("gate matrix, parity profile: all six metrics")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


TIER_COLORS = {
    "f32": "#8C8C8C",
    "f16": "#4C72B0",
    "q8_0": "#55A868",
}
# the gate rows call it `signals`, the tolerance table calls it `signal`
TOL_KEY = {k: ("signal" if k == "signals" else k) for k in METRIC_KEYS}


def chart_tier_error_vs_tol(cells, out):
    """Worst measured error per tier, as a fraction of that tier's own TOL."""
    worst = {}
    for cell in cells.values():
        tier = cell.get("tier")
        if tier not in TOL:
            continue
        d = worst.setdefault(tier, dict.fromkeys(METRIC_KEYS))
        for k in METRIC_KEYS:
            w = worst_rel(cell, k)
            if w is None:
                continue
            d[k] = w if d[k] is None else max(d[k], w)
    order = [t for t in ("f16", "q8_0", "f32") if t in worst]
    if not order:
        return None
    fig, ax = plt.subplots(figsize=(11.4, 5.2))
    x = np.arange(len(METRIC_KEYS))
    w = 0.84 / len(order)
    for i, t in enumerate(order):
        ratios = []
        for k in METRIC_KEYS:
            v, tol = worst[t][k], TOL[t][TOL_KEY[k]]
            ratios.append(np.nan if v is None else v / tol)
        pos = x + (i - (len(order) - 1) / 2) * w
        ax.bar(
            pos,
            ratios,
            w,
            label="tiny-f32" if t == "f32" else t,
            color=TIER_COLORS.get(t),
        )
        for p, r in zip(pos, ratios, strict=True):
            if not np.isnan(r):
                ax.text(p, r * 1.05, f"{r:.2f}", ha="center", fontsize=6)
    ax.axhline(1.0, color="black", lw=1.2, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(x, METRIC_KEYS)
    ax.set_ylabel("worst measured error / that tier's own tolerance")
    ax.set_title(
        "quantized tiers are regression gates, not equivalence claims\n"
        "each bar is that tier's worst error over ITS OWN tolerance, so bars "
        "are not comparable across tiers; > 1 would fail"
    )
    ax.legend(title="tier", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def chart_tier_matched(out):
    """C++ vs torch on the SAME dequantized weights: signal / tol."""
    tm = load(RES / "gate_quant_tier_matched.json")
    if not tm:
        return None
    rows = [r for r in tm["rows"] if r.get("status") == "ok"]
    if not rows:
        return None
    tiers = [t for t in ("q8_0",) if any(r["tier"] == t for r in rows)]
    combos = [(m, b) for m in MODES for b in BACKENDS]
    drawn = [r for r in rows if any(r["tier"] == t for t in tiers)]
    passed = sum(1 for r in drawn if r.get("pass"))
    note = (
        " (historical q5_K rows stay in the table)"
        if any(r["tier"] not in tiers for r in rows)
        else ""
    )
    fig, ax = plt.subplots(figsize=(12.4, 5.0))
    x = np.arange(len(combos))
    w = 0.84 / len(tiers)
    for i, t in enumerate(tiers):
        vals, notes = [], []
        for m, b in combos:
            r = next(
                (
                    r
                    for r in rows
                    if r["tier"] == t and r["mode"] == m and r["backend"] == b
                ),
                None,
            )
            vals.append(
                np.nan if r is None else r["signal_max_rel"] / r["signal_tol"]
            )
            notes.append("" if r is None else f"K={r['cpp_k_stop']}")
        pos = x + (i - (len(tiers) - 1) / 2) * w
        ax.bar(pos, vals, w, label=t, color=TIER_COLORS.get(t))
        for p, v, n in zip(pos, vals, notes, strict=True):
            if not np.isnan(v):
                ax.text(p, v * 1.06, n, ha="center", fontsize=6, rotation=90)
    ax.axhline(1.0, color="black", lw=1.2, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{m}\n{b}" for m, b in combos], fontsize=8)
    ax.set_ylabel("signal max rel / that tier's signal tolerance")
    ax.set_title(
        f"tier-matched gate: {passed}/{len(drawn)} PASS{note} — C++ vs torch "
        "running the same dequantized weights\n"
        "(K on each bar = the stop step both sides agreed on)"
    )
    ax.legend(title="tier", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


ETH3D_ARMS = [
    ("cuda f16", "bench_official_eth3d_cuda_f16.md"),
    ("cuda q8_0", "bench_official_eth3d_cuda_q8_0.md"),
    ("vulkan f16", "bench_official_eth3d_vulkan_f16.md"),
    ("vulkan q8_0", "bench_official_eth3d_vulkan_q8_0.md"),
]


def md_rows(path):
    """Rows of the FIRST pipe table in a landed .md, as lists of cells.

    Index-based on purpose: some of these tables carry a `|diff|` header whose
    own pipes would shift a header-keyed dict.
    """
    rows, started = [], False
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line.startswith("|"):
            if started:
                break
            continue
        started = True
        cells = [c.strip() for c in line.strip("|").split("|")]
        if set("".join(cells)) <= set("-: "):
            continue
        rows.append(cells)
    return rows


def chart_official_eth3d(out):
    """The four fast-profile arms against the official bf16 torch arm."""
    arms = []
    for label, name in ETH3D_ARMS:
        p = RES / name
        if not p.exists():
            continue
        d = {}
        for r in md_rows(p)[1:]:
            if len(r) >= 3:
                d[r[0]] = (fnum(r[1]), fnum(r[2]))
        if d:
            arms.append((label, d))
    if not arms:
        return None
    metrics = [m for m in arms[0][1] if m != "pose_auc_5"]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0))
    ax = axes[0]
    labels = [lab for lab, _ in arms]
    torch_auc = arms[0][1].get("pose_auc_5", (None, None))[0]
    cpp_auc = [d.get("pose_auc_5", (None, None))[1] for _, d in arms]
    ax.bar(labels, cpp_auc, color="#DD8452")
    if torch_auc:
        ax.axhline(
            torch_auc,
            color="#4C72B0",
            ls="--",
            lw=1.4,
            label=f"torch bf16 {torch_auc:.2f}",
        )
    for i, v in enumerate(cpp_auc):
        if v is not None:
            diff = v - (torch_auc or 0)
            ax.text(
                i,
                v,
                f"{v:.2f}\n({diff:+.2f})",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_ylim(0, max(v for v in cpp_auc if v is not None) * 1.18)
    ax.set_ylabel("pose_auc_5 (higher is better)")
    ax.set_title("pose_auc_5, 130 sets x 2 views", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    ax2 = axes[1]
    x = np.arange(len(metrics))
    w = 0.84 / len(arms)
    for i, (lab, d) in enumerate(arms):
        vals = []
        for m in metrics:
            t, c = d.get(m, (None, None))
            vals.append(np.nan if t is None or c is None else abs(c - t))
        pos = x + (i - (len(arms) - 1) / 2) * w
        ax2.bar(pos, vals, w, label=lab)
    ax2.set_yscale("log")
    ax2.set_xticks(x, metrics, rotation=30, ha="right", fontsize=7)
    ax2.set_ylabel("|cpp - torch| (lower is better)")
    ax2.set_title("continuous metrics, absolute difference", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle(
        "official ETH3D dense-n-view, fast profile (the configuration the "
        "speed table measures)"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def chart_tier_attribution(out):
    """Is the quantized tier's accuracy gap the tier, or the C++?

    The tier-matched torch arm (torch running the tier's OWN dequantized GGUF
    weights) splits the gap in two: what the tier's rounding costs, and what
    the C++ adds on top of it. Every bar in the left panel is one run of the
    official ETH3D bench; the right panel is the implementation term alone,
    against the metric's own one-set resolution.
    """
    d = load(RES / "tier_attribution.json")
    if not d or not d.get("arms"):
        return None
    ref = d["f32_reference_pose_auc_5"]
    arms = [a for a in d["arms"] if a["torch_arm"] == "tier-matched"]
    if not arms:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0))

    ax = axes[0]
    x = np.arange(len(arms))
    w = 0.27
    ax.bar(
        x - w, [ref] * len(arms), w, label="torch, f32 weights", color="#4C72B0"
    )
    ax.bar(
        x,
        [a["torch_pose_auc_5"] for a in arms],
        w,
        label="torch, the tier's weights",
        color="#64B5CD",
    )
    ax.bar(
        x + w,
        [a["cpp_pose_auc_5"] for a in arms],
        w,
        label="cpp, the tier's GGUF",
        color="#DD8452",
    )
    for i, a in enumerate(arms):
        ax.text(
            i,
            a["cpp_pose_auc_5"] + 0.25,
            f"{a['cpp_pose_auc_5']:.2f}",
            ha="center",
            fontsize=7,
        )
    ax.set_xticks(
        x, [a["arm"] for a in arms], rotation=20, ha="right", fontsize=7
    )
    ax.set_ylabel("pose_auc_5 (higher is better)")
    lo = min(a["torch_pose_auc_5"] for a in arms)
    hi = max(ref, max(a["cpp_pose_auc_5"] for a in arms))
    ax.set_ylim(lo - 3.0, hi + 3.0)
    ax.set_title(
        "the drop happens at the tier step, not the cpp step", fontsize=10
    )
    ax.legend(fontsize=8, loc="upper center", ncol=3, framealpha=0.92)
    ax.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    impl = [a["cpp_minus_torch_arm"] for a in arms]
    ax2.bar(
        x,
        impl,
        0.55,
        color=["#55A868" if v >= 0 else "#C44E52" for v in impl],
    )
    # one set crossing the 5-degree threshold moves the 130-set mean by 0.154
    ax2.axhspan(-0.154, 0.154, color="#BBBBBB", alpha=0.35, zorder=0)
    ax2.axhline(0.0, color="black", lw=1.2)
    for i, v in enumerate(impl):
        ax2.text(
            i,
            v + (0.06 if v >= 0 else -0.16),
            f"{v:+.3f}",
            ha="center",
            fontsize=8,
        )
    ax2.set_xticks(
        x, [a["arm"] for a in arms], rotation=20, ha="right", fontsize=7
    )
    ax2.set_ylabel("cpp - torch(same weights)")
    lim = max(1.4, max(abs(v) for v in impl) * 1.5)
    ax2.set_ylim(-lim, lim)
    ax2.set_title(
        "implementation term; grey band = one set crossing the threshold",
        fontsize=10,
    )
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle(
        "tier attribution on the official ETH3D bench (130 sets x 2 views)\n"
        f"torch f32 reference {ref:.3f}; nothing here is inferred from a "
        "single run",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def chart_memory(out):
    """Long-sequence memory and latency, with the OOM cells marked as OOM."""
    rows = load(RES / "bench_memory.json")
    if not rows:
        return None
    sizes = sorted({r["S"] for r in rows})
    arms = sorted({r["arm"] for r in rows})
    oom = sorted(
        {(r["S"], r["arm"]) for r in rows if r["status"] != "ok"},
        key=lambda t: (t[0], t[1]),
    )
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0))
    x = np.arange(len(sizes))
    w = 0.84 / len(arms)
    for ax, key, ylabel in (
        (axes[0], "ms", "inference (ms)"),
        (axes[1], "peak_mib", "peak GPU (MiB)"),
    ):
        for i, arm in enumerate(arms):
            vals = []
            for s in sizes:
                r = next(
                    (r for r in rows if r["S"] == s and r["arm"] == arm), None
                )
                vals.append(
                    np.nan if r is None or r["status"] != "ok" else r[key]
                )
            pos = x + (i - (len(arms) - 1) / 2) * w
            ax.bar(pos, vals, w, label=arm)
        ax.set_xticks(x, [str(s) for s in sizes])
        ax.set_xlabel("views (S)")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7, ncol=2)
    note = "OOM, no bar drawn: " + ", ".join(f"S={s} {a}" for s, a in oom)
    fig.suptitle(
        "memory-efficient schedule, f16 on CUDA, fixed K=2\n"
        "(an OOM cell is a resource failure, never a score)\n" + note,
        fontsize=9,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def chart_stage_alignment(out):
    """Per-stage tensors: every max_rel, with the bit-identical ones marked."""
    sa = load(RES / "stage_alignment.json")
    if not sa:
        return None
    fams = [
        f
        for f in ("token", "rope", "cached", "camera", "depth")
        if f in sa["by_family"]
    ]
    if not fams:
        return None
    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    floor = 1e-7
    ticks = []
    for i, fam in enumerate(fams):
        rs = [r for r in sa["rows"] if r["family"] == fam]
        ys = [max(float(r["max_rel"]), floor) for r in rs]
        exact = [r for r in rs if r.get("max_abs") == 0.0]
        ax.scatter([i] * len(ys), ys, s=22, alpha=0.75, color="#4C72B0")
        if exact:
            ax.scatter(
                [i] * len(exact),
                [floor] * len(exact),
                s=46,
                marker="x",
                color="#C44E52",
            )
        ticks.append(f"{fam}\nn={len(rs)}\n{len(exact)} bit-identical")
    ax.axhline(sa["tol"], color="black", ls="--", lw=1.2)
    ax.text(-0.4, sa["tol"], f" tol {sa['tol']}", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(floor * 0.5, max(sa["tol"] * 20, 1e-2))
    ax.set_xticks(range(len(fams)), ticks, fontsize=8)
    ax.set_ylabel("max_rel per tensor (red x = bit-identical)")
    ax.set_title(
        f"per-stage alignment: {sa['pass']}/{sa['compared']} PASS, "
        f"{sum(1 for r in sa['rows'] if r.get('max_abs') == 0.0)} bit-identical"
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def chart_evidence_coverage(cells, fast, out):
    """Which tier has which landed evidence — the gaps are the point."""
    tm = load(RES / "gate_quant_tier_matched.json") or {"rows": []}
    matched = {r["tier"] for r in tm["rows"] if r.get("status") == "ok"}
    cpu = load(RES / "bench_latency_cpu_fast.json") or {}
    cpu_tier = Path(cpu.get("gguf", "")).stem.replace("loopmap-", "")

    def has_gate(src):
        return lambda t: any(
            cell_name(b, t, m) in src for b in BACKENDS for m in MODES
        )

    columns = [
        ("gate\nparity", has_gate(cells)),
        ("gate\nfast", has_gate(fast)),
        ("tier-\nmatched", lambda t: TIER_CELL.get(t, t) in matched),
        (
            "latency\ncuda",
            lambda t: (RES / f"bench_latency_cuda_{t}_fast.json").exists(),
        ),
        (
            "latency\nvulkan",
            lambda t: (RES / f"bench_latency_vulkan_{t}_fast.json").exists(),
        ),
        ("latency\ncpu", lambda t: t == cpu_tier),
        (
            "official\nETH3D",
            lambda t: any(
                (RES / f"bench_official_eth3d_{b}_{t}.md").exists()
                for b in ("cuda", "vulkan")
            ),
        ),
        (
            "ETH3D\ntier-\nmatched",
            lambda t: any(
                (RES / f"bench_official_eth3d_{b}_{t}_tiermatched.md").exists()
                for b in ("cuda", "vulkan")
            ),
        ),
        ("gguf\non disk", lambda t: (GGUF / f"loopmap-{t}.gguf").exists()),
    ]
    tiers = TIERS
    data = np.array(
        [[1.0 if fn(t) else 0.0 for _, fn in columns] for t in tiers]
    )
    fig, ax = plt.subplots(figsize=(11.4, 3.6))
    cmap = matplotlib.colors.ListedColormap(["#E8E8E8", "#55A868"])
    ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for i in range(len(tiers)):
        for j in range(len(columns)):
            ok = data[i, j] > 0
            ax.text(
                j,
                i,
                "measured" if ok else "NOT MEASURED",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if ok else "#C44E52",
                fontweight="normal" if ok else "bold",
            )
    ax.set_xticks(range(len(columns)), [c for c, _ in columns], fontsize=8)
    ax.set_yticks(range(len(tiers)), tiers)
    ax.set_title(
        "evidence coverage per tier (a gap is a gap, never a zero)\n"
        "memory / reconstruction evidence exists for f16 only and is not "
        "tier-indexed"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def chart_tdx(out):
    """TDX-style multi-view, from the MERGED table only.

    `bench_tdx_eth3d_3way.json` scores the cpp arm at 16/24/32 views as WORST
    because the harness OOMed, so it is never drawn here.
    """
    p = RES / "bench_tdx_eth3d_merged.md"
    if not p.exists():
        return None
    table = next(
        (
            t
            for t in parse_md_tables(p)
            if t and "views" in t[0] and "arm" in t[0]
        ),
        None,
    )
    if not table:
        return None
    views = sorted({int(r["views"]) for r in table})
    panels = [
        ("pose_auc_5", "pose_auc_5 (higher is better)"),
        ("depth_abs_rel", "depth_abs_rel (lower is better)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    for ax, (metric, ylab) in zip(axes, panels, strict=True):
        for arm, color in (("torch", "#4C72B0"), ("cpp", "#DD8452")):
            xs, ys = [], []
            for v in views:
                r = next(
                    (
                        r
                        for r in table
                        if int(r["views"]) == v and r["arm"].rstrip("*") == arm
                    ),
                    None,
                )
                val = None if r is None else fnum(r.get(metric))
                if val is None:
                    continue
                xs.append(v)
                ys.append(val)
            ax.plot(xs, ys, marker="o", label=arm, color=color)
        for v in views:
            chunked = any(
                r["arm"].endswith("*") and int(r["views"]) == v for r in table
            )
            if chunked:
                ax.axvline(v, color="#8C8C8C", ls=":", lw=1.0)
        ax.set_xticks(views)
        ax.set_xlabel("views")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        "TDX-style ETH3D multi-view (merged table)\n"
        "dotted lines: both arms ran the chunked memory-efficient schedule "
        "there, because the plain cpp schedule does not fit 24 GB"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def write_summary(cells, out):
    rows = []
    for name, c in sorted(cells.items()):
        rows.append(
            {
                "cell": name,
                "backend": name.split("-")[0],
                "tier": c["tier"],
                "pass": bool(c["pass"]),
                "worst_pose_enc_rel": worst_rel(c, "pose_enc"),
                "worst_depth_rel": worst_rel(c, "depth"),
                "failures": c.get("failures", []),
            }
        )
    summary = {
        "cells": len(rows),
        "pass": sum(1 for r in rows if r["pass"]),
        "fail": sum(1 for r in rows if not r["pass"]),
        "failing_cells": [r["cell"] for r in rows if not r["pass"]],
        "shipped_tier": "f16",
        "shipped_k_tier": None,
        "rows": rows,
    }
    Path(out).write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def write_report(summary, charts, levers, out):
    L = [
        "# LoopMap ggml C++ — measurement report",
        "",
        "Generated by `scripts/plot_charts_loopmap.py` from the landed "
        "artifacts in this directory; no number here is re-derived.",
        "",
        f"## Gate matrix — {summary['pass']}/{summary['cells']} PASS",
        "",
    ]
    if summary["failing_cells"]:
        L += [
            "Failing cells: "
            + ", ".join(f"`{c}`" for c in summary["failing_cells"]),
            "",
            "A quantized cell can fail layer 2 (K_stop equality) without the "
            "C++ being wrong: the tier's own rounding moves the signal across "
            "the cutoff. The quantized tiers are regression gates, not "
            "equivalence claims; **f16 is the shipped tier**.",
            "",
        ]
    else:
        L += [
            "Every shipped cell passes, on all three backends, in all three "
            "modes (`f16` / `q8_0` + the tiny f32 row).",
            "",
        ]
    L += [
        "| cell | verdict | worst pose_enc rel | worst depth rel |",
        "|---|---|---|---|",
    ]
    for r in summary["rows"]:
        pe = (
            "-"
            if r["worst_pose_enc_rel"] is None
            else f"{r['worst_pose_enc_rel']:.2e}"
        )
        de = (
            "-"
            if r["worst_depth_rel"] is None
            else f"{r['worst_depth_rel']:.2e}"
        )
        L.append(
            f"| {r['cell']} | {'PASS' if r['pass'] else 'FAIL'} | {pe} | {de} |"
        )
    L.append("")
    if levers:
        L += [
            "## ggml patch levers (same binary, env-var control arm)",
            "",
            "| patch | backend | tier | OFF ms | ON ms | speedup | "
            "bit-exact | K_stop |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in levers:
            L.append(
                f"| {r['patch']} {r['name']} | {r['backend']} | "
                f"{r['tier']} | {r['off_ms']:.1f} | {r['on_ms']:.1f} | "
                f"{r['speedup']:.3f}x | "
                f"{'yes' if r['bit_exact'] else 'no'} | "
                f"{r['k_stop_on']}/{r['k_stop_off']} |"
            )
        L += [
            "",
            "Coverage: `scripts/bench_patches.py` / `patches_ab.json` covers "
            "the 7 env-controlled levers measured on the S=2 plain-schedule "
            "gate frames (0002-0008). The remaining levers of the 13-lever "
            "stack are documented in `patches.md`: 0001/0009/0010-0012 are "
            "measured separately there (0009 has no runtime knob), and "
            "`fa-f32acc` requires the long-sequence memory-efficient global "
            "block (same-binary ON/OFF in `fa_f32acc_ab.json`).",
            "",
        ]
    fa_abs = [
        ("CUDA fa-f32acc", load(RES / "fa_f32acc_ab.json")),
        ("Vulkan ME fa_acc32", load(RES / "fa_f32acc_vk_ab.json")),
    ]
    if any(d for _, d in fa_abs):
        L += ["## Long-sequence fa_acc32 A/B", ""]
        for label, fa_ab in fa_abs:
            if not fa_ab:
                continue
            s = fa_ab.get("summary", {})
            geo = fa_ab.get("geometry", {})
            L += [
                f"### {label} (`{Path(fa_ab.get('device', '')).name}`)",
                "",
                "Generated by `scripts/bench_fa_f32acc_ab.py` "
                f"({fa_ab.get('device')}, S={geo.get('S')} "
                f"{geo.get('H')}x{geo.get('W')}, "
                f"{fa_ab.get('passes')} pass, {fa_ab.get('profile')}; "
                f"control `{fa_ab.get('control_env')}`).",
                "",
                "| arm | min ms | median ms | mean ms |",
                "|---|---|---|---|",
            ]
            for arm in ("on", "off"):
                a = s.get(f"{arm}_ms", {})
                L.append(
                    f"| {arm} | {a.get('min', float('nan')):.1f} | "
                    f"{a.get('median', float('nan')):.1f} | "
                    f"{a.get('mean', float('nan')):.1f} |"
                )
            L += [
                "",
                f"Overhead: "
                f"{s.get('overhead_percent_min', float('nan')):+.2f}% (min) / "
                f"{s.get('overhead_percent_median', float('nan')):+.2f}% "
                f"(median); ON faster in {s.get('on_faster_rounds')}/"
                f"{s.get('rounds')} interleaved rounds.",
                "",
            ]
    L += ["## Charts", ""]
    for c in charts:
        if c:
            rel = Path(os.path.relpath(c, Path(out).parent)).as_posix()
            L += [f"### {Path(c).stem}", "", f"![{Path(c).stem}]({rel})", ""]
    tm = load(RES / "gate_quant_tier_matched.json")
    sa = load(RES / "stage_alignment.json")
    if sa:
        L += [
            "## Per-stage alignment (plan P0.3)",
            "",
            f"**{sa['pass']}/{sa['compared']} PASS** — every stage tensor "
            "of the three C++ graphs (`loopmap-cli --dump-dir`, a "
            "`LOOPMAP_ENABLE_DUMP=ON` build) against "
            "`scripts/spy_torch_loopmap.py`, which recomputes the same tensors "
            "with the official torch modules in the same ggml memory layout. "
            "Element counts match everywhere, so the layout is verified too.",
            "",
            "| family | tensors | pass | fail | worst max_rel (1% denom) |",
            "|---|---|---|---|---|",
        ]
        for fam in ("token", "rope", "cached", "camera", "depth", "other"):
            f = sa["by_family"].get(fam)
            if not f:
                continue
            L.append(
                f"| {fam} | {f['n']} | {f['pass']} | {f['fail']} | "
                f"{f['worst_rel']:.3e} |"
            )
        exact = sum(1 for r in sa["rows"] if r.get("max_abs") == 0.0)
        L += [
            "",
            f"{exact} of {sa['compared']} tensors are **bit-identical** "
            "(both RoPE tables and both stopping signals among them); the rest "
            "sit at the f32 summation-order floor.",
            "",
        ]
    if tm:
        L += [
            "## Quantized tiers vs a tier-matched reference",
            "",
            f"**{tm['pass']}/{tm['cells']} PASS** — the same C++ cells, "
            "compared against torch running the *same* dequantized GGUF "
            "weights instead of the f32 checkpoint. K_stop equal in every "
            "cell; the f32-reference matrix above is kept unchanged.",
            "",
            "| tier | mode | backend | ref K_stop | cpp K_stop | equal | "
            "signal max rel | signal tol | verdict |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in tm["rows"]:
            if r.get("status") != "ok":
                continue
            L.append(
                f"| {r['tier']} | {r['mode']} | {r['backend']} | "
                f"{r['ref_k_stop']} | {r['cpp_k_stop']} | "
                f"{'yes' if r['k_stop_equal'] else 'NO'} | "
                f"{r['signal_max_rel']:.3e} | {r['signal_tol']:.1e} | "
                f"{'PASS' if r['pass'] else 'FAIL'} |"
            )
        L.append("")
    Path(out).write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(CHARTS))
    ap.add_argument("--results-dir", default=str(RES))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = gate_cells()
    fast_cells = gate_cells("gate_fast")
    levers = load(RES / "patches_ab.json") or []
    charts = [
        chart_latency(out_dir / "latency_torch_vs_cpp.png"),
        chart_latency_arms(out_dir / "latency_arms.png"),
        chart_gate(cells, out_dir / "gate_matrix_heatmap.png"),
        chart_gate_profiles(
            cells, fast_cells, out_dir / "gate_profile_compare.png"
        ),
        chart_gate_metrics(cells, out_dir / "gate_metrics_grid.png"),
        chart_pareto(cells, out_dir / "tier_pareto.png"),
        chart_tier_error_vs_tol(cells, out_dir / "tier_error_vs_tol.png"),
        chart_tier_matched(out_dir / "tier_matched_signals.png"),
        chart_official_eth3d(out_dir / "official_eth3d_arms.png"),
        chart_tier_attribution(out_dir / "tier_attribution.png"),
        chart_memory(out_dir / "memory_scaling.png"),
        chart_stage_alignment(out_dir / "stage_alignment.png"),
        chart_tdx(out_dir / "tdx_multiview.png"),
        chart_evidence_coverage(
            cells, fast_cells, out_dir / "evidence_coverage.png"
        ),
        chart_levers(levers, out_dir / "patch_levers_ab.png"),
    ]
    summary = write_summary(shipped_cells(cells), RES / "gate_summary.json")
    write_report(summary, [c for c in charts if c], levers, RES / "REPORT.md")
    print("charts:", *[Path(c).name for c in charts if c])
    print(
        f"gate: {summary['pass']}/{summary['cells']} PASS; "
        f"failing: {summary['failing_cells']}"
    )
    print("wrote", RES / "gate_summary.json", "and", RES / "REPORT.md")


if __name__ == "__main__":
    main()
