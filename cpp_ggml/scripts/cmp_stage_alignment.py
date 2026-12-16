#!/usr/bin/env python3
"""Compare the C++ stage dumps against the torch spy (plan P0.3).

`spy_torch_loopmap.py` writes the same file names, in the same subdirectory
and in the same ggml memory layout as `loopmap-cli --dump-dir`. This script
walks both trees and reports, per tensor, the element count and the max
absolute / relative difference, then groups the result by the five stage
families the plan names (token / rope / cached / camera / depth).

A size mismatch is a hard FAIL (it means one side wrote a different layout),
so it is reported separately from a numeric difference.

Usage:
  python3 scripts/cmp_stage_alignment.py \
      --cpp /tmp/lm/stage --torch /tmp/lm/stage_torch \
      --out benchmarks/results/stage_alignment.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# the five stage families the plan's P0.3 acceptance names
FAMILIES = {
    "token": ("cpp_conv4", "cpp_tokens0"),
    "rope": (
        "cpp_rope_cos_bb",
        "cpp_rope_sin_bb",
        "cpp_rope_x",
        "cpp_x1c",
        "cpp_x2c",
        "cpp_c1c",
        "cpp_s1c",
        "cpp_a2d",
        "cpp_b2d",
        "cpp_agg_rope_x",
        "cpp_agg_x1c",
        "cpp_agg_x2c",
        "cpp_agg_c1c",
        "cpp_agg_s1c",
        "cpp_agg_a2d",
        "cpp_agg_b2d",
    ),
    "cached": (
        "cpp_blk",
        "cpp_b0_",
        "cpp_fused",
        "cpp_agg_in",
        "cpp_tap",
        "cpp_znew",
        "cpp_signal",
    ),
    "camera": ("cpp_cam_",),
    "depth": ("cpp_dpt", "vg_dp_ref4_rcu"),
}


def family_of(stem: str) -> str:
    for fam, prefixes in FAMILIES.items():
        for p in prefixes:
            if stem.startswith(p):
                return fam
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpp", required=True)
    ap.add_argument("--torch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--tol",
        type=float,
        default=1e-3,
        help="max error on the cmp_gate_loopmap.py scale (max_abs over 1%% of "
        "max|ref|), i.e. 1e-5 relative to the tensor's largest entry. "
        "Calibrated the same way the gate floors are: ~3x the measured "
        "f32-rounding floor of this run, NOT a loosened gate threshold.",
    )
    args = ap.parse_args()

    cpp, torch_ = Path(args.cpp), Path(args.torch)
    rels = sorted(
        p.relative_to(cpp)
        for p in cpp.rglob("*.bin")
        # the CLI's own result artifacts live next to the dumps
        if not p.name.startswith("cpp.")
    )
    rows, missing = [], []
    for rel in rels:
        other = torch_ / rel
        if not other.exists():
            missing.append(str(rel))
            continue
        a = np.fromfile(cpp / rel, dtype=np.float32)
        b = np.fromfile(other, dtype=np.float32)
        row = {
            "file": str(rel),
            "family": family_of(Path(rel).stem),
            "n_cpp": int(a.size),
            "n_torch": int(b.size),
        }
        if a.size != b.size:
            row["status"] = "SIZE-MISMATCH"
            rows.append(row)
            continue
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        row["max_abs"] = float(d.max()) if d.size else 0.0
        ref_max = float(np.abs(b.astype(np.float64)).max()) if b.size else 0.0
        row["ref_max"] = ref_max
        # two readings of the same number:
        #   rel_to_max  = max_abs / max|ref|   (plain, what a human reads)
        #   max_rel     = max_abs / (1% of max|ref|) — the cmp_gate_loopmap.py
        #                 convention, so a stage tensor with near-zero entries
        #                 cannot manufacture a huge pointwise relative error
        row["rel_to_max"] = (
            float(d.max() / max(ref_max, 1e-30)) if d.size else 0.0
        )
        denom = max(ref_max * 0.01, 1e-9)
        row["max_rel"] = float(d.max() / denom) if d.size else 0.0
        row["status"] = "PASS" if row["max_rel"] <= args.tol else "FAIL"
        rows.append(row)

    by_family: dict[str, dict[str, float]] = {}
    for r in rows:
        f = by_family.setdefault(
            r["family"], {"n": 0, "pass": 0, "fail": 0, "worst_rel": 0.0}
        )
        f["n"] += 1
        if r["status"] == "PASS":
            f["pass"] += 1
        else:
            f["fail"] += 1
        f["worst_rel"] = max(f["worst_rel"], r.get("max_rel", 1e9))

    summary = {
        "tol": args.tol,
        "compared": len(rows),
        "pass": sum(1 for r in rows if r["status"] == "PASS"),
        "fail": sum(1 for r in rows if r["status"] != "PASS"),
        "missing_on_torch_side": missing,
        "by_family": by_family,
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")

    md = [
        "# Per-stage alignment, C++ (ggml) vs torch",
        "",
        "The C++ stage dumps (`loopmap-cli --dump-dir`, a "
        "`LOOPMAP_ENABLE_DUMP=ON`",
        "build) compared element by element against "
        "`scripts/spy_torch_loopmap.py`,",
        "which recomputes the same tensors with the official torch modules and",
        "writes them in the same ggml memory layout.",
        "",
        f"Result: **{summary['pass']}/{summary['compared']} PASS** "
        f"(max relative error <= {args.tol}).",
        "",
        "| family | tensors | pass | fail | worst max_rel |",
        "|---|---|---|---|---|",
    ]
    for fam in ("token", "rope", "cached", "camera", "depth", "other"):
        if fam not in by_family:
            continue
        f = by_family[fam]
        md.append(
            f"| {fam} | {f['n']} | {f['pass']} | {f['fail']} | "
            f"{f['worst_rel']:.3e} |"
        )
    md += [
        "",
        "| file | n | max_abs | rel_to_max | max_rel (1% denom) | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["status"] == "SIZE-MISMATCH":
            md.append(
                f"| {r['file']} | {r['n_cpp']} vs {r['n_torch']} | - | - | - | "
                "SIZE-MISMATCH |"
            )
        else:
            md.append(
                f"| {r['file']} | {r['n_cpp']} | {r['max_abs']:.3e} | "
                f"{r['rel_to_max']:.3e} | {r['max_rel']:.3e} | {r['status']} |"
            )
    if missing:
        md += ["", "## Only on the C++ side", ""] + [
            f"- `{m}`" for m in missing
        ]
    out.with_suffix(".md").write_text("\n".join(md) + "\n")

    print(f"{summary['pass']}/{summary['compared']} PASS -> {out}")
    for fam, f in by_family.items():
        print(f"  {fam:8s} {f['pass']}/{f['n']} worst_rel={f['worst_rel']:.3e}")
    exact = [r["file"] for r in rows if r.get("max_abs") == 0.0]
    print(f"  bit-identical tensors: {len(exact)}")
    for r in rows:
        if r["status"] != "PASS":
            print(
                f"  FAIL {r['file']} n={r['n_cpp']}/{r['n_torch']} "
                f"rel={r.get('max_rel', float('nan')):.3e}"
            )


if __name__ == "__main__":
    main()
