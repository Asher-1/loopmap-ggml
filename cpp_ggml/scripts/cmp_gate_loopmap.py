#!/usr/bin/env python3
"""Three-layer LoopMap gate: compare a C++ run against the torch reference.

Layers (the loop makes K_stop a DISCONTINUOUS function of the numerics, so a
single numeric threshold would hide a wrong stopping decision):

  1. fixed-K numerics — every decoded pass (pose_enc / c2w / intrinsics /
     depth / points) against the reference, with a per-tier tolerance that is
     calibrated from that tier's own noise floor (never raised to make a cell
     pass: fix the cause instead).
  2. K_stop equality — stop_step / stopped / executed_steps must match exactly.
  3. per-transition signals — the latent-token RMSE the rule consumed, in
     order, within the tier tolerance.

Usage:
  python3 scripts/cmp_gate_loopmap.py --ref /tmp/ref --cpp /tmp/cpp --tier f16
  python3 scripts/cmp_gate_loopmap.py --ref ... --cpp ... --tier q8_0 \
      --json gate.json --cell "f16 CPU"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Per-tier tolerances, calibrated from each tier's own measured noise floor on
# the gate frames (S=2, 336x512, CPU, modes fixed K=4 / adaptive K=8 / firing)
# with ~2-3x headroom, so a cell that regresses still fails.
#
# MEASURED FLOORS (max_rel, 1% denominator floor):
#   tier   signal   pose_enc  c2w      intrins  depth    points
#   f16    2.6e-3   5.2e-3    1.2e-2   1.1e-4   3.1e-4   2.7e-2
#   q8_0   1.3e-1   1.3e-1    5.4e-1   5.3e-3   7.6e-3   5.5e-1
#
# The rows are the CPU floor over the three modes. The K-quant tiers (q6_K,
# q5_K) were removed together with their converter support: their rounding
# alone breaks the equivalence story (q6_K flips K_stop on all three backends
# in firing; q5_K loses 5.5-12.5 points of pose_auc_5 and runs slower than
# q8_0). See models/MODEL_CARDS.md. Adding a row back here does not bring a
# tier back: the converter no longer maps those outtypes.
#
# READ THIS BEFORE TRUSTING A QUANTIZED CELL: f16 is the only tier that is
# numerically equivalent to torch. LoopMap is recurrent, and the stopping
# signal is the RMSE of a DIFFERENCE of two nearly-equal latent states, so
# weight rounding compounds over the passes and is amplified by that
# difference: q8_0 drifts 50x the f16 floor on the signal. The tolerances
# below therefore make the quantized cells REGRESSION gates (a change that
# makes them worse fails), NOT equivalence claims.
#
# K_stop equality (layer 2) still has to hold exactly, and it does for every
# cell of the shipped tiers (f16 / q8_0). The shipped tiers are f16 and q8_0.
TOL = {
    "f32": {
        "pose_enc": 1e-4,
        "c2w": 1e-3,
        "intrinsics": 1e-4,
        "depth": 1e-4,
        "points": 1e-3,
        "signal": 1e-4,
    },
    "f16": {
        "pose_enc": 2e-2,
        "c2w": 5e-2,
        "intrinsics": 5e-4,
        "depth": 1e-3,
        "points": 1e-1,
        "signal": 1e-2,
    },
    "q8_0": {
        "pose_enc": 3e-1,
        "c2w": 1.2,
        "intrinsics": 2e-2,
        "depth": 2e-2,
        "points": 1.2,
        "signal": 3e-1,
    },
}

METRICS = ("pose_enc", "c2w", "intrinsics", "depth", "points")

# Denominator floor as a fraction of each tensor's own max magnitude (see
# rel_stats). 1% — below that an element carries no relative information.
FLOOR_FRAC = 1e-2


def load(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32)


def rel_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """max / mean relative error with a scale floor.

    The floor is 1% of the tensor's own max magnitude: an element that small is
    not meaningfully "relative" (c2w's identity residue for view 0, quaternion
    components of a near-identity rotation, points that project through the
    origin), and dividing by it would turn a harmless absolute error into a
    100% relative one. Every metric uses the same floor, so the numbers stay
    comparable across tiers.
    """
    if a.shape != b.shape:
        return float("inf"), float("inf")
    scale = max(float(np.max(np.abs(a))), 1e-12)
    denom = np.maximum(np.abs(a), FLOOR_FRAC * scale)
    rel = np.abs(a - b) / denom
    return float(rel.max()), float(rel.mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cpp", required=True)
    ap.add_argument("--tier", default="f16", choices=sorted(TOL))
    ap.add_argument("--cell", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    tol = TOL[args.tier]
    ref, cpp = Path(args.ref), Path(args.cpp)
    meta_ref = json.loads(Path(f"{ref}.meta.json").read_text())
    meta_cpp = json.loads(Path(f"{cpp}.meta.json").read_text())

    rows = []
    fails = []

    # ---- layer 2: the stopping decision must be identical ----
    for key in ("stop_step", "stopped", "executed_steps"):
        ok = meta_ref[key] == meta_cpp[key]
        rows.append(
            (f"meta.{key}", str(meta_ref[key]), str(meta_cpp[key]), "exact", ok)
        )
        if not ok:
            fails.append(f"meta.{key}: ref={meta_ref[key]} cpp={meta_cpp[key]}")

    # ---- layer 3: per-transition signals ----
    sig_ref = np.asarray(meta_ref["signals"], dtype=np.float32)
    sig_cpp = np.asarray(meta_cpp["signals"], dtype=np.float32)
    if sig_ref.shape != sig_cpp.shape:
        fails.append(f"signals length {sig_ref.shape} vs {sig_cpp.shape}")
        rows.append(
            (
                "signals",
                str(sig_ref.shape),
                str(sig_cpp.shape),
                f"<={tol['signal']:.1e}",
                False,
            )
        )
    else:
        mx, mean = rel_stats(sig_ref, sig_cpp)
        ok = mx <= tol["signal"]
        rows.append(
            (
                "signals",
                f"{mx:.3e}",
                f"mean {mean:.3e}",
                f"<={tol['signal']:.1e}",
                ok,
            )
        )
        if not ok:
            fails.append(f"signals max_rel {mx:.3e} > {tol['signal']:.1e}")

    # ---- layer 1: fixed-K numerics, per decoded pass ----
    passes = sorted(set(meta_ref["passes"]) | set(meta_cpp["passes"]))
    for k in passes:
        if k not in meta_ref["passes"] or k not in meta_cpp["passes"]:
            fails.append(f"pass {k} decoded on only one side")
            rows.append((f"pass{k}", "missing", "missing", "-", False))
            continue
        for name in METRICS:
            a = load(Path(f"{ref}.pass{k}.{name}.bin"))
            b = load(Path(f"{cpp}.pass{k}.{name}.bin"))
            mx, mean = rel_stats(a, b)
            ok = mx <= tol[name]
            rows.append(
                (
                    f"pass{k}.{name}",
                    f"{mx:.3e}",
                    f"mean {mean:.3e}",
                    f"<={tol[name]:.1e}",
                    ok,
                )
            )
            if not ok:
                fails.append(
                    f"pass{k}.{name} max_rel {mx:.3e} > {tol[name]:.1e}"
                )

    width = max(len(r[0]) for r in rows) + 2
    print(f"== gate cell: {args.cell or '(unnamed)'} tier={args.tier} ==")
    print(f"{'metric':<{width}} {'max_rel':>12} {'detail':>18} {'tol':>12}  ok")
    for name, mx, detail, t, ok in rows:
        print(
            f"{name:<{width}} {mx:>12} {detail:>18} {t:>12}  "
            f"{'PASS' if ok else 'FAIL'}"
        )

    result = {
        "cell": args.cell,
        "tier": args.tier,
        "tolerances": tol,
        "rows": [
            {
                "metric": r[0],
                "max_rel": r[1],
                "detail": r[2],
                "tol": r[3],
                "ok": r[4],
            }
            for r in rows
        ],
        "failures": fails,
        "pass": not fails,
    }
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n")

    if fails:
        print("RESULT: FAIL")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
