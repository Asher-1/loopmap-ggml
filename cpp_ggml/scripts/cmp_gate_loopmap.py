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
#   tier    signal   pose_enc  c2w      intrins  depth    points
#   f16     2.6e-3   5.2e-3    1.2e-2   1.1e-4   3.1e-4   2.7e-2
#   q8_0    1.3e-1   1.3e-1    5.4e-1   5.3e-3   7.6e-3   5.5e-1
#   w8a16   3.13e-2  5.31e-2   2.48e-1  5.90e-4  3.47e-3  4.37e-1
#   sparse  1.2e-1   2.0e-1    4.5e-1   1.4e-3   9.8e-3   5.4e-1
#
# The w8a16 and sparse rows are the GPU upstream-schedule runs (torch default
# LoopMapper auto vs C++ default auto: balanced dense + single-tile plain/ME
# inventory + W8A16 Q8_0 resident trunk weights; and accelerate='sparse' with
# budget=0.5, min_sampled_keys=64, dense_token_threshold=0), max over
# CUDA/Vulkan x {parity, fast} x the three gate modes
# (scripts/e2e_schedule_gate.sh; 2026-12-17). The C++ sparse
# kernel uses its own deterministic RNG (no torch Philox stream), so its
# sampled masks differ from torch's; the floor measures the resulting sampled
# attention spread, not a bit-level plan match.  Tolerances are ~2x the
# measured floors (down from the previous ~2.5x; the earlier w8a16 table was
# also based on stale floors and let a 6e-2 c2w / 1.2e-1 points resident-vs-
# oldstage implementation bug pass unnoticed).  w8a16: pose 0.11 / c2w 0.65 /
# intrinsics 1.2e-3 / depth 7.0e-3 / points 0.88 / signal 6.3e-2.  c2w keeps
# 0.65 because a fixed 11-pass run reaches 0.59 on the near-zero rotation
# residue (the normalized rms/abs gates below stay at ~1.5-1.8x margin there);
# sparse
# pose 0.5 / c2w 1.1 / intrinsics 3.5e-3 / depth 2.5e-2 / points 1.4 /
# signal 0.30.
#
# W8A16 extra normalized gates (TOL_NORM; see the w8a16_tolerance report):
# max_rel divides by 1% of the tensor max, which deliberately avoids blowing
# up near-zero components but also caps the sensitivity to an absolute
# perturbation at 100x the tensor scale.  The w8a16 tier therefore ALSO checks
# two scale-relative metrics on every tensor/signal:
#   rms_rel     = ||ref - cpp||_2 / ||ref||_2
#   max_abs_rel = max|ref - cpp| / max|ref|
# Calibrated floors over the same CUDA/Vulkan x parity/fast x modes matrix:
#   metric       signal   pose_enc  c2w      intrins  depth    points
#   rms_rel      1.29e-2  4.82e-3   1.98e-3  2.54e-4  1.81e-3  2.90e-3
#   max_abs_rel  1.47e-2  6.38e-3   5.09e-3  5.89e-4  3.35e-3  5.49e-3
# Thresholds are ~2x those floors; they are the primary physical error bounds
# while max_rel remains as the historical denominator-floor regression guard.
#
# The W8A16 resident-vs-old-staging invariant is a separate, exact gate: both
# paths compute the same per-output-channel int8 weights and must produce the
# same GEMM inputs, so scripts/bench_w8a16.py requires bit-exact equality
# (max_rel == 0, zero tolerance) instead of hiding an accumulation/scale bug
# inside the tolerances above.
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
    "w8a16": {
        "pose_enc": 1.1e-1,
        "c2w": 6.5e-1,
        "intrinsics": 1.2e-3,
        "depth": 7.0e-3,
        "points": 8.8e-1,
        "signal": 6.3e-2,
    },
    "sparse": {
        "pose_enc": 5.0e-1,
        "c2w": 1.1,
        "intrinsics": 3.5e-3,
        "depth": 2.5e-2,
        "points": 1.4,
        "signal": 3.0e-1,
    },
}

# Scale-relative gates for tiers whose upstream-schedule floor is dominated by
# a legitimate reference-vs-backend precision difference (W8A16 report:
# benchmarks/results/w8a16_tolerance.md).  Thresholds are ~2x the measured
# CUDA/Vulkan x parity/fast x modes floors.
TOL_NORM = {
    "w8a16": {
        "rms_rel": {
            "pose_enc": 9.7e-3,
            "c2w": 4.0e-3,
            "intrinsics": 5.1e-4,
            "depth": 3.7e-3,
            "points": 5.8e-3,
            "signal": 2.6e-2,
        },
        "max_abs_rel": {
            "pose_enc": 1.3e-2,
            "c2w": 1.1e-2,
            "intrinsics": 1.2e-3,
            "depth": 6.8e-3,
            "points": 1.1e-2,
            "signal": 3.0e-2,
        },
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


def err_stats(
    a: np.ndarray, b: np.ndarray
) -> tuple[float, float, float, float]:
    """max_rel, mean_rel, rms_rel and max_abs_rel (scale-normalized).

    rms_rel and max_abs_rel do not use the per-element 1% denominator floor,
    so they keep full sensitivity to perturbations of near-zero components.
    """
    if a.shape != b.shape:
        return (float("inf"),) * 4
    mx, mean = rel_stats(a, b)
    scale = max(float(np.max(np.abs(a))), 1e-12)
    diff = a - b
    rms = float(np.linalg.norm(diff) / (np.linalg.norm(a) + 1e-12))
    max_abs = float(np.max(np.abs(diff)) / scale)
    return mx, mean, rms, max_abs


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
        mx, mean, rms, max_abs = err_stats(sig_ref, sig_cpp)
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
        norm_tol = TOL_NORM.get(args.tier)
        if norm_tol:
            for key, val, label in (
                ("rms_rel", rms, "rms_rel"),
                ("max_abs_rel", max_abs, "max_abs_rel"),
            ):
                lim = norm_tol[key]["signal"]
                ok2 = val <= lim
                rows.append(
                    (
                        f"signals.{label}",
                        f"{val:.3e}",
                        label,
                        f"<={lim:.1e}",
                        ok2,
                    )
                )
                if not ok2:
                    fails.append(f"signals {label} {val:.3e} > {lim:.1e}")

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
            mx, mean, rms, max_abs = err_stats(a, b)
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
            norm_tol = TOL_NORM.get(args.tier)
            if norm_tol:
                for key, val, label in (
                    ("rms_rel", rms, "rms_rel"),
                    ("max_abs_rel", max_abs, "max_abs_rel"),
                ):
                    lim = norm_tol[key][name]
                    ok2 = val <= lim
                    rows.append(
                        (
                            f"pass{k}.{name}.{label}",
                            f"{val:.3e}",
                            label,
                            f"<={lim:.1e}",
                            ok2,
                        )
                    )
                    if not ok2:
                        fails.append(
                            f"pass{k}.{name} {label} {val:.3e} > {lim:.1e}"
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
