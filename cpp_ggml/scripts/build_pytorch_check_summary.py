#!/usr/bin/env python3
"""Build benchmarks/results/fleet/pytorch_check_summary.json from the two
landed 66-set PyTorch multi-view JSONs and the published paper Tab. 34 rows.

The old 130-set fields were removed together with the retired 130-set tables.
"""

from __future__ import annotations

import json
from pathlib import Path

CPP = Path(__file__).resolve().parent.parent
PC = CPP / "benchmarks/results/fleet/pytorch_check"
OUT = CPP / "benchmarks/results/fleet/pytorch_check_summary.json"

PAPER = {
    "vggt_omega": {
        "pose_auc_1": 24.7,
        "pose_auc_5": 82.0,
        "pose_auc_30": 97.0,
        "pose_ate_rmse": 0.0035,
        "ray_dirs_err_deg": 0.49,
        "depth_abs_rel": 0.013,
        "depth_inlier_thres_103": 0.940,
        "pointmaps_abs_rel": 0.017,
        "pointmaps_inlier_thres_103": 0.916,
    },
    "loopmap": {
        "pose_auc_1": 63.5,
        "pose_auc_5": 91.5,
        "pose_auc_30": 98.5,
        "pose_ate_rmse": 0.0015,
        "ray_dirs_err_deg": 0.17,
        "depth_abs_rel": 0.010,
        "depth_inlier_thres_103": 0.944,
        "pointmaps_abs_rel": 0.012,
        "pointmaps_inlier_thres_103": 0.939,
    },
    "colmap": {
        "pose_auc_1": 17.3,
        "pose_auc_5": 47.5,
        "pose_auc_30": 80.0,
        "pose_ate_rmse": 0.0274,
        "ray_dirs_err_deg": 5.23,
    },
    "colmap_full_res": {
        "pose_auc_1": 21.4,
        "pose_auc_5": 53.4,
        "pose_auc_30": 82.8,
        "pose_ate_rmse": 0.0264,
        "ray_dirs_err_deg": 4.97,
    },
    "glomap": {
        "pose_auc_1": 22.1,
        "pose_auc_5": 57.1,
        "pose_auc_30": 86.3,
        "pose_ate_rmse": 0.0135,
        "ray_dirs_err_deg": 2.71,
    },
}


def slim(d):
    return {
        "final": d["final"],
        "per_view": {
            k: {"sets": b["sets"], "mean": b["mean"]}
            for k, b in d["per_view"].items()
        },
    }


def main() -> None:
    lm = json.loads((PC / "loopmap_tdx_eth3d_66sets_tf32on.json").read_text())
    vg = json.loads(
        (PC / "vggt_omega_tdx_eth3d_66sets_tf32on.json").read_text()
    )
    out = {
        "generated": "2026-12-17",
        "provenance": {
            "dataset": "TDX-style ETH3D sampler, 1 set per scene x view count "
            "(66 sets, 2-32 views, seed 777, covisibility 0.025), 512x336",
            "metrics_code": "cpp_ggml/scripts/vendor/mapanything_min with "
            "TF32 disabled for metric computation (exact FP32 bmm)",
            "loopmap_ckpt_sha256": (
                "7ac34169981e2846142595f1a4080a22134b68b6a9e8f41e391d103ed3621e57"
            ),
            "vggt_ckpt": (
                "MultiViewRecon/models/pytorch/vggt-omega/vggt_omega_1b_512.pt"
            ),
            "precision": "official model forward precision (bf16 autocast / "
            "TF32 as shipped); metrics computed with TF32 off",
            "generator": "scripts/bench_pytorch_multiview.py + "
            "scripts/build_pytorch_check_summary.py",
        },
        "protocol_tdx_eth3d_66set": {
            "loopmap": slim(lm),
            "vggt_omega": slim(vg),
        },
        "paper_table34_eth3d": PAPER,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", OUT)
    for name, d in (("loopmap", lm), ("vggt_omega", vg)):
        print(
            name,
            "final",
            {
                k: round(d["final"][k], 4)
                for k in (
                    "pose_auc_1",
                    "pose_auc_5",
                    "pose_ate_rmse",
                    "depth_abs_rel",
                    "pointmaps_abs_rel",
                )
            },
        )
        print(
            "  per-view AUC@5",
            {
                v: round(b["mean"]["pose_auc_5"], 2)
                for v, b in d["per_view"].items()
            },
        )


if __name__ == "__main__":
    main()
