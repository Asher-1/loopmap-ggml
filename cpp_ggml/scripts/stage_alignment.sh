#!/usr/bin/env bash
# =============================================================================
# stage_alignment.sh — plan P0.3 acceptance: per-stage alignment against torch.
#
# Builds a `LOOPMAP_ENABLE_DUMP=ON` CPU binary, runs it with `--dump-dir`, runs
# `scripts/spy_torch_loopmap.py` over the SAME frames, and compares every stage
# tensor with `scripts/cmp_stage_alignment.py`.
#
# Covers the five families the plan names: token / rope / cached layers /
# camera head / depth head.
#
# Usage:
#   bash scripts/stage_alignment.sh                 # tiny f32 model (default)
#   bash scripts/stage_alignment.sh --frames <f> --S 2 --H 336 --W 512 \
#        --gguf models/gguf/loopmap-f16.gguf --checkpoint models/pytorch/loopmap
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${LOOPMAP_PY:-python3}"

GGUF="models/gguf/loopmap-tiny-f32.gguf"
FRAMES="/tmp/loopmap-gate/tiny_ref_fixed.frames.bin"
CKPT=""
S=2; H=64; W=64
STEPS=2
OUT="${LOOPMAP_STAGE_OUT:-benchmarks/results/stage_alignment.json}"
DUMP="${LOOPMAP_STAGE_TMP:-/tmp/loopmap-stage}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gguf) GGUF="$2"; shift 2 ;;
        --frames) FRAMES="$2"; shift 2 ;;
        --checkpoint) CKPT="$2"; shift 2 ;;
        --S) S="$2"; shift 2 ;;
        --H) H="$2"; shift 2 ;;
        --W) W="$2"; shift 2 ;;
        --steps) STEPS="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

if [[ ! -x build-cpu-dump/bin/loopmap-cli ]]; then
    echo "[stage] configuring build-cpu-dump (LOOPMAP_ENABLE_DUMP=ON)"
    cmake -S . -B build-cpu-dump -DCMAKE_BUILD_TYPE=Release \
        -DLOOPMAP_ENABLE_DUMP=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF >/dev/null
fi
cmake --build build-cpu-dump -j"$(nproc)" >/dev/null

rm -rf "$DUMP"
mkdir -p "$DUMP/cpp" "$DUMP/torch"

echo "[stage] C++ stage dumps"
./build-cpu-dump/bin/loopmap-cli \
    --model "$GGUF" --bin "$FRAMES" --H "$H" --W "$W" --S "$S" \
    --device cpu --out-prefix "$DUMP/cpp/run" --dump-dir "$DUMP/cpp" \
    --max-steps "$STEPS" --no-adaptive --decode-steps "1,$STEPS" | tail -2

echo "[stage] torch spy"
SPY_ARGS=(--frames "$FRAMES" --S "$S" --H "$H" --W "$W" \
          --max-steps "$STEPS" --out "$DUMP/torch")
if [[ -n "$CKPT" ]]; then SPY_ARGS+=(--checkpoint "$CKPT"); else SPY_ARGS+=(--tiny); fi
"$PY" scripts/spy_torch_loopmap.py "${SPY_ARGS[@]}"

echo "[stage] compare"
"$PY" scripts/cmp_stage_alignment.py \
    --cpp "$DUMP/cpp" --torch "$DUMP/torch" --out "$OUT"
