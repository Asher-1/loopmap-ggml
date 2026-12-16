#!/usr/bin/env bash
# =============================================================================
# run_loopmap_ggml.sh — one-click launcher for the pure C++ (ggml v1.2.0)
# LoopMap runtime in cpp_ggml/.
#
# Subcommands:
#   build     configure + build the C++ runtime (backend auto-detected)
#   convert   checkpoint (.safetensors) -> GGUF (default tier f16)
#   infer     run the CLI on images / a frames.bin dump
#   gate      the three-layer gate matrix vs the torch reference
#   stage     per-stage alignment vs torch (plan P0.3; builds build-cpu-dump)
#   bench     two-sided latency benchmark (C++ vs torch)
#   patches   verify the ggml patch stack (replay + byte compare)
#   help      this text
#
# Shared options:
#   --backend auto|cpu|cuda|vulkan|metal   (default auto)
#   --build-dir DIR                        (default build-<backend>)
#   --jobs N                               (default nproc)
#   --tier f16|q8_0|f32                     (convert / infer / bench; default f16)
#   --py PYTHON                            python with torch + gguf + safetensors
#
# Everything here is a thin wrapper over scripts/*.sh and scripts/*.py; nothing
# is reimplemented. The gate and bench subcommands print the exact command they
# run, so a failing run can be reproduced by hand.
#
# Models:
#   models/gguf/ is gitignored, so a fresh clone has no model files. All three
#   shipped files (f16, q8_0, and the tiny regression fixture) are published at
#     https://huggingface.co/Asher-1/multi_view_recon/tree/main
#   and must be fetched before `gate` / `stage` / `bench` / `infer`:
#     hf download Asher-1/multi_view_recon \
#         loopmap-f16.gguf loopmap-q8_0.gguf loopmap-tiny-f32.gguf \
#         --local-dir models/gguf
#   `convert` is only needed for a re-export (e.g. the tiny fixture).
#   See models/MODEL_CARDS.md.
# =============================================================================
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${LOOPMAP_PY:-python3}"
BACKEND=auto
BUILD_DIR=""
JOBS="$(nproc 2>/dev/null || echo 4)"
TIER=f16
CKPT="${LOOPMAP_CKPT:-${ROOT}/models/pytorch/loopmap/model.safetensors}"
EXTRA=()

SUB="${1:-help}"
shift || true

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend) BACKEND="$2"; shift 2 ;;
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --tier) TIER="$2"; shift 2 ;;
        --py) PY="$2"; shift 2 ;;
        --ckpt) CKPT="$2"; shift 2 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done

if [[ "${BACKEND}" == "auto" ]]; then
    if command -v nvcc >/dev/null 2>&1; then BACKEND=cuda
    elif command -v vulkaninfo >/dev/null 2>&1; then BACKEND=vulkan
    else BACKEND=cpu; fi
fi
[[ -z "${BUILD_DIR}" ]] && BUILD_DIR="${ROOT}/build-${BACKEND}"

run() { echo "+ $*"; "$@"; }

case "${SUB}" in
build)
    args=(-S "${ROOT}" -B "${BUILD_DIR}")
    case "${BACKEND}" in
        cuda) args+=(-DLOOPMAP_GGML_CUDA=ON) ;;
        vulkan) args+=(-DLOOPMAP_GGML_VULKAN=ON) ;;
        metal) args+=(-DLOOPMAP_GGML_METAL=ON) ;;
        cpu) ;;
        *) echo "unknown backend ${BACKEND}" >&2; exit 2 ;;
    esac
    run cmake "${args[@]}" && run cmake --build "${BUILD_DIR}" -j "${JOBS}"
    ;;
convert)
    out="${ROOT}/models/gguf/loopmap-${TIER}.gguf"
    run "${PY}" "${ROOT}/scripts/convert_loopmap_to_gguf.py" "${CKPT}" "${out}" \
        --outtype "${TIER}"
    ;;
infer)
    cli="${BUILD_DIR}/bin/loopmap-cli"
    [[ -x "${cli}" ]] || { echo "build first: $0 build --backend ${BACKEND}" >&2; exit 1; }
    gguf="${ROOT}/models/gguf/loopmap-${TIER}.gguf"
    [[ -f "${gguf}" ]] || { echo "missing ${gguf}; run: $0 convert --tier ${TIER}" >&2; exit 1; }
    if [[ ${#EXTRA[@]} -eq 0 ]]; then
        echo "pass the CLI flags after the launcher options, e.g." >&2
        echo "  $0 infer --backend ${BACKEND} --tier ${TIER} --images a.jpg b.jpg --out-prefix out" >&2
        exit 2
    fi
    run "${cli}" --model "${gguf}" --device "${BACKEND}" "${EXTRA[@]}"
    ;;
gate)
    run env LOOPMAP_PY="${PY}" bash "${ROOT}/scripts/e2e_gate_matrix.sh" loopmap
    ;;
stage)
    run env LOOPMAP_PY="${PY}" bash "${ROOT}/scripts/stage_alignment.sh" \
        "${EXTRA[@]}"
    ;;
bench)
    run "${PY}" "${ROOT}/scripts/bench_latency.py" --help
    echo "run it with the frames/geometry you want, e.g."
    echo "  ${PY} ${ROOT}/scripts/bench_latency.py --frames <frames.bin> --S 2 --H 336 --W 512 --device ${BACKEND}"
    ;;
patches)
    run bash "${ROOT}/scripts/verify_ggml_patch_stack.sh"
    ;;
help | *)
    sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    ;;
esac
