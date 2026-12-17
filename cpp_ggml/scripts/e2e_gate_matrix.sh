#!/usr/bin/env bash
# e2e_gate_matrix.sh loopmap
#
# The LoopMap gate matrix: {tiny, real} x {f16, q8_0} x {CPU, CUDA,
# Vulkan} x {fixed-K, default-rule, firing-rule}, each cell compared against the
# official torch reference by scripts/cmp_gate_loopmap.py (three layers: fixed-K
# numerics, K_stop equality, per-transition signals).
#
# A backend or tier whose build directory / GGUF is missing is reported as SKIP
# (never as PASS). Nothing here raises a tolerance: cmp_gate_loopmap.py owns the
# per-tier floors.
#
# Env:
#   LOOPMAP_PY         python with torch + gguf + safetensors (default: python3)
#   LOOPMAP_CKPT       checkpoint .safetensors (default: models/pytorch/loopmap/model.safetensors)
#   LOOPMAP_GATE_OUT   results dir (default: benchmarks/results/gate)
#   LOOPMAP_GATE_WORK  scratch dir for references and C++ dumps (default: /tmp/loopmap-gate)
#   LOOPMAP_TIERS      space separated tiers (default: "f16 q8_0" -- the
#                      shipped set. The K-quant tiers were removed with their
#                      converter support, see models/MODEL_CARDS.md)
#   LOOPMAP_BACKENDS   space separated backends (default: "cpu cuda vulkan")
#   LOOPMAP_SKIP_TINY  set to skip the tiny-model row

set -uo pipefail

ARCH="${1:-loopmap}"
if [[ "${ARCH}" != "loopmap" ]]; then
    echo "usage: e2e_gate_matrix.sh loopmap" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${LOOPMAP_PY:-python3}"
OUT="${LOOPMAP_GATE_OUT:-${ROOT}/benchmarks/results/gate}"
WORK="${LOOPMAP_GATE_WORK:-/tmp/loopmap-gate}"
CKPT="${LOOPMAP_CKPT:-${ROOT}/models/pytorch/loopmap/model.safetensors}"
TIERS="${LOOPMAP_TIERS:-f16 q8_0}"
BACKENDS="${LOOPMAP_BACKENDS:-cpu cuda vulkan}"

# gate geometry: 2 views at the official 512x336 long side, patch 16
S=2
H=336
W=512
K_FIXED=4
K_ADAPTIVE=8
CUTOFF_FIRING=0.5

mkdir -p "${OUT}" "${WORK}"

RUN_STAMP="$(date --iso-8601=seconds)"
PROFILE="parity"
if [[ -n "${LOOPMAP_GATE_FAST:-}" ]]; then
    PROFILE="fast"
fi

# mode name -> CLI flags (the reference dump uses the same knobs)
declare -A MODE_FLAGS=(
    [fixed]="--max-steps ${K_FIXED} --no-adaptive"
    [adaptive]="--max-steps ${K_ADAPTIVE}"
    [firing]="--max-steps ${K_ADAPTIVE} --cutoff ${CUTOFF_FIRING}"
)
MODES=(fixed adaptive firing)

fail=0
declare -a SUMMARY

run_reference() {  # $1 mode, $2 out prefix
    local mode="$1" prefix="$2"
    if [[ -f "${prefix}.meta.json" ]]; then
        echo "  reference cached: ${prefix}"
        return 0
    fi
    echo "  torch reference (${mode}) ..."
    local extra=()
    case "${mode}" in
        fixed) extra=(--max-steps "${K_FIXED}" --no-adaptive) ;;
        adaptive) extra=(--max-steps "${K_ADAPTIVE}") ;;
        firing) extra=(--max-steps "${K_ADAPTIVE}" --cutoff "${CUTOFF_FIRING}") ;;
    esac
    "${PY}" "${ROOT}/scripts/dump_torch_loopmap.py" --checkpoint "${CKPT}" \
        --S "${S}" --H "${H}" --W "${W}" --out "${prefix}" "${extra[@]}" \
        > "${prefix}.log" 2>&1
    if [[ ! -f "${prefix}.meta.json" ]]; then
        echo "  ERROR: torch reference failed (see ${prefix}.log)" >&2
        return 1
    fi
}

echo "== torch references (S=${S} ${H}x${W}) =="
for mode in "${MODES[@]}"; do
    run_reference "${mode}" "${WORK}/ref_${mode}" || fail=1
done

# tiny model: its own references (random weights, same seed as the converter)
if [[ -z "${LOOPMAP_SKIP_TINY:-}" ]]; then
    for mode in "${MODES[@]}"; do
        local_prefix="${WORK}/tiny_ref_${mode}"
        if [[ ! -f "${local_prefix}.meta.json" ]]; then
            extra=()
            case "${mode}" in
                fixed) extra=(--max-steps 4 --no-adaptive) ;;
                adaptive) extra=(--max-steps 8) ;;
                firing) extra=(--max-steps 8 --cutoff 0.5) ;;
            esac
            "${PY}" "${ROOT}/scripts/dump_torch_loopmap.py" --tiny --S 2 --H 64 \
                --W 64 --out "${local_prefix}" "${extra[@]}" \
                > "${local_prefix}.log" 2>&1 || fail=1
        fi
    done
fi

echo
echo "== gate matrix =="
# LOOPMAP_GATE_FAST=1 gates the FAST kernel profile (--no-f32-accuracy), i.e.
# the same configuration scripts/bench_latency.py measures. The default is the
# parity profile, which is what the C API and the CLI default to.
FAST_FLAGS=""
if [[ -n "${LOOPMAP_GATE_FAST:-}" ]]; then
    FAST_FLAGS="--no-f32-accuracy"
fi
for backend in ${BACKENDS}; do
    build="${ROOT}/build-${backend}"
    cli="${build}/bin/loopmap-cli"
    if [[ ! -x "${cli}" ]]; then
        echo "SKIP backend=${backend} (no ${cli})"
        SUMMARY+=("| ${backend} | - | - | SKIP (not built) |")
        continue
    fi
    for tier in ${TIERS}; do
        gguf="${ROOT}/models/gguf/loopmap-${tier}.gguf"
        if [[ ! -f "${gguf}" ]]; then
            echo "SKIP backend=${backend} tier=${tier} (no ${gguf})"
            SUMMARY+=("| ${backend} | ${tier} | real | SKIP (no GGUF) |")
            continue
        fi
        for mode in "${MODES[@]}"; do
            cell="${backend}-${tier}-${mode}"
            cpp_prefix="${WORK}/cpp_${cell}"
            # shellcheck disable=SC2086
            "${cli}" --model "${gguf}" --bin "${WORK}/ref_${mode}.frames.bin" \
                --H "${H}" --W "${W}" --S "${S}" --device "${backend}" \
                --accelerate off --memory-efficient off \
                --out-prefix "${cpp_prefix}" ${MODE_FLAGS[$mode]} ${FAST_FLAGS} \
                > "${cpp_prefix}.log" 2>&1
            rc=$?
            if [[ ${rc} -ne 0 || ! -f "${cpp_prefix}.meta.json" ]]; then
                echo "FAIL ${cell}: CLI exit ${rc} (see ${cpp_prefix}.log)"
                SUMMARY+=("| ${backend} | ${tier} | ${mode} | FAIL (CLI) |")
                fail=1
                continue
            fi
            if "${PY}" "${ROOT}/scripts/cmp_gate_loopmap.py" \
                --ref "${WORK}/ref_${mode}" --cpp "${cpp_prefix}" \
                --tier "${tier}" --cell "${cell}" \
                --json "${OUT}/${cell}.json" > "${cpp_prefix}.gate.txt" 2>&1; then
                echo "PASS ${cell}"
                SUMMARY+=("| ${backend} | ${tier} | ${mode} | PASS |")
            else
                echo "FAIL ${cell} (see ${cpp_prefix}.gate.txt)"
                SUMMARY+=("| ${backend} | ${tier} | ${mode} | FAIL |")
                fail=1
            fi
        done
    done
done

# tiny row (CPU only: it is the fast shape/loop regression, not a backend test)
if [[ -z "${LOOPMAP_SKIP_TINY:-}" && -x "${ROOT}/build-cpu/bin/loopmap-cli" ]]; then
    tiny_gguf="${ROOT}/models/gguf/loopmap-tiny-f32.gguf"
    if [[ -f "${tiny_gguf}" ]]; then
        for mode in "${MODES[@]}"; do
            cell="cpu-tiny-${mode}"
            cpp_prefix="${WORK}/cpp_${cell}"
            # shellcheck disable=SC2086
            "${ROOT}/build-cpu/bin/loopmap-cli" --model "${tiny_gguf}" \
                --bin "${WORK}/tiny_ref_${mode}.frames.bin" --H 64 --W 64 --S 2 \
                --device cpu --out-prefix "${cpp_prefix}" \
                ${MODE_FLAGS[$mode]} ${FAST_FLAGS} > "${cpp_prefix}.log" 2>&1
            if "${PY}" "${ROOT}/scripts/cmp_gate_loopmap.py" \
                --ref "${WORK}/tiny_ref_${mode}" --cpp "${cpp_prefix}" \
                --tier f32 --cell "${cell}" \
                --json "${OUT}/${cell}.json" > "${cpp_prefix}.gate.txt" 2>&1; then
                echo "PASS ${cell}"
                SUMMARY+=("| cpu | tiny-f32 | ${mode} | PASS |")
            else
                echo "FAIL ${cell} (see ${cpp_prefix}.gate.txt)"
                SUMMARY+=("| cpu | tiny-f32 | ${mode} | FAIL |")
                fail=1
            fi
        done
    fi
fi

{
    echo "# LoopMap ggml gate matrix"
    echo
    echo "run: ${RUN_STAMP}"
    echo "profile: ${PROFILE} (LOOPMAP_GATE_FAST=${LOOPMAP_GATE_FAST:-unset})"
    echo "geometry: S=${S}, ${H}x${W}; modes: fixed (K=${K_FIXED}, cutoff 0),"
    echo "adaptive (default rule, max ${K_ADAPTIVE}), firing (cutoff ${CUTOFF_FIRING})."
    echo
    echo "binaries:"
    for backend in ${BACKENDS}; do
        cli="${ROOT}/build-${backend}/bin/loopmap-cli"
        if [[ -x "${cli}" ]]; then
            echo "- ${backend}: \`$(sha256sum "${cli}" | cut -d' ' -f1)\`"
        else
            echo "- ${backend}: missing"
        fi
    done
    echo
    echo "| backend | tier | mode | result |"
    echo "|---|---|---|---|"
    for row in "${SUMMARY[@]}"; do echo "${row}"; done
} > "${OUT}/gate_matrix.md"

echo
echo "wrote ${OUT}/gate_matrix.md"
if [[ ${fail} -ne 0 ]]; then
    echo "RESULT: FAIL"
    exit 1
fi
echo "RESULT: PASS"
