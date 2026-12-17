#!/usr/bin/env bash
# e2e_schedule_gate.sh loopmap
#
# End-to-end gate for the upstream 08f4522 unified inference schedules:
#
#   auto:    torch LoopMapper defaults (accelerate="auto", memory_efficient=
#            "auto" -> balanced dense global attention, chunked ME schedule,
#            W8A16 per-channel INT8 trunk weights) vs the C++ CLI's default
#            auto resolution (no schedule flags; single-tile plain inventory
#            + Q8_0-resident W8A16 on this geometry).
#   sparse:  accelerate="sparse" with budget=0.5, min_sampled_keys=64,
#            dense_token_threshold=0 (forces the ASAP3R-style sampled global
#            attention on the gate frames) vs the C++ CLI's sparse preset with
#            the same field overrides.
#
# Every cell is compared by scripts/cmp_gate_loopmap.py with the tier measured
# from these runs (w8a16 / sparse): three layers (fixed-K numerics, K_stop
# equality, per-transition signals).  The torch reference runs on CUDA (its
# auto acceleration/W8A16 requires CUDA + Triton); the C++ arm runs on every
# requested GPU backend and both profiles (parity, fast).
#
# Env:
#   LOOPMAP_PY                 python with CUDA torch + triton + gguf +
#                              safetensors (default: python3)
#   LOOPMAP_CKPT               checkpoint .safetensors
#   LOOPMAP_SCHED_OUT          results dir (default:
#                              benchmarks/results/gate_schedule)
#   LOOPMAP_SCHED_WORK         scratch dir (default:
#                              /tmp/loopmap-schedule-gate)
#   LOOPMAP_SCHED_BACKENDS     space separated GPU backends (default:
#                              "cuda vulkan")
#   LOOPMAP_SCHED_PROFILES     space separated C++ profiles (default:
#                              "parity fast")
#   LOOPMAP_SCHED_SPARSE_BUDGET  sparse budget override (default: 0.5)
#   LOOPMAP_SCHED_MIN_KEYS     sparse min_sampled_keys override (default: 64)
#   LOOPMAP_SCHED_GGUF         C++ GGUF (default: models/gguf/loopmap-f16.gguf)
#   LOOPMAP_SCHED_FAST_ONLY    set to 1 to run only the fast C++ profile

set -uo pipefail

ARCH="${1:-loopmap}"
if [[ "${ARCH}" != "loopmap" ]]; then
    echo "usage: e2e_schedule_gate.sh loopmap" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${LOOPMAP_PY:-python3}"
OUT="${LOOPMAP_SCHED_OUT:-${ROOT}/benchmarks/results/gate_schedule}"
WORK="${LOOPMAP_SCHED_WORK:-/tmp/loopmap-schedule-gate}"
CKPT="${LOOPMAP_CKPT:-${ROOT}/models/pytorch/loopmap/model.safetensors}"
BACKENDS="${LOOPMAP_SCHED_BACKENDS:-cuda vulkan}"
PROFILES="${LOOPMAP_SCHED_PROFILES:-parity fast}"
if [[ "${LOOPMAP_SCHED_FAST_ONLY:-}" == "1" ]]; then
    PROFILES="fast"
fi
SPARSE_BUDGET="${LOOPMAP_SCHED_SPARSE_BUDGET:-0.5}"
SPARSE_MIN_KEYS="${LOOPMAP_SCHED_MIN_KEYS:-64}"
GGUF="${LOOPMAP_SCHED_GGUF:-${ROOT}/models/gguf/loopmap-f16.gguf}"

S=2
H=336
W=512
K_FIXED=4
K_ADAPTIVE=8
CUTOFF_FIRING=0.5

mkdir -p "${OUT}" "${WORK}"

RUN_STAMP="$(date --iso-8601=seconds)"

declare -A MODE_FLAGS=(
    [fixed]="--max-steps ${K_FIXED} --no-adaptive"
    [adaptive]="--max-steps ${K_ADAPTIVE}"
    [firing]="--max-steps ${K_ADAPTIVE} --cutoff ${CUTOFF_FIRING}"
)
MODES=(fixed adaptive firing)
KINDS=(auto sparse)

fail=0
declare -a SUMMARY

# The torch reference is GPU-only: upstream accelerate="auto" resolves off on
# CPU and W8A16 is a CUDA-only feature.
if [[ ! -f "${GGUF}" ]]; then
    echo "missing GGUF: ${GGUF}" >&2
    exit 2
fi

run_reference() {  # $1 kind, $2 mode, $3 out prefix
    local kind="$1" mode="$2" prefix="$3"
    if [[ -f "${prefix}.meta.json" ]]; then
        echo "  reference cached: ${prefix}"
        return 0
    fi
    echo "  torch reference (${kind} ${mode}) ..."
    local extra=()
    case "${mode}" in
        fixed) extra=(--max-steps "${K_FIXED}" --no-adaptive) ;;
        adaptive) extra=(--max-steps "${K_ADAPTIVE}") ;;
        firing) extra=(--max-steps "${K_ADAPTIVE}" --cutoff "${CUTOFF_FIRING}") ;;
    esac
    local sched=()
    if [[ "${kind}" == "auto" ]]; then
        sched=(--upstream-schedule)
    else
        sched=(--accelerate sparse --sparse-budget "${SPARSE_BUDGET}" \
            --min-sampled-keys "${SPARSE_MIN_KEYS}" \
            --dense-token-threshold 0)
    fi
    "${PY}" "${ROOT}/scripts/dump_torch_loopmap.py" --checkpoint "${CKPT}" \
        --device cuda --S "${S}" --H "${H}" --W "${W}" --out "${prefix}" \
        "${sched[@]}" "${extra[@]}" > "${prefix}.log" 2>&1
    if [[ ! -f "${prefix}.meta.json" ]]; then
        echo "  ERROR: torch reference failed (see ${prefix}.log)" >&2
        return 1
    fi
}

echo "== torch upstream-schedule references (S=${S} ${H}x${W}, CUDA) =="
for kind in "${KINDS[@]}"; do
    for mode in "${MODES[@]}"; do
        run_reference "${kind}" "${mode}" "${WORK}/ref_${kind}_${mode}" || fail=1
    done
done

echo
echo "== schedule gate matrix =="
FRAMES="${WORK}/ref_auto_fixed.frames.bin"
for backend in ${BACKENDS}; do
    cli="${ROOT}/build-${backend}/bin/loopmap-cli"
    if [[ ! -x "${cli}" ]]; then
        echo "SKIP backend=${backend} (no ${cli})"
        SUMMARY+=("| ${backend} | - | - | - | SKIP (not built) |")
        continue
    fi
    for kind in "${KINDS[@]}"; do
        if [[ "${kind}" == "auto" ]]; then
            tier="w8a16"
            sched_flags=()
        else
            tier="sparse"
            sched_flags=(--accelerate sparse \
                --sparse-budget "${SPARSE_BUDGET}" \
                --min-sampled-keys "${SPARSE_MIN_KEYS}")
        fi
        for profile in ${PROFILES}; do
            prof_flags=()
            if [[ "${profile}" == "fast" ]]; then
                prof_flags=(--no-f32-accuracy)
            fi
            for mode in "${MODES[@]}"; do
                cell="${backend}-${kind}-${profile}-${mode}"
                cpp_prefix="${WORK}/cpp_${cell}"
                # shellcheck disable=SC2086
                "${cli}" --model "${GGUF}" --bin "${FRAMES}" \
                    --H "${H}" --W "${W}" --S "${S}" --device "${backend}" \
                    "${sched_flags[@]}" ${MODE_FLAGS[$mode]} \
                    "${prof_flags[@]}" --out-prefix "${cpp_prefix}" \
                    > "${cpp_prefix}.log" 2>&1
                rc=$?
                if [[ ${rc} -ne 0 || ! -f "${cpp_prefix}.meta.json" ]]; then
                    echo "FAIL ${cell}: CLI exit ${rc} (see ${cpp_prefix}.log)"
                    SUMMARY+=("| ${backend} | ${kind} | ${profile} | ${mode} | FAIL (CLI) |")
                    fail=1
                    continue
                fi
                if "${PY}" "${ROOT}/scripts/cmp_gate_loopmap.py" \
                    --ref "${WORK}/ref_${kind}_${mode}" --cpp "${cpp_prefix}" \
                    --tier "${tier}" --cell "${cell}" \
                    --json "${OUT}/${cell}.json" > "${cpp_prefix}.gate.txt" 2>&1; then
                    echo "PASS ${cell}"
                    SUMMARY+=("| ${backend} | ${kind} | ${profile} | ${mode} | PASS |")
                else
                    echo "FAIL ${cell} (see ${cpp_prefix}.gate.txt)"
                    SUMMARY+=("| ${backend} | ${kind} | ${profile} | ${mode} | FAIL |")
                    fail=1
                fi
            done
        done
    done
done

{
    echo "# LoopMap ggml upstream-schedule gate matrix"
    echo
    echo "run: ${RUN_STAMP}"
    echo "geometry: S=${S}, ${H}x${W}; modes: fixed (K=${K_FIXED}, cutoff 0),"
    echo "adaptive (default rule, max ${K_ADAPTIVE}), firing (cutoff ${CUTOFF_FIRING})."
    echo "kinds: auto = upstream LoopMapper defaults (accelerate=auto -> balanced,"
    echo "memory_efficient=auto, W8A16 trunk weights) vs C++ default auto; sparse ="
    echo "accelerate=sparse with sparse_budget=${SPARSE_BUDGET}, min_sampled_keys=${SPARSE_MIN_KEYS},"
    echo "dense_token_threshold=0."
    echo "tiers: auto -> \`w8a16\`, sparse -> \`sparse\` (scripts/cmp_gate_loopmap.py)."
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
    echo "| backend | kind | profile | mode | result |"
    echo "|---|---|---|---|---|"
    for row in "${SUMMARY[@]}"; do echo "${row}"; done
} > "${OUT}/schedule_gate_matrix.md"

echo
echo "wrote ${OUT}/schedule_gate_matrix.md"
if [[ ${fail} -ne 0 ]]; then
    echo "RESULT: FAIL"
    exit 1
fi
echo "RESULT: PASS"
