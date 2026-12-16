#!/usr/bin/env bash
# =============================================================================
# run_loopmap_recon.sh — one click, from a fresh clone to a replayable
# reconstruction comparison of the pure C++ (ggml v1.2.0) runtime against the
# official pytorch-cuda implementation.
#
#   git clone <repo> && cd <repo> && ./run_loopmap_recon.sh
#
# Stages (each is skipped when its output already exists, and each can be
# skipped explicitly):
#   env        a python with torch (CUDA), gguf, trimesh, imageio, matplotlib;
#              created in .venv-loopmap-recon when the current python lacks them
#   submodules ggml v1.2.0 + the ggml patch stack, verified byte-for-byte
#   build      build-<backend>/bin/loopmap-cli for every requested backend
#   models     loopmap-{f16,q8_0}.gguf and the official torch checkpoint
#   data       the 13 official ETH3D WAI test scenes
#   recon      reconstruction alignment + GLB export + viewer site
#   serve      the three.js replay GUI on http://127.0.0.1:<port>/index.html
#
# Options:
#   --python PY            interpreter to use (skips venv creation)
#   --venv DIR             venv to create (default .venv-loopmap-recon)
#   --torch-index URL      pip index for torch (default: the CUDA wheel index
#                          matching nvcc, else PyPI)
#   --backends LIST        default cuda,vulkan (cpu is always buildable)
#   --tiers LIST           default f16,q8_0
#   --scenes LIST|all      default all
#   --views N              views per scene (default 6)
#   --gui-scene NAME       scene shown in the viewer (default: the first one)
#   --port N               viewer port (default 8000)
#   --skip-env | --skip-submodules | --skip-build | --skip-model | --skip-data
#   --skip-recon | --no-serve | --check | --yes
# =============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP="${REPO}/cpp_ggml"
VENV="${REPO}/.venv-loopmap-recon"
PY=""
TORCH_INDEX=""
BACKENDS="cuda,vulkan"
TIERS="f16,q8_0"
SCENES="all"
VIEWS=6
GUI_SCENE=""
PORT=8000
JOBS="$(nproc 2>/dev/null || echo 4)"
SKIP_ENV=0
SKIP_SUB=0
SKIP_BUILD=0
SKIP_MODEL=0
SKIP_DATA=0
SKIP_RECON=0
SERVE=1
CHECK=0
ASSUME_YES=0

log() { printf '\n=== %s ===\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
run() { printf '+ %s\n' "$*"; "$@" || die "command failed: $*"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python) PY="$2"; shift 2 ;;
        --venv) VENV="$2"; shift 2 ;;
        --torch-index) TORCH_INDEX="$2"; shift 2 ;;
        --backends) BACKENDS="$2"; shift 2 ;;
        --tiers) TIERS="$2"; shift 2 ;;
        --scenes) SCENES="$2"; shift 2 ;;
        --views) VIEWS="$2"; shift 2 ;;
        --gui-scene) GUI_SCENE="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --skip-env) SKIP_ENV=1; shift ;;
        --skip-submodules) SKIP_SUB=1; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --skip-model) SKIP_MODEL=1; shift ;;
        --skip-data) SKIP_DATA=1; shift ;;
        --skip-recon) SKIP_RECON=1; shift ;;
        --no-serve) SERVE=0; shift ;;
        --check) CHECK=1; shift ;;
        --yes|-y) ASSUME_YES=1; shift ;;
        -h|--help) sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
done

[[ -d "${CPP}" ]] || die "cpp_ggml/ not found next to this script"

if [[ ${CHECK} -eq 1 ]]; then
    log "plan (nothing is executed)"
    cat <<EOF
repo            ${REPO}
python          ${PY:-<auto: ${VENV} or the current python3>}
backends        ${BACKENDS}
tiers           ${TIERS}
scenes          ${SCENES} (${VIEWS} views each)
gui scene       ${GUI_SCENE:-<first scene>}
viewer          $([[ ${SERVE} -eq 1 ]] && echo "http://127.0.0.1:${PORT}/index.html" || echo "<not served>")
stages          env=$([[ ${SKIP_ENV} -eq 0 ]] && echo on || echo skip) \
submodules=$([[ ${SKIP_SUB} -eq 0 ]] && echo on || echo skip) \
build=$([[ ${SKIP_BUILD} -eq 0 ]] && echo on || echo skip) \
models=$([[ ${SKIP_MODEL} -eq 0 ]] && echo on || echo skip) \
data=$([[ ${SKIP_DATA} -eq 0 ]] && echo on || echo skip) \
recon=$([[ ${SKIP_RECON} -eq 0 ]] && echo on || echo skip)
EOF
    exit 0
fi

# ------------------------------------------------------------------ env
need_py() {
    "$1" - <<'EOF' >/dev/null 2>&1
import importlib
for m in ("torch", "numpy", "scipy", "PIL", "safetensors", "gguf",
          "huggingface_hub", "matplotlib", "imageio", "trimesh", "einops",
          "cv2", "loopmap"):
    importlib.import_module(m)
EOF
}

if [[ -z "${PY}" ]]; then
    if [[ ${SKIP_ENV} -eq 0 ]]; then
        log "python environment"
        if need_py python3; then
            PY="python3"
            echo "using the current python3 (all imports present)"
        else
            if [[ ! -x "${VENV}/bin/python" ]]; then
                python3 -m venv "${VENV}" || die \
                    "could not create a venv (apt install python3-venv), or pass --python"
            fi
            run "${VENV}/bin/python" -m pip install --upgrade pip
            if [[ -z "${TORCH_INDEX}" ]] && command -v nvcc >/dev/null 2>&1; then
                cuda_ver="$(nvcc --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1\2/p' | head -1)"
                [[ -n "${cuda_ver}" ]] && \
                    TORCH_INDEX="https://download.pytorch.org/whl/cu${cuda_ver}"
            fi
            if [[ -n "${TORCH_INDEX}" ]]; then
                "${VENV}/bin/python" -m pip install torch --index-url "${TORCH_INDEX}" \
                    || {
                        echo "no torch wheel at ${TORCH_INDEX}; falling back to PyPI"
                        run "${VENV}/bin/python" -m pip install torch
                    }
            else
                run "${VENV}/bin/python" -m pip install torch
            fi
            run "${VENV}/bin/python" -m pip install -e "${REPO}"
            run "${VENV}/bin/python" -m pip install gguf matplotlib imageio trimesh
            PY="${VENV}/bin/python"
        fi
    else
        PY="python3"
    fi
fi
"${PY}" -c 'import sys; print("python:", sys.executable, sys.version.split()[0])'
TORCH_DEVICE="cuda"
if ! "${PY}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
    TORCH_DEVICE="cpu"
    echo "warning: this torch has no CUDA; the reference arm runs on CPU (slow)"
fi

# ------------------------------------------------------------ submodules
if [[ ${SKIP_SUB} -eq 0 ]]; then
    log "submodules + ggml patch stack"
    run git -C "${REPO}" submodule update --init --recursive
    run bash "${CPP}/scripts/verify_ggml_patch_stack.sh"
fi

# ----------------------------------------------------------------- build
if [[ ${SKIP_BUILD} -eq 0 ]]; then
    log "build"
    command -v cmake >/dev/null 2>&1 || die "cmake is required (apt install cmake)"
    for b in ${BACKENDS//,/ }; do
        case "${b}" in
            cuda)
                command -v nvcc >/dev/null 2>&1 || {
                    echo "skip cuda: nvcc not found (install the CUDA toolkit)"; continue; }
                ;;
            vulkan)
                if ! command -v glslc >/dev/null 2>&1; then
                    echo "skip vulkan: glslc not found (install the Vulkan SDK / shaderc)"; continue
                fi
                ;;
            cpu) ;;
            *) die "unknown backend ${b}" ;;
        esac
        run bash "${CPP}/run_loopmap_ggml.sh" build --backend "${b}" \
            --build-dir "${CPP}/build-${b}" --jobs "${JOBS}"
    done
fi

# ---------------------------------------------------------------- models
if [[ ${SKIP_MODEL} -eq 0 ]]; then
    log "models"
    run "${PY}" - <<'EOF'
from pathlib import Path
from huggingface_hub import hf_hub_download

cpp = Path("cpp_ggml")
jobs = [
    ("Asher-1/multi_view_recon", "loopmap-f16.gguf", cpp / "models/gguf"),
    ("Asher-1/multi_view_recon", "loopmap-q8_0.gguf", cpp / "models/gguf"),
    ("facebook/loopmap", "model.safetensors", cpp / "models/pytorch/loopmap"),
    ("facebook/loopmap", "config.json", cpp / "models/pytorch/loopmap"),
]
for repo, name, dest in jobs:
    if (dest / name).is_file():
        print(f"have {dest / name}")
        continue
    print(f"fetching {repo}:{name} -> {dest}")
    hf_hub_download(repo, name, local_dir=str(dest))
EOF
fi

# ------------------------------------------------------------------ data
if [[ ${SKIP_DATA} -eq 0 ]]; then
    log "official ETH3D WAI test data"
    if [[ -d "${CPP}/data/map-anything-benchmarking/eth3d" ]]; then
        echo "have ${CPP}/data/map-anything-benchmarking/eth3d"
    else
        run "${PY}" "${CPP}/scripts/fetch_eth3d_wai.py" \
            --output-dir "${CPP}/data/map-anything-benchmarking"
    fi
fi

# ----------------------------------------------------------------- recon
if [[ ${SKIP_RECON} -eq 0 ]]; then
    log "reconstruction alignment + viewer site"
    args=(
        --tiers "${TIERS}"
        --backends "${BACKENDS}"
        --scenes "${SCENES}"
        --views "${VIEWS}"
        --torch-device "${TORCH_DEVICE}"
        --port "${PORT}"
    )
    [[ -n "${GUI_SCENE}" ]] && args+=(--gui-scene "${GUI_SCENE}")
    [[ ${SERVE} -eq 1 ]] && args+=(--serve)
    run "${PY}" "${CPP}/scripts/recon_alignment_loopmap.py" "${args[@]}"
else
    # The viewer site is written directly at benchmarks/recon_site.
    site="${CPP}/benchmarks/recon_site"
    [[ -f "${site}/index.html" ]] || die "no viewer site at ${site}; drop --skip-recon"
    log "viewer"
    echo "site: ${site}"
    if [[ ${SERVE} -eq 1 ]]; then
        # http.server takes the port positionally; there is no --port flag.
        run "${PY}" -m http.server "${PORT}" --bind 127.0.0.1 \
            --directory "${site}"
    fi
fi
