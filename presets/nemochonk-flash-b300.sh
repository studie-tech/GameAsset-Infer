#!/usr/bin/env bash
# Blackwell Ultra (sm_103a: 1x B300 268GB / DGX Station GB300 288GB) launcher for
# NemoChonk-Flash-422B-A24B-Preview (recipes/nemochonk-flash-b300.toml).
set -euo pipefail

_presets_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_presets_dir}/.." && pwd)"

MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/NemoChonk-Flash-422B-A24B-Preview-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/NemoChonk-Flash-422B-A24B-Preview-Infernix.infernix}"
BINARY="${BINARY:-${REPO_ROOT}/build-sm103a/apps/infernix-serve}"
RECIPE="${RECIPE:-${REPO_ROOT}/recipes/nemochonk-flash-b300.toml}"

# Clean quality defaults (zero 1-term prefill approximation, zero router mass-cap pruning):
export INFERNIX_PREFILL_MOE_MASS_CAP="${INFERNIX_PREFILL_MOE_MASS_CAP:-0.0}"
export INFERNIX_DECODE_MOE_MASS_CAP="${INFERNIX_DECODE_MOE_MASS_CAP:-0.0}"
export INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.0}"

if [[ ! -x "${BINARY}" ]]; then
    echo "presets: missing executable ${BINARY}" >&2
    echo "presets: build with: cmake -B build-sm103a -G Ninja -DCMAKE_CUDA_ARCHITECTURES=103a && ninja -C build-sm103a infernix-serve" >&2
    exit 1
fi
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    exec "${BINARY}" --help
fi
if [[ ! -f "${MODEL}" ]]; then
    echo "presets: missing model artifact ${MODEL}" >&2
    exit 1
fi

cd "${REPO_ROOT}"
args=()
if [[ -n "${HOST:-}" ]]; then args+=(--host "${HOST}"); fi
if [[ -n "${PORT:-}" ]]; then args+=(--port "${PORT}"); fi

exec "${BINARY}" "${MODEL}" --config "${RECIPE}" "${args[@]}" "$@"
