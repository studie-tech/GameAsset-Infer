#!/usr/bin/env bash
# Inkling 2 Mini, fast 10-lane GB10 recipe (recipes/inkling2-mini-gb10-fast.toml).
set -euo pipefail
export INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.18}"
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_inkling2_common.sh" inkling2-mini-gb10-fast "$@"
