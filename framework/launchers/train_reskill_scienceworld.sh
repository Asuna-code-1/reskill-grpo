#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RESKILL_TASK=scienceworld
exec python "${SCRIPT_DIR}/reskill_recipe.py" "$@"
