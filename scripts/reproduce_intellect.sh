#!/usr/bin/env bash
# Reproduce the full semantic-RISC benchmark suite with prime-intellect/intellect-4.
# Defaults to --offline unless --live --confirm is passed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/reproduce_model.sh" \
  --model "prime-intellect/intellect-4" \
  --profile "intellect-4" \
  --max-cost-oolong200 "10.0" \
  --max-cost-oolong131k "4.0" \
  --max-cost-swebench "15.0" \
  --max-cost-hard51 "6.0" \
  "$@"
