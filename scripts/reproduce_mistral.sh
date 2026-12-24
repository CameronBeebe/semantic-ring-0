#!/usr/bin/env bash
# Reproduce the full semantic-RISC benchmark suite with mistralai/mistral-5-nano.
# Defaults to --offline unless --live --confirm is passed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/reproduce_model.sh" \
  --model "mistralai/mistral-5-nano" \
  --profile "mistral-5-nano" \
  --max-cost-oolong200 "4.0" \
  --max-cost-oolong131k "2.5" \
  --max-cost-swebench "8.0" \
  --max-cost-hard51 "4.0" \
  "$@"
