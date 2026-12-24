#!/usr/bin/env bash
# Master orchestrator for semantic-RISC reproducibility.
#   Offline (default, $0):  scripts/reproduce_all.sh
#   Single model live:      scripts/reproduce_all.sh --models mistral --live --confirm
#   Multiple models live:   scripts/reproduce_all.sh --models mistral,intellect --live --confirm
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$ROOT_DIR"

MODELS="mistral"
MODE="offline"
OUT_BASE=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: scripts/reproduce_all.sh [options] [-- <extra args forwarded to model scripts>]

Options:
  --offline             Run zero-spend offline tests, audit, and all 4 --offline-smoke runners (default)
  --live                Run live paid benchmarks for --models (requires --confirm)
  --models <csv>        Comma-separated subset of: mistral,intellect (default: mistral)
  --out-root <dir>      Shared parent output dir for all models in this batch
  --only <csv>          Forwarded: subset of oolong200,oolong131k,oolong_pairs,swebench_lite,aalcr,hard51
  --dry-run             Print commands without executing
  --confirm             Required for --live paid runs
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --offline) MODE="offline"; shift ;;
    --live) MODE="live"; EXTRA_ARGS+=(--live); shift ;;
    --models) MODELS="$2"; shift 2 ;;
    --out-root) OUT_BASE="$2"; shift 2 ;;
    --only) EXTRA_ARGS+=(--only "$2"); shift 2 ;;
    --dry-run) EXTRA_ARGS+=(--dry-run); shift ;;
    --confirm) EXTRA_ARGS+=(--confirm); shift ;;
    --resume) EXTRA_ARGS+=(--resume); shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ "$MODE" == "offline" ]]; then
  exec "${SCRIPT_DIR}/reproduce_model.sh" --offline ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi

GIT_SHORT="$(git rev-parse --short HEAD)"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -z "$OUT_BASE" ]]; then
  OUT_BASE="${XDG_CACHE_HOME:-$HOME/.cache}/semantic-risc/semantic_risc_repro/${GIT_SHORT}_${TS}"
fi

IFS=',' read -r -a MODEL_LIST <<< "$MODELS"
for m in "${MODEL_LIST[@]}"; do
  case "$m" in
    mistral)
      "${SCRIPT_DIR}/reproduce_mistral.sh" --out-root "${OUT_BASE}/mistral-5-nano" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
      ;;
    intellect)
      "${SCRIPT_DIR}/reproduce_intellect.sh" --out-root "${OUT_BASE}/intellect-4" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
      ;;
    *)
      echo "Unknown model profile '$m' (expected 'mistral' or 'intellect')." >&2
      exit 2
      ;;
  esac
done

echo ""
echo "=== All requested model profiles finished under: ${OUT_BASE} ==="
