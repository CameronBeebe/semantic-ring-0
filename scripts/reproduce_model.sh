#!/usr/bin/env bash
# Parameterized benchmark reproducibility runner for semantic-RISC.
# Safe by default (--mode offline). Paid runs require --mode live --confirm.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODEL=""
PROFILE=""
MODE="offline"
ONLY="oolong200,oolong131k,oolong_pairs,swebench_lite,aalcr,hard51"
OUT_ROOT=""
WORKERS_OOLONG="1"
LEAF_WORKERS="12"
WORKERS_AGENT="12"
MAX_COST_OOLONG200="4.0"
MAX_COST_OOLONG131K="2.5"
MAX_COST_SWEBENCH="10.0"
MAX_COST_HARD51="4.0"
PARALLEL="1"
RESUME="0"
DRY_RUN="0"
CONFIRM="0"

usage() {
  cat <<'EOF'
Usage: scripts/reproduce_model.sh --model <openrouter-slug> [options]

Options:
  --model <slug>               Outer OpenRouter model slug (required for --mode live)
  --profile <name>             Short directory label (default: sanitized model slug)
  --mode offline|live          Execution mode (default: offline)
  --only <csv>                 Subset of: oolong200,oolong131k,oolong_pairs,swebench_lite,aalcr,hard51
  --out-root <dir>             Output directory (default: ${XDG_CACHE_HOME:-$HOME/.cache}/semantic-risc/semantic_risc_repro/<sha>_<ts>/<profile>)
  --workers-oolong <N>         Outer task concurrency for OOLONG (default: 1, maximizes window cache hits)
  --leaf-workers <N>           Concurrent MAP batches per OOLONG/Pairs task (default: 12)
  --workers-agent <N>          Concurrent (task, arm) workers for SWE-bench/AA-LCR (default: 10)
  --max-cost-oolong200 <usd>   Soft admission stop for OOLONG n=200 (default: 4.0)
  --max-cost-oolong131k <usd>  Soft admission stop for OOLONG 131K n=40 (default: 2.5)
  --max-cost-swebench <usd>    Spend cap for SWE-bench Lite n=300 (default: 10.0)
  --max-cost-hard51 <usd>      Spend cap for SWE-bench Pro V2 Hard n=51 (default: 4.0)
  --parallel                   Run independent benchmarks concurrently (default)
  --sequential                 Run benchmarks one after another
  --resume                     Pass --resume to subdirs that already have manifest.json
  --dry-run                    Print exact commands without executing
  --confirm                    Required acknowledgement for --mode live paid inference
  -h, --help                   Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --live) MODE="live"; shift ;;
    --offline) MODE="offline"; shift ;;
    --only) ONLY="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --workers-oolong) WORKERS_OOLONG="$2"; shift 2 ;;
    --leaf-workers) LEAF_WORKERS="$2"; shift 2 ;;
    --workers-agent) WORKERS_AGENT="$2"; shift 2 ;;
    --max-cost-oolong200) MAX_COST_OOLONG200="$2"; shift 2 ;;
    --max-cost-oolong131k) MAX_COST_OOLONG131K="$2"; shift 2 ;;
    --max-cost-swebench) MAX_COST_SWEBENCH="$2"; shift 2 ;;
    --max-cost-hard51) MAX_COST_HARD51="$2"; shift 2 ;;
    --parallel) PARALLEL="1"; shift ;;
    --sequential) PARALLEL="0"; shift ;;
    --resume) RESUME="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    --confirm) CONFIRM="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

have_uv() {
  command -v uv >/dev/null 2>&1
}

OFFLINE_FALLBACK_NOTED=0

run_pinned() {
  if have_uv; then
    run_cmd uv run --frozen "$@"
    return
  fi
  if [[ "$MODE" != "offline" ]]; then
    echo "uv is required for pinned live reproducibility against uv.lock." >&2
    echo "Install uv, then run: uv sync --frozen" >&2
    exit 2
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    run_cmd uv run --frozen "$@"
    return
  fi
  if [[ "$OFFLINE_FALLBACK_NOTED" != "1" ]]; then
    echo "uv is not installed. Running the offline check with PYTHONPATH=src:. python3." >&2
    echo "Install uv to use the pinned uv.lock path: uv sync --frozen" >&2
    OFFLINE_FALLBACK_NOTED=1
  fi
  export PYTHONPATH="${ROOT_DIR}/src:${ROOT_DIR}${PYTHONPATH:+:$PYTHONPATH}"
  if [[ "$1" == "--extra" ]]; then
    shift 2
    run_cmd python3 -m "$@"
    return
  fi
  if [[ "$1" == "python" ]]; then
    shift
    run_cmd python3 "$@"
    return
  fi
  echo "Unsupported offline fallback command: $*" >&2
  exit 2
}

if [[ "$MODE" == "offline" ]]; then
  echo "=== Offline zero-spend verification (uv.lock) ==="
  run_pinned --extra dev pytest -q
  run_pinned python benchmarks/audit_reported_results.py
  run_pinned python benchmarks/eval_swebench_localize.py --offline-smoke
  run_pinned python benchmarks/eval_oolong.py --offline-smoke
  run_pinned python benchmarks/eval_oolong_pairs.py --offline-smoke
  run_pinned python benchmarks/eval_aalcr.py --offline-smoke
  echo "=== Offline verification complete ==="
  exit 0
fi

if ! have_uv; then
  echo "uv is required for pinned live reproducibility against uv.lock." >&2
  echo "Install uv, then run: uv sync --frozen" >&2
  exit 2
fi

if [[ "$MODE" != "live" ]]; then
  echo "Invalid --mode '$MODE' (expected 'offline' or 'live')." >&2
  exit 2
fi
if [[ -z "$MODEL" ]]; then
  echo "--model is required in --mode live." >&2
  exit 2
fi
if [[ "$CONFIRM" != "1" && "$DRY_RUN" != "1" ]]; then
  echo "Refusing live paid inference without --confirm (or pass --dry-run / --offline)." >&2
  exit 2
fi
if [[ "$DRY_RUN" != "1" ]]; then
  if [[ -z "${OPENROUTER_API_KEY:-}" || -z "${TYPESAFE_API_KEY:-}" ]]; then
    echo "Missing OPENROUTER_API_KEY or TYPESAFE_API_KEY in environment." >&2
    exit 2
  fi
fi

GIT_SHA="$(git rev-parse HEAD)"
GIT_SHORT="$(git rev-parse --short HEAD)"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -z "$PROFILE" ]]; then
  PROFILE="${MODEL##*/}"
fi
if [[ -z "$OUT_ROOT" ]]; then
  OUT_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}/semantic-risc/semantic_risc_repro/${GIT_SHORT}_${TS}/${PROFILE}"
fi

OOLONG_200_JSONL="${XDG_CACHE_HOME:-$HOME/.cache}/semantic-risc/oolong_synth/oolong_test_n200_5domains_8k_64k.jsonl"
OOLONG_131K_JSONL="${XDG_CACHE_HOME:-$HOME/.cache}/semantic-risc/oolong_synth/oolong_test_n40_131k.jsonl"
PAIRS_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/semantic-risc/oolong_pairs"
SWEBENCH_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/semantic-risc/swebench_lite"

if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$OUT_ROOT"
fi

ensure_oolong_inputs() {
  local need_repro=0
  local need_pairs=0
  if want_bench "oolong200" || want_bench "oolong131k"; then
    # Always verify the pinned roster/hash before spend; fetch or replace on mismatch.
    need_repro=1
  fi
  if want_bench "oolong_pairs"; then
    local cl
    for cl in 8192 16384 32768 65536; do
      if [[ ! -f "${PAIRS_DIR}/context-${cl}.txt" ]]; then
        need_pairs=1
        break
      fi
    done
  fi
  if [[ "$need_repro" == "0" && "$need_pairs" == "0" ]]; then
    return 0
  fi
  local fetch_args=(--extra hf-parquet python benchmarks/hf_oolong.py)
  if [[ "$need_repro" == "1" ]]; then
    fetch_args+=(--repro)
  fi
  if [[ "$need_pairs" == "1" ]]; then
    fetch_args+=(--pairs --context-lens 8192,16384,32768,65536)
  fi
  echo "Verifying OOLONG cache identity and fetching missing inputs from Hugging Face..."
  if [[ "$DRY_RUN" == "1" ]]; then
    run_cmd uv run --frozen "${fetch_args[@]}"
    return 0
  fi
  uv run --frozen "${fetch_args[@]}"
}

want_bench() {
  local target="$1"
  [[ ",${ONLY}," == *",${target},"* ]]
}

step_resume_flag() {
  local name="$1"
  if [[ "$RESUME" == "1" && -f "${OUT_ROOT}/${name}/manifest.json" ]]; then
    printf '%s' "--resume"
  fi
}

STEP_PIDS=()
STEP_NAMES=()

_exec_step() {
  local name="$1"
  shift
  local log_file="${OUT_ROOT}/${name}.log"
  local t0
  t0="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "[start ${t0}] [${PROFILE}] ${name} -> ${log_file}"
  if "$@" >"$log_file" 2>&1; then
    local t1
    t1="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "[done  ${t1}] [${PROFILE}] ${name} (ok)"
    printf '{"benchmark":"%s","status":"ok","started_utc":"%s","finished_utc":"%s","out_dir":"%s"}\n' \
      "$name" "$t0" "$t1" "${OUT_ROOT}/${name}" >> "${OUT_ROOT}/steps.jsonl"
  else
    local rc=$?
    local t1
    t1="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "[fail  ${t1}] [${PROFILE}] ${name} (exit=${rc}; see ${log_file})" >&2
    printf '{"benchmark":"%s","status":"failed","exit_code":%d,"started_utc":"%s","finished_utc":"%s","out_dir":"%s"}\n' \
      "$name" "$rc" "$t0" "$t1" "${OUT_ROOT}/${name}" >> "${OUT_ROOT}/steps.jsonl"
    return "$rc"
  fi
}

run_step() {
  local name="$1"
  shift
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "=== [${PROFILE}] ${name} (parallel=${PARALLEL}) ==="
    run_cmd "$@"
    return 0
  fi
  if [[ "$PARALLEL" == "1" ]]; then
    _exec_step "$name" "$@" &
    STEP_PIDS+=("$!")
    STEP_NAMES+=("$name")
  else
    _exec_step "$name" "$@"
  fi
}

echo "Reproducing semantic-RISC | git=${GIT_SHORT} | model=${MODEL} | profile=${PROFILE} | parallel=${PARALLEL}"
echo "Output root: ${OUT_ROOT}"
echo "Benchmarks:  ${ONLY}"

ensure_oolong_inputs

if want_bench "oolong200"; then
  rflag="$(step_resume_flag oolong200_direct_jev)"
  run_step "oolong200_direct_jev" \
    uv run --frozen python benchmarks/eval_oolong.py \
      --input-jsonl "$OOLONG_200_JSONL" \
      --arms direct-llm,semrisc-jev \
      --model "$MODEL" --backend jev \
      --workers "$WORKERS_AGENT" --leaf-workers "$LEAF_WORKERS" \
      --max-tokens 16384 --max-cost "$MAX_COST_OOLONG200" \
      --out-dir "${OUT_ROOT}/oolong200_direct_jev" ${rflag:+"$rflag"} --confirm
  rflag="$(step_resume_flag oolong200_decomposed)"
  run_step "oolong200_decomposed" \
    uv run --frozen python benchmarks/eval_oolong.py \
      --input-jsonl "$OOLONG_200_JSONL" \
      --arms decomposed-llm \
      --model "$MODEL" --backend mock \
      --workers "$WORKERS_OOLONG" --leaf-workers "$LEAF_WORKERS" \
      --max-tokens 16384 --max-cost "$MAX_COST_OOLONG200" \
      --out-dir "${OUT_ROOT}/oolong200_decomposed" ${rflag:+"$rflag"} --confirm
fi

if want_bench "oolong131k"; then
  rflag="$(step_resume_flag oolong131k_direct_jev)"
  run_step "oolong131k_direct_jev" \
    uv run --frozen python benchmarks/eval_oolong.py \
      --input-jsonl "$OOLONG_131K_JSONL" \
      --arms direct-llm,semrisc-jev \
      --model "$MODEL" --backend jev \
      --workers "$WORKERS_AGENT" --leaf-workers "$LEAF_WORKERS" \
      --max-tokens 16384 --max-cost "$MAX_COST_OOLONG131K" \
      --out-dir "${OUT_ROOT}/oolong131k_direct_jev" ${rflag:+"$rflag"} --confirm
  rflag="$(step_resume_flag oolong131k_decomposed)"
  run_step "oolong131k_decomposed" \
    uv run --frozen python benchmarks/eval_oolong.py \
      --input-jsonl "$OOLONG_131K_JSONL" \
      --arms decomposed-llm \
      --model "$MODEL" --backend mock \
      --workers "$WORKERS_OOLONG" --leaf-workers "$LEAF_WORKERS" \
      --max-tokens 16384 --max-cost "$MAX_COST_OOLONG131K" \
      --out-dir "${OUT_ROOT}/oolong131k_decomposed" ${rflag:+"$rflag"} --confirm
fi

if want_bench "oolong_pairs"; then
  run_step "oolong_pairs" \
    uv run --frozen python benchmarks/eval_oolong_pairs.py \
      --context-lens 8192,16384,32768,65536 \
      --arms direct-llm,decomposed-llm,semrisc-jev \
      --model "$MODEL" --backend jev \
      --pairs-dir "$PAIRS_DIR" \
      --workers 8 --leaf-workers "$LEAF_WORKERS" \
      --max-tokens 16384 \
      --out-dir "${OUT_ROOT}/oolong_pairs" --confirm
fi

if want_bench "swebench_lite"; then
  rflag="$(step_resume_flag swebench_lite)"
  run_step "swebench_lite" \
    uv run --frozen python benchmarks/eval_swebench_localize.py \
      --dataset princeton-nlp/SWE-bench_Lite --n 300 \
      --arms plain-tools,semrisc-mmu \
      --model "$MODEL" --backend jev \
      --max-turns 15 --max-tokens 16384 \
      --cache-dir "$SWEBENCH_CACHE" \
      --workers "$WORKERS_AGENT" --max-cost "$MAX_COST_SWEBENCH" \
      --out-dir "${OUT_ROOT}/swebench_lite" ${rflag:+"$rflag"} --confirm
fi

if want_bench "aalcr"; then
  rflag="$(step_resume_flag aalcr)"
  run_step "aalcr" \
    uv run --frozen python benchmarks/eval_aalcr.py \
      --n 100 --arms direct-llm,semrisc-mmu \
      --model "$MODEL" --backend jev \
      --max-turns 12 --max-tokens 16384 \
      --workers "$WORKERS_AGENT" \
      --out-dir "${OUT_ROOT}/aalcr" ${rflag:+"$rflag"} --confirm
fi

if want_bench "hard51"; then
  rflag="$(step_resume_flag hard51)"
  run_step "hard51" \
    uv run --frozen python benchmarks/eval_swebench_localize.py \
      --dataset ScaleAI/SWE-bench_Pro --hard-only --n 51 \
      --arms plain-tools,semrisc-mmu \
      --model "$MODEL" --backend jev \
      --max-turns 15 --max-tokens 16384 \
      --cache-dir "$SWEBENCH_CACHE" \
      --workers "$WORKERS_AGENT" --max-cost "$MAX_COST_HARD51" \
      --out-dir "${OUT_ROOT}/hard51" ${rflag:+"$rflag"} --confirm
fi

FAILURES=0
if [[ "$DRY_RUN" != "1" && "$PARALLEL" == "1" && ${#STEP_PIDS[@]} -gt 0 ]]; then
  echo "Waiting on ${#STEP_PIDS[@]} parallel benchmark jobs..."
  for i in "${!STEP_PIDS[@]}"; do
    if ! wait "${STEP_PIDS[$i]}"; then
      echo "Step failed: ${STEP_NAMES[$i]}" >&2
      FAILURES=$((FAILURES + 1))
    fi
  done
fi

if [[ "$DRY_RUN" != "1" ]]; then
  uv run --frozen python - "$OUT_ROOT" "$GIT_SHA" "$MODEL" "$PROFILE" <<'PY'
import json, sys
from pathlib import Path

out_root = Path(sys.argv[1])
manifest = {
    "git_commit": sys.argv[2],
    "model": sys.argv[3],
    "profile": sys.argv[4],
    "summaries": {},
}
pricing_fields = (
    "pricing_source", "pricing_fetched_utc", "resolved_endpoint", "returned_endpoints",
    "discount", "promo_prompt_usd_per_mtok", "promo_completion_usd_per_mtok",
    "regular_prompt_usd_per_mtok", "regular_completion_usd_per_mtok",
    "billed_cost_usd", "regular_list_cost_usd", "pricing_note",
    "jev_pricing_usd_per_mtok", "jev_pricing_source", "pricing_unavailable_reason",
)
manifest["pricing"] = {}
for name in ("oolong200_direct_jev", "oolong200_decomposed", "oolong131k_direct_jev", "oolong131k_decomposed", "oolong_pairs", "swebench_lite", "aalcr", "hard51"):
    sp = out_root / name / "summary.json"
    if sp.is_file():
        summary = json.loads(sp.read_text(encoding="utf-8"))
        manifest["summaries"][name] = summary
        manifest["pricing"][name] = {key: summary.get(key) for key in pricing_fields}
(out_root / "repro_summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"\nWrote consolidated summary: {out_root / 'repro_summary.json'}")
PY
  if [[ "$FAILURES" -gt 0 ]]; then
    echo "${FAILURES} benchmark step(s) failed." >&2
    exit 1
  fi
fi
