"""Version-locked OOLONG long-context semantic aggregation benchmark (`oolongbench/oolong-synth`).

Directly commensurable with:
- Bertsch et al., "Oolong: Evaluating Long Context Reasoning and Aggregation Capabilities" (arXiv:2511.02817)
- Roy et al., "The Y-Combinator for LLMs: Solving Long-Context Rot with λ-Calculus" (arXiv:2603.20105)
- Zhang et al., "Recursive Language Models" (arXiv:2512.24601)

Compares three arms holding the outer model strictly identical (e.g. `prime-intellect/intellect-4` or `mistralai/mistral-5-nano`):
  1. `direct-llm`: Outer LLM reads the full 8K–131K token document directly (`P1: Direct` in λ-RLM).
  2. `decomposed-llm`: Identical Ring-0 line parser, `batch_size=30` chunking, symmetric per-batch cache,
     and Tier-0 Python aggregation (`SPLIT -> MAP -> REDUCE`), using the *same outer LLM* as the MAP leaf
     classifier. Isolates pure System-One Semantic-GPU gains from decomposition!
  3. `semrisc-jev`: Identical Ring-0 pipeline, swapping only the MAP leaf classifier to batched System-One
     `jev-1.16.0` `ChoiceQuestion` (`$0.042/M` input, `$0` output, parallelized).

Official OOLONG scoring:
  - `ANSWER_TYPE.NUMERIC`: `0.75 ** abs(pred - gold)`
  - Categorical (`LABEL`, `COMPARISON`, `USER`, `DATE`, `MONTH_YEAR`): exact normalized match.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEMRISC_ROOT = Path(__file__).resolve().parents[1]
if str(SEMRISC_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(SEMRISC_ROOT / "src"))
if str(SEMRISC_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(SEMRISC_ROOT / "benchmarks"))

from hf_oolong import (
    DATASET_ID,
    DEFAULT_OOLONG_CACHE_DIR,
    N200_JSONL_NAME,
    N40_JSONL_NAME,
    ensure_known_oolong_input,
    fetch_bucket_rows,
    verify_known_oolong_input,
)
from run_receipts import canonical_digest, checked_completed, lock_run, runner_digest

from semantic_risc.backends import (
    Evaluator,
    JevHttpBackend,
    MockSystemOneBackend,
)
from semantic_risc.models import ChoiceQuestion, SystemOneRequest
from semantic_risc.ram import RamStore
from semantic_risc.pricing import OpenRouterCallTracker, record_benchmark_pricing
from semantic_risc.rlm import (
    DEFAULT_PAID_RLM_MODEL,
    JEV_INPUT_USD_PER_MTOK,
    _extract_usage_metrics,
    _make_openrouter_chat_fn,
)

DATASET_SPLIT = "validation"
DEFAULT_CACHE_DIR = DEFAULT_OOLONG_CACHE_DIR

# Generic header-based schema extraction (ZERO hardcoded test-domain dictionaries!).
# Validation-split defaults kept only as optional fallback if a synthetic prompt omits a header.
_QUOTED_LABEL_RE = re.compile(r"'([^']+?)(?:[.,])?'")
_BINARY_LABEL_RE = re.compile(
    r"classified as (?:either )?'?([A-Za-z0-9 &/\-]+?)'?\s+or\s+'?([A-Za-z0-9 &/\-]+?)(?:[.;,]|$)",
    re.IGNORECASE,
)


def extract_doc_header(context_text: str) -> str:
    """Extract the verbatim task description header preceding the first `Date:` record."""
    lines = []
    for ln in context_text.splitlines():
        if _LINE_RE.match(ln.strip()):
            break
        if ln.strip().startswith("You will be asked to answer questions"):
            break
        if ln.strip():
            lines.append(ln.strip())
    return " ".join(lines)


def extract_labels_from_text(context_text: str, question: str, dataset: str) -> dict[str, str]:
    """Generically extract candidate classification labels from the document header (zero domain hardcoding)."""
    header = extract_doc_header(context_text)
    labels: list[str] = []
    # 1) Explicit quoted list after `categories:` / `relationships:` / `labels:`
    m_colon = re.search(r"(?:categories|relationships|labels|classes)\s*:\s*(.+?)(?:\.|\n|$)", header, re.IGNORECASE)
    if m_colon:
        labels = [lbl.strip(" .") for lbl in _QUOTED_LABEL_RE.findall(m_colon.group(1)) if lbl.strip(" .")]
    # 2) Binary `classified as (either) A or B`
    if not labels:
        m_bin = _BINARY_LABEL_RE.search(header)
        if m_bin:
            labels = [m_bin.group(1).strip(" .'\""), m_bin.group(2).strip(" .'\"")]
    # 3) Fallback: `one of the labels: a, b, c.` in the question text itself
    if not labels:
        m_q = re.search(r"one of the labels:\s*([^\.\n]+)", question, re.IGNORECASE)
        if m_q:
            labels = [p.strip().strip("'\"") for p in m_q.group(1).split(",") if p.strip()]
    # Normalize deduplicated labels
    deduped: list[str] = []
    seen_low: set[str] = set()
    for lbl in labels:
        if lbl.lower() not in seen_low:
            seen_low.add(lbl.lower())
            deduped.append(lbl)
    if not deduped:
        deduped = ["positive", "negative"]
    return {
        lbl: f"According to `task_header`, the item belongs to category '{lbl}'."
        for lbl in deduped
    }

_LINE_RE = re.compile(r"^Date:\s*(?P<date>[^|]+?)\s*\|\|\s*User:\s*(?P<user>[^|]+?)\s*\|\|\s*Instance:\s*(?P<text>.+)$")


def parse_gold_answer(raw: str) -> str:
    s = str(raw or "").strip()
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list) and parsed:
            return str(parsed[0]).strip()
    except (ValueError, SyntaxError):
        pass
    return s.strip("[]'\" ")


def parse_predicted_answer(text: str, answer_type: str, labels: list[str] | None = None) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    # Prefer explicit `Label: ...` or `Answer: ...` line (strip markdown bold/bullets first!)
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    candidate = raw
    for ln in reversed(lines):
        cleaned_ln = ln.lstrip("-*•# ").strip("*_` ")
        m = re.match(r"^(?:Label|Answer|User|Date|Month|Count|Result)\s*:\s*(.+)$", cleaned_ln, re.IGNORECASE)
        if m:
            candidate = m.group(1).strip().strip("`'\"*.")
            break
    else:
        candidate = lines[-1].strip("`'\"*.")

    low = candidate.lower()
    if answer_type == "ANSWER_TYPE.COMPARISON":
        for phrase in ("more common than", "less common than", "same frequency as"):
            if phrase in low:
                return phrase
        return low
    if answer_type == "ANSWER_TYPE.NUMERIC":
        nums = re.findall(r"-?\d+", candidate)
        if nums:
            return nums[-1]
        nums_all = re.findall(r"-?\d+", raw)
        return nums_all[-1] if nums_all else ""
    if answer_type == "ANSWER_TYPE.USER":
        nums = re.findall(r"\b\d{3,8}\b", candidate)
        return nums[-1] if nums else candidate
    if answer_type == "ANSWER_TYPE.LABEL" and labels:
        for lbl in sorted(labels, key=len, reverse=True):
            if lbl.lower() in low:
                return lbl.lower()
    return low


def score_oolong(pred: str, gold: str, answer_type: str) -> float:
    """Official OOLONG scoring metric (Bertsch et al. 2025 / λ-RLM 2026)."""
    if not pred:
        return 0.0
    if answer_type == "ANSWER_TYPE.NUMERIC":
        try:
            p_val = int(re.findall(r"-?\d+", pred)[-1])
            g_val = int(re.findall(r"-?\d+", gold)[-1])
            return round(0.75 ** abs(p_val - g_val), 6)
        except (IndexError, ValueError):
            return 0.0
    return 1.0 if pred.strip().lower() == gold.strip().lower() else 0.0


def extract_records(context_text: str) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for line in context_text.splitlines():
        m = _LINE_RE.match(line.strip())
        if m:
            records.append(
                {
                    "date": m.group("date").strip(),
                    "user": m.group("user").strip(),
                    "text": m.group("text").strip(),
                }
            )
    return records


def fetch_oolong_subset(
    cache_dir: Path,
    *,
    context_lens: tuple[int, ...] = (8192, 16384, 32768, 65536),
    datasets: tuple[str, ...] = ("trec_coarse", "spam"),
    per_bucket: int = 8,
) -> list[dict[str, Any]]:
    """Fetch & cache a balanced stratified OOLONG-synth subset across context lengths & datasets."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"oolong_{'_'.join(map(str, context_lens))}_{'_'.join(datasets)}_p{per_bucket}.jsonl"
    cache_file = cache_dir / key
    if cache_file.is_file() and cache_file.stat().st_size > 1000:
        return [json.loads(ln) for ln in cache_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Query HuggingFace /filter with quoted SQL column names. Paginate at the
    # datasets-server max page size, retry 429/503, and fall back to a /rows
    # scan when the split index is partial.
    selected: list[dict[str, Any]] = []
    for cl in context_lens:
        for ds in datasets:
            selected.extend(
                fetch_bucket_rows(
                    split=DATASET_SPLIT,
                    dataset=ds,
                    context_len=cl,
                    limit=per_bucket,
                )
            )
            time.sleep(0.5)

    cache_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n", encoding="utf-8")
    return selected


def _new_usage_acc() -> dict[str, Any]:
    return {
        "lock": threading.Lock(),
        "outer_prompt_tokens": 0,
        "outer_cached_tokens": 0,
        "outer_completion_tokens": 0,
        "outer_reasoning_tokens": 0,
        "outer_cost_usd": 0.0,
        "jev_input_tokens": 0,
        "jev_billed_input_tokens": 0,
        "jev_cost_usd_est": 0.0,
    }


def _record_outer_usage(
    usage_acc: dict[str, Any] | None,
    pt: int,
    cached: int,
    ct: int,
    rt: int,
    cost: float,
) -> None:
    if usage_acc is None:
        return
    with usage_acc["lock"]:
        usage_acc["outer_prompt_tokens"] += int(pt)
        usage_acc["outer_cached_tokens"] += int(cached)
        usage_acc["outer_completion_tokens"] += int(ct)
        usage_acc["outer_reasoning_tokens"] += int(rt)
        usage_acc["outer_cost_usd"] += float(cost)


def _record_jev_usage(usage_acc: dict[str, Any] | None, evaluator: Evaluator) -> None:
    if usage_acc is None:
        return
    with usage_acc["lock"]:
        usage_acc["jev_input_tokens"] = int(evaluator.total_input_tokens)
        usage_acc["jev_billed_input_tokens"] = int(evaluator.billed_input_tokens)
        usage_acc["jev_cost_usd_est"] = round(
            (evaluator.billed_input_tokens / 1_000_000.0) * JEV_INPUT_USD_PER_MTOK, 8
        )


def _parse_max_cost(raw: str) -> float | None:
    """Parse --max-cost: finite non-negative USD threshold, or literal 'unlimited'."""
    text = str(raw).strip()
    if text.lower() == "unlimited":
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid --max-cost {raw!r}: pass a finite non-negative USD number or 'unlimited'."
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError(
            f"Invalid --max-cost {raw!r}: must be a finite non-negative USD number or 'unlimited'."
        )
    return value


def run_direct_llm_arm(
    row: dict[str, Any],
    *,
    model: str,
    chat_fn: Any,
    usage_acc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Arm A: Direct full-context LLM (`P1: Direct` in λ-RLM)."""
    t0 = time.monotonic()
    ctx = str(row["context_window_text"])
    q = str(row["question"])
    messages = [
        {
            "role": "system",
            "content": "You are a precise data analyst. Follow the exact output format requested in the user's question.",
        },
        {"role": "user", "content": f"{ctx}\n\nQuestion: {q}"},
    ]
    resp = chat_fn(model, messages, [])
    usage = resp.get("usage") or {}
    pt, cached, ct, rt, cost = _extract_usage_metrics(usage)
    _record_outer_usage(usage_acc, pt, cached, ct, rt, cost)
    msg = ((resp.get("choices") or [{}])[0].get("message") or {})
    answer = str(msg.get("content") or "").strip()
    return {
        "raw_answer": answer,
        "outer_prompt_tokens": pt,
        "outer_cached_tokens": cached,
        "outer_completion_tokens": ct,
        "outer_reasoning_tokens": rt,
        "outer_cost_usd": round(cost, 8),
        "jev_input_tokens": 0,
        "jev_billed_input_tokens": 0,
        "jev_cost_usd_est": 0.0,
        "wall_ms": int((time.monotonic() - t0) * 1000),
    }


def _aggregate_and_synthesize(
    records: list[dict[str, str]],
    chosen_labels: list[str],
    labels: list[str],
    question: str,
    *,
    model: str,
    chat_fn: Any,
    usage_acc: dict[str, Any] | None = None,
) -> tuple[str, int, int, int, int, float]:
    """Deterministic Tier-0 Python aggregation + outer LLM final synthesis (100% shared across decomposed arms)."""
    label_counts: Counter[str] = Counter({lbl: 0 for lbl in labels})
    user_total: Counter[str] = Counter()
    per_user_labels: dict[str, Counter[str]] = {}
    date_by_label: dict[str, Counter[str]] = {lbl: Counter() for lbl in labels}
    month_year_by_label: dict[str, Counter[str]] = {lbl: Counter() for lbl in labels}

    for rec, chosen in zip(records, chosen_labels, strict=True):
        label_counts[chosen] += 1
        uid = rec["user"]
        user_total[uid] += 1
        per_user_labels.setdefault(uid, Counter())[chosen] += 1
        date_by_label.setdefault(chosen, Counter())[rec["date"]] += 1
        parts = rec["date"].split()
        my = f"{parts[0]} {parts[-1]}" if len(parts) >= 2 else rec["date"]
        month_year_by_label.setdefault(chosen, Counter())[my] += 1

    ranked_labels = label_counts.most_common()
    all_users_table = [
        {"user": uid, "total": tot, "labels": dict(per_user_labels[uid])}
        for uid, tot in user_total.most_common()
    ]
    summary_payload = {
        "total_records": len(records),
        "label_counts_sorted_desc": ranked_labels,
        "all_users_counts": all_users_table,
        "top_10_dates_per_label": {lbl: cnt.most_common(10) for lbl, cnt in date_by_label.items()},
        "all_month_years_per_label": {lbl: dict(cnt) for lbl, cnt in month_year_by_label.items()},
    }

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise data analyst. Answer the question using ONLY the verified "
                "Ring-0 aggregate counts below. Follow the exact output format requested."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Verified Ring-0 aggregate statistics across all {len(records)} records:\n"
                f"{json.dumps(summary_payload, indent=2)}\n\nQuestion: {question}"
            ),
        },
    ]
    resp = chat_fn(model, messages, [])
    usage = resp.get("usage") or {}
    pt, cached, ct, rt, cost = _extract_usage_metrics(usage)
    _record_outer_usage(usage_acc, pt, cached, ct, rt, cost)
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    answer = str(msg.get("content") or "").strip()
    return answer, pt, cached, ct, rt, cost


def _parse_llm_batch_labels(raw_text: str, n_items: int, labels: list[str]) -> tuple[list[str], int]:
    """Parse JSON mapping `{"i0": "label", ...}` from a generative LLM leaf call, returning (labels, fallbacks)."""
    text = str(raw_text or "").strip()
    # Extract outermost JSON object if wrapped in markdown fences
    m = re.search(r"\{.*\}", text, re.DOTALL)
    parsed: dict[str, Any] = {}
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = {}
    lower_map = {lbl.lower(): lbl for lbl in labels}
    out: list[str] = []
    fallbacks = 0
    for j in range(n_items):
        raw_val = parsed.get(f"i{j}") or parsed.get(str(j))
        matched = None
        if isinstance(raw_val, str):
            low = raw_val.strip().lower()
            if low in lower_map:
                matched = lower_map[low]
            else:
                for lbl in sorted(labels, key=len, reverse=True):
                    if lbl.lower() in low:
                        matched = lbl
                        break
        if matched is None:
            matched = labels[0]
            fallbacks += 1
        out.append(matched)
    return out, fallbacks


def run_decomposed_llm_arm(
    row: dict[str, Any],
    *,
    model: str,
    chat_fn: Any,
    llm_batch_cache: dict[str, list[str]],
    llm_cache_lock: threading.Lock,
    batch_size: int = 30,
    leaf_workers: int = 8,
    usage_acc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Arm B (`decomposed-llm`): Identical Ring-0 parser, batching, cache, and Python REDUCE — outer LLM MAP leaves."""
    t0 = time.monotonic()
    ctx_text = str(row["context_window_text"])
    q = str(row["question"])
    ds = str(row["dataset"])
    criteria = extract_labels_from_text(ctx_text, q, ds)
    labels = list(criteria.keys())

    store = RamStore()
    art = store.put(f"oolong/{row['context_window_id']}.txt", ctx_text)
    full_doc = store.get(art.id)
    doc_header = extract_doc_header(full_doc)
    records = extract_records(full_doc)

    batches = [records[i : i + batch_size] for i in range(0, len(records), batch_size)]

    def _classify_batch(b_idx: int, batch: list[dict[str, str]]) -> dict[str, Any]:
        items_state = {f"i{j}": rec["text"] for j, rec in enumerate(batch)}
        cache_key = hashlib.sha256(
            json.dumps(
                {"model": model, "header": doc_header, "labels": labels, "items": items_state},
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        with llm_cache_lock:
            cached_labels = llm_batch_cache.get(cache_key)
        if cached_labels is not None:
            return {
                "labels": list(cached_labels),
                "pt": 0,
                "cached": 0,
                "ct": 0,
                "rt": 0,
                "cost": 0.0,
                "cache_hit": True,
                "fallbacks": 0,
            }

        sys_prompt = (
            "You are a precise batch text classifier. Classify every item in `items` into EXACTLY ONE "
            f"of these allowed labels: {json.dumps(labels)}. "
            'Return ONLY a valid JSON object mapping each key ("i0", "i1", ...) to its exact label string, '
            "with no prose or explanation."
        )
        user_prompt = json.dumps({"task_header": doc_header, "items": items_state}, ensure_ascii=False)
        resp = chat_fn(
            model,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            [],
        )
        usage = resp.get("usage") or {}
        pt, cached, ct, rt, cost = _extract_usage_metrics(usage)
        _record_outer_usage(usage_acc, pt, cached, ct, rt, cost)
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        parsed_labels, fallbacks = _parse_llm_batch_labels(str(msg.get("content") or ""), len(batch), labels)
        # Preserve cold fallback diagnostics; do not mark guessed labels as clean hits.
        if fallbacks == 0:
            with llm_cache_lock:
                llm_batch_cache[cache_key] = list(parsed_labels)
        return {
            "labels": parsed_labels,
            "pt": pt,
            "cached": cached,
            "ct": ct,
            "rt": rt,
            "cost": cost,
            "cache_hit": False,
            "fallbacks": fallbacks,
        }

    if len(batches) > 1 and leaf_workers > 1:
        with ThreadPoolExecutor(max_workers=min(leaf_workers, len(batches))) as pool:
            batch_results = list(pool.map(lambda pair: _classify_batch(*pair), enumerate(batches)))
    else:
        batch_results = [_classify_batch(i, b) for i, b in enumerate(batches)]

    chosen_all: list[str] = []
    leaf_pt = leaf_cached = leaf_ct = leaf_rt = 0
    leaf_cost = 0.0
    leaf_hits = leaf_misses = leaf_fallbacks = 0
    for br in batch_results:
        chosen_all.extend(br["labels"])
        leaf_pt += br["pt"]
        leaf_cached += br["cached"]
        leaf_ct += br["ct"]
        leaf_rt += br["rt"]
        leaf_cost += br["cost"]
        leaf_fallbacks += br["fallbacks"]
        if br["cache_hit"]:
            leaf_hits += 1
        else:
            leaf_misses += 1

    answer, syn_pt, syn_cached, syn_ct, syn_rt, syn_cost = _aggregate_and_synthesize(
        records, chosen_all, labels, q, model=model, chat_fn=chat_fn, usage_acc=usage_acc
    )
    return {
        "raw_answer": answer,
        "outer_prompt_tokens": leaf_pt + syn_pt,
        "outer_cached_tokens": leaf_cached + syn_cached,
        "outer_completion_tokens": leaf_ct + syn_ct,
        "outer_reasoning_tokens": leaf_rt + syn_rt,
        "outer_cost_usd": round(leaf_cost + syn_cost, 8),
        "leaf_llm_cache_hits": leaf_hits,
        "leaf_llm_cache_misses": leaf_misses,
        "leaf_parse_fallbacks": leaf_fallbacks,
        "jev_input_tokens": 0,
        "jev_billed_input_tokens": 0,
        "jev_cost_usd_est": 0.0,
        "wall_ms": int((time.monotonic() - t0) * 1000),
    }


def run_semrisc_jev_arm(
    row: dict[str, Any],
    *,
    model: str,
    backend_name: str,
    chat_fn: Any,
    batch_size: int = 30,
    jev_workers: int = 8,
    usage_acc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Arm C (`semrisc-jev`): Ring-0 chunking -> parallel batched jev-1.16.0 ChoiceQuestion -> Tier-0 Python aggregation."""
    t0 = time.monotonic()
    ctx_text = str(row["context_window_text"])
    q = str(row["question"])
    ds = str(row["dataset"])
    criteria = extract_labels_from_text(ctx_text, q, ds)
    labels = list(criteria.keys())

    # Ring-0 RamStore holds the full document; outer LLM NEVER sees raw long context!
    store = RamStore()
    art = store.put(f"oolong/{row['context_window_id']}.txt", ctx_text)
    full_doc = store.get(art.id)
    doc_header = extract_doc_header(full_doc)
    records = extract_records(full_doc)

    backend = MockSystemOneBackend() if backend_name == "mock" else JevHttpBackend()
    evaluator = Evaluator(backend)

    # Build batched System-One ChoiceQuestions (one shared state per batch, N items classified in parallel!)
    batches = [records[i : i + batch_size] for i in range(0, len(records), batch_size)]
    requests: list[SystemOneRequest] = []
    for b_idx, batch in enumerate(batches):
        items_state = {f"i{j}": rec["text"] for j, rec in enumerate(batch)}
        questions = {
            f"i{j}": ChoiceQuestion(
                instructions={
                    "task": f"Classify `items.i{j}` into exactly one category according to `task_header`.",
                    "item_id": f"i{j}",
                },
                criteria=criteria,
            )
            for j in range(len(batch))
        }
        requests.append(
            SystemOneRequest(
                state={"task_header": doc_header, "batch": b_idx, "items": items_state},
                questions=questions,
            )
        )

    try:
        if len(requests) > 1 and jev_workers > 1:
            with ThreadPoolExecutor(max_workers=min(jev_workers, len(requests))) as pool:
                evaluations = list(pool.map(evaluator.evaluate, requests))
        else:
            evaluations = [evaluator.evaluate(r) for r in requests]
    finally:
        _record_jev_usage(usage_acc, evaluator)

    chosen_all: list[str] = []
    for batch, ev in zip(batches, evaluations, strict=True):
        for j in range(len(batch)):
            ans = ev.response.answers[f"i{j}"]
            chosen_all.append(str(getattr(ans, "choice", labels[0])))

    answer, pt, cached, ct, rt, cost = _aggregate_and_synthesize(
        records, chosen_all, labels, q, model=model, chat_fn=chat_fn, usage_acc=usage_acc
    )
    jev_cost = round((evaluator.billed_input_tokens / 1_000_000.0) * JEV_INPUT_USD_PER_MTOK, 8)
    return {
        "raw_answer": answer,
        "outer_prompt_tokens": pt,
        "outer_cached_tokens": cached,
        "outer_completion_tokens": ct,
        "outer_reasoning_tokens": rt,
        "outer_cost_usd": round(cost, 8),
        "jev_input_tokens": int(evaluator.total_input_tokens),
        "jev_billed_input_tokens": int(evaluator.billed_input_tokens),
        "jev_cost_usd_est": jev_cost,
        "wall_ms": int((time.monotonic() - t0) * 1000),
    }


def run_offline_smoke() -> int:
    sample = {
        "id": 1,
        "context_window_id": 999,
        "dataset": "spam",
        "context_len": 1024,
        "task": "TASK_TYPE.MOST_FREQ",
        "answer_type": "ANSWER_TYPE.LABEL",
        "question": "Which label is most common? Give 'Label: answer' where answer is one of the labels: ham, spam.",
        "answer": "['ham']",
        "context_window_text": (
            "Date: Jan 01, 2024 || User: 101 || Instance: Hey see you at lunch!\n"
            "Date: Jan 02, 2024 || User: 102 || Instance: Can we call at 3pm?\n"
            "Date: Jan 03, 2024 || User: 103 || Instance: FREE PRIZE WIN £1000 TXT NOW\n"
        ),
    }

    def fake_chat(model, messages, tools):
        sys_txt = messages[0]["content"]
        if "batch text classifier" in sys_txt:
            return {
                "model": model,
                "usage": {"prompt_tokens": 120, "completion_tokens": 25, "cost": 0.00002},
                "choices": [{"message": {"content": '{"i0": "ham", "i1": "ham", "i2": "spam"}'}}],
            }
        return {
            "model": model,
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.00001},
            "choices": [{"message": {"content": "Label: ham"}}],
        }

    llm_cache: dict[str, list[str]] = {}
    llm_lock = threading.Lock()
    r1 = run_direct_llm_arm(sample, model="mock/m", chat_fn=fake_chat)
    r_dec = run_decomposed_llm_arm(
        sample, model="mock/m", chat_fn=fake_chat, llm_batch_cache=llm_cache, llm_cache_lock=llm_lock
    )
    r_dec_warm = run_decomposed_llm_arm(
        sample, model="mock/m", chat_fn=fake_chat, llm_batch_cache=llm_cache, llm_cache_lock=llm_lock
    )
    r2 = run_semrisc_jev_arm(sample, model="mock/m", backend_name="mock", chat_fn=fake_chat)
    r2_warm = run_semrisc_jev_arm(sample, model="mock/m", backend_name="mock", chat_fn=fake_chat)
    assert score_oolong(parse_predicted_answer(r1["raw_answer"], "ANSWER_TYPE.LABEL", ["ham", "spam"]), "ham", "ANSWER_TYPE.LABEL") == 1.0
    assert r_dec["leaf_llm_cache_misses"] == 1 and r_dec["leaf_parse_fallbacks"] == 0
    assert r_dec_warm["leaf_llm_cache_hits"] == 1 and r_dec_warm["outer_prompt_tokens"] == 100
    assert r2["jev_input_tokens"] > 0
    assert r2["jev_billed_input_tokens"] == 0
    assert r2["jev_cost_usd_est"] == 0.0
    assert r2_warm["jev_input_tokens"] == r2["jev_input_tokens"]
    assert r2_warm["jev_billed_input_tokens"] == 0
    assert r2_warm["jev_cost_usd_est"] == 0.0
    assert score_oolong("12", "10", "ANSWER_TYPE.NUMERIC") == pytest_approx(0.75**2)
    print(
        "OOLONG OFFLINE SMOKE OK:",
        {
            "cold_jev_tok": r2["jev_input_tokens"],
            "warm_jev_tok": r2_warm["jev_input_tokens"],
            "decomposed_llm_cold_pt": r_dec["outer_prompt_tokens"],
            "decomposed_llm_warm_pt": r_dec_warm["outer_prompt_tokens"],
        },
    )
    return 0


def _git_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(SEMRISC_ROOT), text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=str(SEMRISC_ROOT), text=True
            ).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"git_commit": "unknown", "git_dirty": True}


def pytest_approx(val: float) -> float:
    return round(val, 6)


def main(argv: list[str] | None = None) -> int:
    with ExitStack() as stack:
        return _main(argv, stack)


def _main(argv: list[str] | None, stack: ExitStack) -> int:
    ap = argparse.ArgumentParser(description="Version-locked OOLONG benchmark: Direct LLM vs semantic-RISC Jev.")
    ap.add_argument(
        "--arms",
        default="direct-llm,decomposed-llm,semrisc-jev",
        help="Comma-separated arms to run (subset of direct-llm,decomposed-llm,semrisc-jev)",
    )
    ap.add_argument("--batch-size", type=int, default=30, help="Records per MAP batch (symmetric across decomposed arms)")
    ap.add_argument("--leaf-workers", type=int, default=8, help="Max concurrent MAP batches per instance")
    ap.add_argument("--resume", action="store_true", help="Skip (id, arm) rows already completed with error=None in out-dir")
    ap.add_argument("--input-jsonl", default=None, help="Optional pre-cached JSONL dataset path (e.g. untouched test split)")
    ap.add_argument("--max-tokens", type=int, default=16384, help="Per-call max_tokens (symmetric across arms)")
    ap.add_argument("--context-lens", default="8192,16384,32768,65536", help="Comma-separated context lengths")
    ap.add_argument("--datasets", default="trec_coarse,spam", help="Comma-separated OOLONG-synth datasets")
    ap.add_argument("--per-bucket", type=int, default=8, help="Instances per (dataset, context_len) bucket")
    ap.add_argument("--model", default=DEFAULT_PAID_RLM_MODEL)
    ap.add_argument("--backend", choices=["mock", "jev"], default="jev")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument(
        "--max-cost",
        type=_parse_max_cost,
        default=5.0,
        help=(
            "Soft admission stop on settled estimated USD spend (finite >= 0, or 'unlimited'). "
            "Does not enforce a hard cap across in-flight requests or parallel workers; "
            "hard limits require external provider caps or upfront reservation."
        ),
    )
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--offline-smoke", action="store_true")
    ns = ap.parse_args(argv)

    if ns.offline_smoke:
        return run_offline_smoke()
    if ns.backend == "jev" and not ns.confirm:
        raise SystemExit("Refusing live API spend without --confirm.")

    max_cost_usd: float | None = ns.max_cost
    if max_cost_usd is not None and (not math.isfinite(max_cost_usd) or max_cost_usd < 0.0):
        raise SystemExit("Invalid --max-cost: must be a finite non-negative USD number or 'unlimited'.")
    budget_mode = "unlimited" if max_cost_usd is None else "soft_admission_stop"

    ctx_lens = tuple(int(x.strip()) for x in ns.context_lens.split(",") if x.strip())
    datasets = tuple(x.strip() for x in ns.datasets.split(",") if x.strip())
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(ns.out_dir).resolve() if ns.out_dir else (DEFAULT_CACHE_DIR / "runs" / f"oolong_{ts}")
    lock_run(stack, out_dir, resume=ns.resume)
    results_path = out_dir / "results.jsonl"

    valid_arms = ("direct-llm", "decomposed-llm", "semrisc-jev")
    selected_arms = tuple(a.strip() for a in ns.arms.split(",") if a.strip())
    if len(set(selected_arms)) != len(selected_arms):
        raise SystemExit("Refusing duplicate benchmark arms.")
    if not selected_arms:
        raise SystemExit("At least one benchmark arm is required.")
    for a in selected_arms:
        if a not in valid_arms:
            raise SystemExit(f"Invalid arm {a!r}; expected subset of {valid_arms}")

    if ns.input_jsonl:
        in_path = Path(ns.input_jsonl).expanduser().resolve()
        if in_path.name in {N200_JSONL_NAME, N40_JSONL_NAME} or not in_path.is_file():
            ensure_known_oolong_input(in_path)
        if not in_path.is_file():
            raise SystemExit(
                f"Missing OOLONG input JSONL {in_path}. "
                "Fetch held-out test files with: uv run --frozen --extra hf-parquet python benchmarks/hf_oolong.py --repro"
            )
        try:
            verify_known_oolong_input(in_path)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        raw_bytes = in_path.read_bytes()
        input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        input_sha256_kind = "raw_jsonl_bytes"
        rows_data = [
            json.loads(ln) for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()
        ]
    else:
        rows_data = fetch_oolong_subset(DEFAULT_CACHE_DIR, context_lens=ctx_lens, datasets=datasets, per_bucket=ns.per_bucket)
        input_sha256 = canonical_digest(rows_data)
        input_sha256_kind = "canonical_rows_json"
    ids = [r["id"] for r in rows_data]
    if len(set(ids)) != len(ids):
        raise SystemExit("Refusing duplicate instance IDs in the selected input.")
    print(f"Loaded {len(rows_data)} OOLONG instances | arms={selected_arms}", flush=True)

    # Write pinned reproducibility manifest.json (matching eval_swebench_localize.py hygiene)
    manifest = {
        "benchmark": "oolong-synth",
        "dataset_id": DATASET_ID,
        "input_jsonl": str(Path(ns.input_jsonl).resolve()) if ns.input_jsonl else None,
        "input_sha256": input_sha256,
        "input_sha256_kind": input_sha256_kind,
        "dataset_split": None if ns.input_jsonl else DATASET_SPLIT,
        "n": len(rows_data),
        "instance_ids": [r["id"] for r in rows_data],
        "arms": list(selected_arms),
        "model": ns.model,
        "backend": ns.backend,
        "batch_size": ns.batch_size,
        "max_tokens": ns.max_tokens,
        "workers": ns.workers,
        "leaf_workers": ns.leaf_workers,
        "max_cost_usd": max_cost_usd,
        "budget_mode": budget_mode,
        "jev_pricing_usd_per_mtok": JEV_INPUT_USD_PER_MTOK,
        "timestamp_utc": ts,
        **_git_info(),
    }
    manifest["run_identity"] = {
        "version": 1,
        "source_sha256": runner_digest(Path(__file__), SEMRISC_ROOT),
        "rows_sha256": canonical_digest(rows_data),
        **{key: manifest[key] for key in ("benchmark", "dataset_id", "dataset_split", "input_sha256",
            "input_sha256_kind", "instance_ids", "arms", "model", "backend", "batch_size", "max_tokens",
            "jev_pricing_usd_per_mtok")},
    }
    completed_by_key = checked_completed(
        out_dir, resume=ns.resume, manifest=manifest, id_field="id",
        expected={(i, arm) for i in ids for arm in selected_arms},
    )
    with (out_dir / "invocations.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "timestamp_utc": ts,
            "resume": ns.resume,
            "workers": ns.workers,
            "leaf_workers": ns.leaf_workers,
            "max_cost_usd": max_cost_usd,
            "budget_mode": budget_mode,
        }) + "\n")

    llm_batch_cache: dict[str, list[str]] = {}
    llm_cache_lock = threading.Lock()
    chat_fn = OpenRouterCallTracker(
        _make_openrouter_chat_fn(timeout_s=180.0, top_p=0.95, max_tokens=ns.max_tokens, max_retries=3)
    )
    lock = threading.Lock()

    usage_ledger_path = out_dir / "usage_ledger.jsonl"
    all_results: list[dict[str, Any]] = list(completed_by_key.values())
    if usage_ledger_path.is_file():
        prior_attempts = [
            json.loads(ln) for ln in usage_ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        spent_usd = sum(float(r.get("total_cost_usd_est") or 0.0) for r in prior_attempts)
    else:
        spent_usd = sum(float(r.get("total_cost_usd_est") or 0.0) for r in all_results)
        failed_path = out_dir / "failed_attempts.jsonl"
        if failed_path.is_file():
            for ln in failed_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    spent_usd += float(json.loads(ln).get("total_cost_usd_est") or 0.0)
    admission_refused = False
    admission_refused_count = 0
    total_jobs = len(rows_data) * len(selected_arms)

    def _run_pair(row: dict[str, Any]) -> None:
        nonlocal spent_usd, admission_refused, admission_refused_count
        gold = parse_gold_answer(str(row["answer"]))
        ans_type = str(row["answer_type"])
        labels = list(extract_labels_from_text(str(row["context_window_text"]), str(row["question"]), str(row["dataset"])).keys())
        for arm in selected_arms:
            if (row["id"], arm) in completed_by_key:
                continue
            with lock:
                if max_cost_usd is not None and spent_usd >= max_cost_usd:
                    admission_refused = True
                    admission_refused_count += 1
                    continue
            err = None
            usage_acc = _new_usage_acc()
            job_t0 = time.monotonic()
            try:
                if arm == "direct-llm":
                    res = run_direct_llm_arm(row, model=ns.model, chat_fn=chat_fn, usage_acc=usage_acc)
                elif arm == "decomposed-llm":
                    res = run_decomposed_llm_arm(
                        row,
                        model=ns.model,
                        chat_fn=chat_fn,
                        llm_batch_cache=llm_batch_cache,
                        llm_cache_lock=llm_cache_lock,
                        batch_size=ns.batch_size,
                        leaf_workers=ns.leaf_workers,
                        usage_acc=usage_acc,
                    )
                else:
                    res = run_semrisc_jev_arm(
                        row,
                        model=ns.model,
                        backend_name=ns.backend,
                        chat_fn=chat_fn,
                        batch_size=ns.batch_size,
                        jev_workers=ns.leaf_workers,
                        usage_acc=usage_acc,
                    )
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
                with usage_acc["lock"]:
                    res = {
                        "raw_answer": "",
                        "outer_prompt_tokens": int(usage_acc["outer_prompt_tokens"]),
                        "outer_cached_tokens": int(usage_acc["outer_cached_tokens"]),
                        "outer_completion_tokens": int(usage_acc["outer_completion_tokens"]),
                        "outer_reasoning_tokens": int(usage_acc["outer_reasoning_tokens"]),
                        "outer_cost_usd": round(float(usage_acc["outer_cost_usd"]), 8),
                        "jev_input_tokens": int(usage_acc["jev_input_tokens"]),
                        "jev_billed_input_tokens": int(usage_acc["jev_billed_input_tokens"]),
                        "jev_cost_usd_est": round(float(usage_acc["jev_cost_usd_est"]), 8),
                        "wall_ms": int((time.monotonic() - job_t0) * 1000),
                    }
            pred = parse_predicted_answer(res["raw_answer"], ans_type, labels)
            sc = score_oolong(pred, gold, ans_type)
            total_cost = float(res["outer_cost_usd"]) + float(res["jev_cost_usd_est"])
            rec = {
                "id": row["id"],
                "context_window_id": row["context_window_id"],
                "dataset": row["dataset"],
                "context_len": int(row["context_len"]),
                "task": row["task"],
                "answer_type": ans_type,
                "arm": arm,
                "gold": gold,
                "pred": pred,
                "score": sc,
                **res,
                "total_cost_usd_est": round(total_cost, 8),
                "error": err,
            }
            ledger_entry = {
                "timestamp_utc": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
                "invocation_timestamp_utc": ts,
                "id": row["id"],
                "arm": arm,
                "status": "completed" if err is None else "failed",
                "error": err,
                "outer_prompt_tokens": rec["outer_prompt_tokens"],
                "outer_cached_tokens": rec["outer_cached_tokens"],
                "outer_completion_tokens": rec["outer_completion_tokens"],
                "outer_reasoning_tokens": rec["outer_reasoning_tokens"],
                "outer_cost_usd": rec["outer_cost_usd"],
                "jev_input_tokens": rec["jev_input_tokens"],
                "jev_billed_input_tokens": rec["jev_billed_input_tokens"],
                "jev_cost_usd_est": rec["jev_cost_usd_est"],
                "total_cost_usd_est": rec["total_cost_usd_est"],
                "wall_ms": rec["wall_ms"],
            }
            with lock:
                spent_usd += total_cost
                all_results.append(rec)
                with results_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                with usage_ledger_path.open("a", encoding="utf-8") as lfh:
                    lfh.write(json.dumps(ledger_entry, ensure_ascii=False) + "\n")
                    lfh.flush()
                print(
                    f"[{len(all_results):3d}/{total_jobs}] {row['dataset']:11s} {int(row['context_len']):5d} "
                    f"[{arm:14s}] score={sc:.2f} pred={pred!r:20s} gold={gold!r:20s} "
                    f"outer_pt={rec['outer_prompt_tokens']:6d} jev_bill={rec['jev_billed_input_tokens']:6d} "
                    f"wall={rec['wall_ms']}ms" + (f" ERR={err}" if err else ""),
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=max(1, ns.workers)) as pool:
        futs = [pool.submit(_run_pair, r) for r in rows_data]
        for f in as_completed(futs):
            f.result()

    # Separate admission refusal, budget overshoot, key completion status, and paired/full-cohort status.
    budget_overshoot = bool(max_cost_usd is not None and spent_usd > max_cost_usd + 1e-12)
    overshoot_usd = round(max(0.0, spent_usd - max_cost_usd), 8) if max_cost_usd is not None else 0.0
    budget_exceeded = admission_refused or budget_overshoot
    final_rows_spend = sum(float(r.get("total_cost_usd_est") or 0.0) for r in all_results)

    expected_tasks = len(rows_data)
    completed_keys = sum(1 for r in all_results if r.get("error") is None)
    failed_keys = sum(1 for r in all_results if r.get("error") is not None)
    unattempted_keys = total_jobs - len(all_results)

    by_arm_status: dict[str, dict[str, int]] = {}
    completed_by_arm: dict[str, dict[Any, dict[str, Any]]] = {}
    attempted_by_arm: dict[str, dict[Any, dict[str, Any]]] = {}
    for arm in selected_arms:
        items = [r for r in all_results if r["arm"] == arm]
        ok_items = [r for r in items if r.get("error") is None]
        err_items = [r for r in items if r.get("error") is not None]
        by_arm_status[arm] = {
            "expected": expected_tasks,
            "attempted": len(items),
            "completed": len(ok_items),
            "failed": len(err_items),
            "unattempted": expected_tasks - len(items),
        }
        completed_by_arm[arm] = {r["id"]: r for r in ok_items}
        attempted_by_arm[arm] = {r["id"]: r for r in items}

    complete_paired_ids = [
        i for i in ids if all(i in completed_by_arm[arm] for arm in selected_arms)
    ]
    attempted_paired_ids = [
        i for i in ids if all(i in attempted_by_arm[arm] for arm in selected_arms)
    ]
    is_full_cohort_paired = len(complete_paired_ids) == expected_tasks

    paired_means: dict[str, float | None] = {}
    available_means: dict[str, float | None] = {}
    for arm in selected_arms:
        if complete_paired_ids:
            paired_means[arm] = round(
                sum(float(completed_by_arm[arm][i]["score"]) for i in complete_paired_ids)
                / len(complete_paired_ids),
                6,
            )
        else:
            paired_means[arm] = None
        items = list(attempted_by_arm[arm].values())
        available_means[arm] = (
            round(sum(float(r["score"]) for r in items) / len(items), 6) if items else None
        )

    full_cohort_delta_bounds: dict[str, dict[str, Any]] = {}
    if expected_tasks > 0 and len(selected_arms) >= 2:
        for idx_a, arm_a in enumerate(selected_arms):
            ok_a = completed_by_arm[arm_a]
            sum_a = sum(float(r["score"]) for r in ok_a.values())
            miss_a = expected_tasks - len(ok_a)
            for arm_b in selected_arms[idx_a + 1 :]:
                ok_b = completed_by_arm[arm_b]
                sum_b = sum(float(r["score"]) for r in ok_b.values())
                miss_b = expected_tasks - len(ok_b)
                # Assuming any unattempted or failed task's true score lies in [0, 1].
                min_delta = (sum_a - (sum_b + miss_b)) / expected_tasks
                max_delta = ((sum_a + miss_a) - sum_b) / expected_tasks
                pair_ids = [i for i in ids if i in ok_a and i in ok_b]
                paired_delta = (
                    round(
                        sum(float(ok_a[i]["score"]) - float(ok_b[i]["score"]) for i in pair_ids)
                        / len(pair_ids),
                        7,
                    )
                    if pair_ids
                    else None
                )
                avail_a = available_means[arm_a]
                avail_b = available_means[arm_b]
                avail_delta = (
                    round(avail_a - avail_b, 7)
                    if (avail_a is not None and avail_b is not None)
                    else None
                )
                full_cohort_delta_bounds[f"{arm_a}_minus_{arm_b}"] = {
                    "paired_n": len(pair_ids),
                    "expected_n": expected_tasks,
                    "paired_delta": paired_delta,
                    "available_delta": avail_delta,
                    "min_full_cohort_delta": round(min_delta, 7),
                    "max_full_cohort_delta": round(max_delta, 7),
                    "identified": (miss_a == 0 and miss_b == 0),
                }

    # Aggregate overall & per-context-length summary
    summary: dict[str, Any] = {
        "overall": {},
        "by_context_len": {},
        "budget": {
            "mode": budget_mode,
            "max_cost_usd": max_cost_usd,
            "settled_spend_usd_est": round(spent_usd, 8),
            "final_rows_spend_usd_est": round(final_rows_spend, 8),
            "admission_refused": admission_refused,
            "admission_refused_count": admission_refused_count,
            "budget_overshoot": budget_overshoot,
            "overshoot_usd_est": overshoot_usd,
            "budget_exceeded": budget_exceeded,
            "enforcement_note": (
                "Soft admission stop on settled estimates; in-flight calls and parallel workers can overshoot. "
                "Hard spend caps require external provider limits or upfront reservation."
            ),
        },
        "cohort": {
            "expected_tasks": expected_tasks,
            "expected_keys": total_jobs,
            "completed_keys": completed_keys,
            "failed_keys": failed_keys,
            "unattempted_keys": unattempted_keys,
            "complete": (completed_keys == total_jobs and failed_keys == 0 and unattempted_keys == 0),
            "by_arm": by_arm_status,
        },
        "paired": {
            "expected_tasks": expected_tasks,
            "complete_paired_tasks": len(complete_paired_ids),
            "attempted_paired_tasks": len(attempted_paired_ids),
            "is_full_cohort_paired": is_full_cohort_paired,
            "status": "complete" if is_full_cohort_paired else "incomplete_partial_comparison",
            "paired_means": paired_means,
            "available_means": available_means,
            "full_cohort_delta_bounds": full_cohort_delta_bounds,
        },
        "budget_exceeded": budget_exceeded,
        "admission_refused": admission_refused,
        "budget_overshoot": budget_overshoot,
        "spent_usd_est": round(spent_usd, 6),
    }
    for arm in selected_arms:
        items = [r for r in all_results if r["arm"] == arm]
        if not items:
            continue
        n = len(items)
        ok_items = [r for r in items if r.get("error") is None]
        summary["overall"][arm] = {
            "n": n,
            "expected": expected_tasks,
            "completed": len(ok_items),
            "failed": n - len(ok_items),
            "unattempted": expected_tasks - n,
            "mean_score": round(sum(r["score"] for r in items) / n, 4),
            "mean_outer_prompt_tokens": round(sum(r["outer_prompt_tokens"] for r in items) / n, 1),
            "total_outer_cost_usd": round(sum(r["outer_cost_usd"] for r in items), 6),
            "total_jev_billed_tokens": sum(r["jev_billed_input_tokens"] for r in items),
            "total_jev_cost_usd_est": round(sum(r["jev_cost_usd_est"] for r in items), 6),
            "total_cost_usd_est": round(sum(r["total_cost_usd_est"] for r in items), 6),
            "mean_wall_ms": round(sum(r["wall_ms"] for r in items) / n, 1),
            "errors": sum(1 for r in items if r["error"]),
        }
        for cl in sorted({r["context_len"] for r in items}):
            sub = [r for r in items if r["context_len"] == cl]
            summary["by_context_len"].setdefault(str(cl), {})[arm] = {
                "n": len(sub),
                "mean_score": round(sum(r["score"] for r in sub) / len(sub), 4),
                "mean_outer_prompt_tokens": round(sum(r["outer_prompt_tokens"] for r in sub) / len(sub), 1),
            }
    billed = round(sum(float(r.get("outer_cost_usd") or 0.0) for r in all_results), 8)
    record_benchmark_pricing(
        out_dir,
        summary,
        model=ns.model,
        backend=ns.backend,
        billed_cost_usd=billed,
        tracker=chat_fn,
        jev_usd_per_mtok=JEV_INPUT_USD_PER_MTOK,
        prompt_tokens=sum(int(r.get("outer_prompt_tokens") or 0) for r in all_results),
        completion_tokens=sum(int(r.get("outer_completion_tokens") or 0) for r in all_results),
        cached_tokens=sum(int(r.get("outer_cached_tokens") or 0) for r in all_results),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== OOLONG SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
