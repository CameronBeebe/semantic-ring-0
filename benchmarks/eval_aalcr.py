"""Version-locked AA-LCR (`ArtificialAnalysis/AA-LCR`) unstructured 100K-token multi-document benchmark.

Evaluates 100 real-world unstructured ~95K-token multi-document reasoning questions across 30
document sets (Company Documents, Government Consultations, Industry Reports, Legal, Marketing,
Academia, Survey Reports) — zero uniform line formatting, zero custom parsers.

Compares two arms holding the outer model strictly identical:
  1. `direct-llm`: All `.txt` documents in the set concatenated directly into the outer LLM prompt.
  2. `semrisc-mmu`: The *exact same general* Ring-0 Semantic MMU agent (`run_strict_mmu_agent`)
     used for code repositories, pointed at the document directory via
     `open_repo(doc_set_dir, include_extensions=(".txt",), include_tests=True)`.

Graded symmetrically using a local equality prompt (`CORRECT` / `INCORRECT`)
with a shared judge (default `openai/gpt-4.1-mini`). This is not the official AA-LCR v1.1 scoring rubric;
do not present these as official leaderboard scores.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEMRISC_ROOT = Path(__file__).resolve().parents[1]
if str(SEMRISC_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(SEMRISC_ROOT / "src"))

from run_receipts import canonical_digest, checked_completed, lock_run, runner_digest

from semantic_risc.pricing import OpenRouterCallTracker, record_benchmark_pricing
from semantic_risc.rlm import (
    DEFAULT_PAID_RLM_MODEL,
    JEV_INPUT_USD_PER_MTOK,
    _extract_usage_metrics,
    _make_openrouter_chat_fn,
    run_rlm_agent,
)

DATASET_ID = "ArtificialAnalysis/AA-LCR"
DEFAULT_CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "semantic-risc" / "aa_lcr"
DEFAULT_JUDGE_MODEL = "openai/gpt-4.1-mini"

# Local equality-judge prompt, symmetric across arms; not the official v1.1 rubric.
AA_LCR_JUDGE_PROMPT = """Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.
For the CANDIDATE ANSWER to be correct, it must be consistent with the OFFICIAL ANSWER.

The question, for reference only: {question}
The OFFICIAL ANSWER: {official_answer}
CANDIDATE ANSWER TO ASSESS: {candidate_answer}

Reply only with CORRECT or INCORRECT."""

MMU_DOC_TASK_PROMPT = """Answer the following question using ONLY the documents in this workspace.
Use your Ring-0 MMU tools (`list_handles`, `sem_glob`, `sem_rank`, `sem_slice`, `find_literal`, `read_range`) to locate the exact supporting passages before answering.
Provide a concise, direct, self-contained answer citing the exact figures/names/facts requested.

Question: {question}"""


def ensure_aalcr_data(cache_dir: Path) -> tuple[list[dict[str, str]], Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_p = cache_dir / "AA-LCR_Dataset.csv"
    zip_p = cache_dir / "AA-LCR_extracted-text.zip"
    ex_dir = cache_dir / "extracted_text"
    if not csv_p.is_file():
        urllib.request.urlretrieve(
            "https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/resolve/main/AA-LCR_Dataset.csv",
            csv_p,
        )
    if not zip_p.is_file():
        urllib.request.urlretrieve(
            "https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/resolve/main/extracted_text/AA-LCR_extracted-text.zip",
            zip_p,
        )
    if not ex_dir.is_dir():
        with zipfile.ZipFile(zip_p) as zf:
            zf.extractall(ex_dir)
    with csv_p.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows, ex_dir / "lcr"


def load_doc_set_text(doc_dir: Path) -> str:
    parts: list[str] = []
    for fp in sorted(doc_dir.glob("*.txt")):
        txt = fp.read_text(encoding="utf-8", errors="replace")
        parts.append(f"===== BEGIN DOCUMENT: {fp.name} =====\n{txt}\n===== END DOCUMENT: {fp.name} =====")
    return "\n\n".join(parts)


def judge_answer(
    question: str,
    official_answer: str,
    candidate_answer: str,
    *,
    judge_model: str,
    judge_chat_fn: Any,
) -> tuple[bool, str, float]:
    if not str(candidate_answer or "").strip():
        return False, "EMPTY", 0.0
    prompt = AA_LCR_JUDGE_PROMPT.format(
        question=question,
        official_answer=official_answer,
        candidate_answer=candidate_answer,
    )
    resp = judge_chat_fn(judge_model, [{"role": "user", "content": prompt}], [])
    usage = resp.get("usage") or {}
    _, _, _, _, cost = _extract_usage_metrics(usage)
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    verdict = str(msg.get("content") or "").strip().upper()
    is_correct = bool(re.search(r"\bCORRECT\b", verdict)) and not bool(re.search(r"\bINCORRECT\b", verdict))
    return is_correct, verdict, float(cost)


def run_direct_llm_arm(
    row: dict[str, str],
    doc_dir: Path,
    *,
    model: str,
    chat_fn: Any,
) -> dict[str, Any]:
    t0 = time.monotonic()
    full_docs = load_doc_set_text(doc_dir)
    messages = [
        {
            "role": "system",
            "content": "You are a precise research analyst. Answer the question using ONLY the provided documents. Be concise and exact.",
        },
        {
            "role": "user",
            "content": f"{full_docs}\n\nQuestion: {row['question']}",
        },
    ]
    resp = chat_fn(model, messages, [])
    usage = resp.get("usage") or {}
    pt, cached, ct, rt, cost = _extract_usage_metrics(usage)
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    answer = str(msg.get("content") or "").strip()
    return {
        "answer": answer,
        "turns": 1,
        "tool_calls": 0,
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


def run_semrisc_mmu_arm(
    row: dict[str, str],
    doc_dir: Path,
    *,
    model: str,
    backend_name: str,
    max_turns: int,
    trace_path: Path | None,
    chat_fn: Any,
) -> dict[str, Any]:
    t0 = time.monotonic()
    backend_lit = "mock" if backend_name == "mock" else "jev"
    res = run_rlm_agent(
        doc_dir,
        MMU_DOC_TASK_PROMPT.format(question=row["question"]),
        model=model,
        backend=backend_lit,
        extensions=frozenset({".txt"}),
        include_tests=True,
        max_files=100,
        max_turns=max_turns,
        trace_jsonl=trace_path,
        allow_propose_patch=False,
        chat_fn=chat_fn,
    )
    jev_cost = round((res.jev_billed_input_tokens / 1_000_000.0) * JEV_INPUT_USD_PER_MTOK, 8)
    return {
        "answer": res.answer.strip(),
        "turns": int(res.turns),
        "tool_calls": int(res.tool_calls),
        "outer_prompt_tokens": int(res.outer_prompt_tokens),
        "outer_cached_tokens": int(res.outer_cached_tokens),
        "outer_completion_tokens": int(res.outer_completion_tokens),
        "outer_reasoning_tokens": int(res.outer_reasoning_tokens),
        "outer_cost_usd": round(float(res.outer_cost_usd), 8),
        "jev_input_tokens": int(res.jev_input_tokens),
        "jev_billed_input_tokens": int(res.jev_billed_input_tokens),
        "jev_cost_usd_est": jev_cost,
        "wall_ms": int((time.monotonic() - t0) * 1000),
    }


def run_offline_smoke() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "report.txt").write_text("In 2024, Acme Corp reported revenue of $42.5 million.\n", encoding="utf-8")
        row = {"question_id": "1", "question": "What was Acme Corp's 2024 revenue?", "answer": "$42.5 million"}

        def fake_chat(model, messages, tools):
            if "CANDIDATE ANSWER TO ASSESS" in messages[0]["content"]:
                return {"model": model, "usage": {"prompt_tokens": 50, "completion_tokens": 2, "cost": 0.00001}, "choices": [{"message": {"content": "CORRECT"}}]}
            return {"model": model, "usage": {"prompt_tokens": 100, "completion_tokens": 15, "cost": 0.00002}, "choices": [{"message": {"content": "$42.5 million"}}]}

        r1 = run_direct_llm_arm(row, d, model="mock/m", chat_fn=fake_chat)
        r2 = run_semrisc_mmu_arm(
            row, d, model="mock/m", backend_name="mock", max_turns=3,
            trace_path=None, chat_fn=fake_chat,
        )
        ok1, v1, _ = judge_answer(row["question"], row["answer"], r1["answer"], judge_model="mock/j", judge_chat_fn=fake_chat)
        ok2, v2, _ = judge_answer(row["question"], row["answer"], r2["answer"], judge_model="mock/j", judge_chat_fn=fake_chat)
        assert ok1 and ok2 and v1 == "CORRECT" and v2 == "CORRECT"
    print("AA-LCR OFFLINE SMOKE OK:", {"direct": ok1, "mmu": ok2})
    return 0


def _git_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(SEMRISC_ROOT), text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(SEMRISC_ROOT), text=True).strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"git_commit": "unknown", "git_dirty": True}


def main(argv: list[str] | None = None) -> int:
    with ExitStack() as stack:
        return _main(argv, stack)


def _main(argv: list[str] | None, stack: ExitStack) -> int:
    ap = argparse.ArgumentParser(description="Version-locked AA-LCR 100K-token unstructured multi-doc benchmark.")
    ap.add_argument("--n", type=int, default=100, help="Number of AA-LCR questions (max 100)")
    ap.add_argument("--arms", default="direct-llm,semrisc-mmu")
    ap.add_argument("--model", default=DEFAULT_PAID_RLM_MODEL)
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    ap.add_argument("--backend", choices=["mock", "jev"], default="jev")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--offline-smoke", action="store_true")
    ns = ap.parse_args(argv)

    if ns.offline_smoke:
        return run_offline_smoke()
    if ns.backend == "jev" and not ns.confirm:
        raise SystemExit("Refusing live API spend without --confirm.")

    selected_arms = tuple(a.strip() for a in ns.arms.split(",") if a.strip())
    if not selected_arms or any(a not in ("direct-llm", "semrisc-mmu") for a in selected_arms):
        raise SystemExit("Invalid benchmark arms.")
    if len(set(selected_arms)) != len(selected_arms):
        raise SystemExit("Refusing duplicate benchmark arms.")
    rows, lcr_root = ensure_aalcr_data(DEFAULT_CACHE_DIR)
    rows = rows[: ns.n]
    ids = [str(r["question_id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("Refusing duplicate question IDs.")

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(ns.out_dir).resolve() if ns.out_dir else (DEFAULT_CACHE_DIR / "runs" / f"aalcr_{ts}")
    lock_run(stack, out_dir, resume=ns.resume)
    traces_dir = out_dir / "traces"
    results_path = out_dir / "results.jsonl"

    doc_paths = {lcr_root / r["document_category"] / r["document_set_id"] for r in rows}
    docs = {}
    for directory in sorted(doc_paths):
        for fp in sorted(directory.glob("*.txt")):
            docs[str(fp.relative_to(lcr_root))] = hashlib.sha256(fp.read_bytes()).hexdigest()
    manifest = {
        "benchmark": DATASET_ID,
        "question_ids": ids,
        "document_files_sha256": canonical_digest(docs),
        "judge_protocol": "local_equality_prompt_not_official_v1_1",
        "judge_prompt_sha256": canonical_digest(AA_LCR_JUDGE_PROMPT),
        "n": len(rows),
        "arms": list(selected_arms),
        "model": ns.model,
        "judge_model": ns.judge_model,
        "backend": ns.backend,
        "max_turns": ns.max_turns,
        "max_tokens": ns.max_tokens,
        "jev_pricing_usd_per_mtok": JEV_INPUT_USD_PER_MTOK,
        "dataset_sha256": hashlib.sha256((DEFAULT_CACHE_DIR / "AA-LCR_Dataset.csv").read_bytes()).hexdigest(),
        "timestamp_utc": ts,
        **_git_info(),
    }
    manifest["run_identity"] = {
        "version": 1,
        "source_sha256": runner_digest(Path(__file__), SEMRISC_ROOT),
        "rows_sha256": canonical_digest(rows),
        **{key: manifest[key] for key in ("benchmark", "question_ids", "document_files_sha256",
            "judge_protocol", "judge_prompt_sha256", "arms", "model", "judge_model", "backend",
            "max_turns", "max_tokens", "dataset_sha256", "jev_pricing_usd_per_mtok")},
    }
    completed = checked_completed(
        out_dir, resume=ns.resume, manifest=manifest, id_field="question_id",
        expected={(i, arm) for i in ids for arm in selected_arms},
    )
    traces_dir.mkdir(exist_ok=True)
    with (out_dir / "invocations.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"timestamp_utc": ts, "resume": ns.resume, "workers": ns.workers}) + "\n")

    chat_fn = OpenRouterCallTracker(
        _make_openrouter_chat_fn(timeout_s=180.0, top_p=0.95, max_tokens=ns.max_tokens, max_retries=3)
    )
    judge_chat_fn = OpenRouterCallTracker(
        _make_openrouter_chat_fn(timeout_s=60.0, top_p=None, max_tokens=32, max_retries=3)
    )
    lock = threading.Lock()
    doc_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
    all_results: list[dict[str, Any]] = list(completed.values())
    total_jobs = len(rows) * len(selected_arms)

    def _run_one(row: dict[str, str], arm: str) -> None:
        qid = str(row["question_id"])
        if (qid, arm) in completed:
            return
        doc_dir = lcr_root / row["document_category"] / row["document_set_id"]
        err = None
        judge_verdict = "ERROR"
        correct = False
        judge_cost = 0.0
        try:
            if arm == "direct-llm":
                res = run_direct_llm_arm(row, doc_dir, model=ns.model, chat_fn=chat_fn)
            else:
                trace_p = traces_dir / f"q{qid}_{arm}.jsonl"
                with doc_locks[row["document_set_id"]]:
                    res = run_semrisc_mmu_arm(
                        row, doc_dir, model=ns.model, backend_name=ns.backend,
                        max_turns=ns.max_turns, trace_path=trace_p, chat_fn=chat_fn,
                    )
            correct, judge_verdict, judge_cost = judge_answer(
                row["question"], row["answer"], res["answer"],
                judge_model=ns.judge_model, judge_chat_fn=judge_chat_fn,
            )
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            res = {
                "answer": "", "turns": 0, "tool_calls": 0,
                "outer_prompt_tokens": 0, "outer_cached_tokens": 0,
                "outer_completion_tokens": 0, "outer_reasoning_tokens": 0,
                "outer_cost_usd": 0.0, "jev_input_tokens": 0,
                "jev_billed_input_tokens": 0, "jev_cost_usd_est": 0.0, "wall_ms": 0,
            }

        total_cost = float(res["outer_cost_usd"]) + float(res["jev_cost_usd_est"])
        rec = {
            "question_id": qid,
            "document_category": row["document_category"],
            "document_set_id": row["document_set_id"],
            "input_tokens_nominal": int(row.get("input_tokens") or 0),
            "arm": arm,
            "correct": bool(correct),
            "judge_verdict": judge_verdict,
            "judge_cost_usd": round(judge_cost, 8),
            "official_answer": row["answer"],
            **res,
            "total_cost_usd_est": round(total_cost, 8),
            "error": err,
        }
        with lock:
            all_results.append(rec)
            with results_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            print(
                f"[{len(all_results):3d}/{total_jobs}] q{qid:>3s} {row['document_set_id']:18s} [{arm:11s}] "
                f"{'OK' if correct else 'NO'} pt={rec['outer_prompt_tokens']:6d} jev={rec['jev_billed_input_tokens']:6d} "
                f"cost=${total_cost:.4f} wall={rec['wall_ms']}ms" + (f" ERR={err}" if err else ""),
                flush=True,
            )

    jobs = [(r, arm) for arm in selected_arms for r in rows]
    with ThreadPoolExecutor(max_workers=max(1, ns.workers)) as pool:
        futs = [pool.submit(_run_one, r, arm) for r, arm in jobs]
        for f in as_completed(futs):
            f.result()

    summary: dict[str, Any] = {"overall": {}, "by_category": {}}
    for arm in selected_arms:
        items = [r for r in all_results if r["arm"] == arm]
        if not items:
            continue
        n = len(items)
        summary["overall"][arm] = {
            "n": n,
            "accuracy": round(sum(1 for r in items if r["correct"]) / n, 4),
            "mean_outer_prompt_tokens": round(sum(r["outer_prompt_tokens"] for r in items) / n, 1),
            "mean_turns": round(sum(r["turns"] for r in items) / n, 2),
            "total_outer_cost_usd": round(sum(r["outer_cost_usd"] for r in items), 6),
            "total_jev_billed_tokens": sum(r["jev_billed_input_tokens"] for r in items),
            "total_jev_cost_usd_est": round(sum(r["jev_cost_usd_est"] for r in items), 6),
            "total_cost_usd_est": round(sum(r["total_cost_usd_est"] for r in items), 6),
            "mean_wall_ms": round(sum(r["wall_ms"] for r in items) / n, 1),
            "errors": sum(1 for r in items if r["error"]),
        }
        for cat in sorted({r["document_category"] for r in items}):
            sub = [r for r in items if r["document_category"] == cat]
            summary["by_category"].setdefault(cat, {})[arm] = {
                "n": len(sub),
                "accuracy": round(sum(1 for r in sub if r["correct"]) / len(sub), 4),
            }
    billed = round(
        sum(float(r.get("outer_cost_usd") or 0.0) + float(r.get("judge_cost_usd") or 0.0) for r in all_results),
        8,
    )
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
    print("\n=== AA-LCR SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
