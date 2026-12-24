"""Version-locked OOLONG-Pairs quadratic long-context benchmark (`mit-oasys/oolong-pairs`).

Directly commensurable with:
- Zhang et al., "Recursive Language Models" (arXiv:2512.24601, Appendix D.1)
- Roy et al., "The Y-Combinator for LLMs: Solving Long-Context Rot with λ-Calculus" (arXiv:2603.20105)

Compares three arms holding the outer model strictly identical:
  1. `direct-llm`: Outer LLM reads the full 8K–131K document + query and outputs `(u1, u2)` pairs directly.
  2. `decomposed-llm`: Ring-0 loads the document into `RamStore`, chunks records (`batch_size=30`),
     classifies every record via the *same outer LLM* (cached across the 20 queries sharing a window),
     has the outer LLM synthesize a pure-Python predicate `match_pair(recs_a, recs_b) -> bool` (AST-verified
     sandbox — no imports, no I/O, no dunder access), and evaluates all `(u1, u2)` pairs deterministically in Ring-0.
  3. `semrisc-jev`: Identical Ring-0 pipeline + sandboxed pair evaluation, swapping ONLY the MAP leaf
     classifier from the outer LLM to batched System-One `jev-1.16.0` `ChoiceQuestion` (`$0.042/M`, `$0` output).

Official OOLONG-Pairs scoring: exact set F1 over canonical unordered `(min(u1,u2), max(u1,u2))` user-ID pairs.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEMRISC_ROOT = Path(__file__).resolve().parent.parent
if str(SEMRISC_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(SEMRISC_ROOT / "src"))
if str(SEMRISC_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(SEMRISC_ROOT / "benchmarks"))

from eval_oolong import (
    JEV_INPUT_USD_PER_MTOK,
    _parse_llm_batch_labels,
    extract_doc_header,
    extract_labels_from_text,
    extract_records,
)
from hf_oolong import ensure_oolong_pairs_context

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
    _extract_usage_metrics,
    _make_openrouter_chat_fn,
)

DEFAULT_PAIRS_DIR = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "semantic-risc" / "oolong_pairs"
_PAIR_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")

# Pure safe builtins allowed inside Ring-0 predicate execution (zero I/O, zero imports, zero reflection)
_SAFE_BUILTINS: dict[str, Any] = {
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def parse_date_iso(raw_date: str) -> str:
    """Convert `Apr 10, 2023` or `April 10, 2023` into lexicographically comparable `YYYY-MM-DD`."""
    s = str(raw_date or "").strip()
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return s


def parse_pairs_from_text(text: str) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for u1, u2 in _PAIR_RE.findall(str(text or "")):
        if u1 != u2:
            a, b = (u1, u2) if int(u1) < int(u2) else (u2, u1)
            pairs.add((a, b))
    return pairs


def score_pair_f1(pred: set[tuple[str, str]], gold: set[tuple[str, str]]) -> dict[str, float]:
    if not gold and not pred:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred or not gold:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp = len(pred & gold)
    prec = tp / len(pred)
    rec = tp / len(gold)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 6), "recall": round(rec, 6), "f1": round(f1, 6)}


def _extract_python_code(raw: str) -> str:
    text = str(raw or "").strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text


def _compile_safe_pair_predicate(code_str: str) -> Any:
    """AST-validate and compile `match_pair(recs_a, recs_b) -> bool` inside a zero-capability Ring-0 sandbox."""
    tree = ast.parse(code_str, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Raise, ast.With, ast.AsyncWith, ast.Try)):
            raise TypeError(f"Disallowed AST construct in Ring-0 predicate: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"Disallowed dunder attribute access: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Disallowed dunder name: {node.id}")
    ns: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS}
    exec(compile(tree, "<ring0_pair_predicate>", "exec"), ns, ns)  # noqa: S102
    fn = ns.get("match_pair")
    if not callable(fn):
        raise TypeError("Predicate code must define `def match_pair(recs_a, recs_b):`")
    return fn


def _synthesize_and_eval_pairs(
    records: list[dict[str, str]],
    chosen_labels: list[str],
    labels: list[str],
    question: str,
    *,
    model: str,
    chat_fn: Any,
) -> tuple[set[tuple[str, str]], str, int, int, int, int, float]:
    """Outer LLM writes a tiny pure-Python `match_pair(recs_a, recs_b)` predicate; Ring-0 executes it over all pairs."""
    by_user: dict[str, list[dict[str, str]]] = defaultdict(list)
    for rec, lbl in zip(records, chosen_labels, strict=True):
        by_user[rec["user"]].append({"date": parse_date_iso(rec["date"]), "label": lbl.lower()})

    sys_prompt = (
        "You translate a pairwise user-filtering question into a concise pure-Python function "
        "`def match_pair(recs_a, recs_b):` returning a bool.\n"
        "Each argument (`recs_a`, `recs_b`) is a `list[dict]` where each dict has:\n"
        '  - `"label"`: lowercase string from ' + json.dumps([lbl.lower() for lbl in labels]) + "\n"
        '  - `"date"`: ISO date string `"YYYY-MM-DD"` (directly comparable with `<`, `>`, `<=`, `>=`).\n'
        "Important semantics:\n"
        '- "one user has X and the other user has Y" MUST be symmetric: `(cond_x(recs_a) and cond_y(recs_b)) or (cond_x(recs_b) and cond_y(recs_a))`.\n'
        '- "all instances that are L for both users must be after YYYY-MM-DD" means for every record `r` with `r["label"] == L`, `r["date"] > "YYYY-MM-DD"` (vacuously true if a user has 0 instances of L, unless the question also requires >=1 instance of L).\n'
        "- Use ONLY pure Python builtins (no imports, no I/O).\n"
        "Return ONLY the Python function inside a ```python code block."
    )
    resp = chat_fn(
        model,
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": question}],
        [],
    )
    usage = resp.get("usage") or {}
    pt, cached, ct, rt, cost = _extract_usage_metrics(usage)
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    code_str = _extract_python_code(str(msg.get("content") or ""))
    pred_fn = _compile_safe_pair_predicate(code_str)

    # Fast deterministic Ring-0 O(U^2) pair enumeration over sorted user IDs
    user_ids = sorted(by_user.keys(), key=int)
    matched_pairs: set[tuple[str, str]] = set()
    for i in range(len(user_ids)):
        u1 = user_ids[i]
        r1 = by_user[u1]
        for j in range(i + 1, len(user_ids)):
            u2 = user_ids[j]
            if bool(pred_fn(r1, by_user[u2])):
                matched_pairs.add((u1, u2))
    return matched_pairs, code_str, pt, cached, ct, rt, cost


def _classify_window_jev(
    ctx_text: str,
    window_tag: str,
    labels: list[str],
    criteria: dict[str, str],
    *,
    backend_name: str,
    batch_size: int = 30,
    leaf_workers: int = 8,
) -> tuple[list[dict[str, str]], list[str], dict[str, Any]]:
    t0 = time.monotonic()
    store = RamStore()
    art = store.put(f"oolong_pairs/{window_tag}.txt", ctx_text)
    full_doc = store.get(art.id)
    doc_header = extract_doc_header(full_doc)
    records = extract_records(full_doc)

    backend = MockSystemOneBackend() if backend_name == "mock" else JevHttpBackend()
    evaluator = Evaluator(backend)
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

    if len(requests) > 1 and leaf_workers > 1:
        with ThreadPoolExecutor(max_workers=min(leaf_workers, len(requests))) as pool:
            evaluations = list(pool.map(evaluator.evaluate, requests))
    else:
        evaluations = [evaluator.evaluate(r) for r in requests]

    chosen: list[str] = []
    for batch, ev in zip(batches, evaluations, strict=True):
        for j in range(len(batch)):
            ans = ev.response.answers[f"i{j}"]
            chosen.append(str(getattr(ans, "choice", labels[0])))

    jev_cost = round((evaluator.billed_input_tokens / 1_000_000.0) * JEV_INPUT_USD_PER_MTOK, 8)
    stats = {
        "classify_wall_ms": int((time.monotonic() - t0) * 1000),
        "jev_input_tokens": int(evaluator.total_input_tokens),
        "jev_billed_input_tokens": int(evaluator.billed_input_tokens),
        "jev_cost_usd_est": jev_cost,
        "outer_prompt_tokens": 0,
        "outer_completion_tokens": 0,
        "outer_reasoning_tokens": 0,
        "outer_cost_usd": 0.0,
    }
    return records, chosen, stats


def _classify_window_llm(
    ctx_text: str,
    window_tag: str,
    labels: list[str],
    *,
    model: str,
    chat_fn: Any,
    batch_size: int = 30,
    leaf_workers: int = 4,
) -> tuple[list[dict[str, str]], list[str], dict[str, Any]]:
    t0 = time.monotonic()
    store = RamStore()
    art = store.put(f"oolong_pairs/{window_tag}.txt", ctx_text)
    full_doc = store.get(art.id)
    doc_header = extract_doc_header(full_doc)
    records = extract_records(full_doc)
    batches = [records[i : i + batch_size] for i in range(0, len(records), batch_size)]

    def _run_batch(batch: list[dict[str, str]]) -> dict[str, Any]:
        items_state = {f"i{j}": rec["text"] for j, rec in enumerate(batch)}
        sys_prompt = (
            "You are a precise batch text classifier. Classify every item in `items` into EXACTLY ONE "
            f"of these allowed labels: {json.dumps(labels)}. "
            'Return ONLY a valid JSON object mapping each key ("i0", "i1", ...) to its exact label string.'
        )
        resp = chat_fn(
            model,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps({"task_header": doc_header, "items": items_state}, ensure_ascii=False)},
            ],
            [],
        )
        usage = resp.get("usage") or {}
        pt, _cached, ct, rt, cost = _extract_usage_metrics(usage)
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        parsed, fb = _parse_llm_batch_labels(str(msg.get("content") or ""), len(batch), labels)
        return {"labels": parsed, "pt": pt, "ct": ct, "rt": rt, "cost": cost, "fb": fb}

    if len(batches) > 1 and leaf_workers > 1:
        with ThreadPoolExecutor(max_workers=min(leaf_workers, len(batches))) as pool:
            results = list(pool.map(_run_batch, batches))
    else:
        results = [_run_batch(b) for b in batches]

    chosen: list[str] = []
    tot_pt = tot_ct = tot_rt = tot_fb = 0
    tot_cost = 0.0
    for br in results:
        chosen.extend(br["labels"])
        tot_pt += br["pt"]
        tot_ct += br["ct"]
        tot_rt += br["rt"]
        tot_cost += br["cost"]
        tot_fb += br["fb"]
    stats = {
        "classify_wall_ms": int((time.monotonic() - t0) * 1000),
        "jev_input_tokens": 0,
        "jev_billed_input_tokens": 0,
        "jev_cost_usd_est": 0.0,
        "outer_prompt_tokens": tot_pt,
        "outer_completion_tokens": tot_ct,
        "outer_reasoning_tokens": tot_rt,
        "outer_cost_usd": round(tot_cost, 8),
        "leaf_parse_fallbacks": tot_fb,
    }
    return records, chosen, stats


def run_offline_smoke() -> int:
    ctx = (
        "The following lines contain questions categorized into the following categories: 'location', 'numeric value'.\n"
        "Date: Apr 01, 2023 || User: 10 || Instance: Where is Paris?\n"
        "Date: Apr 15, 2023 || User: 20 || Instance: How many days in a week?\n"
        "Date: Apr 20, 2023 || User: 30 || Instance: Where is Rome?\n"
    )
    q = "List all pairs of user IDs where both users have at least one instance with location."
    gold = {("10", "30")}

    def fake_chat(model, messages, tools):
        if "match_pair" in messages[0]["content"]:
            code = (
                "```python\n"
                "def match_pair(recs_a, recs_b):\n"
                "    has_loc = lambda rs: any(r['label'] == 'location' for r in rs)\n"
                "    return has_loc(recs_a) and has_loc(recs_b)\n"
                "```"
            )
            return {"model": model, "usage": {"prompt_tokens": 80, "completion_tokens": 30, "cost": 0.00001}, "choices": [{"message": {"content": code}}]}
        if "batch text classifier" in messages[0]["content"]:
            return {"model": model, "usage": {"prompt_tokens": 90, "completion_tokens": 20, "cost": 0.00001}, "choices": [{"message": {"content": '{"i0": "location", "i1": "numeric value", "i2": "location"}'}}]}
        return {"model": model, "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.00001}, "choices": [{"message": {"content": "(10, 30)"}}]}

    criteria = extract_labels_from_text(ctx, q, "trec_coarse")
    labels = list(criteria.keys())
    recs, chosen, _ = _classify_window_llm(ctx, "smoke", labels, model="mock/m", chat_fn=fake_chat, leaf_workers=1)
    pairs, _, *_ = _synthesize_and_eval_pairs(recs, chosen, labels, q, model="mock/m", chat_fn=fake_chat)
    assert score_pair_f1(pairs, gold)["f1"] == 1.0

    # Verify AST sandbox rejects import / dunder escape!
    try:
        _compile_safe_pair_predicate("import os\ndef match_pair(a, b): return True")
        raise AssertionError("Sandbox should reject import!")
    except (TypeError, ValueError):
        pass
    print("OOLONG-PAIRS OFFLINE SMOKE OK:", {"pairs": sorted(pairs), "f1": 1.0})
    return 0


def _git_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(SEMRISC_ROOT), text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(SEMRISC_ROOT), text=True).strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"git_commit": "unknown", "git_dirty": True}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Version-locked OOLONG-Pairs quadratic benchmark (`mit-oasys/oolong-pairs`).")
    ap.add_argument("--context-lens", default="8192,16384,32768", help="Comma-separated context lengths")
    ap.add_argument("--arms", default="direct-llm,decomposed-llm,semrisc-jev")
    ap.add_argument("--model", default=DEFAULT_PAID_RLM_MODEL)
    ap.add_argument("--backend", choices=["mock", "jev"], default="jev")
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--leaf-workers", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--pairs-dir", default=str(DEFAULT_PAIRS_DIR))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--offline-smoke", action="store_true")
    ns = ap.parse_args(argv)

    if ns.offline_smoke:
        return run_offline_smoke()
    if ns.backend == "jev" and not ns.confirm:
        raise SystemExit("Refusing live API spend without --confirm.")

    ctx_lens = [int(x.strip()) for x in ns.context_lens.split(",") if x.strip()]
    selected_arms = tuple(a.strip() for a in ns.arms.split(",") if a.strip())
    pairs_dir = Path(ns.pairs_dir).resolve()
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(ns.out_dir).resolve() if ns.out_dir else (pairs_dir / "runs" / f"pairs_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"

    # Load contexts + official gold tasks. Missing files are fetched on demand
    # from Hugging Face into the local XDG cache; nothing is mirrored in git.
    pairs_dir.mkdir(parents=True, exist_ok=True)
    windows: dict[int, tuple[str, list[dict[str, Any]]]] = {}
    for cl in ctx_lens:
        pfile = pairs_dir / f"oolong-pairs-{cl}.json"
        cfile = pairs_dir / f"context-{cl}.txt"
        if not pfile.is_file():
            urllib.request.urlretrieve(
                f"https://huggingface.co/datasets/mit-oasys/oolong-pairs/resolve/main/data/oolong-pairs-{cl}.json",
                pfile,
            )
        if not cfile.is_file():
            ensure_oolong_pairs_context(pairs_dir, cl)
        if not cfile.is_file():
            raise SystemExit(
                f"Missing matched context file {cfile}; fetch with: "
                f"python benchmarks/hf_oolong.py --pairs --context-lens {cl}"
            )
        windows[cl] = (cfile.read_text(encoding="utf-8"), json.loads(pfile.read_text(encoding="utf-8")))

    manifest = {
        "benchmark": "mit-oasys/oolong-pairs",
        "context_lens": ctx_lens,
        "arms": list(selected_arms),
        "model": ns.model,
        "backend": ns.backend,
        "batch_size": ns.batch_size,
        "max_tokens": ns.max_tokens,
        "jev_pricing_usd_per_mtok": JEV_INPUT_USD_PER_MTOK,
        "timestamp_utc": ts,
        **_git_info(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    chat_fn = OpenRouterCallTracker(
        _make_openrouter_chat_fn(timeout_s=180.0, top_p=0.95, max_tokens=ns.max_tokens, max_retries=3)
    )
    lock = threading.Lock()
    all_results: list[dict[str, Any]] = []
    window_classify_stats: dict[str, dict[str, Any]] = {}

    for cl in ctx_lens:
        ctx_text, tasks = windows[cl]
        criteria = extract_labels_from_text(ctx_text, tasks[0]["question"], "trec_coarse")
        labels = list(criteria.keys())
        print(f"\n=== Context len={cl} ({len(tasks)} official tasks, labels={labels}) ===", flush=True)

        # Classify each window ONCE per decomposed arm (amortized cleanly across all 20 queries sharing the window!)
        classified: dict[str, tuple[list[dict[str, str]], list[str], dict[str, Any]]] = {}
        if "semrisc-jev" in selected_arms:
            recs_j, ch_j, st_j = _classify_window_jev(
                ctx_text, f"len_{cl}", labels, criteria,
                backend_name=ns.backend,
                batch_size=ns.batch_size, leaf_workers=ns.leaf_workers,
            )
            classified["semrisc-jev"] = (recs_j, ch_j, st_j)
            window_classify_stats[f"{cl}:semrisc-jev"] = st_j
            print(f"  [semrisc-jev]    classified {len(recs_j)} records in {st_j['classify_wall_ms']}ms | jev_bill={st_j['jev_billed_input_tokens']} (${st_j['jev_cost_usd_est']:.5f})", flush=True)

        if "decomposed-llm" in selected_arms:
            recs_l, ch_l, st_l = _classify_window_llm(
                ctx_text, f"len_{cl}", labels,
                model=ns.model, chat_fn=chat_fn,
                batch_size=ns.batch_size, leaf_workers=min(4, ns.leaf_workers),
            )
            classified["decomposed-llm"] = (recs_l, ch_l, st_l)
            window_classify_stats[f"{cl}:decomposed-llm"] = st_l
            print(f"  [decomposed-llm] classified {len(recs_l)} records in {st_l['classify_wall_ms']}ms | outer_cost=${st_l['outer_cost_usd']:.5f} fallbacks={st_l.get('leaf_parse_fallbacks', 0)}", flush=True)

        def _eval_task(
            task: dict[str, Any],
            arm: str,
            *,
            _cl: int = cl,
            _ctx_text: str = ctx_text,
            _labels: list[str] = labels,
            _classified: dict[str, tuple[list[dict[str, str]], list[str], dict[str, Any]]] = classified,
            _n_tasks: int = len(tasks),
        ) -> None:
            gold_set = parse_pairs_from_text("\n".join(task["answer"]))
            t0 = time.monotonic()
            err = None
            pred_set: set[tuple[str, str]] = set()
            outer_cost = 0.0
            try:
                if arm == "direct-llm":
                    resp = chat_fn(
                        ns.model,
                        [
                            {"role": "system", "content": "You are a precise data analyst. List all matching pairs in `(user_id_1, user_id_2)` format, one per line."},
                            {"role": "user", "content": f"{_ctx_text}\n\n{task['question']}"},
                        ],
                        [],
                    )
                    usage = resp.get("usage") or {}
                    _pt, _, _ct, _rt, outer_cost = _extract_usage_metrics(usage)
                    msg = (resp.get("choices") or [{}])[0].get("message") or {}
                    pred_set = parse_pairs_from_text(str(msg.get("content") or ""))
                else:
                    recs, ch, _ = _classified[arm]
                    pred_set, _, _pt, _, _ct, _rt, outer_cost = _synthesize_and_eval_pairs(
                        recs, ch, _labels, task["question"], model=ns.model, chat_fn=chat_fn
                    )
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"

            wall_ms = int((time.monotonic() - t0) * 1000)
            metrics = score_pair_f1(pred_set, gold_set)
            # Amortize 1/20 of the window classification cost & wall time per task for honest per-query accounting
            st = _classified[arm][2] if arm in _classified else None
            amort_cls_ms = (st["classify_wall_ms"] / _n_tasks) if st else 0.0
            amort_jev_cost = (st["jev_cost_usd_est"] / _n_tasks) if st else 0.0
            amort_cls_outer = (st["outer_cost_usd"] / _n_tasks) if st else 0.0
            rec = {
                "context_len": _cl,
                "task_id": str(task["id"]),
                "arm": arm,
                "gold_count": len(gold_set),
                "pred_count": len(pred_set),
                **metrics,
                "query_wall_ms": wall_ms,
                "amortized_wall_ms": round(wall_ms + amort_cls_ms, 1),
                "query_outer_cost_usd": round(outer_cost, 8),
                "amortized_total_cost_usd": round(outer_cost + amort_jev_cost + amort_cls_outer, 8),
                "error": err,
            }
            with lock:
                all_results.append(rec)
                with results_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                print(
                    f"  [{arm:14s}] len={_cl:5d} T{task['id']!s:>2s} F1={metrics['f1']:.3f} "
                    f"(pred={len(pred_set):4d}/gold={len(gold_set):4d}) wall={wall_ms:5d}ms"
                    + (f" ERR={err}" if err else ""),
                    flush=True,
                )

        jobs = [(t, arm) for arm in selected_arms for t in tasks]
        with ThreadPoolExecutor(max_workers=max(1, ns.workers)) as pool:
            futs = [pool.submit(_eval_task, t, arm) for t, arm in jobs]
            for f in as_completed(futs):
                f.result()

    # Build clean overall & per-context-length summary
    summary: dict[str, Any] = {"overall": {}, "by_context_len": {}, "window_classify_stats": window_classify_stats}
    for arm in selected_arms:
        items = [r for r in all_results if r["arm"] == arm]
        if not items:
            continue
        n = len(items)
        summary["overall"][arm] = {
            "n": n,
            "mean_f1": round(sum(r["f1"] for r in items) / n, 4),
            "mean_precision": round(sum(r["precision"] for r in items) / n, 4),
            "mean_recall": round(sum(r["recall"] for r in items) / n, 4),
            "mean_amortized_wall_ms": round(sum(r["amortized_wall_ms"] for r in items) / n, 1),
            "total_cost_usd_est": round(sum(r["amortized_total_cost_usd"] for r in items), 6),
            "errors": sum(1 for r in items if r["error"]),
        }
        for cl in ctx_lens:
            sub = [r for r in items if r["context_len"] == cl]
            if sub:
                summary["by_context_len"].setdefault(str(cl), {})[arm] = {
                    "n": len(sub),
                    "mean_f1": round(sum(r["f1"] for r in sub) / len(sub), 4),
                    "mean_amortized_wall_ms": round(sum(r["amortized_wall_ms"] for r in sub) / len(sub), 1),
                    "total_cost_usd_est": round(sum(r["amortized_total_cost_usd"] for r in sub), 6),
                }
    billed = sum(float(r.get("query_outer_cost_usd") or 0.0) for r in all_results)
    billed += sum(float(st.get("outer_cost_usd") or 0.0) for st in window_classify_stats.values())
    record_benchmark_pricing(
        out_dir,
        summary,
        model=ns.model,
        backend=ns.backend,
        billed_cost_usd=round(billed, 8),
        tracker=chat_fn,
        jev_usd_per_mtok=JEV_INPUT_USD_PER_MTOK,
        prompt_tokens=sum(int(st.get("outer_prompt_tokens") or 0) for st in window_classify_stats.values()),
        completion_tokens=sum(int(st.get("outer_completion_tokens") or 0) for st in window_classify_stats.values()),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== OOLONG-PAIRS SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
