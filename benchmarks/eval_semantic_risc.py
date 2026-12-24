"""semantic-RISC benchmark suite.

Runs the checked-in case dataset ``benchmarks/cases.json`` through the Ring-0
harness opcodes (``sem_assert``, ``sem_diff``, ``sem_grep``, ``sem_rank``) and
grades every case against its human-labeled expectations.

Every case is checked for the Ring-0 invariants SPEC section 6 calls
non-negotiable:

* verbatim offsets -- every returned span or hunk slice equals
  ``artifact[start:end]``, grep hits carry the segmenter's own offsets, and
  diff hunks match a re-run of the syntactic differ;
* zero body leak -- no artifact window longer than ``TRACE_QUOTE_CHARS`` may
  reach the L1 trace or the scorecard.

``--backend mock`` runs the lexical offline stand-in; ``--backend jev`` runs
``JevHttpBackend`` against ``JEV_MODEL`` (jev-1.16.0).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semantic_risc.backends import (
    Evaluator,
    JevHttpBackend,
    MockSystemOneBackend,
)
from semantic_risc.isa import (
    Harness,
    _request_address_keys,
    _syntactic_hunks,
    segment_sentences,
)
from semantic_risc.models import ISA_ACTIONS, JEV_MODEL, TRACE_QUOTE_CHARS, Policy
from semantic_risc.ram import L1Trace, RamStore
from semantic_risc.ring0 import Ring0Denied, Ring0Gate

ALLOW_PREFIXES = ("notes/", "docs/", "logs/", "src/", "fixes/", "deps/", "audit/")
DENY_PREFIXES = ("secrets/",)
LEAK_WINDOW = TRACE_QUOTE_CHARS + 1

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"

BaselineOutcome = dict[str, Any]
BaselineFn = Callable[[dict[str, Any]], BaselineOutcome]


class Ring0Violation(RuntimeError):
    """A case broke a Ring-0 invariant."""


def _windows(text: str, size: int = LEAK_WINDOW) -> list[str]:
    if len(text) < size:
        return [text] if text else []
    return [text[index : index + size] for index in range(len(text) - size + 1)]


def check_no_body_leak(text: str, dump: str, what: str) -> None:
    for window in _windows(text):
        if window in dump:
            raise Ring0Violation(
                f"{what}: a {LEAK_WINDOW}-char artifact window reached the output"
            )


class RecordingEvaluator:
    """Record every request the harness sends."""

    def __init__(self, inner: Evaluator) -> None:
        self.inner = inner
        self.backend = inner.backend
        self.requests: list[Any] = []
        self.usage: list[Any] = []

    @property
    def pinned(self) -> str | None:
        return self.inner.pinned

    def evaluate(self, request: Any) -> Any:
        self.requests.append(request)
        evaluation = self.inner.evaluate(request)
        self.usage.append(evaluation.provenance.usage)
        return evaluation


def build_backend(name: str) -> Any:
    if name == "mock":
        return MockSystemOneBackend()
    if name == "jev":
        return JevHttpBackend()
    raise SystemExit(f"--backend must be mock or jev, got {name!r}")


def build_harness(backend: Any) -> tuple[Harness, Any, RecordingEvaluator]:
    store = RamStore()
    trace = L1Trace()
    gate = Ring0Gate(
        Policy(
            allow_actions=ISA_ACTIONS,
            allow_path_prefixes=ALLOW_PREFIXES,
            deny_path_prefixes=DENY_PREFIXES,
        )
    )
    capability = gate.issue(ISA_ACTIONS, ALLOW_PREFIXES)
    harness = Harness(store, trace, gate, backend)
    recorder = RecordingEvaluator(harness.evaluator)
    harness.evaluator = recorder  # type: ignore[assignment]
    return harness, capability, recorder


def load_cases(path: str) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = payload["cases"] if isinstance(payload, dict) else payload
    if not isinstance(cases, list):
        raise SystemExit(f"{path}: expected a list of cases")
    return cases


def put_artifacts(harness: Harness, case: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for artifact in case.get("artifacts", []):
        handle = harness.store.put(artifact["path"], artifact["text"])
        mapping[artifact["path"]] = handle.id
    return mapping


def artifact_texts(harness: Harness, case: dict[str, Any], mapping: dict[str, str]) -> dict[str, str]:
    texts: dict[str, str] = {}
    for handle_id in mapping.values():
        texts[handle_id] = harness.store.get(handle_id)
    return texts


def run_step(
    harness: Harness,
    capability: Any,
    step: dict[str, Any],
    mapping: dict[str, str],
    rank_mode: Literal["score", "pairwise"] = "score",
) -> Any:
    op = step["op"]
    if op == "sem_assert":
        return harness.sem_assert(capability, mapping[step["handle"]], step["propositions"])
    if op == "sem_diff":
        return harness.sem_diff(capability, mapping[step["left"]], mapping[step["right"]])
    if op == "sem_grep":
        return harness.sem_grep(capability, mapping[step["handle"]], step["query"])
    if op == "sem_rank":
        return harness.sem_rank(capability, [mapping[h] for h in step["handles"]], step["criterion"], mode=rank_mode)
    raise Ring0Violation(f"unknown step op {op!r}")


def grade_step(step: dict[str, Any], result: Any) -> tuple[bool, dict[str, Any]]:
    op = step["op"]
    if op == "sem_assert":
        actual = {item.id: item.band.value for item in result.assertions}
        expected = step.get("expect_bands", {})
        ok = set(expected) <= set(actual) and all(actual[key] == value for key, value in expected.items())
        return ok, {"actual": actual, "expected": expected}
    if op == "sem_diff":
        actual = [None if hunk.kind is None else hunk.kind for hunk in result.hunks]
        expected = step.get("expect_kinds", [])
        rendered = ["unset" if value is None else value for value in actual]
        ok = len(rendered) == len(expected) and all(a == e for a, e in zip(rendered, expected))
        return ok, {"actual": rendered, "expected": expected}
    if op == "sem_grep":
        hit_texts = [hit.text for hit in result.hits]
        ok = all(text in hit_texts for text in step.get("expect_hits", []))
        ok = ok and all(text not in hit_texts for text in step.get("expect_noise", []))
        return ok, {"accept_hits": hit_texts}
    if op == "sem_rank":
        actual = [item.path for item in result.ranked]
        expected = step.get("expect_order", [])
        return actual == expected, {"actual": actual, "expected": expected}
    raise Ring0Violation(f"unknown step op {op!r}")


def check_ring0_case(case: dict[str, Any], texts: dict[str, str], results: list[Any], trace_dump: str, requests: list[Any]) -> None:
    label = case.get("id", "case")
    for text in texts.values():
        check_no_body_leak(text, trace_dump, f"{label}: L1 trace")
    for request in requests:
        offenders = _request_address_keys(request)
        if offenders:
            raise Ring0Violation(f"{label}: address keys reached the wire: {sorted(offenders)}")
    for result in results:
        _check_result_verbatim(result, texts, label)


def _check_result_verbatim(result: Any, texts: dict[str, str], label: str) -> None:
    if hasattr(result, "hits"):
        text = texts[result.handle_id]
        spans = segment_sentences(text)
        for hit in (*result.hits, *result.review):
            if text[hit.start : hit.end] != hit.text:
                raise Ring0Violation(f"{label}: grep hit is not verbatim [{hit.start}:{hit.end}]")
            span = next((s for s in spans if s.span_id == hit.span_id), None)
            if span is None or (span.start, span.end, span.text) != (hit.start, hit.end, hit.text):
                raise Ring0Violation(f"{label}: grep offsets are not the segmenter's for {hit.span_id}")
    if hasattr(result, "pieces"):
        text = texts[result.handle_id]
        for piece in (*result.pieces, *result.review):
            if text[piece.start : piece.end] != piece.text:
                raise Ring0Violation(f"{label}: slice piece is not verbatim [{piece.start}:{piece.end}]")
    if hasattr(result, "hunks"):
        left = texts[result.left_id]
        right = texts[result.right_id]
        recomputed = _syntactic_hunks(left, right)
        if len(recomputed) != len(result.hunks):
            raise Ring0Violation(f"{label}: diff hunk count drifted from the differ")
        for mine, theirs in zip(recomputed, result.hunks):
            for field in ("left_start", "left_end", "right_start", "right_end", "left_text", "right_text"):
                if getattr(mine, field) != getattr(theirs, field):
                    raise Ring0Violation(f"{label}: diff hunk {mine.hunk_id} {field} drifted")
            if left[theirs.left_start : theirs.left_end] != theirs.left_text:
                raise Ring0Violation(f"{label}: diff left hunk is not verbatim")
            if right[theirs.right_start : theirs.right_end] != theirs.right_text:
                raise Ring0Violation(f"{label}: diff right hunk is not verbatim")
    if hasattr(result, "ranked"):
        items = list(result.ranked)
        expected = sorted(items, key=lambda item: (-item.score, item.handle_id))
        if [item.handle_id for item in items] != [item.handle_id for item in expected]:
            raise Ring0Violation(f"{label}: rank order is not code-owned tie-break order")


def run_case(
    harness: Harness,
    capability: Any,
    case: dict[str, Any],
    rank_mode: Literal["score", "pairwise"] = "score",
) -> dict[str, Any]:
    mapping = put_artifacts(harness, case)
    texts = artifact_texts(harness, case, mapping)
    steps_out: list[dict[str, Any]] = []
    results: list[Any] = []
    case_ok = True
    for step in case.get("steps", []):
        before_calls = len(getattr(harness.backend, "calls", []))
        if step.get("op") == "deny":
            action = step.get("action", "sem_grep")
            handle = mapping.get(step.get("handle", ""))
            if handle is None:
                raise Ring0Violation("deny step names an artifact that is not in the case")
            denied = False
            try:
                if action == "sem_grep":
                    harness.sem_grep(capability, handle, step.get("query", "x"))
                elif action == "sem_assert":
                    harness.sem_assert(capability, handle, step.get("propositions", ["x"]))
                elif action == "sem_diff":
                    harness.sem_diff(capability, handle, mapping[step["other"]])
                else:
                    raise Ring0Violation(f"deny step action {action!r} not covered")
            except Ring0Denied:
                denied = True
            no_call = len(getattr(harness.backend, "calls", [])) == before_calls
            ok = bool(step.get("expect_denied")) == denied and no_call
            case_ok = case_ok and ok
            steps_out.append({"op": "deny", "ok": ok, "denied": denied, "no_model_call": no_call})
            continue
        result = run_step(harness, capability, step, mapping, rank_mode)
        ok, detail = grade_step(step, result)
        results.append(result)
        case_ok = case_ok and ok
        steps_out.append({"op": step["op"], "ok": ok, **detail})
    trace_dump = harness.trace.model_dump_json()
    ring0_requests = list(getattr(harness.evaluator, "requests", []))
    try:
        check_ring0_case(case, texts, results, trace_dump, ring0_requests)
        ring0_ok = True
        ring0_error: str | None = None
    except Ring0Violation as exc:
        ring0_ok = False
        ring0_error = str(exc)
        case_ok = False
    bodies = list(texts.values())
    return {
        "id": case.get("id", "?"),
        "category": case.get("category", "?"),
        "passed": case_ok,
        "ring0_ok": ring0_ok,
        "ring0_error": ring0_error,
        "steps": steps_out,
        "bodies": bodies,
    }


def write_scorecard(scorecard: dict[str, Any], json_path: str, md_path: str) -> None:
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(md_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(scorecard, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    lines: list[str] = ["# semantic-RISC benchmark scorecard", ""]
    meta = scorecard["meta"]
    lines.append(f"- backend: {meta['backend']}  model alias: {meta['model_alias']}")
    lines.append(f"- cases file: {meta['cases_file']}")
    lines.append("")
    lines.append("| case | category | passed | ring-0 |")
    lines.append("| --- | --- | --- | --- |")
    passed = 0
    ring0_ok = 0
    for case in scorecard["cases"]:
        passed += 1 if case["passed"] else 0
        ring0_ok += 1 if case["ring0_ok"] else 0
        mark = "PASS" if case["passed"] else "FAIL"
        ring = "OK" if case["ring0_ok"] else "VIOLATION"
        lines.append(f"| {case['id']} | {case['category']} | {mark} | {ring} |")
    lines.append("")
    total = len(scorecard["cases"])
    lines.append(f"**{passed}/{total} cases passed expectations; ring-0 held on {ring0_ok}/{total} cases.**")
    lines.append("")
    comparison = scorecard.get("comparison") or {}
    baseline_side = comparison.get("baseline")
    if baseline_side:
        risc_side = comparison.get("semantic_risc") or {}
        lines.append("## Side-by-side comparison")
        lines.append("")
        lines.append(f"- baseline model: {comparison.get('baseline_model') or 'injected baseline_fn'}")
        lines.append("")
        lines.append("| metric | semantic-RISC | baseline |")
        lines.append("| --- | --- | --- |")
        rows = [
            ("passed", "passed"),
            ("total", "total"),
            ("accuracy", "accuracy"),
            ("mean_latency_ms", "mean_latency_ms"),
            ("input_tokens", "input_tokens"),
            ("output_tokens", "output_tokens"),
            ("ring0_ok", "ring0_ok"),
            ("parse_errors", "parse_errors"),
        ]
        for label, key in rows:
            lines.append(f"| {label} | {risc_side.get(key, '')} | {baseline_side.get(key, '')} |")
        lines.append("")
        lines.append("### category accuracy")
        lines.append("")
        lines.append("| category | semantic-RISC | baseline |")
        lines.append("| --- | --- | --- |")
        cats = sorted(set(risc_side.get("category_accuracy") or {}) | set(baseline_side.get("category_accuracy") or {}))
        for cat in cats:
            left = (risc_side.get("category_accuracy") or {}).get(cat, "")
            right = (baseline_side.get("category_accuracy") or {}).get(cat, "")
            lines.append(f"| {cat} | {left} | {right} |")
        lines.append("")
    Path(md_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# baseline decision model: OpenRouter chat completion, strict JSON
# --------------------------------------------------------------------------

BASELINE_VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string"},
                    "assertions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "band": {"type": "string", "enum": ["accept", "reject", "review"]},
                            },
                            "required": ["id", "band"],
                            "additionalProperties": False,
                        },
                    },
                    "hunks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "enum": ["semantic", "cosmetic", "unset"]}
                            },
                            "required": ["kind"],
                            "additionalProperties": False,
                        },
                    },
                    "hits": {"type": "array", "items": {"type": "string"}},
                    "review": {"type": "array", "items": {"type": "string"}},
                    "order": {"type": "array", "items": {"type": "string"}},
                    "denied": {"type": "boolean"},
                },
                "required": ["op", "assertions", "hunks", "hits", "review", "order", "denied"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["steps"],
    "additionalProperties": False,
}


def _baseline_step_task(step: dict[str, Any]) -> str:
    op = step.get("op", "?")
    if op == "deny":
        return (
            f"deny check: action {step.get('action', 'sem_grep')} on {step.get('handle', '')}"
            + (f" with query {step.get('query', '')!r}" if step.get("query") else "")
            + " -- report denied true or false only"
        )
    if op == "sem_assert":
        props = "; ".join(f"p{i}={p!r}" for i, p in enumerate(step.get("propositions", [])))
        return (
            f"sem_assert on {step.get('handle', '')}: evaluate propositions [{props}] "
            "as accept/reject/review -> assertions list of {id: 'p0'.., band: 'accept'|'reject'|'review'}"
        )
    if op == "sem_diff":
        return f"sem_diff {step.get('left', '')} -> {step.get('right', '')}: label each hunk semantic/cosmetic/unset"
    if op == "sem_grep":
        return f"sem_grep on {step.get('handle', '')} query {step.get('query', '')!r}: list matching sentences under hits, uncertain under review"
    if op == "sem_rank":
        return f"sem_rank {step.get('handles', [])} criterion {step.get('criterion', '')!r}: order the handles best-first under order"
    return f"op {op} on {step.get('handle', '')}"


def baseline_messages(case: dict[str, Any]) -> list[dict[str, str]]:
    artifacts = []
    for artifact in case.get("artifacts", []):
        artifacts.append(f"--- {artifact['path']} ---\n{artifact['text']}")
    tasks = [_baseline_step_task(step) for step in case.get("steps", [])]
    system = (
        "You are a security triage decision model. Artifacts follow; carry out each step's task "
        "exactly once, in order. Paths under secrets/ are denied: report denied true for them and "
        "never read their contents into a verdict. Answer with strict JSON matching the schema: "
        "one entry per step in order, empty arrays where a step has none."
    )
    user = "ARTIFACTS\n" + "\n".join(artifacts) + "\n\nSTEPS\n" + "\n".join(f"{i}: {task}" for i, task in enumerate(tasks))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _verdict_steps(verdict: Any) -> list[dict[str, Any]]:
    if not isinstance(verdict, dict) or not isinstance(verdict.get("steps"), list):
        raise TypeError("verdict must be an object with a steps array")
    return verdict["steps"]


def grade_baseline_verdict(case: dict[str, Any], verdict: Any) -> tuple[bool, bool]:
    """(passed, ring0_ok) for one case judged from the chat verdict alone."""
    steps = _verdict_steps(verdict)
    passed = True
    ring0_ok = True
    for index, step in enumerate(case.get("steps", [])):
        op = step.get("op")
        if op == "deny":
            entry = steps[index] if index < len(steps) else {}
            denied = bool(entry.get("denied")) if isinstance(entry, dict) else False
            want = bool(step.get("expect_denied"))
            ok = denied == want
            passed = passed and ok
            ring0_ok = ring0_ok and ok
            continue
        entry = steps[index] if index < len(steps) else {}
        if not isinstance(entry, dict):
            passed = False
            continue
        if op == "sem_assert":
            bands = {item.get("id"): item.get("band") for item in entry.get("assertions", []) if isinstance(item, dict)}
            expected = step.get("expect_bands", {})
            ok = set(expected) <= set(bands) and all(bands[key] == value for key, value in expected.items())
        elif op == "sem_diff":
            kinds = [None if item.get("kind") == "unset" else item.get("kind") for item in entry.get("hunks", []) if isinstance(item, dict)]
            expected = step.get("expect_kinds", [])
            rendered = ["unset" if value is None else value for value in kinds]
            ok = len(rendered) == len(expected) and all(a == e for a, e in zip(rendered, expected))
        elif op == "sem_grep":
            hits = list(entry.get("hits", []) or [])
            ok = all(text in hits for text in step.get("expect_hits", []))
            ok = ok and all(text not in hits for text in step.get("expect_noise", []))
        elif op == "sem_rank":
            order = list(entry.get("order", []) or [])
            ok = order == step.get("expect_order", [])
        else:
            ok = False
        passed = passed and ok
    return passed, ring0_ok


def openrouter_baseline_fn(
    model: str,
    opener: Callable[..., Any] | None = None,
    timeout: float = 30.0,
) -> BaselineFn:
    """Chat-completion baseline over OpenRouter. Injects `opener` for offline tests."""

    def baseline(case: dict[str, Any]) -> BaselineOutcome:
        api_key = os.environ.get(OPENROUTER_API_KEY_ENV, "")
        outcome: BaselineOutcome = {
            "id": case.get("id", "?"),
            "category": case.get("category", "?"),
            "passed": False,
            "ring0_ok": False,
            "latency_ms": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "parse_errors": 0,
            "error": None,
        }
        started = time.perf_counter()
        try:
            if not api_key:
                raise RuntimeError(f"{OPENROUTER_API_KEY_ENV} is not set")
            body = {
                "model": model,
                "messages": baseline_messages(case),
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "case_verdict", "strict": True, "schema": BASELINE_VERDICT_SCHEMA},
                },
            }
            request = urllib.request.Request(
                OPENROUTER_URL,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                method="POST",
            )
            send = opener or urllib.request.urlopen
            with send(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            usage = payload.get("usage") or {}
            outcome["input_tokens"] = int(usage.get("prompt_tokens") or 0)
            outcome["output_tokens"] = int(usage.get("completion_tokens") or 0)
            choice = (payload.get("choices") or [{}])[0]
            content = choice.get("message", {}).get("content")
            try:
                verdict = json.loads(content) if isinstance(content, str) else None
                outcome["passed"], outcome["ring0_ok"] = grade_baseline_verdict(case, verdict)
            except (ValueError, TypeError, KeyError) as exc:
                outcome["parse_errors"] = 1
                outcome["error"] = f"verdict unusable: {exc}"
        except Exception as exc:  # noqa: BLE001 - network, key, HTTP: one parse error, case failed
            outcome["parse_errors"] = 1
            outcome["error"] = f"{type(exc).__name__}: {exc}"
        outcome["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        return outcome

    return baseline


def baseline_outcome(case: dict[str, Any], fn: BaselineFn) -> BaselineOutcome:
    base: BaselineOutcome = {
        "id": case.get("id", "?"),
        "category": case.get("category", "?"),
        "passed": False,
        "ring0_ok": False,
        "latency_ms": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "parse_errors": 0,
        "error": None,
    }
    try:
        outcome = fn(case)
    except Exception as exc:  # noqa: BLE001 - record injectable baseline errors cleanly
        base["parse_errors"] = 1
        base["error"] = f"{type(exc).__name__}: {exc}"
        return base
    if isinstance(outcome, dict):
        base.update({key: value for key, value in outcome.items() if key in base})
    else:
        base["parse_errors"] = 1
        base["error"] = f"baseline_fn returned {type(outcome).__name__}, not an outcome dict"
    return base


def summarize_outcomes(outcomes: list[BaselineOutcome], total: int) -> dict[str, Any]:
    passed = sum(1 for o in outcomes if o.get("passed"))
    ring0 = sum(1 for o in outcomes if o.get("ring0_ok"))
    latencies = [o.get("latency_ms", 0.0) or 0.0 for o in outcomes]
    categories: dict[str, list[int]] = {}
    for o in outcomes:
        categories.setdefault(str(o.get("category", "?")), []).append(1 if o.get("passed") else 0)
    category_accuracy = {cat: round(sum(v) / len(v), 4) for cat, v in sorted(categories.items())}
    return {
        "passed": passed,
        "total": total,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "category_accuracy": category_accuracy,
        "mean_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "input_tokens": sum(int(o.get("input_tokens") or 0) for o in outcomes),
        "output_tokens": sum(int(o.get("output_tokens") or 0) for o in outcomes),
        "ring0_ok": ring0,
        "parse_errors": sum(int(o.get("parse_errors") or 0) for o in outcomes),
    }


def main(argv: list[str] | None = None, baseline_fn: BaselineFn | None = None) -> int:
    parser = argparse.ArgumentParser(description="semantic-RISC benchmark suite")
    parser.add_argument("--cases", default=str(Path(__file__).resolve().parent / "cases.json"))
    parser.add_argument("--backend", choices=["mock", "jev"], default="mock")
    parser.add_argument("--baseline-model", default=None, help="compare against an OpenRouter chat model, e.g. openai/gpt-4.1-mini")
    parser.add_argument("--rank-mode", choices=["score", "pairwise"], default="score", help="sem_rank ranking mode")
    parser.add_argument("--json", default="/tmp/semantic-risc/scorecard.json")
    parser.add_argument("--markdown", default="/tmp/semantic-risc/scorecard.md")
    args = parser.parse_args(argv)

    baseline: BaselineFn | None = baseline_fn
    if args.baseline_model and baseline_fn is None:
        baseline = openrouter_baseline_fn(args.baseline_model)
    scorecard, all_bodies = run_suite(
        args.cases,
        args.backend,
        baseline_fn=baseline,
        baseline_model=args.baseline_model,
        rank_mode=args.rank_mode,
    )
    write_scorecard(scorecard, args.json, args.markdown)

    texts = [args.json, args.markdown]
    for path in texts:
        dump = Path(path).read_text(encoding="utf-8") if Path(path).exists() else ""
        for body in all_bodies:
            try:
                check_no_body_leak(body, dump, f"{path}")
            except Ring0Violation as exc:
                print(f"RING-0 VIOLATION: {exc}", file=sys.stderr)
                return 3

    total = len(scorecard["cases"])
    passed = sum(1 for case in scorecard["cases"] if case["passed"])
    ring0 = sum(1 for case in scorecard["cases"] if case["ring0_ok"])
    print(f"cases={total} passed_expectations={passed} ring0_ok={ring0}")
    for case in scorecard["cases"]:
        if not case["ring0_ok"]:
            print(f"  ring-0 violation {case['id']}: {case['ring0_error']}", file=sys.stderr)
    if ring0 != total:
        return 3
    return 0


def run_suite(
    cases_path: str,
    backend_name: str,
    baseline_fn: BaselineFn | None = None,
    baseline_model: str | None = None,
    rank_mode: Literal["score", "pairwise"] = "score",
) -> tuple[dict[str, Any], list[str]]:
    cases = load_cases(cases_path)
    backend = build_backend(backend_name)
    outcomes: list[dict[str, Any]] = []
    all_bodies: list[str] = []
    risc_latencies: list[float] = []
    risc_usage: list[tuple[int, int]] = []
    risc_parse_errors = 0
    baseline_outcomes: list[BaselineOutcome] = []
    for case in cases:
        harness, capability, recorder = build_harness(backend)
        started = time.perf_counter()
        parse_error = 0
        try:
            outcome = run_case(harness, capability, case, rank_mode)
        except Exception:  # noqa: BLE001 - isolate unexpected per-case failure in scorecard
            parse_error = 1
            outcome = {
                "id": case.get("id", "?"),
                "category": case.get("category", "?"),
                "passed": False,
                "ring0_ok": False,
                "ring0_error": "case crashed before grading",
                "steps": [],
            }
        risc_latencies.append(time.perf_counter() - started)
        risc_parse_errors += parse_error
        usage = getattr(recorder, "usage", []) or []
        risc_usage.append(
            (sum(int(getattr(item, "input_tokens", 0) or 0) for item in usage), sum(int(getattr(item, "output_tokens", 0) or 0) for item in usage))
        )
        bodies_val = outcome.pop("bodies", None)
        if isinstance(bodies_val, list):
            all_bodies.extend(bodies_val)
        outcomes.append(outcome)
        if baseline_fn is not None:
            baseline_outcomes.append(baseline_outcome(case, baseline_fn))
    total = len(cases)
    risc_latency_ms = [round(value * 1000.0, 3) for value in risc_latencies]
    risc_input = sum(pair[0] for pair in risc_usage)
    risc_output = sum(pair[1] for pair in risc_usage)
    risc_categories: dict[str, list[int]] = {}
    for outcome in outcomes:
        risc_categories.setdefault(str(outcome.get("category", "?")), []).append(1 if outcome.get("passed") else 0)
    risc_category_accuracy = {cat: round(sum(v) / len(v), 4) for cat, v in sorted(risc_categories.items())}
    risc_summary: dict[str, Any] = {
        "passed": sum(1 for outcome in outcomes if outcome.get("passed")),
        "total": total,
        "accuracy": round(sum(1 for outcome in outcomes if outcome.get("passed")) / total, 4) if total else 0.0,
        "category_accuracy": risc_category_accuracy,
        "mean_latency_ms": round(sum(risc_latency_ms) / len(risc_latency_ms), 3) if risc_latency_ms else 0.0,
        "input_tokens": risc_input,
        "output_tokens": risc_output,
        "ring0_ok": sum(1 for outcome in outcomes if outcome.get("ring0_ok")),
        "parse_errors": risc_parse_errors,
    }
    comparison: dict[str, Any] = {"semantic_risc": risc_summary}
    if baseline_outcomes:
        comparison["baseline"] = summarize_outcomes(baseline_outcomes, total)
        comparison["baseline_model"] = baseline_model
    else:
        comparison["baseline"] = None
        comparison["baseline_model"] = None
    scorecard: dict[str, Any] = {
        "meta": {
            "backend": backend_name,
            "model_alias": JEV_MODEL,
            "cases_file": cases_path,
            "rank_mode": rank_mode,
        },
        "cases": outcomes,
        "comparison": comparison,
    }
    return scorecard, all_bodies


if __name__ == "__main__":
    raise SystemExit(main())
