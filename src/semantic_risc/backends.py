"""System One backends.

`MockSystemOneBackend` is a deterministic lexical stand-in. It is marked
`method="mock"` and resolves to `mock-jev-0`, never to `jev-latest`.

`JevHttpBackend` posts one state and its questions to TypeSafe. 429 and 529
retry with exponential backoff, and a `Retry-After` or `retry-after-ms`
header replaces that delay. Other statuses are not retried.

Both backends log the resolved `response.model` and `usage` and nothing else
from the body, so a secret sitting in `state` does not land in the log.
"""

from __future__ import annotations

import email.utils
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol

from semantic_risc.models import (
    JEV_MODEL,
    SYSTEMONE_URL,
    Answer,
    ChoiceAnswer,
    ChoiceQuestion,
    Evaluation,
    Method,
    NoulAnswer,
    Provenance,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneError,
    SystemOneRequest,
    SystemOneResponse,
    Usage,
    parse_answer,
    request_hash,
    validate_against_request,
)
from semantic_risc.ring0 import redact_request_secrets

logger = logging.getLogger("semantic_risc.systemone")

MOCK_RESOLVED_MODEL = "mock-jev-0"
RETRY_STATUSES = frozenset({429, 529})
_STOP = frozenset(
    ["a", "an", "the", "of", "to", "and", "or", "in", "on", "for", "is", "are", "was", "were", "be", "this", "that", "it", "its", "with", "from", "by", "as", "at"]
)
_TOKEN = re.compile(r"[a-z0-9]+")


class SystemOneBackend(Protocol):
    method: Method

    def evaluate(self, request: SystemOneRequest) -> SystemOneResponse:
        """Run one request. Implementations must not split questions into extra calls."""
        ...


def content_tokens(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.lower()) if token not in _STOP and len(token) > 2]


def lexical_noul(evidence: str, query: str) -> float:
    """Deterministic mock probability in ``[0.05, 0.95]``.

    ``ratio`` is the fraction of query content-tokens that occur in the
    evidence. ``0`` maps to ``0.05`` (reject), ``1`` maps to ``0.95`` (accept),
    and ``0.5`` maps to ``0.50`` (review) under the 0.7 / 0.3 bands.
    """

    query_tokens = content_tokens(query)
    if not query_tokens:
        return 0.5
    have = set(content_tokens(evidence))
    ratio = sum(1 for token in query_tokens if token in have) / len(query_tokens)
    return round(0.05 + 0.90 * ratio, 6)


def _blob(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _lookup_state(state: Any, key: str, item_id: str) -> str | None:
    if not isinstance(state, dict):
        return None
    table = state.get(key)
    if isinstance(table, dict) and item_id in table:
        return _blob(table[item_id])
    if isinstance(table, list):
        for entry in table:
            if isinstance(entry, dict) and entry.get("id") == item_id:
                return _blob(entry)
    return None


def _evidence_and_query(state: Any, instructions: Any) -> tuple[str, str]:
    if not isinstance(instructions, dict):
        return _blob(state), _blob(instructions)
    if "proposition" in instructions:
        return _blob(state), _blob(instructions["proposition"])
    query = (
        instructions.get("query")
        or instructions.get("intent")
        or instructions.get("criterion")
        or instructions.get("task")
        or ""
    )
    for key, table in (
        ("span_id", "spans"),
        ("entry_id", "catalog"),
        ("item_id", "items"),
        ("hunk_id", "hunks"),
    ):
        if key in instructions:
            found = _lookup_state(state, table, str(instructions[key]))
            if found is not None:
                return found, _blob(query)
    return _blob(state), _blob(query)


def _normalize_distribution(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values()) or 1.0
    raw = {key: weight / total for key, weight in weights.items()}
    rounded = {key: round(value, 6) for key, value in raw.items()}
    drift = round(1.0 - sum(rounded.values()), 6)
    winner = max(rounded, key=lambda key: (rounded[key], key))
    rounded[winner] = round(rounded[winner] + drift, 6)
    return rounded


def _lexical_answer(state: Any, question: Any) -> Answer:
    evidence, query = _evidence_and_query(state, question.instructions)
    if isinstance(question, ChoiceQuestion):
        weights: dict[str, float] = {}
        for label, description in question.criteria.items():
            weights[label] = lexical_noul(evidence, f"{label} {_blob(description or '')}")
        probabilities = _normalize_distribution(weights)
        choice = max(probabilities, key=lambda key: (probabilities[key], key))
        return ChoiceAnswer(
            type="choice",
            choice=choice,
            probabilities=probabilities,
            confidence=probabilities[choice],
        )
    if isinstance(question, ScoreQuestion):
        probability = lexical_noul(evidence, query)
        ratio = (probability - 0.05) / 0.90
        top = len(question.criteria) - 1
        score = round(max(0.0, min(float(top), ratio * top)), 6)
        low = int(score)
        high = min(top, low + 1)
        probabilities = {str(index): 0.0 for index in range(top + 1)}
        if low == high:
            probabilities[str(low)] = 1.0
        else:
            fraction = score - low
            probabilities[str(low)] = round(1.0 - fraction, 6)
            probabilities[str(high)] = round(fraction, 6)
            probabilities = _normalize_distribution(probabilities)
        legend = {
            str(index): level if isinstance(level, str) else _blob(level)
            for index, level in enumerate(question.criteria)
        }
        confidence = max(probabilities.values())
        return ScoreAnswer(
            type="score",
            score=score,
            legend=legend,
            probabilities=probabilities,
            confidence=confidence,
        )
    return NoulAnswer(type="noul", noul=lexical_noul(evidence, query))


def _answer_from_script(question: Any, value: Any) -> Answer:
    if isinstance(value, (int, float)) and question.type == "noul":
        return NoulAnswer(type="noul", noul=float(value))
    if isinstance(value, dict):
        return parse_answer(value)
    raise SystemOneError(f"mock script for {question.type} must be a float or an answer object")


def _estimate_usage(request: SystemOneRequest, answers: dict[str, Answer]) -> Usage:
    payload = request.model_dump(mode="json", exclude_none=True)
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return Usage(input_tokens=max(1, len(encoded) // 4), output_tokens=4 * len(answers))


def log_response(method: Method, response: SystemOneResponse) -> None:
    logger.info(
        "systemone method=%s alias=%s resolved_model=%s input_tokens=%s output_tokens=%s",
        method.value,
        JEV_MODEL,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
    )


class MockSystemOneBackend:
    """Offline backend. `method` is always `mock`. Same request, same answers."""

    method = Method.MOCK
    default_resolved_model = "mock-jev-0"

    def __init__(self, script: dict[str, Any] | None = None) -> None:
        self.script = dict(script or {})
        self.calls: list[SystemOneRequest] = []

    def evaluate(self, request: SystemOneRequest) -> SystemOneResponse:
        self.calls.append(request)
        answers: dict[str, Answer] = {}
        for key, question in request.questions.items():
            if key in self.script:
                answers[key] = _answer_from_script(question, self.script[key])
            else:
                answers[key] = _lexical_answer(request.state, question)
        response = SystemOneResponse(
            model=MOCK_RESOLVED_MODEL,
            answers=answers,
            usage=_estimate_usage(request, answers),
        )
        validate_against_request(request, response)
        log_response(self.method, response)
        return response


class _Retryable(SystemOneError):
    def __init__(self, status: int, retry_after: float | None, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.retry_after = retry_after


def _header(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    if hasattr(headers, "get"):
        value = headers.get(name)
        if value is None:
            value = headers.get(name.lower())
        if value is not None:
            return str(value)
    return None


def parse_retry_after(headers: Any, *, now: datetime | None = None) -> float | None:
    """Seconds to wait. `retry-after-ms` wins over `Retry-After`. `0` is a real delay.

    An unparseable header is treated as absent so the caller falls back to
    exponential backoff instead of failing the retry.
    """

    millis = _header(headers, "retry-after-ms")
    if millis is not None:
        try:
            return max(0.0, float(millis) / 1000.0)
        except ValueError:
            pass
    raw = _header(headers, "Retry-After")
    if raw is None:
        return None
    text = raw.strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        try:
            parsed = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        clock = now or datetime.now(UTC)
        return max(0.0, (parsed - clock).total_seconds())


class JevHttpBackend:
    """TypeSafe System One client. Sends `JEV_MODEL` and records `response.model`."""

    method = Method.HTTP

    def __init__(
        self,
        api_key: str | None = None,
        *,
        url: str = SYSTEMONE_URL,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_initial: float = 0.5,
        backoff_max: float = 8.0,
        max_retry_after: float = 60.0,
        opener: Callable[..., Any] | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = os.environ.get("TYPESAFE_API_KEY", "") if api_key is None else api_key
        self.url = url
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_initial = backoff_initial
        self.backoff_max = backoff_max
        self.max_retry_after = max_retry_after
        self.opener = opener or urllib.request.urlopen
        self.sleeper = sleeper
        self.calls: list[SystemOneRequest] = []

    def evaluate(self, request: SystemOneRequest) -> SystemOneResponse:
        if request.model != JEV_MODEL:
            raise SystemOneError(f"refusing to send model {request.model!r}; the alias is {JEV_MODEL}")
        if not self.api_key:
            raise SystemOneError("TYPESAFE_API_KEY is not set")
        self.calls.append(request)
        raw = canonical_body(request)
        attempt = 0
        while True:
            try:
                payload = self._post(raw)
                break
            except _Retryable as exc:
                if attempt >= self.max_retries:
                    raise SystemOneError(
                        f"giving up after {attempt + 1} attempts: {exc}"
                    ) from exc
                delay = self._delay(exc, attempt)
                self.sleeper(delay)
                attempt += 1
        try:
            response = SystemOneResponse.model_validate(payload)
        except Exception as exc:
            raise SystemOneError(f"Jev returned an unusable body: {exc}") from exc
        validate_against_request(request, response)
        log_response(self.method, response)
        return response

    def _delay(self, exc: _Retryable, attempt: int) -> float:
        if exc.retry_after is not None:
            if exc.retry_after > self.max_retry_after:
                return min(self.backoff_max, self.backoff_initial * (2**attempt))
            return exc.retry_after
        return min(self.backoff_max, self.backoff_initial * (2**attempt))

    def _post(self, raw: bytes) -> Any:
        http_request = urllib.request.Request(
            self.url,
            data=raw,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with self.opener(http_request, timeout=self.timeout) as response:
                body = response.read()
                status = getattr(response, "status", 200)
                headers = getattr(response, "headers", {})
        except urllib.error.HTTPError as exc:
            status = exc.code
            headers = exc.headers
            body = exc.read()
        except urllib.error.URLError as exc:
            raise SystemOneError(f"Jev request failed: {exc.reason}") from exc
        if status in RETRY_STATUSES:
            detail = body.decode("utf-8", errors="replace")[:300]
            raise _Retryable(status, parse_retry_after(headers), detail)
        if status >= 400:
            detail = body.decode("utf-8", errors="replace")[:300]
            raise SystemOneError(f"Jev HTTP {status}: {detail}")
        try:
            parsed = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemOneError("Jev returned non-JSON") from exc
        if not isinstance(parsed, dict):
            raise SystemOneError("Jev response is not an object")
        return parsed


def canonical_body(request: SystemOneRequest) -> bytes:
    payload = request.model_dump(mode="json", exclude_none=True)
    payload["model"] = JEV_MODEL
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


class Evaluator:
    """Redact secrets, call the backend, and pin the resolved model.

    A later response whose `model` differs is reported as `provenance_changed`.
    The pin moves to the new id so the session records the snapshot that ran.
    """

    def __init__(self, backend: SystemOneBackend) -> None:
        self.backend = backend
        self.pinned: str | None = None
        self._pin_lock = threading.Lock()
        self.total_input_tokens: int = 0
        self.billed_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.resolved_models: list[str] = []

    def _record_usage(self, *, resolved_model: str, usage: Usage) -> None:
        with self._pin_lock:
            self.total_input_tokens += int(usage.input_tokens)
            # Mock usage is simulated workload, not TypeSafe spend. Live calls bill every request.
            if self.backend.method is not Method.MOCK:
                self.billed_input_tokens += int(usage.input_tokens)
            self.total_output_tokens += int(usage.output_tokens)
            if resolved_model and resolved_model not in self.resolved_models:
                self.resolved_models.append(resolved_model)

    def evaluate(self, request: SystemOneRequest) -> Evaluation:
        request, _redactions = redact_request_secrets(request)
        digest = request_hash(request)
        # Network I/O executes outside any lock so parallel batch workers run concurrently.
        response = self.backend.evaluate(request)
        with self._pin_lock:
            changed = self.pinned is not None and response.model != self.pinned
            self.pinned = response.model
        self._record_usage(resolved_model=response.model, usage=response.usage)
        provenance = Provenance(
            alias=JEV_MODEL,
            resolved_model=response.model,
            method=self.backend.method,
            usage=response.usage,
        )
        return Evaluation(
            response=response,
            provenance=provenance,
            request_hash=digest,
            provenance_changed=changed,
        )
