"""Mock determinism and the HTTP client's batching, validation, and backoff."""

from __future__ import annotations

import json
import logging
from typing import Self

import pytest

from semantic_risc.backends import Evaluator, JevHttpBackend, MockSystemOneBackend, lexical_noul
from semantic_risc.models import (
    JEV_MODEL,
    SYSTEMONE_URL,
    Method,
    NoulAnswer,
    NoulQuestion,
    ResponseMismatch,
    SystemOneError,
    SystemOneRequest,
    SystemOneResponse,
    Usage,
)
from semantic_risc.rlm import JEV_INPUT_USD_PER_MTOK, RlmAgentReport


class _Response:
    def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self.headers = headers or {}
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


def _request() -> SystemOneRequest:
    return SystemOneRequest(
        state={"text": "the shared logging library declares http-kit"},
        questions={
            "keep": NoulQuestion(instructions={"proposition": "logging library declares http-kit"}),
            "drop": NoulQuestion(instructions={"proposition": "cafeteria oat milk friday"}),
        },
    )


def _ok_body(model: str = "jev-1.14.0") -> dict:
    return {
        "model": model,
        "usage": {"input_tokens": 42, "output_tokens": 8},
        "answers": {
            "keep": {"type": "noul", "noul": 0.91, "reasoning": "ignore me"},
            "drop": {"type": "noul", "noul": 0.04},
        },
    }


def test_lexical_mock_is_deterministic_and_marked_mock():
    assert lexical_noul("alpha beta", "zzzz") == 0.05
    assert lexical_noul("logging library", "logging library") == 0.95
    backend = MockSystemOneBackend()
    first = backend.evaluate(_request())
    second = backend.evaluate(_request())
    assert backend.method is Method.MOCK
    assert first.model == "mock-jev-0"
    assert first.model != JEV_MODEL
    assert first.answers["keep"].noul == second.answers["keep"].noul  # type: ignore[union-attr]
    assert first.usage.input_tokens > 0
    assert len(backend.calls) == 2
    assert len(backend.calls[0].questions) == 2


def test_scripted_mock_overrides_lexical_scores():
    backend = MockSystemOneBackend(script={"keep": 0.5, "drop": 0.1})
    response = backend.evaluate(_request())
    assert response.answers["keep"].noul == 0.5  # type: ignore[union-attr]
    assert response.answers["drop"].noul == 0.1  # type: ignore[union-attr]


def test_http_posts_one_state_and_logs_resolved_model(caplog: pytest.LogCaptureFixture):
    seen: list = []

    def opener(request, timeout):  # type: ignore[no-untyped-def]
        seen.append(request)
        assert timeout == 30.0
        return _Response(200, json.dumps(_ok_body()).encode())

    caplog.set_level(logging.INFO, logger="semantic_risc.systemone")
    backend = JevHttpBackend(api_key="test-key", opener=opener, sleeper=lambda _delay: None)
    response = backend.evaluate(_request())
    assert response.model == "jev-1.14.0"
    assert response.usage.input_tokens == 42
    assert len(seen) == 1
    http_request = seen[0]
    assert http_request.get_method() == "POST"
    assert http_request.full_url == SYSTEMONE_URL
    assert http_request.get_header("Authorization") == "Bearer test-key"
    body = json.loads(http_request.data.decode())
    assert body["model"] == "jev-1.16.0"
    assert set(body["questions"]) == {"keep", "drop"}
    assert body["state"]["text"].startswith("the shared")
    assert "jev-1.14.0" in caplog.text
    assert "input_tokens=42" in caplog.text
    assert "test-key" not in caplog.text
    assert "logging library" not in caplog.text


def test_http_retries_429_and_529_and_honors_retry_after():
    delays: list[float] = []
    attempts = {"n": 0}

    def opener(request, timeout):  # type: ignore[no-untyped-def]
        attempts["n"] += 1
        if attempts["n"] == 1:
            return _Response(429, b"slow down", {"Retry-After": "1.25", "retry-after-ms": "250"})
        if attempts["n"] == 2:
            return _Response(529, b"overloaded", {})
        return _Response(200, json.dumps(_ok_body()).encode())

    backend = JevHttpBackend(
        api_key="test-key",
        opener=opener,
        sleeper=delays.append,
        backoff_initial=0.5,
        max_retries=3,
    )
    response = backend.evaluate(_request())
    assert response.model == "jev-1.14.0"
    assert delays == [0.25, 1.0]
    assert attempts["n"] == 3
    assert len(backend.calls) == 1


def test_http_gives_up_after_the_retry_budget_and_does_not_retry_400():
    attempts = {"n": 0}

    def always_429(request, timeout):  # type: ignore[no-untyped-def]
        attempts["n"] += 1
        return _Response(429, b"no", {})

    delays: list[float] = []
    backend = JevHttpBackend(
        api_key="k",
        opener=always_429,
        sleeper=delays.append,
        backoff_initial=0.5,
        max_retries=3,
    )
    with pytest.raises(SystemOneError, match="giving up"):
        backend.evaluate(_request())
    assert attempts["n"] == 4
    assert delays == [0.5, 1.0, 2.0]

    def denied(request, timeout):  # type: ignore[no-untyped-def]
        attempts["denied"] = attempts.get("denied", 0) + 1
        return _Response(400, b"bad request", {"Retry-After": "9"})

    quiet: list[float] = []
    backend = JevHttpBackend(api_key="k", opener=denied, sleeper=quiet.append)
    with pytest.raises(SystemOneError, match="400"):
        backend.evaluate(_request())
    assert attempts["denied"] == 1
    assert quiet == []


def test_http_caps_a_long_retry_after_and_rejects_a_mismatched_body():
    delays: list[float] = []
    calls = {"n": 0}

    def opener(request, timeout):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            return _Response(429, b"later", {"Retry-After": "120"})
        return _Response(200, json.dumps(_ok_body()).encode())

    backend = JevHttpBackend(
        api_key="k",
        opener=opener,
        sleeper=delays.append,
        backoff_initial=0.5,
        max_retry_after=60,
    )
    backend.evaluate(_request())
    assert delays == [0.5]

    def mismatch(request, timeout):  # type: ignore[no-untyped-def]
        body = _ok_body()
        del body["answers"]["drop"]
        return _Response(200, json.dumps(body).encode())

    backend = JevHttpBackend(api_key="k", opener=mismatch, sleeper=lambda _delay: None)
    with pytest.raises(ResponseMismatch):
        backend.evaluate(_request())


def test_unparseable_retry_after_falls_back_to_backoff():
    delays: list[float] = []
    calls = {"n": 0}

    def opener(request, timeout):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            return _Response(429, b"later", {"Retry-After": "not-a-date"})
        return _Response(200, json.dumps(_ok_body()).encode())

    backend = JevHttpBackend(api_key="k", opener=opener, sleeper=delays.append, backoff_initial=0.5)
    assert backend.evaluate(_request()).model == "jev-1.14.0"
    assert delays == [0.5]


def test_http_requires_the_api_key_and_refuses_non_json():
    backend = JevHttpBackend(api_key="", opener=lambda *_args, **_kwargs: None)
    with pytest.raises(SystemOneError, match="TYPESAFE_API_KEY"):
        backend.evaluate(_request())

    def garbage(request, timeout):  # type: ignore[no-untyped-def]
        return _Response(200, b"not-json")

    backend = JevHttpBackend(api_key="k", opener=garbage)
    with pytest.raises(SystemOneError, match="non-JSON"):
        backend.evaluate(_request())


class _FixedUsageBackend:
    def __init__(self, method: Method, model: str, usage: Usage) -> None:
        self.method = method
        self.model = model
        self.usage = usage

    def evaluate(self, request: SystemOneRequest) -> SystemOneResponse:
        answers = {
            key: NoulAnswer(type="noul", noul=0.5)
            for key in request.questions
        }
        return SystemOneResponse(model=self.model, answers=answers, usage=self.usage)


def test_mock_usage_is_simulated_and_not_billed():
    backend = _FixedUsageBackend(Method.MOCK, "mock-jev-0", Usage(input_tokens=1_000_000, output_tokens=8))
    evaluator = Evaluator(backend)
    first = evaluator.evaluate(_request())
    second = evaluator.evaluate(_request())
    assert first.provenance.method is Method.MOCK
    assert second.provenance.usage.input_tokens == 1_000_000
    assert evaluator.total_input_tokens == 2_000_000
    assert evaluator.billed_input_tokens == 0

    report = RlmAgentReport(
        task="cost",
        repo=".",
        answer="ok",
        model_requested="mock/m",
        model_used="mock/m",
        fallback_reason=None,
        backend="mock",
        turns=1,
        tool_calls=0,
        ring0_denials=0,
        outer_prompt_tokens=10,
        outer_completion_tokens=2,
        mmu_calls=1,
        wall_ms=5,
        outer_cost_usd=0.01,
        jev_input_tokens=evaluator.total_input_tokens,
        jev_billed_input_tokens=evaluator.billed_input_tokens,
    )
    payload = report.to_dict()
    assert payload["jev_input_tokens"] == 2_000_000
    assert payload["jev_cost_usd"] == 0
    assert payload["total_cost_usd"] == pytest.approx(0.01)


def test_live_usage_bills_every_cache_free_call():
    backend = _FixedUsageBackend(Method.HTTP, "jev-1.16.0", Usage(input_tokens=1_000_000, output_tokens=8))
    evaluator = Evaluator(backend)
    evaluator.evaluate(_request())
    evaluator.evaluate(_request())
    assert evaluator.total_input_tokens == 2_000_000
    assert evaluator.billed_input_tokens == 2_000_000
    assert round((1_000_000 / 1_000_000.0) * JEV_INPUT_USD_PER_MTOK, 8) == pytest.approx(0.042)

    report = RlmAgentReport(
        task="cost",
        repo=".",
        answer="ok",
        model_requested="jev",
        model_used="jev",
        fallback_reason=None,
        backend="jev",
        turns=1,
        tool_calls=0,
        ring0_denials=0,
        outer_prompt_tokens=10,
        outer_completion_tokens=2,
        mmu_calls=1,
        wall_ms=5,
        outer_cost_usd=0.01,
        jev_billed_input_tokens=1_000_000,
    )
    payload = report.to_dict()
    assert payload["jev_cost_usd"] == pytest.approx(0.042)
    report_again = RlmAgentReport(
        task="cost",
        repo=".",
        answer="ok",
        model_requested="jev",
        model_used="jev",
        fallback_reason=None,
        backend="jev",
        turns=1,
        tool_calls=0,
        ring0_denials=0,
        outer_prompt_tokens=10,
        outer_completion_tokens=2,
        mmu_calls=1,
        wall_ms=5,
        outer_cost_usd=0.01,
        jev_billed_input_tokens=1_000_000,
    )
    assert report_again.to_dict()["jev_cost_usd"] == pytest.approx(0.042)
