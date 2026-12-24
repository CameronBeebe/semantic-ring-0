"""Tests for Ring-0 local content-level secret redaction at the wire boundary."""

from __future__ import annotations

from typing import Any

from semantic_risc.backends import MockSystemOneBackend
from semantic_risc.isa import Harness
from semantic_risc.models import (
    ISA_ACTIONS,
    NoulQuestion,
    Policy,
    SystemOneRequest,
    SystemOneResponse,
)
from semantic_risc.ram import L1Trace, RamStore
from semantic_risc.ring0 import Ring0Gate, redact_request_secrets, redact_secrets


class _WireSpyBackend(MockSystemOneBackend):
    def __init__(self) -> None:
        super().__init__()
        self.seen_requests: list[SystemOneRequest] = []

    def evaluate(self, request: SystemOneRequest) -> SystemOneResponse:
        self.seen_requests.append(request)
        return super().evaluate(request)


def test_redact_secrets_catches_major_token_families() -> None:
    sample = "OPENAI='sk-proj-1234567890abcdef1234567890'\nOPENROUTER='sk-or-v1-abcdef0123456789abcdef0123456789'\nAWS='AKIAIOSFODNN7EXAMPLE'\nGH='ghp_1234567890abcdefghij1234567890ab'\nSLACK='xoxb-1234567890-abcdef123456'\nAUTH='Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig'\n-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAtestkey\n-----END RSA PRIVATE KEY-----"
    sanitized, count = redact_secrets(sample)
    assert count == 7
    for literal in (
        "sk-proj-1234567890abcdef1234567890",
        "sk-or-v1-abcdef0123456789abcdef0123456789",
        "AKIAIOSFODNN7EXAMPLE",
        "ghp_1234567890abcdefghij1234567890ab",
        "xoxb-1234567890-abcdef123456",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
        "MIIEowIBAAKCAQEAtestkey",
    ):
        assert literal not in sanitized
    assert "[RING0_REDACTED:API_KEY]" in sanitized
    assert "[RING0_REDACTED:AWS_KEY]" in sanitized
    assert "[RING0_REDACTED:GITHUB_TOKEN]" in sanitized
    assert "[RING0_REDACTED:SLACK_TOKEN]" in sanitized
    assert "[RING0_REDACTED:BEARER_TOKEN]" in sanitized
    assert "[RING0_REDACTED:PRIVATE_KEY]" in sanitized


def test_clean_code_has_zero_false_redactions() -> None:
    clean = "def fetch_user(user_id: int) -> dict[str, str]:\n    return {'task-id': 'abc-123'}\n"
    sanitized, count = redact_secrets(clean)
    assert count == 0
    assert sanitized == clean


def test_harness_strips_hardcoded_secret_before_wire_across_opcodes() -> None:
    store = RamStore()
    trace = L1Trace()
    gate = Ring0Gate(Policy(allow_actions=ISA_ACTIONS, allow_path_prefixes=("src/",)))
    cap = gate.issue(ISA_ACTIONS, ("src/",))
    spy = _WireSpyBackend()
    harness = Harness(store, trace, gate, spy)

    secret_literal = "sk-or-v1-99887766554433221100aabbccddeeff"
    h = store.put("src/client.py", f"API_KEY = '{secret_literal}'\ndef ping(): return True\n")

    harness.sem_glob(cap, [h.id], "Calls external APIs", excerpt_strategy="structural")
    harness.sem_assert(cap, h.id, ["Contains no hardcoded credentials"])
    harness.sem_slice(cap, h.id, "API key definition")

    assert len(spy.seen_requests) == 3
    for req in spy.seen_requests:
        wire_dump = str(req.model_dump(mode="json"))
        assert secret_literal not in wire_dump
        assert "[RING0_REDACTED:API_KEY]" in wire_dump

    # RamStore itself remains verbatim and untouched.
    assert secret_literal in store.get(h.id)


def test_redact_request_secrets_noop_preserves_object() -> None:
    req = SystemOneRequest(
        state={"text": "hello world"},
        questions={"q0": NoulQuestion(instructions="Is it a greeting?")},
    )
    out, count = redact_request_secrets(req)
    assert count == 0
    assert out is req
    _: Any = out
