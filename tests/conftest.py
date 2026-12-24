"""Shared harness factory. Tests stay offline: the backend is the mock."""

from __future__ import annotations

from semantic_risc.backends import MockSystemOneBackend
from semantic_risc.isa import Harness
from semantic_risc.models import ISA_ACTIONS, Policy
from semantic_risc.ram import L1Trace, RamStore
from semantic_risc.ring0 import Ring0Gate


def make_harness(
    script: dict | None = None,
    *,
    allow_prefixes: tuple[str, ...] = ("notes/",),
    deny_prefixes: tuple[str, ...] = ("secrets/",),
    max_artifact_bytes: int = 1_000_000,
    actions: frozenset[str] | None = None,
):
    store = RamStore()
    trace = L1Trace()
    granted = actions if actions is not None else ISA_ACTIONS
    policy = Policy(
        allow_actions=granted,
        allow_path_prefixes=allow_prefixes,
        deny_path_prefixes=deny_prefixes,
        max_artifact_bytes=max_artifact_bytes,
    )
    gate = Ring0Gate(policy)
    capability = gate.issue(granted, allow_prefixes)
    backend = MockSystemOneBackend(script)
    harness = Harness(store, trace, gate, backend)
    return harness, capability, backend
