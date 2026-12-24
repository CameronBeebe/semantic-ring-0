"""Tests for full-ISA wire handle isolation."""

from __future__ import annotations

import json

from semantic_risc import Harness, L1Trace, RamStore, Ring0Gate
from semantic_risc.backends import MockSystemOneBackend
from semantic_risc.models import ISA_ACTIONS, Policy


def _make() -> tuple[Harness, object, RamStore, MockSystemOneBackend]:
    store = RamStore()
    gate = Ring0Gate(Policy(allow_actions=ISA_ACTIONS, allow_path_prefixes=("src/",)))
    backend = MockSystemOneBackend()
    harness = Harness(store, L1Trace(), gate, backend)
    cap = gate.issue(ISA_ACTIONS, ("src/",))
    return harness, cap, store, backend


def test_no_raw_handle_ids_leak_on_wire_across_all_opcodes() -> None:
    h1, cap1, store1, b1 = _make()
    a1 = store1.put("src/alpha.py", "Alpha uses urllib for HTTP requests.\nSecond line.")
    b_doc1 = store1.put("src/beta.py", "Beta performs local math only.\nNo IO.")
    h1.sem_grep(cap1, a1.id, "urllib")  # type: ignore[arg-type]
    h1.sem_glob(cap1, [a1.id, b_doc1.id], "HTTP requests")  # type: ignore[arg-type]
    h1.sem_slice(cap1, a1.id, query="urllib")  # type: ignore[arg-type]
    h1.sem_rank(cap1, [a1.id, b_doc1.id], "network surface", mode="score")  # type: ignore[arg-type]
    h1.sem_rank(cap1, [a1.id, b_doc1.id], "network surface", mode="pairwise")  # type: ignore[arg-type]
    h1.sem_cluster(cap1, [a1.id, b_doc1.id], {"net": "network", "math": "math"})  # type: ignore[arg-type]
    h1.sem_assert(cap1, a1.id, ["Uses urllib"])  # type: ignore[arg-type]

    for req in b1.calls:
        wire_json = json.dumps(req.model_dump(mode="json"))
        assert a1.id not in wire_json
        assert b_doc1.id not in wire_json
