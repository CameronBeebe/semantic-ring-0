"""Offline tests for long-file excerpt strategies (head, structural, slice)."""

from __future__ import annotations

import pytest

from semantic_risc import Harness, L1Trace, RamStore, Ring0Gate
from semantic_risc.backends import MockSystemOneBackend
from semantic_risc.isa import _build_structural_excerpt
from semantic_risc.models import EXCERPT_CHARS, ISA_ACTIONS, Capability, Policy
from semantic_risc.ring0 import Ring0Denied


def _harness() -> tuple[Harness, Capability, RamStore, MockSystemOneBackend]:
    store = RamStore()
    gate = Ring0Gate(
        Policy(
            allow_actions=ISA_ACTIONS,
            allow_path_prefixes=("src/",),
            deny_path_prefixes=("secrets/",),
        )
    )
    backend = MockSystemOneBackend()
    harness = Harness(store, L1Trace(), gate, backend)
    cap = gate.issue(ISA_ACTIONS, ("src/",))
    return harness, cap, store, backend


def test_structural_excerpt_surfaces_late_imports_and_defs_past_240_chars() -> None:
    padding = "# " + ("documentation comment line.\n# " * 30)
    text = (
        padding
        + "\nimport urllib.request\n"
        + "def fetch_remote(url: str) -> bytes:\n"
        + "    return urllib.request.urlopen(url).read()\n"
    )
    assert len(text) > EXCERPT_CHARS
    assert "urllib.request" not in text[:EXCERPT_CHARS]
    excerpt = _build_structural_excerpt(text, max_chars=600)
    assert len(excerpt) <= 600
    assert "import urllib.request" in excerpt
    assert "def fetch_remote(url: str) -> bytes:" in excerpt


def test_criterion_guided_structural_excerpt_surfaces_late_evidence_in_huge_file() -> None:
    # Simulate a huge 100-def file where bare def headers would crowd out late IO lines.
    defs = "".join(f"def helper_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(120))
    late_io = "def send_webhook(url: str) -> bytes:\n    return urllib.request.urlopen(url).read()\n"
    huge = "# module header\nimport urllib.request\n" + defs + late_io
    assert len(huge) > 4000
    excerpt = _build_structural_excerpt(huge, max_chars=1200, query="urllib network urlopen")
    assert len(excerpt) <= 1200
    assert "ring0-stats:" in excerpt
    assert "urllib.request.urlopen(url)" in excerpt


def test_sem_glob_and_rank_structural_and_slice_see_past_240_chars() -> None:
    harness, cap, store, backend = _harness()
    padding = "# " + ("harmless banner comment.\n# " * 25)
    net_doc = store.put(
        "src/net.py",
        padding + "\nimport urllib.request\ndef call_http():\n    return urllib.request.urlopen('https://x')\n",
    )
    pure_doc = store.put("src/pure.py", padding + "\ndef add(a, b):\n    return a + b\n")

    harness.sem_glob(cap, [net_doc.id, pure_doc.id], "urllib request", excerpt_strategy="head")
    head_excerpt = backend.calls[-1].state["catalog"]["a0"]["excerpt"]
    assert "urllib.request" not in head_excerpt

    glob_struct = harness.sem_glob(cap, [net_doc.id, pure_doc.id], "urllib request", excerpt_strategy="structural")
    struct_excerpt = backend.calls[-1].state["catalog"]["a0"]["excerpt"]
    assert "urllib.request" in struct_excerpt
    assert any(h.handle_id == net_doc.id for h in (*glob_struct.hits, *glob_struct.review))

    rank_pair = harness.sem_rank(
        cap, [pure_doc.id, net_doc.id], "urllib http network", mode="pairwise", excerpt_strategy="structural"
    )
    assert len(rank_pair.ranked) == 2

    rank_slice = harness.sem_rank(
        cap, [pure_doc.id, net_doc.id], "urllib http network", mode="pairwise", excerpt_strategy="slice"
    )
    assert len(rank_slice.ranked) == 2
    assert rank_slice.provenance is not None
    assert rank_slice.provenance.resolved_model == "mock-jev-0"

    # Ring-0 denial still fires before any backend call even with slice strategy
    secret = store.put("secrets/key.env", "SECRET=123")
    calls_before = len(backend.calls)
    with pytest.raises(Ring0Denied):
        harness.sem_glob(cap, [secret.id], "secret", excerpt_strategy="slice")
    assert len(backend.calls) == calls_before
