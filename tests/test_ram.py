"""RAM handles and the append-only L1 trace."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from semantic_risc.models import StoreError
from semantic_risc.ram import L1Trace, RamStore, norm_path


def test_handles_are_immutable_and_puts_do_not_overwrite():
    store = RamStore()
    first = store.put("notes/memo.md", "café")
    second = store.put("notes/memo.md", "café")
    assert first.id != second.id
    assert first.sha256 == second.sha256
    assert first.nchars == 4
    assert first.nbytes == len("café".encode())
    assert store.get(first.id) == "café"
    assert store.get(second.id) == "café"
    with pytest.raises(ValidationError):
        first.path = "secrets/memo.md"  # type: ignore[misc]
    with pytest.raises(StoreError):
        store.get("art_missing")


def test_norm_path_rejects_escape_and_collapses_dotdot():
    assert norm_path("notes/../notes/memo.md") == "notes/memo.md"
    assert norm_path(r"notes\memo.md") == "notes/memo.md"
    with pytest.raises(StoreError):
        norm_path("../secrets/token.txt")


def test_l1_trace_is_append_only_and_detached_from_caller_dicts():
    trace = L1Trace()
    detail = {"quote": "hello"}
    first = trace.append(op="sem_grep", summary="one", handle_ids=("art_a",), detail=detail)
    detail["quote"] = "mutated"
    snap = trace.snapshot()
    second = trace.append(op="decide", summary="accept", handle_ids=("art_a",))

    assert first.detail["quote"] == "hello"
    assert snap == (first,)
    assert trace.snapshot()[:1] == snap
    assert trace.snapshot()[0] is snap[0]
    assert trace.snapshot() is not snap
    assert [entry.seq for entry in trace.snapshot()] == [0, 1]
    assert second.seq == 1
    with pytest.raises(ValidationError):
        first.summary = "rewritten"  # type: ignore[misc]
    with pytest.raises(TypeError):
        trace.pop()
    with pytest.raises(TypeError):
        trace.clear()
    with pytest.raises(TypeError):
        trace[0] = first  # type: ignore[index]
