"""Ring-0 / ISA invariants: gate ownership, address-key scoping, denial tracing, duplicate handles."""

from __future__ import annotations

from typing import Any

import pytest

from semantic_risc.isa import _request_address_keys
from semantic_risc.models import (
    ISA_ACTIONS,
    Capability,
    ChoiceQuestion,
    NoulQuestion,
    Policy,
    Ring0Denied,
    SystemOneRequest,
)
from semantic_risc.ring0 import Ring0Gate
from tests.conftest import make_harness

MEMO = "A single logging library is responsible for the remaining legacy http-kit dependency."


def _foreign_capability(actions=frozenset({"sem_grep"}), prefixes=("notes/",)) -> Capability:
    gate = Ring0Gate(
        Policy(allow_actions=ISA_ACTIONS, allow_path_prefixes=prefixes)
    )
    return gate.issue(actions, prefixes)


# ---------------------------------------------------------------- gate ownership


def test_check_accepts_only_capabilities_this_gate_minted():
    harness, capability, _backend = make_harness()
    handle = harness.store.put("notes/memo.md", MEMO)
    harness.gate.check(capability, "sem_grep", handle.path)
    # same fields, same id, manually constructed: still refused
    forged = Capability(
        id=capability.id, actions=capability.actions, path_prefixes=capability.path_prefixes
    )
    with pytest.raises(Ring0Denied, match="not minted by this gate"):
        harness.gate.check(forged, "sem_grep", handle.path)
    # minted by a different gate: refused on this gate
    foreign = _foreign_capability()
    with pytest.raises(Ring0Denied, match="not minted by this gate"):
        harness.gate.check(foreign, "sem_grep", handle.path)
    # and the foreign gate still accepts its own
    foreign_gate = Ring0Gate(
        Policy(allow_actions=ISA_ACTIONS, allow_path_prefixes=("notes/",))
    )
    own = foreign_gate.issue({"sem_grep"}, ("notes/",))
    foreign_gate.check(own, "sem_grep", "notes/memo.md")
    with pytest.raises(Ring0Denied, match="not minted by this gate"):
        harness.gate.check(own, "sem_grep", handle.path)


def test_ownership_check_stays_off_the_capability_model():
    assert set(Capability.model_fields) == {"id", "actions", "path_prefixes"}
    assert Capability.model_config["frozen"] is True


def test_opcodes_deny_a_foreign_capability_before_any_model_call():
    harness, _capability, backend = make_harness()
    handle = harness.store.put("notes/memo.md", MEMO)
    foreign = _foreign_capability(ISA_ACTIONS)
    with pytest.raises(Ring0Denied, match="not minted"):
        harness.sem_grep(foreign, handle.id, "logging")
    assert backend.calls == []
    with pytest.raises(Ring0Denied, match="did not mint"):
        harness.code_mode.run(foreign, [{"op": "sem_grep", "handle": handle.id, "query": "x"}])
    assert backend.calls == []


# ------------------------------------------------------- address-key scoping


def _noul(state: Any) -> SystemOneRequest:
    question = NoulQuestion(
        instructions={"task": "t"}, criteria={"true": "yes", "false": "no"}
    )
    return SystemOneRequest(state=state, questions={"s0": question})


def test_caller_labels_named_start_end_reach_the_model():
    harness, capability, backend = make_harness()
    bug = harness.store.put("notes/bug.md", "The export button crashes Safari.")
    other = harness.store.put("notes/menu.md", "Oat milk is available on Fridays.")
    labels = {"start": "A beginning", "end": "A finish", "offset": "An offset label"}
    peaked = {
        "type": "choice",
        "choice": "start",
        "confidence": 0.92,
        "probabilities": {"start": 0.92, "end": 0.08, "offset": 0.0},
    }
    harness.backend.script = {  # type: ignore[attr-defined]
        f"{bug.id}__label": peaked,
        f"{bug.id}__fit": 0.95,
        f"{other.id}__label": peaked,
        f"{other.id}__fit": 0.1,
    }
    result = harness.sem_cluster(capability, [bug.id, other.id], labels)
    assert len(backend.calls) == 1
    assert result.question_count == 4


def test_address_keys_in_state_metadata_spans_hunks_still_refused():
    state = {"spans": {"start": 0, "end": 5}, "hunks": {"h0": {"left_start": 1, "right_end": 2}}}
    offenders = _request_address_keys(_noul(state))
    assert sorted(offenders) == ["end", "left_start", "right_end", "start"]


def test_address_key_nested_under_a_caller_label_still_refused():
    question = ChoiceQuestion(
        instructions={"task": "t"},
        criteria={"start": {"offset": 1}, "end": "fine"},
    )
    request = SystemOneRequest(state={"labels": {"start": {"left_start": 1}}}, questions={"c0": question})
    offenders = _request_address_keys(request)
    assert sorted(offenders) == ["left_start", "offset"]


def test_address_key_as_state_metadata_key_not_a_label_map_still_refused():
    # a caller label named `start` does not launder a state metadata key
    question = ChoiceQuestion(instructions={"task": "t"}, criteria={"start": "A", "end": "B"})
    request = SystemOneRequest(state={"start": 3, "items": {"art_1": {"offset": 2}}}, questions={"c0": question})
    offenders = _request_address_keys(request)
    assert sorted(offenders) == ["offset", "start"]


# ------------------------------------------------------------- denial tracing


def test_decide_denial_appends_an_l1_entry():
    harness, capability, backend = make_harness(script={"p0": 0.95})
    handle = harness.store.put("notes/memo.md", MEMO)
    asserted = harness.sem_assert(capability, handle.id, ["supported claim"])
    foreign = _foreign_capability(ISA_ACTIONS)
    with pytest.raises(Ring0Denied):
        harness.decide(foreign, "Ship it?", asserted)
    assert len(backend.calls) == 1  # sem_assert only; decide never reached the model
    denial = harness.trace.snapshot()[-1]
    assert denial.op == "decide"
    assert denial.handle_ids == (asserted.handle_id,)
    assert denial.detail["denied"] is True
    assert denial.detail["path"] == handle.path
    assert "not minted" in denial.detail["reason"]
    assert MEMO not in harness.trace.model_dump_json()


def test_decide_path_denial_is_traced_with_the_reason():
    harness, capability, _backend = make_harness(script={"p0": 0.95})
    handle = harness.store.put("notes/memo.md", MEMO)
    asserted = harness.sem_assert(capability, handle.id, ["supported claim"])
    narrow = harness.gate.issue({"decide"}, ("notes/sub/",))
    with pytest.raises(Ring0Denied, match="outside capability"):
        harness.decide(narrow, "Ship it?", asserted)
    denial = harness.trace.snapshot()[-1]
    assert denial.op == "decide"
    assert denial.detail["denied"] is True
    assert "outside capability" in denial.detail["reason"]


def test_decide_empty_goal_denial_is_traced():
    harness, capability, _backend = make_harness(script={"p0": 0.95})
    handle = harness.store.put("notes/memo.md", MEMO)
    asserted = harness.sem_assert(capability, handle.id, ["supported claim"])
    with pytest.raises(Ring0Denied, match="decide goal"):
        harness.decide(capability, "   ", asserted)
    denial = harness.trace.snapshot()[-1]
    assert denial.op == "decide"
    assert denial.detail["denied"] is True


# --------------------------------------------------------- duplicate handles


def test_sem_glob_rejects_duplicate_handle_ids():
    harness, capability, backend = make_harness()
    first = harness.store.put("notes/a.md", "one")
    second = harness.store.put("notes/b.md", "two")
    with pytest.raises(Ring0Denied, match="duplicate handle ids"):
        harness.sem_glob(capability, [first.id, second.id, first.id], "intent")
    assert backend.calls == []
    harness.sem_glob(capability, [first.id, second.id], "intent")
    assert len(backend.calls) == 1


def test_sem_rank_rejects_duplicate_handle_ids():
    harness, capability, backend = make_harness()
    first = harness.store.put("notes/a.md", "one")
    second = harness.store.put("notes/b.md", "two")
    with pytest.raises(Ring0Denied, match="duplicate handle ids"):
        harness.sem_rank(capability, [second.id, first.id, second.id], "criterion")
    assert backend.calls == []
    harness.sem_rank(capability, [first.id, second.id], "criterion")
    assert len(backend.calls) == 1


def test_sem_cluster_rejects_duplicate_handle_ids():
    harness, capability, backend = make_harness()
    first = harness.store.put("notes/a.md", "one")
    second = harness.store.put("notes/b.md", "two")
    labels = {"bug": "defect", "docs": "how-to"}
    with pytest.raises(Ring0Denied, match="duplicate handle ids"):
        harness.sem_cluster(capability, [second.id, first.id, first.id], labels)
    assert backend.calls == []
    harness.sem_cluster(capability, [first.id, second.id], labels)
    assert len(backend.calls) == 1
