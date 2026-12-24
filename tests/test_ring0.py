"""Ring-0 allow and deny rules."""

from __future__ import annotations

import pytest

from semantic_risc.models import ISA_ACTIONS, Policy, Ring0Denied
from semantic_risc.ring0 import Ring0Gate


def _gate() -> Ring0Gate:
    return Ring0Gate(
        Policy(
            allow_actions=ISA_ACTIONS,
            deny_actions=frozenset({"sem_diff"}),
            allow_path_prefixes=("notes/", "docs/"),
            deny_path_prefixes=("secrets/",),
        )
    )


def test_issue_and_check_allow_a_narrow_capability():
    gate = _gate()
    capability = gate.issue({"sem_grep", "sem_slice"}, ("notes/",))
    gate.check(capability, "sem_grep", "notes/memo.md")
    gate.check(capability, "sem_slice", "notes/nested/file.md")


def test_deny_rules():
    gate = _gate()
    capability = gate.issue({"sem_grep", "sem_assert"}, ("notes/",))
    with pytest.raises(Ring0Denied, match="does not grant"):
        gate.check(capability, "sem_slice", "notes/a.md")
    with pytest.raises(Ring0Denied, match="denied action"):
        gate.issue({"sem_diff"}, ("notes/",))
    with pytest.raises(Ring0Denied, match="unknown"):
        gate.issue({"shell"}, ("notes/",))
    with pytest.raises(Ring0Denied, match="policy denies path"):
        gate.check(capability, "sem_grep", "secrets/token.txt")
    with pytest.raises(Ring0Denied, match="outside capability"):
        gate.check(capability, "sem_grep", "docs/guide.md")
    with pytest.raises(Ring0Denied, match="outside policy"):
        gate.check(capability, "sem_grep", "notes-secret/x.md")
    with pytest.raises(Ring0Denied, match="policy denies path"):
        gate.check(capability, "sem_grep", "notes/../secrets/token.txt")
    with pytest.raises(Ring0Denied, match="capability object"):
        gate.check("cap_forged", "sem_grep", "notes/a.md")  # type: ignore[arg-type]


def test_policy_cannot_name_an_opcode_outside_the_isa():
    with pytest.raises(Ring0Denied, match="outside the ISA"):
        Ring0Gate(Policy(allow_actions=frozenset({"shell"}), allow_path_prefixes=("notes/",)))
