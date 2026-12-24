"""Every opcode, batching, verbatim offsets, Ring-0, and the L1 projection."""

from __future__ import annotations

import json
from typing import ClassVar

import pytest

from semantic_risc.isa import (
    DIFF_CRITERIA,
    RANK_LEVELS,
    segment_paragraphs,
    segment_sentences,
)
from semantic_risc.models import (
    ISA_ACTIONS,
    NOUL_REJECT,
    Band,
    Capability,
    CodeModeError,
    Method,
    Policy,
    Ring0Denied,
    band_noul,
)
from semantic_risc.models import NOUL_ACCEPT as ACCEPT
from semantic_risc.ring0 import Ring0Gate
from tests.conftest import make_harness

MEMO = (
    "Services still install http-kit because the shared logging library declares that legacy dependency.\n"
    "\n"
    "Billing does not import http-kit. The payment service migrated last quarter.\n"
    "\n"
    "A single logging library is responsible for the remaining legacy http-kit dependency across dozens of services.\n"
)
QUERY = "logging library legacy http-kit dependency"
PROP_ACCEPT = "A single logging library is responsible for the remaining legacy http-kit dependency"
PROP_REVIEW = "cafeteria policy http-kit"
SENTINEL = "SENTINEL_TAIL_SHOULD_STAY_IN_RAM_AND_OUT_OF_L1_" + ("x" * 400)


def _address_keys(value: object, found: list[str] | None = None) -> list[str]:
    found = [] if found is None else found
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"start", "end", "offset", "left_start", "left_end", "right_start", "right_end"}:
                found.append(key)
            _address_keys(item, found)
    elif isinstance(value, list):
        for item in value:
            _address_keys(item, found)
    return found


def test_segmenter_offsets_are_verbatim_and_cover_paragraphs():
    text = "Alpha sentence. Beta is different!\n\nGamma ends here."
    paragraphs = segment_paragraphs(text)
    assert [paragraph.text for paragraph in paragraphs] == [
        "Alpha sentence. Beta is different!",
        "Gamma ends here.",
    ]
    sentences = segment_sentences(text)
    assert [(span.start, span.end, span.text) for span in sentences] == [
        (0, len("Alpha sentence."), "Alpha sentence."),
        (len("Alpha sentence. "), len("Alpha sentence. Beta is different!"), "Beta is different!"),
        (text.index("Gamma"), len(text), "Gamma ends here."),
    ]
    for span in sentences:
        assert text[span.start : span.end] == span.text
    assert segment_sentences("") == []
    assert segment_sentences("\n\n  \n") == []


def test_sem_grep_batches_one_request_and_bands_spans():
    harness, capability, backend = make_harness()
    handle = harness.store.put("notes/migration.md", MEMO)
    result = harness.sem_grep(capability, handle.id, QUERY)
    assert len(backend.calls) == 1
    request = backend.calls[0]
    assert request.model == "jev-1.16.0"
    sentences = segment_sentences(MEMO)
    assert set(request.questions) == {span.span_id for span in sentences}
    assert _address_keys(request.model_dump(mode="json")) == []
    by_id = {hit.span_id: hit for hit in (*result.hits, *result.review)}
    bands = {}
    for span in sentences:
        matched = [item for item in (*result.hits, *result.review) if item.span_id == span.span_id]
        if matched:
            bands[span.span_id] = matched[0].band
            assert MEMO[matched[0].start : matched[0].end] == span.text == matched[0].text
        else:
            bands[span.span_id] = Band.REJECT
    assert bands == {
        "s0": Band.ACCEPT,
        "s1": Band.REVIEW,
        "s2": Band.REJECT,
        "s3": Band.ACCEPT,
    }
    assert result.rejected_count == 1
    assert result.question_count == 4
    assert result.provenance is not None
    assert result.provenance.method is Method.MOCK
    assert result.provenance.resolved_model == "mock-jev-0"
    assert by_id["s0"].probability == pytest.approx(0.95)
    assert by_id["s1"].probability == pytest.approx(0.35)


def test_sem_slice_ignores_smuggled_offsets():
    text = "Alpha sentence. Beta is different!\n\nGamma ends here."

    class SmuggleBackend:
        method = Method.MOCK
        calls: ClassVar[list] = []

        def evaluate(self, request):  # type: ignore[no-untyped-def]
            self.calls.append(request)
            from semantic_risc.models import SystemOneResponse

            answers = {}
            for key in request.questions:
                noul = 0.99 if key == "s1" else 0.05
                answers[key] = {
                    "type": "noul",
                    "noul": noul,
                    "start": 0,
                    "end": 1,
                    "text": "SMUGGLED",
                }
            return SystemOneResponse.model_validate(
                {
                    "model": "mock-jev-0",
                    "usage": {"input_tokens": 5, "output_tokens": 2},
                    "answers": answers,
                }
            )

    harness, capability, _backend = make_harness()
    smuggle = SmuggleBackend()
    harness.backend = smuggle
    harness.evaluator.backend = smuggle  # type: ignore[assignment]
    handle = harness.store.put("notes/slice.md", text)
    result = harness.sem_slice(capability, handle.id, query="Beta different")
    assert len(smuggle.calls) == 1
    assert _address_keys(smuggle.calls[0].model_dump(mode="json")) == []
    assert len(result.pieces) == 1
    piece = result.pieces[0]
    assert piece.text == "Beta is different!"
    assert piece.text != "SMUGGLED"
    assert piece.start == text.index("Beta is different!")
    assert piece.start != 0
    assert text[piece.start : piece.end] == piece.text
    assert result.tier == "tier1"

    explicit = harness.sem_slice(capability, handle.id, start=piece.start, end=piece.end)
    assert explicit.tier == "tier0"
    assert explicit.question_count == 0
    assert explicit.pieces[0].text == "Beta is different!"
    assert len(smuggle.calls) == 1


def test_sem_assert_bands_and_decide_does_not_call_the_model():
    harness, capability, backend = make_harness(script={"p0": 0.7, "p1": 0.3, "p2": 0.5})
    handle = harness.store.put("notes/memo.md", MEMO)
    asserted = harness.sem_assert(
        capability,
        handle.id,
        ["supported claim", "unsupported claim", "unclear claim"],
    )
    assert len(backend.calls) == 1
    assert asserted.question_count == 3
    assert [item.band for item in asserted.assertions] == [Band.ACCEPT, Band.REJECT, Band.REVIEW]
    rejected = harness.decide(capability, "Ship the migration?", asserted)
    assert rejected.action == "reject"
    assert rejected.packet is None
    assert len(backend.calls) == 1
    harness2, capability2, backend2 = make_harness(script={"p0": 0.95, "p1": 0.5})
    handle2 = harness2.store.put("notes/memo.md", MEMO)
    mixed = harness2.sem_assert(capability2, handle2.id, [PROP_ACCEPT, PROP_REVIEW])
    decision = harness2.decide(capability2, "Is one logging library the cause?", mixed)
    assert decision.action == "escalate"
    assert decision.packet is not None
    assert decision.packet.review_ids == ("p1",)
    assert decision.packet.accept_ids == ("p0",)
    assert PROP_ACCEPT not in decision.packet.model_dump_json()
    assert MEMO not in decision.packet.model_dump_json()
    assert len(backend2.calls) == 1
    assert rejected.action == "reject"


def test_thresholds_are_applied_in_code_not_stored_as_the_answer():
    harness, capability, backend = make_harness(script={"p0": 0.5})
    handle = harness.store.put("notes/memo.md", "evidence")
    from semantic_risc import models

    first = harness.sem_assert(capability, handle.id, ["maybe"])
    assert first.assertions[0].band is Band.REVIEW
    original_accept, original_reject = models.NOUL_ACCEPT, models.NOUL_REJECT
    try:
        models.NOUL_ACCEPT = 0.4
        models.NOUL_REJECT = 0.2
        second = harness.sem_assert(capability, handle.id, ["maybe"])
    finally:
        models.NOUL_ACCEPT = original_accept
        models.NOUL_REJECT = original_reject
    assert second.assertions[0].probability == 0.5
    assert second.assertions[0].band is Band.ACCEPT
    assert first.assertions[0].band is Band.REVIEW
    assert len(backend.calls) == 2
    assert band_noul(0.5) is Band.REVIEW
    assert ACCEPT == 0.7 and NOUL_REJECT == 0.3


def test_ring0_denies_before_any_model_call_and_l1_omits_the_body():
    harness, capability, backend = make_harness(max_artifact_bytes=50)
    secret = harness.store.put("secrets/token.txt", "sk-live-do-not-leak")
    with pytest.raises(Ring0Denied):
        harness.sem_grep(capability, secret.id, "token")
    assert backend.calls == []
    denial = harness.trace.snapshot()[-1]
    assert denial.detail["denied"] is True
    assert "sk-live-do-not-leak" not in harness.trace.model_dump_json()

    huge = harness.store.put("notes/huge.md", "y" * 80)
    with pytest.raises(Ring0Denied, match="policy max"):
        harness.sem_grep(capability, huge.id, "yyyy")
    assert backend.calls == []


def test_l1_projection_drops_unselected_artifact_text():
    harness, capability, _backend = make_harness()
    body = MEMO + "\n\n" + SENTINEL + ".\n"
    handle = harness.store.put("notes/migration.md", body)
    harness.sem_grep(capability, handle.id, QUERY)
    harness.sem_slice(capability, handle.id, query=QUERY)
    asserted = harness.sem_assert(capability, handle.id, [PROP_ACCEPT, PROP_REVIEW])
    decision = harness.decide(capability, "Explain the legacy dependency", asserted)
    rendered = harness.trace.model_dump_json()
    assert SENTINEL not in rendered
    assert handle.id in rendered
    assert decision.action == "escalate"
    assert body not in rendered
    snap = harness.trace.snapshot()
    assert [entry.seq for entry in snap] == list(range(len(snap)))
    assert any(entry.op == "sem_grep" for entry in snap)
    assert any(entry.op == "decide" and entry.summary == "escalate" for entry in snap)


def test_sem_glob_is_one_request_and_keeps_the_tail_in_ram():
    harness, capability, backend = make_harness()
    tail = "SENTINEL_GLOB_TAIL"
    long_hit = ("logging library legacy http-kit dependency " * 20) + tail
    assert tail not in long_hit[:240]
    keep = harness.store.put("notes/migration.md", long_hit)
    skip = harness.store.put("notes/cafe.md", "The cafeteria serves oat milk on Fridays.")
    result = harness.sem_glob(capability, [keep.id, skip.id], QUERY)
    assert len(backend.calls) == 1
    assert result.question_count == 2
    state = json.dumps(backend.calls[0].model_dump(mode="json"))
    assert tail not in state
    assert {hit.handle_id for hit in result.hits} == {keep.id}
    assert {hit.handle_id for hit in result.rejected} == {skip.id}


def test_sem_diff_offsets_are_code_and_low_confidence_is_review():
    harness, capability, backend = make_harness(
        script={
            "h0": {
                "type": "choice",
                "choice": "semantic",
                "confidence": 0.91,
                "probabilities": {"semantic": 0.91, "cosmetic": 0.09},
            }
        }
    )
    left = harness.store.put("notes/left.md", "alpha\nbeta\n")
    right = harness.store.put("notes/right.md", "alpha\nBETA\n")
    result = harness.sem_diff(capability, left.id, right.id)
    assert len(backend.calls) == 1
    assert _address_keys(backend.calls[0].model_dump(mode="json")) == []
    assert len(result.hunks) == 1
    hunk = result.hunks[0]
    left_text = harness.store.get(left.id)
    right_text = harness.store.get(right.id)
    assert left_text[hunk.left_start : hunk.left_end] == hunk.left_text == "beta\n"
    assert right_text[hunk.right_start : hunk.right_end] == hunk.right_text == "BETA\n"
    assert hunk.kind == "semantic"
    assert hunk.band is Band.ACCEPT
    assert set(DIFF_CRITERIA) == {"semantic", "cosmetic"}

    same = harness.sem_diff(capability, left.id, left.id)
    assert same.hunks == ()
    assert same.question_count == 0
    assert len(backend.calls) == 1

    fuzzy, fuzzy_cap, fuzzy_backend = make_harness()
    a = fuzzy.store.put("notes/a.md", "alpha\nbeta\n")
    b = fuzzy.store.put("notes/b.md", "alpha\nbeta extra words\n")
    unclear = fuzzy.sem_diff(fuzzy_cap, a.id, b.id)
    assert unclear.hunks[0].kind is None
    assert unclear.hunks[0].band is Band.REVIEW
    assert len(fuzzy_backend.calls) == 1


def test_sem_rank_sorts_in_code_and_breaks_ties_by_handle():
    harness, capability, backend = make_harness()
    low = harness.store.put("notes/low.md", "The cafeteria serves oat milk.")
    high = harness.store.put("notes/high.md", "The logging library declares the legacy http-kit dependency.")
    result = harness.sem_rank(capability, [low.id, high.id], QUERY)
    assert len(backend.calls) == 1
    assert result.question_count == 2
    assert result.ranked[0].handle_id == high.id
    assert result.ranked[0].score > result.ranked[1].score
    assert len(RANK_LEVELS) == 4

    tied, tied_cap, tied_backend = make_harness(
        script={
            # Filled after we know ids: rebuilt below.
        }
    )
    first = tied.store.put("notes/a.md", "one")
    second = tied.store.put("notes/b.md", "two")
    legend = {str(index): level for index, level in enumerate(RANK_LEVELS)}
    probabilities = {"0": 0.0, "1": 1.0, "2": 0.0, "3": 0.0}
    answer = {
        "type": "score",
        "score": 1.0,
        "confidence": 1.0,
        "legend": legend,
        "probabilities": probabilities,
    }
    tied.backend.script = {"a0": answer, "a1": answer}  # type: ignore[attr-defined]
    ranked = tied.sem_rank(tied_cap, [second.id, first.id], "anything at all")
    assert [item.handle_id for item in ranked.ranked] == sorted([first.id, second.id])
    assert len(tied_backend.calls) == 1
    assert [item.score for item in ranked.ranked] == [1.0, 1.0]


def test_sem_rank_pairwise_tournament_ranks_by_copeland_expected_win():
    harness, capability, backend = make_harness()
    first = harness.store.put("notes/a.md", "alpha " * 60)
    second = harness.store.put("notes/b.md", "beta " * 60)
    third = harness.store.put("notes/c.md", "gamma " * 60)

    def choice_answer(label: str, left_p: float, confidence: float) -> dict:
        return {
            "type": "choice",
            "choice": label,
            "probabilities": {"left": left_p, "right": round(1.0 - left_p, 6)},
            "confidence": confidence,
        }

    backend.script = {
        "pair_0_1": choice_answer("left", 0.8, 0.9),
        "pair_0_2": choice_answer("left", 0.9, 0.85),
        "pair_1_2": choice_answer("right", 0.3, 0.95),
    }
    result = harness.sem_rank(capability, [first.id, second.id, third.id], "some criterion", mode="pairwise")
    assert len(backend.calls) == 1
    request = backend.calls[0]
    assert set(request.questions) == {"pair_0_1", "pair_0_2", "pair_1_2"}
    for question in request.questions.values():
        assert question.type == "choice"
        assert set(question.criteria) == {"left", "right"}
    wire = request.model_dump(mode="json")
    assert _address_keys(wire) == []
    assert first.id not in json.dumps(wire)
    assert second.id not in json.dumps(wire)
    assert third.id not in json.dumps(wire)
    state_items = wire["state"]["items"]
    assert set(state_items) == {"a0", "a1", "a2"}
    assert state_items["a0"]["excerpt"] == ("alpha " * 60)[:240]
    assert state_items["a1"]["excerpt"] == ("beta " * 60)[:240]
    assert state_items["a2"]["excerpt"] == ("gamma " * 60)[:240]
    assert result.question_count == 3
    by_handle = {item.handle_id: item for item in result.ranked}
    # x: (.8 + .9) / 2, y: (.2 + .3) / 2, z: (.1 + .7) / 2
    assert by_handle[first.id].score == pytest.approx(0.85)
    assert by_handle[second.id].score == pytest.approx(0.25)
    assert by_handle[third.id].score == pytest.approx(0.4)
    assert by_handle[first.id].confidence == pytest.approx((0.9 + 0.85) / 2)
    assert by_handle[second.id].confidence == pytest.approx((0.9 + 0.95) / 2)
    assert by_handle[third.id].confidence == pytest.approx((0.85 + 0.95) / 2)
    assert [item.handle_id for item in result.ranked] == [first.id, third.id, second.id]
    assert [item.path for item in result.ranked] == ["notes/a.md", "notes/c.md", "notes/b.md"]


def test_sem_rank_pairwise_breaks_score_ties_by_handle_id_ascending():
    harness, capability, backend = make_harness()
    first = harness.store.put("notes/a.md", "one")
    second = harness.store.put("notes/b.md", "two")
    dead_even = {
        "type": "choice",
        "choice": "left",
        "probabilities": {"left": 0.5, "right": 0.5},
        "confidence": 0.7,
    }
    backend.script = {"pair_0_1": dead_even}
    ranked = harness.sem_rank(capability, [second.id, first.id], "tie", mode="pairwise")
    assert [item.handle_id for item in ranked.ranked] == sorted([first.id, second.id])
    assert [item.score for item in ranked.ranked] == [0.5, 0.5]


def test_sem_rank_pairwise_four_handles_ask_one_question_per_pair():
    harness, capability, backend = make_harness()
    handles = [harness.store.put(f"notes/{name}.md", name).id for name in ("a", "b", "c", "d")]
    harness.sem_rank(capability, handles, "criterion", mode="pairwise")
    assert len(backend.calls) == 1
    assert set(backend.calls[0].questions) == {
        f"pair_{i}_{j}" for i in range(4) for j in range(i + 1, 4)
    }
    assert len(backend.calls[0].questions) == 6


def test_sem_rank_pairwise_single_handle_is_denied_before_any_model_call():
    harness, capability, backend = make_harness()
    handle = harness.store.put("notes/only.md", "only")
    with pytest.raises(Ring0Denied, match="at least two handles"):
        harness.sem_rank(capability, [handle.id], "criterion", mode="pairwise")
    assert backend.calls == []


def test_sem_rank_pairwise_ring0_denial_before_any_model_call():
    harness, capability, backend = make_harness()
    ok = harness.store.put("notes/ok.md", "fine")
    secret = harness.store.put("secrets/token.txt", "«redacted:sk-…»")
    with pytest.raises(Ring0Denied):
        harness.sem_rank(capability, [ok.id, secret.id], "criterion", mode="pairwise")
    assert backend.calls == []
    denial = harness.trace.snapshot()[-1]
    assert denial.detail["denied"] is True
    assert denial.op == "sem_rank"

    foreign_gate = Ring0Gate(Policy(allow_actions=ISA_ACTIONS, allow_path_prefixes=("notes/",)))
    foreign = foreign_gate.issue(ISA_ACTIONS, ("notes/",))
    with pytest.raises(Ring0Denied, match="not minted"):
        harness.sem_rank(foreign, [ok.id], "criterion", mode="pairwise")
    assert backend.calls == []

    narrow = harness.gate.issue({"sem_rank"}, ("notes/sub/",))
    with pytest.raises(Ring0Denied, match="outside capability"):
        harness.sem_rank(narrow, [ok.id], "criterion", mode="pairwise")
    assert backend.calls == []


def test_sem_rank_pairwise_rejects_duplicate_handle_ids():
    harness, capability, backend = make_harness()
    first = harness.store.put("notes/a.md", "one")
    second = harness.store.put("notes/b.md", "two")
    with pytest.raises(Ring0Denied, match="duplicate handle ids"):
        harness.sem_rank(capability, [second.id, first.id, second.id], "criterion", mode="pairwise")
    assert backend.calls == []


def test_sem_rank_pairwise_is_deterministic_and_request_hash_tracks_criterion():
    harness, capability, backend = make_harness()
    first = harness.store.put("notes/a.md", "alpha")
    second = harness.store.put("notes/b.md", "beta")
    third = harness.store.put("notes/c.md", "gamma")
    handles = [first.id, second.id, third.id]

    def run(criterion: str):
        return harness.sem_rank(capability, handles, criterion, mode="pairwise")

    first_result = run("same criterion")
    repeat = run("same criterion")
    assert len(backend.calls) == 2
    assert [item.handle_id for item in repeat.ranked] == [item.handle_id for item in first_result.ranked]
    other = run("different criterion")
    assert len(backend.calls) == 3
    assert other.request_hash != repeat.request_hash


def test_sem_rank_pairwise_ignores_smuggled_answer_offsets():
    harness, capability, _backend = make_harness()
    first = harness.store.put("notes/a.md", "alpha")
    second = harness.store.put("notes/b.md", "beta")

    class SmuggleChoiceBackend:
        method = Method.MOCK
        calls: ClassVar[list] = []

        def evaluate(self, request):  # type: ignore[no-untyped-def]
            self.calls.append(request)
            answers = {}
            for key in request.questions:
                answers[key] = {
                    "type": "choice",
                    "choice": "left",
                    "probabilities": {"left": 0.75, "right": 0.25},
                    "confidence": 0.8,
                    "start": 0,
                    "end": 1,
                    "offset": 7,
                    "left_start": 3,
                }
            from semantic_risc.models import SystemOneResponse

            return SystemOneResponse.model_validate(
                {
                    "model": "mock-jev-0",
                    "usage": {"input_tokens": 5, "output_tokens": 2},
                    "answers": answers,
                }
            )

    smuggle = SmuggleChoiceBackend()
    harness.backend = smuggle  # type: ignore[assignment]
    harness.evaluator.backend = smuggle  # type: ignore[assignment]
    result = harness.sem_rank(capability, [first.id, second.id], "criterion", mode="pairwise")
    assert len(smuggle.calls) == 1
    assert _address_keys(smuggle.calls[0].model_dump(mode="json")) == []
    assert result.question_count == 1
    assert [item.score for item in result.ranked] == [0.75, 0.25]
    assert result.ranked[0].handle_id == first.id


def test_sem_rank_score_mode_default_stays_backward_compatible():
    harness, capability, backend = make_harness()
    low = harness.store.put("notes/low.md", "The cafeteria serves oat milk.")
    high = harness.store.put("notes/high.md", "The logging library declares the legacy http-kit dependency.")
    result = harness.sem_rank(capability, [low.id, high.id], QUERY)
    assert result.ranked[0].handle_id == high.id
    assert len(backend.calls) == 1
    score_question = backend.calls[0].questions["a1"]
    assert score_question.type == "score"
    explicit = harness.sem_rank(capability, [low.id, high.id], QUERY, mode="score")
    assert [item.handle_id for item in explicit.ranked] == [item.handle_id for item in result.ranked]


def test_sem_cluster_keeps_a_code_owned_unassigned_bucket():
    harness, capability, _backend = make_harness()
    bug = harness.store.put("notes/bug.md", "The export button crashes Safari.")
    other = harness.store.put("notes/menu.md", "Oat milk is available on Fridays.")
    labels = {"bug": "A software defect", "docs": "Documentation or a how-to"}
    peaked = {
        "type": "choice",
        "choice": "bug",
        "confidence": 0.92,
        "probabilities": {"bug": 0.92, "docs": 0.08},
    }
    harness.backend.script = {  # type: ignore[attr-defined]
        "a0__label": peaked,
        "a0__fit": 0.95,
        "a1__label": peaked,
        "a1__fit": 0.1,
    }
    result = harness.sem_cluster(capability, [bug.id, other.id], labels)
    assert len(harness.backend.calls) == 1  # type: ignore[attr-defined]
    assert result.question_count == 4
    assigned = {member.handle_id: member for member in result.members}
    assert assigned[bug.id].label == "bug"
    assert assigned[bug.id].fit_band is Band.ACCEPT
    assert assigned[other.id].label == "unassigned"
    assert assigned[other.id].fit_band is Band.REJECT
    with pytest.raises(Ring0Denied, match="unassigned"):
        harness.sem_cluster(capability, [bug.id], {"unassigned": "no", "bug": "yes"})


def test_code_mode_rejects_unknown_opcodes_and_runs_the_pipeline():
    harness, capability, backend = make_harness()
    handle = harness.store.put("notes/migration.md", MEMO)
    with pytest.raises(CodeModeError):
        harness.code_mode.run(capability, [{"op": "shell", "cmd": "cat secrets/token.txt"}])
    with pytest.raises(CodeModeError):
        harness.code_mode.run(
            capability,
            [{"op": "sem_grep", "handle": handle.id, "query": QUERY, "offset": 0}],
        )
    with pytest.raises(CodeModeError, match="earlier sem_assert"):
        harness.code_mode.run(capability, [{"op": "decide", "goal": "ship it"}])
    with pytest.raises(Ring0Denied):
        harness.code_mode.run("forged", [])  # type: ignore[arg-type]
    assert backend.calls == []

    outputs = harness.code_mode.run(
        capability,
        [
            {"op": "sem_grep", "handle": handle.id, "query": QUERY},
            {"op": "sem_slice", "handle": handle.id, "query": QUERY},
            {"op": "sem_assert", "handle": handle.id, "propositions": [PROP_ACCEPT, PROP_REVIEW]},
            {"op": "decide", "goal": "Is one logging library the cause?"},
        ],
    )
    assert outputs[0].hits
    assert all(MEMO[piece.start : piece.end] == piece.text for piece in outputs[1].pieces)
    assert outputs[3].action == "escalate"
    assert isinstance(capability, Capability)
    # grep, slice, assert: three model calls. decide is code.
    assert len(backend.calls) == 3
    for call in backend.calls:
        assert len(call.questions) >= 2
