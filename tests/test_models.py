"""Pydantic contracts: closed requests, open frozen answers, band edges, mismatch."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from semantic_risc.models import (
    JEV_MODEL,
    NOUL_ACCEPT,
    NOUL_REJECT,
    Band,
    NoulAnswer,
    NoulQuestion,
    SystemOneRequest,
    SystemOneResponse,
    band_noul,
    validate_against_request,
)


def _request() -> SystemOneRequest:
    return SystemOneRequest(
        state="A short memo.",
        questions={
            "billing": NoulQuestion(instructions="Is this about billing?"),
            "urgent": NoulQuestion(instructions="Is this urgent?"),
        },
    )


def test_model_alias_is_the_only_request_model():
    assert JEV_MODEL == "jev-1.16.0"
    request = _request()
    assert request.model == "jev-1.16.0"
    with pytest.raises(ValidationError):
        SystemOneRequest.model_validate(
            {
                "model": "jev-1.14.0",
                "state": "x",
                "questions": {"q": {"type": "noul", "instructions": "Is it?"}},
            }
        )


def test_requests_forbid_unknown_fields():
    with pytest.raises(ValidationError):
        SystemOneRequest.model_validate(
            {
                "model": "jev-1.16.0",
                "state": "x",
                "questions": {"q": {"type": "noul", "instructions": "Is it?"}},
                "temperature": 0.2,
            }
        )
    with pytest.raises(ValidationError):
        NoulQuestion.model_validate(
            {"type": "noul", "instructions": "Is it?", "temperature": 1}
        )
    with pytest.raises(ValidationError):
        SystemOneRequest(state="x", questions={})


def test_answers_ignore_extras_and_are_frozen():
    answer = NoulAnswer.model_validate(
        {"type": "noul", "noul": 0.91, "start": 0, "end": 4, "text": "SMUGGLED", "reasoning": "because"}
    )
    assert answer.model_dump() == {"type": "noul", "noul": 0.91}
    assert not hasattr(answer, "start")
    with pytest.raises(ValidationError):
        answer.noul = 0.1  # type: ignore[misc]


def test_noul_bands_keep_an_explicit_review_interval():
    assert NOUL_ACCEPT == 0.7
    assert NOUL_REJECT == 0.3
    assert band_noul(1.0) is Band.ACCEPT
    assert band_noul(0.7) is Band.ACCEPT
    assert band_noul(0.699999) is Band.REVIEW
    assert band_noul(0.5) is Band.REVIEW
    assert band_noul(0.300001) is Band.REVIEW
    assert band_noul(0.3) is Band.REJECT
    assert band_noul(0.0) is Band.REJECT


def test_response_must_match_the_questions_that_were_sent():
    request = _request()
    usage = {"input_tokens": 10, "output_tokens": 2}
    ok = SystemOneResponse.model_validate(
        {
            "model": "jev-1.14.0",
            "usage": usage,
            "answers": {
                "billing": {"type": "noul", "noul": 0.2, "start": 5},
                "urgent": {"type": "noul", "noul": 0.8},
            },
        }
    )
    validate_against_request(request, ok)
    assert ok.model == "jev-1.14.0"
    assert ok.answers["billing"].model_dump() == {"type": "noul", "noul": 0.2}

    missing = SystemOneResponse.model_validate(
        {
            "model": "jev-1.14.0",
            "usage": usage,
            "answers": {"billing": {"type": "noul", "noul": 0.2}},
        }
    )
    with pytest.raises(Exception, match="missing"):
        validate_against_request(request, missing)

    extra = SystemOneResponse.model_validate(
        {
            "model": "jev-1.14.0",
            "usage": usage,
            "answers": {
                "billing": {"type": "noul", "noul": 0.2},
                "urgent": {"type": "noul", "noul": 0.8},
                "other": {"type": "noul", "noul": 0.1},
            },
        }
    )
    with pytest.raises(Exception, match="extra"):
        validate_against_request(request, extra)

    wrong_type = SystemOneResponse.model_validate(
        {
            "model": "jev-1.14.0",
            "usage": usage,
            "answers": {
                "billing": {
                    "type": "choice",
                    "choice": "yes",
                    "confidence": 1.0,
                    "probabilities": {"yes": 1.0, "no": 0.0},
                },
                "urgent": {"type": "noul", "noul": 0.8},
            },
        }
    )
    with pytest.raises(Exception, match="type"):
        validate_against_request(request, wrong_type)


def test_choice_distribution_must_cover_the_sent_criteria():
    request = SystemOneRequest(
        state="ticket",
        questions={
            "team": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {"billing": "money", "returns": "items"},
            }
        },
    )
    skewed = SystemOneResponse.model_validate(
        {
            "model": "jev-1.14.0",
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "answers": {
                "team": {
                    "type": "choice",
                    "choice": "billing",
                    "confidence": 0.4,
                    "probabilities": {"billing": 0.4, "returns": 0.1},
                }
            },
        }
    )
    with pytest.raises(Exception, match="sum"):
        validate_against_request(request, skewed)
