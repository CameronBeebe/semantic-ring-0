"""Pydantic v2 contracts for semantic-RISC.

Requests that we build are closed (`extra="forbid"`). Answers that come back
from System One are open and immutable (`extra="ignore"`, `frozen=True`): a
model may attach extra fields, and none of them become addresses, offsets, or
capabilities.

The only model alias this harness sends is `JEV_MODEL`. The id a response
actually ran under is `response.model`, which is recorded on provenance.
Those two strings are not interchangeable.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

JEV_MODEL: Literal["jev-1.16.0"] = "jev-1.16.0"
SYSTEMONE_URL = "https://api.typesafe.ai/v1/systemone"

# Harness policy, not model output. ReAnchor may retune these offline; the
# running process reads the constants below and never a model-supplied cutoff.
NOUL_ACCEPT = 0.7
NOUL_REJECT = 0.3
# Choice and cluster labels are committed only at or above this confidence.
# Below it the code records `review` / `unassigned` and does not invent a label.
CHOICE_MIN_CONFIDENCE = 0.7

EXCERPT_CHARS = 240
TRACE_QUOTE_CHARS = 80

ISA_ACTIONS = frozenset(
    {
        "sem_grep",
        "sem_glob",
        "sem_slice",
        "sem_diff",
        "sem_rank",
        "sem_cluster",
        "sem_assert",
        "decide",
    }
)


class SemanticRiscError(Exception):
    """Base error for the harness."""


class ResponseMismatch(SemanticRiscError):
    """The System One payload does not match the questions that were sent."""


class SystemOneError(SemanticRiscError):
    """The System One call failed or returned a body we will not use."""


class Ring0Denied(SemanticRiscError):
    """Ring-0 refused an action, path, or schema."""


class CodeModeError(SemanticRiscError):
    """The Code Mode program is not an admitted opcode sequence."""


class StoreError(SemanticRiscError):
    """The RAM store has no such handle."""


class Band(str, Enum):
    ACCEPT = "accept"
    REJECT = "reject"
    REVIEW = "review"


class Method(str, Enum):
    MOCK = "mock"
    HTTP = "http"


def band_noul(probability: float) -> Band:
    """Map a Noul probability through the code-owned 0.7 / 0.3 policy.

    The open interval (0.3, 0.7) is `review`. It is not coerced to a bool.
    """

    if probability >= NOUL_ACCEPT:
        return Band.ACCEPT
    if probability <= NOUL_REJECT:
        return Band.REJECT
    return Band.REVIEW


Instruction = str | dict[str, Any] | list[Any]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Answer(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class NoulCriteria(_Request):
    true: Instruction | None = None
    false: Instruction | None = None


class NoulQuestion(_Request):
    type: Literal["noul"] = "noul"
    instructions: Instruction
    criteria: NoulCriteria | None = None


class ChoiceQuestion(_Request):
    type: Literal["choice"] = "choice"
    instructions: Instruction
    criteria: dict[str, Instruction | None] = Field(min_length=2)


class ScoreQuestion(_Request):
    type: Literal["score"] = "score"
    instructions: Instruction
    criteria: list[Instruction] = Field(min_length=2, max_length=10)


Question = Annotated[
    NoulQuestion | ChoiceQuestion | ScoreQuestion,
    Field(discriminator="type"),
]


class SystemOneRequest(_Request):
    """Wire body for `POST /v1/systemone`.

    `state` is the evidence every question sees. `questions` are independent
    and are evaluated together, in one request, against that state.
    """

    model: Literal["jev-1.16.0"] = JEV_MODEL
    state: Instruction
    questions: dict[str, Question] = Field(min_length=1)


class Usage(_Answer):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class NoulAnswer(_Answer):
    type: Literal["noul"]
    noul: float = Field(ge=0.0, le=1.0)


class ChoiceAnswer(_Answer):
    type: Literal["choice"]
    choice: str
    probabilities: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)


class ScoreAnswer(_Answer):
    type: Literal["score"]
    score: float
    legend: dict[str, Any]
    probabilities: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)


Answer = Annotated[
    NoulAnswer | ChoiceAnswer | ScoreAnswer,
    Field(discriminator="type"),
]
_ANSWER_ADAPTER: TypeAdapter[Answer] = TypeAdapter(Answer)


class SystemOneResponse(_Answer):
    """Parsed System One body. `model` is the resolved id, which may differ from `jev-latest`."""

    model: str = Field(min_length=1)
    answers: dict[str, Answer]
    usage: Usage


class Provenance(_Answer):
    alias: Literal["jev-1.16.0"] = JEV_MODEL
    resolved_model: str = Field(min_length=1)
    method: Method
    usage: Usage


class ArtifactHandle(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    sha256: str
    path: str
    media_type: str
    nbytes: int = Field(ge=0)
    nchars: int = Field(ge=0)


class TextSpan(_Request):
    """A span whose offsets were computed in Python.

    `text` is not a model quote. Callers check `source[start:end] == text`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    span_id: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str
    kind: Literal["paragraph", "sentence"]

    @model_validator(mode="after")
    def _length_matches(self) -> TextSpan:
        if self.end < self.start:
            raise ValueError("end is before start")
        if len(self.text) != self.end - self.start:
            raise ValueError("text length does not match offsets")
        return self


class Policy(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    allow_actions: frozenset[str]
    deny_actions: frozenset[str] = frozenset()
    allow_path_prefixes: tuple[str, ...]
    deny_path_prefixes: tuple[str, ...] = ()
    max_artifact_bytes: int = Field(default=1_000_000, ge=1)


class Capability(_Request):
    """An unforgeable grant minted by the host through Ring-0.

    A model string, a tool argument, or a Code Mode opcode cannot construct one.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    actions: frozenset[str]
    path_prefixes: tuple[str, ...]


class TraceEntry(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    seq: int = Field(ge=0)
    op: str
    handle_ids: tuple[str, ...] = ()
    summary: str
    band: Band | None = None
    provenance: Provenance | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class GrepHit(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    handle_id: str
    span_id: str
    start: int
    end: int
    text: str
    probability: float
    band: Band


class GrepResult(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    handle_id: str
    query: str
    hits: tuple[GrepHit, ...]
    review: tuple[GrepHit, ...]
    rejected_count: int
    provenance: Provenance | None
    request_hash: str | None
    question_count: int


class GlobHit(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    handle_id: str
    path: str
    probability: float
    band: Band


class GlobResult(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    intent: str
    hits: tuple[GlobHit, ...]
    review: tuple[GlobHit, ...]
    rejected: tuple[GlobHit, ...]
    provenance: Provenance | None
    request_hash: str | None
    question_count: int


class SlicePiece(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    handle_id: str
    span_id: str | None
    start: int
    end: int
    text: str
    probability: float | None = None
    band: Band | None = None


class SliceResult(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    handle_id: str
    pieces: tuple[SlicePiece, ...]
    review: tuple[SlicePiece, ...]
    provenance: Provenance | None
    request_hash: str | None
    question_count: int
    tier: Literal["tier0", "tier1"]


class DiffHunk(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    hunk_id: str
    left_start: int
    left_end: int
    right_start: int
    right_end: int
    left_text: str
    right_text: str
    kind: Literal["semantic", "cosmetic"] | None = None
    probability: float | None = None
    band: Band | None = None


class DiffResult(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    left_id: str
    right_id: str
    hunks: tuple[DiffHunk, ...]
    provenance: Provenance | None
    request_hash: str | None
    question_count: int


class RankItem(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    handle_id: str
    path: str
    score: float
    confidence: float


class RankResult(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    criterion: str
    ranked: tuple[RankItem, ...]
    provenance: Provenance | None
    request_hash: str | None
    question_count: int


class ClusterMember(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    handle_id: str
    path: str
    label: str
    fit_probability: float
    fit_band: Band
    choice_confidence: float


class ClusterResult(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    labels: tuple[str, ...]
    members: tuple[ClusterMember, ...]
    provenance: Provenance | None
    request_hash: str | None
    question_count: int


class Assertion(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    proposition: str
    probability: float
    band: Band


class AssertResult(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    handle_id: str
    assertions: tuple[Assertion, ...]
    provenance: Provenance | None
    request_hash: str | None
    question_count: int


class EscalationPacket(_Request):
    """The only object a Tier 2 model would be handed.

    Handle ids and bands. Not artifact bodies.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    goal: str
    handle_ids: tuple[str, ...]
    accept_ids: tuple[str, ...]
    reject_ids: tuple[str, ...]
    review_ids: tuple[str, ...]
    note: str = (
        "Tier 2 is not called in this prototype. "
        "This packet is the L1 view an escalation would append."
    )


class Decision(_Request):
    model_config = ConfigDict(extra="forbid", frozen=True)
    goal: str
    action: Literal["accept", "reject", "escalate"]
    packet: EscalationPacket | None = None


class Evaluation(_Answer):
    """One System One round-trip."""

    response: SystemOneResponse
    provenance: Provenance
    request_hash: str
    provenance_changed: bool = False


def quote(text: str, limit: int = TRACE_QUOTE_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _distribution_ok(probs: dict[str, float], expected: set[str]) -> str | None:
    if set(probs) != expected:
        return f"probability keys {sorted(probs)} != {sorted(expected)}"
    if any(not 0.0 <= value <= 1.0 for value in probs.values()):
        return "probability outside [0, 1]"
    if abs(sum(probs.values()) - 1.0) > 1e-3:
        return f"probabilities sum to {sum(probs.values())}, not 1"
    return None


def validate_against_request(request: SystemOneRequest, response: SystemOneResponse) -> None:
    """Reject a response whose answers are not exactly the questions we sent.

    Extra answer fields were already dropped by the answer models. This check
    is about identity and type: every question id comes back once, with the
    same primitive, and choice/score distributions cover the criteria we sent.
    """

    sent = set(request.questions)
    got = set(response.answers)
    if sent != got:
        missing = sorted(sent - got)
        extra = sorted(got - sent)
        raise ResponseMismatch(f"answer keys mismatch missing={missing} extra={extra}")
    for key, question in request.questions.items():
        answer = response.answers[key]
        if answer.type != question.type:
            raise ResponseMismatch(
                f"question {key} sent type {question.type} got {answer.type}"
            )
        if isinstance(question, ChoiceQuestion) and isinstance(answer, ChoiceAnswer):
            expected = set(question.criteria)
            problem = _distribution_ok(answer.probabilities, expected)
            if problem:
                raise ResponseMismatch(f"choice {key}: {problem}")
            if answer.choice not in expected:
                raise ResponseMismatch(f"choice {key}: {answer.choice!r} is not a criterion")
        if isinstance(question, ScoreQuestion) and isinstance(answer, ScoreAnswer):
            expected = {str(index) for index in range(len(question.criteria))}
            problem = _distribution_ok(answer.probabilities, expected)
            if problem:
                raise ResponseMismatch(f"score {key}: {problem}")
            top = len(question.criteria) - 1
            if not 0.0 <= answer.score <= top + 1e-6:
                raise ResponseMismatch(f"score {key}: {answer.score} outside 0..{top}")
            if set(map(str, answer.legend)) != expected:
                raise ResponseMismatch(f"score {key}: legend keys do not match levels")


def parse_answer(payload: Any) -> Answer:
    return _ANSWER_ADAPTER.validate_python(payload)


def canonical_request_json(request: SystemOneRequest) -> str:
    payload = request.model_dump(mode="json", exclude_none=True)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def request_hash(request: SystemOneRequest) -> str:
    """SHA-256 of the canonical request JSON. Question order does not change it."""
    return hashlib.sha256(canonical_request_json(request).encode("utf-8")).hexdigest()
