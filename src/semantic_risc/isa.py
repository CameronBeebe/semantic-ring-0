"""System One RISC instructions.

Every opcode goes through Ring-0 before any backend call. Questions that share
a state are packed into one `SystemOneRequest`. Character offsets are produced
by `segment_sentences` / `segment_paragraphs` (or by an explicit Tier-0 range)
and are never read back from a model field.

`decide` is Tier-0 composition of bands already in hand. It does not call Jev
and it does not call a frontier model. `escalate` builds the packet Tier 2
would see.
"""

from __future__ import annotations

import difflib
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter, model_validator

from semantic_risc.backends import Evaluator, SystemOneBackend
from semantic_risc.models import (
    CHOICE_MIN_CONFIDENCE,
    EXCERPT_CHARS,
    ISA_ACTIONS,
    Assertion,
    AssertResult,
    Band,
    Capability,
    ChoiceQuestion,
    ClusterMember,
    ClusterResult,
    CodeModeError,
    Decision,
    DiffHunk,
    DiffResult,
    EscalationPacket,
    Evaluation,
    GlobHit,
    GlobResult,
    GrepHit,
    GrepResult,
    NoulAnswer,
    NoulQuestion,
    RankItem,
    RankResult,
    Ring0Denied,
    ScoreQuestion,
    SemanticRiscError,
    SlicePiece,
    SliceResult,
    SystemOneRequest,
    TextSpan,
    Usage,
    _Request,
    band_noul,
    quote,
)
from semantic_risc.ram import L1Trace, RamStore
from semantic_risc.ring0 import Ring0Gate

_PARAGRAPH = re.compile(r"(?:[^\n]*\S[^\n]*(?:\n|$))+")
_ADDRESS_KEYS = frozenset(
    {"start", "end", "offset", "left_start", "left_end", "right_start", "right_end"}
)

_IMPORT_LINE = re.compile(r"^\s*(?:import\s+\S|from\s+\S+\s+import\s)")
_HEADER_LINE = re.compile(r"^\s*(?:class\s|def\s|async\s+def\s)")
_QUERY_TOKEN = re.compile(r"[a-z0-9_]{3,}")
_QUERY_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "which", "what", "does",
        "has", "have", "are", "was", "were", "into", "about", "more", "most", "largest",
        "python", "module", "file", "files", "code", "surface", "area", "defines", "performs",
    }
)
ExcerptStrategy = Literal["head", "structural", "slice"]


def _query_terms(query: str | None) -> tuple[str, ...]:
    if not query:
        return ()
    seen: list[str] = []
    for tok in _QUERY_TOKEN.findall(query.lower()):
        if tok in _QUERY_STOPWORDS or tok in seen:
            continue
        seen.append(tok)
    return tuple(seen)


def _build_structural_excerpt(text: str, max_chars: int = 2400, *, query: str | None = None) -> str:
    """Deterministic Ring-0 excerpt for long files. No model calls.

    If ``text`` fits in ``max_chars`` it is returned unchanged. Otherwise packs
    (within ``max_chars`` and in original file order): file head, ``import``
    lines, criterion-matching lines across the full file (when ``query`` is
    given, preceded by a compact Ring-0 match-density header), ``class``/``def``
    headers, and evenly sampled body lines.
    """

    if len(text) <= max_chars:
        return text
    lines = text.splitlines(keepends=True)
    if not lines:
        return ""
    terms = _query_terms(query)
    # Score every line against query terms once across the entire file.
    query_hits: list[tuple[int, int]] = []
    if terms:
        for index, line in enumerate(lines):
            low = line.lower()
            hits = sum(1 for term in terms if term in low)
            if hits > 0:
                query_hits.append((hits, index))

    stats_prefix = ""
    if terms:
        stats_prefix = (
            f"# [ring0-stats: lines={len(lines)} chars={len(text)} "
            f"query_matching_lines={len(query_hits)}]\n"
        )
    budget = max(0, max_chars - len(stats_prefix))
    chosen: set[int] = set()
    used = 0

    def _try_add(index: int, cap: int) -> bool:
        nonlocal used
        if index in chosen:
            return False
        ln = len(lines[index])
        if used + ln > cap:
            return False
        chosen.add(index)
        used += ln
        return True

    # 1. Compact file head (capped at 1/6 budget)
    head_cap = max(120, budget // 6)
    for index in range(len(lines)):
        if index > 0 and used + len(lines[index]) > head_cap:
            break
        if used + len(lines[index]) > budget:
            break
        chosen.add(index)
        used += len(lines[index])

    # 2. Imports anywhere in the file (capped so imports never starve body evidence)
    import_cap = min(budget, used + max(240, budget // 4))
    for index, line in enumerate(lines):
        if _IMPORT_LINE.match(line):
            _try_add(index, import_cap)

    # 3. Criterion-matching lines spread across the ENTIRE file (up to half budget)
    if query_hits:
        query_hits.sort(key=lambda pair: (-pair[0], pair[1]))
        match_cap = min(budget, used + max(400, budget // 2))
        # Deduplicate near-adjacent lines first so evidence spans the whole file.
        top_indices = [idx for _h, idx in query_hits]
        if len(top_indices) > 30:
            # Take highest-scoring plus evenly spaced matching lines across the full file.
            top_score = query_hits[0][0]
            best = [idx for h, idx in query_hits if h == top_score][:15]
            rest_sorted = sorted(idx for _h, idx in query_hits if idx not in set(best))
            step = max(1, len(rest_sorted) // 25)
            ordered_matches = best + rest_sorted[::step]
        else:
            ordered_matches = top_indices
        for index in ordered_matches:
            _try_add(index, match_cap)

    # 4. Declaration headers anywhere in the file
    for index, line in enumerate(lines):
        if _HEADER_LINE.match(line):
            _try_add(index, budget)

    # 5. Evenly sampled body lines with any remaining budget
    remaining = budget - used
    body = [index for index in range(len(lines)) if index not in chosen]
    if remaining > 0 and body:
        total = sum(len(lines[index]) for index in body)
        average = total / len(body)
        target = min(len(body), max(1, int(remaining // average)))
        if target >= len(body):
            picks = body
        elif target == 1:
            picks = [body[len(body) // 2]]
        else:
            picks = sorted({body[round(k * (len(body) - 1) / (target - 1))] for k in range(target)})
        for index in picks:
            _try_add(index, budget)

    return stats_prefix + "".join(lines[index] for index in sorted(chosen))


RANK_LEVELS = [
    "Does not satisfy the criterion.",
    "Touches the criterion only in passing.",
    "Partly satisfies the criterion.",
    "Clearly satisfies the criterion.",
]
DIFF_CRITERIA = {
    "semantic": "The change alters behavior, obligations, numbers, or meaning.",
    "cosmetic": "Formatting, comments, or wording that leaves meaning unchanged.",
}
UNASSIGNED = "unassigned"


def segment_paragraphs(text: str) -> list[TextSpan]:
    """Paragraphs split on blank lines. Offsets index the original string."""

    spans: list[TextSpan] = []
    for match in _PARAGRAPH.finditer(text):
        start, end = match.span()
        while end > start and text[end - 1] == "\n":
            end -= 1
        if start >= end:
            continue
        spans.append(
            TextSpan(
                span_id=f"p{len(spans)}",
                start=start,
                end=end,
                text=text[start:end],
                kind="paragraph",
            )
        )
    return spans


def _sentence_ranges(paragraph: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = 0
    index = 0
    limit = len(paragraph)
    while index < limit:
        if paragraph[index] in ".!?":
            end = index + 1
            while end < limit and paragraph[end] in ".!?":
                end += 1
            if end == limit or paragraph[end].isspace():
                cursor = start
                while cursor < end and paragraph[cursor].isspace():
                    cursor += 1
                if cursor < end:
                    ranges.append((cursor, end))
                start = end
                index = end
                continue
        index += 1
    if start < limit:
        cursor = start
        while cursor < limit and paragraph[cursor].isspace():
            cursor += 1
        if cursor < limit:
            ranges.append((cursor, limit))
    return ranges


def segment_sentences(text: str) -> list[TextSpan]:
    """Sentences inside paragraphs. `text[span.start:span.end] == span.text`."""

    spans: list[TextSpan] = []
    for paragraph in segment_paragraphs(text):
        for local_start, local_end in _sentence_ranges(paragraph.text):
            start = paragraph.start + local_start
            end = paragraph.start + local_end
            spans.append(
                TextSpan(
                    span_id=f"s{len(spans)}",
                    start=start,
                    end=end,
                    text=text[start:end],
                    kind="sentence",
                )
            )
    return spans


def _address_keys(value: Any, found: list[str] | None = None, skip: frozenset[str] = frozenset()) -> list[str]:
    found = [] if found is None else found
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _ADDRESS_KEYS and key not in skip:
                found.append(str(key))
            _address_keys(item, found)
    elif isinstance(value, list):
        for item in value:
            _address_keys(item, found)
    return found


def _request_address_keys(request: SystemOneRequest) -> list[str]:
    """Address keys anywhere in the wire body, except caller label names.

    Caller-supplied labels ride as dict keys in two places only: the choice
    criteria of each question and `state["labels"]`. A label named `start` or
    `end` is vocabulary there, not an offset, so those dicts' own keys are
    skipped. Everything else — state metadata, spans, hunks, question ids,
    nested values under a label — is still scanned, and an address key there
    is still refused.
    """
    caller: set[str] = set()
    for question in request.questions.values():
        if isinstance(question, ChoiceQuestion):
            caller.update(question.criteria)
    skip_names = _ADDRESS_KEYS & frozenset(caller)
    found: list[str] = []
    for question_id in request.questions:
        if question_id in _ADDRESS_KEYS:
            found.append(str(question_id))
    _scan_state(request.state, found, skip_names)
    for question in request.questions.values():
        dumped = question.model_dump(mode="json")
        criteria = dumped.pop("criteria", None) if isinstance(question, ChoiceQuestion) else None
        _address_keys(dumped, found)
        if isinstance(criteria, dict):
            _address_keys(criteria, found, frozenset(criteria) & skip_names)
    return found


def _scan_state(value: Any, found: list[str], skip_names: frozenset[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _ADDRESS_KEYS:
                found.append(str(key))
            if key == "labels" and isinstance(item, dict):
                _address_keys(item, found, frozenset(item) & skip_names)
            else:
                _scan_state(item, found, skip_names)
    elif isinstance(value, list):
        for item in value:
            _scan_state(item, found, skip_names)


def _require_text(value: str, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise Ring0Denied(f"{what} is empty")
    return value


def _reject_duplicate_handles(op: str, handles: list[str]) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for handle in handles:
        if handle in seen:
            duplicates.add(handle)
        seen.add(handle)
    if duplicates:
        raise Ring0Denied(f"{op} received duplicate handle ids: {sorted(duplicates)}")


class SemGrepOp(_Request):
    op: Literal["sem_grep"] = "sem_grep"
    handle: str
    query: str


class SemGlobOp(_Request):
    op: Literal["sem_glob"] = "sem_glob"
    handles: list[str] = Field(min_length=1)
    intent: str


class SemSliceOp(_Request):
    op: Literal["sem_slice"] = "sem_slice"
    handle: str
    query: str | None = None
    start: int | None = None
    end: int | None = None

    @model_validator(mode="after")
    def _one_mode(self) -> SemSliceOp:
        has_query = self.query is not None
        has_range = self.start is not None or self.end is not None
        if has_query and has_range:
            raise ValueError("sem_slice takes a query or a start/end range, not both")
        if not has_query and not has_range:
            raise ValueError("sem_slice requires a query or a start/end range")
        if has_range and (self.start is None or self.end is None):
            raise ValueError("sem_slice range requires both start and end")
        if self.start is not None and self.end is not None and self.end < self.start:
            raise ValueError("end is before start")
        return self


class SemDiffOp(_Request):
    op: Literal["sem_diff"] = "sem_diff"
    left: str
    right: str


class SemRankOp(_Request):
    op: Literal["sem_rank"] = "sem_rank"
    handles: list[str] = Field(min_length=1)
    criterion: str


class SemClusterOp(_Request):
    op: Literal["sem_cluster"] = "sem_cluster"
    handles: list[str] = Field(min_length=1)
    labels: dict[str, str] = Field(min_length=2)


class SemAssertOp(_Request):
    op: Literal["sem_assert"] = "sem_assert"
    handle: str
    propositions: list[str] = Field(min_length=1)


class DecideOp(_Request):
    op: Literal["decide"] = "decide"
    goal: str


Op = Annotated[
    SemGrepOp | SemGlobOp | SemSliceOp | SemDiffOp | SemRankOp | SemClusterOp | SemAssertOp | DecideOp,
    Field(discriminator="op"),
]
_OP_ADAPTER: TypeAdapter[Op] = TypeAdapter(Op)


def _line_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for line in text.splitlines(keepends=True):
        spans.append((start, start + len(line)))
        start += len(line)
    return spans


def _edge(spans: list[tuple[int, int]], index: int, length: int) -> int:
    if index >= len(spans):
        return length
    return spans[index][0]


class Harness:
    def __init__(
        self,
        store: RamStore,
        trace: L1Trace,
        gate: Ring0Gate,
        backend: SystemOneBackend,
        *,
        max_batch_workers: int = 4,
    ) -> None:
        self.store = store
        self.trace = trace
        self.gate = gate
        self.backend = backend
        self.evaluator = Evaluator(backend)
        self.max_batch_workers = max(1, int(max_batch_workers))
        self.code_mode = CodeMode(self)

    def _excerpt(
        self,
        capability: Capability,
        artifact: Any,
        text: str,
        strategy: ExcerptStrategy,
        query: str,
    ) -> str:
        if strategy == "head":
            return text[:EXCERPT_CHARS]
        if strategy == "structural":
            return _build_structural_excerpt(text, query=query)
        if strategy == "slice":
            if len(text) <= EXCERPT_CHARS:
                return text
            result = self.sem_slice(capability, artifact.id, query=query)
            accepted = [piece.text for piece in result.pieces]
            if accepted:
                return "\n".join(accepted)
            return _build_structural_excerpt(text, query=query)
        raise SemanticRiscError(f"unknown excerpt strategy: {strategy}")

    def sem_grep(
        self,
        capability: Capability,
        handle: str,
        query: str,
        *,
        max_batch_chars: int = 12000,
        max_batch_spans: int = 40,
    ) -> GrepResult:
        query = _require_text(query, "sem_grep query")
        if max_batch_chars < 1 or max_batch_spans < 1:
            raise Ring0Denied("sem_grep batch limits must be positive")
        artifact, text = self._open(capability, "sem_grep", handle)
        spans = segment_sentences(text)
        if not spans:
            result = GrepResult(
                handle_id=artifact.id,
                query=query,
                hits=(),
                review=(),
                rejected_count=0,
                provenance=None,
                request_hash=None,
                question_count=0,
            )
            self._trace("sem_grep", (artifact.id,), "no sentences", detail={"query": query})
            return result

        # Chunk long artifacts in Ring-0 so arbitrarily large files never exceed
        # the System-One token ceiling while preserving exact verbatim offsets.
        batches: list[list[Any]] = []
        current_batch: list[Any] = []
        current_chars = 0
        for span in spans:
            span_len = len(span.text)
            if current_batch and (
                current_chars + span_len > max_batch_chars or len(current_batch) >= max_batch_spans
            ):
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
            current_batch.append(span)
            current_chars += span_len
        if current_batch:
            batches.append(current_batch)

        hits: list[GrepHit] = []
        review: list[GrepHit] = []
        rejected = 0
        total_questions = 0
        total_in_tokens = 0
        total_out_tokens = 0
        first_eval = None

        batch_requests: list[SystemOneRequest] = []
        for batch_index, batch in enumerate(batches):
            if len(batches) == 1 and len(text) <= max_batch_chars:
                state: dict[str, Any] = {
                    "path": artifact.path,
                    "sha256": artifact.sha256,
                    "text": text,
                    "spans": {span.span_id: span.text for span in batch},
                }
            else:
                state = {
                    "path": artifact.path,
                    "sha256": artifact.sha256,
                    "batch_index": batch_index,
                    "batch_count": len(batches),
                    "spans": {span.span_id: span.text for span in batch},
                }
            questions = {
                span.span_id: NoulQuestion(
                    instructions={
                        "task": f"Does `spans.{span.span_id}` match the query?",
                        "query": query,
                        "span_id": span.span_id,
                    },
                    criteria={
                        "true": "The span is about the query.",
                        "false": "The span does not satisfy the query.",
                    },
                )
                for span in batch
            }
            batch_requests.append(SystemOneRequest(state=state, questions=questions))

        evaluations = self._evaluate_many(batch_requests)
        for batch, evaluation in zip(batches, evaluations, strict=True):
            if first_eval is None:
                first_eval = evaluation
            total_questions += len(batch)
            total_in_tokens += evaluation.provenance.usage.input_tokens
            total_out_tokens += evaluation.provenance.usage.output_tokens
            for span in batch:
                answer = evaluation.response.answers[span.span_id]
                if not isinstance(answer, NoulAnswer):
                    raise ResponseTypeError(span.span_id)
                self._verbatim(text, span.start, span.end, span.text)
                item = GrepHit(
                    handle_id=artifact.id,
                    span_id=span.span_id,
                    start=span.start,
                    end=span.end,
                    text=span.text,
                    probability=answer.noul,
                    band=band_noul(answer.noul),
                )
                if item.band is Band.ACCEPT:
                    hits.append(item)
                elif item.band is Band.REVIEW:
                    review.append(item)
                else:
                    rejected += 1

        assert first_eval is not None
        combined_provenance = first_eval.provenance.model_copy(
            update={
                "usage": first_eval.provenance.usage.model_copy(
                    update={"input_tokens": total_in_tokens, "output_tokens": total_out_tokens}
                )
            }
        )
        result = GrepResult(
            handle_id=artifact.id,
            query=query,
            hits=tuple(hits),
            review=tuple(review),
            rejected_count=rejected,
            provenance=combined_provenance,
            request_hash=first_eval.request_hash,
            question_count=total_questions,
        )
        self._trace(
            "sem_grep",
            (artifact.id,),
            f"{len(hits)} accept, {len(review)} review, {rejected} reject",
            band=_summary_band(hits, review, rejected),
            provenance=combined_provenance,
            detail={
                "question_count": total_questions,
                "batch_count": len(batches),
                "request_hash": first_eval.request_hash,
                "hits": [_hit_detail(hit) for hit in hits],
            },
        )
        return result

    def sem_glob(
        self,
        capability: Capability,
        handles: list[str],
        intent: str,
        *,
        excerpt_strategy: ExcerptStrategy = "head",
    ) -> GlobResult:
        _reject_duplicate_handles("sem_glob", handles)
        intent = _require_text(intent, "sem_glob intent")
        if not handles:
            raise Ring0Denied("sem_glob needs at least one handle")
        opened = [self._open(capability, "sem_glob", handle) for handle in handles]
        catalog = {
            f"a{index}": {
                "id": f"a{index}",
                "path": artifact.path,
                "sha256": artifact.sha256,
                "excerpt": self._excerpt(capability, artifact, text, excerpt_strategy, intent),
            }
            for index, (artifact, text) in enumerate(opened)
        }
        questions = {
            f"a{index}": NoulQuestion(
                instructions={
                    "task": f"Does `catalog.a{index}` match the intent?",
                    "query": intent,
                    "entry_id": f"a{index}",
                },
                criteria={
                    "true": "The artifact is in the set the intent names.",
                    "false": "The artifact is outside that set.",
                },
            )
            for index, (_artifact, _text) in enumerate(opened)
        }
        evaluation = self._evaluate(
            SystemOneRequest(
                state={"intent": intent, "catalog": catalog},
                questions=questions,
            )
        )
        hits: list[GlobHit] = []
        review: list[GlobHit] = []
        rejected: list[GlobHit] = []
        for index, (artifact, _text) in enumerate(opened):
            alias = f"a{index}"
            answer = evaluation.response.answers[alias]
            if not isinstance(answer, NoulAnswer):
                raise ResponseTypeError(alias)
            item = GlobHit(
                handle_id=artifact.id,
                path=artifact.path,
                probability=answer.noul,
                band=band_noul(answer.noul),
            )
            if item.band is Band.ACCEPT:
                hits.append(item)
            elif item.band is Band.REVIEW:
                review.append(item)
            else:
                rejected.append(item)
        result = GlobResult(
            intent=intent,
            hits=tuple(hits),
            review=tuple(review),
            rejected=tuple(rejected),
            provenance=evaluation.provenance,
            request_hash=evaluation.request_hash,
            question_count=len(questions),
        )
        self._trace(
            "sem_glob",
            tuple(artifact.id for artifact, _text in opened),
            f"{len(hits)} accept, {len(review)} review, {len(rejected)} reject",
            band=_summary_band(hits, review, len(rejected)),
            provenance=evaluation.provenance,
            detail={
                "question_count": len(questions),
                "intent": intent,
                "hits": [hit.handle_id for hit in hits],
            },
        )
        return result

    def sem_slice(
        self,
        capability: Capability,
        handle: str,
        query: str | None = None,
        start: int | None = None,
        end: int | None = None,
        *,
        max_batch_chars: int = 12000,
        max_batch_spans: int = 40,
    ) -> SliceResult:
        if query is not None and (start is not None or end is not None):
            raise Ring0Denied("sem_slice takes a query or a start/end range, not both")
        if query is None and (start is None or end is None):
            raise Ring0Denied("sem_slice requires a query or a start/end range")
        if max_batch_chars < 1 or max_batch_spans < 1:
            raise Ring0Denied("sem_slice batch limits must be positive")
        artifact, text = self._open(capability, "sem_slice", handle)
        if query is None:
            assert start is not None and end is not None
            if start < 0 or end > len(text) or end < start:
                raise Ring0Denied("sem_slice range is outside the artifact")
            piece_text = text[start:end]
            piece = SlicePiece(handle_id=artifact.id, span_id=None, start=start, end=end, text=piece_text)
            result = SliceResult(
                handle_id=artifact.id,
                pieces=(piece,),
                review=(),
                provenance=None,
                request_hash=None,
                question_count=0,
                tier="tier0",
            )
            self._trace(
                "sem_slice",
                (artifact.id,),
                f"tier0 [{start}:{end}]",
                detail={"tier": "tier0", "start": start, "end": end, "quote": quote(piece_text)},
            )
            return result
        query = _require_text(query, "sem_slice query")
        spans = segment_sentences(text)
        if not spans:
            result = SliceResult(
                handle_id=artifact.id,
                pieces=(),
                review=(),
                provenance=None,
                request_hash=None,
                question_count=0,
                tier="tier1",
            )
            self._trace("sem_slice", (artifact.id,), "no sentences", detail={"tier": "tier1"})
            return result

        # Partition spans into Ring-0-bounded batches so long production files
        # never exceed the System-One token ceiling while preserving exact
        # character offsets into the full RamStore artifact.
        batches: list[list[Any]] = []
        current_batch: list[Any] = []
        current_chars = 0
        for span in spans:
            span_len = len(span.text)
            if current_batch and (
                current_chars + span_len > max_batch_chars or len(current_batch) >= max_batch_spans
            ):
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
            current_batch.append(span)
            current_chars += span_len
        if current_batch:
            batches.append(current_batch)

        pieces: list[SlicePiece] = []
        review: list[SlicePiece] = []
        total_questions = 0
        total_in_tokens = 0
        total_out_tokens = 0
        first_eval = None
        last_eval = None

        batch_requests: list[SystemOneRequest] = []
        for batch_index, batch in enumerate(batches):
            questions = {
                span.span_id: NoulQuestion(
                    instructions={
                        "task": f"Should `spans.{span.span_id}` be kept for this slice?",
                        "query": query,
                        "span_id": span.span_id,
                    },
                    criteria={
                        "true": "The span belongs in the slice.",
                        "false": "The span does not belong in the slice.",
                    },
                )
                for span in batch
            }
            if len(batches) == 1:
                state: dict[str, Any] = {
                    "path": artifact.path,
                    "sha256": artifact.sha256,
                    "text": text,
                    "spans": {span.span_id: span.text for span in batch},
                }
            else:
                state = {
                    "path": artifact.path,
                    "sha256": artifact.sha256,
                    "batch_index": batch_index,
                    "batch_count": len(batches),
                    "spans": {span.span_id: span.text for span in batch},
                }
            batch_requests.append(SystemOneRequest(state=state, questions=questions))

        evaluations = self._evaluate_many(batch_requests)
        for batch, evaluation in zip(batches, evaluations, strict=True):
            if first_eval is None:
                first_eval = evaluation
            last_eval = evaluation
            total_questions += len(batch)
            total_in_tokens += evaluation.provenance.usage.input_tokens
            total_out_tokens += evaluation.provenance.usage.output_tokens
            for span in batch:
                answer = evaluation.response.answers[span.span_id]
                if not isinstance(answer, NoulAnswer):
                    raise ResponseTypeError(span.span_id)
                self._verbatim(text, span.start, span.end, span.text)
                piece = SlicePiece(
                    handle_id=artifact.id,
                    span_id=span.span_id,
                    start=span.start,
                    end=span.end,
                    text=span.text,
                    probability=answer.noul,
                    band=band_noul(answer.noul),
                )
                if piece.band is Band.ACCEPT:
                    pieces.append(piece)
                elif piece.band is Band.REVIEW:
                    review.append(piece)

        assert first_eval is not None and last_eval is not None
        combined_provenance = first_eval.provenance.model_copy(
            update={"usage": Usage(input_tokens=total_in_tokens, output_tokens=total_out_tokens)}
        )
        result = SliceResult(
            handle_id=artifact.id,
            pieces=tuple(pieces),
            review=tuple(review),
            provenance=combined_provenance,
            request_hash=last_eval.request_hash,
            question_count=total_questions,
            tier="tier1",
        )
        self._trace(
            "sem_slice",
            (artifact.id,),
            f"{len(pieces)} kept, {len(review)} review ({len(batches)} batch{'es' if len(batches) != 1 else ''})",
            band=_summary_band(pieces, review, 0),
            provenance=combined_provenance,
            detail={
                "tier": "tier1",
                "batches": len(batches),
                "question_count": total_questions,
                "pieces": [
                    {"span_id": piece.span_id, "start": piece.start, "end": piece.end, "quote": quote(piece.text)}
                    for piece in pieces
                ],
            },
        )
        return result

    def sem_diff(self, capability: Capability, left: str, right: str) -> DiffResult:
        left_art, left_text = self._open(capability, "sem_diff", left)
        right_art, right_text = self._open(capability, "sem_diff", right)
        hunks = _syntactic_hunks(left_text, right_text)
        if not hunks:
            result = DiffResult(
                left_id=left_art.id,
                right_id=right_art.id,
                hunks=(),
                provenance=None,
                request_hash=None,
                question_count=0,
            )
            self._trace("sem_diff", (left_art.id, right_art.id), "identical", detail={"hunks": 0})
            return result
        questions = {
            hunk.hunk_id: ChoiceQuestion(
                instructions={
                    "task": "Is this hunk a semantic change or a cosmetic one?",
                    "hunk_id": hunk.hunk_id,
                },
                criteria=DIFF_CRITERIA,
            )
            for hunk in hunks
        }
        evaluation = self._evaluate(
            SystemOneRequest(
                state={
                    "hunks": {
                        hunk.hunk_id: {"left": hunk.left_text, "right": hunk.right_text}
                        for hunk in hunks
                    }
                },
                questions=questions,
            )
        )
        labeled: list[DiffHunk] = []
        for hunk in hunks:
            self._verbatim(left_text, hunk.left_start, hunk.left_end, hunk.left_text)
            self._verbatim(right_text, hunk.right_start, hunk.right_end, hunk.right_text)
            answer = evaluation.response.answers[hunk.hunk_id]
            if answer.type != "choice":
                raise ResponseTypeError(hunk.hunk_id)
            confidence = answer.confidence
            probability = answer.probabilities.get(answer.choice)
            if confidence >= CHOICE_MIN_CONFIDENCE and answer.choice in DIFF_CRITERIA:
                kind: Literal["semantic", "cosmetic"] | None = answer.choice  # type: ignore[assignment]
                band = Band.ACCEPT
            else:
                kind = None
                band = Band.REVIEW
            labeled.append(
                hunk.model_copy(
                    update={
                        "kind": kind,
                        "probability": probability,
                        "band": band,
                    }
                )
            )
        result = DiffResult(
            left_id=left_art.id,
            right_id=right_art.id,
            hunks=tuple(labeled),
            provenance=evaluation.provenance,
            request_hash=evaluation.request_hash,
            question_count=len(questions),
        )
        self._trace(
            "sem_diff",
            (left_art.id, right_art.id),
            f"{len(labeled)} hunks",
            provenance=evaluation.provenance,
            detail={
                "question_count": len(questions),
                "hunks": [
                    {
                        "hunk_id": hunk.hunk_id,
                        "kind": hunk.kind,
                        "band": None if hunk.band is None else hunk.band.value,
                        "left": [hunk.left_start, hunk.left_end],
                        "right": [hunk.right_start, hunk.right_end],
                    }
                    for hunk in labeled
                ],
            },
        )
        return result

    def sem_rank(
        self,
        capability: Capability,
        handles: list[str],
        criterion: str,
        mode: Literal["score", "pairwise"] = "score",
        *,
        excerpt_strategy: ExcerptStrategy = "head",
    ) -> RankResult:
        _reject_duplicate_handles("sem_rank", handles)
        criterion = _require_text(criterion, "sem_rank criterion")
        if not handles:
            raise Ring0Denied("sem_rank needs at least one handle")
        opened = [self._open(capability, "sem_rank", handle) for handle in handles]
        if mode == "pairwise":
            return self._sem_rank_pairwise(capability, opened, criterion, excerpt_strategy)
        questions = {
            f"a{index}": ScoreQuestion(
                instructions={
                    "task": f"Score `items.a{index}` against the criterion.",
                    "criterion": criterion,
                    "item_id": f"a{index}",
                },
                criteria=list(RANK_LEVELS),
            )
            for index, (_artifact, _text) in enumerate(opened)
        }
        evaluation = self._evaluate(
            SystemOneRequest(
                state={
                    "criterion": criterion,
                    "items": {
                        f"a{index}": {
                            "path": artifact.path,
                            "excerpt": self._excerpt(capability, artifact, text, excerpt_strategy, criterion),
                        }
                        for index, (artifact, text) in enumerate(opened)
                    },
                },
                questions=questions,
            )
        )
        items: list[RankItem] = []
        for index, (artifact, _text) in enumerate(opened):
            alias = f"a{index}"
            answer = evaluation.response.answers[alias]
            if answer.type != "score":
                raise ResponseTypeError(alias)
            items.append(
                RankItem(
                    handle_id=artifact.id,
                    path=artifact.path,
                    score=answer.score,
                    confidence=answer.confidence,
                )
            )
        ranked = tuple(sorted(items, key=lambda item: (-item.score, item.handle_id)))
        result = RankResult(
            criterion=criterion,
            ranked=ranked,
            provenance=evaluation.provenance,
            request_hash=evaluation.request_hash,
            question_count=len(questions),
        )
        self._trace(
            "sem_rank",
            tuple(item.handle_id for item in ranked),
            " > ".join(item.handle_id for item in ranked),
            provenance=evaluation.provenance,
            detail={
                "question_count": len(questions),
                "order": [
                    {"handle_id": item.handle_id, "score": item.score, "confidence": item.confidence}
                    for item in ranked
                ],
            },
        )
        return result

    def _sem_rank_pairwise(
        self,
        capability: Capability,
        opened: list[tuple[Any, str]],
        criterion: str,
        excerpt_strategy: ExcerptStrategy = "head",
    ) -> RankResult:
        """Copeland tournament: one batched `choice` per unordered pair, texts labeled left/right.

        Raw handle ids never reach the wire: pairs are addressed positionally as
        ``pair_{i}_{j}`` and the two sides are labeled ``left`` / ``right``.
        """
        artifacts = [artifact for artifact, _text in opened]
        count = len(artifacts)
        if count < 2:
            raise Ring0Denied("sem_rank pairwise needs at least two handles")
        excerpts = [
            self._excerpt(capability, artifact, text, excerpt_strategy, criterion)
            for artifact, text in opened
        ]
        # Store each artifact ONCE under a positional alias (a0..a{n-1}) so O(n^2)
        # pairs never duplicate excerpts O(n) times or leak raw handle ids.
        items_state: dict[str, Any] = {
            f"a{i}": {"path": artifacts[i].path, "excerpt": excerpts[i]}
            for i in range(count)
        }
        pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]
        questions: dict[str, ChoiceQuestion] = {}
        for i, j in pairs:
            pair_id = f"pair_{i}_{j}"
            left_alias = f"a{i}"
            right_alias = f"a{j}"
            questions[pair_id] = ChoiceQuestion(
                instructions={
                    "task": (
                        f"Compare `items.{left_alias}` (left) against `items.{right_alias}` (right): "
                        "which artifact better satisfies the criterion?"
                    ),
                    "criterion": criterion,
                    "left_id": left_alias,
                    "right_id": right_alias,
                },
                criteria={
                    "left": f"`items.{left_alias}` satisfies the criterion better.",
                    "right": f"`items.{right_alias}` satisfies the criterion better.",
                },
            )
        evaluation = self._evaluate(
            SystemOneRequest(
                state={"criterion": criterion, "items": items_state},
                questions=questions,
            )
        )
        wins: dict[str, float] = {artifact.id: 0.0 for artifact in artifacts}
        confidences: dict[str, list[float]] = {artifact.id: [] for artifact in artifacts}
        for i, j in pairs:
            pair_id = f"pair_{i}_{j}"
            answer = evaluation.response.answers[pair_id]
            if answer.type != "choice":
                raise ResponseTypeError(pair_id)
            left_id = artifacts[i].id
            right_id = artifacts[j].id
            left_probability = answer.probabilities.get("left", 0.0)
            right_probability = answer.probabilities.get("right", 0.0)
            wins[left_id] += left_probability
            wins[right_id] += right_probability
            confidences[left_id].append(answer.confidence)
            confidences[right_id].append(answer.confidence)
        denominator = count - 1
        items: list[RankItem] = []
        for artifact, _text in opened:
            item_confidences = confidences[artifact.id]
            items.append(
                RankItem(
                    handle_id=artifact.id,
                    path=artifact.path,
                    score=wins[artifact.id] / denominator,
                    confidence=sum(item_confidences) / len(item_confidences),
                )
            )
        ranked = tuple(sorted(items, key=lambda item: (-item.score, item.handle_id)))
        result = RankResult(
            criterion=criterion,
            ranked=ranked,
            provenance=evaluation.provenance,
            request_hash=evaluation.request_hash,
            question_count=len(questions),
        )
        self._trace(
            "sem_rank",
            tuple(item.handle_id for item in ranked),
            " > ".join(item.handle_id for item in ranked),
            provenance=evaluation.provenance,
            detail={
                "question_count": len(questions),
                "order": [
                    {"handle_id": item.handle_id, "score": item.score, "confidence": item.confidence}
                    for item in ranked
                ],
            },
        )
        return result

    def sem_cluster(
        self,
        capability: Capability,
        handles: list[str],
        labels: dict[str, str],
        *,
        excerpt_strategy: ExcerptStrategy = "head",
    ) -> ClusterResult:
        _reject_duplicate_handles("sem_cluster", handles)
        if len(labels) < 2:
            raise Ring0Denied("sem_cluster needs at least two caller-supplied labels")
        if UNASSIGNED in labels:
            raise Ring0Denied("unassigned is reserved for the code-owned bucket")
        if not handles:
            raise Ring0Denied("sem_cluster needs at least one handle")
        opened = [self._open(capability, "sem_cluster", handle) for handle in handles]
        label_text = " ".join(f"{name}: {description}" for name, description in labels.items())
        questions: dict[str, Any] = {}
        for index, (_artifact, _text) in enumerate(opened):
            alias = f"a{index}"
            questions[f"{alias}__label"] = ChoiceQuestion(
                instructions={
                    "task": f"Which label fits `items.{alias}`?",
                    "item_id": alias,
                    "criterion": label_text,
                },
                criteria=dict(labels),
            )
            questions[f"{alias}__fit"] = NoulQuestion(
                instructions={
                    "task": f"Does any supplied label fit `items.{alias}`?",
                    "item_id": alias,
                    "criterion": label_text,
                },
                criteria={
                    "true": "One of the labels fits the item.",
                    "false": "None of the labels fit the item.",
                },
            )
        evaluation = self._evaluate(
            SystemOneRequest(
                state={
                    "labels": labels,
                    "items": {
                        f"a{index}": {
                            "path": artifact.path,
                            "excerpt": self._excerpt(capability, artifact, text, excerpt_strategy, label_text),
                        }
                        for index, (artifact, text) in enumerate(opened)
                    },
                },
                questions=questions,
            )
        )
        members: list[ClusterMember] = []
        for index, (artifact, _text) in enumerate(opened):
            alias = f"a{index}"
            choice = evaluation.response.answers[f"{alias}__label"]
            fit = evaluation.response.answers[f"{alias}__fit"]
            if choice.type != "choice" or not isinstance(fit, NoulAnswer):
                raise ResponseTypeError(alias)
            fit_band = band_noul(fit.noul)
            if (
                fit_band is Band.ACCEPT
                and choice.confidence >= CHOICE_MIN_CONFIDENCE
                and choice.choice in labels
            ):
                label = choice.choice
            else:
                label = UNASSIGNED
            members.append(
                ClusterMember(
                    handle_id=artifact.id,
                    path=artifact.path,
                    label=label,
                    fit_probability=fit.noul,
                    fit_band=fit_band,
                    choice_confidence=choice.confidence,
                )
            )
        result = ClusterResult(
            labels=tuple(labels),
            members=tuple(members),
            provenance=evaluation.provenance,
            request_hash=evaluation.request_hash,
            question_count=len(questions),
        )
        self._trace(
            "sem_cluster",
            tuple(member.handle_id for member in members),
            ", ".join(f"{member.handle_id}->{member.label}" for member in members),
            provenance=evaluation.provenance,
            detail={
                "question_count": len(questions),
                "labels": list(labels),
                "assignments": [
                    {"handle_id": member.handle_id, "label": member.label, "fit_band": member.fit_band.value}
                    for member in members
                ],
            },
        )
        return result

    def sem_assert(
        self,
        capability: Capability,
        handle: str,
        propositions: list[str],
        *,
        max_text_chars: int = 24000,
    ) -> AssertResult:
        if not propositions:
            raise Ring0Denied("sem_assert needs at least one proposition")
        if max_text_chars < 1:
            raise Ring0Denied("sem_assert max_text_chars must be positive")
        artifact, text = self._open(capability, "sem_assert", handle)
        questions = {}
        clean_props: list[str] = []
        for index, proposition in enumerate(propositions):
            proposition = _require_text(proposition, "sem_assert proposition")
            clean_props.append(proposition)
            questions[f"p{index}"] = NoulQuestion(
                instructions={
                    "task": "Is this proposition supported by `text`?",
                    "proposition": proposition,
                },
                criteria={
                    "true": "The artifact supports the proposition.",
                    "false": "The artifact does not support the proposition.",
                },
            )
        wire_text = (
            text
            if len(text) <= max_text_chars
            else _build_structural_excerpt(
                text,
                max_chars=max_text_chars,
                query=" ".join(clean_props),
            )
        )
        evaluation = self._evaluate(
            SystemOneRequest(
                state={
                    "path": artifact.path,
                    "sha256": artifact.sha256,
                    "text": wire_text,
                },
                questions=questions,
            )
        )
        assertions: list[Assertion] = []
        for index, proposition in enumerate(propositions):
            answer = evaluation.response.answers[f"p{index}"]
            if not isinstance(answer, NoulAnswer):
                raise ResponseTypeError(f"p{index}")
            assertions.append(
                Assertion(
                    id=f"p{index}",
                    proposition=proposition,
                    probability=answer.noul,
                    band=band_noul(answer.noul),
                )
            )
        result = AssertResult(
            handle_id=artifact.id,
            assertions=tuple(assertions),
            provenance=evaluation.provenance,
            request_hash=evaluation.request_hash,
            question_count=len(questions),
        )
        bands = [item.band for item in assertions]
        self._trace(
            "sem_assert",
            (artifact.id,),
            ", ".join(f"{item.id}={item.band.value}" for item in assertions),
            band=_fold_bands(bands),
            provenance=evaluation.provenance,
            detail={
                "question_count": len(questions),
                "assertions": [
                    {"id": item.id, "band": item.band.value, "probability": item.probability}
                    for item in assertions
                ],
            },
        )
        return result

    def decide(self, capability: Capability, goal: str, asserted: AssertResult) -> Decision:
        try:
            goal = _require_text(goal, "decide goal")
        except Ring0Denied as exc:
            self._trace_denial("decide", asserted.handle_id, None, exc)
            raise
        artifact: Any = None
        try:
            artifact = self.store.require(asserted.handle_id)
            self.gate.check(capability, "decide", artifact.path)
            self._guard_size(artifact.nbytes)
        except Ring0Denied as exc:
            path = artifact.path if artifact is not None else None
            self._trace_denial("decide", asserted.handle_id, path, exc)
            raise
        bands = [item.band for item in asserted.assertions]
        if not bands:
            action: Literal["accept", "reject", "escalate"] = "escalate"
        elif any(band is Band.REJECT for band in bands):
            action = "reject"
        elif any(band is Band.REVIEW for band in bands):
            action = "escalate"
        else:
            action = "accept"
        packet = EscalationPacket(
            goal=goal,
            handle_ids=(asserted.handle_id,),
            accept_ids=tuple(item.id for item in asserted.assertions if item.band is Band.ACCEPT),
            reject_ids=tuple(item.id for item in asserted.assertions if item.band is Band.REJECT),
            review_ids=tuple(item.id for item in asserted.assertions if item.band is Band.REVIEW),
        )
        decision = Decision(goal=goal, action=action, packet=packet if action == "escalate" else None)
        self._trace(
            "decide",
            (asserted.handle_id,),
            action,
            detail={
                "action": action,
                "goal": goal,
                "accept_ids": list(packet.accept_ids),
                "reject_ids": list(packet.reject_ids),
                "review_ids": list(packet.review_ids),
            },
        )
        return decision

    def _open(self, capability: Capability, action: str, handle: str) -> tuple[Any, str]:
        artifact = self.store.require(handle)
        try:
            self.gate.check(capability, action, artifact.path)
            self._guard_size(artifact.nbytes)
        except Ring0Denied as exc:
            self._trace_denial(action, artifact.id, artifact.path, exc)
            raise
        return artifact, self.store.get(artifact.id)

    def _guard_size(self, nbytes: int) -> None:
        if nbytes > self.gate.policy.max_artifact_bytes:
            raise Ring0Denied(
                f"artifact is {nbytes} bytes; policy max is {self.gate.policy.max_artifact_bytes}"
            )

    def _evaluate(self, request: SystemOneRequest) -> Evaluation:
        offenders = _request_address_keys(request)
        if offenders:
            raise SemanticRiscError(f"refusing to send address keys to a model: {offenders}")
        evaluation = self.evaluator.evaluate(request)
        if evaluation.provenance_changed:
            self._trace(
                "provenance",
                (),
                f"resolved model is now {evaluation.provenance.resolved_model}",
                provenance=evaluation.provenance,
                detail={"request_hash": evaluation.request_hash},
            )
        return evaluation

    def _evaluate_many(self, requests: list[SystemOneRequest]) -> list[Evaluation]:
        """Execute independent System-One batch requests concurrently in deterministic order."""
        if not requests:
            return []
        for request in requests:
            offenders = _request_address_keys(request)
            if offenders:
                raise SemanticRiscError(f"refusing to send address keys to a model: {offenders}")
        if len(requests) == 1 or self.max_batch_workers <= 1:
            return [self._evaluate(req) for req in requests]
        workers = min(self.max_batch_workers, len(requests))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            evaluations = list(pool.map(self.evaluator.evaluate, requests))
        for evaluation in evaluations:
            if evaluation.provenance_changed:
                self._trace(
                    "provenance",
                    (),
                    f"resolved model is now {evaluation.provenance.resolved_model}",
                    provenance=evaluation.provenance,
                    detail={"request_hash": evaluation.request_hash},
                )
        return evaluations

    def _trace(
        self,
        op: str,
        handle_ids: tuple[str, ...],
        summary: str,
        *,
        band: Band | None = None,
        provenance: Any = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        self.trace.append(
            op=op,
            handle_ids=handle_ids,
            summary=summary,
            band=band,
            provenance=provenance,
            detail=detail or {},
        )

    def _trace_denial(self, op: str, handle_id: str, path: str | None, exc: Ring0Denied) -> None:
        """Compact L1 denial record: path and reason, never the artifact body."""
        summary = f"denied {path}" if path else "denied"
        self._trace(
            op,
            (handle_id,),
            summary,
            detail={"denied": True, "path": path, "reason": str(exc)},
        )

    @staticmethod
    def _verbatim(source: str, start: int, end: int, text: str) -> None:
        if source[start:end] != text:
            raise SemanticRiscError("offset invariant failed: slice is not verbatim")


class ResponseTypeError(SemanticRiscError):
    def __init__(self, key: str) -> None:
        super().__init__(f"answer {key} had an unexpected primitive")


def _hit_detail(hit: GrepHit) -> dict[str, Any]:
    return {
        "span_id": hit.span_id,
        "start": hit.start,
        "end": hit.end,
        "band": hit.band.value,
        "probability": hit.probability,
        "quote": quote(hit.text),
    }


def _summary_band(accepts: list[Any], reviews: list[Any], rejected: int) -> Band | None:
    """Trace band for a fan-out. Mixed accept+reject stays unset; `review` means a real review band."""

    if reviews:
        return Band.REVIEW
    if accepts and not rejected:
        return Band.ACCEPT
    if rejected and not accepts:
        return Band.REJECT
    return None


def _fold_bands(bands: list[Band]) -> Band | None:
    if any(band is Band.REJECT for band in bands):
        return Band.REJECT
    if any(band is Band.REVIEW for band in bands):
        return Band.REVIEW
    if bands and all(band is Band.ACCEPT for band in bands):
        return Band.ACCEPT
    return None


def _syntactic_hunks(left: str, right: str) -> list[DiffHunk]:
    left_lines = left.splitlines(keepends=True)
    right_lines = right.splitlines(keepends=True)
    left_spans = _line_spans(left)
    right_spans = _line_spans(right)
    hunks: list[DiffHunk] = []
    matcher = difflib.SequenceMatcher(a=left_lines, b=right_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        left_start = _edge(left_spans, i1, len(left))
        left_end = _edge(left_spans, i2, len(left))
        right_start = _edge(right_spans, j1, len(right))
        right_end = _edge(right_spans, j2, len(right))
        left_text = left[left_start:left_end]
        right_text = right[right_start:right_end]
        hunks.append(
            DiffHunk(
                hunk_id=f"h{len(hunks)}",
                left_start=left_start,
                left_end=left_end,
                right_start=right_start,
                right_end=right_end,
                left_text=left_text,
                right_text=right_text,
            )
        )
    return hunks


class CodeMode:
    """Sandbox boundary. Runs an admitted opcode list. There is no `eval`.

    The program cannot mint a capability, name an opcode outside the ISA, or
    pass a field the opcode schema does not declare.
    """

    def __init__(self, harness: Harness) -> None:
        self._harness = harness

    def run(self, capability: Capability, program: list[Any]) -> list[Any]:
        if not isinstance(capability, Capability) or not self._harness.gate.mints(capability):
            raise Ring0Denied("Code Mode refuses a capability that Ring-0 did not mint")
        try:
            steps = [_OP_ADAPTER.validate_python(step) for step in program]
        except Exception as exc:
            raise CodeModeError(f"program rejected by the opcode schema: {exc}") from exc
        outputs: list[Any] = []
        last_assert: AssertResult | None = None
        for step in steps:
            if isinstance(step, SemGrepOp):
                outputs.append(self._harness.sem_grep(capability, step.handle, step.query))
            elif isinstance(step, SemGlobOp):
                outputs.append(self._harness.sem_glob(capability, step.handles, step.intent))
            elif isinstance(step, SemSliceOp):
                outputs.append(
                    self._harness.sem_slice(
                        capability,
                        step.handle,
                        query=step.query,
                        start=step.start,
                        end=step.end,
                    )
                )
            elif isinstance(step, SemDiffOp):
                outputs.append(self._harness.sem_diff(capability, step.left, step.right))
            elif isinstance(step, SemRankOp):
                outputs.append(self._harness.sem_rank(capability, step.handles, step.criterion))
            elif isinstance(step, SemClusterOp):
                outputs.append(self._harness.sem_cluster(capability, step.handles, step.labels))
            elif isinstance(step, SemAssertOp):
                last_assert = self._harness.sem_assert(capability, step.handle, step.propositions)
                outputs.append(last_assert)
            elif isinstance(step, DecideOp):
                if last_assert is None:
                    raise CodeModeError("decide requires an earlier sem_assert in this program")
                outputs.append(self._harness.decide(capability, step.goal, last_assert))
            else:
                raise CodeModeError(f"opcode {step!r} is not in the ISA")
        return outputs


# Re-exported so a reader of this module can see the admitted set.
ADMITTED_OPCODES = tuple(sorted(ISA_ACTIONS))
