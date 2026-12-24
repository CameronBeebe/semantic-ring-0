# semantic-RISC

> Historical v0.1 architecture contract. Some implementation details (System Two integration, model pinning, and excerpt strategies) have evolved. Consult current code before treating this document as a current implementation guarantee.
>
> Current `main` also ships **`semrisc-RLM`** (`src/semantic_risc/rlm.py`, `run_rlm_agent`): a Ring-0-limited RLM harness whose outer model has no unbounded file reads, shell, or disk writes and may issue only Tier-0/Tier-1 syscalls. That harness is a depth-1 tool loop: no Python REPL and no recursive outer-LLM sub-calls. It is distinct from the reusable core library (`isa.py`, `ring0.py`, `ram.py`) and from the standalone CLI/CI gate (`cli.py`, `ci_gate.py`). A full-access orchestrator can spawn restricted `semrisc-RLM` workers for untrusted or noisy read-heavy jobs and receive only handles, `L<start>-L<end>` citations, verified `propose_patch` diffs, and receipts. Component-level citations live in [README.md](README.md#related-work). The v0.1 contract below still describes the original prototype.

Architecture specification for a System One RISC agent harness. Version 0.1 describes the prototype in this repository. It is a contract for review, not a claim that the prototype is a production harness.

The design starts from Perplexity Frontier Research, *The emerging computer architecture of intelligence* (17 Dec 2026), and adds the piece that essay does not specify: a deterministic protection ring that sits outside every model.

## 1. Design thesis

An agent harness should spend frontier-model thought on decision complexity, and spend everything else on a small instruction set plus ordinary code.

Perplexity's argument, kept here as engineering constraints:

- A small instruction set, composed by code, beats a large catalog of special-purpose tools. Early harnesses grew composite tools because each call was a model round-trip. Code that can loop, branch, and join makes those composite tools unnecessary.
- Full tool outputs belong in runtime memory. The model context should see a narrow projection. Truncating outputs before code can read them forces extra model round-trips.
- Context that will be re-read should be append-only. Prefix caches pay for a stable prefix and miss when earlier tokens change. Models can read a later correction; they do not need the earlier record rewritten.
- Fuzzy predicates can be delegated. A frontier model should say when it wants control back, not sit inside every predicate.

What that essay leaves to the model, this harness does not:

- A model does not mint a capability, widen a path prefix, or admit a new opcode.
- A model does not choose the numeric threshold at which a probability becomes a boolean.
- A System One answer is not an address. The harness never reads a character offset, a line number, or a span of text out of a response field. An explicit `sem_slice` range is an opcode integer from the host, checked against the artifact length.
- A model does not write the L1 trace except by having its typed answers projected into it by code.

Those four rules are Ring-0. They are Tier 0 of the pipeline below. System One and System Two are untrusted producers of data. Ring-0 is the only tier that turns data into an effect: a slice, a decision, a trace record, a granted action.

The instruction set replaces the syntax-only Unix tools an agent would otherwise call:

| Unix tool | Opcode | What is semantic | What stays in code |
| --- | --- | --- | --- |
| `grep` | `sem_grep` | Does this span match the query? | Segmentation, offsets, banding |
| `glob` | `sem_glob` | Does this artifact match the intent? | The catalog, the path check |
| `cat` / `sed` | `sem_slice` | Which spans belong in the slice? | The character range that is returned |
| `diff` | `sem_diff` | Is this hunk semantic or cosmetic? | The hunk bytes and their offsets |
| `sort` | `sem_rank` | How well does this item meet the criterion? | The sort |
| `uniq` | `sem_cluster` | Which caller-supplied label fits? | The `unassigned` bucket, exact byte-dedup via `sha256` |
| `assert` | `sem_assert` | Is this proposition supported? | The 0.7 / 0.3 / review bands |
| — | `decide` | Nothing. `decide` does not call a model. | Accept, reject, or escalate from bands already in hand |

Byte-identical duplicates are a hash in `RamStore`, not a model call.

## 2. Three-tier pipeline

```
Tier 2   System Two     frontier model
         sees L1 only, when a host wires one up
         writes Code Mode programs; does not run them
                |
                |  opcode list, validated by schema
                v
Tier 0   Ring-0         deterministic code
         Ring0Gate, schemas, segmentation, offsets,
         thresholds, decide, request hashes, trace projection
                |
                |  one request per state: state + questions
                v
Tier 1   System One     Jev, via POST /v1/systemone
         noul / choice / score, in parallel inside that request
         returns probabilities, never an address
                |
                v
         RamStore        full artifacts
         L1Trace         append-only compact records
```

Tier 0 is the protection ring. It is the only tier that may mint a capability, compute an offset, apply a threshold, or append to L1.

Tier 1 is the parallel ALU. Independent questions about one body of evidence are one HTTP request. Jev evaluates them together and returns a typed probability for each. Adding a question does not add a model round-trip. The prototype issues those requests synchronously, one state at a time. Concurrency across states is a scheduler on top of this contract, not a property of the questions.

Tier 2 is the frontier model. This prototype does not call one. `decide` either finishes in Tier 0 (`accept` or `reject`) or builds an `EscalationPacket` of handle ids and band ids. That packet is the only object a Tier 2 call would be allowed to see. It contains no artifact body.

A Code Mode program is Tier 2's output and Tier 0's input. The prototype represents a program as a list of typed opcodes. There is no `eval`. An unknown opcode, or an unknown field on a known opcode, is rejected before any backend call.

## 3. Instruction set

Every opcode takes a `Capability` minted by `Ring0Gate.issue`. A string, a tool argument, or a model field is not a capability. The gate checks the action and the artifact path before the body is read and before any request is built. A denial is appended to L1 as a compact record (path and reason, not the body) and the backend is not called.

### Handles and RAM

`RamStore.put(path, text) -> ArtifactHandle`

The handle is frozen. `id` identifies the put. `sha256` is the SHA-256 of the UTF-8 bytes. `nbytes` is that byte length. `nchars` is the Python string length, which is the coordinate system for offsets. A second put of the same path allocates a new handle; the first body remains readable. Paths are normalized: `notes/../secrets/token.txt` is stored as `secrets/token.txt`, and a leading `..` is an error.

`RamStore` itself does not enforce policy. The host process can read RAM. Models and Code Mode cannot, except through an opcode the gate has admitted.

### `sem_grep(handle, query) -> GrepResult`

Tier 0 splits the artifact into sentences (`segment_sentences`). The request state holds the artifact text and a map `spans[span_id] = span text`. It does not hold `start` or `end`. Each sentence is one `noul` question: does `spans.<id>` match the query? One request.

On the way back, Tier 0 reads `answer.noul` and nothing else. The offset and the verbatim text come from the span object that never left the process. `text[start:end] == span.text` is checked before the hit is returned. Bands:

- `noul >= 0.7` → hit (`accept`)
- `noul <= 0.3` → counted as rejected, body not copied into the result
- otherwise → `review`, returned separately and not treated as a hit

### `sem_glob(handles, intent) -> GlobResult`

One state: a catalog of `{id, path, excerpt, nchars}` per handle. The excerpt is the first 240 characters, cut in code. One `noul` per handle. The rest of a long artifact stays in RAM and is not placed in the request. Bands are the same 0.7 / 0.3 rule. This is selection, not ranking.

### `sem_slice(handle, query) -> SliceResult` and `sem_slice(handle, start, end)`

Two modes, and the schema refuses a call that passes both.

The query mode is `sem_grep`'s selection with a different task string ("should this span be kept?"). Kept pieces are the `accept` band only. Review spans are reported beside the slice and are not concatenated into it. Offsets are the segmenter's offsets. A response field named `start`, `end`, or `text` is ignored by the answer model and is not read by the opcode.

The range mode is pure Tier 0. `start` and `end` are Python indexes from the caller. The opcode checks the bounds and returns `text[start:end]`. It does not call System One, and it does not read those indexes from a System One answer. v0.1 accepts a range from the host. Whether a future Tier 2 model should be allowed to emit ranges inside a Code Mode program, or only queries so that every offset still comes from the segmenter, is open. See question 7.

`segment_paragraphs` splits on blank lines. `segment_sentences` splits a paragraph on `.`, `!`, or `?` when the next character is whitespace or the end of the paragraph. Both return spans whose text is a verbatim slice of the original string. Abbreviations, dialogue, and source code are known bad cases; see open questions. The offset invariant does not depend on the segmentation being linguistically right. It depends on the segmenter being the only writer of `start` and `end`.

### `sem_diff(left, right) -> DiffResult`

`difflib.SequenceMatcher` (with `autojunk` off) produces hunks. Character offsets are computed from the line spans of each side. `left[left_start:left_end] == left_text`, and the same for the right side. Identical inputs produce no hunks and no model call.

Each hunk is one `choice` question with two criteria fixed in code: `semantic` and `cosmetic`. The criteria text is microcode. The model picks a label and returns a distribution. Tier 0 commits the label only when `confidence >= 0.7` and the label is one of those two strings. Otherwise the hunk's `kind` is left unset and its band is `review`. The 0.7 here is `CHOICE_MIN_CONFIDENCE`, a separate constant from the Noul pair. A low-confidence choice is not coerced.

Offsets are not fields of the request. The trace records the offsets the differ computed.

### `sem_rank(handles, criterion) -> RankResult`

One `score` question per handle, four levels fixed in code (`RANK_LEVELS`), one request. Tier 0 sorts by `score` descending and breaks ties by `handle_id` ascending. The score is a position on the level line, which may fall between levels. The harness does not ask the model to return a permutation.

### `sem_cluster(handles, labels) -> ClusterResult`

`labels` is a caller-supplied map of at least two names to descriptions. The model does not invent labels. The name `unassigned` is reserved and cannot be one of the caller's labels.

Each item contributes two questions, both in the same request:

- a `choice` among the caller's labels
- a companion `noul`: does any supplied label fit?

The companion-noul pattern is the one TypeSafe documents for "none of these": a choice always returns some option, so the fit question is what authorizes using it. Tier 0 assigns the chosen label only when the fit band is `accept` and the choice confidence is at least `CHOICE_MIN_CONFIDENCE`. Every other item is `unassigned`.

### `sem_assert(handle, propositions) -> AssertResult`

One `noul` per proposition, one request, state is the artifact. Question ids are `p0`, `p1`, … in caller order. The result carries the probability and the band. It does not coerce `review` to a boolean.

### `decide(goal, asserted) -> Decision`

Tier 0 only. No System One call, no System Two call.

- any `reject` → `reject` (reject dominates)
- else any `review`, or no assertions → `escalate`
- else → `accept`

`escalate` attaches an `EscalationPacket`: the goal, the handle id, and the assertion ids in each band. Proposition text and artifact text are not copied into the packet. `accept` and `reject` do not attach a packet; the trace records the action.

This dominance order is microcode. It is not a probability and it is not fitted by the model at runtime.

### Code Mode

`CodeMode.run(capability, program)` validates each step as a discriminated opcode (`extra="forbid"`) and dispatches it. `decide` requires an earlier `sem_assert` in the same program; the decision reads that result. The runner does not expose `Ring0Gate.issue`. There is no opcode for granting a capability.

Admitted opcodes: `sem_grep`, `sem_glob`, `sem_slice`, `sem_diff`, `sem_rank`, `sem_cluster`, `sem_assert`, `decide`.

## 4. Memory hierarchy

Two layers. There is no third cache pretending to be a memory tier. A prefix cache, if a Tier 2 client is attached later, is an inference optimization over L1, the same way a KV cache is an optimization over a stable token prefix. It is not a place where artifacts live.

### L2 / RAM — `RamStore`

Full artifacts. System One is allowed to see an artifact as `state`, because that is compute moving to the data: the body is sent to Jev and the answer that comes back is a handful of floats. The body is not then written into L1.

`sem_glob` and `sem_rank` and `sem_cluster` send a 240-character excerpt, not the tail. `sem_grep`, `sem_slice`, and `sem_assert` send the whole text, because the judgment is about that text. The tail still does not enter L1 unless a selected span's short quote happens to contain it. Quotes in the trace are capped at 80 characters.

### L1 — `L1Trace`

An append-only tuple of frozen `TraceEntry` records. `append` allocates a new tuple. A snapshot taken earlier stays equal to the prefix of the log, and its entries are the same objects. `pop`, `clear`, and item assignment raise `TypeError`. Field assignment on an entry raises because the model is frozen. The `detail` dict is round-tripped through JSON on append, so a caller who keeps and mutates the dict they passed in does not edit the log.

A record holds: `seq`, `op`, `handle_ids`, a one-line `summary`, an optional `band`, an optional `provenance` (resolved model, method, usage), and a small `detail` object (counts, bands, code-computed offsets, 80-character quotes). It does not hold an artifact body.

Updates are new records. The prototype does not rewrite an earlier record in place. That is the prefix-stability rule: a later Tier 2 transcript can append "the earlier band was wrong" without changing the bytes of the earlier record.

`decide`'s escalation packet is the L1-shaped object a frontier model would be appended, not a second copy of RAM.

Return values of opcodes live in the Code Mode runtime (the host process, in this prototype). They may contain the selected spans, because the code already held those strings. Promoting a return value into a model context is a separate, explicit projection: the trace. The prototype performs that projection inside each opcode. It does not automatically dump the return value into L1.

## 5. Jev batching and calibration

### The only alias

```python
JEV_MODEL = "jev-latest"
```

Every request this harness builds sets `model` to that alias. `SystemOneRequest.model` is the literal `"jev-latest"`; a resolved id such as `"jev-1.14.0"` is rejected at validation time if someone tries to send it. The resolved id travels in the other direction, on the response, and is stored. The two strings are not interchangeable. `jev-latest` is a moving pointer. `response.model` is the snapshot that actually ran.

### One request

`POST https://api.typesafe.ai/v1/systemone`

`Authorization: Bearer $TYPESAFE_API_KEY`

```json
{
  "model": "jev-latest",
  "state": {"artifact_id": "art_…", "text": "…", "spans": {"s0": "…", "s1": "…"}},
  "questions": {
    "s0": {"type": "noul", "instructions": {"task": "Does `spans.s0` match the query?", "query": "…", "span_id": "s0"}},
    "s1": {"type": "noul", "instructions": {"task": "Does `spans.s1` match the query?", "query": "…", "span_id": "s1"}}
  }
}
```

`state` is the evidence. Every question sees the same state. Questions are independent: one answer is not hidden context for another. If a later question truly cannot be built until an earlier answer arrives, that is a second request, and it is a second request because Tier 0 says so. The prototype does not do that for any current opcode. Speculative questions (a cluster label and a fit check, a glob over a catalog) go in the first request; code ignores what it does not need.

The response carries `model`, `answers` keyed by the same ids, and `usage.input_tokens` / `usage.output_tokens`. The harness logs, on every response:

```text
systemone method=… alias=jev-1.16.0 resolved_model=… input_tokens=… output_tokens=…
```

The log line does not include `state`, the questions, or the API key.

`JevHttpBackend` checks that the answer keys are exactly the question keys, that each answer's `type` matches the question, and that choice and score distributions cover the criteria that were sent and sum to 1 within `1e-3`. A mismatch raises `ResponseMismatch` and is not retried. Answer models use `extra="ignore"` and `frozen=True`, so a smuggled `start` or `reasoning` field is dropped and cannot be assigned later. Request models, including opcodes, policies, and handles, use `extra="forbid"`.

### Retries

`JevHttpBackend` retries HTTP 429 and 529 only. The delay is `backoff_initial * 2**attempt` (default initial 0.5s, cap 8s), unless the response carries `retry-after-ms` or `Retry-After`. `retry-after-ms` wins. A delay of `0` is honored. A delay above `max_retry_after` (60s) is discarded and the exponential delay is used instead, so a hostile header cannot stall the process. There is no jitter in this prototype; the sequence is exact so tests can pin it. Other statuses, including 400 and 401, are not retried. The default budget is 3 retries after the first attempt. The logical call is recorded once; the wire attempt may repeat the same body. System One evaluation has no side effect that would make a retry unsafe.

### Noul bands

```python
NOUL_ACCEPT = 0.7
NOUL_REJECT = 0.3
```

`band_noul` maps `>= 0.7` to `accept`, `<= 0.3` to `reject`, and the open interval to `review`. The boundaries are inclusive on the outer sides. `review` is not a boolean. Callers that need a yes or a no have to take a different branch (`decide` escalates).

These constants are harness policy. Jev's probabilities are trained to be calibrated in aggregate; calibration is not a guarantee on one item, and it is not a license for the model to pick the cutoff. A probability of 0.5 means the model splits yes and no. It does not mean "medium."

### Choice confidence

`CHOICE_MIN_CONFIDENCE = 0.7`. Used by `sem_diff` and `sem_cluster` as the bar for committing a label. Below it, the opcode records review or `unassigned`. This constant is not a Noul threshold and is not read from the response.

### Evaluation and provenance

`Evaluator` redacts secrets from the request, computes `request_hash`, calls the backend, and records provenance. `request_hash` is SHA-256 of the canonical JSON of the redacted request (alias, state, questions), with keys sorted. Question order does not change the hash. It identifies the request in the trace; it is not a lookup key.

Banding runs after the response, against the constants currently loaded. An offline change to `NOUL_ACCEPT` therefore changes later decisions, and it does not rewrite the L1 record that already described the earlier decision. That split is deliberate: ReAnchor's numeric settings are not part of the Jev request.

`Evaluator` pins the resolved id from the first response in the session. A later response whose `model` differs moves the pin to that id, and the opcode appends a `provenance` trace record (`provenance_changed`).

The mock resolves to `mock-jev-0` and sets `method="mock"`. It never reports `jev-1.16.0` as the resolved model. Its Noul probability is lexical, not semantic:

```text
ratio = |query content-tokens ∩ evidence content-tokens| / |query content-tokens|
p     = 0.05 + 0.90 * ratio
```

Content tokens are `[a-z0-9]{3,}` minus a small stop list. `ratio` 0 → 0.05 (reject), 0.5 → 0.50 (review), 1 → 0.95 (accept). The same request returns the same answers. A script map on the mock overrides specific question ids for tests. The mock is a stand-in for control flow. It is not a calibration of Jev, and its probabilities must not be quoted as model scores.

### Offline microcode

Microcode, in this harness, is the part of an opcode that is natural language or a number, and that we refuse to let a model write at runtime:

- the `instructions` and `criteria` strings on each question
- `NOUL_ACCEPT`, `NOUL_REJECT`, `CHOICE_MIN_CONFIDENCE`
- `decide`'s dominance order
- `RANK_LEVELS` and `DIFF_CRITERIA`

Tuning that microcode is an offline loop. The hot path does not call an optimizer.

- **DSPy** may search instruction and criteria text against a labeled set. A proposed wording is a code change. It is reviewed and committed. It is not applied by a running session.
- **ReAnchor** (`dspy.experimental.ReAnchor`) fits numeric decision settings — Noul thresholds, score cuts, choice weights — to a metric. It does not rewrite instructions, and it does not retrain Jev. A fitted threshold replaces a constant in this repository after the fold check ReAnchor already performs. Because those numbers are not part of the Jev request, the same request still produces the same probabilities after a threshold change.
- **Pydantic Evals** is the gate on both. A case is a typed artifact plus the expected bands and the expected verbatim spans. Evaluators check that offsets match `source[start:end]`, that `review` was not coerced, and that no model field contributed an address. CI runs that suite against the mock. A recorded HTTP fixture can be added later; this prototype does not ship one, and it does not call the network from tests.

Instruction edits and threshold edits should land as separate changes. Changing the wording and the cutoff in one commit makes a regression ambiguous.

## 6. Ring-0, restated as rules

`Ring0Gate` is constructed with a frozen `Policy`: allowed actions, denied actions, allowed path prefixes, denied path prefixes, and `max_artifact_bytes`. An action name outside the ISA is rejected at construction time. Deny wins over allow. A capability cannot be issued for a denied action, an unknown action, or a path prefix the policy does not already allow.

Path match is on a normalized path and a segment boundary. The prefix `notes` admits `notes/memo.md` and does not admit `notes-secret/x.md`. `notes/../secrets/token.txt` normalizes to `secrets/token.txt` and hits a deny prefix on `secrets/`.

The check order on a call is: real capability object, known action, policy allow and deny, capability allow, path deny, policy path allow, capability path allow, then the byte cap. Failure raises `Ring0Denied`. The artifact body is read only after that succeeds.

Schemas are the other half of the ring. Opcode models, the System One request, policies, capabilities, handles, and trace entries reject unknown fields. Answer models ignore unknown fields and are frozen, because they are data from outside the ring and must not grow an address field into the type.

## 7. Prototype layout

```text
SPEC.md
README.md
pyproject.toml
examples/demo_offline.py
src/semantic_risc/
  models.py      handles, requests, answers, results, bands, JEV_MODEL
  ram.py         RamStore, L1Trace, norm_path
  ring0.py       Ring0Gate, path rules
  backends.py    MockSystemOneBackend, JevHttpBackend, Evaluator
  models.py      also defines request_hash
  isa.py         opcodes, segmentation, CodeMode, Harness
tests/           pytest suite, no network
```

`examples/demo_offline.py` loads two notes and a secret, shows the RAM handles, denies the secret before any mock call, then runs `sem_grep`, `sem_slice`, `sem_glob`, `sem_assert`, and `decide` as one Code Mode program. It prints the verbatim slices, the escalation packet, and the L1 trace, and it checks that a second grep evaluates again under `mock-jev-0`.

Current `main` additionally includes `workspace.py` (`open_repo`), `cli.py` / `ci_gate.py` (standalone CLI and CI gate), and `rlm.py` (`semrisc-RLM` / `run_rlm_agent`). Those modules sit on top of the core library above; they are not part of this v0.1 prototype layout.

`JevHttpBackend` is the live client. It is covered with a fake transport. Nothing in the demo or the test suite contacts `api.typesafe.ai`.

## 8. Open questions

1. **Segmentation.** The rule-based splitter is wrong on abbreviations (`e.g.`), dialogue, and source code. Offsets remain exact for the spans it does emit. Replacing it is a Tier 0 change. The replacement still has to be code that returns indexes, not a model that returns indexes. Whether a System One question should help merge badly split lines, with the merge itself done in code afterward, is the pattern TypeSafe's structure-recovery notes describe. It is not implemented here.

2. **Promotion budget.** When a Tier 2 model is attached, which handle dereferences are allowed into L1, and how many characters may a single promotion add? The packet today is ids and bands. A slice quote of 80 characters is the only body text the trace already admits. That number is a guess.

3. **One threshold pair or many.** `0.7` / `0.3` is global. ReAnchor can fit a different Noul threshold per decision. This prototype keeps one pair, plus a separate choice-confidence floor, until an eval shows that a per-opcode cutoff earns its keep. Fitted values still ship as constants.

4. **Append-only L1 versus a mutable context view.** Perplexity's later point is that context is a view over state, and that an asynchronous summary can replace the view. This spec takes the opposite default for the log itself: L1 is append-only so a prefix cache has a stable prefix. A summary would be a new record that says "the view from seq N is the following handle," not an in-place edit of records `0..N`. How that view is swapped into a Tier 2 request without rewriting the cached prefix is not designed yet. Doing both — a stable prefix and a compacted view — is the open problem, and this prototype only builds the stable log.

5. **Provenance pin.** A change in `response.model` mid-session moves the pin and writes a trace record. Later evaluations use the new snapshot. Failing closed until a person acknowledges the new snapshot would be stricter. The prototype does not do that.

6. **Joins across artifacts.** One code-built state versus several requests. Today each opcode builds one state. Code Mode runs opcodes one after another. A real scheduler could issue independent states concurrently. The batching rule would not change: one request per state, many questions inside it.

7. **What Code Mode executes.** This prototype executes a typed opcode list. Perplexity's Code Mode executes JavaScript that calls a few primitives. A later interpreter can sit in front of the same opcodes. The ring does not move: the interpreter still cannot mint a capability, and it still cannot turn a System One field into an offset. Whether System Two should emit free code or this schema is open. The schema is the smaller surface and is what the prototype enforces. A related cut, if System Two does emit programs: `sem_slice` can refuse `start` and `end` from that path and accept only a query, so the segmenter stays the only writer of offsets. v0.1 does not have a System Two emitter, and the host may pass a range.

8. **Where labels come from.** `sem_cluster` refuses to invent a label. Discovering the label set is a Tier 2 decision, or a Tier 0 closed vocabulary. It is not a System One opcode in this spec.

9. **Non-text.** Handles can name any media type. The opcodes only read text. The TypeSafe `box` primitive (image extents) is out of scope. If it is added, the box coordinates are fractions returned by the model for an image, and they are still not character offsets into a string. The "offsets come from code" rule is about text addresses. A box would need its own rule, and it is not written here.

10. **Shipping microcode.** DSPy wording changes and ReAnchor threshold changes should be separate commits, with Pydantic Evals on each. This repository does not yet wire either tool. The constants and the instruction strings are the frozen output of that loop, written by hand for v0.1.

## 9. Non-goals

- A System Two client. No frontier-model HTTP call, no tool-use loop, no compaction job.
- Reimplementing `grep`, `glob`, or `sed` as regular expressions. The opcode names mark the job being replaced.
- Asking Jev to write a slice, a diff, or an explanation. The model returns a distribution over a schema the harness supplied.
- A vector index. RAM is artifacts the host has already loaded.
- Multi-tenant authentication. Ring-0 is an in-process capability check. It is not an identity provider.
- Running DSPy, ReAnchor, or Pydantic Evals inside a request. They are the offline loop described in section 5.
- Image and `box` questions.
- Pushing this work to `main`, or merging it, from the prototype itself. `main` stays the stub until review.

## References

- Perplexity Frontier Research. "The emerging computer architecture of intelligence." 17 Dec 2026. https://www.perplexity.ai/hub/blog/intelligence-architecture
- TypeSafe. System One API. https://docs.typesafe.ai/api/system-one
- TypeSafe. Primitives (Noul, Choice, Score). https://docs.typesafe.ai/primitives
- TypeSafe. Request rules and errors (429, 529, `Retry-After`). https://docs.typesafe.ai/api/errors
- TypeSafe. Parallel questions (batch independent questions per state). https://docs.typesafe.ai/cookbooks/parallel_questions
- TypeSafe. Infinite cardinality choice (64k chunking, 3-stage funnel, 255-option Choice cap). https://docs.typesafe.ai/cookbooks/infinite_cardinality_choice
- TypeSafe. Line-by-line search. https://docs.typesafe.ai/cookbooks/semantic_find
- TypeSafe. Hierarchical classification (beam search over Choice trees). https://docs.typesafe.ai/cookbooks/hierarchical_classification
- VectifyAI. `jev-doc-search` (PageIndex tree search over long documents). https://github.com/VectifyAI/jev-doc-search
- Saltzer and Schroeder. "The Protection of Information in Computer Systems." 1975. https://denali.cs.washington.edu/relwork/papers/saltzer.html
- Zhang et al. Recursive Language Models. https://arxiv.org/abs/2512.24601
- Roy et al. λ-RLM. https://arxiv.org/abs/2603.20105
- Prime Intellect. INTELLECT-4. https://www.primeintellect.ai/blog/intellect-4
- DSPy. `dspy.experimental.ReAnchor`. https://dspy.ai/current/api/experimental/ReAnchor/
- Pydantic. Evals. https://pydantic.dev/docs/ai/evals/evals/
- Component-to-citation map for the current tree: [README.md Related Work](README.md#related-work).
