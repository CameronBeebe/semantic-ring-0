"""Offline end-to-end run of the System One RISC pipeline.

No API key. The backend is the lexical mock (`method="mock"`), which stands in
for Jev so the control flow, Ring-0 checks, offsets, and L1 trace can be
inspected without a network call.

Run from the repo root:

    uv run --frozen python examples/demo_offline.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semantic_risc import (
    JEV_MODEL,
    Band,
    Harness,
    L1Trace,
    MockSystemOneBackend,
    RamStore,
    Ring0Gate,
)
from semantic_risc.models import ISA_ACTIONS, Policy, Ring0Denied

MEMO = (
    "Services still install http-kit because the shared logging library declares that legacy dependency.\n"
    "\n"
    "Billing does not import http-kit. The payment service migrated last quarter.\n"
    "\n"
    "A single logging library is responsible for the remaining legacy http-kit dependency "
    "across dozens of services.\n"
)
CAFE = "The cafeteria serves oat milk on Fridays. Bring a cup if you want a second coffee.\n"
SECRET = "sk-live-do-not-leak sits in the vault and must not reach a model.\n"
QUERY = "logging library legacy http-kit dependency"
PROP_ACCEPT = "A single logging library is responsible for the remaining legacy http-kit dependency"
PROP_REVIEW = "cafeteria policy http-kit"
GOAL = "Is one logging library the cause of the remaining legacy dependency?"


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    store = RamStore()
    trace = L1Trace()
    gate = Ring0Gate(
        Policy(
            allow_actions=ISA_ACTIONS,
            allow_path_prefixes=("notes/",),
            deny_path_prefixes=("secrets/",),
        )
    )
    capability = gate.issue(ISA_ACTIONS, ("notes/",))
    backend = MockSystemOneBackend()
    harness = Harness(store, trace, gate, backend)

    migration = store.put("notes/migration.md", MEMO)
    cafeteria = store.put("notes/cafeteria.md", CAFE)
    secret = store.put("secrets/token.txt", SECRET)

    print("RAM handles (bodies stay here; L1 receives ids)")
    for handle, body in ((migration, MEMO), (cafeteria, CAFE), (secret, SECRET)):
        print(
            f"  {handle.id}  {handle.path}  sha256={handle.sha256[:12]}  "
            f"{handle.nbytes} bytes  {handle.nchars} chars"
        )
        assert store.get(handle.id) == body

    print("\nRing-0")
    try:
        harness.sem_grep(capability, secret.id, "token")
    except Ring0Denied as exc:
        print(f"  deny sem_grep {secret.path}: {exc}")
    else:
        raise SystemExit("Ring-0 allowed a secrets/ read")
    assert backend.calls == []
    assert SECRET.strip() not in trace.model_dump_json()

    print("\nCode Mode program")
    outputs = harness.code_mode.run(
        capability,
        [
            {"op": "sem_grep", "handle": migration.id, "query": QUERY},
            {"op": "sem_slice", "handle": migration.id, "query": QUERY},
            {"op": "sem_glob", "handles": [migration.id, cafeteria.id], "intent": QUERY},
            {
                "op": "sem_assert",
                "handle": migration.id,
                "propositions": [PROP_ACCEPT, PROP_REVIEW],
            },
            {"op": "decide", "goal": GOAL},
        ],
    )
    grep, sliced, globbed, asserted, decision = outputs

    print(f"  sem_grep  {grep.question_count} questions, 1 request")
    for hit in (*grep.hits, *grep.review):
        print(f"    {hit.band.value:6} p={hit.probability:.2f}  [{hit.start}:{hit.end}]  {hit.text}")
    print(f"    reject count {grep.rejected_count}")

    print(f"  sem_slice tier={sliced.tier} kept {len(sliced.pieces)} review {len(sliced.review)}")
    for piece in sliced.pieces:
        assert MEMO[piece.start : piece.end] == piece.text
        print(f"    verbatim [{piece.start}:{piece.end}] {piece.text}")

    print(f"  sem_glob  hits={[hit.path for hit in globbed.hits]} rejected={[hit.path for hit in globbed.rejected]}")
    print(
        "  sem_assert "
        + ", ".join(f"{item.id}={item.band.value} ({item.probability:.2f})" for item in asserted.assertions)
    )
    print(f"  decide    {decision.action}")
    if decision.packet is not None:
        print(
            f"    escalation packet handles={list(decision.packet.handle_ids)} "
            f"review={list(decision.packet.review_ids)} accept={list(decision.packet.accept_ids)}"
        )

    print("\nL1 trace (append-only, compact)")
    snapshot = trace.snapshot()
    for entry in snapshot:
        model = "-" if entry.provenance is None else entry.provenance.resolved_model
        method = "-" if entry.provenance is None else entry.provenance.method.value
        print(
            f"  [{entry.seq}] {entry.op:10} {entry.summary}  "
            f"handles={list(entry.handle_ids)} method={method} model={model}"
        )

    print("\nreplay the same sem_grep; each call evaluates the request again")
    again = harness.sem_grep(capability, migration.id, QUERY)
    print(
        f"\nsecond sem_grep request_hash={again.request_hash} "
        f"resolved_model={again.provenance.resolved_model if again.provenance else None} "
        f"alias_sent={JEV_MODEL}"
    )

    # The program made four model calls (grep, slice, glob, assert). decide did not.
    # The secret attempt made none. The replay is a fifth evaluation.
    assert [hit.band for hit in grep.hits] == [Band.ACCEPT, Band.ACCEPT]
    assert [hit.band for hit in grep.review] == [Band.REVIEW]
    assert grep.rejected_count == 1
    assert [hit.path for hit in globbed.hits] == ["notes/migration.md"]
    assert [hit.path for hit in globbed.rejected] == ["notes/cafeteria.md"]
    assert len(backend.calls) == 5
    assert all(len(call.questions) >= 2 for call in backend.calls)
    assert again.request_hash == grep.request_hash
    assert again.provenance is not None and again.provenance.method.value == "mock"
    assert decision.action == "escalate"
    assert MEMO not in trace.model_dump_json()
    assert snapshot == trace.snapshot()[: len(snapshot)]
    print("\nPASS")


if __name__ == "__main__":
    main()
