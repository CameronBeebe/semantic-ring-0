"""Offline tests for chunked sem_slice and the scaled multi-repo benchmark."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from semantic_risc import Harness, L1Trace, RamStore, Ring0Gate
from semantic_risc.backends import MockSystemOneBackend
from semantic_risc.models import ISA_ACTIONS, Policy
from semantic_risc.ring0 import Ring0Denied


def test_chunked_sem_slice_preserves_exact_offsets_and_batches_large_doc() -> None:
    store = RamStore()
    trace = L1Trace()
    gate = Ring0Gate(
        Policy(
            allow_actions=ISA_ACTIONS,
            allow_path_prefixes=("src/",),
            deny_path_prefixes=("secrets/",),
        )
    )
    backend = MockSystemOneBackend()
    harness = Harness(store, trace, gate, backend)
    cap = gate.issue(ISA_ACTIONS, ("src/",))

    # Build a ~30,000-char document with distinct sentences across multiple batches.
    sentences = [
        f"Sentence {i:03d}: ordinary configuration metadata paragraph without network calls."
        if i % 15 != 0
        else f"Sentence {i:03d}: security policy check validates auth token before urllib network request."
        for i in range(360)
    ]
    full_text = "\n".join(sentences)
    assert len(full_text) > 25_000

    art = store.put("src/large_module.py", full_text)
    result = harness.sem_slice(
        cap,
        art.id,
        query="security policy check urllib network",
        max_batch_chars=8000,
        max_batch_spans=40,
    )
    assert len(backend.calls) >= 4
    assert trace[-1].detail["batches"] == len(backend.calls)
    assert result.question_count == len(sentences)
    assert result.provenance is not None
    assert result.provenance.usage.input_tokens > 0
    for piece in (*result.pieces, *result.review):
        assert full_text[piece.start : piece.end] == piece.text

    # Ring-0 still denies secrets before any backend call even under chunked mode.
    secret = store.put("secrets/prod.env", "API_KEY=secret")
    calls_before = len(backend.calls)
    with pytest.raises(Ring0Denied):
        harness.sem_slice(cap, secret.id, query="secret", max_batch_chars=100)
    assert len(backend.calls) == calls_before


def test_eval_scaled_repos_cli_mock(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_json = tmp_path / "scaled.json"
    out_md = tmp_path / "scaled.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "benchmarks" / "eval_scaled_repos.py"),
            "--repos",
            str(repo_root),
            "--max-files-per-repo",
            "4",
            "--max-commits-per-repo",
            "3",
            "--backend",
            "mock",
            "--json",
            str(out_json),
            "--markdown",
            str(out_md),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.exists() and out_md.exists()
    assert "AGGREGATE" in out_md.read_text(encoding="utf-8")
