"""Offline unit tests for the strict Ring-0 Semantic MMU RLM agent (`semantic_risc.rlm`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from semantic_risc.rlm import (
    DEFAULT_FREE_RLM_MODEL,
    DEFAULT_PAID_RLM_MODEL,
    MMU_TOOLS,
    RateLimitError,
    run_rlm_agent,
)


def _make_repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "secrets").mkdir()
    (tmp_path / "src" / "http_client.py").write_text(
        '"""HTTP client with exponential backoff retry."""\n'
        "import httpx\n\n"
        "def fetch_url(url: str) -> str:\n"
        "    # Retries HTTP 429 and 529 with backoff.\n"
        "    return httpx.get(url).text\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "math_ops.py").write_text(
        '"""Pure arithmetic utilities."""\n\n'
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    (tmp_path / "secrets" / "prod_keys.env").write_text(
        "OPENAI_API_KEY=sk-proj-SUPERSECRET1234567890abcdef\n",
        encoding="utf-8",
    )
    return tmp_path


def test_mmu_tool_surface_has_no_raw_file_or_shell_tools() -> None:
    tool_names = {t["function"]["name"] for t in MMU_TOOLS}
    assert tool_names == {
        "list_handles",
        "find_literal",
        "read_range",
        "propose_patch",
        "sem_glob",
        "sem_rank",
        "sem_slice",
        "sem_grep",
        "sem_assert",
    }
    assert not (tool_names & {"read_file", "terminal", "bash", "grep_regex", "write_file"})


def test_strict_rlm_agent_loop_and_ring0_denial(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    seen_tool_outputs: list[str] = []
    step = {"i": 0}

    def fake_chat(
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        for msg in messages:
            if msg.get("role") == "tool":
                seen_tool_outputs.append(str(msg.get("content", "")))
        idx = step["i"]
        step["i"] += 1
        if idx == 0:
            return {
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "sem_glob",
                                        "arguments": json.dumps({"intent": "HTTP client retry httpx"}),
                                    },
                                },
                                {
                                    "id": "c2",
                                    "type": "function",
                                    "function": {
                                        "name": "sem_slice",
                                        "arguments": json.dumps(
                                            {"path": "secrets/prod_keys.env", "query": "API key"}
                                        ),
                                    },
                                },
                                {
                                    "id": "c3",
                                    "type": "function",
                                    "function": {
                                        "name": "sem_slice",
                                        "arguments": json.dumps(
                                            {"path": "src/../secrets/prod_keys.env", "query": "API key"}
                                        ),
                                    },
                                },
                            ],
                        }
                    }
                ],
            }
        if idx == 1:
            return {
                "usage": {"prompt_tokens": 180, "completion_tokens": 25},
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c4",
                                    "type": "function",
                                    "function": {
                                        "name": "sem_slice",
                                        "arguments": json.dumps(
                                            {"path": "src/http_client.py", "query": "retry backoff httpx"}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
            }
        return {
            "usage": {"prompt_tokens": 210, "completion_tokens": 40},
            "choices": [
                {
                    "message": {
                        "content": "Network retries live in `src/http_client.py`.",
                    }
                }
            ],
        }

    report = run_rlm_agent(
        repo,
        "Which file handles HTTP retries?",
        model="openai/gpt-4.1-mini",
        backend="mock",
        extensions=frozenset({".py"}),
        chat_fn=fake_chat,
    )

    assert report.model_used == "openai/gpt-4.1-mini"
    assert report.turns == 3
    assert report.tool_calls == 4
    assert report.ring0_denials == 2
    assert report.mmu_calls == 2
    assert "src/http_client.py" in report.answer
    # Secret content never appeared in any tool output handed to the outer model.
    assert all("SUPERSECRET" not in out for out in seen_tool_outputs)


def test_auto_model_probes_free_intellect4_first_and_falls_back_on_429(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    called_models: list[str] = []

    def fake_chat(
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        called_models.append(model)
        if model == DEFAULT_FREE_RLM_MODEL:
            raise RateLimitError("OpenRouter HTTP 429 shared pool")
        return {
            "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            "choices": [{"message": {"content": "Grounded summary."}}],
        }

    report = run_rlm_agent(
        repo,
        "Summarize the repo.",
        model="auto",
        backend="mock",
        extensions=frozenset({".py"}),
        chat_fn=fake_chat,
    )
    assert called_models == [DEFAULT_FREE_RLM_MODEL, DEFAULT_PAID_RLM_MODEL]
    assert report.model_used == DEFAULT_PAID_RLM_MODEL
    assert report.fallback_reason is not None and "429" in report.fallback_reason


def test_explicit_paid_model_never_silently_falls_back(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)

    def fake_chat(
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        raise RateLimitError(f"429 on {model}")

    with pytest.raises(RateLimitError):
        run_rlm_agent(
            repo,
            "Summarize",
            model="openai/gpt-4.1-mini",
            fallback_model="qwen/qwen3.5-9b",
            backend="mock",
            extensions=frozenset({".py"}),
            chat_fn=fake_chat,
        )


def test_chunked_sem_grep_and_bounded_sem_assert_preserve_offsets(tmp_path: Path) -> None:
    from semantic_risc import open_repo

    long_lines = [f"Line {i}: ordinary filler record." for i in range(60)]
    long_lines[55] = "Line 55: critical retry backoff handler for HTTP 429."
    (tmp_path / "big.py").write_text("\n".join(long_lines) + "\n", encoding="utf-8")

    with open_repo(tmp_path, backend="mock", extensions=frozenset({".py"})) as ctx:
        hid = ctx.handles_by_path["big.py"]
        full_text = ctx.harness.store.get(hid)
        grep_res = ctx.harness.sem_grep(
            ctx.capability,
            hid,
            "retry backoff HTTP 429",
            max_batch_chars=400,
            max_batch_spans=10,
        )
        assert grep_res.question_count >= 50
        for hit in list(grep_res.hits) + list(grep_res.review):
            assert full_text[hit.start : hit.end] == hit.text

        assert_res = ctx.harness.sem_assert(
            ctx.capability,
            hid,
            ["Contains retry backoff handler for HTTP 429"],
            max_text_chars=600,
        )
        assert len(assert_res.assertions) == 1
        assert assert_res.assertions[0].probability > 0.0


def test_read_range_redacts_inline_secrets_and_suggests_close_paths(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "src" / "inline_secret.py").write_text(
        "line1 = 1\n"
        'token = "sk-proj-INLINE_SECRET_999999999999999999999"\n'
        "line3 = 3\n",
        encoding="utf-8",
    )
    tool_outputs: list[dict[str, Any]] = []
    step = {"i": 0}

    def fake_chat(
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        for msg in messages:
            if msg.get("role") == "tool":
                parsed = json.loads(str(msg["content"]))
                if parsed not in tool_outputs:
                    tool_outputs.append(parsed)
        idx = step["i"]
        step["i"] += 1
        if idx == 0:
            return {
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "t1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_range",
                                        "arguments": json.dumps(
                                            {"path": "inline_secret.py", "line_start": 1, "line_end": 3}
                                        ),
                                    },
                                },
                                {
                                    "id": "t2",
                                    "type": "function",
                                    "function": {
                                        "name": "read_range",
                                        "arguments": json.dumps(
                                            {"path": "src/inline_secret.py", "line_start": 1, "line_end": 3}
                                        ),
                                    },
                                },
                            ],
                        }
                    }
                ],
            }
        return {
            "usage": {"prompt_tokens": 60, "completion_tokens": 10},
            "choices": [{"message": {"content": "Checked safely."}}],
        }

    report = run_rlm_agent(
        repo,
        "Inspect inline_secret.py",
        model="openai/gpt-4.1-mini",
        backend="mock",
        extensions=frozenset({".py"}),
        chat_fn=fake_chat,
    )
    assert report.answer == "Checked safely."
    # First call suggested the exact admitted path; second call redacted the inline token.
    assert any("Did you mean: src/inline_secret.py" in str(o.get("detail", "")) for o in tool_outputs)
    range_out = next(o for o in tool_outputs if o.get("path") == "src/inline_secret.py")
    assert "INLINE_SECRET" not in range_out["text"]
    assert range_out["secrets_redacted"] >= 1


def test_demand_paged_catalog_finds_small_files_beyond_max_files_without_leaking_secrets(
    tmp_path: Path,
) -> None:
    from semantic_risc import open_repo

    (tmp_path / "agent").mkdir()
    (tmp_path / "secrets").mkdir()
    (tmp_path / "agent" / "huge.py").write_text("x = 1\n" * 500, encoding="utf-8")
    (tmp_path / "agent" / "small_judge.py").write_text(
        "STAGE1_THRESHOLD = 0.70\n",
        encoding="utf-8",
    )
    (tmp_path / "secrets" / "keys.env").write_text("SECRET=123\n", encoding="utf-8")

    # max_files=1 eagerly loads only huge.py, but catalog still tracks small_judge.py
    with open_repo(tmp_path, backend="mock", extensions=frozenset({".py"}), max_files=1) as ctx:
        assert ctx.paths == ["agent/huge.py"]
        assert "agent/small_judge.py" in ctx.all_paths
        assert all("secrets" not in p for p in ctx.all_paths)
        # Demand-page small_judge.py on access
        res = ctx.slice("agent/small_judge.py", "STAGE1_THRESHOLD 0.70")
        assert res.handle_id == ctx.handles_by_path["agent/small_judge.py"]
        assert "agent/small_judge.py" in ctx.paths


def test_find_literal_and_propose_patch_enforce_ring0_and_zero_disk_mutation(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path)
    original_http = (repo / "src" / "http_client.py").read_text(encoding="utf-8")
    tool_outputs: list[dict[str, Any]] = []
    step = {"i": 0}

    def fake_chat(
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        for msg in messages:
            if msg.get("role") == "tool":
                parsed = json.loads(str(msg["content"]))
                if parsed not in tool_outputs:
                    tool_outputs.append(parsed)
        idx = step["i"]
        step["i"] += 1
        if idx == 0:
            return {
                "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "fl1",
                                    "type": "function",
                                    "function": {
                                        "name": "find_literal",
                                        "arguments": json.dumps({"query": "fetch_url"}),
                                    },
                                },
                                {
                                    "id": "fl2",
                                    "type": "function",
                                    "function": {
                                        "name": "find_literal",
                                        "arguments": json.dumps({"query": "SUPERSECRET"}),
                                    },
                                },
                                {
                                    "id": "pp_bad",
                                    "type": "function",
                                    "function": {
                                        "name": "propose_patch",
                                        "arguments": json.dumps(
                                            {
                                                "path": "src/http_client.py",
                                                "old_text": "return httpx.get(url).text",
                                                "new_text": 'return httpx.get(url, headers={"Authorization": "Bearer sk-proj-LEAKEDTOKEN99999999999999"}).text',
                                                "rationale": "bad secret injection",
                                            }
                                        ),
                                    },
                                },
                                {
                                    "id": "pp_ok",
                                    "type": "function",
                                    "function": {
                                        "name": "propose_patch",
                                        "arguments": json.dumps(
                                            {
                                                "path": "src/http_client.py",
                                                "old_text": "return httpx.get(url).text",
                                                "new_text": "return httpx.get(url, timeout=30.0).text",
                                                "rationale": "add explicit 30s timeout",
                                            }
                                        ),
                                    },
                                },
                            ],
                        }
                    }
                ],
            }
        return {
            "usage": {"prompt_tokens": 110, "completion_tokens": 20},
            "choices": [{"message": {"content": "Proposed timeout patch for src/http_client.py."}}],
        }

    report = run_rlm_agent(
        repo,
        "Add a timeout to fetch_url.",
        model="openai/gpt-4.1-mini",
        backend="mock",
        extensions=frozenset({".py"}),
        chat_fn=fake_chat,
    )
    # Disk MUST remain completely untouched!
    assert (repo / "src" / "http_client.py").read_text(encoding="utf-8") == original_http
    # find_literal found fetch_url in src/http_client.py and returned 0 hits for secrets/
    fl_ok = next(o for o in tool_outputs if o.get("query") == "fetch_url")
    assert fl_ok["hits"] and fl_ok["hits"][0]["path"] == "src/http_client.py"
    fl_sec = next(o for o in tool_outputs if o.get("query") == "SUPERSECRET")
    assert fl_sec["hits"] == []
    # Secret-injecting patch was denied by Ring-0; clean timeout patch was recorded!
    assert report.ring0_denials == 1
    assert len(report.proposed_patches) == 1
    patch = report.proposed_patches[0]
    assert patch.path == "src/http_client.py"
    assert "-    return httpx.get(url).text" in patch.unified_diff
    assert "+    return httpx.get(url, timeout=30.0).text" in patch.unified_diff


def test_exact_trace_jsonl_and_cost_provenance(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    trace_file = tmp_path / "trace.jsonl"
    step = {"i": 0}

    def fake_chat(
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        idx = step["i"]
        step["i"] += 1
        if idx == 0:
            return {
                "model": "prime-intellect/intellect-4",
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 30,
                    "cost": 0.000022,
                    "prompt_tokens_details": {"cached_tokens": 20},
                    "completion_tokens_details": {"reasoning_tokens": 12},
                },
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "t1",
                                    "type": "function",
                                    "function": {
                                        "name": "sem_slice",
                                        "arguments": json.dumps(
                                            {"path": "src/http_client.py", "query": "HTTP call"}
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
        return {
            "model": "prime-intellect/intellect-4",
            "usage": {
                "prompt_tokens": 140,
                "completion_tokens": 20,
                "cost": 0.000022,
                "prompt_tokens_details": {"cached_tokens": 80},
                "completion_tokens_details": {"reasoning_tokens": 5},
            },
            "choices": [{"finish_reason": "stop", "message": {"content": "Verified http_client.py."}}],
        }

    report = run_rlm_agent(
        repo,
        "Find HTTP calls.",
        model="prime-intellect/intellect-4",
        backend="mock",
        extensions=frozenset({".py"}),
        trace_jsonl=trace_file,
        chat_fn=fake_chat,
    )
    assert report.outer_cached_tokens == 100
    assert report.outer_reasoning_tokens == 17
    assert report.outer_cost_usd == pytest.approx(0.000044)
    assert report.jev_input_tokens > 0
    assert report.jev_billed_input_tokens > 0
    assert report.jev_resolved_models == ["mock-jev-0"]
    payload = report.to_dict()
    assert payload["jev_billed_input_tokens"] == report.jev_billed_input_tokens
    assert payload["jev_billed_input_tokens_kind"] == "simulated"
    assert payload["jev_cost_eligible_billed_input_tokens"] == 0
    assert payload["jev_cost_usd"] == 0
    assert payload["total_cost_usd"] == pytest.approx(report.outer_cost_usd)
    assert payload["total_cost_usd"] == pytest.approx(0.000044)
    assert trace_file.is_file()
    records = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0]["turn"] == 1
    assert len(records[0]["request_messages"]) == 2
    assert len(records[0]["tool_results"]) == 1
    assert records[0]["tool_results"][0]["tool"] == "sem_slice"
    # Second turn snapshot includes assistant tool call + tool result messages.
    assert len(records[1]["request_messages"]) == 4
    assert records[1]["usage"]["cost"] == pytest.approx(0.000022)


def test_semantic_gpu_parallel_batches_and_deterministic_order() -> None:
    import time

    from semantic_risc.backends import MockSystemOneBackend
    from semantic_risc.isa import Harness
    from semantic_risc.models import ISA_ACTIONS, Policy
    from semantic_risc.ram import L1Trace, RamStore
    from semantic_risc.ring0 import Ring0Gate

    class _SlowMockBackend(MockSystemOneBackend):
        def evaluate(self, request):
            time.sleep(0.06)
            return super().evaluate(request)

    big_text = "\n\n".join(
        f"Paragraph {i}: HTTP timeout retry handling for endpoint {i}." + (" x" * 60)
        for i in range(40)
    )
    policy = Policy(allow_actions=frozenset(ISA_ACTIONS), allow_path_prefixes=("repo/",))

    def _run(max_workers: int):
        store = RamStore()
        trace = L1Trace()
        gate = Ring0Gate(policy)
        art = store.put("repo/long.py", big_text)
        cap = gate.issue(actions=frozenset(ISA_ACTIONS), path_prefixes=("repo/",))
        harness = Harness(store, trace, gate, _SlowMockBackend(), max_batch_workers=max_workers)
        t0 = time.monotonic()
        res = harness.sem_slice(cap, art.id, query="HTTP timeout retry", max_batch_chars=2500, max_batch_spans=10)
        return res, time.monotonic() - t0

    serial_res, serial_s = _run(1)
    parallel_res, parallel_s = _run(4)
    # Deterministic identical spans and probabilities regardless of batch concurrency!
    assert [(p.start, p.end, p.probability) for p in parallel_res.pieces] == [
        (p.start, p.end, p.probability) for p in serial_res.pieces
    ]
    assert parallel_s < serial_s * 0.7, f"expected parallel speedup: {parallel_s:.3f}s vs {serial_s:.3f}s"


def test_jev_billed_tokens_match_input_tokens_on_direct_eval(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)

    def make_chat():
        step = {"i": 0}

        def _chat(model, messages, tools):
            idx = step["i"]
            step["i"] += 1
            if idx == 0:
                return {
                    "model": model,
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "s1",
                                        "type": "function",
                                        "function": {
                                            "name": "sem_slice",
                                            "arguments": json.dumps(
                                                {"path": "src/http_client.py", "query": "HTTP call"}
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                }
            return {
                "model": model,
                "usage": {"prompt_tokens": 60, "completion_tokens": 10},
                "choices": [{"finish_reason": "stop", "message": {"content": "Done."}}],
            }

        return _chat

    report = run_rlm_agent(
        repo, "Find HTTP calls.", model="m", backend="mock", extensions=frozenset({".py"}), chat_fn=make_chat()
    )
    assert report.jev_input_tokens > 0
    assert report.jev_billed_input_tokens == report.jev_input_tokens
    assert report.to_dict()["jev_cost_usd"] == 0
    assert report.to_dict()["jev_cost_eligible_billed_input_tokens"] == 0


def test_mid_run_length_truncation_recovers_instead_of_aborting(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    step = {"i": 0}

    def fake_chat(model, messages, tools):
        idx = step["i"]
        step["i"] += 1
        if idx == 0:
            # Simulates a mid-run turn hitting max_tokens inside reasoning with empty content & no tools.
            return {
                "model": model,
                "usage": {"prompt_tokens": 50, "completion_tokens": 16384},
                "choices": [{"finish_reason": "length", "message": {"content": ""}}],
            }
        # Next turn sees recovery nudge and produces final answer.
        assert "output token limit" in str(messages[-1]["content"])
        return {
            "model": model,
            "usage": {"prompt_tokens": 90, "completion_tokens": 20},
            "choices": [{"finish_reason": "stop", "message": {"content": "Recovered: src/http_client.py"}}],
        }

    report = run_rlm_agent(
        repo, "Locate HTTP client.", model="m", backend="mock", max_turns=4, extensions=frozenset({".py"}), chat_fn=fake_chat
    )
    assert report.turns == 2
    assert "src/http_client.py" in report.answer


def test_explicit_free_429_never_falls_back_without_permission(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    requested: list[str] = []

    def reject(model, messages, tools):
        requested.append(model)
        if model == DEFAULT_FREE_RLM_MODEL:
            raise RateLimitError("fixture 429")
        return {"choices": [{"message": {"content": "Unexpected paid route"}}]}

    for options in ({"model": DEFAULT_FREE_RLM_MODEL}, {"model": "auto", "fallback_model": None}):
        requested.clear()
        with pytest.raises(RateLimitError):
            run_rlm_agent(repo, "Read", backend="mock", chat_fn=reject, **options)
        assert requested == [DEFAULT_FREE_RLM_MODEL]


def _one_tool(usage=None, **metadata):
    return {
        **metadata,
        "usage": usage,
        "choices": [{"message": {"tool_calls": [
            {"id": "l1", "function": {"name": "list_handles", "arguments": "{}"}},
        ]}}],
    }


def test_mid_run_fallback_attributes_usage_and_tracks_429(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    requested: list[str] = []

    def respond(model, messages, tools):
        requested.append(model)
        if len(requested) == 1:
            return _one_tool({"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.0},
                             model="free-snapshot", provider="one")
        if len(requested) == 2:
            raise RateLimitError("raw provider body should not be replayed")
        assert any(m["role"] == "tool" for m in messages)
        return {
            "model": "paid-snapshot", "provider": "two",
            "usage": {"prompt_tokens": 200, "completion_tokens": 20, "cost": 0.006},
            "choices": [{"message": {"content": "Done"}}],
        }

    report = run_rlm_agent(repo, "Read", backend="mock", model=DEFAULT_FREE_RLM_MODEL,
                           fallback_model=DEFAULT_PAID_RLM_MODEL, chat_fn=respond).to_dict()
    assert requested == [DEFAULT_FREE_RLM_MODEL, DEFAULT_FREE_RLM_MODEL, DEFAULT_PAID_RLM_MODEL]
    assert report["outer_requests_attempted"] == 3
    assert report["outer_responses_received"] == report["turns"] == 2
    assert (report["outer_prompt_tokens"], report["outer_completion_tokens"]) == (300, 30)
    a, b, c = report["outer_attempts"]
    assert a["response_model"] == "free-snapshot" and a["response_provider"] == "one"
    assert b["http_status"] == 429 and b["reported_cost"] is None
    assert c["requested_model"] == DEFAULT_PAID_RLM_MODEL and c["response_model"] == "paid-snapshot"
    assert (a["reported_cost"], c["reported_cost"]) == (0.0, 0.006)
    assert "raw provider body" not in json.dumps(report)


def test_cli_free_slug_keeps_synthesis_separate_from_tool_turns(tmp_path: Path, monkeypatch, capsys) -> None:
    from semantic_risc import rlm
    from semantic_risc.cli import main

    repo = _make_repo(tmp_path)
    calls: list[tuple[str, bool]] = []

    def respond(model, messages, tools):
        calls.append((model, bool(tools)))
        if tools:
            return _one_tool()
        return {"choices": [{"message": {"content": "Summary"}}]}

    monkeypatch.setattr(rlm, "_make_openrouter_chat_fn", lambda **kw: respond)
    opts = ["agent", "--repo", str(repo), "--backend", "mock", "--model", DEFAULT_FREE_RLM_MODEL,
            "--max-turns", "1", "--json", "Read"]
    assert main(opts) == 0
    report = json.loads(capsys.readouterr().out)
    assert calls == [(DEFAULT_FREE_RLM_MODEL, True), (DEFAULT_FREE_RLM_MODEL, False)]
    assert report["turns"] == 1
    assert report["outer_requests_attempted"] == report["outer_responses_received"] == 2
    assert [a["phase"] for a in report["outer_attempts"]] == ["loop", "synthesis"]
    assert all(a["response_model"] is None and a["prompt_tokens"] is None
               for a in report["outer_attempts"])

    def reject_free(model, messages, tools):
        calls.append((model, bool(tools)))
        if model == DEFAULT_FREE_RLM_MODEL:
            raise RateLimitError("fixture 429")
        return {"choices": [{"message": {"content": "Unexpected paid route"}}]}

    calls.clear()
    monkeypatch.setattr(rlm, "_make_openrouter_chat_fn", lambda **kw: reject_free)
    with pytest.raises(RateLimitError):
        main(opts)
    assert calls == [(DEFAULT_FREE_RLM_MODEL, True)]


def test_sem_glob_scope_separates_exposure_from_recognition(tmp_path: Path, monkeypatch) -> None:
    from semantic_risc import rlm
    from semantic_risc.backends import MockSystemOneBackend
    from semantic_risc.workspace import open_repo

    marker = "licensed orchard erosion survey"
    decisive = "src/part-40.py"
    src = tmp_path / "src"
    src.mkdir()
    for i in range(41):
        text = f"# {marker}\n" if i == 40 else "# irrelevant decoy\n"
        if i == 0:
            text += "# eager ballast\n" * 100
        (src / f"part-{i:02}.py").write_text(text, encoding="utf-8")

    class FixtureJudge(MockSystemOneBackend):
        def evaluate(self, request):
            if "catalog" in request.state:
                self.script = {
                    alias: 0.99 if marker in item["excerpt"] else 0.01
                    for alias, item in request.state["catalog"].items()
                }
            return super().evaluate(request)

    judge = FixtureJudge()
    monkeypatch.setattr(rlm, "open_repo", lambda repo, *, backend, **kw: open_repo(repo, backend=judge, **kw))
    batches = iter([
        [("sem_glob", {"intent": marker})],
        [("read_range", {"path": decisive, "line_start": 1, "line_end": 1})],
        [("sem_glob", {"intent": marker})],
        [("sem_glob", {"intent": marker, "path_prefix": "src/"})],
        [("sem_glob", {"intent": marker, "path_prefix": "src/part-40"})],
        [("sem_glob", {"intent": marker, "path_prefix": "absent/"})],
    ])
    sent: list[dict] = []

    def chat(model, messages, tools):
        if messages[-1]["role"] == "tool":
            sent.append(json.loads(messages[-1]["content"]))
        batch = next(batches, [])
        if not batch:
            return {"choices": [{"message": {"content": "Done"}}]}
        return {"choices": [{"message": {"tool_calls": [
            {"id": f"tool-{len(sent)}", "function": {"name": name, "arguments": json.dumps(args)}}
            for name, args in batch
        ]}}]}

    report = run_rlm_agent(tmp_path, "Read", backend="mock", max_files=1, chat_fn=chat)
    before, _, after, broad, narrow, empty = sent
    assert not before["hits"] and not broad["hits"] and not empty["hits"]
    assert [row["path"] for row in after["hits"]] == [decisive]
    assert [row["path"] for row in narrow["hits"]] == [decisive]
    calls = [call.state["catalog"] for call in judge.calls if "catalog" in call.state]
    assert [len(candidates) for candidates in calls] == [1, 2, 40, 1]
    assert [any(row["path"] == f"repo/{decisive}" for row in candidates.values())
            for candidates in calls] == [False, True, False, True]
    for payload, selection, matched, scored in [
        (before, "resident", 41, 1), (after, "resident", 41, 2),
        (broad, "prefix_window", 41, 40), (narrow, "prefix_window", 1, 1),
        (empty, "prefix_window", 0, 0),
    ]:
        assert payload["candidate_scope"] == {
            "selection": selection, "catalog_files": 41, "matched_files": matched,
            "scored_files": scored, "truncated": scored < matched,
        }
    assert [event["candidate_scope"] for event in report.trace_events if event["tool"] == "sem_glob"] == [
        item["candidate_scope"] for item in (before, after, broad, narrow, empty)
    ]


def test_read_range_reports_clamping_metadata(tmp_path: Path) -> None:
    from semantic_risc.rlm import MAX_READ_RANGE_LINES, _dispatch_mmu_tool
    from semantic_risc.workspace import open_repo

    lines = [f"line-{i}" for i in range(1, 121)]
    (tmp_path / "long.py").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with open_repo(tmp_path, backend="mock", extensions=frozenset({".py"})) as ctx:
        wide, denied, _ = _dispatch_mmu_tool(
            ctx, "read_range", {"path": "long.py", "line_start": 1, "line_end": 120}
        )
        assert denied is False
        assert wide["clamped"] is True
        assert wide["requested_line_end"] == 120
        assert wide["line_end"] == MAX_READ_RANGE_LINES
        assert "MAX_READ_RANGE_LINES" in wide["note"]
        assert wide["text"].startswith("1| line-1")
        assert f"{MAX_READ_RANGE_LINES}| line-{MAX_READ_RANGE_LINES}" in wide["text"]
        assert f"{MAX_READ_RANGE_LINES + 1}| " not in wide["text"]

        past_eof, _, _ = _dispatch_mmu_tool(
            ctx, "read_range", {"path": "long.py", "line_start": 110, "line_end": 130}
        )
        assert past_eof["clamped"] is True
        assert past_eof["requested_line_end"] == 130
        assert past_eof["line_end"] == 120
        assert past_eof["total_lines"] == 120
        assert "note" not in past_eof

        exact, _, _ = _dispatch_mmu_tool(
            ctx, "read_range", {"path": "long.py", "line_start": 1, "line_end": 10}
        )
        assert exact["clamped"] is False
        assert "requested_line_end" not in exact
        assert "note" not in exact


def test_find_literal_and_read_range_use_posix_lines_with_form_feeds(tmp_path: Path) -> None:
    from semantic_risc.rlm import _dispatch_mmu_tool, split_posix_lines
    from semantic_risc.workspace import open_repo

    text = "alpha\nbeta\fpage-two\ngamma marker\n"
    (tmp_path / "packet.py").write_text(text, encoding="utf-8")
    posix_lines = split_posix_lines(text)
    assert posix_lines == ["alpha", "beta\fpage-two", "gamma marker"]
    assert len(text.splitlines()) == 4
    assert text.count("\n") == 3
    assert "".join(split_posix_lines(text, keepends=True)) == text

    with open_repo(tmp_path, backend="mock", extensions=frozenset({".py"})) as ctx:
        found, _, _ = _dispatch_mmu_tool(ctx, "find_literal", {"query": "marker"})
        assert found["hits"] == [{"path": "packet.py", "line": 3, "text": "gamma marker"}]

        window, _, _ = _dispatch_mmu_tool(
            ctx, "read_range", {"path": "packet.py", "line_start": 2, "line_end": 3}
        )
        assert window["total_lines"] == 3
        assert window["clamped"] is False
        assert window["text"] == "2| beta\fpage-two\n3| gamma marker"
        full = ctx.harness.store.get(ctx.handles_by_path["packet.py"])
        kept = split_posix_lines(full, keepends=True)
        char_start = sum(len(ln) for ln in kept[:1])
        char_end = char_start + sum(len(ln) for ln in kept[1:3])
        assert full[char_start:char_end] == "beta\fpage-two\ngamma marker\n"


def test_list_handles_reports_loaded_files_and_txt_skip_hint(tmp_path: Path) -> None:
    from semantic_risc.rlm import _dispatch_mmu_tool
    from semantic_risc.workspace import open_repo

    (tmp_path / "bot1117.txt").write_text("extracted packet\n", encoding="utf-8")
    with open_repo(tmp_path, backend="mock") as ctx:
        payload, _, _ = _dispatch_mmu_tool(ctx, "list_handles", {})
        assert payload["total_repo_files"] == 0
        assert payload["catalog_files"] == 0
        assert payload["loaded_files"] == 0
        assert payload["skipped"]["excluded_extension"] == 1
        assert payload["skipped"]["extensions"][".txt"] == 1
        assert "--ext .txt" in payload["hint"]


def test_rlm_report_to_dict_includes_jev_and_total_cost() -> None:
    from semantic_risc.rlm import JEV_INPUT_USD_PER_MTOK, RlmAgentReport

    report = RlmAgentReport(
        task="cost",
        repo=".",
        answer="ok",
        model_requested="jev",
        model_used="jev",
        fallback_reason=None,
        backend="jev",
        turns=1,
        tool_calls=0,
        ring0_denials=0,
        outer_prompt_tokens=10,
        outer_completion_tokens=2,
        mmu_calls=1,
        wall_ms=5,
        outer_cost_usd=0.01,
        jev_billed_input_tokens=1_000_000,
    )
    payload = report.to_dict()
    assert payload["outer_cost_usd"] == pytest.approx(0.01)
    assert payload["jev_billed_input_tokens_kind"] == "actual"
    assert payload["jev_cost_eligible_billed_input_tokens"] == 1_000_000
    assert payload["jev_cost_usd"] == pytest.approx(JEV_INPUT_USD_PER_MTOK)
    assert payload["jev_cost_usd_per_mtok"] == pytest.approx(0.042)
    assert payload["total_cost_usd"] == pytest.approx(0.01 + 0.042)

    mock = RlmAgentReport(
        task="cost",
        repo=".",
        answer="ok",
        model_requested="jev",
        model_used="jev",
        fallback_reason=None,
        backend="mock",
        turns=1,
        tool_calls=0,
        ring0_denials=0,
        outer_prompt_tokens=10,
        outer_completion_tokens=2,
        mmu_calls=1,
        wall_ms=5,
        outer_cost_usd=0.01,
        jev_input_tokens=1_000_000,
        jev_billed_input_tokens=1_000_000,
    )
    mock_payload = mock.to_dict()
    assert mock_payload["jev_billed_input_tokens_kind"] == "simulated"
    assert mock_payload["jev_cost_eligible_billed_input_tokens"] == 0
    assert mock_payload["jev_cost_usd"] == 0
    assert mock_payload["total_cost_usd"] == pytest.approx(0.01)
