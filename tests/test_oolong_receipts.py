"""No-provider regression fixtures for OOLONG run evidence."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import eval_oolong as oolong


def sample(i=1, text="Lunch today?"):
    return {
        "id": i, "context_window_id": 999, "dataset": "spam", "context_len": 1024,
        "task": "TASK_TYPE.MOST_FREQ", "answer_type": "ANSWER_TYPE.LABEL",
        "question": "Which label is most common? Give 'Label: answer' where answer is one of the labels: ham, spam.",
        "answer": "['ham']",
        "context_window_text": f"Date: Jan 01, 2024 || User: 101 || Instance: {text}\n",
    }


def response(text):
    return {
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": .001},
        "choices": [{"message": {"content": text}}],
    }


def configure_fake(monkeypatch):
    calls = []

    def fake_chat(model, messages, tools):
        calls.append(messages)
        return response("Label: ham")

    monkeypatch.setattr(oolong, "_make_openrouter_chat_fn", lambda **kwargs: fake_chat)
    return calls


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def args(out, inp=None, arms="direct-llm"):
    result = ["--out-dir", str(out), "--arms", arms, "--backend", "mock",
              "--model", "mock/audit", "--workers", "1"]
    if inp is not None:
        result += ["--input-jsonl", str(inp)]
    return result


def test_reused_run_directory_preserves_first_receipt(tmp_path, monkeypatch):
    calls = configure_fake(monkeypatch)
    first = write_rows(tmp_path / "a.jsonl", [sample(1)])
    second = write_rows(tmp_path / "b.jsonl", [sample(2)])
    out = tmp_path / "run"
    assert oolong.main(args(out, first)) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert len(calls) == 1
    with pytest.raises(SystemExit, match="fresh|nonempty"):
        oolong.main(args(out, second))
    assert len(calls) == 1
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_fetched_rows_hash_pins_content_not_only_ids(tmp_path, monkeypatch):
    configure_fake(monkeypatch)
    current = [sample(1, "First context")]
    monkeypatch.setattr(oolong, "fetch_oolong_subset", lambda *a, **k: current[:])
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    assert oolong.main(args(out_a)) == 0
    current[:] = [sample(1, "Changed context")]
    assert oolong.main(args(out_b)) == 0
    a = json.loads((out_a / "manifest.json").read_text())
    b = json.loads((out_b / "manifest.json").read_text())
    assert a["instance_ids"] == b["instance_ids"]
    assert a["input_sha256"] != b["input_sha256"]


def test_fallback_labels_are_not_silently_replayed():
    map_calls = []

    def chat(model, messages, tools):
        if "batch text classifier" in messages[0]["content"]:
            map_calls.append(1)
            return response("not JSON" if len(map_calls) == 1 else '{"i0": "spam"}')
        return response("Label: ham")

    cache, lock = {}, threading.Lock()
    kw = {"model": "mock/audit", "chat_fn": chat, "llm_batch_cache": cache, "llm_cache_lock": lock}
    first = oolong.run_decomposed_llm_arm(sample(), **kw)
    second = oolong.run_decomposed_llm_arm(sample(), **kw)
    third = oolong.run_decomposed_llm_arm(sample(), **kw)
    assert first["leaf_parse_fallbacks"] == 1
    assert second["leaf_llm_cache_misses"] == 1
    assert second["leaf_parse_fallbacks"] == 0
    assert third["leaf_llm_cache_hits"] == 1
    assert len(map_calls) == 2


def test_duplicate_keys_rejected_before_provider_calls(tmp_path, monkeypatch):
    calls = configure_fake(monkeypatch)
    repeated = write_rows(tmp_path / "dup.jsonl", [sample(), sample()])
    single = write_rows(tmp_path / "single.jsonl", [sample()])
    with pytest.raises(SystemExit, match="duplicate"):
        oolong.main(args(tmp_path / "run_a", repeated))
    with pytest.raises(SystemExit, match="duplicate"):
        oolong.main(args(tmp_path / "run_b", single, "direct-llm,direct-llm"))
    assert calls == []


def test_changed_identity_resume_is_read_only(tmp_path, monkeypatch):
    calls = configure_fake(monkeypatch)
    inp = write_rows(tmp_path / "a.jsonl", [sample()])
    out = tmp_path / "run"
    assert oolong.main(args(out, inp)) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(SystemExit, match="identity"):
        oolong.main(args(out, inp) + ["--resume", "--model", "mock/other"])
    assert len(calls) == 1
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_same_identity_resume_keeps_success_and_retries_error(tmp_path, monkeypatch):
    calls = []

    def chat(model, messages, tools):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("fake transient")
        return response("Label: ham")

    monkeypatch.setattr(oolong, "_make_openrouter_chat_fn", lambda **kw: chat)
    inp = write_rows(tmp_path / "a.jsonl", [sample(1), sample(2)])
    out = tmp_path / "run"
    assert oolong.main(args(out, inp)) == 0
    manifest_before = (out / "manifest.json").read_bytes()
    assert oolong.main(args(out, inp) + ["--resume", "--leaf-workers", "2"]) == 0
    assert len(calls) == 3
    rows = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and {r["id"] for r in rows} == {1, 2}
    assert all(r["error"] is None for r in rows)
    before = json.loads(manifest_before)
    after = json.loads((out / "manifest.json").read_text())
    assert after["run_identity"] == before["run_identity"]
    pricing_keys = {
        "pricing_source", "pricing_fetched_utc", "pricing_model", "resolved_provider",
        "resolved_endpoint", "endpoint_match", "returned_endpoints", "discount",
        "promo_prompt_usd_per_mtok", "promo_completion_usd_per_mtok",
        "promo_input_cache_read_usd_per_mtok", "regular_prompt_usd_per_mtok",
        "regular_completion_usd_per_mtok", "regular_input_cache_read_usd_per_mtok",
        "billed_cost_usd", "regular_list_cost_usd", "pricing_note",
        "jev_pricing_usd_per_mtok", "jev_pricing_source", "jev_pricing_note",
        "pricing_unavailable_reason",
    }
    assert {k: v for k, v in after.items() if k not in pricing_keys} == {
        k: v for k, v in before.items() if k not in pricing_keys
    }


def test_resume_rejects_out_of_cohort_rows(tmp_path, monkeypatch):
    calls = configure_fake(monkeypatch)
    inp = write_rows(tmp_path / "a.jsonl", [sample()])
    out = tmp_path / "run"
    assert oolong.main(args(out, inp)) == 0
    results = out / "results.jsonl"
    row = json.loads(results.read_text())
    row["id"] = 123456
    results.write_text(json.dumps(row) + "\n")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(SystemExit, match="unexpected"):
        oolong.main(args(out, inp) + ["--resume"])
    assert len(calls) == 1
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_aalcr_changed_judge_and_documents_refused(tmp_path, monkeypatch):
    import eval_aalcr as aalcr
    data = tmp_path / "data"
    data.mkdir()
    (data / "AA-LCR_Dataset.csv").write_text("fixture")
    root = data / "lcr"
    doc = root / "cat" / "set"
    doc.mkdir(parents=True)
    (doc / "a.txt").write_text("first document")
    row = {"question_id": "1", "document_category": "cat", "document_set_id": "set",
           "question": "What?", "answer": "one", "input_tokens": "100"}
    monkeypatch.setattr(aalcr, "DEFAULT_CACHE_DIR", data)
    monkeypatch.setattr(aalcr, "ensure_aalcr_data", lambda d: ([row], root))
    calls = []

    def chat(model, messages, tools):
        calls.append(model)
        return response("CORRECT" if model == "mock/judge" else "one")

    monkeypatch.setattr(aalcr, "_make_openrouter_chat_fn", lambda **kw: chat)
    out = tmp_path / "aalcr"
    args = ["--backend", "mock", "--model", "mock/answer", "--judge-model", "mock/judge",
            "--arms", "direct-llm", "--workers", "1", "--out-dir", str(out)]
    assert aalcr.main(args) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    assert len(calls) == 2
    with pytest.raises(SystemExit, match="identity"):
        aalcr.main(args + ["--resume", "--judge-model", "mock/other"])
    (doc / "a.txt").write_text("changed document")
    with pytest.raises(SystemExit, match="identity"):
        aalcr.main(args + ["--resume"])
    assert len(calls) == 2
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()} == before


def numeric_sample(i=1, gold="['10']"):
    return {
        "id": i, "context_window_id": 900 + i, "dataset": "spam", "context_len": 1024,
        "task": "TASK_TYPE.COUNT", "answer_type": "ANSWER_TYPE.NUMERIC",
        "question": "How many ham items? Give 'Label: answer' where answer is one of the labels: ham, spam.",
        "answer": gold,
        "context_window_text": (
            "Date: Jan 01, 2024 || User: 101 || Instance: Lunch today?\n"
            "Date: Jan 02, 2024 || User: 102 || Instance: Free prize!\n"
        ),
    }


def test_max_cost_rejects_nonfinite_and_negative_unless_explicit_unlimited(tmp_path, monkeypatch):
    calls = configure_fake(monkeypatch)
    inp = write_rows(tmp_path / "a.jsonl", [sample(1)])
    for bad in ("nan", "NaN", "inf", "-inf", "-0.01", "not-a-number"):
        with pytest.raises(SystemExit):
            oolong.main(args(tmp_path / f"bad_{bad}", inp) + ["--max-cost", bad])
    assert calls == []
    out_unlim = tmp_path / "unlimited"
    assert oolong.main(args(out_unlim, inp) + ["--max-cost", "unlimited"]) == 0
    assert len(calls) == 1
    summary = json.loads((out_unlim / "summary.json").read_text())
    assert summary["budget"]["mode"] == "unlimited"
    assert summary["budget"]["max_cost_usd"] is None
    assert summary["budget"]["budget_exceeded"] is False
    inv = [json.loads(ln) for ln in (out_unlim / "invocations.jsonl").read_text().splitlines()]
    assert inv[-1]["max_cost_usd"] is None and inv[-1]["budget_mode"] == "unlimited"


def test_budget_fixture_1_overshoot_without_admission_refusal(tmp_path, monkeypatch):
    """PR #52 fixture 1: 1 task, 2 arms, $0.01 each, cap $0.015 -> both admitted, $0.02 overshoot flagged."""
    def fake_chat(model, messages, tools):
        if "batch text classifier" in messages[0]["content"]:
            return {
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "cost": 0.005},
                "choices": [{"message": {"content": '{"i0": "ham", "i1": "spam"}'}}],
            }
        cost = 0.005 if "Ring-0 aggregate statistics" in messages[-1]["content"] else 0.01
        return {
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": cost},
            "choices": [{"message": {"content": "Answer: 10"}}],
        }

    monkeypatch.setattr(oolong, "_make_openrouter_chat_fn", lambda **kw: fake_chat)
    inp = write_rows(tmp_path / "f1.jsonl", [numeric_sample(1)])
    out = tmp_path / "run_f1"
    assert oolong.main(
        args(out, inp, "direct-llm,decomposed-llm") + ["--max-cost", "0.015"]
    ) == 0
    summary = json.loads((out / "summary.json").read_text())
    budget = summary["budget"]
    assert budget["mode"] == "soft_admission_stop"
    assert budget["max_cost_usd"] == 0.015
    assert budget["settled_spend_usd_est"] == pytest.approx(0.02)
    assert budget["admission_refused"] is False
    assert budget["admission_refused_count"] == 0
    assert budget["budget_overshoot"] is True
    assert budget["overshoot_usd_est"] == pytest.approx(0.005)
    assert budget["budget_exceeded"] is True
    assert summary["budget_exceeded"] is True
    assert summary["cohort"]["expected_keys"] == 2
    assert summary["cohort"]["completed_keys"] == 2
    assert summary["cohort"]["failed_keys"] == 0
    assert summary["cohort"]["unattempted_keys"] == 0


def test_budget_fixture_2_partial_completion_paired_vs_full_cohort_bounds(tmp_path, monkeypatch):
    """PR #52 fixture 2: 2 tasks, arms A/B ($0.01 each), cap $0.025 -> A1,B1,A2 run; B2 unattempted."""
    calls = [0]

    def fake_chat(model, messages, tools):
        if "batch text classifier" in messages[0]["content"]:
            return {
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "cost": 0.005},
                "choices": [{"message": {"content": '{"i0": "ham", "i1": "spam"}'}}],
            }
        calls[0] += 1
        # Execution order with workers=1: A1 (call 1), B1 synthesis (call 2), A2 (call 3); B2 refused.
        if calls[0] == 1:
            ans, cost = "Answer: 999999", 0.01  # A1 = 0.0
        elif calls[0] == 2:
            ans, cost = "Answer: 7", 0.005  # B1 = 0.75**3 = 0.421875 (+0.005 MAP = 0.01 total)
        else:
            ans, cost = "Answer: 10", 0.01  # A2 = 1.0
        return {
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": cost},
            "choices": [{"message": {"content": ans}}],
        }

    monkeypatch.setattr(oolong, "_make_openrouter_chat_fn", lambda **kw: fake_chat)
    inp = write_rows(tmp_path / "f2.jsonl", [numeric_sample(1), numeric_sample(2)])
    out = tmp_path / "run_f2"
    assert oolong.main(
        args(out, inp, "direct-llm,decomposed-llm") + ["--max-cost", "0.025"]
    ) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["budget"]["admission_refused"] is True
    assert summary["budget"]["admission_refused_count"] == 1
    assert summary["budget"]["budget_overshoot"] is True
    assert summary["budget"]["settled_spend_usd_est"] == pytest.approx(0.03)
    assert summary["cohort"]["expected_keys"] == 4
    assert summary["cohort"]["completed_keys"] == 3
    assert summary["cohort"]["failed_keys"] == 0
    assert summary["cohort"]["unattempted_keys"] == 1
    assert summary["cohort"]["complete"] is False
    assert summary["cohort"]["by_arm"]["direct-llm"] == {
        "expected": 2, "attempted": 2, "completed": 2, "failed": 0, "unattempted": 0
    }
    assert summary["cohort"]["by_arm"]["decomposed-llm"] == {
        "expected": 2, "attempted": 1, "completed": 1, "failed": 0, "unattempted": 1
    }
    paired = summary["paired"]
    assert paired["status"] == "incomplete_partial_comparison"
    assert paired["is_full_cohort_paired"] is False
    assert paired["complete_paired_tasks"] == 1
    # Available means favor A (0.5 vs 0.421875), paired subset favors B (0.0 vs 0.421875).
    assert paired["available_means"]["direct-llm"] == pytest.approx(0.5)
    assert paired["available_means"]["decomposed-llm"] == pytest.approx(0.421875)
    assert paired["paired_means"]["direct-llm"] == pytest.approx(0.0)
    assert paired["paired_means"]["decomposed-llm"] == pytest.approx(0.421875)
    bounds = paired["full_cohort_delta_bounds"]["direct-llm_minus_decomposed-llm"]
    assert bounds["identified"] is False
    assert bounds["min_full_cohort_delta"] == pytest.approx(-0.2109375)
    assert bounds["max_full_cohort_delta"] == pytest.approx(0.2890625)


def test_failed_attempt_retains_partial_usage_and_persists_across_resume(tmp_path, monkeypatch):
    """Exceptions mid-arm retain incurred usage and count against budget across --resume."""
    stage = [0]

    def chat(model, messages, tools):
        if "batch text classifier" in messages[0]["content"]:
            return {
                "usage": {"prompt_tokens": 80, "completion_tokens": 20, "cost": 0.012},
                "choices": [{"message": {"content": '{"i0": "ham", "i1": "spam"}'}}],
            }
        stage[0] += 1
        if stage[0] == 1:
            raise RuntimeError("synthesis transport failure after MAP")
        return {
            "usage": {"prompt_tokens": 40, "completion_tokens": 10, "cost": 0.004},
            "choices": [{"message": {"content": "Answer: 10"}}],
        }

    monkeypatch.setattr(oolong, "_make_openrouter_chat_fn", lambda **kw: chat)
    inp = write_rows(tmp_path / "f3.jsonl", [numeric_sample(1)])
    out = tmp_path / "run_f3"
    # First invocation fails during synthesis AFTER paying $0.012 for MAP classification.
    assert oolong.main(args(out, inp, "decomposed-llm") + ["--max-cost", "0.02"]) == 0
    rows1 = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows1) == 1 and rows1[0]["error"] is not None
    assert rows1[0]["outer_prompt_tokens"] == 80
    assert rows1[0]["outer_cost_usd"] == pytest.approx(0.012)
    s1 = json.loads((out / "summary.json").read_text())
    assert s1["cohort"]["failed_keys"] == 1 and s1["cohort"]["completed_keys"] == 0
    assert s1["budget"]["settled_spend_usd_est"] == pytest.approx(0.012)

    # Resume with tight cap ($0.01) must refuse admission because prior failed spend ($0.012) persists!
    assert oolong.main(args(out, inp, "decomposed-llm") + ["--resume", "--max-cost", "0.01"]) == 0
    s2 = json.loads((out / "summary.json").read_text())
    assert s2["budget"]["admission_refused"] is True
    assert s2["budget"]["settled_spend_usd_est"] == pytest.approx(0.012)

    # Resume with higher cap ($0.05) retries and completes; ledger retains BOTH attempts ($0.012 + $0.016 = $0.028).
    assert oolong.main(args(out, inp, "decomposed-llm") + ["--resume", "--max-cost", "0.05"]) == 0
    s3 = json.loads((out / "summary.json").read_text())
    assert s3["cohort"]["complete"] is True
    assert s3["budget"]["final_rows_spend_usd_est"] == pytest.approx(0.016)
    assert s3["budget"]["settled_spend_usd_est"] == pytest.approx(0.028)
    inv = [json.loads(ln) for ln in (out / "invocations.jsonl").read_text().splitlines()]
    assert [row["max_cost_usd"] for row in inv] == [0.02, 0.01, 0.05]
    ledger = [json.loads(ln) for ln in (out / "usage_ledger.jsonl").read_text().splitlines()]
    assert len(ledger) == 2
    assert [e["status"] for e in ledger] == ["failed", "completed"]
