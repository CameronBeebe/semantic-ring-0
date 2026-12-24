"""Benchmark runners emit live pricing metadata into manifests and summaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "src"))

from semantic_risc.pricing import clear_pricing_cache
from test_pricing import ENDPOINTS_PAYLOAD

REQUIRED_FIELDS = (
    "pricing_source",
    "pricing_fetched_utc",
    "returned_endpoints",
    "discount",
    "promo_prompt_usd_per_mtok",
    "regular_prompt_usd_per_mtok",
    "billed_cost_usd",
    "regular_list_cost_usd",
    "pricing_note",
    "jev_pricing_usd_per_mtok",
    "jev_pricing_source",
)


def _stub_pricing(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_pricing_cache()

    def fake_get(url: str, timeout_s: float = 10.0):
        if str(url).endswith("/endpoints"):
            return ENDPOINTS_PAYLOAD
        raise AssertionError(url)

    monkeypatch.setattr("semantic_risc.pricing._http_get_json", fake_get)


def _assert_pricing(payload: dict, *, billed: float, provider_seen: bool = True) -> None:
    for key in REQUIRED_FIELDS:
        assert key in payload, key
    assert payload["pricing_source"] == "openrouter_endpoints"
    assert payload["discount"] == pytest.approx(0.5)
    assert payload["billed_cost_usd"] == pytest.approx(billed)
    assert payload["regular_list_cost_usd"] == pytest.approx(billed / 0.5)
    assert payload["jev_pricing_usd_per_mtok"] == pytest.approx(0.042)
    assert payload["jev_pricing_source"] == "https://typesafe.ai/pricing"
    assert "Re-running calculates with current API pricing" in payload["pricing_note"]
    assert payload["returned_endpoints"]
    tags = {ep.get("tag") for ep in payload["returned_endpoints"]}
    assert "mistral/contributor" in tags
    assert "mistral/zdr" in tags
    # Provider "Mistral" matches both Contributor and ZDR; do not silently pick one.
    assert payload["resolved_endpoint"] is None
    if provider_seen:
        assert payload["endpoint_match"] == "ambiguous_provider"
    else:
        assert payload["endpoint_match"] == "unmatched"


def test_eval_oolong_runner_writes_pricing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import eval_oolong as oolong

    _stub_pricing(monkeypatch)

    def fake_chat(model, messages, tools):
        return {
            "model": model,
            "provider": "Mistral",
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.002},
            "choices": [{"message": {"content": "Label: ham"}}],
        }

    monkeypatch.setattr(oolong, "_make_openrouter_chat_fn", lambda **kwargs: fake_chat)
    inp = tmp_path / "rows.jsonl"
    inp.write_text(
        json.dumps(
            {
                "id": 1,
                "context_window_id": 999,
                "dataset": "spam",
                "context_len": 1024,
                "task": "TASK_TYPE.MOST_FREQ",
                "answer_type": "ANSWER_TYPE.LABEL",
                "question": "Which label is most common? Give 'Label: answer' where answer is one of the labels: ham, spam.",
                "answer": "['ham']",
                "context_window_text": "Date: Jan 01, 2024 || User: 101 || Instance: Lunch today?\n",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "oolong"
    assert (
        oolong.main(
            [
                "--out-dir",
                str(out),
                "--arms",
                "direct-llm",
                "--backend",
                "mock",
                "--model",
                "mistralai/mistral-5-nano",
                "--workers",
                "1",
                "--input-jsonl",
                str(inp),
            ]
        )
        == 0
    )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    _assert_pricing(manifest, billed=0.002)
    _assert_pricing(summary, billed=0.002)
    assert "pricing_source" not in manifest["run_identity"]


def test_eval_oolong_pairs_runner_writes_pricing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import eval_oolong_pairs as pairs

    _stub_pricing(monkeypatch)
    pairs_dir = tmp_path / "pairs"
    pairs_dir.mkdir()
    ctx = (
        "The following lines contain questions categorized into the following categories: 'location', 'numeric value'.\n"
        "Date: Apr 01, 2023 || User: 10 || Instance: Where is Paris?\n"
        "Date: Apr 15, 2023 || User: 20 || Instance: How many days in a week?\n"
        "Date: Apr 20, 2023 || User: 30 || Instance: Where is Rome?\n"
    )
    (pairs_dir / "context-8192.txt").write_text(ctx, encoding="utf-8")
    (pairs_dir / "oolong-pairs-8192.json").write_text(
        json.dumps(
            [
                {
                    "id": 1,
                    "question": "List all pairs of user IDs where both users have at least one instance with location.",
                    "answer": ["(10, 30)"],
                }
            ]
        ),
        encoding="utf-8",
    )

    def fake_chat(model, messages, tools):
        return {
            "model": model,
            "provider": "Mistral",
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.003},
            "choices": [{"message": {"content": "(10, 30)"}}],
        }

    monkeypatch.setattr(pairs, "_make_openrouter_chat_fn", lambda **kwargs: fake_chat)
    out = tmp_path / "pairs_out"
    assert (
        pairs.main(
            [
                "--pairs-dir",
                str(pairs_dir),
                "--context-lens",
                "8192",
                "--arms",
                "direct-llm",
                "--backend",
                "mock",
                "--model",
                "mistralai/mistral-5-nano",
                "--workers",
                "1",
                "--out-dir",
                str(out),
            ]
        )
        == 0
    )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    _assert_pricing(manifest, billed=0.003)
    _assert_pricing(summary, billed=0.003)


def test_eval_aalcr_runner_writes_pricing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import eval_aalcr as aalcr

    _stub_pricing(monkeypatch)
    data = tmp_path / "data"
    data.mkdir()
    (data / "AA-LCR_Dataset.csv").write_text("fixture", encoding="utf-8")
    root = data / "lcr"
    doc = root / "cat" / "set"
    doc.mkdir(parents=True)
    (doc / "a.txt").write_text("first document", encoding="utf-8")
    row = {
        "question_id": "1",
        "document_category": "cat",
        "document_set_id": "set",
        "question": "What?",
        "answer": "one",
        "input_tokens": "100",
    }
    monkeypatch.setattr(aalcr, "DEFAULT_CACHE_DIR", data)
    monkeypatch.setattr(aalcr, "ensure_aalcr_data", lambda d: ([row], root))

    def chat(model, messages, tools):
        return {
            "model": model,
            "provider": "Mistral",
            "usage": {"prompt_tokens": 20, "completion_tokens": 4, "cost": 0.004},
            "choices": [{"message": {"content": "CORRECT" if model == "mock/judge" else "one"}}],
        }

    monkeypatch.setattr(aalcr, "_make_openrouter_chat_fn", lambda **kw: chat)
    out = tmp_path / "aalcr"
    assert (
        aalcr.main(
            [
                "--backend",
                "mock",
                "--model",
                "mistralai/mistral-5-nano",
                "--judge-model",
                "mock/judge",
                "--arms",
                "direct-llm",
                "--workers",
                "1",
                "--out-dir",
                str(out),
            ]
        )
        == 0
    )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    _assert_pricing(manifest, billed=0.008)
    _assert_pricing(summary, billed=0.008)
    assert "pricing_source" not in manifest["run_identity"]


def test_eval_swebench_runner_writes_pricing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import eval_swebench_localize as swe

    _stub_pricing(monkeypatch)
    monkeypatch.setattr(
        swe,
        "fetch_swebench_lite_instances",
        lambda *a, **k: [{"instance_id": "demo__1", "repo": "demo/repo", "base_commit": "abc", "patch": ""}],
    )
    monkeypatch.setattr(swe, "_make_openrouter_chat_fn", lambda **kwargs: (lambda *a, **k: {}))
    out = tmp_path / "swe"
    cache = tmp_path / "cache"
    cache.mkdir()
    assert (
        swe.main(
            [
                "--backend",
                "mock",
                "--model",
                "mistralai/mistral-5-nano",
                "--n",
                "0",
                "--cache-dir",
                str(cache),
                "--out-dir",
                str(out),
            ]
        )
        == 0
    )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    _assert_pricing(manifest, billed=0.0, provider_seen=False)
    _assert_pricing(summary, billed=0.0, provider_seen=False)
    assert manifest["jev_pricing_usd_per_mtok"] == pytest.approx(0.042)


def test_mock_runner_records_unavailable_when_pricing_fetch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import eval_oolong as oolong

    clear_pricing_cache()
    monkeypatch.setattr("semantic_risc.pricing._http_get_json", lambda *a, **k: None)

    def fake_chat(model, messages, tools):
        return {
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.001},
            "choices": [{"message": {"content": "Label: ham"}}],
        }

    monkeypatch.setattr(oolong, "_make_openrouter_chat_fn", lambda **kwargs: fake_chat)
    inp = tmp_path / "rows.jsonl"
    inp.write_text(
        json.dumps(
            {
                "id": 1,
                "context_window_id": 999,
                "dataset": "spam",
                "context_len": 1024,
                "task": "TASK_TYPE.MOST_FREQ",
                "answer_type": "ANSWER_TYPE.LABEL",
                "question": "Which label is most common? Give 'Label: answer' where answer is one of the labels: ham, spam.",
                "answer": "['ham']",
                "context_window_text": "Date: Jan 01, 2024 || User: 101 || Instance: Lunch today?\n",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "oolong_offline"
    assert oolong.main(
        [
            "--out-dir",
            str(out),
            "--arms",
            "direct-llm",
            "--backend",
            "mock",
            "--model",
            "mistralai/mistral-5-nano",
            "--workers",
            "1",
            "--input-jsonl",
            str(inp),
        ]
    ) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["pricing_unavailable_reason"] == "backend_mock"
    assert summary["regular_list_cost_usd"] is None
    assert summary["discount"] is None
    assert summary["billed_cost_usd"] == pytest.approx(0.001)
