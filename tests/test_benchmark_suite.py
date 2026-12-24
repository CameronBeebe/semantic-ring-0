"""Offline tests for benchmarks/eval_semantic_risc.py (mock backend only, zero network)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "eval_semantic_risc.py"
CASES = ROOT / "benchmarks" / "cases.json"

sys.path.insert(0, str(ROOT / "benchmarks"))
from typing import Self

import eval_semantic_risc as ev

ORIGINAL_15 = [
    "assert-incident-negation",
    "assert-sla-caveat",
    "assert-eol-negation",
    "assert-compliance-double-negative",
    "assert-ownership-caveat",
    "diff-nullguard-and-rename",
    "diff-offbyone-and-wording",
    "diff-comparison-and-docstring",
    "diff-imports-and-constant",
    "diff-delay-and-comment",
    "grep-authlog-security-noise",
    "grep-secret-scan",
    "rank-incident-fixes",
    "rank-deps-risk",
    "triage-pci-and-denied-vault",
]


def test_cases_dataset_has_30_balanced_engineering_cases() -> None:
    data = json.loads(CASES.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) and "cases" in data else data
    assert len(cases) == 30
    categories = [c["category"] for c in cases]
    assert categories.count("sem_assert") == 10
    assert categories.count("sem_diff") == 10
    assert categories.count("sem_grep") + categories.count("sem_rank") == 10
    ids = [c["id"] for c in cases]
    assert len(set(ids)) == len(ids)
    for original in ORIGINAL_15:
        assert original in ids


def test_benchmark_mock_run_writes_scorecard(tmp_path: Path) -> None:
    json_out = tmp_path / "scorecard.json"
    md_out = tmp_path / "scorecard.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--backend",
            "mock",
            "--json",
            str(json_out),
            "--markdown",
            str(md_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "cases=30" in proc.stdout
    assert "ring0_ok=30" in proc.stdout
    scorecard = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(scorecard["cases"]) == 30
    assert all(c["ring0_ok"] for c in scorecard["cases"])
    md_text = md_out.read_text(encoding="utf-8")
    assert "# semantic-RISC benchmark scorecard" in md_text


def test_rank_mode_pairwise_cli_run_with_mock_backend(tmp_path: Path) -> None:
    json_out = tmp_path / "scorecard.json"
    md_out = tmp_path / "scorecard.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--backend",
            "mock",
            "--rank-mode",
            "pairwise",
            "--json",
            str(json_out),
            "--markdown",
            str(md_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "cases=30" in proc.stdout
    assert "ring0_ok=30" in proc.stdout
    scorecard = json.loads(json_out.read_text(encoding="utf-8"))
    assert scorecard["meta"]["rank_mode"] == "pairwise"
    assert all(case["ring0_ok"] for case in scorecard["cases"])


def test_rank_mode_default_score_is_recorded_in_meta(tmp_path: Path) -> None:
    json_out = tmp_path / "scorecard.json"
    md_out = tmp_path / "scorecard.md"
    rc = ev.main(
        [
            "--backend",
            "mock",
            "--json",
            str(json_out),
            "--markdown",
            str(md_out),
        ]
    )
    assert rc == 0
    scorecard = json.loads(json_out.read_text(encoding="utf-8"))
    assert scorecard["meta"]["rank_mode"] == "score"


def _mock_baseline_fn(calls: list):
    def fn(case):
        calls.append(case["id"])
        return {
            "id": case["id"],
            "category": case["category"],
            "passed": True,
            "ring0_ok": True,
            "latency_ms": 7.5,
            "input_tokens": 64,
            "output_tokens": 16,
            "parse_errors": 0,
            "error": None,
        }

    return fn


def test_baseline_comparison_offline_via_injected_baseline_fn(tmp_path: Path) -> None:
    json_out = tmp_path / "scorecard.json"
    md_out = tmp_path / "scorecard.md"
    calls: list = []
    rc = ev.main(
        [
            "--backend",
            "mock",
            "--baseline-model",
            "mock-baseline",
            "--json",
            str(json_out),
            "--markdown",
            str(md_out),
        ],
        baseline_fn=_mock_baseline_fn(calls),
    )
    assert rc == 0
    assert len(calls) == 30
    scorecard = json.loads(json_out.read_text(encoding="utf-8"))
    comparison = scorecard["comparison"]
    assert comparison["baseline_model"] == "mock-baseline"
    baseline = comparison["baseline"]
    assert baseline["passed"] == 30
    assert baseline["total"] == 30
    assert baseline["accuracy"] == 1.0
    assert baseline["ring0_ok"] == 30
    assert baseline["parse_errors"] == 0
    assert baseline["mean_latency_ms"] == 7.5
    assert baseline["input_tokens"] == 30 * 64
    assert baseline["output_tokens"] == 30 * 16
    assert baseline["category_accuracy"]["sem_assert"] == 1.0
    risc = comparison["semantic_risc"]
    assert risc["total"] == 30
    assert risc["ring0_ok"] == 30
    assert set(risc) >= {"passed", "total", "accuracy", "category_accuracy", "mean_latency_ms", "input_tokens", "output_tokens", "ring0_ok", "parse_errors"}
    md_text = md_out.read_text(encoding="utf-8")
    assert "## Side-by-side comparison" in md_text
    assert "| accuracy |" in md_text
    assert "### category accuracy" in md_text
    assert "| sem_assert |" in md_text


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.status = 200
        self.headers = {}

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def test_openrouter_baseline_fn_stays_offline_with_fake_opener(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-offline")
    verdict = {
        "steps": [
            {"op": "sem_assert", "assertions": [{"id": "p0", "band": "accept"}], "hunks": [], "hits": [], "review": [], "order": [], "denied": False}
        ]
    }
    payload = {
        "model": "openai/gpt-4.1-mini",
        "choices": [{"message": {"content": json.dumps(verdict)}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    seen: dict = {}

    def fake_opener(request, timeout=None):
        seen["request"] = request
        seen["timeout"] = timeout
        return _FakeResponse(json.dumps(payload).encode("utf-8"))

    case = {
        "id": "offline-opener-case",
        "category": "sem_assert",
        "artifacts": [{"path": "notes/x.md", "text": "The deploy finished green.\n"}],
        "steps": [
            {
                "op": "sem_assert",
                "handle": "notes/x.md",
                "propositions": ["The deploy finished green."],
                "expect_bands": {"p0": "accept"},
            }
        ],
    }
    fn = ev.openrouter_baseline_fn("openai/gpt-4.1-mini", opener=fake_opener)
    outcome = fn(case)
    assert outcome["passed"] is True
    assert outcome["ring0_ok"] is True
    assert outcome["input_tokens"] == 10
    assert outcome["output_tokens"] == 5
    assert outcome["parse_errors"] == 0
    assert outcome["latency_ms"] >= 0.0
    request = seen["request"]
    assert request.full_url == ev.OPENROUTER_URL
    assert request.get_header("Authorization") == "Bearer sk-test-offline"
    body = json.loads(request.data.decode("utf-8"))
    assert body["model"] == "openai/gpt-4.1-mini"
    assert body["response_format"]["json_schema"]["strict"] is True
