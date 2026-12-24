"""Offline audit of reported aggregates and budget admission (not live reruns).

Run with PYTHONPATH=src python benchmarks/audit_reported_results.py.
Only synthetic inputs and a fake provider are used. No repository checkout,
API credentials, or network calls are required.
"""
from __future__ import annotations

import json
import math
import socket
import tempfile
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import eval_oolong as oolong
import eval_swebench_localize as swe


def audit_aggregates():
    # Aggregate counts from the original live SWE-bench Lite run; this script checks only the arithmetic.
    a, b = 174, 256
    n, ca, cb = 300, 185, 268
    cov_a, cov_b = Fraction(ca, n), Fraction(cb, n)
    acc_a, acc_b = Fraction(a, ca), Fraction(b, cb)
    coverage_term = (cov_b - cov_a) * (acc_a + acc_b) / 2
    conditional_term = (acc_b - acc_a) * (cov_a + cov_b) / 2
    assert coverage_term + conditional_term == Fraction(b - a, n)

    def mcnemar(improved, worse):
        discordant = improved + worse
        return float(Fraction(2 * sum(math.comb(discordant, j)
                                      for j in range(min(improved, worse) + 1)),
                              2**discordant))

    # File Recall@K is an all-gold predicate, unlike fraction or any-hit.
    test = swe.score_localization(["a.py"], ["a.py", "b.py"])
    assert test["recall_at_1"] == 0
    assert test["any_hit_at_1"] == 1
    assert test["file_recall"] == 0.5
    numeric = oolong.score_oolong("12", "10", "ANSWER_TYPE.NUMERIC")
    assert numeric == 0.5625

    return {
        "source": "reported SWE-bench Lite aggregates (arithmetic only; this repository does not ship per-instance receipts)",
        "top5": {
            "plain": a, "mmu": b, "n_per_arm": n,
            "mmu_only": 94, "plain_only": 12, "both": 162, "neither": 32,
            "delta_pp": float(Fraction(b - a, n) * 100),
            "coverage_component_pp": float(coverage_term * 100),
            "conditional_component_pp": float(conditional_term * 100),
            "exact_p_conditional_on_pairs": mcnemar(94, 12),
        },
        "top1_exact_p_conditional_on_pairs": mcnemar(92, 13),
        "metric_fixture": {"all_gold_at_1": 0, "any_hit_at_1": 1,
                           "file_recall": 0.5, "oolong_two_off_partial_credit": numeric},
    }


def audit_budget():
    """Probe the real OOLONG CLI with mock Jev and a fake outer provider."""
    calls = []

    def fake_chat(model, messages, tools):
        calls.append(model)
        return {
            "model": model,
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": .001},
            "choices": [{"message": {"content": "Label: ham"}}],
        }

    def no_network(*args, **kwargs):
        raise AssertionError("This audit must not contact a network")

    sample = {
        "id": 1, "context_window_id": 999, "dataset": "spam", "context_len": 1024,
        "task": "TASK_TYPE.MOST_FREQ", "answer_type": "ANSWER_TYPE.LABEL",
        "question": "Which label is most common? Give 'Label: answer' where answer is one of: ham, spam.",
        "answer": "['ham']",
        "context_window_text": "Date: Jan 01, 2024 || User: 101 || Instance: Lunch today?\n",
    }
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        inp = base / "input.jsonl"
        inp.write_text(json.dumps(sample) + "\n" + json.dumps({**sample, "id": 2}) + "\n")
        out = base / "out"
        with (
            patch.object(socket.socket, "connect", no_network),
            patch.object(socket.socket, "connect_ex", no_network),
            patch.object(socket, "create_connection", no_network),
            patch.object(oolong, "_make_openrouter_chat_fn", return_value=fake_chat),
        ):
            try:
                status = oolong.main(["--input-jsonl", str(inp), "--out-dir", str(out),
                                      "--backend", "mock", "--model", "mock/audit",
                                      "--workers", "1", "--max-cost", "0"])
            except SystemExit as exc:
                status = str(exc)
        result = out / "results.jsonl"
        rows = [json.loads(line) for line in result.read_text().splitlines()] if result.exists() else []
        return {
            "fixture_not_live": True, "cap_usd": 0, "status": status,
            "fake_outer_requests": len(calls), "rows": len(rows),
            "simulated_outer_cost_usd": sum(row["outer_cost_usd"] for row in rows),
            "budget_admission_violation": bool(calls),
        }


if __name__ == "__main__":
    print(json.dumps({"aggregate_audit": audit_aggregates(), "budget_probe": audit_budget()},
                     indent=2))
