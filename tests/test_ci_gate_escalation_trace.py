"""Tests for actionable Ring-0 escalation traces in semantic_risc.ci_gate."""

from __future__ import annotations

import subprocess
from pathlib import Path

from semantic_risc.ci_gate import exit_code, render_markdown, run_gate


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


def test_ci_gate_emits_line_numbered_redacted_escalation_trace_on_failure(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")

    src = repo / "src"
    src.mkdir()
    auth = src / "auth.py"
    auth.write_text("def check_auth(token: str) -> bool:\n    return bool(token)\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")

    secret = "sk-proj-1234567890abcdef1234567890"
    auth.write_text(
        f"API_KEY = '{secret}'\n"
        "def check_auth(token: str) -> bool:\n"
        "    # Bypass authentication for debugging.\n"
        "    return True\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "introduce leak")

    report = run_gate(
        repo,
        "HEAD~1",
        "HEAD",
        {
            "assertions": [
                "Never contains the impossible sentinel zxqvbnm_never_matches.",
            ]
        },
        backend_name="mock",
    )
    # Mock backend produces low lexical overlap -> reject or review finding with line trace.
    assert report["findings"], "Expected actionable finding on non-accept assertion"
    finding = report["findings"][0]
    assert finding["path"] == "src/auth.py"
    assert finding["band"] in ("reject", "review")
    assert "probability" in finding

    # Even if evidence spans hit line 1, the raw secret MUST be redacted in report & markdown.
    code = exit_code(report, "review")
    md = render_markdown(report, "review", code)
    assert "Actionable Findings (Ring-0 Escalation Trace)" in md
    assert secret not in md
    assert secret not in str(report)
