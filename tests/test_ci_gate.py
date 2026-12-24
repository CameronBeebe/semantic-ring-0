"""Offline end-to-end tests for the semantic-RISC CI PR gate.

Every test builds a real temporary git repository and runs the gate with the
mock backend. No network access happens anywhere in this file.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from semantic_risc import ci_gate
from semantic_risc.backends import MockSystemOneBackend

SECRET_LINE = "AWS_SECRET_ACCESS_KEY=AKIAIOSFODNN7EXAMPLE-notarealkey"


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def _commit(repo, message):
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.email=test@example.com", "-c", "user.name=Test", "commit", "-m", message)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-b", "main")
    (root / "README.md").write_text("# Project\n\nFirst version of the docs.\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    _commit(root, "initial")
    return root


def _choice(choice, confidence):
    other = "cosmetic" if choice == "semantic" else "semantic"
    return {
        "type": "choice",
        "choice": choice,
        "probabilities": {choice: confidence, other: round(1.0 - confidence, 6)},
        "confidence": confidence,
    }


def _script(diff_choice=None, diff_confidence=0.9, assertion_noul=0.95):
    script = {}
    if diff_choice is not None:
        script["h0"] = _choice(diff_choice, diff_confidence)
    for index in range(8):  # generous upper bound on assertion count
        script[f"p{index}"] = assertion_noul
    return script


@pytest.fixture
def scripted_mock(monkeypatch):
    """Route the gate's internal mock backend through a scripted instance."""
    created: list[MockSystemOneBackend] = []
    state = {"script": _script("cosmetic", 0.9, 0.95)}

    class ScriptedMock(MockSystemOneBackend):
        def __init__(self, *args, **kwargs):
            super().__init__(script=state["script"])
            created.append(self)

    monkeypatch.setattr(ci_gate, "MockSystemOneBackend", ScriptedMock)
    return state, created


def _run(repo, *extra, script=None, scripted=None):
    argv = ["--repo", str(repo), "--base", "HEAD~1", "--head", "HEAD", "--backend", "mock"]
    argv.extend(extra)
    if scripted is not None:
        scripted["script"] = script
    return ci_gate.main(argv)


def test_docs_only_cosmetic_pr(repo, scripted_mock, tmp_path, capsys):
    (repo / "README.md").write_text(
        "# Project\n\nFirst version of the documentation, tidied wording.\n", encoding="utf-8"
    )
    _commit(repo, "docs: tidy wording")
    scripted_mock[0]["script"] = _script("cosmetic", 0.9, 0.95)

    report_path = tmp_path / "report.json"
    summary_path = tmp_path / "summary.md"
    code = _run(repo, "--json", str(report_path), "--markdown", str(summary_path))

    assert code == 0
    report = json.loads(report_path.read_text())
    assert report["pr_classification"] == "cosmetic_only"
    assert report["files"][0]["classification"] == "cosmetic_only"
    assert report["resolved_model"] == "mock-jev-0"
    markdown = summary_path.read_text()
    assert "semantic-RISC PR Gate" in markdown
    assert "mock-jev-0" in markdown
    assert "cosmetic_only" in markdown
    assert "Ring-0 denials" not in markdown
    capsys.readouterr()


def test_code_logic_semantic_pr(repo, scripted_mock, tmp_path):
    (repo / "src" / "app.py").write_text(
        "def add(a, b):\n    if not isinstance(a, (int, float)):\n        raise TypeError('a')\n    return a + b\n",
        encoding="utf-8",
    )
    _commit(repo, "feat: validate add() input")
    scripted_mock[0]["script"] = _script("semantic", 0.95, 0.95)

    report_path = tmp_path / "report.json"
    code = _run(repo, "--json", str(report_path))

    assert code == 0
    report = json.loads(report_path.read_text())
    assert report["pr_classification"] == "semantic"
    assert report["files"][0]["classification"] == "semantic"
    assert report["files"][0]["semantic_hunks"] >= 1
    assert "cache" not in report


def test_secrets_file_denied_without_leak(repo, scripted_mock, tmp_path, capsys):
    secrets_dir = repo / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "api.env").write_text(SECRET_LINE + "\n", encoding="utf-8")
    (repo / "src" / "app.py").write_text("def add(a, b):\n    return a + b  # sum\n", encoding="utf-8")
    _commit(repo, "chore: add env file and comment")
    scripted_mock[0]["script"] = _script("cosmetic", 0.9, 0.95)

    report_path = tmp_path / "report.json"
    summary_path = tmp_path / "summary.md"
    code = _run(repo, "--json", str(report_path), "--markdown", str(summary_path))

    assert code == 1  # denial is a policy violation under the default fail-on
    report = json.loads(report_path.read_text())
    assert [d["path"] for d in report["denials"]] == ["secrets/api.env"]
    assert [f["path"] for f in report["files"]] == ["src/app.py"]

    # Zero secret bytes reached any model call.
    _, created = scripted_mock
    for backend in created:
        for request in backend.calls:
            blob = json.dumps(request.model_dump(mode="json"))
            assert SECRET_LINE not in blob
            assert "AKIAIOSFODNN7EXAMPLE" not in blob

    # ...nor the reports.
    assert SECRET_LINE not in report_path.read_text()
    assert SECRET_LINE not in summary_path.read_text()
    captured = capsys.readouterr()
    assert SECRET_LINE not in captured.out


def test_exit_codes_and_outputs(repo, scripted_mock, tmp_path, capsys):
    # (c-variant) Make assertions land in the review band: exit 2 under --fail-on review.
    (repo / "README.md").write_text("# Project\n\nReworded introduction.\n", encoding="utf-8")
    _commit(repo, "docs: reword intro")
    scripted_mock[0]["script"] = _script("cosmetic", 0.9, 0.5)

    code = _run(repo, "--fail-on", "review")
    assert code == 2

    # --fail-on none never fails, even with a denial present.
    secrets_dir = repo / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "api.env").write_text(SECRET_LINE + "\n", encoding="utf-8")
    _commit(repo, "add secret")
    code = _run(repo, "--fail-on", "none")
    assert code == 0

    # --fail-on reject turns the denial into exit 1.
    code = _run(repo, "--fail-on", "reject")
    assert code == 1

    capsys.readouterr()


def test_reject_band_exits_1(repo, scripted_mock, tmp_path):
    (repo / "src" / "app.py").write_text(
        "def add(a, b):\n    return a - b  # swapped operator\n", encoding="utf-8"
    )
    _commit(repo, "fix: subtract")
    scripted_mock[0]["script"] = _script("semantic", 0.95, 0.05)

    code = _run(repo, "--fail-on", "reject", "--json", str(tmp_path / "r.json"))
    assert code == 1
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["has_reject"] is True
    assert report["files"][0]["worst_assertion_band"] == "reject"


def test_fail_on_none_passes_with_reject_band(repo, scripted_mock, capsys):
    (repo / "README.md").write_text("# Project\n\nUnrelated docs tweak.\n", encoding="utf-8")
    _commit(repo, "docs: tweak")
    scripted_mock[0]["script"] = _script("cosmetic", 0.9, 0.05)
    assert _run(repo, "--fail-on", "none") == 0
    capsys.readouterr()


def test_gate_emits_json_report_for_cosmetic_docs_change(repo, scripted_mock, tmp_path, capsys):
    (repo / "README.md").write_text("# Project\n\nDocs-only change.\n", encoding="utf-8")
    _commit(repo, "docs: tweak")
    scripted_mock[0]["script"] = _script("cosmetic", 0.9, 0.95)
    report_path = tmp_path / "r.json"
    assert _run(repo, "--json", str(report_path)) == 0
    report = json.loads(report_path.read_text())
    assert report["pr_classification"] == "cosmetic_only"
    assert "cache" not in report
    capsys.readouterr()


def test_policy_file_deny_and_assertions(repo, scripted_mock, tmp_path, capsys):
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "allow_path_prefixes": ["src/", "README.md"],
                "deny_path_prefixes": ["secrets/", ".env", "private/"],
                "assertions": ["No credentials are introduced."],
            }
        ),
        encoding="utf-8",
    )
    (repo / "private").mkdir()
    (repo / "private" / "keys.txt").write_text("not-a-real-key\n", encoding="utf-8")
    _commit(repo, "add private dir")
    scripted_mock[0]["script"] = _script("cosmetic", 0.9, 0.95)

    code = _run(repo, "--policy", str(policy), "--json", str(tmp_path / "r.json"))
    assert code == 1
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["denials"][0]["path"] == "private/keys.txt"
    assert report["assertions"] == ["No credentials are introduced."]
    capsys.readouterr()


def test_module_invocation_help():
    result = subprocess.run(
        [sys.executable, "-m", "semantic_risc.ci_gate", "--help"],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0
    assert "--fail-on" in result.stdout
