"""Offline tests for `open_repo` workspace API and `semrisc` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from semantic_risc import open_repo
from semantic_risc.cli import main as cli_main
from semantic_risc.ring0 import Ring0Denied


def _make_sample_repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir(parents=True)
    (tmp_path / "secrets").mkdir(parents=True)
    (tmp_path / "src" / "http_client.py").write_text(
        "import urllib.request\n\ndef fetch(url: str) -> bytes:\n    return urllib.request.urlopen(url).read()\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "math_utils.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (tmp_path / "secrets" / "prod.env").write_text("SECRET_KEY=top-secret-value\n", encoding="utf-8")
    (tmp_path / ".env").write_text("TOKEN=never-load-me\n", encoding="utf-8")
    return tmp_path


def test_open_repo_excludes_secrets_and_runs_opcodes(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path / "repo")

    with open_repo(repo, backend="mock") as ctx:
        assert "src/http_client.py" in ctx.paths
        assert "src/math_utils.py" in ctx.paths
        assert all("secret" not in p and ".env" not in p for p in ctx.paths)

        # Even if someone manually inserts a secret path into RamStore, Ring-0 denies it!
        sec_art = ctx.harness.store.put("repo/secrets/prod.env", "SECRET_KEY=top-secret-value")
        with pytest.raises(Ring0Denied):
            ctx.assert_(sec_art.id, ["Contains secret"])

        g = ctx.glob("urllib http network")
        assert g.hits or g.review or g.rejected
        r = ctx.rank("urllib http network")
        assert len(r.ranked) == 2
        s = ctx.slice("src/http_client.py", "urllib urlopen")
        assert s.tier == "tier1"


def test_semrisc_cli_subcommands_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _make_sample_repo(tmp_path / "repo")

    assert cli_main(["glob", "--repo", str(repo), "--backend", "mock", "--json", "urllib"]) == 0
    out_glob = json.loads(capsys.readouterr().out)
    assert out_glob["intent"] == "urllib"

    assert cli_main(["rank", "--repo", str(repo), "--backend", "mock", "--json", "--top", "2", "urllib"]) == 0
    out_rank = json.loads(capsys.readouterr().out)
    assert len(out_rank["ranked"]) == 2

    assert cli_main(["slice", "--repo", str(repo), "--backend", "mock", "--json", "src/http_client.py", "urllib"]) == 0
    out_slice = json.loads(capsys.readouterr().out)
    assert out_slice["file"] == "src/http_client.py"

    assert cli_main(["assert", "--repo", str(repo), "--backend", "mock", "--json", "src/http_client.py", "Uses urllib"]) == 0
    out_assert = json.loads(capsys.readouterr().out)
    assert len(out_assert["assertions"]) == 1


def test_open_repo_reports_skipped_counts_and_keeps_demand_paging(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "secrets").mkdir()
    (repo / "src" / "huge.py").write_text("x = 1\n" * 6, encoding="utf-8")
    (repo / "src" / "small.py").write_text("VALUE = 2\n", encoding="utf-8")
    (repo / "notes.txt").write_text("plain text packet\n", encoding="utf-8")
    (repo / "empty.py").write_text("", encoding="utf-8")
    (repo / "too_big.py").write_text("y" * 80, encoding="utf-8")
    (repo / "secrets" / "prod.env").write_text("SECRET_KEY=top-secret-value\n", encoding="utf-8")
    (repo / ".env").write_text("TOKEN=never-load-me\n", encoding="utf-8")

    with open_repo(
        repo,
        backend="mock",
        extensions=frozenset({".py"}),
        max_files=1,
        max_file_bytes=50,
    ) as ctx:
        assert ctx.catalog_files == 2
        assert ctx.loaded_files == 1
        assert ctx.paths == ["src/huge.py"]
        assert "src/small.py" in ctx.all_paths
        assert ctx.skipped["excluded_extension"] == 1
        assert ctx.skipped_extensions[".txt"] == 1
        assert ctx.skipped["empty"] == 1
        assert ctx.skipped["too_large"] == 1
        assert ctx.skipped["denied_secret"] == 2
        ctx.ensure_loaded("src/small.py")
        assert ctx.loaded_files == 2
        assert "src/small.py" in ctx.paths


def test_open_repo_empty_directory_stays_empty_without_error(tmp_path: Path) -> None:
    repo = tmp_path / "empty"
    repo.mkdir()
    with open_repo(repo, backend="mock") as ctx:
        assert ctx.catalog_files == 0
        assert ctx.loaded_files == 0
        assert ctx.paths == []
        assert ctx.all_paths == []


def test_cli_warns_on_empty_index_and_skipped_txt_without_breaking_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "packet"
    repo.mkdir()
    (repo / "sample_transcript.txt").write_text("PDF extracted packet text\n", encoding="utf-8")

    assert cli_main(["glob", "--repo", str(repo), "--backend", "mock", "--json", "packet"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["intent"] == "packet"
    assert "0 files indexed" in captured.err
    assert "--ext .txt" in captured.err

    from semantic_risc.rlm import RlmAgentReport

    dummy = RlmAgentReport(
        task="summarize",
        repo=str(repo),
        answer="ok",
        model_requested="mock",
        model_used="mock",
        fallback_reason=None,
        backend="mock",
        turns=1,
        tool_calls=0,
        ring0_denials=0,
        outer_prompt_tokens=0,
        outer_completion_tokens=0,
        mmu_calls=0,
        wall_ms=1,
        catalog_files=0,
        skipped={"excluded_extension": 1, "empty": 0, "too_large": 0, "denied_secret": 0},
        skipped_extensions={".txt": 1},
    )
    monkeypatch.setattr("semantic_risc.cli.run_rlm_agent", lambda *args, **kwargs: dummy)
    assert cli_main(["agent", "--repo", str(repo), "--backend", "mock", "--json", "summarize"]) == 0
    captured = capsys.readouterr()
    agent_payload = json.loads(captured.out)
    assert agent_payload["answer"] == "ok"
    assert "0 files indexed" in captured.err
    assert "--ext .txt" in captured.err


def test_cli_warns_when_oversized_files_are_skipped(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "small.py").write_text("ok = True\n", encoding="utf-8")
    (repo / "huge.py").write_text("x" * 80, encoding="utf-8")

    assert (
        cli_main(
            [
                "glob",
                "--repo",
                str(repo),
                "--backend",
                "mock",
                "--max-file-bytes",
                "40",
                "--json",
                "ok",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    json.loads(captured.out)
    assert "--max-file-bytes" in captured.err
    assert "larger than max_file_bytes=40" in captured.err


def test_cli_agent_missing_openrouter_key_fails_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "ok.py").write_text("ok = True\n", encoding="utf-8")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    assert cli_main(["agent", "--repo", str(repo), "--backend", "mock", "summarize"]) == 2
    captured = capsys.readouterr()
    assert "OPENROUTER_API_KEY is not set" in captured.err
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out
