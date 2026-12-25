"""Regression tests: symlink escapes past Ring-0 and unredacted tool output."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from semantic_risc.cli import main as cli_main
from semantic_risc.models import Ring0Denied
from semantic_risc.rlm import _dispatch_mmu_tool
from semantic_risc.workspace import authorize_repo_file, open_repo

SECRET_CANARY = "CANARY_SECRET_VALUE_123"
OUTSIDE_CANARY = "OUTSIDE_CANARY_SECRET"
API_KEY = "sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123"


def _probe_repo(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "leak.txt").write_text(f"KEY={OUTSIDE_CANARY}\n", encoding="utf-8")
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "secrets").mkdir()
    (repo / "secrets" / "prod.env").write_text(f"API_TOKEN={SECRET_CANARY}\n", encoding="utf-8")
    (repo / "src" / "app.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    (repo / "src" / "creds_note.py").write_text(
        "# config\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7\nline 8\nline 9\n"
        f'password_line = "{SECRET_CANARY}"\n'
        f'api = "{API_KEY}"\n'
        + "".join(f"line {n}\n" for n in range(12, 40)),
        encoding="utf-8",
    )
    (repo / "src" / "link_secret.py").symlink_to(Path("..") / "secrets" / "prod.env")
    (repo / "src" / "link_outside.py").symlink_to(Path("..") / ".." / "outside" / "leak.txt")
    return repo


def _blob(payload: object) -> str:
    return json.dumps(payload, default=str)


def test_symlinks_to_secret_or_outside_are_not_indexed(tmp_path: Path) -> None:
    repo = _probe_repo(tmp_path)
    ctx = open_repo(repo, backend="mock", max_files=1)
    for paths in (ctx.all_paths, ctx.paths):
        assert "src/link_secret.py" not in paths
        assert "src/link_outside.py" not in paths
        assert "secrets/prod.env" not in paths
    assert "src/creds_note.py" in ctx.all_paths
    stored = "\n".join(ctx.harness.store.get(h) for h in ctx.handles_by_path.values())
    assert OUTSIDE_CANARY not in stored
    assert "API_TOKEN=" + SECRET_CANARY not in stored


def test_symlink_reads_are_denied_on_demand(tmp_path: Path) -> None:
    repo = _probe_repo(tmp_path)
    ctx = open_repo(repo, backend="mock", max_files=50)
    for link in ("src/link_secret.py", "src/link_outside.py", "repo/src/link_secret.py"):
        with pytest.raises(Ring0Denied):
            ctx.ensure_loaded(link)
    # Even if a link were forced into the catalog after indexing, demand-paging re-checks.
    ctx.catalog["src/link_secret.py"] = 10
    ctx.catalog["src/link_outside.py"] = 10
    for link in ("src/link_secret.py", "src/link_outside.py"):
        with pytest.raises(Ring0Denied):
            ctx.ensure_loaded(link)


def test_symlink_swapped_in_after_load_is_not_served(tmp_path: Path) -> None:
    repo = _probe_repo(tmp_path)
    ctx = open_repo(repo, backend="mock", max_files=50)
    assert "src/app.py" in ctx.handles_by_path
    (repo / "src" / "app.py").unlink()
    (repo / "src" / "app.py").symlink_to(Path("..") / "secrets" / "prod.env")
    with pytest.raises(Ring0Denied):
        ctx.ensure_loaded("src/app.py")
    with pytest.raises((Ring0Denied, KeyError)):
        _dispatch_mmu_tool(ctx, "read_range", {"path": "src/app.py", "line_start": 1, "line_end": 5})


def test_symlink_contents_never_reach_rlm_tools(tmp_path: Path) -> None:
    repo = _probe_repo(tmp_path)
    ctx = open_repo(repo, backend="mock", max_files=50)
    for link in ("src/link_secret.py", "src/link_outside.py"):
        for tool, args in (
            ("read_range", {"path": link, "line_start": 1, "line_end": 5}),
            ("propose_patch", {"path": link, "old_text": "API_TOKEN", "new_text": "TOKEN"}),
            ("sem_grep", {"path": link, "query": "token"}),
        ):
            try:
                payload, _denied, _calls = _dispatch_mmu_tool(ctx, tool, args)
            except (Ring0Denied, KeyError):
                continue
            text = _blob(payload)
            assert SECRET_CANARY not in text, (link, tool)
            assert OUTSIDE_CANARY not in text, (link, tool)
    for query in (SECRET_CANARY, OUTSIDE_CANARY, "API_TOKEN"):
        payload, _, _ = _dispatch_mmu_tool(ctx, "find_literal", {"query": query})
        hit_paths = {hit["path"] for hit in payload["hits"]}
        assert "src/link_secret.py" not in hit_paths
        assert "src/link_outside.py" not in hit_paths
        assert OUTSIDE_CANARY not in _blob(payload["hits"])
    handles, _, _ = _dispatch_mmu_tool(ctx, "list_handles", {})
    assert "link_secret" not in _blob(handles)
    assert "link_outside" not in _blob(handles)


def test_authorize_repo_file_allows_plain_and_internal_nonsensitive_links(tmp_path: Path) -> None:
    repo = _probe_repo(tmp_path)
    (repo / "src" / "alias.py").symlink_to("app.py")
    assert authorize_repo_file(repo, "src/app.py") == (repo / "src" / "app.py").resolve()
    assert authorize_repo_file(repo, "src/alias.py") == (repo / "src" / "app.py").resolve()
    for bad in ("src/link_secret.py", "src/link_outside.py", "secrets/prod.env", "../outside/leak.txt"):
        with pytest.raises(Ring0Denied):
            authorize_repo_file(repo, bad)
    ctx = open_repo(repo, backend="mock", max_files=50)
    assert "src/alias.py" in ctx.all_paths


def test_propose_patch_diff_context_is_redacted(tmp_path: Path) -> None:
    repo = _probe_repo(tmp_path)
    ctx = open_repo(repo, backend="mock", max_files=50)
    before = (repo / "src" / "creds_note.py").read_text(encoding="utf-8")
    proposals: list = []
    payload, denied, _ = _dispatch_mmu_tool(
        ctx,
        "propose_patch",
        {"path": "src/creds_note.py", "old_text": "line 13\n", "new_text": "line 13 changed\n"},
        proposed_patches=proposals,
    )
    assert not denied
    assert API_KEY not in payload["unified_diff"]
    assert "[RING0_REDACTED:API_KEY]" in payload["unified_diff"]
    assert payload["secrets_redacted"] >= 1
    assert payload["redacted"] is True
    assert payload["disk_modified"] is False
    assert proposals and API_KEY not in proposals[0].unified_diff
    # propose_patch never writes to disk.
    assert (repo / "src" / "creds_note.py").read_text(encoding="utf-8") == before


def test_secret_file_canary_not_exposed_through_symlink_patch_or_search(tmp_path: Path) -> None:
    repo = _probe_repo(tmp_path)
    ctx = open_repo(repo, backend="mock", max_files=50)
    payload, _, _ = _dispatch_mmu_tool(ctx, "find_literal", {"query": "API_TOKEN"})
    assert "src/link_secret.py" not in _blob(payload)
    with pytest.raises((Ring0Denied, KeyError)):
        _dispatch_mmu_tool(
            ctx,
            "propose_patch",
            {"path": "src/link_secret.py", "old_text": "API_TOKEN", "new_text": "TOKEN"},
        )


def test_find_literal_and_read_range_redact_api_keys(tmp_path: Path) -> None:
    repo = _probe_repo(tmp_path)
    ctx = open_repo(repo, backend="mock", max_files=50)
    found, _, _ = _dispatch_mmu_tool(ctx, "find_literal", {"query": "sk-proj"})
    assert API_KEY not in _blob(found)
    window, _, _ = _dispatch_mmu_tool(
        ctx, "read_range", {"path": "src/creds_note.py", "line_start": 1, "line_end": 15}
    )
    assert API_KEY not in window["text"]


def test_cli_slice_output_is_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _probe_repo(tmp_path)
    assert cli_main(["slice", "--repo", str(repo), "--backend", "mock", "--json", "src/creds_note.py", "api"]) == 0
    out = capsys.readouterr().out
    assert API_KEY not in out
    assert cli_main(["slice", "--repo", str(repo), "--backend", "mock", "src/creds_note.py", "api"]) == 0
    assert API_KEY not in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["glob", "auth"],
        ["rank", "auth"],
        ["slice", "src/app.py", "auth"],
        ["assert", "src/app.py", "auth"],
        ["gate"],
    ],
)
def test_cli_missing_typesafe_key_exits_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    repo = _probe_repo(tmp_path)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    args = list(argv)
    if args[0] == "gate":
        # The gate diffs git history, so run it against this checkout.
        args += ["--repo", str(Path(__file__).resolve().parents[1]), "--base", "HEAD~1", "--head", "HEAD"]
    args += ["--backend", "jev"] if args[0] == "gate" else ["--repo", str(repo), "--backend", "jev"]
    code = cli_main(args)
    captured = capsys.readouterr()
    assert code != 0
    assert "TYPESAFE_API_KEY is not set" in captured.err
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out
