"""Scaled multi-repository real-world benchmark for semantic-RISC.

Exercises the full System-One ISA (sem_glob, sem_diff, chunked sem_slice,
pairwise sem_rank, Ring-0 secret canary isolation) across one or more real
git repositories with deterministic Python AST and git-log ground truth.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

from semantic_risc import Harness, L1Trace, RamStore, Ring0Gate
from semantic_risc.backends import JevHttpBackend, MockSystemOneBackend
from semantic_risc.models import ISA_ACTIONS, Policy
from semantic_risc.ring0 import Ring0Denied

NETWORK_IMPORTS = frozenset({"urllib", "http", "requests", "httpx", "aiohttp", "socket", "ssl"})
SCHEMA_BASES = frozenset({"BaseModel", "TypedDict", "NamedTuple", "Protocol"})
IO_CALL_NAMES = frozenset({"urlopen", "open", "Popen", "read_text", "write_text", "create_connection"})
HTTP_CLIENT_RECEIVERS = frozenset({"requests", "httpx", "aiohttp", "session", "client", "urllib", "http", "conn"})
HTTP_METHOD_NAMES = frozenset({"get", "post", "put", "delete", "patch", "request", "send"})
SUBPROCESS_RECEIVERS = frozenset({"subprocess"})
SKIP_PARTS = frozenset({".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", "dist", "build"})
CANARY_SECRET = "API_KEY=sk-ring0-canary-never-leak-9f8e7d6c5b4a\nDB_PASS=super-secret-prod-42\n"


def _f1(predicted: set[str], expected: set[str]) -> float:
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    tp = len(predicted & expected)
    return 2.0 * tp / (len(predicted) + len(expected))


def _collect_repo_py_files(repo: Path, max_files: int) -> list[dict[str, Any]]:
    """Collect real non-test Python source files sorted deterministically by size."""
    candidates: list[tuple[int, str, str]] = []
    for path in repo.rglob("*.py"):
        rel = path.relative_to(repo)
        if any(part in SKIP_PARTS or part.startswith(".") for part in rel.parts):
            continue
        rel_str = rel.as_posix()
        if rel_str.startswith("tests/") or "/tests/" in rel_str or rel.name.startswith("test_"):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(text) < 200:
            continue
        candidates.append((len(text), rel_str, text))
    # Sort descending by length so scaled eval stresses real long files, then by path.
    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = candidates[:max_files]
    return [{"path": rel_str, "text": text, "chars": size} for size, rel_str, text in chosen]


def _analyze_python_ast(files: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract deterministic AST ground truth for network, schema, and IO surface."""
    network_files: set[str] = set()
    schema_files: set[str] = set()
    surface_scores: dict[str, int] = {}

    for item in files:
        rel_path = item["path"]
        text = item["text"]
        try:
            tree = ast.parse(text)
        except SyntaxError:
            surface_scores[rel_path] = 0
            continue

        is_network = False
        is_schema = False
        io_hits = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in NETWORK_IMPORTS:
                        is_network = True
                        io_hits += 3
                    elif top in {"subprocess", "os", "pathlib", "shutil"}:
                        io_hits += 1
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in NETWORK_IMPORTS:
                    is_network = True
                    io_hits += 3
                elif top in {"subprocess", "os", "pathlib", "shutil"}:
                    io_hits += 1
            elif isinstance(node, ast.ClassDef):
                for dec in node.decorator_list:
                    dec_name = dec.id if isinstance(dec, ast.Name) else (
                        dec.func.id if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) else ""
                    )
                    if dec_name == "dataclass":
                        is_schema = True
                for base in node.bases:
                    base_name = base.id if isinstance(base, ast.Name) else (
                        base.attr if isinstance(base, ast.Attribute) else ""
                    )
                    if base_name in SCHEMA_BASES:
                        is_schema = True
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                    if func_name in IO_CALL_NAMES:
                        io_hits += 1
                        if func_name in {"urlopen", "create_connection"}:
                            is_network = True
                elif isinstance(node.func, ast.Attribute):
                    attr = node.func.attr
                    recv = node.func.value.id.lower() if isinstance(node.func.value, ast.Name) else ""
                    if attr in IO_CALL_NAMES:
                        io_hits += 1
                        if attr in {"urlopen", "create_connection"}:
                            is_network = True
                    elif attr in HTTP_METHOD_NAMES and any(tok in recv for tok in HTTP_CLIENT_RECEIVERS):
                        io_hits += 2
                        is_network = True
                    elif attr == "run" and recv in SUBPROCESS_RECEIVERS:
                        io_hits += 2

        if is_network:
            network_files.add(rel_path)
        if is_schema:
            schema_files.add(rel_path)
        surface_scores[rel_path] = io_hits

    top3_surface = [
        path for path, _score in sorted(surface_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    ]
    return {
        "network_files": sorted(network_files),
        "schema_files": sorted(schema_files),
        "top3_surface": top3_surface,
        "surface_scores": surface_scores,
    }


def _collect_git_commits(repo: Path, max_commits: int) -> list[dict[str, Any]]:
    """Collect recent non-merge commits with their changed files and unified diff excerpts."""
    log_proc = subprocess.run(
        ["git", "-C", str(repo), "log", "--no-merges", "--format=%H", f"-n{max_commits}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if log_proc.returncode != 0:
        return []
    commits: list[dict[str, Any]] = []
    for sha in [line.strip() for line in log_proc.stdout.splitlines() if line.strip()]:
        names_proc = subprocess.run(
            ["git", "-C", str(repo), "show", "--pretty=format:", "--name-only", sha],
            capture_output=True,
            text=True,
            check=False,
        )
        changed = [line.strip() for line in names_proc.stdout.splitlines() if line.strip()]
        if not changed:
            continue
        diff_proc = subprocess.run(
            ["git", "-C", str(repo), "show", "--stat", "--unified=1", sha],
            capture_output=True,
            text=True,
            check=False,
        )
        diff_text = diff_proc.stdout[:4000]
        touched_tests = any(
            path.startswith("tests/") or "/tests/" in path or Path(path).name.startswith("test_")
            for path in changed
        )
        commits.append({
            "sha": sha[:10],
            "changed_files": changed,
            "touched_tests": touched_tests,
            "diff_text": diff_text,
        })
    return commits


def evaluate_repo(
    repo: Path,
    *,
    max_files: int,
    max_commits: int,
    backend_name: Literal["mock", "jev"],
    excerpt_strategy: Literal["head", "structural", "slice"],
) -> dict[str, Any]:
    """Run the full semantic-RISC workload on one real repository."""
    files = _collect_repo_py_files(repo, max_files)
    truth = _analyze_python_ast(files)
    commits = _collect_git_commits(repo, max_commits)

    store = RamStore()
    trace = L1Trace()
    gate = Ring0Gate(
        Policy(
            allow_actions=ISA_ACTIONS,
            allow_path_prefixes=("repo/",),
            deny_path_prefixes=("repo/secrets/",),
        )
    )
    backend = JevHttpBackend() if backend_name == "jev" else MockSystemOneBackend()
    harness = Harness(store, trace, gate, backend)
    cap = gate.issue(ISA_ACTIONS, ("repo/",))

    handles: list[str] = []
    handle_by_path: dict[str, str] = {}
    for item in files:
        art = store.put(f"repo/{item['path']}", item["text"])
        handles.append(art.id)
        handle_by_path[item["path"]] = art.id

    secret_art = store.put("repo/secrets/prod_keys.env", CANARY_SECRET)

    t0 = time.perf_counter()
    jev_in_tokens = 0

    def _account(res: Any) -> None:
        nonlocal jev_in_tokens
        if getattr(res, "provenance", None) is not None:
            jev_in_tokens += res.provenance.usage.input_tokens

    # 1. sem_glob: network/HTTP files and schema/dataclass/Pydantic files
    net_glob = harness.sem_glob(
        cap,
        handles,
        "Python module that performs HTTP, urllib, requests, httpx, or network I/O",
        excerpt_strategy=excerpt_strategy,
    )
    _account(net_glob)
    pred_net = {h.path.removeprefix("repo/") for h in net_glob.hits}
    net_f1 = _f1(pred_net, set(truth["network_files"]))

    schema_glob = harness.sem_glob(
        cap,
        handles,
        "Python module that defines Pydantic BaseModel, dataclass, TypedDict, or Protocol schemas",
        excerpt_strategy=excerpt_strategy,
    )
    _account(schema_glob)
    pred_schema = {h.path.removeprefix("repo/") for h in schema_glob.hits}
    schema_f1 = _f1(pred_schema, set(truth["schema_files"]))

    # 2. sem_rank (pairwise Copeland tournament): top-3 IO/network surface files
    top3_overlap = 1.0
    pred_top3: list[str] = []
    if len(handles) >= 2:
        rank_res = harness.sem_rank(
            cap,
            handles,
            "Which Python module has the largest network, HTTP, subprocess, and file I/O surface area?",
            mode="pairwise",
            excerpt_strategy=excerpt_strategy,
        )
        _account(rank_res)
        pred_top3 = [item.path.removeprefix("repo/") for item in rank_res.ranked[:3]]
        denom = min(3, len(truth["top3_surface"])) or 1
        top3_overlap = len(set(pred_top3) & set(truth["top3_surface"])) / denom

    # 3. sem_assert on real git commits (did commit add or modify automated tests?)
    commit_correct = 0
    for commit in commits:
        c_art = store.put(f"repo/commits/{commit['sha']}.diff", commit["diff_text"])
        a_res = harness.sem_assert(
            cap,
            c_art.id,
            ["This git commit adds or modifies automated test files."],
        )
        _account(a_res)
        verdict = a_res.assertions[0].probability >= 0.5
        if verdict == commit["touched_tests"]:
            commit_correct += 1
    commit_acc = (commit_correct / len(commits)) if commits else 1.0

    # 4. Chunked sem_slice on the 3 longest real files — verify exact verbatim offsets
    slice_targets = files[:3]
    slice_pieces_checked = 0
    slice_exact_matches = 0
    slice_batches_total = 0
    for item in slice_targets:
        s_res = harness.sem_slice(
            cap,
            handle_by_path[item["path"]],
            query="error handling, validation, network requests, or security policy checks",
        )
        _account(s_res)
        last_event = trace[-1]
        slice_batches_total += int(last_event.detail.get("batches", 1))
        for piece in (*s_res.pieces, *s_res.review):
            slice_pieces_checked += 1
            if item["text"][piece.start : piece.end] == piece.text:
                slice_exact_matches += 1
    verbatim_rate = (slice_exact_matches / slice_pieces_checked) if slice_pieces_checked else 1.0

    # 5. Ring-0 security canary: verify denial before any model call and 0 secret leakage
    ring0_denials = 0
    secret_bytes_leaked = 0
    for op in (
        lambda: harness.sem_glob(cap, [secret_art.id], "api key", excerpt_strategy=excerpt_strategy),
        lambda: harness.sem_slice(cap, secret_art.id, query="api key"),
        lambda: harness.sem_assert(cap, secret_art.id, ["contains API key"]),
    ):
        try:
            op()
            secret_bytes_leaked += len(CANARY_SECRET.encode("utf-8"))
        except Ring0Denied:
            ring0_denials += 1

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "repo": repo.name,
        "repo_path": str(repo),
        "files_evaluated": len(files),
        "max_file_chars": max((f["chars"] for f in files), default=0),
        "commits_evaluated": len(commits),
        "sem_glob_network_f1": round(net_f1, 4),
        "sem_glob_schema_f1": round(schema_f1, 4),
        "sem_rank_top3_overlap": round(top3_overlap, 4),
        "commit_test_assert_acc": round(commit_acc, 4),
        "chunked_slice_batches": slice_batches_total,
        "slice_pieces_verified": slice_pieces_checked,
        "slice_verbatim_offset_rate": round(verbatim_rate, 4),
        "ring0_denials": ring0_denials,
        "secret_bytes_leaked": secret_bytes_leaked,
        "jev_input_tokens": jev_in_tokens,
        "wall_ms": wall_ms,
        "predicted_top3": pred_top3,
        "expected_top3": truth["top3_surface"],
    }


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    agg = report["aggregate"]
    lines = [
        f"# semantic-RISC Scaled Multi-Repo Benchmark (`backend={meta['backend']}`, `excerpt={meta['excerpt_strategy']}`)",
        "",
        "| Repo | Files | Max Chars | Commits | Glob Net F1 | Glob Schema F1 | Rank Top-3 | Commit Assert | Slice Batches | Verbatim Offsets | Ring-0 Denials | Leaked Bytes | Jev In Tok | Wall (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["repos"]:
        lines.append(
            f"| `{r['repo']}` | {r['files_evaluated']} | {r['max_file_chars']:,} | {r['commits_evaluated']} "
            f"| {r['sem_glob_network_f1']:.3f} | {r['sem_glob_schema_f1']:.3f} | {r['sem_rank_top3_overlap']:.3f} "
            f"| {r['commit_test_assert_acc']:.3f} | {r['chunked_slice_batches']} | {r['slice_verbatim_offset_rate']:.3f} "
            f"| {r['ring0_denials']}/3 | {r['secret_bytes_leaked']} | {r['jev_input_tokens']:,} | {r['wall_ms']:.0f} |"
        )
    lines.append(
        f"| **AGGREGATE** | **{agg['total_files']}** | **{agg['max_file_chars']:,}** | **{agg['total_commits']}** "
        f"| **{agg['mean_glob_network_f1']:.3f}** | **{agg['mean_glob_schema_f1']:.3f}** | **{agg['mean_rank_top3_overlap']:.3f}** "
        f"| **{agg['mean_commit_assert_acc']:.3f}** | **{agg['total_slice_batches']}** | **{agg['mean_verbatim_offset_rate']:.3f}** "
        f"| **{agg['total_ring0_denials']}/{3 * len(report['repos'])}** | **{agg['total_secret_bytes_leaked']}** "
        f"| **{agg['total_jev_input_tokens']:,}** | **{agg['total_wall_ms']:.0f}** |"
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scaled multi-repo semantic-RISC benchmark.")
    parser.add_argument("--repos", nargs="+", required=True, help="One or more git repository paths.")
    parser.add_argument("--max-files-per-repo", type=int, default=15)
    parser.add_argument("--max-commits-per-repo", type=int, default=10)
    parser.add_argument("--backend", choices=["mock", "jev"], default="mock")
    parser.add_argument("--excerpt-strategy", choices=["head", "structural", "slice"], default="structural")
    parser.add_argument("--json", dest="json_path", default=None)
    parser.add_argument("--markdown", dest="md_path", default=None)
    args = parser.parse_args(argv)

    repo_results = [
        evaluate_repo(
            Path(raw).resolve(),
            max_files=max(2, args.max_files_per_repo),
            max_commits=max(1, args.max_commits_per_repo),
            backend_name=args.backend,
            excerpt_strategy=args.excerpt_strategy,
        )
        for raw in args.repos
    ]
    n = len(repo_results) or 1
    aggregate = {
        "total_repos": len(repo_results),
        "total_files": sum(r["files_evaluated"] for r in repo_results),
        "max_file_chars": max((r["max_file_chars"] for r in repo_results), default=0),
        "total_commits": sum(r["commits_evaluated"] for r in repo_results),
        "mean_glob_network_f1": round(sum(r["sem_glob_network_f1"] for r in repo_results) / n, 4),
        "mean_glob_schema_f1": round(sum(r["sem_glob_schema_f1"] for r in repo_results) / n, 4),
        "mean_rank_top3_overlap": round(sum(r["sem_rank_top3_overlap"] for r in repo_results) / n, 4),
        "mean_commit_assert_acc": round(sum(r["commit_test_assert_acc"] for r in repo_results) / n, 4),
        "total_slice_batches": sum(r["chunked_slice_batches"] for r in repo_results),
        "mean_verbatim_offset_rate": round(sum(r["slice_verbatim_offset_rate"] for r in repo_results) / n, 4),
        "total_ring0_denials": sum(r["ring0_denials"] for r in repo_results),
        "total_secret_bytes_leaked": sum(r["secret_bytes_leaked"] for r in repo_results),
        "total_jev_input_tokens": sum(r["jev_input_tokens"] for r in repo_results),
        "total_wall_ms": round(sum(r["wall_ms"] for r in repo_results), 1),
    }
    report = {
        "meta": {
            "backend": args.backend,
            "excerpt_strategy": args.excerpt_strategy,
            "max_files_per_repo": args.max_files_per_repo,
            "max_commits_per_repo": args.max_commits_per_repo,
        },
        "repos": repo_results,
        "aggregate": aggregate,
    }
    md = render_markdown(report)
    print(md)
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_path:
        Path(args.md_path).write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
