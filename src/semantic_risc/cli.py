"""Command-line entrypoint (`semrisc`) for real-world deployment & CI use."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from semantic_risc import ci_gate
from semantic_risc.models import SystemOneError
from semantic_risc.ring0 import redact_secrets
from semantic_risc.rlm import run_rlm_agent
from semantic_risc.workspace import DEFAULT_EXTENSIONS, open_repo, repo_index_warnings


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo", default=".", help="Path to repository (default: .)")
    parser.add_argument("--backend", choices=["mock", "jev"], default="jev", help="System One backend")
    parser.add_argument("--max-files", type=int, default=30, help="Maximum source files to index")
    parser.add_argument("--include-tests", action="store_true", help="Include test files in index")
    parser.add_argument("--ext", nargs="*", default=None, help="Optional file extensions (e.g. .py .ts)")
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=500_000,
        help="Skip files larger than this many bytes (default: 500000)",
    )
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")


def _emit_repo_index_warnings(
    *,
    catalog_files: int,
    skipped: dict[str, int],
    skipped_extensions: dict[str, int],
    extensions: frozenset[str] | None,
    max_file_bytes: int,
) -> None:
    admitted = DEFAULT_EXTENSIONS if extensions is None else extensions
    for line in repo_index_warnings(
        catalog_files=catalog_files,
        skipped=skipped,
        skipped_extensions=skipped_extensions,
        extensions=admitted,
        max_file_bytes=max_file_bytes,
    ):
        print(line, file=sys.stderr)


def _exts(raw: list[str] | None) -> frozenset[str] | None:
    if not raw:
        return None
    return frozenset(item if item.startswith(".") else f".{item}" for item in raw)


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    # Delegate `semrisc gate ...` directly to `semantic_risc.ci_gate.main`.
    if args_list and args_list[0] == "gate":
        return ci_gate.main(args_list[1:])

    parser = argparse.ArgumentParser(
        prog="semrisc",
        description="semantic-RISC CLI: Ring-0 System-One coprocessor for real repositories and CI gates.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("gate", help="Run semantic-RISC PR diff gate (forwards args to ci_gate).")

    p_glob = sub.add_parser("glob", help="Find repository files matching a semantic intent.")
    _add_common(p_glob)
    p_glob.add_argument("intent", help="Semantic intent query")
    p_glob.add_argument("--excerpt-strategy", choices=["head", "structural", "slice"], default="structural")

    p_rank = sub.add_parser("rank", help="Rank repository files against a criterion (pairwise Copeland).")
    _add_common(p_rank)
    p_rank.add_argument("criterion", help="Ranking criterion")
    p_rank.add_argument("--mode", choices=["pairwise", "score"], default="pairwise")
    p_rank.add_argument("--excerpt-strategy", choices=["head", "structural", "slice"], default="structural")
    p_rank.add_argument("--top", type=int, default=5, help="Number of top ranked files to display")

    p_slice = sub.add_parser("slice", help="Extract verbatim Ring-0 evidence spans from a file.")
    _add_common(p_slice)
    p_slice.add_argument("file", help="Repo-relative path to file")
    p_slice.add_argument("query", help="What evidence to keep in the slice")

    p_assert = sub.add_parser("assert", help="Verify propositions against a repository file.")
    _add_common(p_assert)
    p_assert.add_argument("file", help="Repo-relative path to file")
    p_assert.add_argument("propositions", nargs="+", help="One or more propositions to verify")

    p_agent = sub.add_parser(
        "agent",
        help="Run a strict Ring-0 Semantic MMU RLM agent (zero raw file/shell tools).",
    )
    _add_common(p_agent)
    p_agent.set_defaults(max_files=100)
    p_agent.add_argument("task", help="Repository analysis or audit question for the RLM agent")
    p_agent.add_argument(
        "--model",
        default="auto",
        help="Outer OpenRouter model (default: auto -> probes prime-intellect/intellect-4:free first)",
    )
    p_agent.add_argument(
        "--fallback-model",
        default=argparse.SUPPRESS,
        help="429 fallback (auto defaults to paid; explicit free slugs default to none). Empty disables.",
    )
    p_agent.add_argument(
        "--max-turns",
        type=int,
        default=8,
        help="Maximum tool-loop turns, excluding retries and final synthesis",
    )
    p_agent.add_argument(
        "--trace-jsonl",
        default=None,
        help="Optional JSONL file path for exact per-turn model-request/response traces",
    )

    ns = parser.parse_args(args_list)
    repo_path = Path(ns.repo).resolve()
    try:
        return _run(ns, repo_path)
    except SystemOneError as exc:
        # Missing credentials (or another System One failure) exit cleanly, no traceback.
        print(f"semrisc {ns.cmd}: {exc}", file=sys.stderr)
        if "TYPESAFE_API_KEY" in str(exc):
            print(
                "Set TYPESAFE_API_KEY to use --backend jev, or pass --backend mock for an offline run.",
                file=sys.stderr,
            )
        return 2


def _run(ns: argparse.Namespace, repo_path: Path) -> int:
    if ns.cmd == "agent":
        route = {"fallback_model": ns.fallback_model or None} if hasattr(ns, "fallback_model") else {}
        try:
            report = run_rlm_agent(
                repo_path,
                ns.task,
                model=ns.model,
                backend=ns.backend,
                extensions=_exts(ns.ext),
                include_tests=ns.include_tests,
                max_files=ns.max_files,
                max_file_bytes=ns.max_file_bytes,
                max_turns=ns.max_turns,
                trace_jsonl=ns.trace_jsonl,
                **route,
            )
        except RuntimeError as exc:
            if "OPENROUTER_API_KEY" in str(exc):
                print(
                    "OPENROUTER_API_KEY is not set. semrisc agent needs an outer-LLM key "
                    "even when --backend mock is used for Jev.",
                    file=sys.stderr,
                )
                return 2
            raise
        _emit_repo_index_warnings(
            catalog_files=report.catalog_files,
            skipped=report.skipped,
            skipped_extensions=report.skipped_extensions,
            extensions=report.extensions,
            max_file_bytes=report.max_file_bytes,
        )
        if ns.as_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            attempts = len(report.outer_attempts)
            print(
                f"semrisc agent (model={report.model_used}, backend={report.backend}, "
                f"turns={report.turns}, outer_attempts={attempts}, tools={report.tool_calls}, "
                f"ring0_denials={report.ring0_denials}, "
                f"outer_tokens={report.outer_prompt_tokens}+{report.outer_completion_tokens}, "
                f"mmu_calls={report.mmu_calls}, {report.wall_ms}ms):"
            )
            if report.fallback_reason:
                print(f"  [fallback] {report.fallback_reason}")
            print()
            print(report.answer)
            if report.proposed_patches:
                print(f"\n--- Proposed Patches ({len(report.proposed_patches)}, disk untouched) ---")
                for idx, patch in enumerate(report.proposed_patches, 1):
                    print(f"[{idx}] {patch.path} (L{patch.line_start}-L{patch.line_end}): {patch.rationale}")
                    print(patch.unified_diff)
        return 0

    with open_repo(
        repo_path,
        backend=ns.backend,
        extensions=_exts(ns.ext),
        include_tests=ns.include_tests,
        max_files=ns.max_files,
        max_file_bytes=ns.max_file_bytes,
    ) as ctx:
        _emit_repo_index_warnings(
            catalog_files=ctx.catalog_files,
            skipped=ctx.skipped,
            skipped_extensions=ctx.skipped_extensions,
            extensions=ctx.extensions,
            max_file_bytes=ctx.max_file_bytes,
        )
        if ns.cmd == "glob":
            if ctx.catalog_files == 0:
                payload = {"intent": ns.intent, "hits": [], "review": []}
                if ns.as_json:
                    print(json.dumps(payload, indent=2))
                else:
                    print("sem_glob (0 accept, 0 review):")
                return 0
            res = ctx.glob(ns.intent, excerpt_strategy=ns.excerpt_strategy)
            payload = {
                "intent": ns.intent,
                "hits": [{"path": h.path.removeprefix("repo/"), "p": round(h.probability, 4)} for h in res.hits],
                "review": [{"path": h.path.removeprefix("repo/"), "p": round(h.probability, 4)} for h in res.review],
            }
            if ns.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"sem_glob ({len(res.hits)} accept, {len(res.review)} review):")
                for h in res.hits:
                    print(f"  [ACCEPT p={h.probability:.3f}] {h.path.removeprefix('repo/')}")
                for h in res.review:
                    print(f"  [REVIEW p={h.probability:.3f}] {h.path.removeprefix('repo/')}")
            return 0

        if ns.cmd == "rank":
            if ctx.catalog_files == 0:
                payload = {
                    "criterion": ns.criterion,
                    "mode": ns.mode,
                    "ranked": [],
                }
                if ns.as_json:
                    print(json.dumps(payload, indent=2))
                else:
                    print(f"sem_rank ({ns.mode}, top 0):")
                return 0
            res = ctx.rank(ns.criterion, mode=ns.mode, excerpt_strategy=ns.excerpt_strategy)
            top_items = res.ranked[: max(1, ns.top)]
            payload = {
                "criterion": ns.criterion,
                "mode": ns.mode,
                "ranked": [
                    {"path": item.path.removeprefix("repo/"), "score": round(item.score, 4)}
                    for item in top_items
                ],
            }
            if ns.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"sem_rank ({ns.mode}, top {len(top_items)}):")
                for idx, item in enumerate(top_items, 1):
                    print(f"  {idx}. [{item.score:.3f}] {item.path.removeprefix('repo/')}")
            return 0

        if ns.cmd == "slice":
            res = ctx.slice(ns.file, ns.query)
            payload = {
                "file": ns.file,
                "query": ns.query,
                "pieces": [
                    {
                        "start": p.start,
                        "end": p.end,
                        "p": round(p.probability or 0.0, 4),
                        "text": redact_secrets(p.text)[0],
                    }
                    for p in res.pieces
                ],
            }
            if ns.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"sem_slice ({len(res.pieces)} kept, {len(res.review)} review):")
                for p in res.pieces:
                    print(f"  [{p.start}:{p.end} p={p.probability or 0.0:.3f}] {redact_secrets(p.text)[0]}")
            return 0

        if ns.cmd == "assert":
            res = ctx.assert_(ns.file, ns.propositions)
            payload = {
                "file": ns.file,
                "assertions": [
                    {"proposition": a.proposition, "p": round(a.probability, 4), "band": a.band.value}
                    for a in res.assertions
                ],
            }
            if ns.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"sem_assert ({ns.file}):")
                for a in res.assertions:
                    print(f"  [{a.band.value.upper():6s} p={a.probability:.3f}] {a.proposition}")
            return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
