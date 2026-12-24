"""3-Tier RLM Coprocessor Pattern: Tier 0 Python + Tier 1 semantic-RISC -> Tier 2 Synthesis Packet.

Shows how an RLM (e.g. nano-rlm, IPython kernel, or Hermes execute_code) uses
semantic-RISC to narrow an entire repository down to a tiny, verbatim,
Ring-0-verified evidence packet BEFORE spending a single frontier-LLM token.

Run offline:
    uv run --frozen python examples/rlm_coprocessor_loop.py --repo . --backend mock

Run live on jev-1.16.0:
    export TYPESAFE_API_KEY=...
    uv run --frozen python examples/rlm_coprocessor_loop.py --repo . --backend jev
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semantic_risc import open_repo


def build_tier2_evidence_packet(
    repo: Path,
    question: str,
    *,
    backend: str = "mock",
    max_files: int = 15,
    top_k: int = 2,
) -> dict[str, object]:
    """Run Tier 0 + Tier 1 coprocessor calls and emit a compact Tier 2 handoff packet."""
    with open_repo(
        repo,
        backend=backend,  # type: ignore[arg-type]
        extensions=frozenset({".py"}),
        max_files=max_files,
    ) as ctx:
        total_repo_chars = sum(ctx.harness.store.require(h).nchars for h in ctx.handles_by_path.values())

        # Tier 1a: semantic file filter (structural excerpts, 0 frontier-LLM tokens)
        glob_res = ctx.glob(question)
        candidates = list(glob_res.hits) or list(glob_res.review)

        # Tier 1b: pairwise ranking to isolate top_k files
        if len(candidates) >= 2:
            ranked = ctx.rank(question, paths=candidates, mode="pairwise").ranked[:top_k]
        elif candidates:
            ranked = candidates[:top_k]
        else:
            ranked = ctx.rank(question, mode="pairwise").ranked[:top_k]

        # Tier 1c: chunked verbatim slicing on ONLY the top_k files
        slices = []
        packet_chars = 0
        for item in ranked:
            rel_path = item.path.removeprefix("repo/")
            s_res = ctx.slice(item, question)
            kept = list(s_res.pieces) or list(s_res.review)[:3]
            spans = []
            for p in kept[:5]:
                packet_chars += len(p.text)
                spans.append({
                    "start": p.start,
                    "end": p.end,
                    "p": round(p.probability or 0.0, 4),
                    "text": p.text,
                })
            slices.append({"path": rel_path, "spans": spans})

        compression = round(total_repo_chars / max(1, packet_chars), 1)
        return {
            "question": question,
            "repo": repo.name,
            "files_indexed": len(ctx.paths),
            "total_repo_chars": total_repo_chars,
            "tier2_packet_chars": packet_chars,
            "context_compression_ratio": f"{compression}x",
            "trace_entries": len(ctx.trace),
            "evidence": slices,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="3-Tier RLM Coprocessor Loop demo.")
    parser.add_argument("--repo", default=".", help="Repository path")
    parser.add_argument("--backend", choices=["mock", "jev"], default="mock")
    parser.add_argument(
        "--question",
        default="How are Ring-0 capability policies and secret path denials enforced?",
    )
    args = parser.parse_args()

    packet = build_tier2_evidence_packet(
        Path(args.repo).resolve(),
        args.question,
        backend=args.backend,
    )
    print(json.dumps(packet, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
