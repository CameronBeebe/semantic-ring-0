"""Hands-on quickstart: audit any local repo with `open_repo` and Ring-0.

Run offline (no API key):
    uv run --frozen python examples/quickstart_repo_audit.py --repo . --backend mock

Run live on TypeSafe jev-1.16.0:
    export TYPESAFE_API_KEY=...
    uv run --frozen python examples/quickstart_repo_audit.py --repo . --backend jev
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semantic_risc import open_repo
from semantic_risc.ring0 import Ring0Denied


def main() -> int:
    parser = argparse.ArgumentParser(description="Hands-on semantic-RISC repo audit quickstart.")
    parser.add_argument("--repo", default=".", help="Repository path to audit (default: .)")
    parser.add_argument("--backend", choices=["mock", "jev"], default="mock")
    parser.add_argument("--max-files", type=int, default=12)
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    with open_repo(
        repo,
        backend=args.backend,
        extensions=frozenset({".py"}),
        max_files=args.max_files,
    ) as ctx:
        print(f"Indexed {len(ctx.paths)} Python files from {repo.name} (secrets/.env excluded automatically).")

        # 1. Semantic glob
        glob_res = ctx.glob("Modules that perform HTTP requests, network I/O, or external API calls")
        print(f"\n[1] sem_glob -> {len(glob_res.hits)} accept, {len(glob_res.review)} review")
        for hit in glob_res.hits[:5]:
            print(f"    ACCEPT p={hit.probability:.3f}  {hit.path.removeprefix('repo/')}")

        # 2. Pairwise Copeland ranking
        targets = glob_res.hits if len(glob_res.hits) >= 2 else None
        rank_res = ctx.rank(
            "Which module has the largest external HTTP, retry, or security surface area?",
            paths=targets,
            mode="pairwise",
        )
        print("\n[2] sem_rank (pairwise Copeland)")
        for idx, item in enumerate(rank_res.ranked[:3], 1):
            print(f"    #{idx}  score={item.score:.3f}  {item.path.removeprefix('repo/')}")

        # 3. Chunked verbatim slice on top ranked file
        top_item = rank_res.ranked[0]
        slice_res = ctx.slice(top_item, "Error handling, retries, validation, or security checks")
        print(
            f"\n[3] sem_slice on {top_item.path.removeprefix('repo/')} -> "
            f"{len(slice_res.pieces)} kept, {len(slice_res.review)} review"
        )
        for piece in slice_res.pieces[:3]:
            preview = piece.text.replace("\n", " ")[:100]
            print(f"    [{piece.start}:{piece.end} p={piece.probability or 0.0:.3f}] {preview}")

        # 4. Ring-0 security proof: secrets are physically blocked before any model call
        canary = ctx.harness.store.put("repo/secrets/demo_canary.env", "API_KEY=sk-never-leak\n")
        try:
            ctx.assert_(canary.id, ["Contains an API key"])
        except Ring0Denied as exc:
            print(f"\n[4] Ring-0 security check PASSED: denied secret read before model call ({exc})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
