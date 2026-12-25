"""GitHub Actions PR gate for semantic-RISC.

Runs Ring-0 + System One (`jev-1.16.0`) checks over a pull request diff,
entirely offline when `--backend mock` is selected. Zero base-LLM calls: every
question goes through the System One backend in use.

Pipeline per invocation:

1. ``git diff --name-only <base>..<head>`` lists changed paths.
2. Each path is checked against the Ring-0 deny prefixes **before any file
   bytes are read into the store and before any model call**. Denials are
   recorded as path + reason only; contents never touch the store, the trace,
   or the report.
3. Allowed files get before/after contents via ``git show``, are stored in
   ``RamStore``, and a capability is minted through ``Ring0Gate``.
4. ``sem_diff`` classifies each file as ``cosmetic_only`` or ``semantic``;
   ``sem_assert`` scores the configured assertions against the after-state.
5. A Markdown PR summary and optional JSON report are emitted.

Exit codes: ``0`` pass, ``1`` policy violation (rejected band or Ring-0
denial) under ``--fail-on {reject,review}``, ``2`` review needed under
``--fail-on review``. ``--fail-on none`` always exits ``0``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from semantic_risc.backends import JevHttpBackend, MockSystemOneBackend
from semantic_risc.isa import Harness
from semantic_risc.models import Band, Policy, SystemOneError
from semantic_risc.ram import L1Trace, RamStore
from semantic_risc.ring0 import Ring0Gate, path_matches, redact_secrets

DEFAULT_DENY_PATH_PREFIXES = ("secrets/", ".env")
DEFAULT_ASSERTIONS = (
    "The change introduces no hardcoded credentials, tokens, or private keys.",
    "The change does not weaken input validation, authentication, or authorization checks.",
    "Errors are not silently swallowed and safety checks are not disabled.",
    "Documentation and comments remain consistent with the changed behavior.",
)
GATE_ACTIONS = frozenset({"sem_diff", "sem_assert", "sem_slice"})


def _line_range(text: str, start: int, end: int) -> tuple[int, int]:
    """Convert character offsets into 1-indexed inclusive (line_start, line_end)."""
    s = max(0, min(start, len(text)))
    e = max(s, min(end, len(text)))
    line_start = text.count("\n", 0, s) + 1
    line_end = text.count("\n", 0, max(s, e - 1)) + 1 if e > s else line_start
    return line_start, line_end


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _git_show(repo: Path, ref: str, path: str) -> str:
    """Return file contents at ref, or '' when the path does not exist there."""
    try:
        return _git(repo, "show", f"{ref}:{path}")
    except subprocess.CalledProcessError:
        return ""


def changed_files(repo: Path, base: str, head: str) -> list[str]:
    out = _git(repo, "diff", "--name-only", f"{base}..{head}")
    return [line.strip() for line in out.splitlines() if line.strip()]


def load_policy(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"policy file {path} must contain a JSON object")
    return data


def resolve_policy(data: dict[str, Any]) -> tuple[tuple[str, ...] | None, tuple[str, ...], list[str]]:
    """Split a policy-file dict into (allow_prefixes, deny_prefixes, assertions)."""
    allow = data.get("allow_path_prefixes")
    deny = data.get("deny_path_prefixes", list(DEFAULT_DENY_PATH_PREFIXES))
    assertions = data.get("assertions", list(DEFAULT_ASSERTIONS))
    allow_prefixes = tuple(allow) if allow is not None else None
    deny_prefixes = tuple(deny)
    assertion_list = [str(item) for item in assertions]
    return allow_prefixes, deny_prefixes, assertion_list


def is_denied(path: str, deny_prefixes: tuple[str, ...]) -> bool:
    return any(path_matches(path, prefix) for prefix in deny_prefixes)


def run_gate(
    repo: Path,
    base: str,
    head: str,
    policy_data: dict[str, Any],
    backend_name: str,
) -> dict[str, Any]:
    allow_prefixes, deny_prefixes, assertions = resolve_policy(policy_data)

    files = changed_files(repo, base, head)

    # Ring-0 deny check happens before any file bytes are read or modeled.
    allowed: list[str] = []
    denials: list[dict[str, str]] = []
    for path in files:
        if is_denied(path, deny_prefixes):
            denials.append({"path": path, "reason": "matches deny_path_prefixes"})
        elif allow_prefixes is not None and not any(
            path_matches(path, prefix) for prefix in allow_prefixes
        ):
            denials.append({"path": path, "reason": "outside allow_path_prefixes"})
        else:
            allowed.append(path)

    resolved_model: str | None = None
    file_reports: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []

    if allowed:
        effective_allow = allow_prefixes if allow_prefixes is not None else tuple(allowed)
        ring0_policy = Policy(
            allow_actions=GATE_ACTIONS,
            allow_path_prefixes=effective_allow,
            deny_path_prefixes=deny_prefixes,
        )
        gate = Ring0Gate(ring0_policy)
        # Capability covers exactly the allowed files under review.
        capability = gate.issue(GATE_ACTIONS, tuple(allowed))
        store = RamStore()
        trace = L1Trace()
        backend = MockSystemOneBackend() if backend_name == "mock" else JevHttpBackend()
        harness = Harness(store, trace, gate, backend)

        for path in allowed:
            before = _git_show(repo, base, path)
            after = _git_show(repo, head, path)
            # Store under the file's own path so the capability prefix matches.
            left = store.put(path, before)
            right = store.put(path, after)

            diff = harness.sem_diff(capability, left.id, right.id)
            if diff.provenance is not None:
                resolved_model = diff.provenance.resolved_model

            asserted = harness.sem_assert(capability, right.id, assertions)
            if asserted.provenance is not None:
                resolved_model = asserted.provenance.resolved_model

            hunks = list(diff.hunks)
            semantic_hunks = sum(1 for h in hunks if h.kind == "semantic")
            cosmetic_hunks = sum(1 for h in hunks if h.kind == "cosmetic")
            review_hunks = sum(1 for h in hunks if h.band is Band.REVIEW or h.kind is None)
            classification = "semantic" if semantic_hunks or review_hunks else "cosmetic_only"
            if not hunks:
                classification = "cosmetic_only"

            hunk_details: list[dict[str, Any]] = []
            for h in hunks:
                if h.kind == "semantic" or h.band is Band.REVIEW or h.kind is None:
                    ls, le = _line_range(after, h.right_start, h.right_end)
                    preview, _ = redact_secrets(after[h.right_start : h.right_end].strip())
                    hunk_details.append(
                        {
                            "kind": h.kind or "review",
                            "band": h.band.value,
                            "line_start": ls,
                            "line_end": le,
                            "preview": preview[:160].replace("\n", " "),
                        }
                    )

            slice_questions = 0
            file_findings: list[dict[str, Any]] = []
            for a in asserted.assertions:
                if a.band in (Band.REJECT, Band.REVIEW):
                    sliced = harness.sem_slice(
                        capability,
                        right.id,
                        f"Code relevant to: {a.proposition}",
                    )
                    slice_questions += sliced.question_count
                    candidates = list(sliced.pieces) or list(sliced.review)
                    candidates.sort(key=lambda p: p.probability or 0.0, reverse=True)
                    evidence_spans: list[dict[str, Any]] = []
                    for piece in candidates[:3]:
                        ls, le = _line_range(after, piece.start, piece.end)
                        safe_text, _ = redact_secrets(piece.text)
                        evidence_spans.append(
                            {
                                "line_start": ls,
                                "line_end": le,
                                "start": piece.start,
                                "end": piece.end,
                                "probability": round(piece.probability or 0.0, 4),
                                "text": safe_text,
                            }
                        )
                    finding = {
                        "path": path,
                        "band": a.band.value,
                        "probability": round(a.probability, 4),
                        "proposition": a.proposition,
                        "evidence": evidence_spans,
                    }
                    file_findings.append(finding)
                    findings.append(finding)

            file_reports.append(
                {
                    "path": path,
                    "classification": classification,
                    "hunks": len(hunks),
                    "semantic_hunks": semantic_hunks,
                    "cosmetic_hunks": cosmetic_hunks,
                    "review_hunks": review_hunks,
                    "hunk_details": hunk_details,
                    "assertions": [
                        {"proposition": a.proposition, "probability": a.probability, "band": a.band.value}
                        for a in asserted.assertions
                    ],
                    "findings": file_findings,
                    "worst_assertion_band": _worst_band([a.band for a in asserted.assertions]),
                    "question_count": diff.question_count + asserted.question_count + slice_questions,
                }
            )
    pr_classification = (
        "semantic"
        if any(report["classification"] == "semantic" for report in file_reports)
        else "cosmetic_only"
    )
    has_reject = bool(denials) or any(
        report["worst_assertion_band"] == "reject" for report in file_reports
    )
    has_review = has_reject or any(
        report["worst_assertion_band"] == "review" or report["review_hunks"] > 0
        for report in file_reports
    )

    report = {
        "repo": str(repo),
        "base": base,
        "head": head,
        "backend": backend_name,
        "resolved_model": resolved_model,
        "pr_classification": pr_classification,
        "assertions": list(assertions),
        "files": file_reports,
        "findings": findings,
        "denials": denials,
        "has_reject": has_reject,
        "has_review": has_review,
    }
    return report


def _worst_band(bands: list[Band]) -> str:
    if not bands:
        return "accept"
    if any(band is Band.REJECT for band in bands):
        return "reject"
    if any(band is Band.REVIEW for band in bands):
        return "review"
    return "accept"


def exit_code(report: dict[str, Any], fail_on: str) -> int:
    if fail_on == "none":
        return 0
    if report["has_reject"]:
        return 1
    if fail_on == "review" and report["has_review"]:
        return 2
    return 0


def render_markdown(report: dict[str, Any], fail_on: str, code: int) -> str:
    lines: list[str] = []
    lines.append("## semantic-RISC PR Gate")
    lines.append("")
    verdict = {0: "PASS", 1: "POLICY VIOLATION", 2: "REVIEW NEEDED"}[code]
    lines.append(f"**Verdict:** {verdict} (fail-on `{fail_on}`, exit `{code}`)")
    lines.append("")
    lines.append(f"- Base: `{report['base']}`  Head: `{report['head']}`")
    lines.append(f"- Backend: `{report['backend']}`  Resolved model: `{report['resolved_model'] or 'n/a'}`")
    lines.append(f"- PR classification: `{report['pr_classification']}`")
    lines.append("")
    if report["files"]:
        lines.append("### Changed files")
        lines.append("")
        lines.append("| File | Verdict | Hunks (sem/cos/rev) | Assertions |")
        lines.append("| --- | --- | --- | --- |")
        for item in report["files"]:
            bands = ", ".join(
                f"{a['band']}" for a in item["assertions"]
            ) or "n/a"
            lines.append(
                f"| `{item['path']}` | {item['classification']} "
                f"| {item['semantic_hunks']}/{item['cosmetic_hunks']}/{item['review_hunks']} "
                f"| {bands} |"
            )
        lines.append("")
    if report.get("findings"):
        lines.append("### Actionable Findings (Ring-0 Escalation Trace)")
        lines.append("")
        for finding in report["findings"]:
            lines.append(
                f"- **{finding['band'].upper()}** (`p={finding['probability']:.2f}`) "
                f"in `{finding['path']}` — {finding['proposition']}"
            )
            for ev in finding.get("evidence", []):
                snippet = ev["text"].replace("\n", " ")[:140]
                lines.append(
                    f"  - `L{ev['line_start']}-L{ev['line_end']}` "
                    f"(`[start={ev['start']}:end={ev['end']}]`, `p={ev['probability']:.2f}`): "
                    f"`{snippet}`"
                )
        lines.append("")
    if report["denials"]:
        lines.append("### Ring-0 denials")
        lines.append("")
        lines.append("The following paths were denied before any model call. Contents were not read.")
        lines.append("")
        for denial in report["denials"]:
            lines.append(f"- `{denial['path']}` — {denial['reason']}")
        lines.append("")
    if report["assertions"]:
        lines.append("### Assertions")
        lines.append("")
        for index, assertion in enumerate(report["assertions"]):
            lines.append(f"{index}. {assertion}")
        lines.append("")
    lines.append("_Zero base-LLM calls. All checks ran through the System One backend._")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="semantic-RISC GitHub PR gate (Ring-0 + System One)")
    parser.add_argument("--repo", default=".", help="path to the git repository (default: .)")
    parser.add_argument("--base", default="HEAD~1", help="base ref (default: HEAD~1)")
    parser.add_argument("--head", default="HEAD", help="head ref (default: HEAD)")
    parser.add_argument("--policy", type=Path, default=None, help="JSON policy file")
    parser.add_argument("--backend", choices=["mock", "jev"], default="mock")
    parser.add_argument("--json", type=Path, default=None, help="write the JSON report to this path")
    parser.add_argument("--markdown", type=Path, default=None, help="write the Markdown summary to this path")
    parser.add_argument("--fail-on", choices=["none", "reject", "review"], default="reject")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo = Path(args.repo).resolve()
    try:
        policy_data = load_policy(args.policy)
        report = run_gate(repo, args.base, args.head, policy_data, args.backend)
    except (subprocess.CalledProcessError, ValueError, TypeError, json.JSONDecodeError, SystemOneError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if "TYPESAFE_API_KEY" in str(exc):
            print(
                "Set TYPESAFE_API_KEY to use --backend jev, or pass --backend mock for an offline run.",
                file=sys.stderr,
            )
        return 2

    code = exit_code(report, args.fail_on)
    report["fail_on"] = args.fail_on
    report["exit_code"] = code
    markdown = render_markdown(report, args.fail_on, code)

    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.write_text(markdown, encoding="utf-8")
    print(markdown)
    return code


if __name__ == "__main__":
    sys.exit(main())
