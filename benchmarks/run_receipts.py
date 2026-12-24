"""Local benchmark receipt lifecycle; never relabel old rows under a new identity."""
from __future__ import annotations

import fcntl
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def runner_digest(script: Path, root: Path) -> str:
    # Bind the executed runner, receipt protocol and local Python package, not
    # unrelated documentation commits or the absolute checkout path.
    files = [script.resolve(), Path(__file__).resolve(), *(root / "src" / "semantic_risc").rglob("*.py")]
    return canonical_digest({
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    })


def lock_run(stack: ExitStack, out: Path, *, resume: bool) -> None:
    lock = out / ".run-lock"
    if resume:
        # Legacy receipts lack a verified identity; do not mutate them to
        # manufacture one. New runs create the lock before their manifest.
        if not lock.is_file() or not (out / "manifest.json").is_file():
            raise SystemExit("Refusing resume without a versioned run identity; use a fresh directory.")
        fh = stack.enter_context(lock.open("rb"))
    else:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise SystemExit(f"Refusing nonempty output directory {out}; use a fresh directory or explicit --resume.")
        try:
            fh = stack.enter_context(lock.open("xb"))
        except FileExistsError:
            raise SystemExit(f"Run directory {out} is already reserved.") from None
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Run directory {out} is already in use.") from None


def checked_completed(
    out: Path,
    *,
    resume: bool,
    manifest: dict[str, Any],
    expected: set[tuple[Any, str]],
    id_field: str,
) -> dict[tuple[Any, str], dict[str, Any]]:
    """Validate identity and every prior key before changing any receipt."""
    mp, rp = out / "manifest.json", out / "results.jsonl"
    if not resume:
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {}

    old = json.loads(mp.read_text(encoding="utf-8"))
    if old.get("run_identity") != manifest["run_identity"]:
        raise SystemExit("Resume refused: run identity differs (input, model, arm, inference settings or runner code).")
    completed, seen, errors = {}, set(), []
    for line in rp.read_text(encoding="utf-8").splitlines() if rp.is_file() else []:
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (rec[id_field], rec["arm"])
        if key not in expected:
            raise SystemExit(f"Resume refused: unexpected result key {key!r}.")
        if key in seen:
            raise SystemExit(f"Resume refused: duplicate result key {key!r}.")
        if "error" not in rec:
            raise SystemExit(f"Resume refused: missing error status for {key!r}.")
        seen.add(key)
        if rec["error"] is None:
            completed[key] = rec
        else:
            errors.append(rec)
    # Keep prior reported errors for cost/attempt audit; the summary remains
    # one final row per key, not total historical spend.
    if errors:
        with (out / "failed_attempts.jsonl").open("a", encoding="utf-8") as fh:
            for rec in errors:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp = out / ".results-resume.tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in completed.values()), encoding="utf-8")
        tmp.replace(rp)
    return completed
