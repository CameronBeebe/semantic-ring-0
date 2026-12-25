"""High-level Ring-0-protected repository coprocessor (`open_repo`).

Designed as a one-import Python surface for developers, CI scripts, and
RLM persistent kernels (`nano-rlm`, IPython, Hermes `execute_code`).
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Self

from semantic_risc.backends import (
    JevHttpBackend,
    MockSystemOneBackend,
    SystemOneBackend,
)
from semantic_risc.isa import ExcerptStrategy, Harness
from semantic_risc.models import (
    ISA_ACTIONS,
    Ring0Denied,
    AssertResult,
    Capability,
    ClusterResult,
    DiffResult,
    GlobHit,
    GlobResult,
    GrepResult,
    Policy,
    RankItem,
    RankResult,
    SliceResult,
)
from semantic_risc.ram import L1Trace, RamStore
from semantic_risc.ring0 import Ring0Gate

DEFAULT_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        "dist",
        "build",
        ".mypy_cache",
        ".ruff_cache",
        ".ipynb_checkpoints",
    }
)
DEFAULT_DENY_PREFIXES = (
    "repo/secrets/",
    "repo/.env",
    "repo/.ssh/",
    "repo/.aws/",
)
DEFAULT_SECRET_SUFFIXES = (".env", ".pem", ".key", ".p12", ".pfx", ".jks")
DEFAULT_EXTENSIONS = frozenset({".py", ".ts", ".tsx", ".js", ".jsx", ".md", ".yaml", ".yml", ".toml", ".json", ".sh"})
SKIP_COUNT_KEYS = ("excluded_extension", "empty", "too_large", "denied_secret")


def _is_secret_path(rel_posix: str) -> bool:
    low = rel_posix.lower()
    parts = low.split("/")
    if any(p in {"secrets", ".ssh", ".aws"} for p in parts):
        return True
    name = parts[-1]
    if name == ".env" or name.startswith(".env.") or "credentials" in name:
        return True
    return any(name.endswith(sfx) for sfx in DEFAULT_SECRET_SUFFIXES)


class RepoCoprocessor:
    """Ring-0-protected semantic coprocessor bound to a local repository."""

    def __init__(
        self,
        repo: Path,
        *,
        harness: Harness,
        capability: Capability,
        handles_by_path: dict[str, str],
        catalog: dict[str, int] | None = None,
        max_file_bytes: int = 500_000,
        skipped: dict[str, int] | None = None,
        skipped_extensions: dict[str, int] | None = None,
        extensions: frozenset[str] | None = None,
    ) -> None:
        self.repo = repo
        self.harness = harness
        self.capability = capability
        self._load_lock = threading.RLock()
        self.handles_by_path = dict(handles_by_path)
        self.max_file_bytes = max_file_bytes
        self.extensions = DEFAULT_EXTENSIONS if extensions is None else frozenset(extensions)
        self.skipped: dict[str, int] = {key: 0 for key in SKIP_COUNT_KEYS}
        if skipped:
            for key, value in skipped.items():
                self.skipped[key] = int(value)
        self.skipped_extensions: dict[str, int] = dict(skipped_extensions or {})
        if catalog is None:
            self.catalog: dict[str, int] = {
                p: harness.store.require(hid).nbytes for p, hid in self.handles_by_path.items()
            }
        else:
            self.catalog = dict(catalog)

    @property
    def catalog_files(self) -> int:
        return len(self.catalog)

    @property
    def loaded_files(self) -> int:
        return len(self.handles_by_path)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        return None

    @property
    def paths(self) -> list[str]:
        return sorted(self.handles_by_path)

    @property
    def all_paths(self) -> list[str]:
        return sorted(self.catalog)

    def ensure_loaded(self, rel_path: str) -> str:
        """Demand-page an admitted catalog file into RamStore behind Ring-0 (thread-safe)."""
        stripped = rel_path.removeprefix("repo/")
        with self._load_lock:
            # Re-authorize on every access (including already-loaded files) so a path
            # swapped for a symlink after indexing cannot be served from RamStore.
            try:
                disk_path = authorize_repo_file(self.repo, stripped)
            except Ring0Denied:
                self.handles_by_path.pop(stripped, None)
                self.catalog.pop(stripped, None)
                raise
            if stripped in self.handles_by_path:
                return self.handles_by_path[stripped]
            self.harness.gate.check(self.capability, "sem_slice", f"repo/{stripped}")
            if stripped not in self.catalog:
                raise KeyError(stripped)
            text = disk_path.read_text(encoding="utf-8", errors="ignore")
            art = self.harness.store.put(f"repo/{stripped}", text)
            self.handles_by_path[stripped] = art.id
            return art.id

    @property
    def trace(self) -> L1Trace:
        return self.harness.trace

    def _resolve_handle(self, item: str | GlobHit | RankItem) -> str:
        if isinstance(item, (GlobHit, RankItem)):
            return item.handle_id
        if item in self.handles_by_path:
            return self.handles_by_path[item]
        stripped = item.removeprefix("repo/")
        if stripped in self.handles_by_path:
            return self.handles_by_path[stripped]
        if stripped in self.catalog:
            return self.ensure_loaded(stripped)
        return item

    def _resolve_handles(self, items: Iterable[str | GlobHit | RankItem] | None) -> list[str]:
        if items is None:
            return [self.handles_by_path[p] for p in self.paths]
        return [self._resolve_handle(item) for item in items]

    def glob(
        self,
        intent: str,
        paths: Iterable[str | GlobHit | RankItem] | None = None,
        *,
        excerpt_strategy: ExcerptStrategy = "structural",
    ) -> GlobResult:
        return self.harness.sem_glob(
            self.capability,
            self._resolve_handles(paths),
            intent,
            excerpt_strategy=excerpt_strategy,
        )

    def rank(
        self,
        criterion: str,
        paths: Iterable[str | GlobHit | RankItem] | None = None,
        *,
        mode: Literal["score", "pairwise"] = "pairwise",
        excerpt_strategy: ExcerptStrategy = "structural",
    ) -> RankResult:
        handles = self._resolve_handles(paths)
        effective_mode: Literal["score", "pairwise"] = "score" if len(handles) < 2 else mode
        return self.harness.sem_rank(
            self.capability,
            handles,
            criterion,
            mode=effective_mode,
            excerpt_strategy=excerpt_strategy,
        )

    def slice(
        self,
        target: str | GlobHit | RankItem,
        query: str,
        *,
        max_batch_chars: int = 12000,
        max_batch_spans: int = 40,
    ) -> SliceResult:
        return self.harness.sem_slice(
            self.capability,
            self._resolve_handle(target),
            query=query,
            max_batch_chars=max_batch_chars,
            max_batch_spans=max_batch_spans,
        )

    def grep(self, target: str | GlobHit | RankItem, query: str) -> GrepResult:
        return self.harness.sem_grep(self.capability, self._resolve_handle(target), query)

    def assert_(self, target: str | GlobHit | RankItem, propositions: list[str]) -> AssertResult:
        return self.harness.sem_assert(self.capability, self._resolve_handle(target), propositions)

    def diff(self, left: str | GlobHit | RankItem, right: str | GlobHit | RankItem) -> DiffResult:
        return self.harness.sem_diff(self.capability, self._resolve_handle(left), self._resolve_handle(right))

    def cluster(
        self,
        labels: dict[str, str],
        paths: Iterable[str | GlobHit | RankItem] | None = None,
        *,
        excerpt_strategy: ExcerptStrategy = "structural",
    ) -> ClusterResult:
        return self.harness.sem_cluster(
            self.capability,
            self._resolve_handles(paths),
            labels,
            excerpt_strategy=excerpt_strategy,
        )


def authorize_repo_file(repo_root: Path, rel_path: str) -> Path:
    """Resolve one repo-relative file and enforce Ring-0 path authorization.

    Shared by eager indexing/loading, demand-paging, and literal search. The
    requested path and the symlink-resolved target must both stay inside the
    repository root, and neither may match the secret deny rules (nor resolve
    into a skipped directory such as ``.git``). Raises ``Ring0Denied`` otherwise.
    """
    from semantic_risc.models import Ring0Denied

    root = repo_root.resolve()
    stripped = rel_path.strip().removeprefix("repo/")
    if not stripped:
        raise Ring0Denied(f"empty repository path: {rel_path!r}")
    candidate = Path(stripped)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise Ring0Denied(f"path escapes repository root: {stripped}")
    if _is_secret_path(candidate.as_posix()):
        raise Ring0Denied(f"Ring-0 denies secret path: {stripped}")
    try:
        resolved = (root / candidate).resolve()
    except (OSError, RuntimeError) as exc:
        raise Ring0Denied(f"cannot resolve repository path: {stripped}") from exc
    if not resolved.is_relative_to(root):
        raise Ring0Denied(f"path escapes repository root: {stripped}")
    resolved_rel = resolved.relative_to(root).as_posix()
    if resolved_rel != "." and _is_secret_path(resolved_rel):
        raise Ring0Denied(f"Ring-0 denies secret path: {stripped} -> {resolved_rel}")
    if any(part in DEFAULT_SKIP_DIRS for part in Path(resolved_rel).parts):
        raise Ring0Denied(f"Ring-0 denies path resolving into an excluded directory: {stripped}")
    return resolved


def open_repo(
    repo: str | Path,
    *,
    backend: Literal["mock", "jev"] | SystemOneBackend = "jev",
    extensions: frozenset[str] | None = None,
    include_tests: bool = False,
    max_files: int = 50,
    max_file_bytes: int = 500_000,
) -> RepoCoprocessor:
    """Open a local repository under Ring-0 protection with one call."""
    repo_path = Path(repo).resolve()
    allowed_exts = DEFAULT_EXTENSIONS if extensions is None else extensions

    if isinstance(backend, str):
        resolved_backend: SystemOneBackend = JevHttpBackend() if backend == "jev" else MockSystemOneBackend()
    else:
        resolved_backend = backend

    store = RamStore()
    trace = L1Trace()
    deny_prefixes: list[str] = list(DEFAULT_DENY_PREFIXES)
    catalog: dict[str, int] = {}
    candidates: list[tuple[int, str, Path]] = []
    skipped: dict[str, int] = {key: 0 for key in SKIP_COUNT_KEYS}
    skipped_extensions: dict[str, int] = {}

    for path in sorted(repo_path.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_path)
        if any(part in DEFAULT_SKIP_DIRS for part in rel.parts):
            continue
        rel_posix = rel.as_posix()
        if _is_secret_path(rel_posix):
            deny_prefixes.append(f"repo/{rel_posix}")
            skipped["denied_secret"] += 1
            continue
        # Canonicalize symlinks before admission: a link under an innocent name
        # must not expose a deny-listed secret file or anything outside the repo.
        try:
            authorize_repo_file(repo_path, rel_posix)
        except Ring0Denied:
            deny_prefixes.append(f"repo/{rel_posix}")
            skipped["denied_secret"] += 1
            continue
        suffix = path.suffix.lower()
        if allowed_exts and suffix not in allowed_exts:
            skipped["excluded_extension"] += 1
            ext_key = suffix if suffix else "(none)"
            skipped_extensions[ext_key] = skipped_extensions.get(ext_key, 0) + 1
            continue
        if not include_tests and (
            rel_posix.startswith("tests/") or "/tests/" in rel_posix or path.name.startswith("test_")
        ):
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size == 0:
            skipped["empty"] += 1
            continue
        if size > max_file_bytes:
            skipped["too_large"] += 1
            continue
        catalog[rel_posix] = size
        candidates.append((size, rel_posix, path))

    # Deterministic eager working set: largest source files first (tie-break by path).
    # All remaining admitted files stay in `catalog` and demand-page on first access.
    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = candidates[: max(1, max_files)]

    gate = Ring0Gate(
        Policy(
            allow_actions=ISA_ACTIONS,
            allow_path_prefixes=("repo/",),
            deny_path_prefixes=tuple(dict.fromkeys(deny_prefixes)),
        )
    )
    cap = gate.issue(ISA_ACTIONS, ("repo/",))
    harness = Harness(store, trace, gate, resolved_backend)

    handles_by_path: dict[str, str] = {}
    for _size, rel_posix, disk_path in chosen:
        # Read through the authorized, resolved path.
        try:
            text = authorize_repo_file(repo_path, rel_posix).read_text(encoding="utf-8", errors="ignore")
        except (OSError, Ring0Denied):
            continue
        if not text.strip():
            continue
        art = store.put(f"repo/{rel_posix}", text)
        handles_by_path[rel_posix] = art.id

    return RepoCoprocessor(
        repo_path,
        harness=harness,
        capability=cap,
        handles_by_path=handles_by_path,
        catalog=catalog,
        max_file_bytes=max_file_bytes,
        skipped=skipped,
        skipped_extensions=skipped_extensions,
        extensions=allowed_exts,
    )


def skipped_summary(
    skipped: dict[str, int],
    skipped_extensions: dict[str, int] | None = None,
) -> dict[str, object]:
    """Return non-zero skip counts plus per-extension tallies when present."""
    summary: dict[str, object] = {key: int(skipped.get(key, 0)) for key in SKIP_COUNT_KEYS if skipped.get(key, 0)}
    extensions = {ext: int(count) for ext, count in sorted((skipped_extensions or {}).items()) if count}
    if extensions:
        summary["extensions"] = extensions
    return summary


def extension_admitted(extensions: frozenset[str], suffix: str) -> bool:
    """Empty extension sets admit every suffix, matching `open_repo`."""
    return (not extensions) or suffix.lower() in extensions


def repo_index_warnings(
    *,
    catalog_files: int,
    skipped: dict[str, int],
    skipped_extensions: dict[str, int],
    extensions: frozenset[str],
    max_file_bytes: int,
) -> list[str]:
    """Actionable stderr lines for empty indexes and silently skipped files."""
    warnings: list[str] = []
    summary = skipped_summary(skipped, skipped_extensions)
    txt_skipped = int(skipped_extensions.get(".txt", 0))
    too_large = int(skipped.get("too_large", 0))
    if catalog_files == 0:
        detail = ", ".join(
            f"{key}={value}" if key != "extensions" else f"extensions={value}"
            for key, value in summary.items()
        )
        msg = "warning: 0 files indexed"
        if detail:
            msg += f" ({detail})"
        warnings.append(msg + ".")
    if txt_skipped and not extension_admitted(extensions, ".txt"):
        warnings.append(
            f"warning: skipped {txt_skipped} .txt file(s) because .txt is not in the admitted "
            "extension set; re-run with --ext .txt (include other needed extensions too)."
        )
    if too_large:
        warnings.append(
            f"warning: skipped {too_large} file(s) larger than max_file_bytes={max_file_bytes}; "
            "re-run with --max-file-bytes <bytes>."
        )
    return warnings
