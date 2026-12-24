"""L2 artifact RAM and the append-only L1 trace.

Full artifacts live in `RamStore`. The trace stores compact frozen records and
has no update or delete. A snapshot taken before an append still compares equal
after it: the log is a new tuple, not an in-place edit.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

from semantic_risc.models import ArtifactHandle, StoreError, TraceEntry


def norm_path(path: str) -> str:
    """Collapse `.` and `..` so a path cannot climb out of a prefix."""

    parts: list[str] = []
    for part in path.replace("\\", "/").split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                raise StoreError(f"path escapes the store: {path}")
            parts.pop()
            continue
        parts.append(part)
    if not parts:
        raise StoreError("empty path")
    return "/".join(parts)


class RamStore:
    """Immutable handles. A second `put` of the same path does not overwrite the first."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._handles: dict[str, ArtifactHandle] = {}
        self._bodies: dict[str, str] = {}

    def put(self, path: str, text: str, media_type: str = "text/plain") -> ArtifactHandle:
        normalized = norm_path(path)
        encoded = text.encode("utf-8")
        content_hash = hashlib.sha256(encoded).hexdigest()
        with self._lock:
            identity = hashlib.sha256(f"{normalized}\0{content_hash}\0{len(self._handles)}".encode()).hexdigest()
            handle = ArtifactHandle(
                id=f"art_{identity[:16]}",
                sha256=content_hash,
                path=normalized,
                media_type=media_type,
                nbytes=len(encoded),
                nchars=len(text),
            )
            self._handles[handle.id] = handle
            self._bodies[handle.id] = text
            return handle

    def require(self, handle_id: str) -> ArtifactHandle:
        with self._lock:
            try:
                return self._handles[handle_id]
            except KeyError as exc:
                raise StoreError(f"unknown handle {handle_id}") from exc

    def get(self, handle_id: str) -> str:
        with self._lock:
            self.require(handle_id)
            return self._bodies[handle_id]

    def __len__(self) -> int:
        with self._lock:
            return len(self._handles)


class L1Trace:
    """Append-only log of compact typed records. The prefix of the log never changes."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: tuple[TraceEntry, ...] = ()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __getitem__(self, index: int) -> TraceEntry:
        with self._lock:
            return self._entries[index]

    def snapshot(self) -> tuple[TraceEntry, ...]:
        with self._lock:
            return self._entries

    def append(
        self,
        *,
        op: str,
        summary: str,
        handle_ids: tuple[str, ...] = (),
        band: Any = None,
        provenance: Any = None,
        detail: dict[str, Any] | None = None,
    ) -> TraceEntry:
        with self._lock:
            entry = TraceEntry(
                seq=len(self._entries),
                op=op,
                handle_ids=handle_ids,
                summary=summary,
                band=band,
                provenance=provenance,
                detail=detail or {},
            )
            # Round-trip so a caller who keeps mutating `detail` cannot edit the log.
            stored = TraceEntry.model_validate_json(entry.model_dump_json())
            self._entries = self._entries + (stored,)
            return stored

    def pop(self, *_args: Any, **_kwargs: Any) -> Any:
        raise TypeError("L1Trace is append-only")

    def clear(self) -> None:
        raise TypeError("L1Trace is append-only")

    def __setitem__(self, _index: int, _value: TraceEntry) -> None:
        raise TypeError("L1Trace is append-only")

    def model_dump_json(self) -> str:
        return json.dumps([entry.model_dump(mode="json") for entry in self._entries])
