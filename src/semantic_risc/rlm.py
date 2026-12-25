"""semrisc-RLM: a Ring-0-limited RLM harness (`semantic_risc.rlm`).

`run_rlm_agent` runs an outer reasoning model (e.g. `prime-intellect/intellect-4`,
`openai/gpt-4.1-mini`, `qwen/qwen3.5-9b`) strictly behind the `semantic-RISC`
Ring-0 Semantic MMU.

The outer model has ZERO raw file (`read_file`), regex (`grep`), or shell
(`terminal`) tools, no unbounded file reads, and no disk writes. Workspace
access is limited to Tier-0/Tier-1 syscalls. Every workspace read passes
through `open_repo`, `Ring0Gate`, and content-level
`redact_secrets`.

This harness is distinct from the reusable core library (`isa.py`, `ring0.py`,
`ram.py`) and from the standalone CLI/CI gate (`cli.py`,
`ci_gate.py`). A full-access orchestrator can spawn restricted `semrisc-RLM`
workers and receive only handles, `L<start>-L<end>` citations, verified
`propose_patch` diffs, and receipts.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from semantic_risc.models import Ring0Denied, StoreError, SystemOneError
from semantic_risc.pricing import build_run_pricing_record, extract_usage_cost_usd
from semantic_risc.ram import norm_path
from semantic_risc.ring0 import redact_secrets
from semantic_risc.workspace import (
    DEFAULT_EXTENSIONS,
    RepoCoprocessor,
    _is_secret_path,
    extension_admitted,
    open_repo,
    skipped_summary,
)

# TypeSafe System One responses report token usage only, not prices
# (https://docs.typesafe.ai/api/system-one). Regular Jev list rate:
# https://typesafe.ai/pricing — $0.042 / 1M input tokens, $0 output.
# Rate-based estimate, not a provider invoice.
# OpenRouter outer-model cost prefers response `usage.cost` / `cost_details`.
JEV_INPUT_USD_PER_MTOK = 0.042

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_FREE_RLM_MODEL = "prime-intellect/intellect-4:free"
DEFAULT_PAID_RLM_MODEL = "prime-intellect/intellect-4"


class _FallbackDefault(Enum):
    AUTO_ONLY = "auto_only"


ChatFn = Callable[[str, list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]


class RateLimitError(RuntimeError):
    """Raised when an OpenRouter model endpoint returns HTTP 429."""


STRICT_MMU_SYSTEM_PROMPT = """You are a coding and repository analyst operating strictly behind a Ring-0 Semantic MMU (`semantic-RISC`).
You have NO unbounded file reader, NO shell access, and NO direct disk writes. All workspace access goes through the provided Ring-0 MMU tools:
- Tier-0 ($0, instant): `list_handles`, `find_literal` (exact symbol/identifier search), `read_range` (bounded <=80 lines), `propose_patch` (verified unified diff, zero disk writes).
- Tier-1 (System-One jev-1.16.0): `sem_glob`, `sem_rank`, `sem_slice`, `sem_grep`, `sem_assert` (semantic intent, ranking, concept slicing, assertions).

Workflow:
1. Use `list_handles(pattern=...)` or `find_literal` for known symbol/file names ($0, instant); use `sem_glob` + `sem_rank` when searching by behavior or intent.
2. Batch independent tool calls (e.g. multiple `find_literal`, `read_range`, or `sem_slice` calls) in parallel in the same turn.
3. Use `sem_slice`/`sem_grep` for conceptual evidence extraction on long files, `sem_assert` to quickly verify yes/no hypotheses about a candidate file, and `read_range` (<=80 lines) to inspect exact surrounding lines or follow imported helpers.
4. When the task asks for a fix or code change, call `propose_patch` with exact verbatim `old_text` (verified unique in the file) to emit a clean unified diff without mutating disk.
5. Cite exact repo-relative paths and line ranges (`L<start>-L<end>`) from returned evidence. Never fabricate quotes or line numbers."""


MMU_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_handles",
            "description": "List indexed repository file paths and character counts (metadata only, no file bodies). Optionally filter by substring pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Optional case-insensitive substring to filter repo-relative paths.",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_range",
            "description": "Tier-0 Ring-0-gated explicit line window (max 80 lines per call, $0 model cost, secret-redacted). Use to inspect exact code around a sem_slice/sem_grep hit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Exact repo-relative path from list_handles or sem_glob."},
                    "line_start": {"type": "integer", "minimum": 1, "description": "1-indexed start line (inclusive)."},
                    "line_end": {"type": "integer", "minimum": 1, "description": "1-indexed end line (inclusive, max 80 lines from line_start)."},
                },
                "required": ["path", "line_start", "line_end"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sem_glob",
            "description": (
                "Find files matching a semantic intent via Ring-0 + System One. "
                "Without a prefix, only resident files are scored. A prefix scans up to "
                "40 matching catalog paths. Check the returned candidate scope."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "intent": {"type": "string", "description": "Semantic file search query."},
                    "path_prefix": {
                        "type": "string",
                        "description": "Optional repo-relative directory prefix (e.g. 'agent/' or 'src/').",
                    },
                },
                "required": ["intent"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sem_rank",
            "description": "Rank files against a criterion (pairwise Copeland tournament by default).",
            "parameters": {
                "type": "object",
                "properties": {
                    "criterion": {"type": "string", "description": "Ranking criterion."},
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional subset of repo-relative paths to rank (defaults to all indexed files).",
                    },
                    "mode": {"type": "string", "enum": ["pairwise", "score"], "default": "pairwise"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                },
                "required": ["criterion"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sem_slice",
            "description": "Extract chunked verbatim, line-numbered evidence spans from a single file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repo-relative path to the file."},
                    "query": {"type": "string", "description": "What evidence to extract."},
                    "max_spans": {"type": "integer", "minimum": 1, "maximum": 15, "default": 8},
                },
                "required": ["path", "query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sem_grep",
            "description": "Find verbatim sentences matching a semantic query in a single file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repo-relative path to the file."},
                    "query": {"type": "string", "description": "Semantic match query."},
                    "max_matches": {"type": "integer", "minimum": 1, "maximum": 15, "default": 8},
                },
                "required": ["path", "query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_literal",
            "description": "Tier-0 Ring-0 exact case-sensitive substring search across admitted non-secret files ($0, instant, secret-redacted, max 25 line hits). Use for known symbol/function/config names before read_range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Exact literal identifier or substring to find."},
                    "path_prefix": {
                        "type": "string",
                        "description": "Optional repo-relative path or directory prefix (e.g. 'agent/' or 'run_agent.py').",
                    },
                    "case_insensitive": {"type": "boolean", "default": False},
                    "max_hits": {"type": "integer", "minimum": 1, "maximum": 25, "default": 20},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_patch",
            "description": "Tier-0 zero-mutation Ring-0 patch proposal. Verifies old_text occurs uniquely in an admitted non-secret file, checks new_text introduces no hardcoded secrets, and records a clean unified diff without writing to disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Exact repo-relative path to the admitted file."},
                    "old_text": {"type": "string", "description": "Exact verbatim substring to replace (must occur uniquely once)."},
                    "new_text": {"type": "string", "description": "Replacement text (must differ from old_text and contain no secrets)."},
                    "rationale": {"type": "string", "description": "Concise reason for the proposed patch."},
                },
                "required": ["path", "old_text", "new_text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sem_assert",
            "description": "Verify one or more propositions against a single file with calibrated probabilities.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repo-relative path to the file."},
                    "propositions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 8,
                    },
                },
                "required": ["path", "propositions"],
                "additionalProperties": False,
            },
        },
    },
]


@dataclass
class ProposedPatch:
    """A Ring-0-verified, zero-mutation unified diff proposal."""

    path: str
    rationale: str
    line_start: int
    line_end: int
    unified_diff: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "rationale": self.rationale,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "unified_diff": self.unified_diff,
        }


@dataclass
class RlmAgentReport:
    """Structured telemetry and final grounded answer from a strict-RISC RLM run."""

    task: str
    repo: str
    answer: str
    model_requested: str
    model_used: str
    fallback_reason: str | None
    backend: str
    turns: int
    tool_calls: int
    ring0_denials: int
    outer_prompt_tokens: int
    outer_completion_tokens: int
    mmu_calls: int
    wall_ms: int
    outer_cached_tokens: int = 0
    outer_reasoning_tokens: int = 0
    outer_cost_usd: float = 0.0
    jev_input_tokens: int = 0
    jev_billed_input_tokens: int = 0
    jev_output_tokens: int = 0
    jev_resolved_models: list[str] = field(default_factory=list)
    catalog_files: int = 0
    loaded_files: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    skipped_extensions: dict[str, int] = field(default_factory=dict)
    extensions: frozenset[str] = field(default_factory=lambda: DEFAULT_EXTENSIONS)
    max_file_bytes: int = 500_000
    trace_jsonl: str | None = None
    trace_events: list[dict[str, Any]] = field(default_factory=list)
    proposed_patches: list[ProposedPatch] = field(default_factory=list)
    outer_attempts: list[dict[str, Any]] = field(default_factory=list)
    pricing: dict[str, Any] = field(default_factory=dict)

    def jev_billed_input_tokens_kind(self) -> str:
        """Mock token counts are simulated workload, not TypeSafe-billed tokens."""
        return "simulated" if self.backend == "mock" else "actual"

    def jev_cost_eligible_billed_input_tokens(self) -> int:
        if self.backend == "mock":
            return 0
        return max(0, int(self.jev_billed_input_tokens))

    def jev_cost_usd(self) -> float:
        return estimate_jev_cost_usd(self.jev_cost_eligible_billed_input_tokens())

    def to_dict(self) -> dict[str, Any]:
        jev_cost = self.jev_cost_usd()
        return {
            "task": self.task,
            "repo": self.repo,
            "answer": self.answer,
            "model_requested": self.model_requested,
            "model_used": self.model_used,
            "fallback_reason": self.fallback_reason,
            "backend": self.backend,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "ring0_denials": self.ring0_denials,
            "outer_requests_attempted": len(self.outer_attempts),
            "outer_responses_received": sum(a["outcome"] == "response" for a in self.outer_attempts),
            "outer_attempts": [dict(a) for a in self.outer_attempts],
            "outer_prompt_tokens": self.outer_prompt_tokens,
            "outer_cached_tokens": self.outer_cached_tokens,
            "outer_completion_tokens": self.outer_completion_tokens,
            "outer_reasoning_tokens": self.outer_reasoning_tokens,
            "outer_cost_usd": round(self.outer_cost_usd, 8),
            "jev_cost_usd": jev_cost,
            "jev_cost_usd_per_mtok": JEV_INPUT_USD_PER_MTOK,
            "total_cost_usd": round(self.outer_cost_usd + jev_cost, 8),
            "mmu_calls": self.mmu_calls,
            "jev_input_tokens": self.jev_input_tokens,
            "jev_billed_input_tokens": self.jev_billed_input_tokens,
            "jev_billed_input_tokens_kind": self.jev_billed_input_tokens_kind(),
            "jev_cost_eligible_billed_input_tokens": self.jev_cost_eligible_billed_input_tokens(),
            "jev_output_tokens": self.jev_output_tokens,
            "jev_resolved_models": list(self.jev_resolved_models),
            "wall_ms": self.wall_ms,
            "trace_jsonl": self.trace_jsonl,
            "trace_events": list(self.trace_events),
            "proposed_patches": [p.to_dict() for p in self.proposed_patches],
            "pricing": dict(self.pricing),
            **{key: self.pricing[key] for key in self.pricing},
        }


def estimate_jev_cost_usd(
    billed_input_tokens: int,
    *,
    usd_per_mtok: float = JEV_INPUT_USD_PER_MTOK,
) -> float:
    """Estimate Jev spend from billed input tokens at the permanent list price."""
    return round((max(0, int(billed_input_tokens)) / 1_000_000.0) * float(usd_per_mtok), 8)


def _extract_usage_metrics(usage: dict[str, Any]) -> tuple[int, int, int, int, float]:
    """Extract (prompt, cached, completion, reasoning, cost_usd) from OpenRouter usage."""
    prompt = int(usage.get("prompt_tokens") or 0)
    comp = int(usage.get("completion_tokens") or 0)
    pt_details = usage.get("prompt_tokens_details") or {}
    ct_details = usage.get("completion_tokens_details") or {}
    cached = int(pt_details.get("cached_tokens") or 0)
    reasoning = int(ct_details.get("reasoning_tokens") or 0)
    extracted = extract_usage_cost_usd(usage)
    cost_usd = float(extracted) if extracted is not None else 0.0
    return prompt, cached, comp, reasoning, cost_usd


def _append_trace_record(path: Path | None, record: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _line_range(text: str, start: int, end: int) -> tuple[int, int]:
    s = max(0, min(start, len(text)))
    e = max(s, min(end, len(text)))
    ls = text.count("\n", 0, s) + 1
    le = text.count("\n", 0, max(s, e - 1)) + 1 if e > s else ls
    return ls, le


def split_posix_lines(text: str, *, keepends: bool = False) -> list[str]:
    """Split on ``\\r\\n``, ``\\n``, or ``\\r`` only.

    Unlike ``str.splitlines()``, this does not treat ``\\f``, ``\\v``,
    ``\\x1c``-``\\x1e``, ``\\x85``, ``\\u2028``, or ``\\u2029`` as line breaks,
    so line numbers match POSIX ``wc -l`` / standard editors on PDF text.
    """
    if text == "":
        return []
    lines: list[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\r":
            end = i + 2 if i + 1 < n and text[i + 1] == "\n" else i + 1
            lines.append(text[start:end] if keepends else text[start:i])
            start = end
            i = end
            continue
        if ch == "\n":
            lines.append(text[start : i + 1] if keepends else text[start:i])
            start = i + 1
            i += 1
            continue
        i += 1
    if start < n:
        lines.append(text[start:])
    return lines


def _make_openrouter_chat_fn(
    *,
    timeout_s: float = 120.0,
    top_p: float | None = 0.95,
    max_tokens: int | None = 16384,
    max_retries: int = 3,
) -> ChatFn:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set in the environment.")

    def _call(
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
        }
        # Mistral-5 reasoning models reject explicit top_p != 1.0 ("controlled by reasoning_effort").
        if top_p is not None and not model.startswith("mistralai/mistral-5"):
            payload["top_p"] = top_p
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/CameronBeebe/semantic-ring-0",
            "X-Title": "semantic-RISC Ring-0 MMU Agent",
        }
        body_bytes = json.dumps(payload).encode("utf-8")
        last_exc: Exception | None = None
        for attempt in range(max(1, max_retries + 1)):
            req = urllib.request.Request(
                OPENROUTER_CHAT_URL,
                data=body_bytes,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw_body = resp.read().decode("utf-8", errors="replace")
                break
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                if exc.code == 429:
                    # Free endpoints fail fast so callers can switch cleanly; paid endpoints retry with backoff.
                    if model.endswith(":free") or attempt >= max_retries:
                        raise RateLimitError(f"OpenRouter HTTP 429 on {model}: {err_body[:240]}") from exc
                    last_exc = exc
                elif exc.code in (500, 502, 503, 504) and attempt < max_retries:
                    last_exc = exc
                else:
                    raise RuntimeError(f"OpenRouter HTTP {exc.code} on {model}: {err_body[:300]}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt >= max_retries:
                    raise RuntimeError(f"OpenRouter transport error on {model}: {exc}") from exc
                last_exc = exc
            time.sleep(min(8.0, 1.0 * (2**attempt)))
        else:  # pragma: no cover
            raise RuntimeError(f"OpenRouter failed after retries on {model}: {last_exc}")

        data = json.loads(raw_body)
        if not isinstance(data, dict):
            raise TypeError(f"Unexpected OpenRouter response shape from {model}")
        return data

    return _call


def _check_path_ring0(ctx: RepoCoprocessor, raw_path: str) -> str:
    """Validate and normalize a repo-relative path against Ring-0 BEFORE lookup."""
    cleaned = raw_path.strip()
    if cleaned.startswith("repo/"):
        candidate = cleaned
    else:
        candidate = f"repo/{cleaned.lstrip('/')}"
    try:
        normalized = norm_path(candidate)
    except StoreError as exc:
        raise Ring0Denied(f"path escapes Ring-0 workspace: {raw_path}") from exc
    rel = normalized.removeprefix("repo/")
    if _is_secret_path(rel):
        raise Ring0Denied(f"Ring-0 denies secret path: {rel}")
    # Also enforce policy deny_path_prefixes directly on the gate.
    ctx.harness.gate.check(ctx.capability, "sem_slice", normalized)
    return rel


MAX_READ_RANGE_LINES = 80
MAX_LIST_HANDLES = 80
MAX_GLOB_SUBSET = 40


def _suggest_paths(ctx: RepoCoprocessor, missing_rel: str, limit: int = 5) -> list[str]:
    """Return close non-secret admitted paths matching the basename or tokens."""
    base = Path(missing_rel).name.lower()
    stem = Path(missing_rel).stem.lower()
    all_paths = ctx.all_paths
    exact_name = [p for p in all_paths if Path(p).name.lower() == base]
    if exact_name:
        return exact_name[:limit]
    contains = [p for p in all_paths if stem and stem in p.lower()]
    return contains[:limit]


def _resolve_admitted_path(ctx: RepoCoprocessor, raw_path: str) -> str:
    rel = _check_path_ring0(ctx, raw_path)
    if rel not in ctx.catalog and rel not in ctx.handles_by_path:
        suggestions = _suggest_paths(ctx, rel)
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else " Call list_handles to see indexed paths."
        raise KeyError(f"path not in repository catalog: {rel}.{hint}")
    ctx.ensure_loaded(rel)
    return rel


def _dispatch_mmu_tool(
    ctx: RepoCoprocessor,
    name: str,
    args: dict[str, Any],
    proposed_patches: list[ProposedPatch] | None = None,
    *,
    include_tests: bool = False,
) -> tuple[dict[str, Any], bool, int]:
    """Execute one strict Semantic MMU tool call.

    Returns ``(result_payload, was_ring0_denied, mmu_calls_delta)``.
    """
    if name == "list_handles":
        pattern = str(args.get("pattern") or "").strip().lower()
        matched = [
            {"path": p, "nbytes": size}
            for p, size in sorted(ctx.catalog.items())
            if not pattern or pattern in p.lower()
        ]
        result: dict[str, Any] = {
            "files": matched[:MAX_LIST_HANDLES],
            "matching_files": len(matched),
            "total_repo_files": len(ctx.catalog),
            "catalog_files": ctx.catalog_files,
            "loaded_files": ctx.loaded_files,
            "truncated": len(matched) > MAX_LIST_HANDLES,
            "pattern": pattern or None,
        }
        skipped = skipped_summary(ctx.skipped, ctx.skipped_extensions)
        if skipped or ctx.catalog_files == 0:
            result["skipped"] = skipped
        if ctx.catalog_files == 0:
            txt_skipped = int(ctx.skipped_extensions.get(".txt", 0))
            if txt_skipped and not extension_admitted(ctx.extensions, ".txt"):
                result["hint"] = (
                    f"0 files indexed. {txt_skipped} .txt file(s) were skipped because .txt is "
                    "not in the admitted extension set. Re-open with extensions including .txt "
                    "(CLI: --ext .txt)."
                )
            else:
                result["hint"] = (
                    "0 files indexed. Check skipped counts; admit needed extensions or raise "
                    "max_file_bytes if files were excluded."
                )
        if not include_tests and not matched and "test" in pattern:
            result["note"] = (
                "Test files are intentionally excluded from this index (include_tests=False). "
                "Do not search for tests; finish once you have verified the source file(s)."
            )
        return result, False, 0

    if name == "find_literal":
        query = str(args.get("query") or "")
        if not query.strip():
            raise ValueError("find_literal requires a non-empty query")
        path_prefix = str(args.get("path_prefix") or "").strip().lstrip("/")
        if path_prefix and _is_secret_path(path_prefix):
            raise Ring0Denied(f"Ring-0 denies secret path prefix: {path_prefix}")
        case_insensitive = bool(args.get("case_insensitive", False))
        max_hits = max(1, min(25, int(args.get("max_hits", 20))))
        needle = query.lower() if case_insensitive else query
        hits: list[dict[str, Any]] = []
        files_scanned = 0
        for rel in ctx.all_paths:
            if path_prefix and not rel.startswith(path_prefix):
                continue
            if _is_secret_path(rel):
                continue
            # Same canonicalization/authorization as indexing and demand-paging.
            try:
                handle_id = ctx.ensure_loaded(rel)
                text = ctx.harness.store.get(handle_id)
            except (Ring0Denied, KeyError, OSError):
                continue
            files_scanned += 1
            haystack = text.lower() if case_insensitive else text
            if needle not in haystack:
                continue
            for line_no, raw_line in enumerate(split_posix_lines(text), start=1):
                cmp_line = raw_line.lower() if case_insensitive else raw_line
                if needle in cmp_line:
                    safe_line, _ = redact_secrets(raw_line)
                    hits.append(
                        {
                            "path": rel,
                            "line": line_no,
                            "text": safe_line[:160],
                        }
                    )
                    if len(hits) >= max_hits:
                        break
            if len(hits) >= max_hits:
                break
        return (
            {
                "query": query,
                "path_prefix": path_prefix or None,
                "files_scanned": files_scanned,
                "hits": hits,
                "truncated": len(hits) >= max_hits,
            },
            False,
            0,
        )

    if name == "propose_patch":
        rel = _resolve_admitted_path(ctx, str(args["path"]))
        old_text = str(args["old_text"])
        new_text = str(args["new_text"])
        rationale = str(args.get("rationale") or "").strip()
        if not old_text:
            raise ValueError("propose_patch requires non-empty old_text")
        if old_text == new_text:
            raise ValueError("propose_patch new_text must differ from old_text")
        # Ring-0 blocks proposing patches that introduce hardcoded secrets.
        _, secret_count = redact_secrets(new_text)
        if secret_count > 0:
            raise Ring0Denied(
                f"Ring-0 denied propose_patch for {rel}: replacement introduces {secret_count} hardcoded secret(s)"
            )
        handle_id = ctx.handles_by_path[rel]
        full_text = ctx.harness.store.get(handle_id)
        occurrences = full_text.count(old_text)
        if occurrences == 0:
            raise ValueError(f"old_text not found verbatim in {rel}; call read_range first to get exact lines")
        if occurrences > 1:
            raise ValueError(
                f"old_text matches {occurrences} places in {rel}; include more surrounding lines to make it unique"
            )
        idx = full_text.index(old_text)
        ls, le = _line_range(full_text, idx, idx + len(old_text))
        updated_text = full_text[:idx] + new_text + full_text[idx + len(old_text) :]
        diff_lines = list(
            difflib.unified_diff(
                full_text.splitlines(keepends=True),
                updated_text.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=3,
            )
        )
        unified = "".join(diff_lines)
        # Same Ring-0 content redaction as read_range/find_literal: diff context lines
        # can include secrets that sit next to the edited lines. Only the returned
        # proposal text is redacted; matching above used the raw file and nothing is
        # written to disk.
        safe_unified, diff_redactions = redact_secrets(unified)
        safe_rationale, rationale_redactions = redact_secrets(rationale)
        redacted_count = diff_redactions + rationale_redactions
        proposal = ProposedPatch(
            path=rel,
            rationale=safe_rationale,
            line_start=ls,
            line_end=le,
            unified_diff=safe_unified,
        )
        if proposed_patches is not None:
            proposed_patches.append(proposal)
        payload: dict[str, Any] = {
            "status": "proposed",
            "disk_modified": False,
            "path": rel,
            "line_start": ls,
            "line_end": le,
            "unified_diff": safe_unified,
            "secrets_redacted": redacted_count,
        }
        if redacted_count:
            payload["redacted"] = True
            payload["note"] = (
                f"Ring-0 redacted {redacted_count} secret(s) in this proposal; "
                "the displayed diff is sanitized and must not be applied verbatim. Disk untouched."
            )
        return (
            payload,
            False,
            0,
        )

    if name == "read_range":
        rel = _resolve_admitted_path(ctx, str(args["path"]))
        line_start = max(1, int(args["line_start"]))
        requested_line_end = max(line_start, int(args["line_end"]))
        line_end = requested_line_end
        max_clamped = False
        if line_end - line_start + 1 > MAX_READ_RANGE_LINES:
            line_end = line_start + MAX_READ_RANGE_LINES - 1
            max_clamped = True
        handle_id = ctx.handles_by_path[rel]
        full_text = ctx.harness.store.get(handle_id)
        lines = split_posix_lines(full_text, keepends=True)
        total_lines = len(lines)
        if total_lines == 0 or line_start > total_lines:
            payload = {
                "path": rel,
                "line_start": line_start,
                "line_end": line_start,
                "total_lines": total_lines,
                "text": "",
                "clamped": True,
                "requested_line_end": requested_line_end,
            }
            if max_clamped:
                payload["note"] = (
                    f"Requested range exceeded MAX_READ_RANGE_LINES={MAX_READ_RANGE_LINES}; "
                    "call read_range again for the remainder."
                )
            return payload, False, 0
        clamped_end = min(line_end, total_lines)
        clamped = clamped_end != requested_line_end
        char_start = sum(len(ln) for ln in lines[: line_start - 1])
        char_end = char_start + sum(len(ln) for ln in lines[line_start - 1 : clamped_end])
        # Route through Tier-0 explicit-range sem_slice so Ring-0 capability + L1Trace record it.
        sliced = ctx.harness.sem_slice(ctx.capability, handle_id, start=char_start, end=char_end)
        raw_snippet = sliced.pieces[0].text if sliced.pieces else ""
        safe_snippet, redacted_count = redact_secrets(raw_snippet)
        numbered = "\n".join(
            f"{ln_no}| {ln}"
            for ln_no, ln in enumerate(split_posix_lines(safe_snippet), start=line_start)
        )
        payload = {
            "path": rel,
            "line_start": line_start,
            "line_end": clamped_end,
            "total_lines": total_lines,
            "secrets_redacted": redacted_count,
            "text": numbered,
            "clamped": clamped,
        }
        if clamped:
            payload["requested_line_end"] = requested_line_end
        if max_clamped:
            payload["note"] = (
                f"Truncated to {MAX_READ_RANGE_LINES} lines (MAX_READ_RANGE_LINES); "
                f"requested line_end={requested_line_end}. Call read_range again for the remainder."
            )
        return (
            payload,
            False,
            0,
        )

    if name == "sem_glob":
        intent = str(args["intent"])
        path_prefix = str(args.get("path_prefix") or "").strip().lstrip("/")
        subset: list[str] | None = None
        matched = len(ctx.catalog)
        if path_prefix:
            matching = [p for p in ctx.all_paths if p.startswith(path_prefix)]
            matched = len(matching)
            subset = matching[:MAX_GLOB_SUBSET]
        scope = {
            "selection": "prefix_window" if path_prefix else "resident",
            "catalog_files": len(ctx.catalog),
            "matched_files": matched,
        }
        if subset == []:
            scope.update(scored_files=0, truncated=False)
            return (
                {
                    "intent": intent,
                    "path_prefix": path_prefix,
                    "hits": [],
                    "review": [],
                    "candidate_scope": scope,
                },
                False,
                0,
            )
        res = ctx.glob(intent, paths=subset, excerpt_strategy="structural")
        scope.update(scored_files=res.question_count, truncated=res.question_count < matched)
        return (
            {
                "intent": intent,
                "path_prefix": path_prefix or None,
                "candidate_scope": scope,
                "hits": [{"path": h.path.removeprefix("repo/"), "p": round(h.probability, 4)} for h in res.hits],
                "review": [{"path": h.path.removeprefix("repo/"), "p": round(h.probability, 4)} for h in res.review],
            },
            False,
            1,
        )

    if name == "sem_rank":
        criterion = str(args["criterion"])
        mode = args.get("mode", "pairwise")
        if mode not in ("pairwise", "score"):
            mode = "pairwise"
        top_k = max(1, min(20, int(args.get("top_k", 5))))
        raw_paths = args.get("paths")
        checked_paths: list[str] | None = None
        if raw_paths is not None:
            checked_paths = []
            for p in raw_paths:
                checked_paths.append(_resolve_admitted_path(ctx, str(p)))
        res = ctx.rank(criterion, paths=checked_paths, mode=mode, excerpt_strategy="structural")
        return (
            {
                "criterion": criterion,
                "mode": mode,
                "ranked": [
                    {"path": item.path.removeprefix("repo/"), "score": round(item.score, 4)}
                    for item in res.ranked[:top_k]
                ],
            },
            False,
            1,
        )

    if name == "sem_slice":
        rel = _resolve_admitted_path(ctx, str(args["path"]))
        query = str(args["query"])
        max_spans = max(1, min(15, int(args.get("max_spans", 8))))
        res = ctx.slice(rel, query)
        full_text = ctx.harness.store.get(ctx.handles_by_path[rel])
        kept = list(res.pieces) or list(res.review)
        kept.sort(key=lambda p: p.probability or 0.0, reverse=True)
        spans = []
        for piece in kept[:max_spans]:
            ls, le = _line_range(full_text, piece.start, piece.end)
            safe_text, _ = redact_secrets(piece.text)
            spans.append(
                {
                    "line_start": ls,
                    "line_end": le,
                    "start": piece.start,
                    "end": piece.end,
                    "p": round(piece.probability or 0.0, 4),
                    "text": safe_text,
                }
            )
        return (
            {"path": rel, "query": query, "spans": spans},
            False,
            1,
        )

    if name == "sem_grep":
        rel = _resolve_admitted_path(ctx, str(args["path"]))
        query = str(args["query"])
        max_matches = max(1, min(15, int(args.get("max_matches", 8))))
        res = ctx.grep(rel, query)
        full_text = ctx.harness.store.get(ctx.handles_by_path[rel])
        items = list(res.hits) or list(res.review)
        items.sort(key=lambda m: m.probability, reverse=True)
        matches = []
        for m in items[:max_matches]:
            ls, le = _line_range(full_text, m.start, m.end)
            safe_text, _ = redact_secrets(m.text)
            matches.append(
                {
                    "line_start": ls,
                    "line_end": le,
                    "start": m.start,
                    "end": m.end,
                    "p": round(m.probability, 4),
                    "text": safe_text,
                }
            )
        return (
            {"path": rel, "query": query, "matches": matches},
            False,
            1,
        )

    if name == "sem_assert":
        rel = _resolve_admitted_path(ctx, str(args["path"]))
        propositions = [str(p) for p in args["propositions"]]
        res = ctx.assert_(rel, propositions)
        return (
            {
                "path": rel,
                "assertions": [
                    {"proposition": a.proposition, "p": round(a.probability, 4), "band": a.band.value}
                    for a in res.assertions
                ],
            },
            False,
            1,
        )

    raise Ring0Denied(f"unknown tool outside Semantic MMU ISA: {name}")


def run_rlm_agent(
    repo: str | Path,
    task: str,
    *,
    model: str = "auto",
    fallback_model: str | None | _FallbackDefault = _FallbackDefault.AUTO_ONLY,
    backend: Literal["mock", "jev"] = "jev",
    extensions: frozenset[str] | None = None,
    include_tests: bool = False,
    max_files: int = 30,
    max_file_bytes: int = 500_000,
    max_turns: int = 8,
    timeout_s: float = 120.0,
    trace_jsonl: str | Path | None = None,
    system_prompt: str | None = None,
    synthesis_prompt: str | None = None,
    allow_propose_patch: bool = True,
    chat_fn: ChatFn | None = None,
) -> RlmAgentReport:
    """Run a strict Ring-0 Semantic MMU RLM agent against a local repository.

    When ``model == "auto"``, probes ``prime-intellect/intellect-4:free`` first
    and can fall back on HTTP 429 during the tool loop. Auto defaults to the
    paid fallback; explicitly named free models do not unless one is supplied.
    Passing None disables fallback. A final synthesis is separate from max_turns.
    If ``trace_jsonl`` is provided, writes exact per-turn model-request payloads,
    raw responses, usage/cost records, and tool outputs as JSONL.
    """
    t0 = time.monotonic()
    repo_path = Path(repo).resolve()
    trace_path = Path(trace_jsonl).resolve() if trace_jsonl is not None else None
    if trace_path is not None and trace_path.exists():
        trace_path.unlink()
    caller = chat_fn if chat_fn is not None else _make_openrouter_chat_fn(timeout_s=timeout_s)

    requested_model = model
    active_model = DEFAULT_FREE_RLM_MODEL if model == "auto" else model
    if not active_model.endswith(":free"):
        effective_fallback = None
    elif fallback_model is _FallbackDefault.AUTO_ONLY:
        effective_fallback = DEFAULT_PAID_RLM_MODEL if model == "auto" else None
    else:
        effective_fallback = fallback_model

    fallback_reason: str | None = None
    active_sys_prompt = system_prompt if system_prompt is not None else STRICT_MMU_SYSTEM_PROMPT
    active_tools = (
        MMU_TOOLS
        if allow_propose_patch
        else [t for t in MMU_TOOLS if (t.get("function") or {}).get("name") != "propose_patch"]
    )
    default_synth = (
        "STOP — turn limit reached and NO tools are available anymore. "
        "Do NOT say 'Let me check' or plan another tool call. "
        "Output your complete final grounded answer now using only the evidence already collected."
    )
    active_synth_prompt = synthesis_prompt if synthesis_prompt is not None else default_synth
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": active_sys_prompt},
        {"role": "user", "content": f"Repository: {repo_path.name}\nTask: {task}"},
    ]

    turns = 0
    tool_calls_total = 0
    ring0_denials = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    outer_cost_usd = 0.0
    mmu_calls = 0
    trace_events: list[dict[str, Any]] = []
    proposed_patches: list[ProposedPatch] = []
    final_answer = ""
    jev_input_tokens = 0
    jev_billed_input_tokens = 0
    jev_output_tokens = 0
    jev_resolved_models: list[str] = []
    catalog_files = 0
    loaded_files = 0
    skipped: dict[str, int] = {}
    skipped_extensions: dict[str, int] = {}
    admitted_extensions = DEFAULT_EXTENSIONS if extensions is None else extensions
    admitted_max_file_bytes = max_file_bytes
    outer_attempts: list[dict[str, Any]] = []

    def request(phase: str, tools: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens, outer_cost_usd
        attempt: dict[str, Any] = {
            "turn": turns if phase == "loop" else None,
            "phase": phase,
            "requested_model": active_model,
            "response_model": None,
            "response_provider": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "reported_cost": None,
        }
        try:
            resp = caller(active_model, messages, tools)
        except RateLimitError:
            outer_attempts.append({**attempt, "outcome": "rate_limited", "http_status": 429})
            raise
        usage = resp.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        for name in ("prompt_tokens", "completion_tokens"):
            value = usage.get(name)
            if type(value) is int and value >= 0:
                attempt[name] = value
        cost = usage.get("cost")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool) and 0 <= cost < math.inf:
            attempt["reported_cost"] = cost
        for field_name in ("model", "provider"):
            value = resp.get(field_name)
            if isinstance(value, str):
                attempt[f"response_{field_name}"] = value
        pt, ct_cached, ct, rt, turn_cost = _extract_usage_metrics(usage)
        prompt_tokens += pt
        cached_tokens += ct_cached
        completion_tokens += ct
        reasoning_tokens += rt
        outer_cost_usd += turn_cost
        outer_attempts.append({**attempt, "outcome": "response", "http_status": None})
        return resp

    with open_repo(
        repo_path,
        backend=backend,
        extensions=extensions,
        include_tests=include_tests,
        max_files=max_files,
        max_file_bytes=max_file_bytes,
    ) as ctx:
        for _ in range(max(1, max_turns)):
            turns += 1
            turn_t0 = time.monotonic()
            request_snapshot = deepcopy(messages) if trace_path is not None else None
            try:
                resp = request("loop", active_tools)
            except RateLimitError:
                if effective_fallback and active_model != effective_fallback:
                    fallback_reason = f"HTTP 429 on {active_model}"
                    active_model = effective_fallback
                    resp = request("loop", active_tools)
                else:
                    raise

            usage = resp.get("usage") or {}

            choices = resp.get("choices") or []
            if not choices:
                _append_trace_record(
                    trace_path,
                    {
                        "turn": turns,
                        "model_requested": active_model,
                        "model_resolved": resp.get("model"),
                        "request_messages": request_snapshot,
                        "response_message": None,
                        "usage": usage,
                        "tool_results": [],
                        "wall_ms": int((time.monotonic() - turn_t0) * 1000),
                    },
                )
                break
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []

            assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_entry["tool_calls"] = tool_calls
            messages.append(assistant_entry)

            turn_tool_results: list[dict[str, Any]] = []
            finish_reason = choices[0].get("finish_reason")
            if not tool_calls:
                _append_trace_record(
                    trace_path,
                    {
                        "turn": turns,
                        "model_requested": active_model,
                        "model_resolved": resp.get("model"),
                        "finish_reason": finish_reason,
                        "request_messages": request_snapshot,
                        "response_message": msg,
                        "usage": usage,
                        "tool_results": [],
                        "wall_ms": int((time.monotonic() - turn_t0) * 1000),
                    },
                )
                if finish_reason == "length" and not str(content).strip() and turns < max(1, max_turns):
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response reached the output token limit before producing a "
                                "tool call or final answer. Please continue concisely."
                            ),
                        }
                    )
                    continue
                final_answer = str(content).strip()
                break

            parsed_calls: list[tuple[str, str, dict[str, Any]]] = []
            for tc in tool_calls:
                tool_calls_total += 1
                tc_id = str(tc.get("id") or f"call_{tool_calls_total}")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except (json.JSONDecodeError, TypeError):
                    parsed_args = {}
                parsed_calls.append((tc_id, fn_name, parsed_args))

            def _exec_one(
                item: tuple[str, str, dict[str, Any]],
            ) -> tuple[str, str, dict[str, Any], dict[str, Any], bool, int]:
                tc_id_i, fn_name_i, parsed_args_i = item
                try:
                    payload_i, denied_i, calls_i = _dispatch_mmu_tool(
                        ctx,
                        fn_name_i,
                        parsed_args_i,
                        proposed_patches=proposed_patches,
                        include_tests=include_tests,
                    )
                except (Ring0Denied, KeyError, StoreError, SystemOneError, ValueError) as exc:
                    denied_i = isinstance(exc, Ring0Denied)
                    payload_i = {
                        "error": "Ring0Denied" if denied_i else type(exc).__name__,
                        "detail": str(exc),
                    }
                    calls_i = 0
                return tc_id_i, fn_name_i, parsed_args_i, payload_i, denied_i, calls_i

            has_patch_call = any(fn_n == "propose_patch" for _id, fn_n, _a in parsed_calls)
            if len(parsed_calls) > 1 and not has_patch_call:
                with ThreadPoolExecutor(max_workers=min(4, len(parsed_calls))) as pool:
                    executed = list(pool.map(_exec_one, parsed_calls))
            else:
                executed = [_exec_one(item) for item in parsed_calls]

            for tc_id, fn_name, parsed_args, payload, denied, calls_d in executed:
                if denied:
                    ring0_denials += 1
                mmu_calls += calls_d
                trace_events.append(
                    {
                        "turn": turns,
                        "tool": fn_name,
                        "args": parsed_args,
                        "denied": denied,
                        **({"candidate_scope": payload["candidate_scope"]}
                           if "candidate_scope" in payload else {}),
                    }
                )
                turn_tool_results.append(
                    {
                        "tool_call_id": tc_id,
                        "tool": fn_name,
                        "args": parsed_args,
                        "denied": denied,
                        "output": payload,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": json.dumps(payload),
                    }
                )

            _append_trace_record(
                trace_path,
                {
                    "turn": turns,
                    "model_requested": active_model,
                    "model_resolved": resp.get("model"),
                    "finish_reason": choices[0].get("finish_reason"),
                    "request_messages": request_snapshot,
                    "response_message": msg,
                    "usage": usage,
                    "tool_results": turn_tool_results,
                    "wall_ms": int((time.monotonic() - turn_t0) * 1000),
                },
            )
        else:
            # Final turn limit reached without a plain assistant message — ask once for synthesis.
            turn_t0 = time.monotonic()
            messages.append({"role": "user", "content": active_synth_prompt})
            request_snapshot = deepcopy(messages) if trace_path is not None else None
            resp = request("synthesis", [])
            usage = resp.get("usage") or {}
            choices = resp.get("choices") or []
            msg = (choices[0].get("message") or {}) if choices else {}
            if choices:
                final_answer = str(msg.get("content") or "").strip()
            _append_trace_record(
                trace_path,
                {
                    "turn": turns + 1,
                    "synthesis_turn": True,
                    "model_requested": active_model,
                    "model_resolved": resp.get("model"),
                    "finish_reason": choices[0].get("finish_reason") if choices else None,
                    "request_messages": request_snapshot,
                    "response_message": msg,
                    "usage": usage,
                    "tool_results": [],
                    "wall_ms": int((time.monotonic() - turn_t0) * 1000),
                },
            )

        # Read exact System-One token provenance directly from Evaluator.
        ev = ctx.harness.evaluator
        jev_input_tokens = int(ev.total_input_tokens)
        jev_billed_input_tokens = int(ev.billed_input_tokens)
        jev_output_tokens = int(ev.total_output_tokens)
        jev_resolved_models = list(ev.resolved_models)
        catalog_files = ctx.catalog_files
        loaded_files = ctx.loaded_files
        skipped = dict(ctx.skipped)
        skipped_extensions = dict(ctx.skipped_extensions)
        admitted_extensions = ctx.extensions
        admitted_max_file_bytes = ctx.max_file_bytes

    wall_ms = int((time.monotonic() - t0) * 1000)
    return RlmAgentReport(
        task=task,
        repo=str(repo_path),
        answer=final_answer,
        model_requested=requested_model,
        model_used=active_model,
        fallback_reason=fallback_reason,
        backend=backend,
        turns=turns,
        tool_calls=tool_calls_total,
        ring0_denials=ring0_denials,
        outer_prompt_tokens=prompt_tokens,
        outer_cached_tokens=cached_tokens,
        outer_completion_tokens=completion_tokens,
        outer_reasoning_tokens=reasoning_tokens,
        outer_cost_usd=outer_cost_usd,
        mmu_calls=mmu_calls,
        jev_input_tokens=jev_input_tokens,
        jev_billed_input_tokens=jev_billed_input_tokens,
        jev_output_tokens=jev_output_tokens,
        jev_resolved_models=jev_resolved_models,
        catalog_files=catalog_files,
        loaded_files=loaded_files,
        skipped=skipped,
        skipped_extensions=skipped_extensions,
        extensions=admitted_extensions,
        max_file_bytes=admitted_max_file_bytes,
        wall_ms=wall_ms,
        trace_jsonl=str(trace_path) if trace_path is not None else None,
        trace_events=trace_events,
        proposed_patches=proposed_patches,
        outer_attempts=outer_attempts,
        pricing=_pricing_record_for_attempts(
            model=active_model,
            backend=backend,
            billed_cost_usd=outer_cost_usd,
            attempts=outer_attempts,
        ),
    )


def _pricing_record_for_attempts(
    *,
    model: str,
    backend: str,
    billed_cost_usd: float,
    attempts: list[dict[str, Any]],
) -> dict[str, Any]:
    providers = [
        str(item.get("response_provider")).strip()
        for item in attempts
        if isinstance(item.get("response_provider"), str) and str(item.get("response_provider")).strip()
    ]
    unique = list(dict.fromkeys(providers))
    prompt_tokens = sum(int(item.get("prompt_tokens") or 0) for item in attempts if item.get("outcome") == "response")
    completion_tokens = sum(int(item.get("completion_tokens") or 0) for item in attempts if item.get("outcome") == "response")
    return build_run_pricing_record(
        model=model,
        billed_cost_usd=billed_cost_usd,
        backend=backend,
        resolved_provider=unique[0] if len(unique) == 1 else None,
        jev_usd_per_mtok=JEV_INPUT_USD_PER_MTOK,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
