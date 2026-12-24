"""On-demand Hugging Face fetch helpers for OOLONG-synth.

Dataset rows stay in the local XDG cache. Nothing is mirrored into git.
Hugging Face `/filter` requires double-quoted SQL column names. The `test`
split is larger than the datasets-server 5GB index window, so `/filter` can
return `partial: true`; callers then fall back to a deterministic `/rows` scan.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable

DATASET_ID = "oolongbench/oolong-synth"
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
HF_FILTER_URL = "https://datasets-server.huggingface.co/filter"
HF_PAGE_SIZE = 100
HF_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

DEFAULT_OOLONG_CACHE_DIR = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "semantic-risc" / "oolong_synth"
)
DEFAULT_PAIRS_DIR = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "semantic-risc" / "oolong_pairs"
)

REPRO_TEST_DOMAINS = ("agnews", "app_reviews", "formality", "multinli", "yahoo")
N200_CONTEXT_LENS = (8192, 16384, 32768, 65536)
N200_PER_BUCKET = 10
N40_CONTEXT_LEN = 131072
N40_PER_BUCKET = 8
N200_JSONL_NAME = "oolong_test_n200_5domains_8k_64k.jsonl"
N40_JSONL_NAME = "oolong_test_n40_131k.jsonl"
PAIRS_CONTEXT_DATASET = "trec_coarse"
PAIRS_CONTEXT_SPLIT = "validation"

HttpGet = Callable[[str], dict[str, Any]]


def hf_filter_where(*, dataset: str, context_len: int) -> str:
    """Build a datasets-server `where` clause with quoted SQL column names."""
    escaped = str(dataset).replace("'", "''")
    return f"\"dataset\"='{escaped}' AND \"context_len\"={int(context_len)}"


def _strip_gold_labels(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "context_window_text_with_labels"}


def hf_get_json(url: str, *, timeout_s: float = 60.0, max_attempts: int = 6) -> dict[str, Any]:
    """GET JSON from Hugging Face with retries on rate-limit and transient errors."""
    last_exc: Exception | None = None
    for attempt in range(max(1, max_attempts)):
        req = urllib.request.Request(url, headers={"User-Agent": "semantic-ring-0-oolong-fetch"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise TypeError(f"Unexpected Hugging Face payload from {url}")
            return payload
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in HF_RETRY_STATUSES and attempt < max_attempts - 1:
                time.sleep(min(16.0, 1.0 * (2**attempt)))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(min(16.0, 1.0 * (2**attempt)))
                continue
            raise
    raise RuntimeError(f"Hugging Face request failed: {last_exc}")


def _filter_url(*, split: str, where: str, offset: int, length: int) -> str:
    params = urllib.parse.urlencode(
        {
            "dataset": DATASET_ID,
            "config": "default",
            "split": split,
            "where": where,
            "offset": int(offset),
            "length": int(length),
        }
    )
    return f"{HF_FILTER_URL}?{params}"


def _rows_url(*, split: str, offset: int, length: int) -> str:
    params = urllib.parse.urlencode(
        {
            "dataset": DATASET_ID,
            "config": "default",
            "split": split,
            "offset": int(offset),
            "length": int(length),
        }
    )
    return f"{HF_ROWS_URL}?{params}"


def fetch_hf_filter_rows(
    *,
    split: str,
    dataset: str,
    context_len: int,
    limit: int | None = None,
    http_get: HttpGet = hf_get_json,
) -> tuple[list[dict[str, Any]], bool]:
    """Paginate `/filter` for one `(dataset, context_len)` bucket.

    Returns `(rows, partial)`. `partial=True` means the index did not cover the
    full split, so the rows must not be treated as a complete bucket.
    """
    where = hf_filter_where(dataset=dataset, context_len=context_len)
    selected: list[dict[str, Any]] = []
    offset = 0
    partial = False
    remaining = None if limit is None else max(0, int(limit))
    while True:
        page_len = HF_PAGE_SIZE if remaining is None else min(HF_PAGE_SIZE, remaining)
        if page_len <= 0:
            break
        payload = http_get(_filter_url(split=split, where=where, offset=offset, length=page_len))
        partial = bool(payload.get("partial"))
        page = payload.get("rows") or []
        for item in page:
            row = item.get("row") if isinstance(item, dict) else None
            if isinstance(row, dict):
                selected.append(_strip_gold_labels(row))
        offset += len(page)
        if remaining is not None:
            remaining -= len(page)
        total = payload.get("num_rows_total")
        if not page:
            break
        if remaining is not None and remaining <= 0:
            break
        if isinstance(total, int) and offset >= total:
            break
        if len(page) < page_len:
            break
    return selected, partial


def iter_hf_split_rows(*, split: str, http_get: HttpGet = hf_get_json) -> Iterable[dict[str, Any]]:
    """Yield every row of a split via `/rows` pagination."""
    offset = 0
    while True:
        payload = http_get(_rows_url(split=split, offset=offset, length=HF_PAGE_SIZE))
        page = payload.get("rows") or []
        for item in page:
            row = item.get("row") if isinstance(item, dict) else None
            if isinstance(row, dict):
                yield _strip_gold_labels(row)
        offset += len(page)
        total = payload.get("num_rows_total")
        if not page:
            break
        if isinstance(total, int) and offset >= total:
            break
        if len(page) < HF_PAGE_SIZE:
            break


def fetch_bucket_rows(
    *,
    split: str,
    dataset: str,
    context_len: int,
    limit: int | None = None,
    http_get: HttpGet = hf_get_json,
) -> list[dict[str, Any]]:
    """Fetch one bucket, falling back to a split scan when `/filter` is partial or fails."""
    try:
        rows, partial = fetch_hf_filter_rows(
            split=split,
            dataset=dataset,
            context_len=context_len,
            limit=limit,
            http_get=http_get,
        )
        if not partial:
            rows.sort(key=lambda r: int(r.get("id") or 0))
            return rows[:limit] if limit is not None else rows
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, TypeError, ValueError):
        pass
    scanned = [
        row
        for row in iter_hf_split_rows(split=split, http_get=http_get)
        if str(row.get("dataset")) == dataset and int(row.get("context_len") or 0) == int(context_len)
    ]
    scanned.sort(key=lambda r: int(r.get("id") or 0))
    return scanned[:limit] if limit is not None else scanned


def _cache_ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 1000


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    tmp.replace(path)


def _select_balanced(
    rows: Iterable[dict[str, Any]],
    *,
    domains: tuple[str, ...],
    context_lens: tuple[int, ...],
    per_bucket: int,
) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = {
        (ds, cl): [] for ds in domains for cl in context_lens
    }
    for row in rows:
        key = (str(row.get("dataset")), int(row.get("context_len") or 0))
        if key in buckets:
            buckets[key].append(row)
    selected: list[dict[str, Any]] = []
    missing: list[str] = []
    for cl in context_lens:
        for ds in domains:
            bucket = sorted(buckets[(ds, cl)], key=lambda r: int(r.get("id") or 0))
            if len(bucket) < per_bucket:
                missing.append(f"{ds}/{cl}:{len(bucket)}<{per_bucket}")
                continue
            selected.extend(bucket[:per_bucket])
    if missing:
        raise RuntimeError(
            "OOLONG test split did not yield the expected held-out buckets: " + ", ".join(missing)
        )
    return selected


def ensure_oolong_repro_jsonl(
    cache_dir: Path | None = None,
    *,
    http_get: HttpGet = hf_get_json,
) -> tuple[Path, Path]:
    """Ensure the live n=200 / n=40 test JSONL files exist in the local cache."""
    cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_OOLONG_CACHE_DIR
    n200_path = cache_dir / N200_JSONL_NAME
    n40_path = cache_dir / N40_JSONL_NAME
    if _cache_ready(n200_path) and _cache_ready(n40_path):
        return n200_path, n40_path

    scanned = list(iter_hf_split_rows(split="test", http_get=http_get))
    if not _cache_ready(n200_path):
        n200_rows = _select_balanced(
            scanned,
            domains=REPRO_TEST_DOMAINS,
            context_lens=N200_CONTEXT_LENS,
            per_bucket=N200_PER_BUCKET,
        )
        _write_jsonl(n200_path, n200_rows)
    if not _cache_ready(n40_path):
        n40_rows = _select_balanced(
            scanned,
            domains=REPRO_TEST_DOMAINS,
            context_lens=(N40_CONTEXT_LEN,),
            per_bucket=N40_PER_BUCKET,
        )
        _write_jsonl(n40_path, n40_rows)
    return n200_path, n40_path


def ensure_known_oolong_input(path: Path, *, http_get: HttpGet = hf_get_json) -> Path:
    """If `path` is a missing canonical repro JSONL, fetch it from Hugging Face."""
    path = Path(path)
    if _cache_ready(path):
        return path
    if path.name in {N200_JSONL_NAME, N40_JSONL_NAME}:
        ensure_oolong_repro_jsonl(path.parent, http_get=http_get)
    return path


def ensure_oolong_pairs_context(
    pairs_dir: Path,
    context_len: int,
    *,
    http_get: HttpGet = hf_get_json,
) -> Path:
    """Write `context-{len}.txt` from validation `trec_coarse` when missing."""
    pairs_dir = Path(pairs_dir)
    pairs_dir.mkdir(parents=True, exist_ok=True)
    dest = pairs_dir / f"context-{int(context_len)}.txt"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    rows = fetch_bucket_rows(
        split=PAIRS_CONTEXT_SPLIT,
        dataset=PAIRS_CONTEXT_DATASET,
        context_len=int(context_len),
        limit=1,
        http_get=http_get,
    )
    if not rows:
        raise RuntimeError(
            f"No validation {PAIRS_CONTEXT_DATASET} context_len={context_len} rows found on {DATASET_ID}."
        )
    text = str(rows[0].get("context_window_text") or "")
    if not text.strip():
        raise RuntimeError(f"Fetched empty context window for context_len={context_len}.")
    tmp = dest.with_suffix(".txt.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(dest)
    return dest


def ensure_oolong_pairs_contexts(
    pairs_dir: Path,
    context_lens: Iterable[int],
    *,
    http_get: HttpGet = hf_get_json,
) -> list[Path]:
    return [ensure_oolong_pairs_context(pairs_dir, int(cl), http_get=http_get) for cl in context_lens]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch OOLONG-synth repro inputs into the local XDG cache.")
    ap.add_argument("--repro", action="store_true", help="Fetch n=200 and n=40 held-out test JSONL files")
    ap.add_argument("--pairs", action="store_true", help="Fetch OOLONG-Pairs validation context windows")
    ap.add_argument("--context-lens", default="8192,16384,32768,65536")
    ap.add_argument("--oolong-cache-dir", default=str(DEFAULT_OOLONG_CACHE_DIR))
    ap.add_argument("--pairs-dir", default=str(DEFAULT_PAIRS_DIR))
    ns = ap.parse_args(argv)
    if not ns.repro and not ns.pairs:
        ns.repro = True
        ns.pairs = True
    if ns.repro:
        n200, n40 = ensure_oolong_repro_jsonl(Path(ns.oolong_cache_dir))
        print(f"OOLONG n=200: {n200}")
        print(f"OOLONG n=40:  {n40}")
    if ns.pairs:
        lens = [int(x.strip()) for x in ns.context_lens.split(",") if x.strip()]
        paths = ensure_oolong_pairs_contexts(Path(ns.pairs_dir), lens)
        for path in paths:
            print(f"OOLONG-Pairs context: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
