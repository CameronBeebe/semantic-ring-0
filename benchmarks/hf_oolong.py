"""On-demand Hugging Face fetch helpers for OOLONG-synth.

Dataset rows stay in the local XDG cache. Nothing is mirrored into git.
Hugging Face `/filter` requires double-quoted SQL column names. The `test`
split exceeds the datasets-server scan window, so pinned cohort reconstruction
reads the revision's parquet shards instead of `/rows` or partial `/filter`.
Validation-split helpers still use quoted `/filter`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable

DATASET_ID = "oolongbench/oolong-synth"
DATASET_REVISION = "74122f4905184bbc0f4770d4808cc8a747d7d4d5"
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
HF_FILTER_URL = "https://datasets-server.huggingface.co/filter"
HF_TREE_URL = (
    f"https://huggingface.co/api/datasets/{DATASET_ID}/tree/{DATASET_REVISION}/data"
)
HF_RESOLVE_BASE = (
    f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/data"
)
HF_PAGE_SIZE = 100
HF_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
PINNED_TEST_SHARD_COUNT = 41
HF_PARQUET_EXTRA = "hf-parquet"

# Hugging Face feature order after stripping gold `context_window_text_with_labels`.
AUDITED_FIELD_ORDER = (
    "id",
    "context_len",
    "dataset",
    "context_window_text",
    "question",
    "task_group",
    "task",
    "answer",
    "answer_type",
    "input_subset",
    "num_labels",
    "context_window_id",
)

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
N200_JSONL_NAME = "oolong_test_n200_5domains_8k_64k.jsonl"
N40_JSONL_NAME = "oolong_test_n40_131k.jsonl"
PAIRS_CONTEXT_DATASET = "trec_coarse"
PAIRS_CONTEXT_SPLIT = "validation"

# Historical 131K cohort: four ordered 10-row windows, not five domains × eight rows.
N40_WINDOW_START_IDS = (917090021, 617060021, 717070021, 517050021)
N40_IDS = tuple(start + offset for start in N40_WINDOW_START_IDS for offset in range(10))
N40_SHA256 = "20fd34d32312bd159f5b7a6b235e32eefffe9a9cb56297d95d071fb3aad00f11"

# n=200: first 10 test IDs of each (context_len, domain) bucket, length-major.
N200_IDS = (
    313030009, 313030010, 313030011, 313030012, 313030013, 313030014, 313030015, 313030016, 313030017, 313030018,
    913090009, 913090010, 913090011, 913090012, 913090013, 913090014, 913090015, 913090016, 913090017, 913090018,
    613060009, 613060010, 613060011, 613060012, 613060013, 613060014, 613060015, 613060016, 613060017, 613060018,
    713070009, 713070010, 713070011, 713070012, 713070013, 713070014, 713070015, 713070016, 713070017, 713070018,
    513050009, 513050010, 513050011, 513050012, 513050013, 513050014, 513050015, 513050016, 513050017, 513050018,
    314030012, 314030013, 314030014, 314030015, 314030016, 314030017, 314030018, 314030019, 314030020, 314030021,
    914090012, 914090013, 914090014, 914090015, 914090016, 914090017, 914090018, 914090019, 914090020, 914090021,
    614060012, 614060013, 614060014, 614060015, 614060016, 614060017, 614060018, 614060019, 614060020, 614060021,
    714070012, 714070013, 714070014, 714070015, 714070016, 714070017, 714070018, 714070019, 714070020, 714070021,
    514050012, 514050013, 514050014, 514050015, 514050016, 514050017, 514050018, 514050019, 514050020, 514050021,
    315030016, 315030017, 315030018, 315030019, 315030020, 315030021, 315030022, 315030023, 315030024, 315030025,
    915090016, 915090017, 915090018, 915090019, 915090020, 915090021, 915090022, 915090023, 915090024, 915090025,
    615060016, 615060017, 615060018, 615060019, 615060020, 615060021, 615060022, 615060023, 615060024, 615060025,
    715070016, 715070017, 715070018, 715070019, 715070020, 715070021, 715070022, 715070023, 715070024, 715070025,
    515050016, 515050017, 515050018, 515050019, 515050020, 515050021, 515050022, 515050023, 515050024, 515050025,
    316030018, 316030019, 316030020, 316030021, 316030022, 316030023, 316030024, 316030025, 316030026, 316030027,
    916090018, 916090019, 916090020, 916090021, 916090022, 916090023, 916090024, 916090025, 916090026, 916090027,
    616060018, 616060019, 616060020, 616060021, 616060022, 616060023, 616060024, 616060025, 616060026, 616060027,
    716070018, 716070019, 716070020, 716070021, 716070022, 716070023, 716070024, 716070025, 716070026, 716070027,
    516050018, 516050019, 516050020, 516050021, 516050022, 516050023, 516050024, 516050025, 516050026, 516050027,
)
# SHA-256 of that n=200 JSONL serialized with AUDITED_FIELD_ORDER from DATASET_REVISION.
N200_SHA256 = "05440eb68254731eefb5d83128b7b0d34c678ee7916f6d4bfaf75456e40ab365"

HttpGet = Callable[[str], dict[str, Any]]
RowFetcher = Callable[[tuple[int, ...]], list[dict[str, Any]]]


def hf_filter_where(*, dataset: str, context_len: int) -> str:
    """Build a datasets-server `where` clause with quoted SQL column names."""
    escaped = str(dataset).replace("'", "''")
    return f"\"dataset\"='{escaped}' AND \"context_len\"={int(context_len)}"


def hf_id_range_where(*, start_id: int, end_id: int) -> str:
    """Build a quoted `id` range clause for one contiguous cohort window."""
    return f"\"id\">={int(start_id)} AND \"id\"<={int(end_id)}"


def _canonical_row(row: dict[str, Any]) -> dict[str, Any]:
    missing = [key for key in AUDITED_FIELD_ORDER if key not in row]
    if missing:
        raise RuntimeError(f"OOLONG row {row.get('id')!r} is missing fields: {', '.join(missing)}")
    return {key: row[key] for key in AUDITED_FIELD_ORDER}


def _strip_gold_labels(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "context_window_text_with_labels"}


def hf_get_json(url: str, *, timeout_s: float = 60.0, max_attempts: int = 6) -> dict[str, Any]:
    """GET JSON from Hugging Face with retries on rate-limit and transient errors."""
    payload = hf_get_json_value(url, timeout_s=timeout_s, max_attempts=max_attempts)
    if not isinstance(payload, dict):
        raise TypeError(f"Unexpected Hugging Face payload from {url}")
    return payload


def hf_get_json_value(url: str, *, timeout_s: float = 60.0, max_attempts: int = 6) -> Any:
    """GET JSON of any shape from Hugging Face with retries."""
    last_exc: Exception | None = None
    for attempt in range(max(1, max_attempts)):
        req = urllib.request.Request(url, headers={"User-Agent": "semantic-ring-0-oolong-fetch"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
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
            "revision": DATASET_REVISION,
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
            "revision": DATASET_REVISION,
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


def jsonl_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl_ids(path: Path) -> tuple[int, ...]:
    ids: list[int] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ids.append(int(row["id"]))
    return tuple(ids)


def verify_cohort_file(
    path: Path,
    *,
    expected_ids: tuple[int, ...],
    expected_sha256: str,
) -> None:
    """Reject a cached JSONL whose ordered IDs or raw bytes do not match the pinned cohort."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"Missing OOLONG cohort file {path}")
    got_ids = read_jsonl_ids(path)
    if got_ids != tuple(expected_ids):
        raise RuntimeError(
            f"{path.name} ID roster does not match the pinned cohort "
            f"({len(got_ids)} rows, expected {len(expected_ids)})."
        )
    digest = jsonl_sha256(path)
    if digest != expected_sha256:
        raise RuntimeError(
            f"{path.name} SHA-256 {digest} does not match pinned digest {expected_sha256}."
        )


def cohort_cache_matches(path: Path, *, expected_ids: tuple[int, ...], expected_sha256: str) -> bool:
    try:
        verify_cohort_file(path, expected_ids=expected_ids, expected_sha256=expected_sha256)
    except (OSError, RuntimeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return False
    return True


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    tmp.replace(path)


def _require_pyarrow():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "OOLONG test-split cohort reconstruction reads pinned Hugging Face parquet shards. "
            f"Run: uv run --frozen --extra {HF_PARQUET_EXTRA} python benchmarks/hf_oolong.py --repro"
        ) from exc
    return pq


def _pythonize(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "as_py"):
        value = value.as_py()
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8")
    if hasattr(value, "item") and not isinstance(value, (str, bytes, bytearray)):
        try:
            return value.item()
        except (ValueError, AttributeError):
            return value
    return value


def pinned_test_parquet_shards() -> list[str]:
    return [f"test-{i:05d}-of-{PINNED_TEST_SHARD_COUNT:05d}.parquet" for i in range(PINNED_TEST_SHARD_COUNT)]


def list_test_parquet_shards(*, http_get_value: Callable[[str], Any] = hf_get_json_value) -> list[str]:
    """List pinned `data/test-*.parquet` shards, falling back to the known 41-file roster."""
    try:
        payload = http_get_value(HF_TREE_URL)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return pinned_test_parquet_shards()
    names: list[str] = []
    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            path = str(item.get("path") or "")
            name = Path(path).name
            if name.startswith("test-") and name.endswith(".parquet"):
                names.append(name)
    names.sort()
    return names or pinned_test_parquet_shards()


class _HttpRangeReader:
    """Seekable HTTP reader so pyarrow can pull parquet footers and selected columns."""

    def __init__(self, url: str, *, timeout_s: float = 120.0):
        self.url = url
        self.timeout_s = timeout_s
        self._pos = 0
        self.closed = False
        self._size = self._probe_size()

    def _open(self, headers: dict[str, str]):
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": "semantic-ring-0-oolong-fetch", **headers},
        )
        return urllib.request.urlopen(req, timeout=self.timeout_s)

    def _probe_size(self) -> int:
        with self._open({"Range": "bytes=0-0"}) as resp:
            content_range = resp.headers.get("Content-Range") or ""
            if "/" in content_range:
                total = content_range.rsplit("/", 1)[-1]
                if total.isdigit():
                    resp.read()
                    return int(total)
            length = resp.headers.get("Content-Length")
            body = resp.read()
            if length and str(length).isdigit() and int(length) > 1:
                return int(length)
            if body and resp.status == 200:
                # Server ignored Range and returned the whole object.
                self._full_body = body + resp.read()
                return len(self._full_body)
        raise RuntimeError(f"Could not determine size of {self.url}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            pos = int(offset)
        elif whence == 1:
            pos = self._pos + int(offset)
        elif whence == 2:
            pos = self._size + int(offset)
        else:
            raise ValueError(f"invalid whence {whence}")
        if pos < 0:
            raise ValueError("negative seek")
        self._pos = pos
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        else:
            end = min(self._size - 1, self._pos + int(size) - 1)
        if hasattr(self, "_full_body"):
            data = self._full_body[self._pos : end + 1]
            self._pos += len(data)
            return data
        with self._open({"Range": f"bytes={self._pos}-{end}"}) as resp:
            data = resp.read()
        self._pos += len(data)
        return data

    def close(self) -> None:
        self.closed = True


def _download_url(url: str, dest: Path, *, timeout_s: float = 180.0, max_attempts: int = 6) -> None:
    last_exc: Exception | None = None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(max(1, max_attempts)):
        req = urllib.request.Request(url, headers={"User-Agent": "semantic-ring-0-oolong-fetch"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out)
            tmp.replace(dest)
            return
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in HF_RETRY_STATUSES and attempt < max_attempts - 1:
                time.sleep(min(16.0, 1.0 * (2**attempt)))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(min(16.0, 1.0 * (2**attempt)))
                continue
            raise
        finally:
            if tmp.exists() and not dest.exists():
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Hugging Face download failed: {last_exc}")


def _canonical_parquet_row(raw: dict[str, Any]) -> dict[str, Any]:
    cleaned = {key: _pythonize(raw.get(key)) for key in raw}
    return _canonical_row(_strip_gold_labels(cleaned))


def extract_rows_from_parquet_source(source: Any, wanted: set[int]) -> dict[int, dict[str, Any]]:
    """Read only audited columns and return matching pinned IDs from one parquet source."""
    pq = _require_pyarrow()
    parquet = pq.ParquetFile(source)
    available = set(parquet.schema_arrow.names)
    id_table = parquet.read(columns=["id"])
    present = {int(_pythonize(v)) for v in id_table.column("id").to_pylist() if _pythonize(v) in wanted}
    if not present:
        return {}
    columns = [name for name in AUDITED_FIELD_ORDER if name in available]
    missing_cols = [name for name in AUDITED_FIELD_ORDER if name not in available]
    if missing_cols:
        raise RuntimeError(f"OOLONG parquet shard is missing fields: {', '.join(missing_cols)}")
    table = parquet.read(columns=columns)
    found: dict[int, dict[str, Any]] = {}
    for raw in table.to_pylist():
        row_id = int(_pythonize(raw.get("id")) or 0)
        if row_id in present:
            found[row_id] = _canonical_parquet_row(raw)
    return found


def _read_shard_matches(shard_name: str, wanted: set[int], tmp_dir: Path) -> dict[int, dict[str, Any]]:
    url = f"{HF_RESOLVE_BASE}/{shard_name}"
    try:
        reader = _HttpRangeReader(url)
        try:
            return extract_rows_from_parquet_source(reader, wanted)
        finally:
            reader.close()
    except Exception:
        dest = tmp_dir / shard_name
        try:
            _download_url(url, dest)
            return extract_rows_from_parquet_source(str(dest), wanted)
        finally:
            dest.unlink(missing_ok=True)
            dest.with_suffix(dest.suffix + ".tmp").unlink(missing_ok=True)


def fetch_rows_by_ids(
    ids: tuple[int, ...],
    *,
    split: str = "test",
    http_get: HttpGet = hf_get_json,
    shard_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch pinned test-split cohort rows from Hugging Face parquet shards."""
    del http_get  # Test-split reconstruction does not use datasets-server /rows or /filter.
    if split != "test":
        raise RuntimeError(f"Pinned cohort parquet fetch only supports the test split, not {split!r}.")
    wanted_order = tuple(int(i) for i in ids)
    missing = set(wanted_order)
    found: dict[int, dict[str, Any]] = {}
    shards = list(shard_names) if shard_names is not None else list_test_parquet_shards()
    with tempfile.TemporaryDirectory(prefix="oolong_parquet_") as tmp:
        tmp_dir = Path(tmp)
        for shard_name in shards:
            if not missing:
                break
            matches = _read_shard_matches(shard_name, missing, tmp_dir)
            found.update(matches)
            missing.difference_update(matches)
    if missing:
        raise RuntimeError(
            "OOLONG test parquet shards did not yield pinned cohort IDs: "
            + ", ".join(str(i) for i in sorted(missing)[:12])
        )
    return [found[row_id] for row_id in wanted_order]


def _rows_for_ids(
    expected_ids: tuple[int, ...],
    found: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    missing = [row_id for row_id in expected_ids if row_id not in found]
    if missing:
        raise RuntimeError(
            "OOLONG test parquet shards did not yield pinned cohort IDs: "
            + ", ".join(str(i) for i in missing[:12])
        )
    return [found[row_id] for row_id in expected_ids]


def ensure_oolong_repro_jsonl(
    cache_dir: Path | None = None,
    *,
    http_get: HttpGet = hf_get_json,
    row_fetcher: RowFetcher | None = None,
    n200_ids: tuple[int, ...] = N200_IDS,
    n200_sha256: str = N200_SHA256,
    n40_ids: tuple[int, ...] = N40_IDS,
    n40_sha256: str = N40_SHA256,
) -> tuple[Path, Path]:
    """Ensure the pinned n=200 / n=40 test JSONL files exist and match roster+hash."""
    del http_get
    cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_OOLONG_CACHE_DIR
    n200_path = cache_dir / N200_JSONL_NAME
    n40_path = cache_dir / N40_JSONL_NAME
    need_n200 = not cohort_cache_matches(n200_path, expected_ids=n200_ids, expected_sha256=n200_sha256)
    need_n40 = not cohort_cache_matches(n40_path, expected_ids=n40_ids, expected_sha256=n40_sha256)
    if need_n200 or need_n40:
        wanted = tuple(dict.fromkeys([*(n200_ids if need_n200 else ()), *(n40_ids if need_n40 else ())]))
        fetcher = row_fetcher or (lambda ids: fetch_rows_by_ids(ids, split="test"))
        fetched = fetcher(wanted)
        found = {int(row["id"]): _canonical_row(row) for row in fetched}
        if need_n200:
            _write_jsonl(n200_path, _rows_for_ids(n200_ids, found))
            verify_cohort_file(n200_path, expected_ids=n200_ids, expected_sha256=n200_sha256)
        if need_n40:
            _write_jsonl(n40_path, _rows_for_ids(n40_ids, found))
            verify_cohort_file(n40_path, expected_ids=n40_ids, expected_sha256=n40_sha256)
    return n200_path, n40_path


def verify_known_oolong_input(
    path: Path,
    *,
    n200_ids: tuple[int, ...] = N200_IDS,
    n200_sha256: str = N200_SHA256,
    n40_ids: tuple[int, ...] = N40_IDS,
    n40_sha256: str = N40_SHA256,
) -> Path:
    """Refuse spend on a canonical repro JSONL whose roster or hash does not match."""
    path = Path(path)
    if path.name == N200_JSONL_NAME:
        verify_cohort_file(path, expected_ids=n200_ids, expected_sha256=n200_sha256)
    elif path.name == N40_JSONL_NAME:
        verify_cohort_file(path, expected_ids=n40_ids, expected_sha256=n40_sha256)
    return path


def ensure_known_oolong_input(
    path: Path,
    *,
    http_get: HttpGet = hf_get_json,
    row_fetcher: RowFetcher | None = None,
) -> Path:
    """Fetch or replace a canonical repro JSONL when it is missing or fails identity checks."""
    path = Path(path)
    if path.name not in {N200_JSONL_NAME, N40_JSONL_NAME}:
        return path
    if path.name == N200_JSONL_NAME:
        expected_ids, expected_sha256 = N200_IDS, N200_SHA256
    else:
        expected_ids, expected_sha256 = N40_IDS, N40_SHA256
    if cohort_cache_matches(path, expected_ids=expected_ids, expected_sha256=expected_sha256):
        return path
    ensure_oolong_repro_jsonl(path.parent, http_get=http_get, row_fetcher=row_fetcher)
    verify_known_oolong_input(path)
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
        print(f"OOLONG n=200 SHA-256: {jsonl_sha256(n200)}")
        print(f"OOLONG n=40:  {n40}")
        print(f"OOLONG n=40 SHA-256:  {jsonl_sha256(n40)}")
    if ns.pairs:
        lens = [int(x.strip()) for x in ns.context_lens.split(",") if x.strip()]
        paths = ensure_oolong_pairs_contexts(Path(ns.pairs_dir), lens)
        for path in paths:
            print(f"OOLONG-Pairs context: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
