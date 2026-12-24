"""Offline tests for quoted Hugging Face `/filter` clauses and OOLONG fetch helpers."""

from __future__ import annotations

import io
import json
import sys
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "src"))

import hf_oolong as hf


class _FakeResp:
    def __init__(self, payload: dict):
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_hf_filter_where_quotes_column_names() -> None:
    where = hf.hf_filter_where(dataset="trec_coarse", context_len=8192)
    assert where == "\"dataset\"='trec_coarse' AND \"context_len\"=8192"
    assert "dataset=" not in where.replace("\"dataset\"", "")
    encoded = urllib.parse.urlencode({"where": where})
    assert "%22dataset%22" in encoded
    assert "%22context_len%22" in encoded


def test_filter_pagination_and_quoted_where(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_get(url: str) -> dict:
        seen.append(url)
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        assert qs["where"] == ["\"dataset\"='yahoo' AND \"context_len\"=8192"]
        offset = int(qs["offset"][0])
        length = int(qs["length"][0])
        assert length <= 100
        rows = []
        for i in range(offset, min(offset + length, 101)):
            rows.append({"row": {"id": i + 1, "dataset": "yahoo", "context_len": 8192, "context_window_text_with_labels": "GOLD"}})
        return {"rows": rows, "num_rows_total": 101, "partial": False}

    rows, partial = hf.fetch_hf_filter_rows(
        split="validation",
        dataset="yahoo",
        context_len=8192,
        limit=101,
        http_get=fake_get,
    )
    assert partial is False
    assert [r["id"] for r in rows] == list(range(1, 102))
    assert all("context_window_text_with_labels" not in r for r in rows)
    assert len(seen) == 2


def test_hf_get_json_retries_429_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def fake_urlopen(req, timeout=60.0):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "rate", hdrs=None, fp=io.BytesIO(b"slow"))
        return _FakeResp({"ok": True, "rows": []})

    monkeypatch.setattr(hf.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(hf.time, "sleep", lambda *_a, **_k: None)
    payload = hf.hf_get_json("https://datasets-server.huggingface.co/filter?x=1")
    assert payload["ok"] is True
    assert calls["n"] == 2


def test_partial_filter_falls_back_to_row_scan() -> None:
    def fake_get(url: str) -> dict:
        if "/filter?" in url:
            return {
                "rows": [{"row": {"id": 9, "dataset": "agnews", "context_len": 8192}}],
                "num_rows_total": 1,
                "partial": True,
            }
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        offset = int(qs["offset"][0])
        if offset == 0:
            return {
                "rows": [
                    {"row": {"id": 2, "dataset": "spam", "context_len": 8192}},
                    {"row": {"id": 1, "dataset": "agnews", "context_len": 8192, "context_window_text": "A"}},
                    {"row": {"id": 3, "dataset": "agnews", "context_len": 8192, "context_window_text": "B"}},
                ],
                "num_rows_total": 3,
            }
        return {"rows": [], "num_rows_total": 3}

    rows = hf.fetch_bucket_rows(
        split="test",
        dataset="agnews",
        context_len=8192,
        limit=2,
        http_get=fake_get,
    )
    assert [r["id"] for r in rows] == [1, 3]


def _cohort_row(row_id: int, *, dataset: str, context_len: int) -> dict:
    return {
        "id": row_id,
        "context_len": context_len,
        "dataset": dataset,
        "context_window_text": f"{dataset}-{context_len}-{row_id}",
        "context_window_text_with_labels": "GOLD",
        "question": f"q-{row_id}",
        "task_group": "counting",
        "task": "TASK_TYPE.MOST_FREQ",
        "answer": "['x']",
        "answer_type": "ANSWER_TYPE.LABEL",
        "input_subset": "test",
        "num_labels": 2,
        "context_window_id": row_id // 1000,
    }


def _write_fixture_jsonl(path: Path, rows: list[dict]) -> str:
    canonical = [{k: r[k] for k in hf.AUDITED_FIELD_ORDER} for r in rows]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in canonical) + "\n", encoding="utf-8")
    return hf.jsonl_sha256(path)


def test_hf_id_range_where_quotes_column_name() -> None:
    where = hf.hf_id_range_where(start_id=917090021, end_id=917090030)
    assert where == '"id">=917090021 AND "id"<=917090030'


def test_archived_n40_rejects_five_by_eight_cache(tmp_path: Path) -> None:
    path = tmp_path / hf.N40_JSONL_NAME
    rows = []
    next_id = 1
    for ds in hf.REPRO_TEST_DOMAINS:
        for _ in range(8):
            rows.append(_cohort_row(next_id, dataset=ds, context_len=hf.N40_CONTEXT_LEN))
            next_id += 1
    _write_fixture_jsonl(path, rows)
    assert len(rows) == 40
    with pytest.raises(RuntimeError, match="ID roster"):
        hf.verify_cohort_file(path, expected_ids=hf.N40_IDS, expected_sha256=hf.N40_SHA256)
    with pytest.raises(RuntimeError, match="ID roster"):
        hf.verify_known_oolong_input(path)


def test_ensure_repro_jsonl_writes_pinned_cache(tmp_path: Path) -> None:
    n200_ids = (101, 102, 201, 202)
    n40_ids = (901, 902, 903)
    rows = {
        101: _cohort_row(101, dataset="agnews", context_len=8192),
        102: _cohort_row(102, dataset="agnews", context_len=8192),
        201: _cohort_row(201, dataset="yahoo", context_len=16384),
        202: _cohort_row(202, dataset="yahoo", context_len=16384),
        901: _cohort_row(901, dataset="app_reviews", context_len=131072),
        902: _cohort_row(902, dataset="app_reviews", context_len=131072),
        903: _cohort_row(903, dataset="formality", context_len=131072),
    }

    def fake_fetch(ids: tuple[int, ...]) -> list[dict]:
        return [{k: rows[i][k] for k in hf.AUDITED_FIELD_ORDER} for i in ids]

    n200_path = tmp_path / hf.N200_JSONL_NAME
    n40_path = tmp_path / hf.N40_JSONL_NAME
    n200_sha = _write_fixture_jsonl(
        tmp_path / "n200.expected.jsonl",
        [{k: rows[i][k] for k in hf.AUDITED_FIELD_ORDER} for i in n200_ids],
    )
    n40_sha = _write_fixture_jsonl(
        tmp_path / "n40.expected.jsonl",
        [{k: rows[i][k] for k in hf.AUDITED_FIELD_ORDER} for i in n40_ids],
    )
    n200, n40 = hf.ensure_oolong_repro_jsonl(
        tmp_path,
        row_fetcher=fake_fetch,
        n200_ids=n200_ids,
        n200_sha256=n200_sha,
        n40_ids=n40_ids,
        n40_sha256=n40_sha,
    )
    assert hf.read_jsonl_ids(n200) == n200_ids
    assert hf.read_jsonl_ids(n40) == n40_ids
    assert hf.jsonl_sha256(n200) == n200_sha
    assert hf.jsonl_sha256(n40) == n40_sha
    n200_rows = [json.loads(ln) for ln in n200.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n40_rows = [json.loads(ln) for ln in n40.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all("context_window_text_with_labels" not in r for r in n200_rows + n40_rows)
    assert list(n200_rows[0]) == list(hf.AUDITED_FIELD_ORDER)
    # Second call must reuse a matching cache and not require HTTP.
    n200_b, n40_b = hf.ensure_oolong_repro_jsonl(
        tmp_path,
        row_fetcher=lambda ids: (_ for _ in ()).throw(AssertionError(ids)),
        n200_ids=n200_ids,
        n200_sha256=n200_sha,
        n40_ids=n40_ids,
        n40_sha256=n40_sha,
    )
    assert n200_b == n200 and n40_b == n40
    # A leftover five-by-eight-style file is replaced rather than reused.
    bogus = [_cohort_row(i, dataset="agnews", context_len=131072) for i in range(1, 41)]
    _write_fixture_jsonl(n40_path, bogus)
    hf.ensure_oolong_repro_jsonl(
        tmp_path,
        row_fetcher=fake_fetch,
        n200_ids=n200_ids,
        n200_sha256=n200_sha,
        n40_ids=n40_ids,
        n40_sha256=n40_sha,
    )
    assert hf.read_jsonl_ids(n40_path) == n40_ids
    assert n200_path == n200


def test_pairs_context_fetch_uses_quoted_filter(tmp_path: Path) -> None:
    seen = []

    def fake_get(url: str) -> dict:
        seen.append(url)
        if "/filter?" in url:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            assert qs["where"] == ["\"dataset\"='trec_coarse' AND \"context_len\"=8192"]
            assert qs["split"] == ["validation"]
            return {
                "rows": [{"row": {"id": 1, "dataset": "trec_coarse", "context_len": 8192, "context_window_text": "WINDOW"}}],
                "num_rows_total": 1,
                "partial": False,
            }
        raise AssertionError(url)

    path = hf.ensure_oolong_pairs_context(tmp_path, 8192, http_get=fake_get)
    assert path.read_text(encoding="utf-8") == "WINDOW"
    assert seen


def test_parquet_extract_preserves_audited_fields(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    row = _cohort_row(101, dataset="agnews", context_len=8192)
    table = pa.Table.from_pylist([row, _cohort_row(102, dataset="agnews", context_len=8192)])
    shard = tmp_path / "test-00000-of-00041.parquet"
    pq.write_table(table, shard)
    found = hf.extract_rows_from_parquet_source(str(shard), {101})
    assert set(found) == {101}
    assert list(found[101]) == list(hf.AUDITED_FIELD_ORDER)
    assert "context_window_text_with_labels" not in found[101]
    assert found[101]["id"] == 101
    assert isinstance(found[101]["id"], int)


def test_fetch_rows_by_ids_reads_parquet_not_datasets_server(monkeypatch: pytest.MonkeyPatch) -> None:
    wanted = (101, 202)
    rows = {
        101: {k: _cohort_row(101, dataset="agnews", context_len=8192)[k] for k in hf.AUDITED_FIELD_ORDER},
        202: {k: _cohort_row(202, dataset="yahoo", context_len=16384)[k] for k in hf.AUDITED_FIELD_ORDER},
    }

    def boom_get(url: str) -> dict:
        raise AssertionError(f"datasets-server must not be used for test cohorts: {url}")

    monkeypatch.setattr(hf, "hf_get_json", boom_get)
    monkeypatch.setattr(hf, "list_test_parquet_shards", lambda **_k: ["shard-a.parquet", "shard-b.parquet"])
    seen: list[str] = []

    def fake_read(shard_name: str, missing: set[int], tmp_dir: Path) -> dict:
        seen.append(shard_name)
        if shard_name == "shard-a.parquet":
            return {101: rows[101]}
        return {202: rows[202]}

    monkeypatch.setattr(hf, "_read_shard_matches", fake_read)
    got = hf.fetch_rows_by_ids(wanted, split="test")
    assert [r["id"] for r in got] == [101, 202]
    assert seen == ["shard-a.parquet", "shard-b.parquet"]


def test_offline_smoke_does_not_call_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import eval_oolong
    import eval_oolong_pairs

    def boom(*_a, **_k):
        raise AssertionError("offline smoke must not touch the network")

    monkeypatch.setattr(hf.urllib.request, "urlopen", boom)
    monkeypatch.setattr(eval_oolong_pairs.urllib.request, "urlretrieve", boom)
    assert eval_oolong.run_offline_smoke() == 0
    assert eval_oolong_pairs.run_offline_smoke() == 0
