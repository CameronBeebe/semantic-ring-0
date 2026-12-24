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


def test_ensure_repro_jsonl_writes_balanced_cache(tmp_path: Path) -> None:
    rows = []
    next_id = 1
    for ds in hf.REPRO_TEST_DOMAINS:
        for cl in (*hf.N200_CONTEXT_LENS, hf.N40_CONTEXT_LEN):
            count = hf.N200_PER_BUCKET if cl != hf.N40_CONTEXT_LEN else hf.N40_PER_BUCKET
            for _ in range(count):
                rows.append(
                    {
                        "id": next_id,
                        "dataset": ds,
                        "context_len": cl,
                        "context_window_text": f"{ds}-{cl}-{next_id}",
                        "context_window_text_with_labels": "GOLD",
                    }
                )
                next_id += 1

    def fake_get(url: str) -> dict:
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        offset = int(qs["offset"][0])
        length = int(qs["length"][0])
        page = rows[offset : offset + length]
        return {"rows": [{"row": r} for r in page], "num_rows_total": len(rows)}

    n200, n40 = hf.ensure_oolong_repro_jsonl(tmp_path, http_get=fake_get)
    n200_rows = [json.loads(ln) for ln in n200.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n40_rows = [json.loads(ln) for ln in n40.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(n200_rows) == 200
    assert len(n40_rows) == 40
    assert all("context_window_text_with_labels" not in r for r in n200_rows + n40_rows)
    # Second call must reuse cache and not require HTTP.
    n200_b, n40_b = hf.ensure_oolong_repro_jsonl(tmp_path, http_get=lambda url: (_ for _ in ()).throw(AssertionError(url)))
    assert n200_b == n200 and n40_b == n40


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


def test_offline_smoke_does_not_call_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import eval_oolong
    import eval_oolong_pairs

    def boom(*_a, **_k):
        raise AssertionError("offline smoke must not touch the network")

    monkeypatch.setattr(hf.urllib.request, "urlopen", boom)
    monkeypatch.setattr(eval_oolong_pairs.urllib.request, "urlretrieve", boom)
    assert eval_oolong.run_offline_smoke() == 0
    assert eval_oolong_pairs.run_offline_smoke() == 0
