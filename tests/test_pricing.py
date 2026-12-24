"""Offline tests for OpenRouter pricing metadata parsing and discount conversion."""

from __future__ import annotations

import pytest

from semantic_risc.pricing import (
    billed_cost_to_regular,
    build_run_pricing_record,
    clear_pricing_cache,
    estimate_openrouter_cost_usd,
    extract_usage_cost_usd,
    fetch_openrouter_pricing,
    match_openrouter_endpoints,
    parse_openrouter_endpoints_payload,
    regular_rate,
)
from semantic_risc.rlm import _extract_usage_metrics


ENDPOINTS_PAYLOAD = {
    "data": {
        "id": "mistralai/mistral-5-nano",
        "endpoints": [
            {
                "provider_name": "Mistral",
                "tag": "mistral/contributor",
                "pricing": {
                    "prompt": "0.000000042",
                    "completion": "0.00000012",
                    "input_cache_read": "0.000000005",
                    "discount": 0.5,
                },
            },
            {
                "provider_name": "Mistral",
                "tag": "mistral/zdr",
                "pricing": {
                    "prompt": "0.0000000525",
                    "completion": "0.00000015",
                    "input_cache_read": "0.00000000625",
                    "discount": 0.5,
                },
            },
        ],
    }
}


def test_regular_rate_undoes_discount() -> None:
    assert regular_rate(0.042, 0.5) == pytest.approx(0.084)
    assert regular_rate(0.000000042, 0.5) == pytest.approx(0.000000084)
    assert billed_cost_to_regular(0.21, 0.5) == pytest.approx(0.42)
    assert regular_rate(0.10, 0.0) == pytest.approx(0.10)
    assert regular_rate(0.10, None) == pytest.approx(0.10)
    assert regular_rate(None, 0.5) is None
    assert regular_rate(0.10, 1.0) is None


def test_parse_endpoints_payload_including_discount() -> None:
    parsed = parse_openrouter_endpoints_payload(ENDPOINTS_PAYLOAD)
    assert parsed is not None
    assert parsed["model"] == "mistralai/mistral-5-nano"
    assert len(parsed["endpoints"]) == 2
    contributor = parsed["endpoints"][0]
    zdr = parsed["endpoints"][1]
    assert contributor["tag"] == "mistral/contributor"
    assert contributor["prompt"] == pytest.approx(0.000000042)
    assert contributor["completion"] == pytest.approx(0.00000012)
    assert contributor["input_cache_read"] == pytest.approx(0.000000005)
    assert contributor["discount"] == pytest.approx(0.5)
    assert contributor["regular_prompt"] == pytest.approx(0.000000084)
    assert contributor["regular_completion"] == pytest.approx(0.00000024)
    assert zdr["regular_prompt"] == pytest.approx(0.000000105)
    assert zdr["regular_completion"] == pytest.approx(0.00000030)


def test_extract_usage_cost_prefers_cost_then_details() -> None:
    assert extract_usage_cost_usd({"cost": 0.12, "cost_details": {"upstream_inference_cost": 9}}) == pytest.approx(0.12)
    assert extract_usage_cost_usd(
        {
            "cost_details": {
                "upstream_inference_prompt_cost": 0.01,
                "upstream_inference_completions_cost": 0.02,
            }
        }
    ) == pytest.approx(0.03)
    assert extract_usage_cost_usd({}) is None
    pt, cached, ct, rt, cost = _extract_usage_metrics(
        {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "cost_details": {
                "upstream_inference_prompt_cost": 0.01,
                "upstream_inference_completions_cost": 0.02,
            },
        }
    )
    assert (pt, cached, ct, rt) == (10, 0, 4, 0)
    assert cost == pytest.approx(0.03)


def test_fetch_pricing_caches_and_degrades_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_pricing_cache()
    calls = {"n": 0}

    def fake_get(url: str, timeout_s: float = 10.0):
        calls["n"] += 1
        if url.endswith("/endpoints"):
            return ENDPOINTS_PAYLOAD
        raise AssertionError(url)

    monkeypatch.setattr("semantic_risc.pricing._http_get_json", fake_get)
    first = fetch_openrouter_pricing("mistralai/mistral-5-nano")
    second = fetch_openrouter_pricing("mistralai/mistral-5-nano")
    assert first == second
    assert calls["n"] == 1
    # Multiple endpoints with different rates: estimate stays unknown.
    assert (
        estimate_openrouter_cost_usd(
            "mistralai/mistral-5-nano",
            prompt_tokens=1000,
            completion_tokens=100,
        )
        is None
    )

    clear_pricing_cache()
    monkeypatch.setattr("semantic_risc.pricing._http_get_json", lambda *a, **k: None)
    assert fetch_openrouter_pricing("mistralai/mistral-5-nano") is None
    assert (
        estimate_openrouter_cost_usd(
            "mistralai/mistral-5-nano",
            prompt_tokens=1000,
            completion_tokens=100,
        )
        is None
    )
    clear_pricing_cache()


def test_match_endpoints_does_not_silently_pick_contributor_or_zdr() -> None:
    parsed = parse_openrouter_endpoints_payload(ENDPOINTS_PAYLOAD)
    assert parsed is not None
    matched, kind = match_openrouter_endpoints(parsed["endpoints"], resolved_provider="Mistral")
    assert kind == "ambiguous_provider"
    assert {ep["tag"] for ep in matched} == {"mistral/contributor", "mistral/zdr"}
    tagged, tag_kind = match_openrouter_endpoints(
        parsed["endpoints"], resolved_endpoint_tag="mistral/zdr"
    )
    assert tag_kind == "tag"
    assert tagged[0]["tag"] == "mistral/zdr"


def test_build_run_pricing_record_uses_shared_discount_when_endpoints_disagree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_pricing_cache()
    monkeypatch.setattr(
        "semantic_risc.pricing._http_get_json",
        lambda url, timeout_s=10.0: ENDPOINTS_PAYLOAD if str(url).endswith("/endpoints") else None,
    )
    record = build_run_pricing_record(
        model="mistralai/mistral-5-nano",
        billed_cost_usd=0.21,
        backend="jev",
        resolved_provider="Mistral",
    )
    assert record["pricing_source"] == "openrouter_endpoints"
    assert record["discount"] == pytest.approx(0.5)
    assert record["regular_list_cost_usd"] == pytest.approx(0.42)
    assert record["resolved_endpoint"] is None
    assert len(record["returned_endpoints"]) == 2
    clear_pricing_cache()
