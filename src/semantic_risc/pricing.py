"""Live provider pricing metadata.

OpenRouter chat responses report billed spend in `usage.cost` (and optionally
`usage.cost_details`). Regular / non-promo list rates come from the public
endpoints API and are cached in-process only. Offline or unreachable lookups
return `None` instead of a stale hardcoded guess.

TypeSafe System One responses report token usage only, not prices
(https://docs.typesafe.ai/api/system-one). The Jev regular input fallback lives
in `semantic_risc.rlm.JEV_INPUT_USD_PER_MTOK`.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

OPENROUTER_ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/{model}/endpoints"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

_CACHE_LOCK = threading.Lock()
_PRICING_CACHE: dict[str, dict[str, Any] | None] = {}


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def regular_rate(listed: float | None, discount: float | None) -> float | None:
    """Convert a possibly discounted listed rate to the regular list rate.

    OpenRouter `pricing.discount` of `0.5` means 50% off, so
    `regular = listed / (1 - discount)`.
    """
    if listed is None:
        return None
    if discount is None:
        return listed
    if discount < 0.0 or discount >= 1.0:
        return None
    if discount == 0.0:
        return listed
    return listed / (1.0 - discount)


def billed_cost_to_regular(billed_cost: float | None, discount: float | None) -> float | None:
    """Convert a billed promo cost to the regular-price equivalent."""
    return regular_rate(billed_cost, discount)


def _parse_pricing_block(pricing: Any) -> dict[str, Any] | None:
    if not isinstance(pricing, dict):
        return None
    prompt = _as_float(pricing.get("prompt"))
    completion = _as_float(pricing.get("completion"))
    cache_read = _as_float(pricing.get("input_cache_read"))
    discount = _as_float(pricing.get("discount"))
    if prompt is None and completion is None:
        return None
    return {
        "prompt": prompt,
        "completion": completion,
        "input_cache_read": cache_read,
        "discount": discount,
        "regular_prompt": regular_rate(prompt, discount),
        "regular_completion": regular_rate(completion, discount),
        "regular_input_cache_read": regular_rate(cache_read, discount),
    }


def parse_openrouter_endpoints_payload(payload: Any) -> dict[str, Any] | None:
    """Parse `/api/v1/models/<model>/endpoints` JSON into pricing metadata."""
    if not isinstance(payload, dict):
        return None
    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    if not isinstance(data, dict):
        return None
    endpoints_raw = data.get("endpoints")
    if not isinstance(endpoints_raw, list) or not endpoints_raw:
        pricing = _parse_pricing_block(data.get("pricing"))
        if pricing is None:
            return None
        return {
            "model": data.get("id"),
            "endpoints": [{"provider_name": None, "tag": None, **pricing}],
        }
    endpoints: list[dict[str, Any]] = []
    for item in endpoints_raw:
        if not isinstance(item, dict):
            continue
        pricing = _parse_pricing_block(item.get("pricing"))
        if pricing is None:
            continue
        endpoints.append(
            {
                "provider_name": item.get("provider_name"),
                "tag": item.get("tag"),
                **pricing,
            }
        )
    if not endpoints:
        return None
    return {"model": data.get("id"), "endpoints": endpoints}


def parse_openrouter_models_payload(payload: Any, model: str) -> dict[str, Any] | None:
    """Parse `/api/v1/models` JSON and return the matching model's pricing."""
    if not isinstance(payload, dict):
        return None
    rows = payload.get("data")
    if not isinstance(rows, list):
        return None
    for item in rows:
        if isinstance(item, dict) and item.get("id") == model:
            return parse_openrouter_endpoints_payload({"data": item})
    return None


def extract_usage_cost_usd(usage: dict[str, Any] | None) -> float | None:
    """Prefer OpenRouter `usage.cost`, then `usage.cost_details`."""
    if not isinstance(usage, dict):
        return None
    raw_cost = usage.get("cost")
    if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
        return float(raw_cost)
    details = usage.get("cost_details")
    if not isinstance(details, dict):
        return None
    parts = [
        _as_float(details.get("upstream_inference_prompt_cost")),
        _as_float(details.get("upstream_inference_completions_cost")),
        _as_float(details.get("server_tool_cost")),
    ]
    known = [p for p in parts if p is not None]
    if known:
        return float(sum(known))
    return _as_float(details.get("upstream_inference_cost"))


def _http_get_json(url: str, *, timeout_s: float) -> Any | None:
    req = urllib.request.Request(url, headers={"User-Agent": "semantic-ring-0-pricing"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return None


def fetch_openrouter_pricing(model: str, *, timeout_s: float = 10.0) -> dict[str, Any] | None:
    """Fetch and cache OpenRouter pricing metadata for `model`.

    Returns `None` when offline, unreachable, or unparsable. Does not guess.
    """
    slug = str(model or "").strip()
    if not slug:
        return None
    with _CACHE_LOCK:
        if slug in _PRICING_CACHE:
            return _PRICING_CACHE[slug]
    encoded = urllib.parse.quote(slug, safe="/:")
    parsed = parse_openrouter_endpoints_payload(
        _http_get_json(OPENROUTER_ENDPOINTS_URL.format(model=encoded), timeout_s=timeout_s)
    )
    if parsed is None:
        parsed = parse_openrouter_models_payload(
            _http_get_json(OPENROUTER_MODELS_URL, timeout_s=timeout_s),
            slug,
        )
    with _CACHE_LOCK:
        _PRICING_CACHE[slug] = parsed
    return parsed


def clear_pricing_cache() -> None:
    with _CACHE_LOCK:
        _PRICING_CACHE.clear()


def estimate_openrouter_cost_usd(
    model: str,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
    regular: bool = False,
    timeout_s: float = 10.0,
) -> float | None:
    """Estimate USD spend from live metadata.

    When a model has multiple endpoints with different rates, the estimate is
    unknown (`None`) because routing is not known in advance.
    """
    meta = fetch_openrouter_pricing(model, timeout_s=timeout_s)
    if not meta:
        return None
    endpoints = meta.get("endpoints") or []
    rates: list[tuple[float, float, float]] = []
    for ep in endpoints:
        prompt = ep.get("regular_prompt") if regular else ep.get("prompt")
        completion = ep.get("regular_completion") if regular else ep.get("completion")
        cache_read = ep.get("regular_input_cache_read") if regular else ep.get("input_cache_read")
        if prompt is None or completion is None:
            continue
        rates.append((float(prompt), float(completion), float(cache_read or 0.0)))
    if not rates:
        return None
    unique = {(round(p, 16), round(c, 16), round(k, 16)) for p, c, k in rates}
    if len(unique) != 1:
        return None
    prompt_rate, completion_rate, cache_rate = rates[0]
    cached = max(0, int(cached_tokens))
    prompt = max(0, int(prompt_tokens))
    uncached = max(0, prompt - cached)
    completion = max(0, int(completion_tokens))
    return (uncached * prompt_rate) + (cached * cache_rate) + (completion * completion_rate)
