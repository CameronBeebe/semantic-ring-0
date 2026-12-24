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
from datetime import UTC, datetime
from typing import Any

OPENROUTER_ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/{model}/endpoints"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
TYPESAFE_PRICING_URL = "https://typesafe.ai/pricing"
PRICING_RERUN_NOTE = (
    "Re-running calculates with current API pricing; if discounted when run, "
    "regular list price is reported alongside billed cost."
)
JEV_PRICING_NOTE = (
    "Documented TypeSafe list rate (https://typesafe.ai/pricing); "
    "TypeSafe API does not return USD pricing metadata."
)

_CACHE_LOCK = threading.Lock()
_PRICING_CACHE: dict[str, dict[str, Any] | None] = {}
_PRICING_FETCHED_UTC: dict[str, str] = {}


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
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError, ValueError, AssertionError):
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
    fetched_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _CACHE_LOCK:
        _PRICING_CACHE[slug] = parsed
        _PRICING_FETCHED_UTC[slug] = fetched_utc
    return parsed


def pricing_fetched_utc(model: str) -> str | None:
    slug = str(model or "").strip()
    with _CACHE_LOCK:
        return _PRICING_FETCHED_UTC.get(slug)


def clear_pricing_cache() -> None:
    with _CACHE_LOCK:
        _PRICING_CACHE.clear()
        _PRICING_FETCHED_UTC.clear()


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


def _usd_per_mtok(per_token: float | None) -> float | None:
    if per_token is None:
        return None
    return float(per_token) * 1_000_000.0


def _norm_label(value: Any) -> str:
    return str(value or "").strip().lower()


def public_endpoint_rates(endpoint: dict[str, Any]) -> dict[str, Any]:
    """Serialize one endpoint's promo and regular per-million-token rates."""
    return {
        "provider_name": endpoint.get("provider_name"),
        "tag": endpoint.get("tag"),
        "discount": endpoint.get("discount"),
        "promo_prompt_usd_per_mtok": _usd_per_mtok(endpoint.get("prompt")),
        "promo_completion_usd_per_mtok": _usd_per_mtok(endpoint.get("completion")),
        "promo_input_cache_read_usd_per_mtok": _usd_per_mtok(endpoint.get("input_cache_read")),
        "regular_prompt_usd_per_mtok": _usd_per_mtok(endpoint.get("regular_prompt")),
        "regular_completion_usd_per_mtok": _usd_per_mtok(endpoint.get("regular_completion")),
        "regular_input_cache_read_usd_per_mtok": _usd_per_mtok(endpoint.get("regular_input_cache_read")),
    }


def match_openrouter_endpoints(
    endpoints: list[dict[str, Any]],
    *,
    resolved_provider: str | None = None,
    resolved_endpoint_tag: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Match returned endpoints to a resolved provider/tag without guessing.

    A provider name such as ``Mistral`` can cover both Contributor and ZDR
    endpoints. When more than one endpoint still matches, every candidate is
    returned so callers do not silently apply one endpoint's rates to another.
    """
    rows = [ep for ep in endpoints if isinstance(ep, dict)]
    tag = _norm_label(resolved_endpoint_tag)
    if tag:
        tagged = [
            ep
            for ep in rows
            if _norm_label(ep.get("tag")) == tag or tag in _norm_label(ep.get("tag"))
        ]
        if tagged:
            return tagged, "tag" if len(tagged) == 1 else "ambiguous_tag"
    provider = _norm_label(resolved_provider)
    if provider:
        matched = [
            ep
            for ep in rows
            if _norm_label(ep.get("provider_name")) == provider
            or provider in _norm_label(ep.get("tag"))
            or provider in _norm_label(ep.get("provider_name"))
        ]
        if matched:
            return matched, "provider" if len(matched) == 1 else "ambiguous_provider"
    return rows, "unmatched"


def _shared_discount(endpoints: list[dict[str, Any]]) -> float | None:
    discounts = {ep.get("discount") for ep in endpoints}
    if len(discounts) != 1:
        return None
    value = next(iter(discounts))
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _copy_rates(record: dict[str, Any], endpoint: dict[str, Any] | None) -> None:
    public = public_endpoint_rates(endpoint) if endpoint else {}
    record["discount"] = public.get("discount")
    record["promo_prompt_usd_per_mtok"] = public.get("promo_prompt_usd_per_mtok")
    record["promo_completion_usd_per_mtok"] = public.get("promo_completion_usd_per_mtok")
    record["promo_input_cache_read_usd_per_mtok"] = public.get("promo_input_cache_read_usd_per_mtok")
    record["regular_prompt_usd_per_mtok"] = public.get("regular_prompt_usd_per_mtok")
    record["regular_completion_usd_per_mtok"] = public.get("regular_completion_usd_per_mtok")
    record["regular_input_cache_read_usd_per_mtok"] = public.get("regular_input_cache_read_usd_per_mtok")


def build_run_pricing_record(
    *,
    model: str,
    billed_cost_usd: float | None,
    backend: str | None = None,
    resolved_provider: str | None = None,
    resolved_endpoint_tag: str | None = None,
    jev_usd_per_mtok: float = 0.042,
    timeout_s: float = 10.0,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    cached_tokens: int = 0,
) -> dict[str, Any]:
    """Build the pricing block written into manifests, summaries, and stdout.

    Live OpenRouter metadata is fetched when reachable. Failed lookups record
    ``pricing_unavailable_reason`` and never treat promo rates as regular list
    prices. Mock-backend runs still attempt the public metadata fetch because
    outer OpenRouter calls can still bill; tests stub that fetch offline.
    """
    record: dict[str, Any] = {
        "pricing_source": None,
        "pricing_fetched_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pricing_model": model,
        "resolved_provider": resolved_provider,
        "resolved_endpoint": None,
        "endpoint_match": None,
        "returned_endpoints": [],
        "discount": None,
        "promo_prompt_usd_per_mtok": None,
        "promo_completion_usd_per_mtok": None,
        "promo_input_cache_read_usd_per_mtok": None,
        "regular_prompt_usd_per_mtok": None,
        "regular_completion_usd_per_mtok": None,
        "regular_input_cache_read_usd_per_mtok": None,
        "billed_cost_usd": None if billed_cost_usd is None else round(float(billed_cost_usd), 8),
        "regular_list_cost_usd": None,
        "estimated_promo_cost_usd": None,
        "estimated_regular_cost_usd": None,
        "pricing_note": PRICING_RERUN_NOTE,
        "jev_pricing_usd_per_mtok": float(jev_usd_per_mtok),
        "jev_pricing_source": TYPESAFE_PRICING_URL,
        "jev_pricing_note": JEV_PRICING_NOTE,
        "pricing_unavailable_reason": None,
    }
    try:
        meta = fetch_openrouter_pricing(model, timeout_s=timeout_s)
    except Exception as exc:  # noqa: BLE001
        record["pricing_unavailable_reason"] = f"pricing_fetch_failed:{type(exc).__name__}"
        return record
    fetched = pricing_fetched_utc(model)
    if fetched:
        record["pricing_fetched_utc"] = fetched
    if not meta:
        if str(backend or "").strip().lower() == "mock":
            record["pricing_unavailable_reason"] = "backend_mock"
        else:
            record["pricing_unavailable_reason"] = "openrouter_pricing_unreachable"
        return record
    if prompt_tokens is not None and completion_tokens is not None:
        promo_est = estimate_openrouter_cost_usd(
            model,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            cached_tokens=int(cached_tokens),
            regular=False,
            timeout_s=timeout_s,
        )
        regular_est = estimate_openrouter_cost_usd(
            model,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            cached_tokens=int(cached_tokens),
            regular=True,
            timeout_s=timeout_s,
        )
        record["estimated_promo_cost_usd"] = None if promo_est is None else round(float(promo_est), 8)
        record["estimated_regular_cost_usd"] = None if regular_est is None else round(float(regular_est), 8)
    endpoints = [ep for ep in (meta.get("endpoints") or []) if isinstance(ep, dict)]
    record["pricing_source"] = "openrouter_endpoints"
    record["returned_endpoints"] = [public_endpoint_rates(ep) for ep in endpoints]
    matched, match_kind = match_openrouter_endpoints(
        endpoints,
        resolved_provider=resolved_provider,
        resolved_endpoint_tag=resolved_endpoint_tag,
    )
    record["endpoint_match"] = match_kind
    if len(matched) == 1:
        chosen = matched[0]
        record["resolved_endpoint"] = {
            "provider_name": chosen.get("provider_name"),
            "tag": chosen.get("tag"),
        }
        _copy_rates(record, chosen)
        record["regular_list_cost_usd"] = billed_cost_to_regular(
            record["billed_cost_usd"], chosen.get("discount")
        )
        if record["regular_list_cost_usd"] is not None:
            record["regular_list_cost_usd"] = round(float(record["regular_list_cost_usd"]), 8)
        return record
    record["resolved_endpoint"] = None
    shared = _shared_discount(matched or endpoints)
    record["discount"] = shared
    if shared is not None:
        record["regular_list_cost_usd"] = billed_cost_to_regular(record["billed_cost_usd"], shared)
        if record["regular_list_cost_usd"] is not None:
            record["regular_list_cost_usd"] = round(float(record["regular_list_cost_usd"]), 8)
    return record


def apply_pricing_fields(target: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    target.update(record)
    return target


def format_pricing_line(record: dict[str, Any]) -> str:
    endpoint = record.get("resolved_endpoint")
    if isinstance(endpoint, dict):
        endpoint_label = endpoint.get("tag") or endpoint.get("provider_name") or "matched"
    elif record.get("returned_endpoints"):
        endpoint_label = f"{len(record['returned_endpoints'])} endpoints"
    else:
        endpoint_label = "unavailable"
    billed = record.get("billed_cost_usd")
    regular = record.get("regular_list_cost_usd")
    billed_s = "unknown" if billed is None else f"${float(billed):.6f}"
    regular_s = "unknown" if regular is None else f"${float(regular):.6f}"
    discount = record.get("discount")
    discount_s = "unknown" if discount is None else str(discount)
    reason = record.get("pricing_unavailable_reason")
    extra = f" unavailable={reason}" if reason else ""
    return (
        f"Pricing: source={record.get('pricing_source') or 'unavailable'} "
        f"fetched={record.get('pricing_fetched_utc')} endpoint={endpoint_label} "
        f"discount={discount_s} billed={billed_s} regular_list={regular_s}{extra}"
    )


def print_pricing_line(record: dict[str, Any]) -> None:
    print(format_pricing_line(record), flush=True)


class OpenRouterCallTracker:
    """Wrap a chat function and remember providers returned by OpenRouter."""

    def __init__(self, chat_fn: Any):
        self._chat_fn = chat_fn
        self.providers: list[str] = []
        self.models: list[str] = []
        self.endpoint_tags: list[str] = []

    def __call__(self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        resp = self._chat_fn(model, messages, tools)
        if isinstance(resp, dict):
            provider = resp.get("provider")
            if isinstance(provider, str) and provider.strip():
                self.providers.append(provider.strip())
            used = resp.get("model")
            if isinstance(used, str) and used.strip():
                self.models.append(used.strip())
            for key in ("endpoint", "provider_tag", "tag"):
                value = resp.get(key)
                if isinstance(value, str) and value.strip():
                    self.endpoint_tags.append(value.strip())
        return resp

    def resolved_provider(self) -> str | None:
        unique = list(dict.fromkeys(self.providers))
        return unique[0] if len(unique) == 1 else None

    def resolved_endpoint_tag(self) -> str | None:
        unique = list(dict.fromkeys(self.endpoint_tags))
        return unique[0] if len(unique) == 1 else None


def record_benchmark_pricing(
    out_dir: Any,
    summary: dict[str, Any],
    *,
    model: str,
    backend: str | None,
    billed_cost_usd: float | None,
    tracker: OpenRouterCallTracker | None = None,
    jev_usd_per_mtok: float = 0.042,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    cached_tokens: int = 0,
) -> dict[str, Any]:
    """Write pricing metadata into a benchmark summary, manifest, and stdout."""
    from pathlib import Path

    record = build_run_pricing_record(
        model=model,
        billed_cost_usd=billed_cost_usd,
        backend=backend,
        resolved_provider=None if tracker is None else tracker.resolved_provider(),
        resolved_endpoint_tag=None if tracker is None else tracker.resolved_endpoint_tag(),
        jev_usd_per_mtok=jev_usd_per_mtok,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
    )
    apply_pricing_fields(summary, record)
    rewrite_manifest_pricing(Path(out_dir) / "manifest.json", record)
    print_pricing_line(record)
    return record


def rewrite_manifest_pricing(path: Any, record: dict[str, Any]) -> None:
    """Merge end-of-run pricing into an existing manifest without touching identity."""
    from pathlib import Path

    manifest_path = Path(path)
    if not manifest_path.is_file():
        return
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return
    payload.update(record)
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
