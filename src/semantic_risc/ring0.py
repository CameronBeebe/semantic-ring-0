"""Ring-0: the only code allowed to admit an action.

Capabilities are minted here, by the host. Policy deny wins over a capability.
Paths are matched on segment boundaries after `norm_path`, so `notes` does not
cover `notes-secret` and `notes/../secrets` does not stay under `notes`.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Iterable
from typing import Any

from semantic_risc.models import (
    ISA_ACTIONS,
    Capability,
    Policy,
    Ring0Denied,
    StoreError,
    SystemOneRequest,
)
from semantic_risc.ram import norm_path

# Deterministic local Ring-0 content redaction rules applied before wire serialization
# or Tier-2 handoff so accidentally hardcoded secrets inside allowed source files
# never leave the host machine.
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[RING0_REDACTED:PRIVATE_KEY]",
    ),
    (
        "AWS_KEY",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "[RING0_REDACTED:AWS_KEY]",
    ),
    (
        "GITHUB_TOKEN",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        "[RING0_REDACTED:GITHUB_TOKEN]",
    ),
    (
        "SLACK_TOKEN",
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
        "[RING0_REDACTED:SLACK_TOKEN]",
    ),
    (
        "API_KEY",
        re.compile(r"\bsk-(?:or-v1-|proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b"),
        "[RING0_REDACTED:API_KEY]",
    ),
    (
        "BEARER_TOKEN",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b"),
        "Bearer [RING0_REDACTED:BEARER_TOKEN]",
    ),
)


def redact_secrets(text: str) -> tuple[str, int]:
    """Deterministically redact known secret/credential patterns in local Python.

    Returns ``(sanitized_text, redaction_count)``. Runs in Ring-0 with zero model calls.
    """
    total = 0
    out = text
    for _kind, pattern, replacement in SECRET_PATTERNS:
        out, count = pattern.subn(replacement, out)
        total += count
    return out, total


def _redact_obj(value: Any) -> tuple[Any, int]:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        total = 0
        out_list = []
        for item in value:
            sanitized, count = _redact_obj(item)
            out_list.append(sanitized)
            total += count
        return out_list, total
    if isinstance(value, dict):
        total = 0
        out_dict = {}
        for k, v in value.items():
            sanitized, count = _redact_obj(v)
            out_dict[k] = sanitized
            total += count
        return out_dict, total
    return value, 0


def redact_request_secrets(request: SystemOneRequest) -> tuple[SystemOneRequest, int]:
    """Return a wire-safe copy of ``request`` with secret literals redacted in Ring-0."""
    payload = request.model_dump(mode="json", exclude_none=True)
    sanitized_payload, total = _redact_obj(payload)
    if total == 0:
        return request, 0
    return SystemOneRequest.model_validate(sanitized_payload), total


def path_matches(path: str, prefix: str) -> bool:
    try:
        normalized = norm_path(path)
        root = norm_path(prefix)
    except StoreError:
        return False
    return normalized == root or normalized.startswith(root + "/")


class Ring0Gate:
    def __init__(self, policy: Policy) -> None:
        unknown = (set(policy.allow_actions) | set(policy.deny_actions)) - ISA_ACTIONS
        if unknown:
            raise Ring0Denied(f"policy names actions outside the ISA: {sorted(unknown)}")
        self.policy = policy
        # Capabilities actually minted by this gate, kept alive so object
        # identity stays stable. Only these pass check(); a manually built
        # Capability or one minted by a different gate does not.
        self._minted: list[Capability] = []

    def mints(self, capability: Capability) -> bool:
        return any(minted is capability for minted in self._minted)

    def issue(
        self,
        actions: Iterable[str],
        path_prefixes: Iterable[str],
        *,
        capability_id: str | None = None,
    ) -> Capability:
        granted = frozenset(actions)
        unknown = granted - ISA_ACTIONS
        if unknown:
            raise Ring0Denied(f"cannot issue unknown actions: {sorted(unknown)}")
        denied = granted & self.policy.deny_actions
        if denied:
            raise Ring0Denied(f"cannot issue a denied action: {sorted(denied)}")
        if not granted <= self.policy.allow_actions:
            missing = sorted(granted - self.policy.allow_actions)
            raise Ring0Denied(f"policy does not allow {missing}")
        prefixes = tuple(path_prefixes)
        if not prefixes:
            raise Ring0Denied("a capability needs at least one path prefix")
        for prefix in prefixes:
            if any(path_matches(prefix, denied_prefix) for denied_prefix in self.policy.deny_path_prefixes):
                raise Ring0Denied(f"cannot issue a prefix the policy denies: {prefix}")
            if not any(path_matches(prefix, allowed) for allowed in self.policy.allow_path_prefixes):
                raise Ring0Denied(f"cannot issue a prefix outside policy: {prefix}")
        capability = Capability(
            id=capability_id or f"cap_{secrets.token_hex(8)}",
            actions=granted,
            path_prefixes=prefixes,
        )
        self._minted.append(capability)
        return capability

    def check(self, capability: Capability, action: str, path: str | None = None) -> None:
        if not isinstance(capability, Capability):
            raise Ring0Denied("Ring-0 requires a capability object minted by the gate")
        if not self.mints(capability):
            raise Ring0Denied(
                f"capability {capability.id} was not minted by this gate"
            )
        if action not in ISA_ACTIONS:
            raise Ring0Denied(f"unknown action {action}")
        if action in self.policy.deny_actions or action not in self.policy.allow_actions:
            raise Ring0Denied(f"policy denies {action}")
        if action not in capability.actions:
            raise Ring0Denied(f"capability {capability.id} does not grant {action}")
        if path is None:
            return
        try:
            normalized = norm_path(path)
        except StoreError as exc:
            raise Ring0Denied(str(exc)) from exc
        if any(path_matches(normalized, prefix) for prefix in self.policy.deny_path_prefixes):
            raise Ring0Denied(f"policy denies path {normalized}")
        if not any(path_matches(normalized, prefix) for prefix in self.policy.allow_path_prefixes):
            raise Ring0Denied(f"path {normalized} is outside policy")
        if not any(path_matches(normalized, prefix) for prefix in capability.path_prefixes):
            raise Ring0Denied(f"path {normalized} is outside capability {capability.id}")
