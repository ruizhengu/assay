"""Common LLM client protocol, HTTP helper, error types, and resilient JSON extraction."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, Protocol

import httpx


class LLMError(RuntimeError):
    """Raised when an LLM API call fails or returns unusable output."""


class NoProviderConfiguredError(LLMError):
    """Raised when no BYO API key or local provider is configured."""


class LLMClient(Protocol):
    provider: str
    model: str

    def complete_json(
        self,
        system: str,
        user: str,
        *,
        reasoning_effort: str | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]: ...


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def post_json(
    url: str,
    *,
    provider_label: str,
    json_body: dict[str, Any],
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    timeout: float = 60.0,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Execute a JSON POST request with consistent timeout, cleanup, and error handling."""
    owns = http_client is None
    client = http_client or httpx.Client(timeout=timeout)
    try:
        resp = client.post(url, headers=headers, params=params, json=json_body)
        if not resp.is_success:
            raise LLMError(f"{provider_label} API error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        if not isinstance(data, dict):
            raise LLMError(f"{provider_label} returned a non-object JSON payload.")
        return data
    except httpx.HTTPError as exc:
        raise LLMError(f"{provider_label} network error: {exc}") from exc
    finally:
        if owns:
            client.close()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, stripping markdown fences if present."""
    text = raw_text.strip()
    if not text:
        raise LLMError("Model returned an empty response.")

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise LLMError(f"Model returned malformed JSON: {exc}") from exc

    raise LLMError("Model response did not contain a valid JSON object.")
