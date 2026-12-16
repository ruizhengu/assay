"""Direct httpx adapter for Anthropic Messages API."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx

from assay.llm.base import extract_json_object, post_json

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-5"


class AnthropicClient:
    provider = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        *,
        base_url: str = "https://api.anthropic.com",
        timeout: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._http = http_client

    def complete_json(
        self,
        system: str,
        user: str,
        *,
        reasoning_effort: str | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        del reasoning_effort, on_progress
        data = post_json(
            f"{self.base_url}/v1/messages",
            provider_label="Anthropic",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json_body={
                "model": self.model,
                "max_tokens": 3200,
                "temperature": 0.2,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            timeout=self.timeout,
            http_client=self._http,
        )
        blocks = data.get("content") or []
        text = "\n".join(
            str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
        )
        return extract_json_object(text)
