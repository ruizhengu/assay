"""Direct httpx adapter for Google Gemini generateContent API."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx

from assay.llm.base import LLMError, extract_json_object, post_json

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class GeminiClient:
    provider = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        *,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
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
            f"{self.base_url}/models/{self.model}:generateContent",
            provider_label="Gemini",
            headers={"x-goog-api-key": self.api_key, "content-type": "application/json"},
            json_body={
                "system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "responseMimeType": "application/json",
                },
            },
            timeout=self.timeout,
            http_client=self._http,
        )
        candidates = data.get("candidates") or []
        if not candidates or not isinstance(candidates[0], dict):
            raise LLMError("Gemini returned no candidates.")
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        text = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
        return extract_json_object(text)
