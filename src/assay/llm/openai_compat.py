"""Direct httpx adapter for OpenAI, OpenRouter, Z.AI, Custom, and Ollama (Chat Completions)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable
from typing import Any

import httpx

from assay.llm.base import LLMError, extract_json_object

DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_OPENROUTER_MODEL = "anthropic/claude-sonnet-4.5"
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"

_REASONING_MODEL_MARKERS = ("glm-", "o1", "o3", "o4", "gpt-5", "deepseek-r1", "qwq", "thinking")


def _supports_default_reasoning_effort(model: str) -> bool:
    low = model.lower()
    return any(marker in low for marker in _REASONING_MODEL_MARKERS)


def _parse_non_stream_content(data: Any, provider: str) -> str:
    if not isinstance(data, dict):
        raise LLMError(f"{provider} returned a non-object JSON payload.")
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise LLMError(f"{provider} returned no completion choices.")
    message = choices[0].get("message") or {}
    return str(message.get("content") or "")


def _collect_sse_lines(
    lines: Iterable[str],
    *,
    on_progress: Callable[[str], None] | None = None,
    start_time: float | None = None,
) -> str:
    """Assemble delta.content from OpenAI-compatible SSE lines while reporting live progress."""
    parts: list[str] = []
    t0 = start_time if start_time is not None else time.perf_counter()
    last_emit = 0.0
    last_phase = ""

    for line in lines:
        if not line or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            evt = json.loads(payload)
        except json.JSONDecodeError:
            continue
        choices = evt.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            continue
        delta = choices[0].get("delta") or {}
        chunk = delta.get("content")
        reasoning = delta.get("reasoning_content")

        if chunk:
            parts.append(str(chunk))
            phase = "Writing card"
        elif reasoning:
            phase = "Thinking"
        else:
            continue

        if on_progress is not None:
            now = time.perf_counter()
            if phase != last_phase or (now - last_emit) >= 1.0:
                on_progress(f"{phase}... ({now - t0:.0f}s)")
                last_phase = phase
                last_emit = now

    return "".join(parts)


class OpenAICompatClient:
    def __init__(
        self,
        *,
        provider: str,
        api_key: str | None,
        model: str,
        base_url: str,
        timeout: float = 60.0,
        extra_headers: dict[str, str] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.provider = provider
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.extra_headers = extra_headers or {}
        self._http = http_client

    def _stream_once(
        self,
        client: httpx.Client,
        headers: dict[str, str],
        body: dict[str, Any],
        *,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[int, str]:
        url = f"{self.base_url}/chat/completions"
        t0 = time.perf_counter()
        with client.stream("POST", url, headers=headers, json=body) as resp:
            if not resp.is_success:
                err_text = resp.read().decode("utf-8", errors="replace")
                return resp.status_code, err_text

            content_type = (resp.headers.get("content-type") or "").lower()
            if "text/event-stream" in content_type:
                return resp.status_code, _collect_sse_lines(
                    resp.iter_lines(), on_progress=on_progress, start_time=t0
                )

            raw_bytes = resp.read()
            text = raw_bytes.decode("utf-8", errors="replace")
            if text.lstrip().startswith("data:"):
                return resp.status_code, _collect_sse_lines(
                    text.splitlines(), on_progress=on_progress, start_time=t0
                )
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise LLMError(f"{self.provider} returned invalid JSON: {exc}") from exc
            return resp.status_code, _parse_non_stream_content(data, self.provider)

    def complete_json(
        self,
        system: str,
        user: str,
        *,
        reasoning_effort: str | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.2,
            "stream": True,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.provider in {"openai", "openrouter", "custom", "zai"}:
            body["response_format"] = {"type": "json_object"}

        # Explicit env override wins; default reasoning_effort only sent to known reasoning models
        env_effort = (
            os.environ.get("ASSAY_REASONING_EFFORT") or os.environ.get("LLM_REASONING_EFFORT") or ""
        ).strip()
        if env_effort:
            body["reasoning_effort"] = env_effort
        elif reasoning_effort and self.provider != "ollama" and _supports_default_reasoning_effort(self.model):
            body["reasoning_effort"] = reasoning_effort

        owns = self._http is None
        http_timeout = httpx.Timeout(connect=20.0, read=self.timeout, write=30.0, pool=20.0)
        client = self._http or httpx.Client(timeout=http_timeout)
        try:
            status, payload = self._stream_once(client, headers, body, on_progress=on_progress)
            # Strip reasoning_effort first on 400 so JSON mode is preserved when possible
            if status == 400 and "reasoning_effort" in body:
                body = {k: v for k, v in body.items() if k != "reasoning_effort"}
                status, payload = self._stream_once(client, headers, body, on_progress=on_progress)
            if status == 400 and "response_format" in body:
                body = {k: v for k, v in body.items() if k != "response_format"}
                status, payload = self._stream_once(client, headers, body, on_progress=on_progress)
            if status >= 400:
                raise LLMError(f"{self.provider} API error ({status}): {payload[:300]}")
        except httpx.HTTPError as exc:
            raise LLMError(f"{self.provider} network error: {exc}") from exc
        finally:
            if owns:
                client.close()

        return extract_json_object(payload)
