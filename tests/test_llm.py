"""Tests for LLM JSON parsing, provider auto-detection, and HTTP adapters."""

from __future__ import annotations

import httpx
import pytest
import respx

from assay.config import load_env_files
from assay.llm import NoProviderConfiguredError, create_llm_client
from assay.llm.anthropic import AnthropicClient
from assay.llm.base import extract_json_object
from assay.llm.gemini import GeminiClient
from assay.llm.openai_compat import OpenAICompatClient


def test_extract_json_object_handles_plain_fenced_and_wrapped() -> None:
    assert extract_json_object('{"verdict": "GO"}') == {"verdict": "GO"}
    assert extract_json_object('```json\n{"verdict": "SKIP"}\n```') == {"verdict": "SKIP"}
    assert extract_json_object('Here is the result:\n{"verdict": "MAYBE"}\nThanks!') == {"verdict": "MAYBE"}


def test_provider_auto_detection_precedence(monkeypatch) -> None:
    for var in (
        "ASSAY_PROVIDER",
        "ASSAY_MODEL",
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ZAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OLLAMA_HOST",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(NoProviderConfiguredError, match="--no-llm"):
        create_llm_client()

    monkeypatch.setenv("ZAI_API_KEY", "test-zai")
    cz = create_llm_client()
    assert cz.provider == "zai"
    assert cz.model == "glm-4.7"

    monkeypatch.setenv("GEMINI_API_KEY", "test-gem")
    c1 = create_llm_client()
    assert c1.provider == "gemini"

    monkeypatch.setenv("OPENAI_API_KEY", "test-oai")
    c2 = create_llm_client()
    assert c2.provider == "openai"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-ant")
    c3 = create_llm_client()
    assert c3.provider == "anthropic"

    monkeypatch.setenv("LLM_API_KEY", "test-custom")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.z.ai/api/paas/v4")
    monkeypatch.setenv("LLM_MODEL", "glm-4.7")
    cc = create_llm_client()
    assert cc.provider == "custom"
    assert cc.model == "glm-4.7"

    c4 = create_llm_client(provider="ollama", model="qwen2.5:14b")
    assert c4.provider == "ollama"
    assert c4.model == "qwen2.5:14b"


@respx.mock
def test_anthropic_openai_and_gemini_adapters() -> None:
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json={"content": [{"type": "text", "text": '{"ok": "ant"}'}]})
    )
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": '{"ok": "oai"}'}}]}
        )
    )
    gem_route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"ok": "gem"}'}]}}]},
        )
    )

    with httpx.Client() as http:
        assert AnthropicClient("k", http_client=http).complete_json("s", "u") == {"ok": "ant"}
        assert (
            OpenAICompatClient(
                provider="openai",
                api_key="k",
                model="gpt-4.1-mini",
                base_url="https://api.openai.com/v1",
                http_client=http,
            ).complete_json("s", "u", reasoning_effort="low")
            == {"ok": "oai"}
        )
        assert GeminiClient("secret-gem-key", http_client=http).complete_json("s", "u") == {"ok": "gem"}

    # Verify Gemini passes API key in header rather than URL query string
    assert gem_route.calls[0].request.headers["x-goog-api-key"] == "secret-gem-key"
    assert "key=" not in str(gem_route.calls[0].request.url)


@respx.mock
def test_openai_compat_streams_sse_with_reasoning_chunks() -> None:
    sse_body = "\n".join(
        [
            'data: {"choices":[{"delta":{"role":"assistant","reasoning_content":"step 1..."}}]}',
            'data: {"choices":[{"delta":{"reasoning_content":"step 2..."}}]}',
            'data: {"choices":[{"delta":{"content":"{\\"verdict\\": "}}]}',
            'data: {"choices":[{"delta":{"content":"\\"GO\\"}"}}]}',
            "data: [DONE]",
            "",
        ]
    )
    route = respx.post("https://api.z.ai/api/paas/v4/chat/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse_body,
        )
    )

    with httpx.Client() as http:
        client = OpenAICompatClient(
            provider="custom",
            api_key="k",
            model="glm-5.3-flash",
            base_url="https://api.z.ai/api/paas/v4",
            http_client=http,
        )
        result = client.complete_json("sys", "usr", reasoning_effort="low")

    assert result == {"verdict": "GO"}
    import json

    sent_body = json.loads(route.calls[0].request.content)
    assert sent_body["stream"] is True
    assert sent_body["reasoning_effort"] == "low"


@respx.mock
def test_openai_compat_skips_reasoning_effort_for_non_reasoning_models(monkeypatch) -> None:
    import json

    monkeypatch.delenv("ASSAY_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    route = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": 1}'}}]})
    )

    with httpx.Client() as http:
        client = OpenAICompatClient(
            provider="openai",
            api_key="k",
            model="gpt-4.1-mini",
            base_url="https://api.openai.com/v1",
            http_client=http,
        )
        assert client.complete_json("sys", "usr", reasoning_effort="low") == {"ok": 1}

    sent_body = json.loads(route.calls[0].request.content)
    assert "reasoning_effort" not in sent_body
    assert sent_body["response_format"] == {"type": "json_object"}


def test_load_env_files_precedence(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-shell")

    cwd_dir = tmp_path / "repo"
    home_dir = tmp_path / "home_assay"
    cwd_dir.mkdir()
    home_dir.mkdir()

    (cwd_dir / ".env").write_text(
        '# comment\nANTHROPIC_API_KEY="from-local"\nexport OPENAI_API_KEY=from-local\n',
        encoding="utf-8",
    )
    (home_dir / ".env").write_text(
        "OPENAI_API_KEY=from-home\nGEMINI_API_KEY='from-home'\n",
        encoding="utf-8",
    )

    loaded = load_env_files(cwd=cwd_dir, home_dir=home_dir)
    assert len(loaded) == 2

    import os

    assert os.environ["ANTHROPIC_API_KEY"] == "from-shell"
    assert os.environ["OPENAI_API_KEY"] == "from-local"
    assert os.environ["GEMINI_API_KEY"] == "from-home"
