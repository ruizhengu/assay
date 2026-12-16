"""BYO-key LLM provider registry, auto-detection, and factory."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

from assay.llm.anthropic import DEFAULT_ANTHROPIC_MODEL, AnthropicClient
from assay.llm.base import LLMClient, LLMError, NoProviderConfiguredError
from assay.llm.gemini import DEFAULT_GEMINI_MODEL, GeminiClient
from assay.llm.openai_compat import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    OpenAICompatClient,
)


@dataclass(frozen=True)
class ProviderInfo:
    provider: str
    env_var: str
    configured: bool
    default_model: str


@dataclass(frozen=True)
class _ProviderSpec:
    name: str
    env_vars: tuple[str, ...]
    env_label: str
    default_model: str
    build: Callable[[str | None, str], LLMClient]
    requires_key: bool = True
    extra_required_vars: tuple[str, ...] = ()
    model_env_var: str | None = None


def _build_ollama(_env_val: str | None, model: str) -> LLMClient:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    base_url = host if host.endswith("/v1") else f"{host}/v1"
    return OpenAICompatClient(provider="ollama", api_key=None, model=model, base_url=base_url)


def _build_custom(key: str | None, model: str) -> LLMClient:
    base_url = (os.environ.get("LLM_BASE_URL") or "").strip()
    if not base_url:
        raise NoProviderConfiguredError("LLM_BASE_URL must be set when using the 'custom' provider.")
    return OpenAICompatClient(
        provider="custom",
        api_key=key,
        model=model,
        base_url=base_url,
    )


def _build_zai(key: str | None, model: str) -> LLMClient:
    base_url = os.environ.get("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4")
    return OpenAICompatClient(
        provider="zai",
        api_key=key,
        model=model,
        base_url=base_url,
    )


DEFAULT_ZAI_MODEL = "glm-4.7"

_PROVIDER_SPECS: tuple[_ProviderSpec, ...] = (
    _ProviderSpec(
        name="custom",
        env_vars=("LLM_API_KEY",),
        env_label="LLM_API_KEY + LLM_BASE_URL",
        default_model=DEFAULT_OPENAI_MODEL,
        build=_build_custom,
        extra_required_vars=("LLM_BASE_URL",),
        model_env_var="LLM_MODEL",
    ),
    _ProviderSpec(
        name="anthropic",
        env_vars=("ANTHROPIC_API_KEY",),
        env_label="ANTHROPIC_API_KEY",
        default_model=DEFAULT_ANTHROPIC_MODEL,
        build=lambda key, model: AnthropicClient(api_key=key or "", model=model),
    ),
    _ProviderSpec(
        name="openai",
        env_vars=("OPENAI_API_KEY",),
        env_label="OPENAI_API_KEY",
        default_model=DEFAULT_OPENAI_MODEL,
        build=lambda key, model: OpenAICompatClient(
            provider="openai",
            api_key=key,
            model=model,
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        ),
    ),
    _ProviderSpec(
        name="gemini",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        env_label="GEMINI_API_KEY / GOOGLE_API_KEY",
        default_model=DEFAULT_GEMINI_MODEL,
        build=lambda key, model: GeminiClient(api_key=key or "", model=model),
    ),
    _ProviderSpec(
        name="zai",
        env_vars=("ZAI_API_KEY",),
        env_label="ZAI_API_KEY",
        default_model=DEFAULT_ZAI_MODEL,
        build=_build_zai,
    ),
    _ProviderSpec(
        name="openrouter",
        env_vars=("OPENROUTER_API_KEY",),
        env_label="OPENROUTER_API_KEY",
        default_model=DEFAULT_OPENROUTER_MODEL,
        build=lambda key, model: OpenAICompatClient(
            provider="openrouter",
            api_key=key,
            model=model,
            base_url="https://openrouter.ai/api/v1",
            extra_headers={"HTTP-Referer": "https://github.com/ruizhengu/assay", "X-Title": "assay"},
        ),
    ),
    _ProviderSpec(
        name="ollama",
        env_vars=("OLLAMA_HOST",),
        env_label="OLLAMA_HOST (local)",
        default_model=DEFAULT_OLLAMA_MODEL,
        build=_build_ollama,
        requires_key=False,
    ),
)

_SPEC_BY_NAME: dict[str, _ProviderSpec] = {spec.name: spec for spec in _PROVIDER_SPECS}


def _first_env(env_vars: tuple[str, ...]) -> str | None:
    for var in env_vars:
        val = os.environ.get(var)
        if val:
            return val
    return None


def _is_spec_configured(spec: _ProviderSpec) -> bool:
    return _first_env(spec.env_vars) is not None and all(
        bool(os.environ.get(var)) for var in spec.extra_required_vars
    )


def _effective_default_model(spec: _ProviderSpec) -> str:
    if spec.model_env_var and os.environ.get(spec.model_env_var):
        return os.environ[spec.model_env_var]
    return spec.default_model


def list_provider_status() -> list[ProviderInfo]:
    return [
        ProviderInfo(
            provider=spec.name,
            env_var=spec.env_label,
            configured=_is_spec_configured(spec),
            default_model=_effective_default_model(spec),
        )
        for spec in _PROVIDER_SPECS
    ]


def create_llm_client(
    provider: str | None = None,
    model: str | None = None,
) -> LLMClient:
    """Create an LLM client from explicit args or auto-detected environment variables."""
    chosen = (provider or os.environ.get("ASSAY_PROVIDER") or "").strip().lower() or None
    model_override = model or os.environ.get("ASSAY_MODEL")

    if chosen is None:
        for spec in _PROVIDER_SPECS:
            if _is_spec_configured(spec):
                key = _first_env(spec.env_vars)
                return spec.build(key, model_override or _effective_default_model(spec))
        raise NoProviderConfiguredError(
            "No LLM API key found in your environment or .env.\n"
            "Set one of: LLM_API_KEY + LLM_BASE_URL, ANTHROPIC_API_KEY, OPENAI_API_KEY, "
            "GEMINI_API_KEY, ZAI_API_KEY, OPENROUTER_API_KEY (or pass --provider ollama).\n"
            "Or run deterministic BS checks right now with: --no-llm"
        )

    spec = _SPEC_BY_NAME.get(chosen)
    if spec is None:
        supported = ", ".join(_SPEC_BY_NAME)
        raise LLMError(f"Unsupported provider '{chosen}'. Choose from: {supported}.")

    key = _first_env(spec.env_vars)
    if spec.requires_key and not key:
        raise NoProviderConfiguredError(f"{spec.env_label} is not set.")

    return spec.build(key, model_override or _effective_default_model(spec))


__all__ = [
    "LLMClient",
    "LLMError",
    "NoProviderConfiguredError",
    "ProviderInfo",
    "create_llm_client",
    "list_provider_status",
]
