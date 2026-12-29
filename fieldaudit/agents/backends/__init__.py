"""Provider backend factory and public backend exports."""

from __future__ import annotations

import os

from fieldaudit.agents.backends.base import (
    LLMBackend,
    RawCompletion,
    TurnTelemetry,
    compact_tool_reference,
    extract_json_object,
    load_local_api_keys,
)
from fieldaudit.agents.backends.gemini import GeminiBackend
from fieldaudit.agents.backends.openai_compat import OpenRouterBackend
from fieldaudit.agents.backends.resilience import (
    DailyQuotaError,
    RateLimitInfo,
    classify_rate_limit,
    is_tiny_model,
    ollama_model_profile,
)
from fieldaudit.constants import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_NVIDIA_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    GEMINI_KEY_PREFIXES,
    GROQ_BASE_URL,
    GROQ_KEY_PREFIXES,
    LLM_CLIENT,
    NVIDIA_BASE_URL,
    NVIDIA_KEY_PREFIXES,
    OLLAMA_BASE_URL,
    OPENROUTER_KEY_PREFIXES,
    LLMProvider,
)


def default_model_for_provider(provider: LLMProvider) -> str:
    if provider == LLMProvider.GEMINI:
        return DEFAULT_GEMINI_MODEL
    if provider == LLMProvider.NVIDIA:
        return DEFAULT_NVIDIA_MODEL
    if provider == LLMProvider.GROQ:
        return DEFAULT_GROQ_MODEL
    if provider == LLMProvider.OLLAMA:
        return DEFAULT_OLLAMA_MODEL
    return DEFAULT_OPENROUTER_MODEL


def create_backend(
    provider: LLMProvider,
    model: str | None,
    *,
    temperature: float,
    explicit_cache: bool,
    enable_free_fallback: bool,
    use_native_tools: bool = True,
) -> LLMBackend:
    """Instantiate the configured provider backend with credentials and serving profile."""
    if provider == LLMProvider.OLLAMA:
        chosen = model or DEFAULT_OLLAMA_MODEL
        profile = ollama_model_profile(chosen)
        return OpenRouterBackend(
            chosen,
            ["ollama"],
            temperature=temperature,
            base_url=os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL),
            enable_free_fallback=False,
            use_native_tools=use_native_tools and profile["use_native_tools"],
            min_call_interval_s=0.0,
            max_tokens=profile["max_tokens"],
            pool_name="ollama",
            cache_mode=profile["cache_mode"],
        )

    if provider == LLMProvider.GROQ:
        keys = load_local_api_keys(GROQ_KEY_PREFIXES)
        if not keys:
            raise RuntimeError("Missing GROQ_API_KEY in environment or local .env.")
        return OpenRouterBackend(
            model or DEFAULT_GROQ_MODEL,
            keys,
            temperature=temperature,
            base_url=os.environ.get("GROQ_BASE_URL", GROQ_BASE_URL),
            enable_free_fallback=False,
            use_native_tools=use_native_tools,
            min_call_interval_s=LLM_CLIENT.groq_min_interval_s,
            max_tokens=LLM_CLIENT.groq_max_tokens,
            pool_name="groq",
            cache_mode="groq",
        )

    if provider == LLMProvider.NVIDIA:
        keys = load_local_api_keys(NVIDIA_KEY_PREFIXES)
        if not keys:
            raise RuntimeError("Missing NVIDIA_NIM_API_KEY in environment or local .env.")
        return OpenRouterBackend(
            model or DEFAULT_NVIDIA_MODEL,
            keys,
            temperature=temperature,
            base_url=os.environ.get("NVIDIA_NIM_BASE_URL", NVIDIA_BASE_URL),
            enable_free_fallback=False,
            use_native_tools=use_native_tools,
            min_call_interval_s=LLM_CLIENT.nvidia_min_interval_s,
            max_tokens=LLM_CLIENT.nvidia_max_tokens,
            pool_name="nvidia",
            cache_mode="nvidia_nim",
        )

    prefixes, default_model, key_hint = (
        (GEMINI_KEY_PREFIXES, DEFAULT_GEMINI_MODEL, "GEMINI_API_KEY")
        if provider == LLMProvider.GEMINI
        else (OPENROUTER_KEY_PREFIXES, DEFAULT_OPENROUTER_MODEL, "OPENROUTER_API_KEY")
    )
    keys = load_local_api_keys(prefixes)
    if not keys:
        raise RuntimeError(f"Missing {key_hint} in environment or local .env.")
    if provider == LLMProvider.GEMINI:
        return GeminiBackend(
            model or default_model,
            keys,
            temperature=temperature,
            explicit_cache=explicit_cache,
            use_native_tools=use_native_tools,
        )
    return OpenRouterBackend(
        model or default_model,
        keys,
        temperature=temperature,
        enable_free_fallback=enable_free_fallback,
        use_native_tools=use_native_tools,
    )


__all__ = [
    "DailyQuotaError",
    "GeminiBackend",
    "LLMBackend",
    "OpenRouterBackend",
    "RateLimitInfo",
    "RawCompletion",
    "TurnTelemetry",
    "classify_rate_limit",
    "compact_tool_reference",
    "create_backend",
    "default_model_for_provider",
    "extract_json_object",
    "is_tiny_model",
    "load_local_api_keys",
]
