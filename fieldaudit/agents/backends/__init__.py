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
from fieldaudit.agents.backends.resilience import is_tiny_model, ollama_model_profile
from fieldaudit.constants import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    GEMINI_KEY_PREFIXES,
    OLLAMA_BASE_URL,
    OPENROUTER_KEY_PREFIXES,
    LLMProvider,
)


def create_backend(
    provider: LLMProvider,
    model: str | None,
    *,
    temperature: float,
    explicit_cache: bool,
    enable_free_fallback: bool,
) -> LLMBackend:
    """Instantiate the configured provider backend with credentials and serving profile."""
    if provider == LLMProvider.OLLAMA:
        chosen = model or DEFAULT_OLLAMA_MODEL
        profile = ollama_model_profile(chosen)
        backend = OpenRouterBackend(
            chosen,
            ["ollama"],
            temperature=temperature,
            base_url=os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL),
            enable_free_fallback=False,
            use_native_tools=profile["use_native_tools"],
            min_call_interval_s=0.0,
            max_tokens=profile["max_tokens"],
            max_history_messages=profile["max_history_messages"],
        )
        backend.cache_mode = profile["cache_mode"]
        return backend

    prefixes, default_model, key_hint = (
        (GEMINI_KEY_PREFIXES, DEFAULT_GEMINI_MODEL, "GEMINI_API_KEY")
        if provider == LLMProvider.GEMINI
        else (OPENROUTER_KEY_PREFIXES, DEFAULT_OPENROUTER_MODEL, "OPENROUTER_API_KEY")
    )
    keys = load_local_api_keys(prefixes)
    if not keys:
        raise RuntimeError(f"Missing {key_hint} in environment or local .env.")
    if provider == LLMProvider.GEMINI:
        return GeminiBackend(model or default_model, keys, temperature=temperature, explicit_cache=explicit_cache)
    return OpenRouterBackend(
        model or default_model,
        keys,
        temperature=temperature,
        enable_free_fallback=enable_free_fallback,
    )


__all__ = [
    "GeminiBackend",
    "LLMBackend",
    "OpenRouterBackend",
    "RawCompletion",
    "TurnTelemetry",
    "compact_tool_reference",
    "create_backend",
    "extract_json_object",
    "is_tiny_model",
    "load_local_api_keys",
]
