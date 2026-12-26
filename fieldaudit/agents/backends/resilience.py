"""Free-tier workarounds, key/model rotation, local-serving quirks, and 400 degradation policies.

Isolated here so production provider clients (openai_compat.py, gemini.py) and LLMAgent remain clean.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any

from fieldaudit.constants import LLM_CLIENT, OPENROUTER_FREE_FALLBACKS
from fieldaudit.logging import get_logger

logger = get_logger("agents.resilience")


class KeyRing:
    """Sequential API key pool supporting optional rotation or single-key locking."""

    def __init__(self, keys: list[str], *, rotate: bool = True) -> None:
        self._keys = list(keys) if rotate else list(keys[:1])
        self._idx = 0

    @property
    def current(self) -> str:
        return self._keys[self._idx]

    def __len__(self) -> int:
        return len(self._keys)

    def rotate(self) -> str | None:
        if self._idx + 1 >= len(self._keys):
            return None
        self._idx += 1
        return self._keys[self._idx]

    def reset(self) -> str:
        self._idx = 0
        return self._keys[0]


class FreeModelFallback:
    """Fallback pool for OpenRouter ':free' endpoints that experience transient capacity drops."""

    def __init__(self, model: str, *, enabled: bool = True) -> None:
        self._models = (
            [model, *(m for m in OPENROUTER_FREE_FALLBACKS if m != model)]
            if (enabled and model.endswith(":free"))
            else [model]
        )
        self._idx = 0

    @property
    def current(self) -> str:
        return self._models[self._idx]

    def __len__(self) -> int:
        return len(self._models)

    def rotate(self) -> str | None:
        if self._idx + 1 >= len(self._models):
            return None
        self._idx += 1
        logger.warning("Fallback to OpenRouter model %s", self._models[self._idx])
        return self._models[self._idx]


class CallPacer:
    """Minimum inter-request spacing to stay cleanly beneath free-tier RPM limits."""

    def __init__(self, min_interval_s: float) -> None:
        self._min_interval_s = max(0.0, float(min_interval_s))
        self._last_ts = 0.0

    def wait_turn(self) -> None:
        if self._min_interval_s > 0.0 and self._last_ts > 0.0:
            gap = self._min_interval_s - (time.perf_counter() - self._last_ts)
            if gap > 0.0:
                time.sleep(gap)
        self._last_ts = time.perf_counter()


@dataclass
class CompatFlags:
    """Feature flags degraded gracefully when a free/local endpoint rejects optional parameters."""

    native_tools: bool = True
    parallel_tool_calls: bool = True
    response_format: bool = True
    thinking: bool = True


def is_tiny_model(model_name: str) -> bool:
    """Match genuine <=2B parameter tags without misclassifying 12B, 32B, or 72B models."""
    return bool(re.search(r"(?:^|[:\-_/])(?:0\.5|1|1\.5|2)b(?:$|[^0-9a-z])", model_name.lower()))


def ollama_model_profile(model_name: str) -> dict[str, Any]:
    """Return local Ollama serving overrides (tiny-model JSON mode, token caps, history window)."""
    tiny = is_tiny_model(model_name)
    max_tokens = (
        LLM_CLIENT.ollama_tiny_max_tokens
        if tiny
        else (LLM_CLIENT.ollama_qwen3_max_tokens if "qwen3" in model_name.lower() else LLM_CLIENT.ollama_max_tokens)
    )
    return {
        "use_native_tools": not tiny,
        "max_tokens": max_tokens,
        "max_history_messages": LLM_CLIENT.tiny_model_max_history if tiny else None,
        "cache_mode": "local_ollama_kv" if tiny else "ollama_gpu_kv",
    }


def apply_local_serving_kwargs(kwargs: dict[str, Any], base_url: str) -> None:
    """Attach provider-specific body tweaks (OpenRouter usage cost vs. local vLLM no-think flag)."""
    if "openrouter.ai" in base_url:
        kwargs["extra_body"] = {"usage": {"include": True}}
    elif os.environ.get("VLLM_DISABLE_THINKING") == "1":
        kwargs["reasoning_effort"] = "none"
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}


def trim_leading_tool_msgs(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop orphan leading 'tool' messages that lack a preceding assistant tool_call."""
    while msgs and msgs[0].get("role") == "tool":
        msgs = msgs[1:]
    return msgs


def window_history(history: list[dict[str, Any]], max_messages: int | None) -> list[dict[str, Any]]:
    """Cap history for small-context models while preserving Step-0 initial site map."""
    if max_messages and len(history) > max_messages:
        tail = trim_leading_tool_msgs(list(history[-max(2, max_messages - 1):]))
        return [history[0], *tail]
    return trim_leading_tool_msgs(list(history))


def drop_middle_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Drop oldest middle turns after a context-length 400 while preserving system prompt + Step 0."""
    min_msgs = LLM_CLIENT.context_trim_min_msgs
    if len(messages) <= min_msgs:
        return None
    trimmed = [*messages[:2], *trim_leading_tool_msgs(messages[min_msgs:])]
    logger.warning("Trimmed oldest middle turns after context-length 400 (now %d msgs); retrying.", len(trimmed))
    return trimmed


def is_auth_error(msg: str) -> bool:
    return any(tok in msg for tok in LLM_CLIENT.auth_error_tokens)


def is_rate_limit_error(msg: str) -> bool:
    return any(tok in msg for tok in LLM_CLIENT.rate_limit_error_tokens)


def is_transient_error(msg: str) -> bool:
    return any(tok in msg for tok in LLM_CLIENT.transient_error_tokens)


def is_context_length_error(msg: str) -> bool:
    low = msg.lower()
    return any(tok in low for tok in ("context length", "too many tokens", "max_model_len"))


def is_openai_native_tool_rejection(msg: str) -> bool:
    low = msg.lower()
    return ("400" in msg or "tool" in low) and "rate" not in low and "context length" not in low


def is_gemini_native_tool_rejection(msg: str) -> bool:
    low = msg.lower()
    return ("400" in msg or "INVALID_ARGUMENT" in msg) and any(
        tok in low for tok in ("tool", "function", "schema", "thought_signature")
    )
