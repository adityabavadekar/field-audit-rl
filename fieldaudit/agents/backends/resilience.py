"""Free-tier workarounds, key/model rotation, local-serving quirks, and 400 degradation policies.

Isolated here so production provider clients (openai_compat.py, gemini.py) and LLMAgent remain clean.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

from fieldaudit.constants import LLM_CLIENT, OPENROUTER_FREE_FALLBACKS
from fieldaudit.logging import get_logger

logger = get_logger("agents.resilience")

_POOL_LOCK = threading.Lock()
_POOL_NEXT_IDX: dict[str, int] = {}
_KEY_COOLDOWN_UNTIL: dict[str, float] = {}
_KEY_PACERS: dict[str, "CallPacer"] = {}


def next_pool_start_index(pool_name: str, pool_size: int) -> int:
    """Thread-safe round-robin starting key slot across concurrent workers."""
    if pool_size <= 1:
        return 0
    with _POOL_LOCK:
        idx = _POOL_NEXT_IDX.get(pool_name, 0) % pool_size
        _POOL_NEXT_IDX[pool_name] = (idx + 1) % pool_size
        return idx


def shared_key_pacer(key: str, min_interval_s: float) -> "CallPacer":
    """Return a shared thread-safe CallPacer per API key so parallel workers never race on RPM."""
    with _POOL_LOCK:
        pacer = _KEY_PACERS.get(key)
        if pacer is None or abs(pacer._min_interval_s - max(0.0, float(min_interval_s))) > 1e-6:
            pacer = CallPacer(min_interval_s)
            _KEY_PACERS[key] = pacer
        return pacer


class KeyRing:
    """Thread-safe wrapping API key pool with cooldown tracking and optional single-key locking."""

    def __init__(
        self,
        keys: list[str],
        *,
        rotate: bool = True,
        start_index: int = 0,
    ) -> None:
        self._keys = list(keys) if rotate else list(keys[:1])
        self._rotate_enabled = rotate and len(self._keys) > 1
        self._idx = start_index % len(self._keys) if self._keys else 0
        self._bad_keys: set[str] = set()

    @property
    def current(self) -> str:
        return self._keys[self._idx]

    @property
    def slot(self) -> int:
        return self._idx + 1

    def __len__(self) -> int:
        return len(self._keys)

    def mark_bad(self) -> None:
        self._bad_keys.add(self.current)

    def mark_cooldown(self, cooldown_s: float = 35.0) -> None:
        with _POOL_LOCK:
            _KEY_COOLDOWN_UNTIL[self.current] = max(
                _KEY_COOLDOWN_UNTIL.get(self.current, 0.0),
                time.monotonic() + max(1.0, float(cooldown_s)),
            )

    def rotate(self) -> str | None:
        """Select the next non-bad key (preferring one not currently on cooldown), returning None if none left."""
        if not self._rotate_enabled:
            return None
        now = time.monotonic()
        n = len(self._keys)
        with _POOL_LOCK:
            best_cooling: tuple[float, int] | None = None
            for step in range(1, n):
                cand_idx = (self._idx + step) % n
                cand_key = self._keys[cand_idx]
                if cand_key in self._bad_keys:
                    continue
                until = _KEY_COOLDOWN_UNTIL.get(cand_key, 0.0)
                if until <= now:
                    self._idx = cand_idx
                    return cand_key
                if best_cooling is None or until < best_cooling[0]:
                    best_cooling = (until, cand_idx)
            if best_cooling is not None:
                self._idx = best_cooling[1]
                return self._keys[self._idx]
        return None

    def current_cooldown_remaining(self) -> float:
        with _POOL_LOCK:
            return max(0.0, _KEY_COOLDOWN_UNTIL.get(self.current, 0.0) - time.monotonic())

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
    """Thread-safe minimum inter-request spacing to stay cleanly beneath RPM limits."""

    def __init__(self, min_interval_s: float) -> None:
        self._min_interval_s = max(0.0, float(min_interval_s))
        self._last_ts = 0.0
        self._lock = threading.Lock()

    def wait_turn(self) -> None:
        with self._lock:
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
    """Return local Ollama serving overrides (tiny-model JSON mode and token caps)."""
    tiny = is_tiny_model(model_name)
    max_tokens = (
        LLM_CLIENT.ollama_tiny_max_tokens
        if tiny
        else (LLM_CLIENT.ollama_qwen3_max_tokens if "qwen3" in model_name.lower() else LLM_CLIENT.ollama_max_tokens)
    )
    return {
        "use_native_tools": not tiny,
        "max_tokens": max_tokens,
        "cache_mode": "local_ollama_kv" if tiny else "ollama_gpu_kv",
    }


def apply_local_serving_kwargs(kwargs: dict[str, Any], base_url: str) -> None:
    """Attach provider-specific body tweaks (OpenRouter usage cost vs. local vLLM no-think flag)."""
    if "openrouter.ai" in base_url:
        kwargs["extra_body"] = {"usage": {"include": True}}
    elif os.environ.get("VLLM_DISABLE_THINKING") == "1":
        kwargs["reasoning_effort"] = "none"
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}


class DailyQuotaError(RuntimeError):
    """Raised immediately when daily/account quota is exhausted so callers never wait indefinitely."""


@dataclass(frozen=True, slots=True)
class RateLimitInfo:
    """Structured classification of an API rate-limit exception."""

    kind: Literal["daily", "rpm", "none"]
    retry_after_s: float | None = None
    shared_upstream: bool = False
    detail: str = ""


_DAILY_LIMIT_TOKENS: tuple[str, ...] = (
    "free-models-per-day",
    "per-day",
    "per day",
    "perday",
    "daily limit",
    "daily quota",
    "daily_limit",
    "requests per day",
    "insufficient_quota",
    "insufficient credits",
    "credit limit",
    "spend limit",
    "key limit exceeded",
    "billing hard limit",
)
_RETRY_DELAY_TEXT_RE = re.compile(
    r"(?:retry\s+in|retrydelay[\"' :=]+)\s*(\d+(?:\.\d+)?)\s*s",
    re.IGNORECASE,
)
_MAX_SHORT_WAIT_S = 600.0


def _parse_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
        return num if num >= 0.0 else None
    except (TypeError, ValueError):
        return None


def classify_rate_limit(exc: Exception) -> RateLimitInfo:
    """Distinguish daily/hard quota exhaustion from short-term per-minute or shared-upstream 429s."""
    msg = str(exc)
    body = getattr(exc, "body", None)
    meta: dict[str, Any] = {}
    if isinstance(body, dict):
        raw_meta = body.get("metadata")
        if not isinstance(raw_meta, dict) and isinstance(body.get("error"), dict):
            raw_meta = body["error"].get("metadata")
        if isinstance(raw_meta, dict):
            meta = raw_meta

    headers: dict[str, str] = {}
    resp = getattr(exc, "response", None)
    raw_headers = getattr(resp, "headers", None)
    if raw_headers is not None and hasattr(raw_headers, "items"):
        headers.update({str(k).lower(): str(v) for k, v in raw_headers.items()})
    meta_headers = meta.get("headers")
    if isinstance(meta_headers, dict):
        for k, v in meta_headers.items():
            headers.setdefault(str(k).lower(), str(v))

    detail = str(
        meta.get("raw")
        or (body.get("message") if isinstance(body, dict) else None)
        or (body.get("error", {}).get("message") if isinstance(body, dict) and isinstance(body.get("error"), dict) else None)
        or msg
    ).strip()

    body_text = json.dumps(body, default=str) if body is not None else ""
    combined = f"{msg} {body_text}"
    low = combined.lower()

    status_code = getattr(exc, "status_code", None) or getattr(resp, "status_code", None)
    if status_code != 429 and not is_rate_limit_error(combined):
        return RateLimitInfo(kind="none", detail=detail)

    retry_after_s = _parse_float(meta.get("retry_after_seconds"))
    if retry_after_s is None:
        retry_after_s = _parse_float(headers.get("retry-after"))
    if retry_after_s is None:
        m = _RETRY_DELAY_TEXT_RE.search(combined)
        if m:
            retry_after_s = _parse_float(m.group(1))

    reset_val = _parse_float(headers.get("x-ratelimit-reset"))
    if reset_val is not None:
        if reset_val > 1e11:
            reset_delta = reset_val / 1000.0 - time.time()
        elif reset_val > 1e9:
            reset_delta = reset_val - time.time()
        else:
            reset_delta = reset_val
        if headers.get("x-ratelimit-remaining") == "0" and reset_delta > _MAX_SHORT_WAIT_S:
            return RateLimitInfo(kind="daily", retry_after_s=reset_delta, detail=detail)
        if retry_after_s is None and 0.0 < reset_delta <= _MAX_SHORT_WAIT_S:
            retry_after_s = reset_delta

    if any(tok in low for tok in _DAILY_LIMIT_TOKENS) or (
        retry_after_s is not None and retry_after_s > _MAX_SHORT_WAIT_S
    ):
        return RateLimitInfo(kind="daily", retry_after_s=retry_after_s, detail=detail)

    limit_source = str(meta.get("limit_source") or "").lower()
    shared_upstream = (
        "upstream_provider_shared_pool" in limit_source
        or "temporarily rate-limited upstream" in low
    )
    return RateLimitInfo(
        kind="rpm",
        retry_after_s=retry_after_s,
        shared_upstream=shared_upstream,
        detail=detail,
    )


def is_auth_error(msg: str) -> bool:
    return any(tok in msg for tok in LLM_CLIENT.auth_error_tokens)


def is_rate_limit_error(msg: str) -> bool:
    return any(tok in msg for tok in LLM_CLIENT.rate_limit_error_tokens)


def is_transient_error(msg: str, exc: Exception | None = None) -> bool:
    if exc is not None:
        if isinstance(exc, TimeoutError):
            return True
        cls_low = type(exc).__name__.lower()
        if "timeout" in cls_low or "connection" in cls_low:
            return True
    low = msg.lower()
    return any(tok.lower() in low for tok in LLM_CLIENT.transient_error_tokens)


def is_openai_native_tool_rejection(msg: str) -> bool:
    low = msg.lower()
    return ("400" in msg or "tool" in low) and "rate" not in low and "context length" not in low


def is_gemini_native_tool_rejection(msg: str) -> bool:
    low = msg.lower()
    return ("400" in msg or "INVALID_ARGUMENT" in msg) and any(
        tok in low for tok in ("tool", "function", "schema", "thought_signature")
    )
