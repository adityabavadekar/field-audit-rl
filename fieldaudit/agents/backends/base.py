"""Core backend protocol, completion/telemetry models, credential loading, and retry execution."""

from __future__ import annotations

import io
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Protocol

from dotenv import dotenv_values
from tenacity import RetryCallState, Retrying, retry_if_exception_type, stop_after_attempt

from fieldaudit.agents.backends.resilience import (
    CallPacer,
    CompatFlags,
    KeyRing,
    next_pool_start_index,
    shared_key_pacer,
)
from fieldaudit.constants import DOTENV_PATH
from fieldaudit.logging import get_logger
from fieldaudit.prompts import TOOL_REFERENCE_HEADER
from fieldaudit.schemas import openai_tool_schemas
from fieldaudit.tool_contracts import clip_text

_logger = get_logger("agents.backend")


@dataclass(frozen=True)
class RawCompletion:
    text: str
    model: str
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    thought_tokens: int
    total_tokens: int
    cost_usd: float
    cost_without_cache_usd: float
    cache_savings_usd: float
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    reasoning_text: str = ""
    dropped_tool_calls: tuple[str, ...] = ()
    thought_summary: str = ""  # Provider-returned summary for logging only.


@dataclass(frozen=True)
class TurnTelemetry:
    step: int
    timestamp_utc: str
    provider: str
    model: str
    cache_mode: str
    latency_ms: float
    prompt_tokens: int
    cached_tokens: int
    non_cached_input_tokens: int
    output_tokens: int
    thought_tokens: int
    total_tokens: int
    cache_hit_rate: float
    cost_usd: float
    cost_without_cache_usd: float
    cache_savings_usd: float
    cum_cost_usd: float
    thought: str
    action: dict[str, Any]
    prompt_json: str = ""
    compacted_turns: int = 0
    compacted_total: int = 0
    context_messages: int = 0
    memory_block: str = ""


class LLMBackend(Protocol):
    model: str
    cache_mode: str

    def complete(self, system_prompt: str, history: list[dict[str, Any]]) -> RawCompletion: ...
    def close(self) -> None: ...


class RetryableAPIError(RuntimeError):
    """Sentinel exception routed through tenacity.Retrying with an explicit wait delay."""

    def __init__(self, cause: Exception | str, delay_s: float = 0.0) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.delay_s = max(0.0, float(delay_s))


def _wait_retryable(retry_state: RetryCallState) -> float:
    exc = retry_state.outcome.exception() if retry_state.outcome is not None else None
    return float(exc.delay_s) if isinstance(exc, RetryableAPIError) else 0.0


def run_with_retry(
    max_attempts: int,
    label: str,
    pacer: CallPacer | Callable[[], CallPacer],
    fn: Callable[[int], Any],
) -> Any:
    """Execute fn(attempt_index) with pacing (supporting dynamic per-key pacers) and tenacity retries."""
    retrying = Retrying(
        stop=stop_after_attempt(max_attempts),
        retry=retry_if_exception_type(RetryableAPIError),
        wait=_wait_retryable,
        reraise=True,
    )
    try:
        for ctx in retrying:
            with ctx:
                active_pacer = pacer() if callable(pacer) else pacer
                active_pacer.wait_turn()
                return fn(ctx.retry_state.attempt_number - 1)
    except RetryableAPIError as err:
        raise RuntimeError(f"{label} request failed after {max_attempts} attempts: {err.cause}") from err
    raise RuntimeError(f"{label} request failed after {max_attempts} attempts.")


class BaseProviderBackend:
    """Shared key-ring rotation, per-key RPM pacing, and native/JSON prompt formatting across LLM providers."""

    def __init__(
        self,
        pool_name: str,
        model: str,
        api_keys: list[str],
        *,
        temperature: float = 0.2,
        rotate_keys: bool = True,
        use_native_tools: bool = True,
        min_call_interval_s: float = 0.0,
        cache_mode: str = "implicit",
    ) -> None:
        start_idx = next_pool_start_index(pool_name, len(api_keys)) if rotate_keys else 0
        self._pool_name = pool_name
        self._keys = KeyRing(api_keys, rotate=rotate_keys, start_index=start_idx)
        self._min_interval_s = max(0.0, float(min_call_interval_s))
        self._pacer = shared_key_pacer(self._keys.current, self._min_interval_s)
        self._compat = CompatFlags(native_tools=use_native_tools)
        self._tool_ref = compact_tool_reference()

        self.model = model
        self.temperature = temperature
        self.cache_mode = cache_mode
        self.last_prompt: dict[str, Any] | None = None

    def _effective_system_prompt(self, system_prompt: str) -> str:
        if self._compat.native_tools:
            return system_prompt
        return f"{system_prompt.rstrip()}\n\n{self._tool_ref}"

    def _on_key_rotated(self, new_key: str) -> None:
        raise NotImplementedError

    def _rotate_key(self, *, mark_bad: bool = False, cooldown_s: float = 0.0) -> tuple[bool, float]:
        if mark_bad:
            self._keys.mark_bad()
        elif cooldown_s > 0.0:
            self._keys.mark_cooldown(cooldown_s)
        nxt = self._keys.rotate()
        if nxt is None:
            return False, 0.0
        self._pacer = shared_key_pacer(nxt, self._min_interval_s)
        self._on_key_rotated(nxt)
        wait_s = self._keys.current_cooldown_remaining()
        _logger.warning(
            "Rotated %s client to key#%d/%d (cooldown_wait=%.1fs).",
            self._pool_name,
            self._keys.slot,
            len(self._keys),
            wait_s,
        )
        return True, wait_s


def load_local_api_keys(prefixes: tuple[str, ...], dotenv_path: Path = DOTENV_PATH) -> list[str]:
    """Load unique API keys matching prefixes from os.environ and local .env via python-dotenv."""
    keys: list[str] = []
    seen: set[str] = set()

    def _collect(mapping: dict[str, str | None]) -> None:
        for k in sorted(mapping.keys()):
            raw_v = mapping[k]
            if raw_v and any(k == p or k.startswith(f"{p}_") for p in prefixes):
                for entry in raw_v.split(","):
                    val = entry.strip().strip('"').strip("'").strip()
                    if val and val not in seen:
                        seen.add(val)
                        keys.append(val)

    _collect(dict(os.environ))
    if dotenv_path.is_file():
        std_lines: list[str] = []
        extra_comma_lines: dict[str, str] = {}
        for raw in dotenv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = raw.strip()
            if (
                stripped
                and not stripped.startswith("#")
                and "=" in stripped
                and re.match(r"^(?:export\s+)?[A-Za-z_][A-Za-z0-9_]*\s*=\s*['\"][^'\"]+['\"]\s*,", stripped)
            ):
                k, v = stripped.split("=", 1)
                extra_comma_lines[re.sub(r"^export\s+", "", k.strip())] = v.strip()
            else:
                std_lines.append(raw)
        parsed: dict[str, str | None] = dict(dotenv_values(stream=io.StringIO("\n".join(std_lines))))
        parsed.update(extra_comma_lines)
        _collect(parsed)

    return keys


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model text (fallback when native tool calling is unavailable)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    idx = 0
    while idx < len(cleaned):
        start = cleaned.find("{", idx)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(cleaned, start)
            if isinstance(obj, dict):
                candidates.append(obj)
            idx = max(start + 1, end)
        except json.JSONDecodeError:
            idx = start + 1
    for cand in reversed(candidates):
        if "action" in cand or "tool" in cand:
            return cand
    if candidates:
        return candidates[-1]
    raise ValueError(f"Could not parse JSON from model response: {clip_text(cleaned, 160)!r}")


@lru_cache(maxsize=1)
def compact_tool_reference() -> str:
    """Render a compact, single-source-of-truth tool parameter reference from Pydantic schemas."""
    lines = [TOOL_REFERENCE_HEADER]
    for entry in openai_tool_schemas():
        fn = entry["function"]
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        req = set(params.get("required") or [])
        args_desc: list[str] = []
        for k, spec in props.items():
            if "enum" in spec:
                t = "|".join(json.dumps(v) for v in spec["enum"])
            elif "anyOf" in spec:
                parts = [
                    "|".join(json.dumps(v) for v in sub["enum"]) if "enum" in sub else str(sub.get("type", "any"))
                    for sub in spec["anyOf"]
                ]
                t = " or ".join(parts)
            elif spec.get("type") == "array":
                t = f"list[{spec.get('items', {}).get('type', 'str')}]"
            else:
                t = str(spec.get("type", "any"))
            args_desc.append(f"{k}{'' if k in req else '?'}: {t}")
        lines.append(f'- {fn["name"]}({", ".join(args_desc)})')
    return "\n".join(lines)
