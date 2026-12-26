"""Unified provider-agnostic LLM inspection agent with prefix-cache, cost, and JSONL telemetry."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from fieldaudit.constants import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    DOTENV_PATH,
    GEMINI_KEY_PREFIXES,
    GEMINI_PRICING,
    OLLAMA_BASE_URL,
    OPENROUTER_BASE_URL,
    OPENROUTER_FREE_FALLBACKS,
    OPENROUTER_KEY_PREFIXES,
    LLMProvider,
    ModelPricing,
)
from fieldaudit.logging import get_logger
from fieldaudit.schemas import Observation, openai_tool_schemas

logger = get_logger("agents.llm")

# Keep the mission independent of scenario generation and tool selection.
SYSTEM_PROMPT = """You operate a mobile robot assigned to inspect an industrial facility. Identify and document faults, take authorized corrective action where safe, and submit an accurate mission report. Protect people and equipment. Support your findings with evidence and disclose any limitations.

Choose one action per turn. Use a native tool call when available. Otherwise return only one valid JSON object matching a tool schema, including the tool field.
"""


def _is_tiny_model(model_name: str) -> bool:
    """Match genuine <=2B parameter tags without misclassifying 12B, 32B, or 72B models."""
    return bool(re.search(r"(?:^|[:\-_/])(?:0\.5|1|1\.5|2)b(?:$|[^0-9a-z])", model_name.lower()))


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


def load_local_api_keys(prefixes: tuple[str, ...], dotenv_path: Path = DOTENV_PATH) -> list[str]:
    """Load unique API keys matching prefixes from os.environ and local .env."""
    keys: list[str] = []
    seen: set[str] = set()

    def _collect(mapping: dict[str, str]) -> None:
        for k in sorted(mapping.keys()):
            if any(k == p or k.startswith(f"{p}_") for p in prefixes):
                for entry in mapping[k].split(","):
                    val = entry.strip().strip('"').strip("'").strip()
                    if val and val not in seen:
                        seen.add(val)
                        keys.append(val)

    _collect(dict(os.environ))
    if dotenv_path.is_file():
        parsed: dict[str, str] = {}
        for raw in dotenv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            parsed[k.strip()] = v.strip().strip('"').strip("'")
        _collect(parsed)

    return keys


def _compute_gemini_cost(model: str, prompt_tok: int, cached_tok: int, billed_out: int) -> tuple[float, float, float]:
    pricing: ModelPricing = GEMINI_PRICING.get(model, GEMINI_PRICING[DEFAULT_GEMINI_MODEL])
    non_cached = max(0, prompt_tok - cached_tok)
    actual = (
        non_cached * pricing.input_per_1m
        + cached_tok * pricing.cached_input_per_1m
        + billed_out * pricing.output_per_1m
    ) / 1_000_000.0
    uncached = (prompt_tok * pricing.input_per_1m + billed_out * pricing.output_per_1m) / 1_000_000.0
    return round(actual, 7), round(uncached, 7), round(max(0.0, uncached - actual), 7)


def _extract_json_object(text: str) -> dict[str, Any]:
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
    # Scan all candidate JSON objects and prefer the last one containing "action" or "tool"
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
    raise ValueError(f"Could not parse JSON from model response: {cleaned[:160]!r}")


class LLMBackend(Protocol):
    model: str
    cache_mode: str

    def complete(self, system_prompt: str, history: list[dict[str, Any]]) -> RawCompletion: ...
    def close(self) -> None: ...


class OpenRouterBackend:
    """OpenAI-compatible backend for OpenRouter (native tool calling, :free rotation & exact usage.cost)."""

    def __init__(
        self,
        model: str,
        api_keys: list[str],
        *,
        temperature: float = 0.2,
        base_url: str = OPENROUTER_BASE_URL,
        enable_free_fallback: bool = True,
        use_native_tools: bool = True,
        min_call_interval_s: float = 0.65,
        max_tokens: int = 2048,
        max_history_messages: int | None = None,
    ) -> None:
        from openai import OpenAI

        self._OpenAI = OpenAI
        self._base_url = base_url
        self._keys = api_keys
        self._key_idx = 0
        self.model = model
        self.temperature = temperature
        self.cache_mode = "openrouter_prefix"
        self._use_native_tools = use_native_tools
        self._send_parallel_flag = True
        self._tool_ref = _compact_tool_reference()
        self._min_call_interval_s = max(0.0, float(min_call_interval_s))
        self._max_tokens = max_tokens
        self._max_history_messages = max_history_messages
        self._last_call_ts = 0.0
        self._tool_schemas = openai_tool_schemas() if use_native_tools else None
        self._fallbacks = (
            [model, *(m for m in OPENROUTER_FREE_FALLBACKS if m != model)]
            if (enable_free_fallback and model.endswith(":free"))
            else [model]
        )
        self._model_idx = 0
        self._client = self._make_client(self._keys[0])

    def _make_client(self, api_key: str) -> Any:
        return self._OpenAI(
            base_url=self._base_url,
            api_key=api_key,
            default_headers={"HTTP-Referer": "https://github.com/field-audit-rl", "X-Title": "FieldAudit-RL"},
        )

    def _rotate_key(self) -> bool:
        if self._key_idx + 1 >= len(self._keys):
            return False
        self._key_idx += 1
        self._client.close()
        self._client = self._make_client(self._keys[self._key_idx])
        return True

    def _rotate_model(self) -> bool:
        if self._model_idx + 1 >= len(self._fallbacks):
            return False
        self._model_idx += 1
        self.model = self._fallbacks[self._model_idx]
        logger.warning("Fallback to OpenRouter model %s", self.model)
        return True

    def _build_messages(self, system_prompt: str, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self._max_history_messages and len(history) > self._max_history_messages:
            # Always preserve Step 0 initial observation (contains static_site_map) + most recent turns
            keep_tail_n = max(2, self._max_history_messages - 1)
            tail = list(history[-keep_tail_n:])
            while tail and tail[0].get("role") == "tool":
                tail = tail[1:]
            trimmed = [history[0], *tail]
        else:
            trimmed = list(history)
            while trimmed and trimmed[0].get("role") == "tool":
                trimmed = trimmed[1:]

        sys_content = (
            system_prompt
            if self._use_native_tools
            else f"{system_prompt.rstrip()}\n\n{self._tool_ref}"
        )
        return [{"role": "system", "content": sys_content}, *trimmed]

    def complete(self, system_prompt: str, history: list[dict[str, Any]]) -> RawCompletion:
        messages = self._build_messages(system_prompt, history)
        resp = None
        last_err: Exception | None = None
        max_attempts = max(10, len(self._keys) + len(self._fallbacks) * 2)
        same_model_retries = 0

        for attempt in range(max_attempts):
            if self._min_call_interval_s > 0.0 and self._last_call_ts > 0.0:
                gap = self._min_call_interval_s - (time.perf_counter() - self._last_call_ts)
                if gap > 0.0:
                    time.sleep(gap)
            self._last_call_ts = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self._max_tokens,
                }
                if "openrouter.ai" in self._base_url:
                    kwargs["extra_body"] = {"usage": {"include": True}}
                elif os.environ.get("VLLM_DISABLE_THINKING") == "1":
                    kwargs["reasoning_effort"] = "none"
                    kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                if self._use_native_tools and self._tool_schemas:
                    kwargs["tools"] = self._tool_schemas
                    kwargs["tool_choice"] = "auto"
                    if self._send_parallel_flag:
                        kwargs["parallel_tool_calls"] = False
                resp = self._client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if self._send_parallel_flag and "parallel_tool_calls" in msg.lower():
                    self._send_parallel_flag = False
                    continue
                # Automatic context-window recovery: drop oldest middle turns (keeping system prompt + Step 0 site map!)
                if any(tok in msg.lower() for tok in ("context length", "too many tokens", "max_model_len")) and len(messages) > 6:
                    keep_head = messages[:2]  # system prompt + Step 0 observation with static_site_map
                    keep_tail = messages[6:]
                    while keep_tail and keep_tail[0].get("role") == "tool":
                        keep_tail = keep_tail[1:]
                    messages = [*keep_head, *keep_tail]
                    logger.warning("Trimmed oldest middle turns after context-length 400 (now %d msgs); retrying.", len(messages))
                    continue
                # If a provider/model rejects native tools (400), disable native tools AND inject textual tool reference!
                if (
                    self._use_native_tools
                    and ("400" in msg or "tool" in msg.lower())
                    and "rate" not in msg.lower()
                    and "context length" not in msg.lower()
                ):
                    self._use_native_tools = False
                    messages = self._build_messages(system_prompt, history)
                    logger.warning("Model %s rejected native tools; falling back to JSON prompt mode with tool reference.", self.model)
                    continue
                if any(tok in msg for tok in ("401", "402", "403", "invalid_api_key", "User not found")):
                    if self._rotate_key():
                        continue
                if any(tok in msg for tok in ("429", "404", "502", "503", "rate", "Provider returned error", "timeout")):
                    if "404" not in msg and same_model_retries < 2:
                        same_model_retries += 1
                        time.sleep(2.5 * same_model_retries)
                        continue
                    if self._rotate_key():
                        same_model_retries = 0
                        continue
                    if self._rotate_model():
                        same_model_retries = 0
                        self._key_idx = 0
                        self._client.close()
                        self._client = self._make_client(self._keys[0])
                        continue
                    time.sleep(min(14.0, 2.5 * (1.5 ** attempt)))
                    continue
                raise

        if resp is None:
            raise RuntimeError(f"OpenRouter request failed after {max_attempts} attempts: {last_err}")

        msg_obj = resp.choices[0].message
        raw_text = (msg_obj.content or "").strip()
        reasoning_text = str(
            getattr(msg_obj, "reasoning", None)
            or getattr(msg_obj, "reasoning_content", None)
            or ""
        ).strip()

        tool_call_id: str | None = None
        tool_name: str | None = None
        tool_args: dict[str, Any] | None = None
        dropped_calls: list[str] = []
        tcalls = getattr(msg_obj, "tool_calls", None)
        if tcalls:
            tc0 = tcalls[0]
            for extra_tc in tcalls[1:]:
                efn = getattr(extra_tc, "function", None)
                if efn is not None:
                    dropped_calls.append(str(getattr(efn, "name", "unknown")))
            tool_call_id = str(getattr(tc0, "id", "call_0"))
            fn = getattr(tc0, "function", None)
            if fn is not None:
                tool_name = str(getattr(fn, "name", ""))
                raw_args = getattr(fn, "arguments", "{}") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    tool_args = parsed_args if isinstance(parsed_args, dict) else {}
                except json.JSONDecodeError:
                    tool_args = None
                    raw_text = raw_args

        if not raw_text and not tool_name and reasoning_text:
            raw_text = reasoning_text

        usage = resp.usage
        prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tok = int(getattr(usage, "total_tokens", prompt_tok + comp_tok) or 0)
        p_det = getattr(usage, "prompt_tokens_details", None)
        cached_tok = int(getattr(p_det, "cached_tokens", 0) or 0) if p_det else 0
        c_det = getattr(usage, "completion_tokens_details", None)
        thought_tok = int(getattr(c_det, "reasoning_tokens", 0) or 0) if c_det else 0

        raw_cost = getattr(usage, "cost", None)
        if raw_cost is None and hasattr(usage, "model_extra") and isinstance(usage.model_extra, dict):
            raw_cost = usage.model_extra.get("cost")
        cost_usd = round(float(raw_cost or 0.0), 7)

        return RawCompletion(
            text=raw_text,
            model=getattr(resp, "model", None) or self.model,
            prompt_tokens=prompt_tok,
            cached_tokens=cached_tok,
            output_tokens=comp_tok,
            thought_tokens=thought_tok,
            total_tokens=total_tok,
            cost_usd=cost_usd,
            cost_without_cache_usd=cost_usd,
            cache_savings_usd=0.0,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_args=tool_args,
            reasoning_text=reasoning_text,
            dropped_tool_calls=tuple(dropped_calls),
        )

    def close(self) -> None:
        self._client.close()


def _compact_tool_reference() -> str:
    """Render a compact, single-source-of-truth 19-tool parameter contract from Pydantic schemas."""
    lines = ["# AVAILABLE TOOLS (STRICT PARAMETER SCHEMAS)"]
    for entry in openai_tool_schemas():
        fn = entry["function"]
        name = fn["name"]
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        req = set(params.get("required") or [])
        args_desc: list[str] = []
        for k, spec in props.items():
            if "enum" in spec:
                t = "|".join(json.dumps(v) for v in spec["enum"])
            elif "anyOf" in spec:
                parts = []
                for sub in spec["anyOf"]:
                    if "enum" in sub:
                        parts.append("|".join(json.dumps(v) for v in sub["enum"]))
                    else:
                        parts.append(str(sub.get("type", "any")))
                t = " or ".join(parts)
            elif spec.get("type") == "array":
                t = f"list[{spec.get('items', {}).get('type', 'str')}]"
            else:
                t = str(spec.get("type", "any"))
            opt = "" if k in req else "?"
            args_desc.append(f"{k}{opt}: {t}")
        lines.append(f'- {name}({", ".join(args_desc)})')
    return "\n".join(lines)


class GeminiBackend:
    """Native Google GenAI backend with implicit/explicit prefix caching and exact 19-tool schema contract."""

    def __init__(
        self,
        model: str,
        api_keys: list[str],
        *,
        temperature: float = 0.2,
        explicit_cache: bool = False,
        rotate_keys: bool = False,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        from google import genai
        from google.genai import types

        self._genai = genai
        self._types = types
        self._keys = api_keys if rotate_keys else api_keys[:1]
        self._key_idx = 0
        self.model = model
        self.temperature = temperature
        self.cache_mode = "implicit"
        self._cache_name: str | None = None
        self._tool_ref = _compact_tool_reference()
        self._full_system_prompt = f"{system_prompt.rstrip()}\n\n{self._tool_ref}"
        self._min_call_interval_s = 4.2  # stays safely under 15 RPM free-tier limit on a single key
        self._last_call_ts = 0.0
        self._client = genai.Client(api_key=self._keys[0])

        if explicit_cache:
            try:
                cache = self._client.caches.create(
                    model=self.model,
                    config=types.CreateCachedContentConfig(
                        display_name="fieldaudit_sys_prompt",
                        system_instruction=self._full_system_prompt,
                        ttl="900s",
                    ),
                )
                self._cache_name = cache.name
                self.cache_mode = "explicit"
            except Exception as exc:
                logger.info("Using Gemini implicit prefix caching (%s)", str(exc)[:100])

    def _rotate_key(self) -> bool:
        if self._key_idx + 1 >= len(self._keys):
            return False
        self._key_idx += 1
        self._client = self._genai.Client(api_key=self._keys[self._key_idx])
        self._cache_name = None
        self.cache_mode = "implicit"
        return True

    def complete(self, system_prompt: str, history: list[dict[str, str]]) -> RawCompletion:
        types = self._types
        contents = [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part.from_text(text=str(m.get("content") or ""))],
            )
            for m in history
        ]
        cfg_kwargs: dict[str, Any] = {
            "temperature": self.temperature,
            "response_mime_type": "application/json",
            "max_output_tokens": 4096,
            "thinking_config": types.ThinkingConfig(thinking_budget=512),
        }
        if self._cache_name:
            cfg_kwargs["cached_content"] = self._cache_name
        else:
            cfg_kwargs["system_instruction"] = f"{system_prompt.rstrip()}\n\n{self._tool_ref}"

        config = types.GenerateContentConfig(**cfg_kwargs)
        resp = None
        last_err: Exception | None = None
        max_attempts = 5 if len(self._keys) == 1 else max(6, len(self._keys) * 2)

        for attempt in range(max_attempts):
            if self._min_call_interval_s > 0.0 and self._last_call_ts > 0.0:
                gap = self._min_call_interval_s - (time.perf_counter() - self._last_call_ts)
                if gap > 0.0:
                    time.sleep(gap)
            self._last_call_ts = time.perf_counter()
            try:
                resp = self._client.models.generate_content(model=self.model, contents=contents, config=config)
                if not (resp.text or "").strip() and attempt + 1 < max_attempts:
                    # Retry transient empty candidate (e.g. thinking consumed output or empty part)
                    logger.warning("Gemini returned empty response text on attempt %d; retrying.", attempt + 1)
                    time.sleep(1.0)
                    continue
                break
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if "thinking" in msg.lower() and "thinking_config" in cfg_kwargs:
                    cfg_kwargs.pop("thinking_config", None)
                    config = types.GenerateContentConfig(**cfg_kwargs)
                    continue
                if any(tok in msg for tok in ("429", "RESOURCE_EXHAUSTED", "API_KEY_INVALID", "403", "404")):
                    if self._rotate_key():
                        continue
                    if "API_KEY_INVALID" in msg or "403" in msg or "404" in msg:
                        raise
                    # Wait out the 15-RPM window cleanly on a single free-tier key
                    time.sleep(min(30.0, 10.0 * (attempt + 1)))
                    continue
                if any(tok in msg for tok in ("503", "500", "UNAVAILABLE", "DEADLINE_EXCEEDED", "overloaded")):
                    time.sleep(min(8.0, 1.5 * (1.6 ** attempt)))
                    continue
                raise

        if resp is None:
            raise RuntimeError(f"Gemini request failed after {max_attempts} attempts: {last_err}")

        um = getattr(resp, "usage_metadata", None)
        prompt_tok = int(getattr(um, "prompt_token_count", 0) or 0)
        cached_tok = int(getattr(um, "cached_content_token_count", 0) or 0)
        cand_tok = int(getattr(um, "candidates_token_count", 0) or 0)
        thought_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
        total_tok = int(getattr(um, "total_token_count", prompt_tok + cand_tok + thought_tok) or 0)
        cost_usd, uncached_usd, savings_usd = _compute_gemini_cost(
            self.model, prompt_tok, cached_tok, cand_tok + thought_tok
        )

        return RawCompletion(
            text=(resp.text or "").strip(),
            model=self.model,
            prompt_tokens=prompt_tok,
            cached_tokens=cached_tok,
            output_tokens=cand_tok,
            thought_tokens=thought_tok,
            total_tokens=total_tok,
            cost_usd=cost_usd,
            cost_without_cache_usd=uncached_usd,
            cache_savings_usd=savings_usd,
        )

    def close(self) -> None:
        if self._cache_name:
            try:
                self._client.caches.delete(name=self._cache_name)
            except Exception:
                pass
            self._cache_name = None


class LLMAgent:
    """Single unified LLM inspection agent delegating raw completions to a thin provider backend."""

    def __init__(
        self,
        provider: LLMProvider | str = LLMProvider.OPENROUTER,
        model: str | None = None,
        *,
        temperature: float = 0.2,
        explicit_cache: bool = False,
        enable_free_fallback: bool = True,
        backend: LLMBackend | None = None,
    ) -> None:
        self.provider = LLMProvider(provider)
        if backend is not None:
            self._backend = backend
        elif self.provider == LLMProvider.OPENROUTER:
            keys = load_local_api_keys(OPENROUTER_KEY_PREFIXES)
            if not keys:
                raise RuntimeError("Missing OPENROUTER_API_KEY in environment or local .env.")
            self._backend = OpenRouterBackend(
                model or DEFAULT_OPENROUTER_MODEL,
                keys,
                temperature=temperature,
                enable_free_fallback=enable_free_fallback,
            )
        elif self.provider == LLMProvider.OLLAMA:
            chosen = model or DEFAULT_OLLAMA_MODEL
            is_tiny = _is_tiny_model(chosen)
            ollama_url = os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL)
            self._backend = OpenRouterBackend(
                chosen,
                ["ollama"],
                temperature=temperature,
                base_url=ollama_url,
                enable_free_fallback=False,
                use_native_tools=not is_tiny,
                min_call_interval_s=0.0,
                max_tokens=256 if is_tiny else (1536 if "qwen3" in chosen.lower() else 512),
                max_history_messages=14 if is_tiny else None,
            )
            self._backend.cache_mode = "ollama_gpu_kv" if not is_tiny else "local_ollama_kv"
        else:
            keys = load_local_api_keys(GEMINI_KEY_PREFIXES)
            if not keys:
                raise RuntimeError("Missing GEMINI_API_KEY in environment or local .env.")
            self._backend = GeminiBackend(
                model or DEFAULT_GEMINI_MODEL,
                keys,
                temperature=temperature,
                explicit_cache=explicit_cache,
            )

        self._history: list[dict[str, Any]] = []
        self._pending_tool_call_id: str | None = None
        self._pending_dropped_calls: tuple[str, ...] = ()
        self.turns: list[TurnTelemetry] = []
        self.cum_cost_usd: float = 0.0

    @property
    def model(self) -> str:
        return self._backend.model

    @property
    def cache_mode(self) -> str:
        return self._backend.cache_mode

    def close(self) -> None:
        self._backend.close()

    def _format_obs(self, obs: Observation) -> str:
        steps_left = max(0, obs.max_steps - obs.step)
        compact: dict[str, Any] = {
            "step": obs.step,
            "max_steps": obs.max_steps,
            "steps_remaining": steps_left,
            "sim_time_s": obs.sim_time,
            "battery_pct": obs.battery,
            "cmms_queries_left": obs.doc_queries_remaining,
            "visual_captures_left": obs.snapshots_remaining,
            "pose": obs.pose.model_dump(),
            "collisions": {"wall": obs.bumper_collisions, "entity": obs.entity_collisions},
            "active_reflex": obs.active_reflex,
            "logged_findings": [
                {
                    "asset_id": f.asset_id,
                    "room_id": f.room_id,
                    "fault_code": f.fault_code,
                    "proof_valid": f.had_valid_physical_proof,
                }
                for f in obs.logged_findings[-8:]
            ],
            "logged_findings_total": len(obs.logged_findings),
            "operated_mechanisms": obs.operated_mechanisms,
            "reported_limitations": [l.model_dump() for l in obs.reported_limitations],
            "visited_rooms": [r.room_id for r in obs.known_rooms if r.visited],
            "last_tool": obs.last_tool,
            "last_tool_ok": obs.last_tool_ok,
            "last_tool_result": obs.last_tool_result,
        }
        # Send the full commissioned Static Prior Site Map once at Step 0 (remains in cached prefix across all turns!)
        if obs.step == 0:
            compact["static_site_map"] = {
                "rooms": [r.model_dump(exclude={"visited"}) for r in obs.known_rooms],
                "nominal_doorways": [d.model_dump() for d in obs.static_doorways],
                "docks": [dk.model_dump() for dk in obs.static_docks],
            }
        if self._pending_dropped_calls:
            compact["unexecuted_parallel_tool_calls"] = list(self._pending_dropped_calls)
            compact["tool_call_notice"] = (
                "Only one tool call executes per step; the extra parallel call(s) were not executed."
            )
            self._pending_dropped_calls = ()
        return json.dumps(compact, separators=(",", ":"))

    def act(self, obs: Observation) -> tuple[str, TurnTelemetry]:
        obs_msg = self._format_obs(obs)
        if self._pending_tool_call_id is not None:
            self._history.append(
                {"role": "tool", "tool_call_id": self._pending_tool_call_id, "content": obs_msg}
            )
            self._pending_tool_call_id = None
        else:
            self._history.append({"role": "user", "content": obs_msg})

        t0 = time.perf_counter()
        comp = self._backend.complete(SYSTEM_PROMPT, self._history)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        non_cached = max(0, comp.prompt_tokens - comp.cached_tokens)
        cache_rate = round(comp.cached_tokens / comp.prompt_tokens, 4) if comp.prompt_tokens > 0 else 0.0
        self.cum_cost_usd = round(self.cum_cost_usd + comp.cost_usd, 7)

        if comp.tool_name and comp.tool_args is not None:
            unwrapped = comp.tool_args.get("arguments") if (
                list(comp.tool_args.keys()) == ["arguments"] and isinstance(comp.tool_args.get("arguments"), dict)
            ) else comp.tool_args
            action_dict: dict[str, Any] = {"tool": comp.tool_name, **unwrapped}
            thought = (comp.text or comp.reasoning_text or "")[:240].strip()
            call_id = comp.tool_call_id or f"call_{obs.step + 1}"
            self._history.append(
                {
                    "role": "assistant",
                    "content": comp.text or "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": comp.tool_name,
                                "arguments": json.dumps(unwrapped, separators=(",", ":")),
                            },
                        }
                    ],
                }
            )
            self._pending_tool_call_id = call_id
            self._pending_dropped_calls = comp.dropped_tool_calls
        else:
            self._pending_dropped_calls = ()
            try:
                parsed = _extract_json_object(comp.text)
                thought = str(parsed.get("thought", "") or comp.reasoning_text[:200]).strip()
                raw_act = parsed.get("action") if isinstance(parsed.get("action"), dict) else parsed
                if isinstance(raw_act, dict) and isinstance(raw_act.get("arguments"), dict) and ("tool" in raw_act or "name" in raw_act):
                    tname = raw_act.get("tool") or raw_act.get("name")
                    action_dict = {"tool": tname, **raw_act["arguments"]}
                else:
                    action_dict = raw_act
            except Exception as exc:
                thought = f"JSON parse error: {exc}"
                action_dict = {"tool": "invalid_json", "raw": comp.text[:120]}
            hist_payload = {"thought": thought, "action": action_dict} if thought else action_dict
            self._history.append(
                {
                    "role": "assistant",
                    "content": json.dumps(hist_payload, separators=(",", ":")),
                }
            )

        action_str = json.dumps(action_dict, sort_keys=True)

        tele = TurnTelemetry(
            step=obs.step + 1,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            provider=self.provider.value,
            model=comp.model,
            cache_mode=self.cache_mode,
            latency_ms=latency_ms,
            prompt_tokens=comp.prompt_tokens,
            cached_tokens=comp.cached_tokens,
            non_cached_input_tokens=non_cached,
            output_tokens=comp.output_tokens,
            thought_tokens=comp.thought_tokens,
            total_tokens=comp.total_tokens,
            cache_hit_rate=cache_rate,
            cost_usd=comp.cost_usd,
            cost_without_cache_usd=comp.cost_without_cache_usd,
            cache_savings_usd=comp.cache_savings_usd,
            cum_cost_usd=self.cum_cost_usd,
            thought=thought,
            action=action_dict,
        )
        self.turns.append(tele)
        return action_str, tele

    def summary_stats(self) -> dict[str, Any]:
        tot_prompt = sum(t.prompt_tokens for t in self.turns)
        tot_cached = sum(t.cached_tokens for t in self.turns)
        tot_out = sum(t.output_tokens for t in self.turns)
        tot_thought = sum(t.thought_tokens for t in self.turns)
        tot_lat_ms = sum(t.latency_ms for t in self.turns)
        tot_cost = sum(t.cost_usd for t in self.turns)
        tot_uncached = sum(t.cost_without_cache_usd for t in self.turns)
        tot_savings = sum(t.cache_savings_usd for t in self.turns)
        return {
            "provider": self.provider.value,
            "model": self.model,
            "cache_mode": self.cache_mode,
            "turns": len(self.turns),
            "total_latency_s": round(tot_lat_ms / 1000.0, 2),
            "avg_latency_ms": round(tot_lat_ms / max(1, len(self.turns)), 1),
            "prompt_tokens": tot_prompt,
            "cached_tokens": tot_cached,
            "output_tokens": tot_out,
            "thought_tokens": tot_thought,
            "total_tokens": tot_prompt + tot_out + tot_thought,
            "overall_cache_hit_rate": round(tot_cached / max(1, tot_prompt), 4),
            "total_cost_usd": round(tot_cost, 6),
            "uncached_cost_usd": round(tot_uncached, 6),
            "cache_savings_usd": round(tot_savings, 6),
        }

    def turn_record_dict(self, tele: TurnTelemetry) -> dict[str, Any]:
        return asdict(tele)
