"""Production Google GenAI backend (native function calling, prefix caching, cost telemetry)."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from fieldaudit.agents.backends.base import (
    BaseProviderBackend,
    RawCompletion,
    RetryableAPIError,
    run_with_retry,
)
from fieldaudit.agents.backends.resilience import (
    DailyQuotaError,
    classify_rate_limit,
    is_auth_error,
    is_gemini_native_tool_rejection,
    is_transient_error,
)
from fieldaudit.constants import DEFAULT_GEMINI_MODEL, GEMINI_PRICING, LLM_CLIENT, ModelPricing
from fieldaudit.logging import get_logger
from fieldaudit.prompts import SYSTEM_PROMPT
from fieldaudit.schemas import openai_tool_schemas
from fieldaudit.tool_contracts import clip_text

logger = get_logger("agents.gemini")


@lru_cache(maxsize=1)
def _gemini_tool_declarations() -> tuple[Any, ...]:
    from google.genai import types

    return tuple(
        types.FunctionDeclaration(
            name=entry["function"]["name"],
            description=entry["function"]["description"],
            parameters_json_schema=entry["function"]["parameters"],
        )
        for entry in openai_tool_schemas()
    )


def compute_gemini_cost(model: str, prompt_tok: int, cached_tok: int, billed_out: int) -> tuple[float, float, float]:
    pricing: ModelPricing = GEMINI_PRICING.get(model, GEMINI_PRICING[DEFAULT_GEMINI_MODEL])
    non_cached = max(0, prompt_tok - cached_tok)
    actual = (
        non_cached * pricing.input_per_1m
        + cached_tok * pricing.cached_input_per_1m
        + billed_out * pricing.output_per_1m
    ) / 1_000_000.0
    uncached = (prompt_tok * pricing.input_per_1m + billed_out * pricing.output_per_1m) / 1_000_000.0
    return round(actual, 7), round(uncached, 7), round(max(0.0, uncached - actual), 7)


class GeminiBackend(BaseProviderBackend):
    """Native Google GenAI backend with function declarations, thought_signature replay, and prefix caching."""

    def __init__(
        self,
        model: str,
        api_keys: list[str],
        *,
        temperature: float = 0.2,
        explicit_cache: bool = False,
        rotate_keys: bool = True,
        use_native_tools: bool = True,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        from google import genai
        from google.genai import types

        super().__init__(
            "gemini",
            model,
            api_keys,
            temperature=temperature,
            rotate_keys=rotate_keys,
            use_native_tools=use_native_tools,
            min_call_interval_s=LLM_CLIENT.gemini_min_interval_s,
            cache_mode="implicit",
        )
        self._genai = genai
        self._types = types
        self._cache_name: str | None = None
        self._tool_declarations = list(_gemini_tool_declarations())
        self._fc_parts: dict[str, Any] = {}
        self._client = genai.Client(api_key=self._keys.current)

        if explicit_cache:
            self._init_explicit_cache(system_prompt)

    def _prefix_config(self, system_prompt: str) -> dict[str, Any]:
        """Single shared builder for system_instruction + native tool declarations."""
        cfg: dict[str, Any] = {"system_instruction": self._effective_system_prompt(system_prompt)}
        if self._compat.native_tools:
            cfg["tools"] = [self._types.Tool(function_declarations=self._tool_declarations)]
        return cfg

    def _init_explicit_cache(self, system_prompt: str) -> None:
        types = self._types
        try:
            cfg: dict[str, Any] = {
                "display_name": "fieldaudit_sys_prompt",
                "ttl": LLM_CLIENT.gemini_explicit_cache_ttl,
                **self._prefix_config(system_prompt),
            }
            cache_cfg = types.CreateCachedContentConfig(**cfg)
            self._saved_prefix = cache_cfg.model_dump(mode="json", exclude_none=True)
            self._cache_name = self._client.caches.create(model=self.model, config=cache_cfg).name
            self.cache_mode = "explicit"
        except Exception as exc:
            logger.info("Using Gemini implicit prefix caching (%s)", clip_text(str(exc), 100))

    def _on_key_rotated(self, new_key: str) -> None:
        self._client = self._genai.Client(api_key=new_key)
        self._cache_name = None
        self.cache_mode = "implicit"

    def _build_contents(self, history: list[dict[str, Any]]) -> list[Any]:
        types = self._types
        contents: list[Any] = []
        id_to_name: dict[str, str] = {}
        active_cids: set[str] = set()

        for m in history:
            role = m.get("role")
            if role == "assistant" and m.get("tool_calls"):
                text = str(m.get("content") or "").strip()
                parts = [types.Part.from_text(text=text)] if text else []
                for tc in m["tool_calls"]:
                    cid = str(tc.get("id") or "")
                    fn = tc.get("function") or {}
                    fname = str(fn.get("name") or "")
                    raw_a = fn.get("arguments") or "{}"
                    parsed_a = json.loads(raw_a) if isinstance(raw_a, str) else dict(raw_a)
                    id_to_name[cid] = fname
                    active_cids.add(cid)
                    if self._compat.native_tools:
                        parts.append(self._fc_parts.get(cid) or types.Part.from_function_call(name=fname, args=parsed_a))
                    else:
                        parts.append(types.Part.from_text(text=json.dumps({"tool": fname, **parsed_a})))
                contents.append(types.Content(role="model", parts=parts))
            elif role == "tool":
                raw = str(m.get("content") or "{}")
                if self._compat.native_tools:
                    try:
                        obj = json.loads(raw)
                        resp_obj = obj if isinstance(obj, dict) else {"result": obj}
                    except json.JSONDecodeError:
                        resp_obj = {"result": raw}
                    fn_name = id_to_name.get(str(m.get("tool_call_id") or ""), "tool")
                    part = types.Part.from_function_response(name=fn_name, response=resp_obj)
                else:
                    part = types.Part.from_text(text=raw)
                contents.append(types.Content(role="user", parts=[part]))
            else:
                contents.append(
                    types.Content(
                        role="model" if role == "assistant" else "user",
                        parts=[types.Part.from_text(text=str(m.get("content") or ""))],
                    )
                )

        # Drop cached SDK Part / thought_signature objects once their turns have been compacted out of history.
        if len(self._fc_parts) > len(active_cids):
            for stale_cid in [k for k in self._fc_parts if k not in active_cids]:
                del self._fc_parts[stale_cid]
        return contents

    def _build_config(self, system_prompt: str) -> Any:
        types = self._types
        cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "max_output_tokens": LLM_CLIENT.gemini_max_output_tokens,
        }
        if self._compat.thinking:
            cfg["thinking_config"] = types.ThinkingConfig(
                thinking_budget=LLM_CLIENT.gemini_thinking_budget, include_thoughts=True
            )
        if self._cache_name:
            cfg["cached_content"] = self._cache_name
        else:
            cfg.update(self._prefix_config(system_prompt))
        if self._compat.native_tools:
            cfg["tool_config"] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.ANY)
            )
        else:
            cfg["response_mime_type"] = "application/json"
        return types.GenerateContentConfig(**cfg)

    def complete(self, system_prompt: str, history: list[dict[str, Any]]) -> RawCompletion:
        max_attempts = 5 if len(self._keys) == 1 else max(8, len(self._keys) * 3)

        def _call(attempt: int) -> Any:
            try:
                contents = self._build_contents(history)
                config = self._build_config(system_prompt)
                self.last_prompt = {
                    "model": self.model,
                    "contents": [c.model_dump(mode="json", exclude_none=True) for c in contents],
                    "config": config.model_dump(mode="json", exclude_none=True),
                }
                if self._cache_name:
                    self.last_prompt["cached_prefix"] = self._saved_prefix
                resp = self._client.models.generate_content(model=self.model, contents=contents, config=config)
            except Exception as exc:
                msg = str(exc)
                if "thinking" in msg.lower() and self._compat.thinking:
                    self._compat.thinking = False
                    raise RetryableAPIError(exc) from exc
                if self._compat.native_tools and is_gemini_native_tool_rejection(msg):
                    self._compat.native_tools = False
                    self._cache_name = None
                    self.cache_mode = "implicit"
                    logger.warning("Gemini model %s rejected native tools; falling back to JSON mode.", self.model)
                    raise RetryableAPIError(exc) from exc
                if is_auth_error(msg) or "404" in msg:
                    rotated, wait_s = self._rotate_key(mark_bad=True)
                    if rotated:
                        raise RetryableAPIError(exc, delay_s=wait_s) from exc
                    raise
                rl = classify_rate_limit(exc)
                if rl.kind == "daily":
                    logger.warning(
                        "Gemini daily/quota limit on key#%d (%s); rotating or failing fast.",
                        self._keys.slot,
                        rl.detail,
                    )
                    rotated, wait_s = self._rotate_key(mark_bad=True)
                    if rotated:
                        raise RetryableAPIError(exc, delay_s=wait_s) from exc
                    raise DailyQuotaError(
                        f"Gemini daily/quota limit exhausted on all keys: {rl.detail}"
                    ) from exc
                if rl.kind == "rpm":
                    cd_s = min(65.0, max(15.0, rl.retry_after_s or 35.0))
                    rotated, wait_s = self._rotate_key(cooldown_s=cd_s)
                    if rotated:
                        raise RetryableAPIError(exc, delay_s=wait_s) from exc
                    delay_s = min(65.0, rl.retry_after_s or min(35.0, 10.0 * (attempt + 1)))
                    raise RetryableAPIError(exc, delay_s=delay_s) from exc
                if is_transient_error(msg, exc):
                    raise RetryableAPIError(exc, delay_s=min(8.0, 1.5 * (1.6 ** attempt))) from exc
                raise

            if not getattr(resp, "function_calls", None) and not (getattr(resp, "text", None) or "").strip():
                logger.warning("Gemini returned empty response on attempt %d; retrying.", attempt + 1)
                raise RetryableAPIError("empty_gemini_candidate", delay_s=1.0)
            return resp

        resp = run_with_retry(max_attempts, "Gemini", lambda: self._pacer, _call)
        return self._parse_response(resp, len(history))

    def _parse_response(self, resp: Any, history_len: int) -> RawCompletion:
        tool_call_id: str | None = None
        tool_name: str | None = None
        tool_args: dict[str, Any] | None = None
        dropped_calls: list[str] = []
        raw_text = ""

        fcs = getattr(resp, "function_calls", None) or []
        if fcs:
            tool_name = str(getattr(fcs[0], "name", "") or "")
            raw_a = getattr(fcs[0], "args", None)
            tool_args = dict(raw_a) if isinstance(raw_a, dict) else {}
            tool_call_id = str(getattr(fcs[0], "id", None) or f"gemini_call_{history_len + 1}")
            dropped_calls = [str(getattr(fc, "name", "unknown")) for fc in fcs[1:]]

        candidates = getattr(resp, "candidates", None) or []
        content = getattr(candidates[0], "content", None) if candidates else None
        parts = getattr(content, "parts", None) or []
        summaries: list[str] = []
        text_bits: list[str] = []
        for part in parts:
            if tool_call_id and getattr(part, "function_call", None) is not None:
                self._fc_parts.setdefault(tool_call_id, part)
            if getattr(part, "text", None):
                if getattr(part, "thought", False):
                    summaries.append(part.text)
                else:
                    text_bits.append(part.text)
        if parts:
            raw_text = (" " if fcs else "").join(text_bits).strip()
        elif not fcs:
            raw_text = (getattr(resp, "text", None) or "").strip()

        um = getattr(resp, "usage_metadata", None)
        p_tok = int(getattr(um, "prompt_token_count", 0) or 0)
        c_tok = int(getattr(um, "cached_content_token_count", 0) or 0)
        o_tok = int(getattr(um, "candidates_token_count", 0) or 0)
        th_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
        cost, uncached, savings = compute_gemini_cost(self.model, p_tok, c_tok, o_tok + th_tok)

        return RawCompletion(
            text=raw_text,
            thought_summary="\n".join(summaries),
            model=self.model,
            prompt_tokens=p_tok,
            cached_tokens=c_tok,
            output_tokens=o_tok,
            thought_tokens=th_tok,
            total_tokens=int(getattr(um, "total_token_count", p_tok + o_tok + th_tok) or 0),
            cost_usd=cost,
            cost_without_cache_usd=uncached,
            cache_savings_usd=savings,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_args=tool_args,
            dropped_tool_calls=tuple(dropped_calls),
        )

    def close(self) -> None:
        self._fc_parts.clear()
        if self._cache_name:
            try:
                self._client.caches.delete(name=self._cache_name)
            except Exception:
                pass
            self._cache_name = None
