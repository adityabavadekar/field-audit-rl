"""Production OpenAI-compatible backend (OpenRouter, Ollama, vLLM)."""

from __future__ import annotations

import json
from typing import Any

from fieldaudit.agents.backends.base import (
    BaseProviderBackend,
    RawCompletion,
    RetryableAPIError,
    run_with_retry,
)
from fieldaudit.agents.backends.resilience import (
    DailyQuotaError,
    FreeModelFallback,
    apply_local_serving_kwargs,
    classify_rate_limit,
    is_auth_error,
    is_openai_native_tool_rejection,
    is_transient_error,
)
from fieldaudit.constants import LLM_CLIENT, OPENROUTER_BASE_URL
from fieldaudit.logging import get_logger
from fieldaudit.schemas import openai_tool_schemas

logger = get_logger("agents.openai_compat")


class OpenRouterBackend(BaseProviderBackend):
    """OpenAI-compatible client (OpenRouter, NVIDIA NIM, Ollama, vLLM) with native tools and key-ring resilience."""

    def __init__(
        self,
        model: str,
        api_keys: list[str],
        *,
        temperature: float = 0.2,
        base_url: str = OPENROUTER_BASE_URL,
        enable_free_fallback: bool = True,
        use_native_tools: bool = True,
        min_call_interval_s: float = LLM_CLIENT.openrouter_min_interval_s,
        max_tokens: int = LLM_CLIENT.openrouter_max_tokens,
        max_history_messages: int | None = None,
        pool_name: str = "openrouter",
        cache_mode: str = "openrouter_prefix",
        timeout_s: float = 120.0,
    ) -> None:
        from openai import OpenAI

        self._models = FreeModelFallback(model, enabled=enable_free_fallback)
        super().__init__(
            pool_name,
            self._models.current,
            api_keys,
            temperature=temperature,
            rotate_keys=True,
            use_native_tools=use_native_tools,
            min_call_interval_s=min_call_interval_s,
            cache_mode=cache_mode,
        )
        self._OpenAI = OpenAI
        self._base_url = base_url
        self._max_tokens = max_tokens
        self._timeout_s = float(timeout_s)
        # max_history_messages is accepted for backwards compatibility. The agent owns history.
        self._tool_schemas = openai_tool_schemas() if use_native_tools else None
        self._client = self._make_client(self._keys.current)

    def _make_client(self, api_key: str) -> Any:
        headers = dict(LLM_CLIENT.openrouter_headers) if "openrouter.ai" in self._base_url else {}
        return self._OpenAI(
            base_url=self._base_url,
            api_key=api_key,
            default_headers=headers or None,
            timeout=self._timeout_s,
            max_retries=0,
        )

    def _on_key_rotated(self, new_key: str) -> None:
        self._client.close()
        self._client = self._make_client(new_key)

    def _build_messages(self, system_prompt: str, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"role": "system", "content": self._effective_system_prompt(system_prompt)}, *history]

    def _build_request_kwargs(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self._max_tokens,
        }
        apply_local_serving_kwargs(kwargs, self._base_url)
        if self._compat.native_tools and self._tool_schemas:
            kwargs["tools"] = self._tool_schemas
            kwargs["tool_choice"] = "auto"
            if self._compat.parallel_tool_calls:
                kwargs["parallel_tool_calls"] = False
        elif self._compat.response_format:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def complete(self, system_prompt: str, history: list[dict[str, Any]]) -> RawCompletion:
        messages = self._build_messages(system_prompt, history)
        max_attempts = max(18, len(self._keys) * 4 + len(self._models) * 2)
        same_model_retries = 0

        def _call(attempt: int) -> Any:
            nonlocal messages, same_model_retries
            try:
                request = self._build_request_kwargs(messages)
                self.last_prompt = request
                return self._client.chat.completions.create(**request)
            except Exception as exc:
                msg = str(exc)
                if self._compat.parallel_tool_calls and "parallel_tool_calls" in msg.lower():
                    self._compat.parallel_tool_calls = False
                    raise RetryableAPIError(exc) from exc
                if self._compat.response_format and "response_format" in msg.lower():
                    self._compat.response_format = False
                    raise RetryableAPIError(exc) from exc
                if self._compat.native_tools and is_openai_native_tool_rejection(msg):
                    self._compat.native_tools = False
                    messages = self._build_messages(system_prompt, history)
                    logger.warning("Model %s rejected native tools; falling back to JSON prompt mode.", self.model)
                    raise RetryableAPIError(exc) from exc
                if is_auth_error(msg):
                    rotated, wait_s = self._rotate_key(mark_bad=True)
                    if rotated:
                        raise RetryableAPIError(exc, delay_s=wait_s) from exc
                    raise
                rl = classify_rate_limit(exc)
                if rl.kind == "daily":
                    logger.warning(
                        "%s daily/quota limit on key#%d (%s); rotating or failing fast.",
                        self._pool_name,
                        self._keys.slot,
                        rl.detail,
                    )
                    rotated, wait_s = self._rotate_key(mark_bad=True)
                    if rotated:
                        same_model_retries = 0
                        raise RetryableAPIError(exc, delay_s=wait_s) from exc
                    nxt_model = self._models.rotate()
                    if nxt_model is not None:
                        self.model = nxt_model
                        same_model_retries = 0
                        self._on_key_rotated(self._keys.reset())
                        raise RetryableAPIError(exc) from exc
                    raise DailyQuotaError(
                        f"{self._pool_name} daily/quota limit exhausted on all keys: {rl.detail}"
                    ) from exc
                if rl.kind == "rpm":
                    if rl.shared_upstream:
                        delay_s = min(
                            30.0,
                            max(rl.retry_after_s or 0.0, 2.0 * (1.45 ** min(attempt, 8))),
                        )
                        logger.warning(
                            "%s upstream rate limit (%s); retrying in %.1fs (attempt %d/%d).",
                            self._pool_name,
                            rl.detail,
                            delay_s,
                            attempt + 1,
                            max_attempts,
                        )
                        if attempt > 0 and attempt % 3 == 0:
                            self._rotate_key(cooldown_s=0.0)
                        raise RetryableAPIError(exc, delay_s=delay_s) from exc
                    cd_s = min(65.0, max(15.0, rl.retry_after_s or 25.0))
                    rotated, wait_s = self._rotate_key(cooldown_s=cd_s)
                    if rotated:
                        same_model_retries = 0
                        delay_s = min(65.0, max(wait_s, rl.retry_after_s or 0.0))
                        raise RetryableAPIError(exc, delay_s=delay_s) from exc
                    nxt_model = self._models.rotate()
                    if nxt_model is not None:
                        self.model = nxt_model
                        same_model_retries = 0
                        self._on_key_rotated(self._keys.reset())
                        raise RetryableAPIError(exc) from exc
                    delay_s = min(65.0, rl.retry_after_s or min(30.0, 5.0 * (attempt + 1)))
                    raise RetryableAPIError(exc, delay_s=delay_s) from exc
                if is_transient_error(msg, exc) or "404" in msg:
                    if "404" not in msg and same_model_retries < 2:
                        same_model_retries += 1
                        raise RetryableAPIError(exc, delay_s=2.5 * same_model_retries) from exc
                    rotated, wait_s = self._rotate_key(cooldown_s=0.0)
                    if rotated:
                        same_model_retries = 0
                        raise RetryableAPIError(exc, delay_s=wait_s) from exc
                    nxt_model = self._models.rotate()
                    if nxt_model is not None:
                        self.model = nxt_model
                        same_model_retries = 0
                        self._on_key_rotated(self._keys.reset())
                        raise RetryableAPIError(exc) from exc
                    raise RetryableAPIError(exc, delay_s=min(14.0, 2.5 * (1.5 ** attempt))) from exc
                raise

        label = self._pool_name.capitalize()
        resp = run_with_retry(max_attempts, label, lambda: self._pacer, _call)
        return self._parse_response(resp)

    def _parse_response(self, resp: Any) -> RawCompletion:
        msg_obj = resp.choices[0].message
        raw_text = (msg_obj.content or "").strip()
        reasoning_text = str(
            getattr(msg_obj, "reasoning", None) or getattr(msg_obj, "reasoning_content", None) or ""
        ).strip()

        tool_call_id: str | None = None
        tool_name: str | None = None
        tool_args: dict[str, Any] | None = None
        dropped_calls: list[str] = []
        tcalls = getattr(msg_obj, "tool_calls", None)
        if tcalls:
            dropped_calls = [
                str(getattr(tc.function, "name", "unknown"))
                for tc in tcalls[1:]
                if getattr(tc, "function", None)
            ]
            tool_call_id = str(getattr(tcalls[0], "id", "call_0"))
            fn = getattr(tcalls[0], "function", None)
            if fn is not None:
                tool_name = str(getattr(fn, "name", ""))
                raw_args = getattr(fn, "arguments", "{}") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    tool_args = parsed_args if isinstance(parsed_args, dict) else {}
                except json.JSONDecodeError:
                    raw_text = raw_args
        if not raw_text and not tool_name and reasoning_text:
            raw_text = reasoning_text

        usage = resp.usage
        prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        p_det = getattr(usage, "prompt_tokens_details", None)
        c_det = getattr(usage, "completion_tokens_details", None)
        cached_tok = int(getattr(p_det, "cached_tokens", 0) or 0) if p_det else 0
        thought_tok = int(getattr(c_det, "reasoning_tokens", 0) or 0) if c_det else 0
        raw_cost = getattr(usage, "cost", None)
        if raw_cost is None and isinstance(getattr(usage, "model_extra", None), dict):
            raw_cost = usage.model_extra.get("cost")
        cost_usd = round(float(raw_cost or 0.0), 7)

        return RawCompletion(
            text=raw_text,
            model=getattr(resp, "model", None) or self.model,
            prompt_tokens=prompt_tok,
            cached_tokens=cached_tok,
            output_tokens=comp_tok,
            thought_tokens=thought_tok,
            total_tokens=int(getattr(usage, "total_tokens", prompt_tok + comp_tok) or 0),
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
