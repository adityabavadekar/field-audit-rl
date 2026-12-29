"""Production provider-agnostic LLM inspection agent with prefix-cache and cost telemetry."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from fieldaudit.agents.backends import (
    GeminiBackend,
    LLMBackend,
    OpenRouterBackend,
    RawCompletion,
    TurnTelemetry,
    create_backend,
    extract_json_object,
    load_local_api_keys,
)
from fieldaudit.agents.backends import compact_tool_reference as _compact_tool_reference
from fieldaudit.agents.backends import is_tiny_model as _is_tiny_model
from fieldaudit.agents.context import (
    DEFAULT_POLICY,
    ContextPolicy,
    InspectionContext,
    call_text,
    status,
)
from fieldaudit.constants import LLMProvider
from fieldaudit.prompts import PARALLEL_TOOL_CALL_NOTICE, SYSTEM_PROMPT
from fieldaudit.schemas import Observation
from fieldaudit.tool_contracts import clip_text, format_tool_result_text


def format_agent_obs_parts(
    obs: Observation, *, dropped_calls: tuple[str, ...] = ()
) -> tuple[str, str]:
    """Format the model-facing observation body and status line separately (no append-then-split churn)."""
    lines: list[str] = []

    if obs.bumper_collisions > 0 or obs.entity_collisions > 0:
        c_parts = []
        if obs.bumper_collisions > 0:
            c_parts.append(f"wall={obs.bumper_collisions}")
        if obs.entity_collisions > 0:
            c_parts.append(f"entity={obs.entity_collisions}")
        lines.append("Collisions: " + ", ".join(c_parts))

    if obs.active_reflex is not None:
        lines.append(f"Reflex: {obs.active_reflex}")

    if obs.repetition_warning:
        lines.append(f"Warning: {obs.repetition_warning}")

    if obs.proximity_warnings:
        w_strs = [
            f"{w.hazard_type} d={w.distance_m}m brg={w.relative_bearing_deg:+.0f}°"
            + (f" eta={w.eta_sec}s" if w.eta_sec is not None else "")
            + f" ({w.detail})"
            for w in obs.proximity_warnings
        ]
        lines.append("Proximity warnings: " + "; ".join(w_strs))

    if obs.step == 0:
        briefing = (obs.last_tool_result or {}).get("briefing")
        if briefing:
            lines.append(f"Briefing: {briefing}")
        if obs.initial_map:
            lines.append("")
            lines.append(obs.initial_map)
    else:
        if obs.last_tool is not None:
            badge = "OK" if obs.last_tool_ok else "FAIL"
            lines.append("")
            lines.append(f"Last action: {obs.last_tool} [{badge}]")
            body = format_tool_result_text(obs.last_tool, obs.last_tool_result)
            if body:
                lines.append(body)
        if obs.local_view:
            lines.append("")
            lines.append(obs.local_view)

    if dropped_calls:
        lines.append("")
        lines.append(f"Notice: {PARALLEL_TOOL_CALL_NOTICE} Unexecuted: {', '.join(dropped_calls)}")

    return "\n".join(lines), status(obs)


def format_agent_obs(obs: Observation, *, dropped_calls: tuple[str, ...] = ()) -> str:
    """Format the model-facing observation using a compact plain-text template (no JSON bloat)."""
    body, status_line = format_agent_obs_parts(obs, dropped_calls=dropped_calls)
    return f"{body}\n{status_line}" if body else status_line


class LLMAgent:
    """Provider-agnostic inspection agent handling observation formatting, turn history, and telemetry."""

    def __init__(
        self,
        provider: LLMProvider | str = LLMProvider.OPENROUTER,
        model: str | None = None,
        *,
        temperature: float = 0.2,
        explicit_cache: bool = False,
        enable_free_fallback: bool = True,
        use_native_tools: bool = True,
        backend: LLMBackend | None = None,
        context_policy: ContextPolicy = DEFAULT_POLICY,
    ) -> None:
        self.provider = LLMProvider(provider)
        self._backend: LLMBackend = (
            backend
            if backend is not None
            else create_backend(
                self.provider,
                model,
                temperature=temperature,
                explicit_cache=explicit_cache,
                enable_free_fallback=enable_free_fallback,
                use_native_tools=use_native_tools,
            )
        )
        self.context = InspectionContext(context_policy)
        self._history: list[dict[str, Any]] = []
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
        text = format_agent_obs(obs, dropped_calls=self._pending_dropped_calls)
        self._pending_dropped_calls = ()
        return text

    def _format_obs_parts(self, obs: Observation) -> tuple[str, str]:
        parts = format_agent_obs_parts(obs, dropped_calls=self._pending_dropped_calls)
        self._pending_dropped_calls = ()
        return parts

    def _record_completion(self, obs_step: int, comp: RawCompletion) -> tuple[dict[str, Any], str]:
        """Parse a backend completion into (action_dict, thought) and append assistant turn to history."""
        if comp.tool_name and comp.tool_args is not None:
            args = comp.tool_args
            unwrapped = (
                args["arguments"]
                if list(args.keys()) == ["arguments"] and isinstance(args.get("arguments"), dict)
                else args
            )
            action_dict: dict[str, Any] = {"tool": comp.tool_name, **unwrapped}
            thought = clip_text((comp.text or comp.reasoning_text or "").strip(), 240)
            call_id = comp.tool_call_id or f"call_{obs_step + 1}"
            self._history.append(
                {
                    "role": "assistant",
                    "content": "",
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
            self._pending_dropped_calls = comp.dropped_tool_calls
            return action_dict, thought

        self._pending_dropped_calls = ()
        try:
            parsed = extract_json_object(comp.text)
            thought = clip_text(str(parsed.get("thought", "") or comp.reasoning_text).strip(), 200)
            raw_act = parsed.get("action") if isinstance(parsed.get("action"), dict) else parsed
            if isinstance(raw_act, dict) and ("tool" in raw_act or "name" in raw_act):
                nested_key = next(
                    (k for k in ("arguments", "parameters", "params", "args") if isinstance(raw_act.get(k), dict)),
                    None,
                )
                if nested_key is not None:
                    action_dict = {
                        "tool": raw_act.get("tool") or raw_act.get("name"),
                        **raw_act[nested_key],
                    }
                else:
                    action_dict = raw_act
            else:
                action_dict = raw_act
        except (ValueError, TypeError) as exc:
            thought = f"JSON parse error: {exc}"
            action_dict = {"tool": "invalid_json"}

        if not isinstance(action_dict, dict):
            action_dict = {"tool": "invalid_json"}
        action_dict.pop("thought", None)
        action_dict.pop("reasoning", None)
        self._history.append({"role": "assistant", "content": call_text(action_dict)})
        return action_dict, thought

    def replay_turn(self, obs: Observation, step_rec: dict[str, Any]) -> str:
        """Deterministically replay a previously logged step into context/history without calling the LLM."""
        if "_format_obs" in self.__dict__:
            obs_body, obs_status = self._format_obs(obs), None
        else:
            obs_body, obs_status = self._format_obs_parts(obs)
        self._history = self.context.observe(
            obs,
            obs_body,
            self.turns[-1].action if self.turns else None,
            self._history[-1] if self.turns else None,
            status_line=obs_status,
        )
        compacted_turns = self.context.last_batch
        compacted_total = self.context.cut
        context_messages = len(self._history)
        memory_block = self.context.last_memory

        raw_action = step_rec.get("action")
        if isinstance(raw_action, dict):
            action_dict = dict(raw_action)
        else:
            action_dict = {"tool": str(step_rec.get("tool") or "invalid_json")}

        tool_name = str(action_dict.get("tool") or "")
        use_native = bool(getattr(getattr(self._backend, "_compat", None), "native_tools", False))
        if use_native and tool_name and tool_name != "invalid_json":
            tool_args = {k: v for k, v in action_dict.items() if k != "tool"}
            self._history.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"resume_call_{obs.step + 1}",
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps(tool_args, separators=(",", ":")),
                            },
                        }
                    ],
                }
            )
            dropped = step_rec.get("dropped_tool_calls") or ()
            self._pending_dropped_calls = tuple(str(x) for x in dropped)
        else:
            self._history.append({"role": "assistant", "content": call_text(action_dict)})
            self._pending_dropped_calls = ()

        prompt_tok = int(step_rec.get("prompt_tokens") or 0)
        cached_tok = int(step_rec.get("cached_tokens") or 0)
        out_tok = int(step_rec.get("output_tokens") or 0)
        thought_tok = int(step_rec.get("thought_tokens") or 0)
        cost_usd = float(step_rec.get("cost_usd") or 0.0)
        uncached_cost = float(step_rec.get("cost_without_cache_usd") or cost_usd)
        cache_savings = float(step_rec.get("cache_savings_usd") or 0.0)
        self.cum_cost_usd = round(self.cum_cost_usd + cost_usd, 7)

        tele = TurnTelemetry(
            step=obs.step + 1,
            timestamp_utc=str(step_rec.get("timestamp_utc") or ""),
            provider=self.provider.value,
            model=self.model,
            cache_mode=self.cache_mode,
            latency_ms=float(step_rec.get("latency_ms") or 0.0),
            prompt_tokens=prompt_tok,
            cached_tokens=cached_tok,
            non_cached_input_tokens=max(0, prompt_tok - cached_tok),
            output_tokens=out_tok,
            thought_tokens=thought_tok,
            total_tokens=prompt_tok + out_tok + thought_tok,
            cache_hit_rate=float(
                step_rec.get("cache_hit_rate")
                if step_rec.get("cache_hit_rate") is not None
                else (round(cached_tok / prompt_tok, 4) if prompt_tok > 0 else 0.0)
            ),
            cost_usd=cost_usd,
            cost_without_cache_usd=uncached_cost,
            cache_savings_usd=cache_savings,
            cum_cost_usd=self.cum_cost_usd,
            thought=str(step_rec.get("thought") or ""),
            action=action_dict,
            prompt_json=str(step_rec.get("prompt_json") or ""),
            compacted_turns=compacted_turns,
            compacted_total=compacted_total,
            context_messages=context_messages,
            memory_block=memory_block,
        )
        self.turns.append(tele)
        return json.dumps(action_dict, sort_keys=True)

    def act(self, obs: Observation) -> tuple[str, TurnTelemetry]:
        if "_format_obs" in self.__dict__:
            obs_body, obs_status = self._format_obs(obs), None
        else:
            obs_body, obs_status = self._format_obs_parts(obs)
        self._history = self.context.observe(
            obs,
            obs_body,
            self.turns[-1].action if self.turns else None,
            self._history[-1] if self.turns else None,
            status_line=obs_status,
        )
        compacted_turns = self.context.last_batch
        compacted_total = self.context.cut
        context_messages = len(self._history)
        memory_block = self.context.last_memory
        t0 = time.perf_counter()
        comp = self._backend.complete(SYSTEM_PROMPT, self._history)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        saved_prompt = getattr(self._backend, "last_prompt", None) or {
            "system": SYSTEM_PROMPT,
            "messages": self._history,
        }
        prompt_json = json.dumps(saved_prompt, ensure_ascii=False, separators=(",", ":"))
        action_dict, thought = self._record_completion(obs.step, comp)
        self.cum_cost_usd = round(self.cum_cost_usd + comp.cost_usd, 7)

        tele = TurnTelemetry(
            step=obs.step + 1,
            timestamp_utc=datetime.now(UTC).isoformat(),
            provider=self.provider.value,
            model=comp.model,
            cache_mode=self.cache_mode,
            latency_ms=latency_ms,
            prompt_tokens=comp.prompt_tokens,
            cached_tokens=comp.cached_tokens,
            non_cached_input_tokens=max(0, comp.prompt_tokens - comp.cached_tokens),
            output_tokens=comp.output_tokens,
            thought_tokens=comp.thought_tokens,
            total_tokens=comp.total_tokens,
            cache_hit_rate=round(comp.cached_tokens / comp.prompt_tokens, 4)
            if comp.prompt_tokens > 0
            else 0.0,
            cost_usd=comp.cost_usd,
            cost_without_cache_usd=comp.cost_without_cache_usd,
            cache_savings_usd=comp.cache_savings_usd,
            cum_cost_usd=self.cum_cost_usd,
            thought=comp.thought_summary or thought,
            action=action_dict,
            prompt_json=prompt_json,
            compacted_turns=compacted_turns,
            compacted_total=compacted_total,
            context_messages=context_messages,
            memory_block=memory_block,
        )
        self.turns.append(tele)
        return json.dumps(action_dict, sort_keys=True), tele

    def summary_stats(self) -> dict[str, Any]:
        tot_prompt = sum(t.prompt_tokens for t in self.turns)
        tot_cached = sum(t.cached_tokens for t in self.turns)
        tot_out = sum(t.output_tokens for t in self.turns)
        tot_thought = sum(t.thought_tokens for t in self.turns)
        tot_lat_ms = sum(t.latency_ms for t in self.turns)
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
            "total_cost_usd": round(sum(t.cost_usd for t in self.turns), 6),
            "uncached_cost_usd": round(sum(t.cost_without_cache_usd for t in self.turns), 6),
            "cache_savings_usd": round(sum(t.cache_savings_usd for t in self.turns), 6),
            "compactions": sum(1 for t in self.turns if t.compacted_turns > 0),
            "compacted_turns_total": self.context.cut,
        }

    def turn_record_dict(self, tele: TurnTelemetry) -> dict[str, Any]:
        return asdict(tele)


__all__ = [
    "SYSTEM_PROMPT",
    "GeminiBackend",
    "LLMAgent",
    "LLMBackend",
    "OpenRouterBackend",
    "RawCompletion",
    "TurnTelemetry",
    "_compact_tool_reference",
    "_is_tiny_model",
    "load_local_api_keys",
]
