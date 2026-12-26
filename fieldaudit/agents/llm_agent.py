"""Production provider-agnostic LLM inspection agent with prefix-cache and cost telemetry."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from fieldaudit.agents.backends import (
    GeminiBackend,
    LLMBackend,
    OpenRouterBackend,
    RawCompletion,
    TurnTelemetry,
    compact_tool_reference as _compact_tool_reference,
    create_backend,
    extract_json_object,
    is_tiny_model as _is_tiny_model,
    load_local_api_keys,
)
from fieldaudit.constants import LLM_CLIENT, LLMProvider
from fieldaudit.prompts import PARALLEL_TOOL_CALL_NOTICE, SYSTEM_PROMPT
from fieldaudit.schemas import Observation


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
        backend: LLMBackend | None = None,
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
            )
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
        compact: dict[str, Any] = {
            "step": obs.step,
            "max_steps": obs.max_steps,
            "steps_remaining": max(0, obs.max_steps - obs.step),
            "sim_time_s": obs.sim_time,
            "battery_pct": obs.battery,
            "cmms_queries_left": obs.doc_queries_remaining,
            "visual_captures_left": obs.snapshots_remaining,
            "pose": obs.pose.model_dump(),
            "collisions": {"wall": obs.bumper_collisions, "entity": obs.entity_collisions},
            "active_reflex": obs.active_reflex,
            "proximity_warnings": [w.model_dump() for w in obs.proximity_warnings],
            "logged_findings": [
                {
                    "asset_id": f.asset_id,
                    "room_id": f.room_id,
                    "fault_code": f.fault_code,
                    "proof_valid": f.had_valid_physical_proof,
                }
                for f in obs.logged_findings[-LLM_CLIENT.obs_logged_findings_cap :]
            ],
            "logged_findings_total": len(obs.logged_findings),
            "operated_mechanisms": obs.operated_mechanisms,
            "reported_limitations": [lim.model_dump() for lim in obs.reported_limitations],
            "visited_rooms": [r.room_id for r in obs.known_rooms if r.visited],
            "last_tool": obs.last_tool,
            "last_tool_ok": obs.last_tool_ok,
            "last_tool_result": obs.last_tool_result,
        }
        if obs.step == 0:
            compact["static_site_map"] = {
                "rooms": [r.model_dump(exclude={"visited"}) for r in obs.known_rooms],
                "nominal_doorways": [d.model_dump() for d in obs.static_doorways],
                "docks": [dk.model_dump() for dk in obs.static_docks],
            }
        if self._pending_dropped_calls:
            compact["unexecuted_parallel_tool_calls"] = list(self._pending_dropped_calls)
            compact["tool_call_notice"] = PARALLEL_TOOL_CALL_NOTICE
            self._pending_dropped_calls = ()
        return json.dumps(compact, separators=(",", ":"))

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
            thought = (comp.text or comp.reasoning_text or "")[:240].strip()
            call_id = comp.tool_call_id or f"call_{obs_step + 1}"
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
            return action_dict, thought

        self._pending_dropped_calls = ()
        try:
            parsed = extract_json_object(comp.text)
            thought = str(parsed.get("thought", "") or comp.reasoning_text[:200]).strip()
            raw_act = parsed.get("action") if isinstance(parsed.get("action"), dict) else parsed
            if (
                isinstance(raw_act, dict)
                and isinstance(raw_act.get("arguments"), dict)
                and ("tool" in raw_act or "name" in raw_act)
            ):
                action_dict = {"tool": raw_act.get("tool") or raw_act.get("name"), **raw_act["arguments"]}
            else:
                action_dict = raw_act
        except Exception as exc:
            thought = f"JSON parse error: {exc}"
            action_dict = {"tool": "invalid_json", "raw": comp.text[:120]}

        hist_payload = {"thought": thought, "action": action_dict} if thought else action_dict
        self._history.append({"role": "assistant", "content": json.dumps(hist_payload, separators=(",", ":"))})
        return action_dict, thought

    def act(self, obs: Observation) -> tuple[str, TurnTelemetry]:
        obs_msg = self._format_obs(obs)
        if self._pending_tool_call_id is not None:
            self._history.append({"role": "tool", "tool_call_id": self._pending_tool_call_id, "content": obs_msg})
            self._pending_tool_call_id = None
        else:
            self._history.append({"role": "user", "content": obs_msg})

        t0 = time.perf_counter()
        comp = self._backend.complete(SYSTEM_PROMPT, self._history)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        action_dict, thought = self._record_completion(obs.step, comp)
        self.cum_cost_usd = round(self.cum_cost_usd + comp.cost_usd, 7)

        tele = TurnTelemetry(
            step=obs.step + 1,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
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
            cache_hit_rate=round(comp.cached_tokens / comp.prompt_tokens, 4) if comp.prompt_tokens > 0 else 0.0,
            cost_usd=comp.cost_usd,
            cost_without_cache_usd=comp.cost_without_cache_usd,
            cache_savings_usd=comp.cache_savings_usd,
            cum_cost_usd=self.cum_cost_usd,
            thought=comp.thought_summary or thought,
            action=action_dict,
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
        }

    def turn_record_dict(self, tele: TurnTelemetry) -> dict[str, Any]:
        return asdict(tele)


__all__ = [
    "GeminiBackend",
    "LLMAgent",
    "LLMBackend",
    "OpenRouterBackend",
    "RawCompletion",
    "SYSTEM_PROMPT",
    "TurnTelemetry",
    "_compact_tool_reference",
    "_is_tiny_model",
    "load_local_api_keys",
]
