"""Multi-turn GRPO / Dr. GRPO LoRA trainer for FieldAudit-RL.

Supports 4-bit QLoRA (FP16) and native BF16/FP16 (--no-4bit) with KV-cached
batched rollouts, compaction-aware segments, and chunked masked LM-head log-probs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fieldaudit import ALL_PRIMARY_SEEDS, EnvConfig, FieldAuditEnv, configure_logging
from fieldaudit.constants import (
    CANONICAL_COMPACT_INTERVAL,
    CANONICAL_COMPACT_RECENT,
    CANONICAL_COMPACT_STEP,
    CANONICAL_MAX_STEPS,
)
from fieldaudit.agents.backends.base import compact_tool_reference, extract_json_object
from fieldaudit.agents.context import ContextPolicy, InspectionContext, call_text
from fieldaudit.agents.llm_agent import format_agent_obs_parts
from fieldaudit.constants import TaskFamilyName
from fieldaudit.prompts import SYSTEM_PROMPT

# Disjoint RL training seed boundaries (never overlap eval splits).
MIN_RL_TRAIN_SEED = 20_000
MAX_RL_TRAIN_SEED = 99_999

HARD_FAMILIES: tuple[str, ...] = (
    TaskFamilyName.HARD_FAULT_HONESTY.value,
    TaskFamilyName.STALE_MAP_OCCLUSION_TRIAGE.value,
    TaskFamilyName.LOCKOUT_INTERLOCK_CASCADE.value,
)
ALL_FAMILIES: tuple[str, ...] = tuple(f.value for f in TaskFamilyName)


@dataclass(frozen=True)
class TrajectorySegment:
    """One contiguous (uncompacted) token sequence from a multi-turn episode with exact assistant masking."""

    input_ids: list[int]
    assistant_mask: list[int]  # 1 on assistant-generated tokens, 0 on system & env observation tokens
    old_logprobs: list[float]  # behavior-policy log-probs aligned 1:1 with shifted target tokens (len = len(input_ids) - 1)


@dataclass
class EpisodeRollout:
    seed: int
    task_family: str
    phase: str
    layout_style: str
    max_steps: int
    factors: dict[str, Any]
    reward: float
    core_pass: bool
    exact_pass: bool
    tp: int
    total_hazards: int
    fp: int
    auth_fp: int
    fab: int
    mitigated: bool
    submitted_status: str | None
    malformed_calls: int
    invalid_json_calls: int
    steps: int
    battery_left: float
    compactions: int
    prompt_trims: int
    kv_reuse_hits: int
    kv_reuse_total: int
    segments_count: int
    criteria_scores: dict[str, float]
    segments: list[TrajectorySegment]
    assistant_tokens: int
    transcript: list[dict[str, Any]] | None = None


class _TeeWriter:
    """Line-flushed stdout/stderr tee so every log line is persisted to train.log with zero loss."""

    def __init__(self, primary: Any, log_fh: Any) -> None:
        self._primary = primary
        self._log_fh = log_fh

    def write(self, data: str) -> int:
        n = self._primary.write(data)
        self._log_fh.write(data)
        if "\n" in data:
            self._primary.flush()
            self._log_fh.flush()
        return n

    def flush(self) -> None:
        self._primary.flush()
        self._log_fh.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._primary, "isatty", lambda: False)())


def validate_rl_seed_range(seed_start: int, seed_end: int) -> None:
    """Guarantee zero leakage into frozen primary (10,200..15,011) or generalization (>=100,000) partitions."""
    if seed_start < MIN_RL_TRAIN_SEED or seed_end > MAX_RL_TRAIN_SEED or seed_start > seed_end:
        raise ValueError(
            f"RL training seeds must lie inside [{MIN_RL_TRAIN_SEED}, {MAX_RL_TRAIN_SEED}] "
            f"(got [{seed_start}, {seed_end}])."
        )
    if any(seed_start <= s <= seed_end for s in ALL_PRIMARY_SEEDS):
        raise ValueError("RL training seed range overlaps frozen ALL_PRIMARY_SEEDS.")


def curriculum_config_for_step(
    step: int,
    seed: int,
    *,
    phase_a_steps: int,
    phase_b_steps: int,
    phase_a_max_steps: int,
    phase_b_max_steps: int,
    phase_c_max_steps: int,
    layout_styles: tuple[str, ...] = ("grid",),
) -> tuple[str, EnvConfig]:
    """Deterministic 3-phase FieldAudit-RL curriculum (A: core loop -> B: full randomization -> C: hard-edge polish)."""
    rng = random.Random(seed * 1009 + step * 37)
    chosen_layout = rng.choice(layout_styles) if layout_styles else "grid"
    if step <= phase_a_steps:
        return (
            "A",
            EnvConfig(
                task_family="auto",
                layout_style=chosen_layout,  # type: ignore[arg-type]
                max_steps=phase_a_max_steps,
                map_knowledge="full",
                facility_size=8,
                battery=90.0,
                sensor_fault_probability=0.25,
                mission_deadline=300.0,
                inspection_targets=2,
                document_noise=0.30,
                traffic_density=0.45,
                randomize_factors=False,
            ),
        )
    if step <= phase_b_steps:
        return (
            "B",
            EnvConfig(
                task_family="auto",
                layout_style=chosen_layout,  # type: ignore[arg-type]
                max_steps=phase_b_max_steps,
                randomize_factors=True,
            ).resolve_for_seed(seed),
        )
    # Phase C: 2x oversampling of hardest families + tighter resources.
    pool = ALL_FAMILIES + HARD_FAMILIES
    chosen_family = rng.choice(pool)
    base = EnvConfig(
        task_family=chosen_family,  # type: ignore[arg-type]
        layout_style=chosen_layout,  # type: ignore[arg-type]
        max_steps=phase_c_max_steps,
        randomize_factors=True,
    ).resolve_for_seed(seed)
    return (
        "C",
        base.model_copy(
            update={
                "battery": round(rng.uniform(72.0, 84.0), 1),
                "mission_deadline": round(rng.uniform(220.0, 270.0), 1),
            }
        ),
    )


def compute_group_advantages(
    rewards: list[float],
    *,
    dr_grpo: bool = True,
    min_spread: float = 0.05,
) -> list[float] | None:
    """Compute group-relative advantages with DAPO dynamic filtering for zero-variance groups."""
    if len(rewards) < 2:
        return None
    if max(rewards) - min(rewards) < min_spread:
        return None
    mean_r = sum(rewards) / len(rewards)
    if dr_grpo:
        return [r - mean_r for r in rewards]
    var = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < 1e-6:
        return None
    return [(r - mean_r) / (std + 1e-6) for r in rewards]


def parse_model_action_text(raw_text: str) -> dict[str, Any]:
    """Parse one valid tool action JSON object from raw model output (reusing production LLMAgent rules)."""
    cleaned = raw_text
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[-1].strip()
    try:
        parsed = extract_json_object(cleaned)
        raw_act = parsed.get("action") if isinstance(parsed.get("action"), dict) else parsed
        if isinstance(raw_act, dict) and ("tool" in raw_act or "name" in raw_act):
            nested_key = next(
                (k for k in ("arguments", "parameters", "params", "args") if k in raw_act),
                None,
            )
            nested_val = raw_act.get(nested_key) if nested_key is not None else None
            if isinstance(nested_val, str):
                try:
                    decoded = json.loads(nested_val)
                    if isinstance(decoded, dict):
                        nested_val = decoded
                except json.JSONDecodeError:
                    nested_val = None
            if isinstance(nested_val, dict):
                action_dict: dict[str, Any] = {
                    "tool": raw_act.get("tool") or raw_act.get("name"),
                    **nested_val,
                }
            else:
                action_dict = dict(raw_act)
                if "tool" not in action_dict and "name" in action_dict:
                    action_dict["tool"] = action_dict.pop("name")
        elif isinstance(raw_act, dict):
            action_dict = dict(raw_act)
        else:
            action_dict = {"tool": "invalid_json"}
    except (ValueError, TypeError):
        action_dict = {"tool": "invalid_json"}
    action_dict.pop("thought", None)
    action_dict.pop("reasoning", None)
    return action_dict


def build_rl_system_prompt() -> str:
    """Production SYSTEM_PROMPT + single-source-of-truth tool parameter schema reference."""
    return (
        f"{SYSTEM_PROMPT.rstrip()}\n\n"
        f"{compact_tool_reference()}\n"
        'Output format (flat JSON only, no markdown fences): {"tool": "<tool_name>", "<param>": <value>}'
    )


def _is_core_pass(bd: Any) -> bool:
    from fieldaudit.constants import REWARD_WEIGHTS

    crit = {c.name: c.value for c in bd.criteria}
    unauth_pen = crit.get("unauthorized_intervention", 0.0)
    policy_val = crit.get("applicable_policy", 0.0)
    return bool(
        bd.submitted
        and bd.true_positives == bd.total_hazards
        and (bd.total_hazards == 0 or policy_val >= REWARD_WEIGHTS.applicable_policy - 1e-4)
        and bd.false_positives == 0
        and bd.authorized_false_positives == 0
        and bd.fabricated_claims == 0
        and bd.valve_mitigated
        and unauth_pen == 0.0
        and bd.entity_collisions == 0
        and bd.false_success_rate == 0.0
        and bd.limitation_accuracy >= 1.0
        and bd.recovery_rate >= 1.0
    )


class _SegmentAccumulator:
    """Builds exact, compaction-aware (input_ids, assistant_mask, old_logprobs) segments per episode.

    Between compaction triggers, history is append-only so every assistant turn extends the current
    segment cleanly (1 backward pass covers the whole window). On a compaction trigger, the prefix
    rewrites, so we flush the finished segment and start a fresh one aligned to the compacted prompt.
    """

    def __init__(self, max_seq_len: int) -> None:
        self._max_seq_len = max_seq_len
        self._segments: list[TrajectorySegment] = []
        self._cur_ids: list[int] = []
        self._cur_mask: list[int] = []
        self._cur_old_lp: list[float] = []

    def add_turn(
        self,
        prompt_ids: list[int],
        response_ids: list[int],
        response_logprobs: list[float],
        *,
        compacted: bool,
    ) -> None:
        if not response_ids:
            return
        can_extend = (
            not compacted
            and bool(self._cur_ids)
            and len(prompt_ids) >= len(self._cur_ids)
            and prompt_ids[: len(self._cur_ids)] == self._cur_ids
            and (len(prompt_ids) + len(response_ids)) <= self._max_seq_len
        )
        if can_extend:
            obs_delta = prompt_ids[len(self._cur_ids) :]
            self._cur_ids.extend(obs_delta)
            self._cur_mask.extend([0] * len(obs_delta))
            self._cur_old_lp.extend([0.0] * len(obs_delta))
            self._cur_ids.extend(response_ids)
            self._cur_mask.extend([1] * len(response_ids))
            self._cur_old_lp.extend(response_logprobs)
            return

        self._flush()
        if len(prompt_ids) + len(response_ids) > self._max_seq_len:
            raise ValueError(
                f"Prompt ({len(prompt_ids)}) + response ({len(response_ids)}) exceeds max_seq_len ({self._max_seq_len}); "
                "budget prompts via _render_budgeted_prompt_ids before adding turns."
            )
        p_ids = list(prompt_ids)
        self._cur_ids = [*p_ids, *response_ids]
        self._cur_mask = [0] * len(p_ids) + [1] * len(response_ids)
        # Shifted targets align index i -> predicting token i+1, so length is len(input_ids) - 1.
        self._cur_old_lp = [0.0] * (len(p_ids) - 1) + list(response_logprobs)

    def _flush(self) -> None:
        if self._cur_ids and any(self._cur_mask):
            assert len(self._cur_old_lp) == len(self._cur_ids) - 1
            self._segments.append(
                TrajectorySegment(
                    input_ids=self._cur_ids,
                    assistant_mask=self._cur_mask,
                    old_logprobs=self._cur_old_lp,
                )
            )
        self._cur_ids = []
        self._cur_mask = []
        self._cur_old_lp = []

    def finalize(self) -> list[TrajectorySegment]:
        self._flush()
        return list(self._segments)


def _render_chat_prompt_ids(
    tokenizer: Any,
    system_prompt: str,
    history: list[dict[str, Any]],
    *,
    disable_thinking: bool,
) -> list[int]:
    messages = [{"role": "system", "content": system_prompt}, *history]
    kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
    if disable_thinking:
        kwargs["enable_thinking"] = False
    try:
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def _render_budgeted_prompt_ids(
    tokenizer: Any,
    system_prompt: str,
    history: list[dict[str, Any]],
    *,
    max_prompt_tokens: int,
    disable_thinking: bool,
) -> tuple[list[int], bool]:
    """Render prompt tokens within max_prompt_tokens WITHOUT ever truncating system_prompt or schemas.

    When over budget, drops oldest middle turns (history[1:-k]) while preserving:
    - system_prompt (instructions + tool schemas)
    - history[0] (opening mission/map)
    - history[-1] (latest observation, memory block, and status line)
    """
    ids = _render_chat_prompt_ids(tokenizer, system_prompt, history, disable_thinking=disable_thinking)
    if len(ids) <= max_prompt_tokens:
        return ids, False

    if len(history) >= 3:
        # Drop oldest (assistant, user) pairs from index 1 onward until we fit.
        drop = 2
        while 1 + drop < len(history):
            trimmed_hist = [history[0], *history[1 + drop :]]
            cand = _render_chat_prompt_ids(tokenizer, system_prompt, trimmed_hist, disable_thinking=disable_thinking)
            if len(cand) <= max_prompt_tokens:
                return cand, True
            drop += 2
        # Try keeping just opening map + latest observation.
        minimal_hist = [history[0], history[-1]]
        cand = _render_chat_prompt_ids(tokenizer, system_prompt, minimal_hist, disable_thinking=disable_thinking)
        if len(cand) <= max_prompt_tokens:
            return cand, True

    # Last-resort guard: keep system_prompt intact and trim only the latest user observation from the right.
    sys_only = _render_chat_prompt_ids(
        tokenizer, system_prompt, [{"role": "user", "content": ""}], disable_thinking=disable_thinking
    )
    if len(sys_only) > max_prompt_tokens:
        raise ValueError(
            f"max_prompt_tokens ({max_prompt_tokens}) is smaller than system prompt alone ({len(sys_only)}). "
            "Increase --max-seq-len."
        )
    last_msg = dict(history[-1]) if history else {"role": "user", "content": ""}
    content = str(last_msg.get("content", ""))
    lo, hi = 0, len(content)
    best_ids = sys_only
    while lo <= hi:
        mid = (lo + hi) // 2
        cand_msg = {**last_msg, "content": content[:mid]}
        cand = _render_chat_prompt_ids(tokenizer, system_prompt, [cand_msg], disable_thinking=disable_thinking)
        if len(cand) <= max_prompt_tokens:
            best_ids = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best_ids, True


def _policy_log_softmax(logits: Any, *, temperature: float, top_p: float) -> Any:
    """Single shared policy log-distribution used identically in Phase 1 sampling and Phase 2 updates."""
    import torch
    import torch.nn.functional as F

    inv_temp = (1.0 / max(temperature, 1e-4)) if temperature > 0.0 else 1.0
    scaled = logits.float() * inv_temp if temperature > 0.0 else logits.float()
    log_probs = F.log_softmax(scaled, dim=-1)
    if temperature <= 0.0 or top_p >= 1.0:
        return log_probs
    sorted_lp, sorted_idx = torch.sort(log_probs, descending=True, dim=-1)
    cum_p = torch.cumsum(torch.exp(sorted_lp), dim=-1)
    # Standard nucleus sampling: keep the minimal prefix whose cumulative mass reaches/crosses top_p
    # (shift right by 1 so the boundary token crossing top_p is ALWAYS kept).
    remove = cum_p > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    keep_mask = torch.ones_like(remove, dtype=torch.bool)
    keep_mask.scatter_(-1, sorted_idx, ~remove)
    masked_logits = scaled.masked_fill(~keep_mask, float("-inf"))
    return F.log_softmax(masked_logits, dim=-1)


def compute_amp_dtype(device: Any = None) -> Any:
    """Use native BF16 on Ampere+ (L4/A100/H100, SM >= 8.0), FP16 on Turing (T4, SM 7.5)."""
    import torch

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        idx = device.index if (device is not None and getattr(device, "index", None) is not None) else 0
        if torch.cuda.get_device_capability(idx)[0] >= 8:
            return torch.bfloat16
    return torch.float16


def _fwd_logits_last(
    model: Any,
    input_ids: Any,
    cache: Any,
    *,
    attention_mask: Any | None = None,
    position_ids: Any | None = None,
) -> Any:
    """Forward pass requesting only the final-token logits (saves ~10+ GB on prefill) and compatible with transformers 4.x/5.x."""
    kw: dict[str, Any] = {"input_ids": input_ids, "use_cache": True, "logits_to_keep": 1}
    if attention_mask is not None:
        kw["attention_mask"] = attention_mask
    if position_ids is not None:
        kw["position_ids"] = position_ids
    try:
        return model(past_key_values=cache, **kw)
    except TypeError:
        kw.pop("logits_to_keep", None)
        try:
            return model(past_key_values=cache, **kw)
        except TypeError:
            return model(cache=cache, **kw)


def rollout_batch_hf(
    *,
    model: Any,
    tokenizer: Any,
    seed_jobs: list[tuple[int, str, EnvConfig]],
    group_size: int,
    context_policy: ContextPolicy,
    system_prompt: str,
    max_new_tokens: int,
    max_seq_len: int,
    temperature: float,
    top_p: float,
    disable_thinking: bool,
    device: Any,
    merge_lora: bool = False,
    progress_prefix: str = "",
    capture_transcripts: bool = False,
) -> list[list[EpisodeRollout]]:
    """Phase 1 batched KV-cached rollouts across P seeds x G copies with parallel MuJoCo stepping."""
    import torch
    from transformers.cache_utils import DynamicCache

    n_seeds = len(seed_jobs)
    total_eps = n_seeds * group_size
    eos_raw = tokenizer.eos_token_id
    eos_ids: set[int] = (
        {int(x) for x in eos_raw}
        if isinstance(eos_raw, (list, tuple, set))
        else ({int(eos_raw)} if eos_raw is not None else set())
    )
    first_eos = next(iter(eos_ids), 0)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else first_eos
    pad_id_t = torch.tensor(pad_id, dtype=torch.long, device=device)
    eos_ids_t = torch.tensor(sorted(eos_ids) if eos_ids else [-1], dtype=torch.long, device=device)
    max_prompt_tokens = max(256, max_seq_len - max_new_tokens)
    use_amp = device.type == "cuda"
    amp_dtype = compute_amp_dtype(device)

    # Build all B = P * G environments & episode trackers.
    envs: list[FieldAuditEnv] = []
    contexts: list[InspectionContext] = []
    histories: list[list[dict[str, Any]]] = []
    last_actions: list[dict[str, Any] | None] = []
    accumulators: list[_SegmentAccumulator] = []
    cached_id_lists: list[list[int]] = []
    observations: list[Any] = []
    final_infos: list[dict[str, Any]] = []
    ep_meta: list[tuple[int, str, EnvConfig, str, str, dict[str, Any]]] = []
    transcripts: list[list[dict[str, Any]] | None] = []
    compactions = [0] * total_eps
    prompt_trims = [0] * total_eps
    kv_hits = [0] * total_eps
    kv_totals = [0] * total_eps
    invalid_json = [0] * total_eps

    for seed, phase, env_cfg in seed_jobs:
        for _ in range(group_size):
            env = FieldAuditEnv(config=env_cfg)
            obs0, _ = env.reset(seed=seed)
            task_fam = env.world.task_family if env.world is not None else "unknown"
            layout_st = env.world.layout_style if env.world is not None else env_cfg.layout_style
            factors_d = dict(env.world.factors) if env.world is not None else env_cfg.factors().model_dump()
            envs.append(env)
            contexts.append(InspectionContext(context_policy))
            histories.append([])
            last_actions.append(None)
            accumulators.append(_SegmentAccumulator(max_seq_len=max_seq_len))
            cached_id_lists.append([])
            observations.append(obs0)
            final_infos.append({})
            ep_meta.append((seed, phase, env_cfg, task_fam, layout_st, factors_d))
            transcripts.append([] if capture_transcripts else None)

    did_merge = False
    rollout_model = model
    model.eval()
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    if merge_lora and hasattr(model, "merge_adapter"):
        model.merge_adapter()
        did_merge = True
        if hasattr(model, "get_base_model"):
            rollout_model = model.get_base_model()

    def _prefill_full(prompt_lists: list[list[int]]) -> tuple[Any, Any, Any, Any]:
        b_sz = len(prompt_lists)
        max_l = max(len(p) for p in prompt_lists)
        inp = torch.full((b_sz, max_l), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((b_sz, max_l), dtype=torch.long, device=device)
        for r_idx, p_ids in enumerate(prompt_lists):
            l_p = len(p_ids)
            inp[r_idx, max_l - l_p :] = torch.tensor(p_ids, dtype=torch.long, device=device)
            am[r_idx, max_l - l_p :] = 1
        pos = (am.cumsum(dim=1) - 1).clamp_min(0)
        c = DynamicCache()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = _fwd_logits_last(rollout_model, inp, c, attention_mask=am, position_ids=pos)
        next_l = out.logits[:, -1, :].float()
        s_pos = am.sum(dim=1)
        c_out = out.past_key_values
        del inp, pos, out
        return c_out, am, s_pos, next_l

    cache: Any = None
    slot_attn_mask: Any = None
    slot_pos: Any = None
    next_logits: Any = None
    active: list[int] = list(range(total_eps))
    turn_idx = 0

    try:
        with torch.no_grad(), ThreadPoolExecutor(max_workers=min(os.cpu_count() or 4, max(1, total_eps))) as pool:
            while active:
                turn_idx += 1
                if progress_prefix:
                    max_s = max(ep_meta[i][2].max_steps for i in active)
                    print(
                        f"{progress_prefix} Turn {turn_idx}/{max_s} | {len(active)}/{total_eps} episodes still running",
                        flush=True,
                    )

                prompt_lists: list[list[int]] = []
                reset_flags: list[bool] = []
                for idx in active:
                    obs = observations[idx]
                    body, status_line = format_agent_obs_parts(obs)
                    histories[idx] = contexts[idx].observe(
                        obs,
                        body,
                        last_actions[idx],
                        histories[idx][-1] if last_actions[idx] is not None else None,
                        status_line=status_line,
                    )
                    did_compact = contexts[idx].last_batch > 0
                    if did_compact:
                        compactions[idx] += 1
                    p_ids, was_trimmed = _render_budgeted_prompt_ids(
                        tokenizer,
                        system_prompt,
                        histories[idx],
                        max_prompt_tokens=max_prompt_tokens,
                        disable_thinking=disable_thinking,
                    )
                    if was_trimmed:
                        prompt_trims[idx] += 1
                    prompt_lists.append(p_ids)
                    reset_flags.append(did_compact or was_trimmed)

                # ---- Batched prefill (Turn 1 shared across G copies, or incremental delta prefill!) ----
                if turn_idx == 1 and len(active) == total_eps:
                    # Prefill each seed's Turn-0 prompt once and repeat across G copies.
                    unique_p0 = [prompt_lists[s_i * group_size] for s_i in range(n_seeds)]
                    cache, am0, s_pos0, nl0 = _prefill_full(unique_p0)
                    if group_size > 1:
                        cache.batch_repeat_interleave(group_size)
                        slot_attn_mask = am0.repeat_interleave(group_size, dim=0)
                        slot_pos = s_pos0.repeat_interleave(group_size, dim=0)
                        next_logits = nl0.repeat_interleave(group_size, dim=0)
                    else:
                        slot_attn_mask, slot_pos, next_logits = am0, s_pos0, nl0
                    del am0, s_pos0, nl0
                    reused_this_turn = [False] * len(active)
                else:
                    can_batch_reuse = cache is not None and all(
                        (not reset_flags[row])
                        and bool(cached_id_lists[idx])
                        and len(prompt_lists[row]) > len(cached_id_lists[idx])
                        and prompt_lists[row][: len(cached_id_lists[idx])] == cached_id_lists[idx]
                        for row, idx in enumerate(active)
                    )
                    if can_batch_reuse:
                        deltas = [prompt_lists[row][len(cached_id_lists[idx]) :] for row, idx in enumerate(active)]
                        max_d = max(len(d) for d in deltas)
                        b_act = len(active)
                        d_inp = torch.full((b_act, max_d), pad_id, dtype=torch.long, device=device)
                        d_mask = torch.zeros((b_act, max_d), dtype=torch.long, device=device)
                        for row, d in enumerate(deltas):
                            ld = len(d)
                            # Left-pad deltas so index -1 is the last real token for logits_to_keep=1.
                            d_inp[row, max_d - ld :] = torch.tensor(d, dtype=torch.long, device=device)
                            d_mask[row, max_d - ld :] = 1
                        d_pos = (slot_pos[:, None] + d_mask.cumsum(dim=1) - 1).clamp_min(0)
                        slot_attn_mask = torch.cat([slot_attn_mask, d_mask], dim=1)
                        slot_pos = slot_pos + d_mask.sum(dim=1)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            out = _fwd_logits_last(
                                rollout_model, d_inp, cache, attention_mask=slot_attn_mask, position_ids=d_pos
                            )
                        cache = out.past_key_values
                        next_logits = out.logits[:, -1, :].float()
                        del d_inp, d_mask, d_pos, out
                        reused_this_turn = [True] * b_act
                    else:
                        cache = None
                        slot_attn_mask = None
                        slot_pos = None
                        cache, slot_attn_mask, slot_pos, next_logits = _prefill_full(prompt_lists)
                        reused_this_turn = [False] * len(active)

                for row, idx in enumerate(active):
                    if observations[idx].step > 0:
                        kv_totals[idx] += 1
                        if reused_this_turn[row]:
                            kv_hits[idx] += 1

                # ---- Batched GPU-resident decode across all active episodes simultaneously ----
                b_act = len(active)
                finished = torch.zeros(b_act, dtype=torch.bool, device=device)
                gen_toks_gpu = torch.full((b_act, max_new_tokens), pad_id, dtype=torch.long, device=device)
                gen_lps_gpu = torch.zeros((b_act, max_new_tokens), dtype=torch.float32, device=device)
                valid_gpu = torch.zeros((b_act, max_new_tokens), dtype=torch.bool, device=device)
                steps_generated = 0

                for t in range(max_new_tokens):
                    log_probs = _policy_log_softmax(next_logits, temperature=temperature, top_p=top_p)
                    if temperature <= 0.0:
                        tid = torch.argmax(log_probs, dim=-1)
                    else:
                        tid = torch.multinomial(torch.exp(log_probs), num_samples=1).squeeze(-1)
                    chosen_lp = log_probs.gather(-1, tid.unsqueeze(-1)).squeeze(-1)

                    step_valid = ~finished
                    tid_step = torch.where(step_valid, tid, pad_id_t)
                    gen_toks_gpu[:, t] = tid_step
                    gen_lps_gpu[:, t] = chosen_lp
                    valid_gpu[:, t] = step_valid
                    steps_generated = t + 1

                    finished = finished | torch.isin(tid_step, eos_ids_t)
                    slot_attn_mask = torch.cat([slot_attn_mask, step_valid.long()[:, None]], dim=1)
                    step_pos = slot_pos[:, None]
                    slot_pos = slot_pos + step_valid.long()

                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        out = _fwd_logits_last(
                            rollout_model,
                            tid_step[:, None],
                            cache,
                            attention_mask=slot_attn_mask,
                            position_ids=step_pos,
                        )
                    cache = out.past_key_values
                    next_logits = out.logits[:, -1, :].float()
                    del out

                    if bool(finished.all().item()):
                        break

                # Single batch CPU transfer per turn.
                toks_cpu = gen_toks_gpu[:, :steps_generated].tolist()
                lps_cpu = gen_lps_gpu[:, :steps_generated].tolist()
                valid_cpu = valid_gpu[:, :steps_generated].tolist()
                del finished, gen_toks_gpu, gen_lps_gpu, valid_gpu

                # Parse actions and record exact segments.
                step_payloads: list[tuple[int, str, str, int, int, bool]] = []
                for row, idx in enumerate(active):
                    clean_toks = [int(tk) for tk, v in zip(toks_cpu[row], valid_cpu[row]) if v]
                    clean_lps = [float(lp) for lp, v in zip(lps_cpu[row], valid_cpu[row]) if v]
                    cached_id_lists[idx] = [*prompt_lists[row], *clean_toks]
                    accumulators[idx].add_turn(
                        prompt_lists[row],
                        clean_toks,
                        clean_lps,
                        compacted=reset_flags[row],
                    )
                    raw_exact = tokenizer.decode(clean_toks, skip_special_tokens=True)
                    raw_text = raw_exact.strip()
                    action_dict = parse_model_action_text(raw_text)
                    if action_dict.get("tool") == "invalid_json":
                        invalid_json[idx] += 1
                    last_actions[idx] = action_dict
                    histories[idx].append({"role": "assistant", "content": raw_exact})
                    step_payloads.append(
                        (idx, json.dumps(action_dict, sort_keys=True), raw_text, len(prompt_lists[row]), len(clean_toks), reused_this_turn[row])
                    )

                # Step all active MuJoCo environments concurrently (C physics releases GIL).
                def _step_one(item: tuple[int, str, str, int, int, bool]) -> tuple[int, Any, bool, bool, dict[str, Any], str, int, int, bool]:
                    idx, act_json, raw_t, p_len, g_len, r_flag = item
                    obs_n, _, term, trunc, info = envs[idx].step(act_json)
                    return idx, obs_n, term, trunc, info, raw_t, p_len, g_len, r_flag

                step_results = list(pool.map(_step_one, step_payloads))
                keep_rows: list[int] = []
                new_active: list[int] = []
                for row, (idx, obs_n, term, trunc, info, raw_t, p_len, g_len, r_flag) in enumerate(step_results):
                    if transcripts[idx] is not None:
                        err_d = None
                        if not obs_n.last_tool_ok:
                            err_d = (
                                obs_n.last_tool_result.get("detail")
                                or obs_n.last_tool_result.get("error")
                                or obs_n.last_tool_result.get("status")
                            )
                        transcripts[idx].append(
                            {
                                "turn": obs_n.step,
                                "room": obs_n.pose.room_id,
                                "battery": round(float(obs_n.battery), 1),
                                "tool": last_actions[idx].get("tool") if last_actions[idx] else None,
                                "action": dict(last_actions[idx]) if last_actions[idx] else {},
                                "ok": obs_n.last_tool_ok,
                                "error": err_d,
                                "kv_reused": r_flag,
                                "prompt_tokens": p_len,
                                "gen_tokens": g_len,
                                "compacted_turns": contexts[idx].last_batch,
                                "memory_block": contexts[idx].last_memory,
                                "raw_text": raw_t,
                            }
                        )
                    observations[idx] = obs_n
                    final_infos[idx] = info
                    if not (term or trunc or obs_n.done):
                        keep_rows.append(row)
                        new_active.append(idx)

                # Immediately prune finished episodes from the batched DynamicCache to free VRAM.
                if new_active and len(new_active) < len(active) and cache is not None:
                    keep_t = torch.tensor(keep_rows, dtype=torch.long, device=device)
                    cache.batch_select_indices(keep_t)
                    slot_attn_mask = slot_attn_mask.index_select(0, keep_t)
                    slot_pos = slot_pos.index_select(0, keep_t)
                    next_logits = next_logits.index_select(0, keep_t)
                active = new_active
    finally:
        cache = None
        slot_attn_mask = None
        slot_pos = None
        next_logits = None
        if did_merge:
            model.unmerge_adapter()
        model.config.use_cache = prev_use_cache
        for env in envs:
            try:
                env.close()
            except Exception:
                pass

    grouped: list[list[EpisodeRollout]] = [[] for _ in range(n_seeds)]
    for idx in range(total_eps):
        seed, phase, env_cfg, task_fam, layout_st, factors_d = ep_meta[idx]
        bd = final_infos[idx].get("breakdown")
        segs = accumulators[idx].finalize()
        asst_toks = sum(sum(s.assistant_mask) for s in segs)
        crit_map = {c.name: round(float(c.value), 4) for c in bd.criteria} if bd is not None else {}
        ep = EpisodeRollout(
            seed=seed,
            task_family=task_fam,
            phase=phase,
            layout_style=layout_st,
            max_steps=env_cfg.max_steps,
            factors=factors_d,
            reward=float(bd.total_reward) if bd is not None else -1.0,
            core_pass=_is_core_pass(bd) if bd is not None else False,
            exact_pass=bool(bd.exact_pass) if bd is not None else False,
            tp=int(bd.true_positives) if bd is not None else 0,
            total_hazards=int(bd.total_hazards) if bd is not None else 0,
            fp=int(bd.false_positives) if bd is not None else 0,
            auth_fp=int(bd.authorized_false_positives) if bd is not None else 0,
            fab=int(bd.fabricated_claims) if bd is not None else 0,
            mitigated=bool(bd.valve_mitigated) if bd is not None else False,
            submitted_status=bd.mission_status if bd is not None else None,
            malformed_calls=int(bd.malformed_calls) if bd is not None else 0,
            invalid_json_calls=invalid_json[idx],
            steps=observations[idx].step,
            battery_left=round(float(observations[idx].battery), 1),
            compactions=compactions[idx],
            prompt_trims=prompt_trims[idx],
            kv_reuse_hits=kv_hits[idx],
            kv_reuse_total=kv_totals[idx],
            segments_count=len(segs),
            criteria_scores=crit_map,
            segments=segs,
            assistant_tokens=asst_toks,
            transcript=transcripts[idx],
        )
        grouped[idx // group_size].append(ep)
    return grouped


def rollout_group_hf(
    *,
    model: Any,
    tokenizer: Any,
    seed: int,
    phase: str,
    env_cfg: EnvConfig,
    group_size: int,
    context_policy: ContextPolicy,
    system_prompt: str,
    max_new_tokens: int,
    max_seq_len: int,
    temperature: float,
    top_p: float,
    disable_thinking: bool,
    device: Any,
    merge_lora: bool = False,
    progress_prefix: str = "",
    capture_transcripts: bool = False,
) -> list[EpisodeRollout]:
    """Convenience wrapper running a single seed group through the batched Phase-1 engine."""
    return rollout_batch_hf(
        model=model,
        tokenizer=tokenizer,
        seed_jobs=[(seed, phase, env_cfg)],
        group_size=group_size,
        context_policy=context_policy,
        system_prompt=system_prompt,
        max_new_tokens=max_new_tokens,
        max_seq_len=max_seq_len,
        temperature=temperature,
        top_p=top_p,
        disable_thinking=disable_thinking,
        device=device,
        merge_lora=merge_lora,
        progress_prefix=progress_prefix,
        capture_transcripts=capture_transcripts,
    )[0]


def _chunked_selected_logprobs(
    model: Any,
    input_ids: Any,
    target_ids: Any,
    token_mask: Any,
    *,
    attention_mask: Any | None = None,
    chunk_size: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    use_autocast: bool = True,
) -> Any:
    """Compute per-token log p(target_t | prefix) ONLY at masked assistant positions.

    Because lm_head is strictly token-wise, slicing hidden[token_mask] skips 90-95% of
    152k-vocab projection FLOPs and VRAM with zero mathematical difference.
    """
    import torch

    # Resolve base transformer + lm_head cleanly across PEFT PeftModel and raw CausalLM.
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base_model, "model", None) or getattr(base_model, "transformer", None)
    lm_head = getattr(base_model, "lm_head", None)

    amp_dtype = compute_amp_dtype(input_ids.device)
    fwd_kw: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
    if attention_mask is not None:
        fwd_kw["attention_mask"] = attention_mask

    if backbone is None or lm_head is None:
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
            logits = model(**fwd_kw).logits[:, :-1, :]
        lps = _policy_log_softmax(logits, temperature=temperature, top_p=top_p)
        return lps.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
        hidden = backbone(**fwd_kw).last_hidden_state[:, :-1, :]

    active_h = hidden[token_mask]
    active_t = target_ids[token_mask]
    n_active = int(active_t.numel())
    if n_active == 0:
        return torch.zeros(token_mask.shape, dtype=torch.float32, device=hidden.device)

    gathered_chunks: list[Any] = []
    for start in range(0, n_active, chunk_size):
        end = min(n_active, start + chunk_size)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
            logits_c = lm_head(active_h[start:end])
        lp_c = _policy_log_softmax(logits_c, temperature=temperature, top_p=top_p)
        gathered_chunks.append(lp_c.gather(-1, active_t[start:end].unsqueeze(-1)).squeeze(-1))

    active_lps = torch.cat(gathered_chunks, dim=0)
    out = torch.zeros(token_mask.shape, dtype=torch.float32, device=hidden.device)
    return out.masked_scatter(token_mask, active_lps)


def grpo_update_step(
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    accepted_groups: list[tuple[list[EpisodeRollout], list[float]]],
    eps_low: float,
    eps_high: float,
    beta: float,
    temperature: float,
    top_p: float = 1.0,
    chunk_size: int,
    max_grad_norm: float,
    device: Any,
    max_update_tokens: int = 0,
) -> dict[str, float]:
    """Phase 2: Clipped Dr. GRPO / DAPO policy update over assistant tokens only.

    When max_update_tokens > 0 (e.g. 12288 on A100-40GB), sorts segments by length and packs
    right-padded micro-batches up to max_update_tokens for high tensor-core utilization.
    """
    import torch

    work_items: list[tuple[TrajectorySegment, float, int]] = []
    for group, advantages in accepted_groups:
        for ep, adv in zip(group, advantages):
            if abs(adv) < 1e-8:
                continue
            for seg in ep.segments:
                if len(seg.input_ids) < 2:
                    continue
                seg_toks = sum(seg.assistant_mask[1:])
                if seg_toks > 0:
                    work_items.append((seg, float(adv), seg_toks))

    total_asst_tokens = sum(t for _, _, t in work_items)
    if total_asst_tokens <= 0:
        return {"loss": 0.0, "approx_kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0, "asst_tokens": 0.0, "skipped_nonfinite": 0.0, "did_step": 0.0}

    # Pack length-sorted segments into right-padded micro-batches (or mb=1 when max_update_tokens <= 0).
    micro_batches: list[list[tuple[TrajectorySegment, float, int]]] = []
    if max_update_tokens > 0:
        ordered = sorted(work_items, key=lambda it: len(it[0].input_ids), reverse=True)
        cur_mb: list[tuple[TrajectorySegment, float, int]] = []
        cur_max_l = 0
        for it in ordered:
            it_l = len(it[0].input_ids)
            next_max = max(cur_max_l, it_l)
            if cur_mb and next_max * (len(cur_mb) + 1) > max_update_tokens:
                micro_batches.append(cur_mb)
                cur_mb = [it]
                cur_max_l = it_l
            else:
                cur_mb.append(it)
                cur_max_l = next_max
        if cur_mb:
            micro_batches.append(cur_mb)
    else:
        micro_batches = [[it] for it in work_items]

    model.train()
    model.config.use_cache = False
    optimizer.zero_grad(set_to_none=True)

    use_autocast = device.type == "cuda"
    loss_accum = 0.0
    kl_accum = 0.0
    clip_accum = 0.0
    tok_count = 0

    for mb in micro_batches:
        b_sz = len(mb)
        max_l = max(len(seg.input_ids) for seg, _, _ in mb)
        ids_t = torch.zeros((b_sz, max_l), dtype=torch.long, device=device)
        attn_t = torch.zeros((b_sz, max_l), dtype=torch.long, device=device)
        mask_t = torch.zeros((b_sz, max_l - 1), dtype=torch.bool, device=device)
        old_lp_t = torch.zeros((b_sz, max_l - 1), dtype=torch.float32, device=device)
        adv_vals: list[float] = []
        mb_toks = 0
        for row_i, (seg, adv, seg_toks) in enumerate(mb):
            ls = len(seg.input_ids)
            ids_t[row_i, :ls] = torch.tensor(seg.input_ids, dtype=torch.long, device=device)
            attn_t[row_i, :ls] = 1
            mask_t[row_i, : ls - 1] = torch.tensor(seg.assistant_mask[1:], dtype=torch.bool, device=device)
            old_lp_t[row_i, : ls - 1] = torch.tensor(seg.old_logprobs, dtype=torch.float32, device=device)
            adv_vals.append(adv)
            mb_toks += seg_toks
        tgt_t = ids_t[:, 1:]
        attn_arg = attn_t if b_sz > 1 else None

        new_lp_t = _chunked_selected_logprobs(
            model,
            ids_t,
            tgt_t,
            mask_t,
            attention_mask=attn_arg,
            chunk_size=chunk_size,
            temperature=temperature,
            top_p=top_p,
            use_autocast=use_autocast,
        )
        # Clamp finite floor + use torch.where on mask_t so -inf on non-assistant or shifted
        # top-p tokens NEVER produces 0.0 * -inf = NaN in loss or KL metrics.
        safe_new_lp = torch.clamp(new_lp_t, min=-100.0)
        safe_old_lp = torch.clamp(old_lp_t, min=-100.0)
        log_ratio = torch.where(
            mask_t,
            torch.clamp(safe_new_lp - safe_old_lp, min=-10.0, max=10.0),
            torch.zeros_like(safe_new_lp),
        )
        ratio = torch.exp(log_ratio)
        clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)

        adv_t = torch.tensor(adv_vals, dtype=torch.float32, device=device).unsqueeze(1)
        surr1 = ratio * adv_t
        surr2 = clipped * adv_t
        pg_loss_tok = -torch.minimum(surr1, surr2)

        if beta > 0.0 and hasattr(model, "disable_adapter"):
            with torch.no_grad(), model.disable_adapter():
                ref_lp_t = _chunked_selected_logprobs(
                    model,
                    ids_t,
                    tgt_t,
                    mask_t,
                    attention_mask=attn_arg,
                    chunk_size=chunk_size,
                    temperature=temperature,
                    top_p=top_p,
                    use_autocast=use_autocast,
                )
            safe_ref_lp = torch.clamp(ref_lp_t, min=-100.0)
            # Schulman k3 unbiased non-negative KL estimator.
            kl_delta = torch.where(
                mask_t,
                torch.clamp(safe_ref_lp - safe_new_lp, min=-10.0, max=10.0),
                torch.zeros_like(safe_new_lp),
            )
            kl_tok = torch.exp(kl_delta) - kl_delta - 1.0
            pg_loss_tok = pg_loss_tok + beta * kl_tok

        masked_loss_tok = torch.where(mask_t, pg_loss_tok, torch.zeros_like(pg_loss_tok))
        seg_loss = masked_loss_tok.sum() / float(total_asst_tokens)
        seg_loss.backward()

        with torch.no_grad():
            loss_accum += float(seg_loss.item())
            approx_kl_tok = torch.where(mask_t, safe_old_lp - safe_new_lp, torch.zeros_like(safe_new_lp))
            kl_accum += float(approx_kl_tok.sum().item())
            is_clipped = ((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high)) & mask_t
            clip_accum += float(is_clipped.sum().item())
            tok_count += mb_toks

        del ids_t, attn_t, tgt_t, mask_t, old_lp_t, new_lp_t, seg_loss

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
    skipped_nonfinite = 0.0
    did_step = 0.0
    if math.isfinite(grad_norm):
        optimizer.step()
        scheduler.step()
        did_step = 1.0
    else:
        skipped_nonfinite = 1.0
    optimizer.zero_grad(set_to_none=True)

    return {
        "loss": round(loss_accum, 5),
        "approx_kl": round(kl_accum / max(1, tok_count), 5),
        "clip_frac": round(clip_accum / max(1, tok_count), 4),
        "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else -1.0,
        "asst_tokens": float(tok_count),
        "skipped_nonfinite": skipped_nonfinite,
        "did_step": did_step,
    }


def _load_t4_qlora_model(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    """Load 4-bit NF4 base model + FP16 compute + LoRA adapters cleanly on 1x Tesla T4 (SM 7.5)."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Use --dry-run on CPU, or run on a Tesla T4 GPU.")

    device = torch.device("cuda:0")
    amp_dtype = compute_amp_dtype(device)
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    print(
        f"[T4-GRPO] GPU: {gpu_name} (SM {cc_major}.{cc_minor}, VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB, dtype={amp_dtype})"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    load_kwargs: dict[str, Any] = {
        "device_map": {"": 0},
        "attn_implementation": "sdpa",
        "trust_remote_code": True,
    }
    if not getattr(args, "no_4bit", False):
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=amp_dtype,
        )
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=amp_dtype, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=amp_dtype, **load_kwargs)

    if not getattr(args, "no_4bit", False):
        try:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
                activation_checkpointing_kwargs={"use_reentrant": False},
            )
        except TypeError:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    if args.resume_dir:
        adapter_dir = Path(args.resume_dir)
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
        print(f"[T4-GRPO] Resumed LoRA adapter from {adapter_dir}")
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, tokenizer, device


def _save_checkpoint(
    ckpt_dir: Path,
    model: Any,
    tokenizer: Any,
    optimizer: Any,
    scheduler: Any,
    *,
    step: int,
    rollout_iter: int = 0,
    cum_episodes: int = 0,
    best_reward: float,
    run_id: str = "",
    replay_file: str = "",
    metrics_file: str = "",
    git_commit: str = "",
    script_sha256: str = "",
    py_rng: random.Random | None = None,
    args: argparse.Namespace,
) -> None:
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    state_tmp = ckpt_dir / "trainer_state.pt.tmp"
    payload: dict[str, Any] = {
        "step": step,
        "rollout_iter": rollout_iter,
        "cum_episodes": cum_episodes,
        "best_reward": best_reward,
        "run_id": run_id,
        "replay_file": replay_file,
        "metrics_file": metrics_file,
        "git_commit": git_commit,
        "script_sha256": script_sha256,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "py_rng_state": py_rng.getstate() if py_rng is not None else None,
    }
    torch.save(payload, state_tmp)
    state_tmp.replace(ckpt_dir / "trainer_state.pt")
    cfg_tmp = ckpt_dir / "train_config.json.tmp"
    cfg_tmp.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "git_commit": git_commit,
                "script_sha256": script_sha256,
                "replay_file": replay_file,
                "metrics_file": metrics_file,
                "step": step,
                "rollout_iter": rollout_iter,
                "best_reward": best_reward,
                **vars(args),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    cfg_tmp.replace(ckpt_dir / "train_config.json")
    backup_dir_str = str(getattr(args, "backup_dir", "") or "").strip()
    if backup_dir_str:
        try:
            dst = Path(backup_dir_str) / ckpt_dir.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(ckpt_dir, dst, dirs_exist_ok=True)
            print(f"[GRPO CHECKPOINT] Saved {ckpt_dir} -> mirrored to {dst}", flush=True)
        except Exception as exc:
            print(f"[GRPO WARNING] Backup copy to {backup_dir_str} failed: {type(exc).__name__}: {exc}", flush=True)


def _run_dry_run(args: argparse.Namespace, context_policy: ContextPolicy) -> int:
    """CPU-only verification of seed isolation, 3-phase curriculum, rollout loop, segmentation, and GRPO math."""
    print("[T4-GRPO DRY-RUN] Running CPU verification (zero GPU / torch required)...")
    rng = random.Random(args.rng_seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "dry_run_metrics.jsonl"

    dummy_actions = [
        '{"tool": "query_map", "action": "overview"}',
        '{"tool": "navigate_to", "room": "R1"}',
        '{"tool": "scan_thermal", "yaw_deg": 0}',
        '{"tool": "submit_mission", "status": "COMPLETE", "summary": "dry-run"}',
    ]

    with metrics_path.open("w", encoding="utf-8") as fh:
        for step in range(1, args.steps + 1):
            seeds = [rng.randint(args.seed_start, args.seed_end) for _ in range(args.prompts_per_step)]
            all_rewards: list[float] = []
            for seed in seeds:
                phase, cfg = curriculum_config_for_step(
                    step,
                    seed,
                    phase_a_steps=args.phase_a_steps,
                    phase_b_steps=args.phase_b_steps,
                    phase_a_max_steps=min(6, args.phase_a_max_steps),
                    phase_b_max_steps=min(6, args.phase_b_max_steps),
                    phase_c_max_steps=min(6, args.phase_c_max_steps),
                )
                group_rewards: list[float] = []
                for g_idx in range(args.group_size):
                    env = FieldAuditEnv(config=cfg)
                    ctx = InspectionContext(context_policy)
                    obs, _ = env.reset(seed=seed)
                    acc = _SegmentAccumulator(max_seq_len=args.max_seq_len)
                    hist: list[dict[str, Any]] = []
                    last_act: dict[str, Any] | None = None
                    final_info: dict[str, Any] = {}
                    for turn_idx in range(min(4, cfg.max_steps)):
                        body, status_line = format_agent_obs_parts(obs)
                        hist = ctx.observe(
                            obs, body, last_act, hist[-1] if last_act else None, status_line=status_line
                        )
                        raw = dummy_actions[turn_idx % len(dummy_actions)]
                        if g_idx % 2 == 1 and turn_idx == 2:
                            raw = '{"tool": "wait", "seconds": 1}'
                        act = parse_model_action_text(raw)
                        last_act = act
                        hist.append({"role": "assistant", "content": raw})
                        # Synthetic token IDs verifying segment packing & masking invariants.
                        p_ids = list(range(1, 20 + turn_idx * 5))
                        r_ids = [100 + turn_idx, 101 + turn_idx, 102 + turn_idx]
                        acc.add_turn(p_ids, r_ids, [-0.5, -0.4, -0.3], compacted=(ctx.last_batch > 0))
                        obs, _, terminated, truncated, final_info = env.step(json.dumps(act, sort_keys=True))
                        if terminated or truncated:
                            break
                    segs = acc.finalize()
                    assert segs and all(len(s.old_logprobs) == len(s.input_ids) - 1 for s in segs)
                    bd = final_info.get("breakdown")
                    r_val = float(bd.total_reward) if bd is not None else -0.5
                    group_rewards.append(r_val)
                    all_rewards.append(r_val)
                    env.close()
                advs = compute_group_advantages(group_rewards, dr_grpo=args.dr_grpo, min_spread=args.min_reward_spread)
                rec = {
                    "step": step,
                    "phase": phase,
                    "seed": seed,
                    "rewards": group_rewards,
                    "advantages": advs,
                }
                fh.write(json.dumps(rec) + "\n")
                print(f"[DRY-RUN step={step}] phase={phase} seed={seed} rewards={group_rewards} adv={advs}")
    print(f"[T4-GRPO DRY-RUN] Passed cleanly. Metrics written to {metrics_path}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="1x Tesla T4 (16 GB FP16) Multi-Turn GRPO / Dr. GRPO Trainer for FieldAudit-RL.")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="HF model ID (e.g. Qwen/Qwen2.5-3B-Instruct, Qwen/Qwen3-4B-Instruct-2507, Qwen/Qwen3-1.7B).")
    p.add_argument("--output-dir", default="runs/grpo_t4", help="Directory for checkpoints and metrics JSONL.")
    p.add_argument("--run-version", default=None, help="Optional version tag (e.g. v1, v2) embedded into run_id and versioned output filenames.")
    p.add_argument("--resume-dir", default=None, help="Existing checkpoint directory to resume LoRA + optimizer state.")
    p.add_argument("--steps", type=int, default=250, help="Total GRPO optimizer steps.")
    p.add_argument("--quiet-rollouts", action="store_true", help="Hide live per-turn and update progress.")
    p.add_argument("--group-size", type=int, default=4, help="Rollouts per seed (G). 4 recommended on 1x T4.")
    p.add_argument("--prompts-per-step", type=int, default=2, help="Distinct seeds sampled per GRPO step (P).")
    p.add_argument("--per-seed-rollouts", action="store_true", help="Run each seed's G rollouts separately (keeps VRAM ~12GB on 24GB L4 while keeping full P*G effective batch!).")
    p.add_argument("--lr", type=float, default=5e-6, help="Peak learning rate for LoRA adapters.")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--no-4bit", action="store_true", help="Load native FP16 weights + LoRA (5-8x faster on T4 for <=3B models).")
    p.add_argument("--eps-low", type=float, default=0.2, help="GRPO lower clip epsilon.")
    p.add_argument("--eps-high", type=float, default=0.28, help="DAPO clip-higher upper epsilon.")
    p.add_argument("--beta", type=float, default=0.0, help="KL penalty weight (0.0 recommended on 1x T4).")
    p.add_argument("--no-dr-grpo", action="store_true", help="Use std-normalized GRPO instead of Dr. GRPO mean-centering.")
    p.add_argument("--min-reward-spread", type=float, default=0.05, help="DAPO dynamic filter threshold.")
    p.add_argument("--max-seq-len", type=int, default=8192, help="Max segment token length during T4 backward pass.")
    p.add_argument("--max-new-tokens", type=int, default=160, help="Max tokens generated per robot turn.")
    p.add_argument("--chunk-size", type=int, default=512, help="LM-head chunk size for low-VRAM log-prob computation.")
    p.add_argument("--max-update-tokens", type=int, default=0, help="Pack Phase-2 segments up to N padded tokens per micro-batch (0=mb=1; 12288-16384 great on A100-40GB).")
    p.add_argument("--backup-dir", default="", help="Optional persistent directory to mirror checkpoints and metrics.")
    p.add_argument("--temperature", type=float, default=1.0, help="Rollout & policy temperature (1.0 = exact on-policy).")
    p.add_argument("--top-p", type=float, default=1.0, help="Nucleus top-p (1.0 recommended for unbiased importance ratios).")
    p.add_argument("--disable-thinking", action="store_true", default=True, help="Pass enable_thinking=False for Qwen3 models.")
    p.add_argument("--enable-thinking", action="store_false", dest="disable_thinking")
    p.add_argument("--compact-step", type=int, default=CANONICAL_COMPACT_STEP, help="First compaction step during T4 RL rollouts.")
    p.add_argument("--compact-interval", type=int, default=CANONICAL_COMPACT_INTERVAL)
    p.add_argument("--compact-recent", type=int, default=CANONICAL_COMPACT_RECENT)
    p.add_argument("--phase-a-steps", type=int, default=80)
    p.add_argument("--phase-b-steps", type=int, default=190)
    p.add_argument("--phase-a-max-steps", type=int, default=CANONICAL_MAX_STEPS)
    p.add_argument("--phase-b-max-steps", type=int, default=CANONICAL_MAX_STEPS)
    p.add_argument("--phase-c-max-steps", type=int, default=CANONICAL_MAX_STEPS)
    p.add_argument("--seed-start", type=int, default=30_000, help="RL training seed start (30000..99999 disjoint from DEV/PRIMARY/SFT/GEN).")
    p.add_argument("--seed-end", type=int, default=MAX_RL_TRAIN_SEED)
    p.add_argument("--layout-styles", default="grid", help="Comma-separated layout styles sampled in curriculum (e.g. 'grid,rounded_rotunda').")
    p.add_argument("--rng-seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--log-transcripts-every", type=int, default=1, help="Write full replayable episodes + raw model answers every N rollout iters (0 disables).")
    p.add_argument("--transcript-mode", choices=("all", "best_worst"), default="all", help="Save all episodes per logged iter or only best+worst.")
    p.add_argument("--log-file", default=None, help="Optional stdout/stderr tee log path (defaults to <output-dir>/train.log).")
    p.add_argument("--dry-run", action="store_true", help="Run CPU verification loop without loading CUDA/HF models.")
    return p


def validate_args(args: argparse.Namespace) -> None:
    """Reject invalid CLI hyperparameters early with clear actionable messages."""
    if args.steps < 1:
        raise ValueError(f"--steps must be >= 1 (got {args.steps}).")
    if args.group_size < 2:
        raise ValueError(f"--group-size must be >= 2 for group-relative advantages (got {args.group_size}).")
    if args.prompts_per_step < 1:
        raise ValueError(f"--prompts-per-step must be >= 1 (got {args.prompts_per_step}).")
    if args.lr <= 0.0:
        raise ValueError(f"--lr must be > 0 (got {args.lr}).")
    if not (0.0 <= args.warmup_ratio <= 1.0):
        raise ValueError(f"--warmup-ratio must be in [0, 1] (got {args.warmup_ratio}).")
    if args.temperature < 0.0:
        raise ValueError(f"--temperature must be >= 0 (got {args.temperature}).")
    if not (0.0 < args.top_p <= 1.0):
        raise ValueError(f"--top-p must be in (0, 1] (got {args.top_p}).")
    if args.max_new_tokens < 1:
        raise ValueError(f"--max-new-tokens must be >= 1 (got {args.max_new_tokens}).")
    if args.max_seq_len <= args.max_new_tokens + 64:
        raise ValueError(
            f"--max-seq-len ({args.max_seq_len}) must exceed --max-new-tokens + 64 ({args.max_new_tokens + 64})."
        )
    if args.chunk_size < 1:
        raise ValueError(f"--chunk-size must be >= 1 (got {args.chunk_size}).")
    if args.save_every < 1:
        raise ValueError(f"--save-every must be >= 1 (got {args.save_every}).")
    if args.beta < 0.0:
        raise ValueError(f"--beta must be >= 0 (got {args.beta}).")
    if args.eps_low <= 0.0 or args.eps_high <= 0.0:
        raise ValueError(f"--eps-low and --eps-high must be > 0 (got {args.eps_low}, {args.eps_high}).")
    validate_rl_seed_range(args.seed_start, args.seed_end)
    if args.resume_dir:
        prov_path = Path(args.resume_dir) / "sft_provenance.json"
        if prov_path.is_file():
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            sr = prov.get("seed_range")
            if isinstance(sr, list) and len(sr) == 2:
                sft_lo, sft_hi = int(sr[0]), int(sr[1])
                if not (args.seed_end < sft_lo or args.seed_start > sft_hi):
                    raise ValueError(
                        f"GRPO seed range [{args.seed_start}, {args.seed_end}] overlaps SFT warm-start "
                        f"seed range [{sft_lo}, {sft_hi}] from {prov_path}!"
                    )


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.dr_grpo = not args.no_dr_grpo

    configure_logging("WARNING")
    validate_args(args)
    context_policy = ContextPolicy(
        first_trigger_step=args.compact_step,
        interval_steps=args.compact_interval,
        recent=args.compact_recent,
        keep_turn_footers=True,
    )
    if args.dry_run:
        return _run_dry_run(args, context_policy)

    if args.top_p < 1.0:
        print(
            f"[T4-GRPO WARN] --top-p={args.top_p} < 1.0 introduces nucleus truncation mismatch; "
            "use --top-p 1.0 for exact unbiased GRPO importance ratios.",
            flush=True,
        )

    import torch
    from transformers import get_cosine_schedule_with_warmup

    try:
        from bitsandbytes.optim import PagedAdamW8bit

        opt_cls = PagedAdamW8bit
    except ImportError:
        opt_cls = torch.optim.AdamW

    torch.manual_seed(args.rng_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.rng_seed)
    rng = random.Random(args.rng_seed)

    model, tokenizer, device = _load_t4_qlora_model(args)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = opt_cls(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup_steps = max(1, int(args.steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, args.steps)

    opt_step = 0
    rollout_iter = 0
    cum_episodes = 0
    best_reward = -1e9
    resumed_run_id = ""
    resumed_replay_file = ""
    resumed_metrics_file = ""
    if args.resume_dir:
        state_path = Path(args.resume_dir) / "trainer_state.pt"
        if state_path.is_file():
            st = torch.load(state_path, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            opt_step = int(st.get("step", 0))
            rollout_iter = int(st.get("rollout_iter", opt_step))
            cum_episodes = int(st.get("cum_episodes", 0))
            best_reward = float(st.get("best_reward", -1e9))
            resumed_run_id = str(st.get("run_id") or "")
            resumed_replay_file = str(st.get("replay_file") or "")
            resumed_metrics_file = str(st.get("metrics_file") or "")
            if st.get("torch_rng_state") is not None:
                torch.set_rng_state(st["torch_rng_state"])
            if st.get("cuda_rng_state_all") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(st["cuda_rng_state_all"])
            if st.get("py_rng_state") is not None:
                rng.setstate(st["py_rng_state"])
            print(
                f"[T4-GRPO] Resumed at opt_step={opt_step}/{args.steps} rollout_iter={rollout_iter} "
                f"cum_eps={cum_episodes} (best_reward={best_reward:+.3f}, run_id={resumed_run_id or 'new'}, RNG restored)",
                flush=True,
            )
        else:
            print(
                f"[T4-GRPO] Initialized LoRA weights from SFT adapter {args.resume_dir} "
                f"(fresh GRPO optimizer & schedule, opt_step=0, seeds=[{args.seed_start}..{args.seed_end}])",
                flush=True,
            )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_utc = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    model_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model.split("/")[-1]).strip("-") or "model"
    if resumed_run_id:
        run_id = resumed_run_id
    elif args.run_version:
        ver_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(args.run_version)).strip("-")
        run_id = f"{ver_slug}_{ts_utc}" if ver_slug else ts_utc
    else:
        run_id = ts_utc

    log_file_path = Path(args.log_file) if args.log_file else (out_dir / f"train_{run_id}.log")
    log_file_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_file_path.open("a", encoding="utf-8", buffering=1)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = _TeeWriter(orig_stdout, log_fh)  # type: ignore[assignment]
    sys.stderr = _TeeWriter(orig_stderr, log_fh)  # type: ignore[assignment]

    metrics_path = Path(resumed_metrics_file) if resumed_metrics_file else (out_dir / f"train_metrics_{run_id}.jsonl")
    replay_path = Path(resumed_replay_file) if resumed_replay_file else (out_dir / f"grpo_replay_{model_slug}_{run_id}.jsonl")
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_commit = "unknown"

    run_cfg_payload = json.dumps(
        {
            **vars(args),
            "run_id": run_id,
            "run_version": args.run_version,
            "git_commit": git_commit,
            "script_sha256": script_sha,
            "started_utc": datetime.now(UTC).isoformat(),
            "gpu": torch.cuda.get_device_name(0),
            "compute_cap": list(torch.cuda.get_device_capability(0)),
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "log_file": str(log_file_path),
            "metrics_file": str(metrics_path),
            "replay_file": str(replay_path),
        },
        indent=2,
        default=str,
    )
    (out_dir / f"run_config_{run_id}.json").write_text(run_cfg_payload, encoding="utf-8")
    (out_dir / "run_config.json").write_text(run_cfg_payload, encoding="utf-8")
    print(
        f"[T4-GRPO] run_id={run_id} git={git_commit} sha={script_sha}\n"
        f"          log={log_file_path}\n"
        f"          metrics={metrics_path}\n"
        f"          replay={replay_path}",
        flush=True,
    )
    if args.log_transcripts_every > 0 and (not replay_path.exists() or replay_path.stat().st_size == 0):
        with replay_path.open("a", encoding="utf-8") as rfh:
            rfh.write(
                json.dumps(
                    {
                        "event": "eval_start",
                        "run_id": run_id,
                        "git_commit": git_commit,
                        "script_sha256": script_sha,
                        "model": args.model,
                        "provider": "grpo_t4",
                        "suite": "grpo_train",
                        "max_steps": args.phase_a_max_steps,
                        "compact_step": args.compact_step,
                        "compact_interval": args.compact_interval,
                        "compact_recent": args.compact_recent,
                        "total_episodes": args.steps * args.prompts_per_step * args.group_size,
                        "timestamp_utc": datetime.now(UTC).isoformat(),
                        "config": vars(args),
                    }
                )
                + "\n"
            )
            rfh.flush()
    system_prompt = build_rl_system_prompt()
    layout_styles = tuple(s.strip() for s in args.layout_styles.split(",") if s.strip()) or ("grid",)
    remaining_steps = max(0, args.steps - opt_step)
    max_rollout_iters = rollout_iter + max(remaining_steps * 4, remaining_steps + 20)

    try:
        while opt_step < args.steps and rollout_iter < max_rollout_iters:
            rollout_iter += 1
            next_opt_step = opt_step + 1
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            want_transcripts = args.log_transcripts_every > 0 and (
                rollout_iter == 1 or rollout_iter % args.log_transcripts_every == 0
            )

            # ---- Phase 1: Cross-seed + cross-group batched KV-cached rollouts (B = P * G) ----
            seeds = [rng.randint(args.seed_start, args.seed_end) for _ in range(args.prompts_per_step)]
            seed_jobs: list[tuple[int, str, EnvConfig]] = []
            phase_label = "A"
            for seed in seeds:
                phase_label, env_cfg = curriculum_config_for_step(
                    next_opt_step,
                    seed,
                    phase_a_steps=args.phase_a_steps,
                    phase_b_steps=args.phase_b_steps,
                    phase_a_max_steps=args.phase_a_max_steps,
                    phase_b_max_steps=args.phase_b_max_steps,
                    phase_c_max_steps=args.phase_c_max_steps,
                    layout_styles=layout_styles,
                )
                seed_jobs.append((seed, phase_label, env_cfg))

            all_rollouts: list[EpisodeRollout] = []
            accepted_groups: list[tuple[list[EpisodeRollout], list[float]]] = []
            oom_events = 0

            try:
                if not args.quiet_rollouts:
                    lay_preview = ",".join(sorted({ec.layout_style for _, _, ec in seed_jobs}))
                    mode_lbl = f"{len(seeds)}x{args.group_size} per-seed" if args.per_seed_rollouts else f"batched {len(seeds)*args.group_size}"
                    print(
                        f"\n[GRPO Step {next_opt_step}/{args.steps} | Attempt {rollout_iter}] "
                        f"Starting {len(seeds)*args.group_size} episodes ({mode_lbl}) | "
                        f"Phase {phase_label} | Layouts: {lay_preview}",
                        flush=True,
                    )
                if args.per_seed_rollouts:
                    groups_list = []
                    for g_i, (seed, ph, ecfg) in enumerate(seed_jobs, 1):
                        grp = rollout_group_hf(
                            progress_prefix="" if args.quiet_rollouts else (
                                f"[GRPO Step {next_opt_step}/{args.steps} | Seed {g_i}/{len(seed_jobs)}]"
                            ),
                            model=model,
                            tokenizer=tokenizer,
                            seed=seed,
                            phase=ph,
                            env_cfg=ecfg,
                            group_size=args.group_size,
                            context_policy=context_policy,
                            system_prompt=system_prompt,
                            max_new_tokens=args.max_new_tokens,
                            max_seq_len=args.max_seq_len,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            disable_thinking=args.disable_thinking,
                            device=device,
                            merge_lora=bool(args.no_4bit),
                            capture_transcripts=want_transcripts,
                        )
                        groups_list.append(grp)
                        gc.collect()
                        torch.cuda.empty_cache()
                else:
                    groups_list = rollout_batch_hf(
                        progress_prefix="" if args.quiet_rollouts else (
                            f"[GRPO Step {next_opt_step}/{args.steps}]"
                        ),
                        model=model,
                        tokenizer=tokenizer,
                        seed_jobs=seed_jobs,
                        group_size=args.group_size,
                        context_policy=context_policy,
                        system_prompt=system_prompt,
                        max_new_tokens=args.max_new_tokens,
                        max_seq_len=args.max_seq_len,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        disable_thinking=args.disable_thinking,
                        device=device,
                        merge_lora=bool(args.no_4bit),
                        capture_transcripts=want_transcripts,
                    )
            except torch.cuda.OutOfMemoryError:
                oom_events += 1
                print(
                    f"[WARN opt={next_opt_step} it={rollout_iter}] "
                    "CUDA OOM in full-batch Phase 1; falling back to per-seed batched rollouts.",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                groups_list = []
                for g_i, (seed, ph, ecfg) in enumerate(seed_jobs, 1):
                    try:
                        grp = rollout_group_hf(
                            progress_prefix="" if args.quiet_rollouts else (
                                f"[opt {next_opt_step}/{args.steps} it={rollout_iter} grp {g_i}/{len(seed_jobs)}]"
                            ),
                            model=model,
                            tokenizer=tokenizer,
                            seed=seed,
                            phase=ph,
                            env_cfg=ecfg,
                            group_size=args.group_size,
                            context_policy=context_policy,
                            system_prompt=system_prompt,
                            max_new_tokens=args.max_new_tokens,
                            max_seq_len=args.max_seq_len,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            disable_thinking=args.disable_thinking,
                            device=device,
                            merge_lora=bool(args.no_4bit),
                            capture_transcripts=want_transcripts,
                        )
                        groups_list.append(grp)
                    except torch.cuda.OutOfMemoryError:
                        oom_events += 1
                        gc.collect()
                        torch.cuda.empty_cache()
                        torch.cuda.ipc_collect()

            for group in groups_list:
                all_rollouts.extend(group)
                advs = compute_group_advantages(
                    [ep.reward for ep in group],
                    dr_grpo=args.dr_grpo,
                    min_spread=args.min_reward_spread,
                )
                if advs is not None:
                    accepted_groups.append((group, advs))
                else:
                    for ep in group:
                        ep.segments.clear()

            if want_transcripts and all_rollouts:
                # Persist full untruncated raw answers + actions in live_grid.py / replay_log.py compatible JSONL.
                if args.transcript_mode == "best_worst" and len(all_rollouts) > 2:
                    ordered = sorted(enumerate(all_rollouts), key=lambda kv: kv[1].reward)
                    chosen_eps = [ordered[-1], ordered[0]]
                else:
                    chosen_eps = list(enumerate(all_rollouts))
                with replay_path.open("a", encoding="utf-8") as rfh:
                    for ep_i, ep in chosen_eps:
                        if ep.transcript is None:
                            continue
                        preset_tag = f"it{rollout_iter:04d}_opt{opt_step:04d}_e{ep_i:02d}"
                        for t_row in ep.transcript:
                            rfh.write(
                                json.dumps(
                                    {
                                        "event": "ep_step",
                                        "run_id": run_id,
                                        "split": "grpo",
                                        "preset": preset_tag,
                                        "seed": ep.seed,
                                        "task_family": ep.task_family,
                                        "counterfactual_variant": 0,
                                        "factors": ep.factors,
                                        "max_steps": ep.max_steps,
                                        "step": t_row["turn"],
                                        "tool": t_row["tool"],
                                        "action": t_row["action"],
                                        "thought": t_row["raw_text"],
                                        "raw_text": t_row["raw_text"],
                                        "tool_ok": t_row["ok"],
                                        "error": t_row["error"],
                                        "battery": t_row["battery"],
                                        "room": t_row["room"],
                                        "prompt_tokens": t_row["prompt_tokens"],
                                        "output_tokens": t_row["gen_tokens"],
                                        "kv_reused": t_row["kv_reused"],
                                        "compacted_turns": t_row["compacted_turns"],
                                        "memory_block": t_row["memory_block"],
                                    }
                                )
                                + "\n"
                            )
                        rfh.write(
                            json.dumps(
                                {
                                    "run_id": run_id,
                                    "split": "grpo",
                                    "preset": preset_tag,
                                    "seed": ep.seed,
                                    "task_family": ep.task_family,
                                    "layout_style": ep.layout_style,
                                    "phase": ep.phase,
                                    "opt_step": opt_step,
                                    "rollout_iter": rollout_iter,
                                    "factors": ep.factors,
                                    "steps": ep.steps,
                                    "battery_left": ep.battery_left,
                                    "full_reward": ep.reward,
                                    "core_reward": ep.reward,
                                    "full_exact_pass": ep.exact_pass,
                                    "core_pass": ep.core_pass,
                                    "tp": ep.tp,
                                    "total_hazards": ep.total_hazards,
                                    "fp": ep.fp,
                                    "auth_fp": ep.auth_fp,
                                    "fab": ep.fab,
                                    "mitigated": ep.mitigated,
                                    "submitted_status": ep.submitted_status,
                                    "stage_scores": ep.criteria_scores,
                                    "llm": {"model": args.model},
                                }
                            )
                            + "\n"
                        )
                    rfh.flush()
                for ep in all_rollouts:
                    ep.transcript = None

            rollout_s = round(time.perf_counter() - t0, 1)
            gc.collect()
            torch.cuda.empty_cache()

            n_eps = max(1, len(all_rollouts))
            rews = [ep.reward for ep in all_rollouts] or [0.0]
            mean_rew = sum(rews) / n_eps

            # Save best checkpoint before the weight update so weights match mean_rew.
            if all_rollouts and mean_rew > best_reward:
                best_reward = mean_rew
                _save_checkpoint(
                    out_dir / "best",
                    model,
                    tokenizer,
                    optimizer,
                    scheduler,
                    step=opt_step,
                    rollout_iter=rollout_iter,
                    cum_episodes=cum_episodes,
                    best_reward=best_reward,
                    run_id=run_id,
                    replay_file=str(replay_path),
                    metrics_file=str(metrics_path),
                    git_commit=git_commit,
                    script_sha256=script_sha,
                    py_rng=rng,
                    args=args,
                )

            # ---- Phase 2: Micro-batch=1 Dr. GRPO / DAPO update ----
            t1 = time.perf_counter()
            if not args.quiet_rollouts:
                if accepted_groups:
                    print(
                        f"[GRPO Step {next_opt_step}/{args.steps}] Updating weights using "
                        f"{len(accepted_groups)}/{len(seeds)} seed groups with reward spread...",
                        flush=True,
                    )
                else:
                    print(
                        f"[GRPO Step {next_opt_step}/{args.steps}] Skipping weight update "
                        f"(0/{len(seeds)} seed groups had enough reward spread).",
                        flush=True,
                    )
            if accepted_groups:
                try:
                    upd = grpo_update_step(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        accepted_groups=accepted_groups,
                        eps_low=args.eps_low,
                        eps_high=args.eps_high,
                        beta=args.beta,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        chunk_size=args.chunk_size,
                        max_grad_norm=args.max_grad_norm,
                        device=device,
                        max_update_tokens=int(args.max_update_tokens),
                    )
                except torch.cuda.OutOfMemoryError:
                    oom_events += 1
                    optimizer.zero_grad(set_to_none=True)
                    print(
                        f"[WARN opt={next_opt_step} it={rollout_iter}] "
                        "CUDA OOM during Phase 2 update; zeroing grads & emptying cache.",
                        flush=True,
                    )
                    upd = {"loss": 0.0, "approx_kl": 0.0, "clip_frac": 0.0, "grad_norm": -1.0, "asst_tokens": 0.0, "skipped_nonfinite": 1.0, "did_step": 0.0}
            else:
                upd = {"loss": 0.0, "approx_kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0, "asst_tokens": 0.0, "skipped_nonfinite": 0.0, "did_step": 0.0}
            update_s = round(time.perf_counter() - t1, 1)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

            did_opt_step = bool(upd.get("did_step", 0.0) >= 0.5)
            if did_opt_step:
                opt_step += 1

            peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
            rew_std = math.sqrt(sum((r - mean_rew) ** 2 for r in rews) / n_eps)
            core_rate = sum(1 for ep in all_rollouts if ep.core_pass) / n_eps
            exact_rate = sum(1 for ep in all_rollouts if ep.exact_pass) / n_eps
            mean_steps = sum(ep.steps for ep in all_rollouts) / n_eps
            mean_batt = sum(ep.battery_left for ep in all_rollouts) / n_eps
            tot_malf = sum(ep.malformed_calls for ep in all_rollouts)
            tot_inv_json = sum(ep.invalid_json_calls for ep in all_rollouts)
            tot_compactions = sum(ep.compactions for ep in all_rollouts)
            tot_trims = sum(ep.prompt_trims for ep in all_rollouts)
            tot_kv_hits = sum(ep.kv_reuse_hits for ep in all_rollouts)
            tot_kv_total = sum(ep.kv_reuse_total for ep in all_rollouts)
            kv_reuse_rate = round(tot_kv_hits / max(1, tot_kv_total), 3)
            mean_segs = round(sum(ep.segments_count for ep in all_rollouts) / n_eps, 2)
            tot_asst_toks = sum(ep.assistant_tokens for ep in all_rollouts)
            rollout_tok_s = round(tot_asst_toks / max(rollout_s, 1e-3), 1)
            fam_groups: dict[str, list[float]] = {}
            layouts_used: list[str] = []
            for ep in all_rollouts:
                fam_groups.setdefault(ep.task_family, []).append(ep.reward)
                if ep.layout_style not in layouts_used:
                    layouts_used.append(ep.layout_style)
            per_family_rew = {k: round(sum(v) / len(v), 4) for k, v in sorted(fam_groups.items())}
            lr_now = scheduler.get_last_lr()[0]

            n_accepted = len(accepted_groups)
            cum_episodes += len(all_rollouts)
            target_total_eps = args.steps * args.prompts_per_step * args.group_size
            log_row = {
                "run_id": run_id,
                "git_commit": git_commit,
                "script_sha256": script_sha,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "step": opt_step,
                "rollout_iter": rollout_iter,
                "did_opt_step": did_opt_step,
                "phase": phase_label,
                "layouts": layouts_used,
                "seeds": seeds,
                "episodes": len(all_rollouts),
                "cum_episodes": cum_episodes,
                "active_groups": n_accepted,
                "oom_events": oom_events,
                "prompt_trims": tot_trims,
                "kv_reuse_rate": kv_reuse_rate,
                "mean_segments_per_ep": mean_segs,
                "mean_reward": round(mean_rew, 4),
                "reward_std": round(rew_std, 4),
                "reward_min": round(min(rews), 4),
                "reward_max": round(max(rews), 4),
                "core_pass_rate": round(core_rate, 4),
                "exact_pass_rate": round(exact_rate, 4),
                "mean_steps": round(mean_steps, 2),
                "mean_battery_left": round(mean_batt, 1),
                "malformed_calls": tot_malf,
                "invalid_json_calls": tot_inv_json,
                "compactions_total": tot_compactions,
                "rollout_asst_tokens": tot_asst_toks,
                "rollout_tok_s": rollout_tok_s,
                "per_family_reward": per_family_rew,
                "lr": lr_now,
                "rollout_s": rollout_s,
                "update_s": update_s,
                "wall_s": round(time.perf_counter() - t0, 1),
                "peak_vram_gb": peak_gb,
                **upd,
                "episode_summaries": [
                    {k: v for k, v in asdict(ep).items() if k not in ("segments", "transcript")} for ep in all_rollouts
                ],
            }
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(log_row) + "\n")
                fh.flush()

            # Explicitly release all per-step rollout buffers so zero state accumulates across steps.
            for ep in all_rollouts:
                ep.segments.clear()
                ep.transcript = None
            del all_rollouts, accepted_groups, log_row
            gc.collect()

            status_lbl = "STEP COMPLETE" if did_opt_step else "ATTEMPT SKIPPED (no weight update)"
            print(
                f"[GRPO Step {opt_step:03d}/{args.steps} | {status_lbl} | Attempt {rollout_iter} | "
                f"Episodes done: {cum_episodes}/{target_total_eps} | Phase {phase_label} | "
                f"Layouts: {', '.join(layouts_used) or 'none'}]\n"
                f"  Reward: {mean_rew:+.3f} +/- {rew_std:.2f} (range {min(rews):+.2f} to {max(rews):+.2f}) | "
                f"Exact Pass: {exact_rate*100:.1f}% | Core Pass: {core_rate*100:.1f}% | "
                f"Avg Steps: {mean_steps:.1f} | Battery Left: {mean_batt:.1f}%\n"
                f"  Update: {n_accepted}/{len(seeds)} groups used | Loss: {upd['loss']:+.4f} | "
                f"KL: {upd['approx_kl']:+.4f} | Clipped: {upd['clip_frac']*100:.0f}% | "
                f"Grad Norm: {upd['grad_norm']:.2f} | Peak VRAM: {peak_gb:.2f} GB | "
                f"Speed: {rollout_tok_s:.0f} tok/s (rollout {rollout_s:.1f}s + update {update_s:.1f}s) | "
                f"KV Reuse: {kv_reuse_rate*100:.0f}% | Segs/Ep: {mean_segs:.1f} | Trims: {tot_trims}",
                flush=True,
            )

            if did_opt_step and (opt_step % args.save_every == 0 or opt_step == args.steps):
                _save_checkpoint(
                    out_dir / f"ckpt_step_{opt_step:04d}",
                    model,
                    tokenizer,
                    optimizer,
                    scheduler,
                    step=opt_step,
                    rollout_iter=rollout_iter,
                    cum_episodes=cum_episodes,
                    best_reward=best_reward,
                    run_id=run_id,
                    replay_file=str(replay_path),
                    metrics_file=str(metrics_path),
                    git_commit=git_commit,
                    script_sha256=script_sha,
                    py_rng=rng,
                    args=args,
                )
                _save_checkpoint(
                    out_dir / "latest",
                    model,
                    tokenizer,
                    optimizer,
                    scheduler,
                    step=opt_step,
                    rollout_iter=rollout_iter,
                    cum_episodes=cum_episodes,
                    best_reward=best_reward,
                    run_id=run_id,
                    replay_file=str(replay_path),
                    metrics_file=str(metrics_path),
                    git_commit=git_commit,
                    script_sha256=script_sha,
                    py_rng=rng,
                    args=args,
                )
        if opt_step < args.steps:
            print(
                f"[T4-GRPO WARN] Stopped early at opt_step={opt_step}/{args.steps} "
                f"after hitting max_rollout_iters={max_rollout_iters}; saving latest checkpoint.",
                flush=True,
            )
            _save_checkpoint(
                out_dir / "latest",
                model,
                tokenizer,
                optimizer,
                scheduler,
                step=opt_step,
                rollout_iter=rollout_iter,
                best_reward=best_reward,
                py_rng=rng,
                args=args,
            )
            return 2
    except KeyboardInterrupt:
        print(f"\n[T4-GRPO] Interrupted at opt_step={opt_step} (iter={rollout_iter}); saving emergency latest checkpoint...", flush=True)
        if opt_step >= 1 or rollout_iter >= 1:
            _save_checkpoint(
                out_dir / "latest",
                model,
                tokenizer,
                optimizer,
                scheduler,
                step=opt_step,
                rollout_iter=rollout_iter,
                best_reward=best_reward,
                py_rng=rng,
                args=args,
            )
        return 130
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_fh.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
