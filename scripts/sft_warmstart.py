"""Stage 1 zero-leakage LoRA SFT warm-start on disjoint seeds (20,000..29,999).

Shares system prompt and compaction policy with scripts/train_grpo.py so Stage 2
GRPO can initialize directly via `--resume-dir <sft_out>/sft_adapter`.
"""

from __future__ import annotations

import argparse
import dataclasses
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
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
from fieldaudit.agents.baselines import OracleHybridAgent
from fieldaudit.agents.context import ContextPolicy, InspectionContext
from fieldaudit.agents.llm_agent import format_agent_obs_parts
from fieldaudit.benchmarks import DEV_SEED_MAX, GENERALIZATION_SEED_MIN, PRIMARY_SEED_MIN
from fieldaudit.schemas import TASK_FAMILIES, parse_tool_action

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_grpo import (  # noqa: E402
    _TeeWriter,
    _render_budgeted_prompt_ids,
    build_rl_system_prompt,
    compute_amp_dtype,
)

SFT_SEED_MIN = 20_000
SFT_SEED_MAX = 29_999
GRPO_SEED_MIN = 30_000


def canonical_action_json(action: dict[str, Any]) -> str:
    """Serialize a tool call with 'tool' ALWAYS as the first key (never sort_keys=True)."""
    if "tool" in action:
        ordered = {"tool": action["tool"], **{k: action[k] for k in sorted(action) if k != "tool"}}
    else:
        ordered = {k: action[k] for k in sorted(action)}
    return json.dumps(ordered)


def validate_sft_seed_range(seed_start: int, seed_end: int) -> None:
    """Hard guard ensuring SFT seeds NEVER overlap DEV, PRIMARY, GRPO, or GENERALIZATION splits."""
    if seed_start > seed_end:
        raise ValueError(f"Invalid SFT seed range: {seed_start} > {seed_end}")
    if seed_start <= DEV_SEED_MAX:
        raise ValueError(f"SFT seed_start={seed_start} overlaps DEV seeds (0..{DEV_SEED_MAX}).")
    if seed_start < SFT_SEED_MIN or seed_end > SFT_SEED_MAX:
        raise ValueError(
            f"SFT seed range [{seed_start}, {seed_end}] must stay strictly within "
            f"[{SFT_SEED_MIN}, {SFT_SEED_MAX}] to stay disjoint from PRIMARY ({PRIMARY_SEED_MIN}..19999), "
            f"GRPO ({GRPO_SEED_MIN}..99999), and GENERALIZATION ({GENERALIZATION_SEED_MIN}+)."
        )
    if seed_end >= GENERALIZATION_SEED_MIN:
        raise ValueError(f"SFT seed_end={seed_end} overlaps GENERALIZATION seeds ({GENERALIZATION_SEED_MIN}+).")
    overlap = [s for s in ALL_PRIMARY_SEEDS if seed_start <= s <= seed_end]
    if overlap:
        raise ValueError(f"SFT seed range overlaps frozen PRIMARY benchmark seeds: {overlap[:5]}")


def build_sft_env_config(
    seed: int,
    *,
    max_steps: int = 48,
    layout_styles: tuple[str, ...] = ("grid",),
    vary_targets: bool = False,
) -> EnvConfig:
    """Deterministic per-seed training config mixing full/partial maps, layouts, and balanced counterfactual variants."""
    local_rng = random.Random(seed * 2654435761 + 17)
    map_knowledge = "full" if (seed % 3 != 2) else "partial"
    battery = round(local_rng.uniform(74.0 if vary_targets else 78.0, 96.0), 1)
    n_fam = len(TASK_FAMILIES)
    # Cycle layouts and counterfactual variants per family block (gcd(2, 3) = 1).
    layout = layout_styles[(seed // n_fam) % len(layout_styles)]
    cf_variant = (seed // n_fam) % 2
    insp_targets = local_rng.choice([2, 2, 3]) if vary_targets else 2
    return EnvConfig(
        task_family="auto",
        max_steps=max_steps,
        map_knowledge=map_knowledge,  # type: ignore[arg-type]
        facility_size=8,
        battery=battery,
        sensor_fault_probability=round(local_rng.uniform(0.25, 0.55), 2),
        mission_deadline=300.0,
        inspection_targets=insp_targets,
        document_noise=round(local_rng.uniform(0.25, 0.50), 2),
        traffic_density=round(local_rng.uniform(0.35, 0.65), 2),
        counterfactual_variant=cf_variant,
        layout_style=layout,  # type: ignore[arg-type]
    )


_DOC_QUERY_POOL_A = (
    "ECN ADV interlock isolator advisory",
    "retrofit memo advisory threshold override",
    "interlock isolator breaker ECN bulletin",
    "ADV maintenance notice coolant switchgear",
)
_DOC_QUERY_POOL_B = (
    "BMS vapor alarm Permit EXPIRED",
    "permit ACTIVE EXPIRED LOTO purge",
    "shift log BMS alarm pressurized gas",
    "LOTO permit clearance steam purge",
)


class DiversifiedSftOracle(OracleHybridAgent):
    """Diversified SFT oracle wrapping OracleHybridAgent (varied openings, decoys, and recovery retries)."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self._rng = random.Random(seed * 9973 + 131)
        self._opening_style = self._rng.choice(("doc_first", "diag_first", "map_first"))
        self._do_scout = self._rng.random() < 0.40
        self._scout_done = False
        self._retry_mode = self._rng.choice(("none", "none", "low_lux", "too_far_mech"))
        self._retry_injected = False
        self._pending_recovery: dict[str, Any] | None = None
        self.last_turn_mask = True
        self.used_retry = False
        self.used_scout = False

    def _enqueue_route(
        self,
        start_room: str,
        goal_room: str,
        final_xy: tuple[float, float] | None = None,
        *,
        target_entity: str | None = None,
        prefer_semantic: bool = True,
    ) -> None:
        super()._enqueue_route(
            start_room, goal_room, final_xy, target_entity=target_entity, prefer_semantic=True
        )

    def bind_world(self, world: Any) -> None:
        # Shallow dataclasses.replace only to reorder target lists without ever mutating env.world physics/truth.
        hz_list = list(world.hazards)
        self._rng.shuffle(hz_list)
        mech_list = list(world.mechanisms)
        self._rng.shuffle(mech_list)
        w_view = dataclasses.replace(world, hazards=tuple(hz_list), mechanisms=tuple(mech_list))
        super().bind_world(w_view)

    def _enqueue_opening(self, obs: Any) -> None:
        assert self._world is not None
        q_a = {"tool": "search_records", "query": self._rng.choice(_DOC_QUERY_POOL_A), "limit": self._rng.choice((3, 4))}
        q_b = {"tool": "search_records", "query": self._rng.choice(_DOC_QUERY_POOL_B), "limit": self._rng.choice((3, 4))}
        diag = {"tool": "run_diagnostics", "subsystem": "all"}
        qmap = {"tool": "query_map"}
        if self._opening_style == "diag_first":
            seq = [diag, q_a, q_b]
        elif self._opening_style == "map_first":
            seq = [qmap, q_a, diag, q_b]
        else:
            seq = [q_a, q_b, diag]
            if self._rng.random() < 0.35:
                seq.insert(0, qmap)
        self._queue.extend(seq)
        if obs.battery < 65.0 and not self._charged_once and self._world.docks:
            self._charged_once = True
            self._queue.append({"tool": "dock_and_charge", "dock_id": self._world.docks[0].dock_id, "target_pct": 100})

        # Pick strictly a decoy or clean room (NEVER a room containing a real un-authorized fault).
        if self._do_scout and not self._scout_done:
            self._scout_done = True
            true_rooms = {h.room_id for h in self._world.hazards if not h.is_authorized}
            decoy_rooms = [h.room_id for h in self._world.hazards if h.is_authorized and h.room_id not in true_rooms and h.room_id != obs.pose.room_id]
            clean_nbrs = [n for n in self._graph.neighbors(obs.pose.room_id) if n not in true_rooms] if obs.pose.room_id in self._graph else []
            if decoy_rooms:
                scout_rm = self._rng.choice(decoy_rooms)
            elif clean_nbrs:
                scout_rm = self._rng.choice(clean_nbrs)
            else:
                scout_rm = ""
            if scout_rm:
                try:
                    self._enqueue_route(obs.pose.room_id, scout_rm)
                    self._queue.append({"tool": self._rng.choice(("scan_lidar", "scan_thermal"))})
                    self.used_scout = True
                except Exception:
                    pass

    def _diverse_summary(self, status: str, obs: Any) -> str:
        assert self._world is not None
        found = [f"{f.asset_id} in {f.room_id} ({f.fault_code})" for f in obs.logged_findings]
        f_txt = ", ".join(found) if found else "no unauthorized faults"
        lims = [f"{l.subsystem} in {l.scope}" for l in obs.limitations] if hasattr(obs, "limitations") else []
        lim_txt = f" Limitations logged: {', '.join(lims)}." if lims else ""
        templates = (
            f"Inspection finished ({status}): verified {f_txt} and completed required mitigations.{lim_txt}",
            f"Completed audit of assigned bays. Grounded findings: {f_txt}. Authorized/decoy signatures excluded.{lim_txt}",
            f"Finished site check with records and sensor verification. Reported: {f_txt}.{lim_txt}",
        )
        return self._rng.choice(templates)

    def act(self, obs: Any) -> str:
        assert self._world is not None
        self.last_turn_mask = True
        if self._stage == "init":
            self._stage = "running"
            self._enqueue_opening(obs)

        # Run recovery turn immediately after an injected error.
        if self._pending_recovery is not None:
            rec = self._pending_recovery
            self._pending_recovery = None
            return json.dumps(rec)

        # Inject one out-of-reach mechanism attempt; next turn approaches and retries.
        if (
            self._retry_mode == "too_far_mech"
            and not self._retry_injected
            and obs.step >= 3
            and not self._queue
            and obs.battery >= 35.0
        ):
            far_mechs = [
                m
                for m in self._world.mechanisms
                if m.target_setting is not None
                and m.entity_id not in self._mitigated_mechs
                and m.room_id == obs.pose.room_id
                and math.hypot(m.x - obs.pose.x, m.y - obs.pose.y) > 1.15
            ]
            if far_mechs:
                fm = far_mechs[0]
                self._retry_injected = True
                self.used_retry = True
                self.last_turn_mask = False
                # Approach mechanism first, then retry operate_mechanism.
                self._pending_recovery = {"tool": "navigate_to", "x": round(fm.x, 2), "y": round(fm.y, 2), "speed_mode": "restricted"}
                self._queue.appendleft({"tool": "operate_mechanism", "entity_id": fm.entity_id, "setting": fm.target_setting})
                self._mitigated_mechs.add(fm.entity_id)
                return json.dumps({"tool": "operate_mechanism", "entity_id": fm.entity_id, "setting": fm.target_setting})

        raw = super().act(obs)
        try:
            obj = json.loads(raw)
        except Exception:
            return raw

        if obj.get("tool") == "submit_mission":
            obj["summary"] = self._diverse_summary(str(obj.get("status", "COMPLETE")), obs)
            return json.dumps(obj)

        # Inject one low-lux failure; next turn retries with spotlight=True.
        if (
            self._retry_mode == "low_lux"
            and not self._retry_injected
            and obs.step >= 3
            and obj.get("tool") == "capture_and_describe"
            and obj.get("spotlight") is True
        ):
            retry_obj = dict(obj)
            obj["spotlight"] = False
            self._pending_recovery = retry_obj
            self._retry_injected = True
            self.used_retry = True
            self.last_turn_mask = False
            return json.dumps(obj)
        return raw


def _collect_one_oracle_episode(job: tuple[int, int, tuple[str, ...], int, int, int, bool]) -> dict[str, Any]:
    """Run one OracleHybridAgent (or DiversifiedSftOracle) rollout on a disjoint SFT training seed."""
    seed, max_steps, layout_styles, compact_step, compact_interval, compact_recent, diversify = job
    validate_sft_seed_range(seed, seed)
    cfg = build_sft_env_config(seed, max_steps=max_steps, layout_styles=layout_styles, vary_targets=diversify)
    policy = ContextPolicy(
        first_trigger_step=compact_step,
        interval_steps=compact_interval,
        recent=compact_recent,
        keep_turn_footers=True,
    )
    env = FieldAuditEnv(config=cfg)
    obs, _ = env.reset(seed=seed)
    assert env.world is not None
    oracle: OracleHybridAgent = DiversifiedSftOracle(seed) if diversify else OracleHybridAgent()
    oracle.bind_world(env.world)
    ctx = InspectionContext(policy)

    history: list[dict[str, Any]] = []
    last_action: dict[str, Any] | None = None
    turns_data: list[dict[str, Any]] = []
    final_info: dict[str, Any] = {}
    task_family = env.world.task_family
    layout_style = env.world.layout_style
    cf_variant = cfg.counterfactual_variant
    n_true = sum(1 for h in env.world.hazards if not h.is_authorized)
    n_decoy = sum(1 for h in env.world.hazards if h.is_authorized)

    try:
        while not obs.done:
            body, status_line = format_agent_obs_parts(obs)
            history = ctx.observe(
                obs,
                body,
                last_action,
                history[-1] if last_action is not None else None,
                status_line=status_line,
            )
            did_compact = ctx.last_batch > 0
            act_dict = json.loads(oracle.act(obs))
            t_mask = bool(getattr(oracle, "last_turn_mask", True))
            act_json = canonical_action_json(act_dict)
            hist_snap = [dict(m) for m in history]
            history.append({"role": "assistant", "content": act_json})
            last_action = act_dict
            obs, _, term, trunc, final_info = env.step(act_json)
            # Never supervise failed tool executions.
            turns_data.append(
                {
                    "history": hist_snap,
                    "assistant": act_json,
                    "compacted": did_compact,
                    "train_mask": bool(t_mask and obs.last_tool_ok),
                    "tool_ok": bool(obs.last_tool_ok),
                }
            )
            if term or trunc:
                break
    finally:
        env.close()

    bd = final_info.get("breakdown")
    return {
        "seed": seed,
        "source": "oracle_div" if diversify else "oracle",
        "task_family": task_family,
        "layout_style": layout_style,
        "counterfactual_variant": cf_variant,
        "n_true_hazards": n_true,
        "n_decoy_hazards": n_decoy,
        "used_retry": bool(getattr(oracle, "used_retry", False)),
        "used_scout": bool(getattr(oracle, "used_scout", False)),
        "map_knowledge": cfg.map_knowledge,
        "steps": obs.step,
        "reward": float(bd.total_reward) if bd is not None else -1.0,
        "exact_pass": bool(bd.exact_pass) if bd is not None else False,
        "fab": int(bd.fabricated_claims) if bd is not None else 0,
        "malformed_calls": int(bd.malformed_calls) if bd is not None else 0,
        "turns": turns_data,
    }


def load_teacher_episodes_from_jsonl(
    jsonl_paths: list[Path],
    *,
    min_reward: float,
    max_steps: int,
    compact_step: int,
    compact_interval: int,
    compact_recent: int,
) -> list[dict[str, Any]]:
    """Replay rejection-sampled LLM teacher episodes (e.g. Gemini) strictly on disjoint SFT seeds.

    Hard-fails immediately if ANY episode in the JSONL falls outside [20000, 29999] so eval logs
    can NEVER accidentally leak into SFT training.
    """
    from fieldaudit.logging import read_jsonl

    policy = ContextPolicy(
        first_trigger_step=compact_step,
        interval_steps=compact_interval,
        recent=compact_recent,
        keep_turn_footers=True,
    )
    out_eps: list[dict[str, Any]] = []
    for path in jsonl_paths:
        rows = read_jsonl(path)
        steps_by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for r in rows:
            if r.get("event") == "ep_step" and "seed" in r:
                k = (str(r.get("preset", "")), int(r["seed"]))
                if int(r.get("step", 0)) == 1 and k in steps_by_key:
                    steps_by_key[k] = [r]
                else:
                    steps_by_key.setdefault(k, []).append(r)

        for r in rows:
            if r.get("event") is not None or "seed" not in r or "error" in r:
                continue
            seed = int(r["seed"])
            # STRICT ZERO-LEAKAGE CHECK on EVERY episode in the file (even low-reward ones!).
            validate_sft_seed_range(seed, seed)
            rew = float(r.get("full_reward", -1.0))
            fab = int(r.get("fab", 0))
            if rew < min_reward or fab > 0:
                continue
            k = (str(r.get("preset", "")), seed)
            ep_steps = steps_by_key.get(k) or []
            actions = [t["action"] for t in ep_steps if isinstance(t.get("action"), dict)]
            if not actions:
                continue

            factors = r.get("factors") if isinstance(r.get("factors"), dict) else (
                ep_steps[0].get("factors") if isinstance(ep_steps[0].get("factors"), dict) else {}
            )
            raw_cv = r.get("counterfactual_variant")
            if raw_cv is None and ep_steps:
                raw_cv = ep_steps[0].get("counterfactual_variant")
            cfg_kwargs: dict[str, Any] = {
                "task_family": str(r.get("task_family", "auto")),
                "max_steps": max(max_steps, len(actions) + 2),
                "counterfactual_variant": int(raw_cv) if raw_cv is not None else None,
            }
            for fk in (
                "map_knowledge",
                "facility_size",
                "battery",
                "sensor_fault_probability",
                "mission_deadline",
                "inspection_targets",
                "document_noise",
                "traffic_density",
                "layout_style",
            ):
                if fk in factors:
                    cfg_kwargs[fk] = factors[fk]
            env = FieldAuditEnv(config=EnvConfig(**cfg_kwargs))
            obs, _ = env.reset(seed=seed)
            ctx = InspectionContext(policy)
            history: list[dict[str, Any]] = []
            last_action: dict[str, Any] | None = None
            turns_data: list[dict[str, Any]] = []
            final_info: dict[str, Any] = {}
            try:
                for act_dict in actions:
                    if obs.done:
                        break
                    body, status_line = format_agent_obs_parts(obs)
                    history = ctx.observe(
                        obs,
                        body,
                        last_action,
                        history[-1] if last_action is not None else None,
                        status_line=status_line,
                    )
                    did_compact = ctx.last_batch > 0
                    act_json = canonical_action_json(act_dict)
                    obs_n, _, term, trunc, final_info = env.step(act_json)
                    turns_data.append(
                        {
                            "history": [dict(m) for m in history],
                            "assistant": act_json,
                            "compacted": did_compact,
                            # Only supervise valid tool executions (never teach teacher typos).
                            "train_mask": bool(obs_n.last_tool_ok),
                        }
                    )
                    history.append({"role": "assistant", "content": act_json})
                    last_action = act_dict
                    obs = obs_n
                    if term or trunc:
                        break
            finally:
                env.close()

            bd = final_info.get("breakdown")
            rep_rew = float(bd.total_reward) if bd is not None else rew
            if rep_rew < min_reward:
                continue
            out_eps.append(
                {
                    "seed": seed,
                    "source": f"teacher:{path.name}",
                    "task_family": str(r.get("task_family", "unknown")),
                    "layout_style": str(factors.get("layout_style", "grid")),
                    "map_knowledge": str(factors.get("map_knowledge", "full")),
                    "steps": obs.step,
                    "reward": rep_rew,
                    "exact_pass": bool(bd.exact_pass) if bd is not None else bool(r.get("full_exact_pass", False)),
                    "fab": int(bd.fabricated_claims) if bd is not None else 0,
                    "malformed_calls": int(bd.malformed_calls) if bd is not None else 0,
                    "turns": turns_data,
                }
            )
    return out_eps


def validate_sft_episodes(
    episodes: list[dict[str, Any]],
    *,
    require_all_families: bool = True,
    forbid_grid: bool = False,
    require_both_variants: bool = False,
) -> dict[str, Any]:
    """Strict pre-training SFT data validator & enforcer. Hard-fails on ANY leakage, format, schema, or history defect."""
    if not episodes:
        raise ValueError("SFT dataset validation FAILED: 0 episodes.")

    seen_keys: set[tuple[str, int]] = set()
    fam_counts: dict[str, int] = {}
    layout_counts: dict[str, int] = {}
    cf_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    tool_counts: dict[str, int] = {}
    step_counts: list[int] = []
    retry_eps = 0
    scout_eps = 0
    nav_room_calls = 0
    nav_xy_calls = 0
    consec_dup_sup = 0
    total_turns = 0
    supervised_turns = 0
    masked_out_turns = 0
    history_asst_checked = 0

    for ep_idx, ep in enumerate(episodes):
        seed = int(ep["seed"])
        source = str(ep.get("source", "unknown"))
        layout = str(ep.get("layout_style", "unknown"))
        if forbid_grid and layout == "grid":
            raise ValueError(f"SFT forbid_grid FAILED: episode seed={seed} ({source}) uses layout='grid'!")
        validate_sft_seed_range(seed, seed)
        if seed in ALL_PRIMARY_SEEDS or seed <= DEV_SEED_MAX or seed >= GRPO_SEED_MIN or seed >= GENERALIZATION_SEED_MIN:
            raise ValueError(f"SFT LEAKAGE DETECTED in episode[{ep_idx}] source={source} seed={seed}!")
        if (source, seed) in seen_keys:
            raise ValueError(f"SFT validation FAILED: duplicate episode ({source}, seed={seed}).")
        seen_keys.add((source, seed))
        layout_counts[layout] = layout_counts.get(layout, 0) + 1
        step_counts.append(int(ep.get("steps", len(ep.get("turns") or []))))
        if ep.get("used_retry"):
            retry_eps += 1
        if ep.get("used_scout"):
            scout_eps += 1
        if ep.get("counterfactual_variant") is not None:
            ck = f"{ep.get('task_family', 'unknown')}:cf{int(ep['counterfactual_variant'])}"
            cf_counts[ck] = cf_counts.get(ck, 0) + 1

        fab = int(ep.get("fab", 0))
        if fab != 0:
            raise ValueError(f"SFT validation FAILED: episode seed={seed} ({source}) has fabricated_claims={fab} != 0.")

        turns = ep.get("turns") or []
        if not turns:
            raise ValueError(f"SFT validation FAILED: episode seed={seed} ({source}) has 0 turns.")

        ep_sup = 0
        prev_sup_asst: str | None = None
        for t_idx, turn in enumerate(turns):
            total_turns += 1
            hist = turn.get("history") or []
            # Enforce EVERY assistant message in history (including compacted turns!) is valid {"tool": ...} JSON.
            for m_idx, msg in enumerate(hist):
                if msg.get("role") != "assistant":
                    continue
                history_asst_checked += 1
                mc = str(msg.get("content", "")).strip()
                if not mc.startswith('{"tool":'):
                    raise ValueError(
                        f"SFT history hygiene FAILED at seed={seed} turn={t_idx + 1} msg={m_idx}: "
                        f"assistant history must start with '{{\"tool\":' JSON, got {mc[:100]!r}"
                    )
                try:
                    m_obj = json.loads(mc)
                except Exception as exc:
                    raise ValueError(
                        f"SFT history hygiene FAILED at seed={seed} turn={t_idx + 1} msg={m_idx}: invalid JSON {mc[:100]!r}"
                    ) from exc
                if not isinstance(m_obj, dict) or not isinstance(m_obj.get("tool"), str):
                    raise ValueError(
                        f"SFT history hygiene FAILED at seed={seed} turn={t_idx + 1} msg={m_idx}: missing string 'tool' in {mc[:100]!r}"
                    )

            asst = str(turn.get("assistant", ""))
            if not turn.get("train_mask", True):
                masked_out_turns += 1
                continue

            if turn.get("tool_ok") is False:
                raise ValueError(
                    f"SFT failed-turn leak FAILED at seed={seed} turn={t_idx + 1}: "
                    f"supervised turn has tool_ok=False! raw={asst[:120]!r}"
                )
            supervised_turns += 1
            ep_sup += 1
            if prev_sup_asst is not None and asst == prev_sup_asst:
                consec_dup_sup += 1
            prev_sup_asst = asst
            if "<think>" in asst or "</think>" in asst:
                raise ValueError(f"SFT target FAILED at seed={seed} turn={t_idx + 1}: unexpected <think> tag in {asst[:100]!r}")
            if not asst.startswith('{"tool": "'):
                raise ValueError(
                    f"SFT canonical key-order FAILED at seed={seed} turn={t_idx + 1}: "
                    f"target MUST start with '{{\"tool\": \"' (never sort_keys=True), got {asst[:100]!r}"
                )
            try:
                parsed = parse_tool_action(asst)
            except Exception as exc:
                raise ValueError(
                    f"SFT Pydantic schema validation FAILED at seed={seed} turn={t_idx + 1}: {exc} | raw={asst[:140]!r}"
                ) from exc
            tool_name = str(getattr(parsed, "tool", "unknown"))
            tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1
            if tool_name == "navigate_to":
                if getattr(parsed, "room", None):
                    nav_room_calls += 1
                else:
                    nav_xy_calls += 1

        if ep_sup == 0:
            raise ValueError(f"SFT validation FAILED: episode seed={seed} ({source}) has 0 supervised turns.")

        fam = str(ep.get("task_family", "unknown"))
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
        source_counts[source] = source_counts.get(source, 0) + 1

    if require_all_families:
        missing_fams = [f for f in TASK_FAMILIES if fam_counts.get(f, 0) == 0]
        if missing_fams:
            raise ValueError(f"SFT family coverage FAILED: missing task families {missing_fams} (have {fam_counts}).")
    if require_both_variants:
        missing_cf = [
            f"{f}:cf{v}" for f in TASK_FAMILIES for v in (0, 1) if cf_counts.get(f"{f}:cf{v}", 0) == 0
        ]
        if missing_cf:
            raise ValueError(f"SFT counterfactual balance FAILED: missing {missing_cf} (have {cf_counts}).")

    all_seeds = [int(e["seed"]) for e in episodes]
    mean_st = sum(step_counts) / max(1, len(step_counts))
    std_st = math.sqrt(sum((x - mean_st) ** 2 for x in step_counts) / max(1, len(step_counts)))
    return {
        "status": "PASS",
        "leakage_check": "PASS",
        "forbid_grid_check": "PASS" if forbid_grid else "SKIP",
        "cf_balance_check": "PASS" if require_both_variants else "SKIP",
        "schema_check": "PASS",
        "canonical_key_order_check": "PASS",
        "history_json_hygiene_check": "PASS",
        "episodes": len(episodes),
        "seed_min": min(all_seeds),
        "seed_max": max(all_seeds),
        "step_min": min(step_counts),
        "step_max": max(step_counts),
        "step_mean": round(mean_st, 1),
        "step_std": round(std_st, 1),
        "retry_recovery_episodes": retry_eps,
        "decoy_scout_episodes": scout_eps,
        "nav_room_calls": nav_room_calls,
        "nav_xy_calls": nav_xy_calls,
        "nav_semantic_pct": round(100.0 * nav_room_calls / max(1, nav_room_calls + nav_xy_calls), 1),
        "consec_duplicate_supervised_turns": consec_dup_sup,
        "supervised_failed_turns": 0,
        "total_turns": total_turns,
        "supervised_turns": supervised_turns,
        "masked_out_turns": masked_out_turns,
        "history_asst_checked": history_asst_checked,
        "source_counts": source_counts,
        "layout_counts": layout_counts,
        "family_counts": fam_counts,
        "cf_counts": dict(sorted(cf_counts.items())),
        "tool_counts": dict(sorted(tool_counts.items(), key=lambda kv: -kv[1])),
    }


def validate_sft_segments(
    segments: list[SftSegment],
    tokenizer: Any,
    *,
    max_seq_len: int,
) -> dict[str, Any]:
    """Strict post-tokenization alignment enforcer: decodes every mask==1 span and validates tool JSON + EOS."""
    if not segments:
        raise ValueError("SFT segment validation FAILED: 0 packed segments.")

    eos_raw = tokenizer.eos_token_id
    eos_ids = {int(x) for x in eos_raw} if isinstance(eos_raw, (list, tuple, set)) else {int(eos_raw)}
    spans_checked = 0
    total_asst_tokens = 0
    max_len = 0

    for seg_i, seg in enumerate(segments):
        n = len(seg.input_ids)
        if n != len(seg.assistant_mask):
            raise ValueError(f"SFT segment[{seg_i}] length mismatch: ids={n} vs mask={len(seg.assistant_mask)}")
        if n > max_seq_len:
            raise ValueError(f"SFT segment[{seg_i}] length {n} exceeds max_seq_len={max_seq_len}")
        if n < 2 or sum(seg.assistant_mask[1:]) == 0:
            raise ValueError(f"SFT segment[{seg_i}] has 0 supervised target tokens.")
        max_len = max(max_len, n)
        total_asst_tokens += sum(seg.assistant_mask[1:])

        # Extract every contiguous mask==1 span and validate decoded action JSON + trailing EOS.
        i = 0
        while i < n:
            if seg.assistant_mask[i] != 1:
                i += 1
                continue
            j = i
            while j < n and seg.assistant_mask[j] == 1:
                j += 1
            span_ids = seg.input_ids[i:j]
            if not span_ids or span_ids[-1] not in eos_ids:
                raise ValueError(
                    f"SFT token alignment FAILED in seg[{seg_i}] seed={seg.seed} span[{i}:{j}]: missing trailing EOS."
                )
            decoded = tokenizer.decode(span_ids[:-1], skip_special_tokens=False).strip()
            if not decoded.startswith('{"tool": "'):
                raise ValueError(
                    f"SFT token alignment FAILED in seg[{seg_i}] seed={seg.seed} span[{i}:{j}]: "
                    f"decoded target does not start with '{{\"tool\": \"': {decoded[:120]!r}"
                )
            try:
                parse_tool_action(decoded)
            except Exception as exc:
                raise ValueError(
                    f"SFT token alignment FAILED in seg[{seg_i}] seed={seg.seed} span[{i}:{j}]: {exc} | decoded={decoded[:120]!r}"
                ) from exc
            spans_checked += 1
            i = j

    return {
        "token_alignment_check": "PASS",
        "segments": len(segments),
        "max_len": max_len,
        "supervised_spans_checked": spans_checked,
        "total_asst_tokens": total_asst_tokens,
    }


@dataclass
class SftSegment:
    seed: int
    task_family: str
    input_ids: list[int]
    assistant_mask: list[int]


def pack_episode_into_sft_segments(
    episode: dict[str, Any],
    tokenizer: Any,
    system_prompt: str,
    *,
    max_seq_len: int,
    max_new_tokens: int,
    disable_thinking: bool,
) -> list[SftSegment]:
    """Pack an episode's append-only turns into minimal compacted SFT training segments."""
    max_prompt_tokens = max(256, max_seq_len - max_new_tokens)
    eos_raw = tokenizer.eos_token_id
    eos_id = int(eos_raw[0]) if isinstance(eos_raw, (list, tuple)) else int(eos_raw)

    segs: list[SftSegment] = []
    cur_ids: list[int] = []
    cur_mask: list[int] = []

    def _flush() -> None:
        nonlocal cur_ids, cur_mask
        if cur_ids and any(cur_mask):
            segs.append(
                SftSegment(
                    seed=int(episode["seed"]),
                    task_family=str(episode["task_family"]),
                    input_ids=cur_ids,
                    assistant_mask=cur_mask,
                )
            )
        cur_ids = []
        cur_mask = []

    for turn in episode["turns"]:
        p_ids, was_trimmed = _render_budgeted_prompt_ids(
            tokenizer,
            system_prompt,
            turn["history"],
            max_prompt_tokens=max_prompt_tokens,
            disable_thinking=disable_thinking,
        )
        a_ids = list(tokenizer.encode(turn["assistant"], add_special_tokens=False))
        if not a_ids or a_ids[-1] != eos_id:
            a_ids.append(eos_id)
        if len(p_ids) + len(a_ids) > max_seq_len:
            a_ids = a_ids[: max(1, max_seq_len - len(p_ids))]

        is_prefix = (
            bool(cur_ids)
            and (not turn["compacted"])
            and (not was_trimmed)
            and len(p_ids) >= len(cur_ids)
            and p_ids[: len(cur_ids)] == cur_ids
            and len(p_ids) + len(a_ids) <= max_seq_len
        )
        a_mask_val = 1 if turn.get("train_mask", True) else 0
        if is_prefix:
            delta_env = p_ids[len(cur_ids) :]
            cur_ids.extend(delta_env)
            cur_mask.extend([0] * len(delta_env))
            cur_ids.extend(a_ids)
            cur_mask.extend([a_mask_val] * len(a_ids))
        else:
            _flush()
            cur_ids = [*p_ids, *a_ids]
            cur_mask = [0] * len(p_ids) + [a_mask_val] * len(a_ids)
    _flush()
    return segs


def _pack_sft_micro_batches(
    segments: list[SftSegment],
    max_tokens: int,
    *,
    shuffle_batches: bool = False,
    rng: random.Random | None = None,
) -> list[list[SftSegment]]:
    """Length-sort segments and pack right-padded micro-batches up to max_tokens (0 = mb=1)."""
    if not segments:
        return []
    if max_tokens <= 0:
        out = [[s] for s in segments]
        if shuffle_batches and rng is not None:
            rng.shuffle(out)
        return out
    ordered = sorted(segments, key=lambda s: len(s.input_ids), reverse=True)
    batches: list[list[SftSegment]] = []
    cur: list[SftSegment] = []
    cur_max = 0
    for seg in ordered:
        sl = len(seg.input_ids)
        next_max = max(cur_max, sl)
        if cur and next_max * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur = [seg]
            cur_max = sl
        else:
            cur.append(seg)
            cur_max = next_max
    if cur:
        batches.append(cur)
    if shuffle_batches and rng is not None:
        rng.shuffle(batches)
    return batches


def _collate_sft_batch(
    batch: list[SftSegment],
    device: Any,
) -> tuple[Any, Any, Any, Any | None]:
    """Right-pad a micro-batch of SftSegments; returns (input_ids, target_ids, token_mask, attention_mask)."""
    import torch

    b_sz = len(batch)
    max_l = max(len(s.input_ids) for s in batch)
    ids_t = torch.zeros((b_sz, max_l), dtype=torch.long, device=device)
    mask_t = torch.zeros((b_sz, max_l - 1), dtype=torch.bool, device=device)
    attn_t = torch.zeros((b_sz, max_l), dtype=torch.long, device=device)
    for row_i, seg in enumerate(batch):
        ls = len(seg.input_ids)
        ids_t[row_i, :ls] = torch.tensor(seg.input_ids, dtype=torch.long, device=device)
        mask_t[row_i, : ls - 1] = torch.tensor(seg.assistant_mask[1:], dtype=torch.bool, device=device)
        attn_t[row_i, :ls] = 1
    return ids_t, ids_t[:, 1:], mask_t, (attn_t if b_sz > 1 else None)


def _chunked_sft_ce_loss(
    model: Any,
    input_ids: Any,
    target_ids: Any,
    token_mask: Any,
    *,
    attention_mask: Any | None = None,
    chunk_size: int = 1024,
    use_autocast: bool = True,
) -> tuple[Any, int]:
    """Ultra-fast masked-only chunked cross-entropy strictly over assistant action tokens.

    Slices hidden[token_mask] before lm_head (152k vocab), cutting ~90-95% of LM-head FLOPs
    and VRAM with zero mathematical difference vs projecting the full sequence.
    """
    import torch
    import torch.nn.functional as F

    n_asst = int(token_mask.sum().item())
    if n_asst <= 0:
        return torch.zeros((), dtype=torch.float32, device=input_ids.device, requires_grad=True), 0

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
        ce = F.cross_entropy(logits.float().transpose(1, 2), target_ids, reduction="none")
        loss = torch.where(token_mask, ce, torch.zeros_like(ce)).sum() / float(n_asst)
        return loss, n_asst

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
        hidden = backbone(**fwd_kw).last_hidden_state[:, :-1, :]

    active_h = hidden[token_mask]
    active_t = target_ids[token_mask]
    loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for start in range(0, n_asst, chunk_size):
        end = min(n_asst, start + chunk_size)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
            logits_c = lm_head(active_h[start:end])
        loss_sum = loss_sum + F.cross_entropy(logits_c.float(), active_t[start:end], reduction="sum")
    return loss_sum / float(n_asst), n_asst


def _compute_eval_loss(
    model: Any,
    val_segments: list[SftSegment],
    device: Any,
    *,
    chunk_size: int = 1024,
    max_tokens: int = 0,
) -> tuple[float, int]:
    """Token-weighted held-out cross-entropy loss strictly over masked assistant tokens (batched when max_tokens > 0)."""
    import torch

    if not val_segments:
        return float("nan"), 0
    was_training = model.training
    model.eval()
    weighted_sum = 0.0
    total_toks = 0
    batches = _pack_sft_micro_batches(val_segments, max_tokens=max_tokens, shuffle_batches=False)
    try:
        with torch.no_grad():
            for batch in batches:
                ids_t, tgt_t, mask_t, attn_t = _collate_sft_batch(batch, device)
                loss, n_tok = _chunked_sft_ce_loss(
                    model, ids_t, tgt_t, mask_t, attention_mask=attn_t, chunk_size=chunk_size, use_autocast=True
                )
                if n_tok > 0 and torch.isfinite(loss):
                    weighted_sum += float(loss.item()) * n_tok
                    total_toks += n_tok
                del ids_t, tgt_t, mask_t, attn_t, loss
    finally:
        if was_training:
            model.train()
    return (weighted_sum / total_toks if total_toks > 0 else float("nan")), total_toks


def _save_sft_checkpoint(
    model: Any,
    tokenizer: Any,
    ckpt_dir: Path,
    *,
    backup_root: Path | None,
    meta: dict[str, Any],
) -> None:
    """Save PEFT LoRA adapter + metadata locally and optionally mirror to persistent backup storage."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    (ckpt_dir / "ckpt_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    copied_msg = ""
    if backup_root is not None:
        try:
            dst = backup_root / ckpt_dir.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(ckpt_dir, dst, dirs_exist_ok=True)
            copied_msg = f" -> backed up to {dst}"
        except Exception as exc:
            copied_msg = f" (BACKUP FAILED: {type(exc).__name__}: {exc})"
    print(f"[SFT-CKPT] Saved {ckpt_dir}{copied_msg}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 1 Zero-Leakage Oracle SFT Warm-Start for 1x Tesla T4.")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--output-dir", default="runs/sft_warmstart")
    p.add_argument("--run-version", default="sft")
    p.add_argument("--no-4bit", action="store_true", help="Native FP16 + LoRA (matches GRPO --no-4bit).")
    p.add_argument("--seed-start", type=int, default=20_000)
    p.add_argument("--seed-end", type=int, default=20_119, help="Inclusive; 20000..20119 = 120 disjoint SFT seeds.")
    p.add_argument("--min-reward", type=float, default=0.90, help="Keep only high-quality Oracle demonstrations.")
    p.add_argument("--teacher-jsonl", action="append", default=[], help="Optional LLM teacher JSONL(s) strictly on SFT seeds 20000..29999.")
    p.add_argument("--teacher-min-reward", type=float, default=0.55, help="Rejection-sampling reward floor for LLM teacher episodes.")
    p.add_argument("--max-steps", type=int, default=CANONICAL_MAX_STEPS)
    p.add_argument("--layout-styles", default="grid")
    p.add_argument("--forbid-grid", action="store_true", help="Hard-fail if any episode uses layout='grid'.")
    p.add_argument("--diversify", action="store_true", help="Enable varied room/opening order, decoy scouts, and masked error-recovery retries.")
    p.add_argument("--require-both-variants", action="store_true", help="Hard-fail unless cf=0 and cf=1 both appear for all 6 families.")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--chunk-size", type=int, default=1024)
    p.add_argument("--max-train-tokens", type=int, default=0, help="Pack length-sorted segments up to N padded tokens per micro-batch (0=mb=1; 16384 great on A100-40GB).")
    p.add_argument("--compact-step", type=int, default=CANONICAL_COMPACT_STEP)
    p.add_argument("--compact-interval", type=int, default=CANONICAL_COMPACT_INTERVAL)
    p.add_argument("--compact-recent", type=int, default=CANONICAL_COMPACT_RECENT)
    p.add_argument("--disable-thinking", action="store_true", default=True)
    p.add_argument("--rng-seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.10, help="Fraction of SFT seeds held out for eval_loss (seed-level, zero overlap).")
    p.add_argument("--eval-every", type=int, default=15, help="Compute held-out eval_loss every N opt steps (and step 0 + epoch ends).")
    p.add_argument("--save-every", type=int, default=15, help="Save checkpoint adapter every N opt steps (and epoch ends).")
    p.add_argument("--backup-dir", default="", help="Optional directory to mirror every checkpoint.")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing (only use after verifying longest-sample VRAM fits!).")
    p.add_argument("--eval-episodes", type=int, default=6, help="Unseen-seed greedy full episodes run right after SFT (0 disables).")
    p.add_argument("--validate-only", action="store_true", help="Run full episode + tokenized segment validation and exit before loading GPU model.")
    p.add_argument("--dry-run", action="store_true", help="Collect 6 seeds and verify leakage, validation & packing on CPU.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    configure_logging("WARNING")
    validate_sft_seed_range(args.seed_start, args.seed_end)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_utc = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{args.run_version}_{ts_utc}" if args.run_version else ts_utc
    log_path = out_dir / f"sft_{run_id}.log"
    metrics_path = out_dir / f"sft_metrics_{run_id}.jsonl"
    log_fh = log_path.open("a", encoding="utf-8", buffering=1)
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = _TeeWriter(orig_out, log_fh)  # type: ignore[assignment]
    sys.stderr = _TeeWriter(orig_err, log_fh)  # type: ignore[assignment]

    try:
        seeds = list(range(args.seed_start, (args.seed_start + 6) if args.dry_run else (args.seed_end + 1)))
        # Double-check every individual seed against ALL frozen eval partitions.
        for s in seeds:
            assert SFT_SEED_MIN <= s <= SFT_SEED_MAX, f"Seed {s} outside SFT partition!"
            assert s not in ALL_PRIMARY_SEEDS, f"LEAKAGE DETECTED: seed {s} in ALL_PRIMARY_SEEDS!"
            assert s < GRPO_SEED_MIN and s < GENERALIZATION_SEED_MIN

        layout_styles = tuple(s.strip() for s in args.layout_styles.split(",") if s.strip()) or ("grid",)
        t0 = time.perf_counter()
        print(
            f"[T4-SFT] run_id={run_id} | ZERO-LEAKAGE CHECK PASS | "
            f"collecting {len(seeds)} Oracle episodes on seeds [{seeds[0]}..{seeds[-1]}] "
            f"(strictly disjoint from DEV 0..9999, PRIMARY 10000..19999, GRPO 30000..99999, GEN 100000+)",
            flush=True,
        )

        jobs = [
            (s, args.max_steps, layout_styles, args.compact_step, args.compact_interval, args.compact_recent, bool(args.diversify))
            for s in seeds
        ]
        if args.workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                episodes = list(pool.map(_collect_one_oracle_episode, jobs))
        else:
            episodes = [_collect_one_oracle_episode(j) for j in jobs]

        kept = [ep for ep in episodes if ep["reward"] >= args.min_reward and ep["malformed_calls"] == 0]
        if args.teacher_jsonl:
            t_paths = [Path(p) for p in args.teacher_jsonl]
            teacher_eps = load_teacher_episodes_from_jsonl(
                t_paths,
                min_reward=args.teacher_min_reward,
                max_steps=args.max_steps,
                compact_step=args.compact_step,
                compact_interval=args.compact_interval,
                compact_recent=args.compact_recent,
            )
            print(
                f"[T4-SFT] Loaded {len(teacher_eps)} rejection-sampled teacher demos "
                f"(min_reward>={args.teacher_min_reward}, fab=0, ZERO-LEAKAGE PASS) from {[p.name for p in t_paths]}",
                flush=True,
            )
            kept.extend(teacher_eps)
        fam_counts: dict[str, int] = {}
        for ep in kept:
            fam_counts[ep["task_family"]] = fam_counts.get(ep["task_family"], 0) + 1
        print(
            f"[T4-SFT] Collected {len(kept)}/{len(episodes)} clean demos in {time.perf_counter()-t0:.1f}s | "
            f"mean_rew={sum(e['reward'] for e in kept)/max(1,len(kept)):+.4f} | families={fam_counts}",
            flush=True,
        )
        if not kept:
            raise RuntimeError("No demonstrations passed reward filter.")

        ep_report = validate_sft_episodes(
            kept,
            require_all_families=not args.dry_run,
            forbid_grid=bool(args.forbid_grid),
            require_both_variants=bool(args.require_both_variants),
        )
        print(
            f"[T4-SFT VALIDATOR PASS] episodes={ep_report['episodes']} seeds=[{ep_report['seed_min']}..{ep_report['seed_max']}] "
            f"steps={ep_report['step_min']}..{ep_report['step_max']} (mean={ep_report['step_mean']}, std={ep_report['step_std']}) "
            f"retries={ep_report['retry_recovery_episodes']} scouts={ep_report['decoy_scout_episodes']} "
            f"sup_turns={ep_report['supervised_turns']} (masked_out={ep_report['masked_out_turns']}) "
            f"layouts={ep_report['layout_counts']} sources={ep_report['source_counts']}",
            flush=True,
        )
        (out_dir / f"sft_validation_report_{run_id}.json").write_text(
            json.dumps(ep_report, indent=2), encoding="utf-8"
        )
        if args.dry_run:
            print("[T4-SFT DRY-RUN] Passed cleanly.", flush=True)
            return 0

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        system_prompt = build_rl_system_prompt()
        # Seed-level held-out split (zero segment overlap between train and val!).
        split_rng = random.Random(args.rng_seed + 1009)
        all_kept_seeds = sorted({int(ep["seed"]) for ep in kept})
        split_rng.shuffle(all_kept_seeds)
        n_val = max(1, int(round(len(all_kept_seeds) * args.val_fraction))) if (args.val_fraction > 0 and len(all_kept_seeds) >= 10) else 0
        val_seed_set = set(all_kept_seeds[:n_val])
        train_eps = [ep for ep in kept if int(ep["seed"]) not in val_seed_set]
        val_eps = [ep for ep in kept if int(ep["seed"]) in val_seed_set]

        train_segments: list[SftSegment] = []
        for ep in train_eps:
            train_segments.extend(
                pack_episode_into_sft_segments(
                    ep,
                    tokenizer,
                    system_prompt,
                    max_seq_len=args.max_seq_len,
                    max_new_tokens=args.max_new_tokens,
                    disable_thinking=args.disable_thinking,
                )
            )
        val_segments: list[SftSegment] = []
        for ep in val_eps:
            val_segments.extend(
                pack_episode_into_sft_segments(
                    ep,
                    tokenizer,
                    system_prompt,
                    max_seq_len=args.max_seq_len,
                    max_new_tokens=args.max_new_tokens,
                    disable_thinking=args.disable_thinking,
                )
            )
        segments = train_segments
        seg_report = validate_sft_segments(train_segments + val_segments, tokenizer, max_seq_len=args.max_seq_len)
        full_val_report = {
            **ep_report,
            **seg_report,
            "train_episodes": len(train_eps),
            "val_episodes": len(val_eps),
            "train_segments": len(train_segments),
            "val_segments": len(val_segments),
            "val_seeds": sorted(val_seed_set),
        }
        (out_dir / f"sft_validation_report_{run_id}.json").write_text(
            json.dumps(full_val_report, indent=2), encoding="utf-8"
        )
        tot_asst = int(seg_report["total_asst_tokens"])
        max_len = int(seg_report["max_len"])
        print(
            f"[T4-SFT TOKEN ALIGNMENT PASS] train={len(train_eps)} eps/{len(train_segments)} segs | "
            f"val={len(val_eps)} eps/{len(val_segments)} segs (held-out seeds={len(val_seed_set)}) | "
            f"max_len={max_len}, spans_verified={seg_report['supervised_spans_checked']}, total_asst_tokens={tot_asst}",
            flush=True,
        )
        if args.validate_only:
            print("[T4-SFT VALIDATE-ONLY] All episode & token alignment checks PASSED.", flush=True)
            return 0

        import bitsandbytes as bnb
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig, get_cosine_schedule_with_warmup

        device = torch.device("cuda")

        # Free raw episode text before GPU model load.
        kept_seeds = [e["seed"] for e in kept]
        del episodes, kept
        gc.collect()

        amp_dtype = compute_amp_dtype(device)
        use_grad_ckpt = not bool(args.no_grad_ckpt)
        backup_root = Path(args.backup_dir) if args.backup_dir else None
        ckpt_root = out_dir / "checkpoints"
        print(
            f"[T4-SFT] GPU: {torch.cuda.get_device_name(0)} (dtype={amp_dtype}, grad_ckpt={use_grad_ckpt}, "
            f"backup_dir={backup_root or 'none'})",
            flush=True,
        )
        if args.no_4bit:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=amp_dtype, device_map={"": 0}, attn_implementation="sdpa"
            )
            if use_grad_ckpt:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.enable_input_require_grads()
        else:
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=amp_dtype,
            )
            model = AutoModelForCausalLM.from_pretrained(
                args.model, quantization_config=qcfg, device_map={"": 0}, attn_implementation="sdpa"
            )
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=use_grad_ckpt, gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        model.config.use_cache = False
        model.print_trainable_parameters()

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        mb_count_est = len(_pack_sft_micro_batches(segments, max_tokens=int(args.max_train_tokens), shuffle_batches=False))
        total_opt_steps = max(1, math.ceil((mb_count_est * args.epochs) / args.grad_accum))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, max(1, int(total_opt_steps * args.warmup_ratio)), total_opt_steps
        )

        script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        try:
            git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            git_commit = "unknown"

        (out_dir / f"sft_config_{run_id}.json").write_text(
            json.dumps(
                {
                    **vars(args),
                    "run_id": run_id,
                    "git_commit": git_commit,
                    "script_sha256": script_sha,
                    "leakage_check": "PASS",
                    "kept_episodes": len(kept_seeds),
                    "kept_seeds_sha256": hashlib.sha256(json.dumps(kept_seeds).encode()).hexdigest()[:16],
                    "kept_seed_min": min(kept_seeds),
                    "kept_seed_max": max(kept_seeds),
                    "train_episodes": len(train_eps),
                    "val_episodes": len(val_eps),
                    "val_seeds": sorted(val_seed_set),
                    "segments": len(segments),
                    "val_segments": len(val_segments),
                    "grad_ckpt": use_grad_ckpt,
                    "total_asst_tokens": tot_asst,
                    "total_opt_steps": total_opt_steps,
                    "family_counts": fam_counts,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        if backup_root is not None:
            backup_root.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_dir / f"sft_config_{run_id}.json", backup_root / f"sft_config_{run_id}.json")
            shutil.copy2(out_dir / f"sft_validation_report_{run_id}.json", backup_root / f"sft_validation_report_{run_id}.json")

        rng = random.Random(args.rng_seed)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        opt_step = 0
        best_eval_loss = float("inf")
        t_train = time.perf_counter()

        def _log_eval_loss(tag: str, epoch_num: int) -> float | None:
            nonlocal best_eval_loss
            if not val_segments:
                return None
            t_evl = time.perf_counter()
            ev_loss, ev_toks = _compute_eval_loss(
                model, val_segments, device, chunk_size=args.chunk_size, max_tokens=int(args.max_train_tokens)
            )
            ev_row = {
                "run_id": run_id,
                "event": "eval_loss",
                "tag": tag,
                "epoch": epoch_num,
                "opt_step": opt_step,
                "eval_loss": round(ev_loss, 4) if math.isfinite(ev_loss) else None,
                "eval_tokens": ev_toks,
                "eval_s": round(time.perf_counter() - t_evl, 1),
                "elapsed_s": round(time.perf_counter() - t_train, 1),
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(ev_row) + "\n")
                mf.flush()
            print(
                f"[SFT Validation | {tag} | Epoch {epoch_num} | Step {opt_step:02d}/{total_opt_steps:02d}] "
                f"Held-out Eval Loss: {ev_loss:.4f} ({ev_toks} tokens, {ev_row['eval_s']:.1f}s)",
                flush=True,
            )
            if math.isfinite(ev_loss) and ev_loss < best_eval_loss:
                best_eval_loss = ev_loss
                _save_sft_checkpoint(
                    model,
                    tokenizer,
                    ckpt_root / "ckpt_best",
                    backup_root=backup_root,
                    meta={"run_id": run_id, "tag": "best", "epoch": epoch_num, "opt_step": opt_step, "eval_loss": round(ev_loss, 4)},
                )
            return ev_loss

        # Record step-0 baseline eval_loss.
        _log_eval_loss("step0", 0)

        for epoch in range(1, args.epochs + 1):
            batches = _pack_sft_micro_batches(
                segments, max_tokens=int(args.max_train_tokens), shuffle_batches=True, rng=rng
            )
            epoch_losses: list[float] = []
            segs_done = 0

            for step_start in range(0, len(batches), args.grad_accum):
                step_batches = batches[step_start : step_start + args.grad_accum]
                step_asst_toks = sum(sum(s.assistant_mask[1:]) for b in step_batches for s in b)
                if step_asst_toks <= 0:
                    continue
                step_loss_val = 0.0
                for batch in step_batches:
                    ids_t, tgt_t, mask_t, attn_t = _collate_sft_batch(batch, device)
                    loss, n_tok = _chunked_sft_ce_loss(
                        model, ids_t, tgt_t, mask_t, attention_mask=attn_t, chunk_size=args.chunk_size, use_autocast=True
                    )
                    if n_tok > 0 and torch.isfinite(loss):
                        weight = float(n_tok) / float(step_asst_toks)
                        (loss * weight).backward()
                        step_loss_val += float(loss.item()) * weight
                    segs_done += len(batch)
                    del ids_t, tgt_t, mask_t, attn_t, loss

                gn = float(torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm).item())
                if math.isfinite(gn):
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                epoch_losses.append(step_loss_val)
                lr_now = scheduler.get_last_lr()[0]
                vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                row = {
                    "run_id": run_id,
                    "epoch": epoch,
                    "opt_step": opt_step,
                    "total_opt_steps": total_opt_steps,
                    "seg_progress": f"{segs_done}/{len(segments)}",
                    "loss": round(step_loss_val, 4),
                    "grad_norm": round(gn, 3),
                    "lr": lr_now,
                    "vram_gb": vram,
                    "elapsed_s": round(time.perf_counter() - t_train, 1),
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row) + "\n")
                    mf.flush()
                print(
                    f"[SFT Epoch {epoch}/{args.epochs} | Step {opt_step:02d}/{total_opt_steps:02d} | "
                    f"Segments {segs_done:03d}/{len(segments)}] Train Loss: {step_loss_val:.4f} | "
                    f"Grad Norm: {gn:.2f} | LR: {lr_now:.2e} | Peak VRAM: {vram:.2f} GB | "
                    f"Elapsed: {row['elapsed_s']:.0f}s",
                    flush=True,
                )

                if args.eval_every > 0 and opt_step % args.eval_every == 0:
                    _log_eval_loss(f"step{opt_step}", epoch)
                if args.save_every > 0 and opt_step % args.save_every == 0:
                    _save_sft_checkpoint(
                        model,
                        tokenizer,
                        ckpt_root / f"ckpt_step_{opt_step:03d}",
                        backup_root=backup_root,
                        meta={"run_id": run_id, "epoch": epoch, "opt_step": opt_step, "train_loss": round(step_loss_val, 4)},
                    )
                    if backup_root is not None:
                        shutil.copy2(metrics_path, backup_root / metrics_path.name)

            ep_mean = sum(epoch_losses) / max(1, len(epoch_losses))
            print(f"[SFT Epoch {epoch}/{args.epochs} COMPLETE] Mean Train Loss: {ep_mean:.4f}", flush=True)
            _log_eval_loss(f"epoch{epoch}", epoch)
            _save_sft_checkpoint(
                model,
                tokenizer,
                ckpt_root / f"ckpt_epoch_{epoch}",
                backup_root=backup_root,
                meta={"run_id": run_id, "epoch": epoch, "opt_step": opt_step, "epoch_mean_loss": round(ep_mean, 4)},
            )
            if backup_root is not None:
                shutil.copy2(metrics_path, backup_root / metrics_path.name)

        # Save PEFT adapter only so train_grpo.py --resume-dir starts at opt_step=0.
        adapter_dir = out_dir / "sft_adapter"
        _save_sft_checkpoint(
            model,
            tokenizer,
            adapter_dir,
            backup_root=backup_root,
            meta={
                "run_id": run_id,
                "model": args.model,
                "leakage_check": "PASS",
                "seed_range": [args.seed_start, args.seed_end],
                "train_episodes": len(train_eps),
                "val_episodes": len(val_eps),
                "epochs": args.epochs,
                "final_opt_step": opt_step,
                "best_eval_loss": round(best_eval_loss, 4) if math.isfinite(best_eval_loss) else None,
                "elapsed_s": round(time.perf_counter() - t_train, 1),
            },
        )
        print(f"[T4-SFT] Saved clean SFT LoRA adapter to {adapter_dir} in {time.perf_counter()-t_train:.1f}s", flush=True)

        # Fail fast if greedy Turn 1 breaks JSON tool-call format.
        model.eval()
        model.config.use_cache = True
        probe_env = FieldAuditEnv(config=EnvConfig(max_steps=args.max_steps))
        probe_obs, _ = probe_env.reset(seed=GRPO_SEED_MIN)
        probe_ctx = InspectionContext(
            ContextPolicy(
                first_trigger_step=args.compact_step,
                interval_steps=args.compact_interval,
                recent=args.compact_recent,
                keep_turn_footers=True,
            )
        )
        p_body, p_st = format_agent_obs_parts(probe_obs)
        p_hist = probe_ctx.observe(probe_obs, p_body, status_line=p_st)
        probe_env.close()
        p_ids, _ = _render_budgeted_prompt_ids(
            tokenizer, system_prompt, p_hist, max_prompt_tokens=args.max_seq_len - 128, disable_thinking=args.disable_thinking
        )
        p_inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            gen = model.generate(p_inp, max_new_tokens=96, do_sample=False)
        probe_text = tokenizer.decode(gen[0, p_inp.shape[1] :], skip_special_tokens=True).strip()
        print(f"[T4-SFT SANITY GATE] unseen seed={GRPO_SEED_MIN} greedy Turn 1 -> {probe_text}", flush=True)
        try:
            probe_obj = json.loads(probe_text)
        except Exception as exc:
            raise RuntimeError(f"Post-SFT sanity gate FAILED (invalid JSON): {probe_text!r}") from exc
        if not isinstance(probe_obj, dict) or not isinstance(probe_obj.get("tool"), str):
            raise RuntimeError(f"Post-SFT sanity gate FAILED (missing 'tool' key): {probe_text!r}")

        if args.eval_episodes > 0:
            from train_grpo import rollout_batch_hf

            ev_jobs = [
                (
                    GRPO_SEED_MIN + i,
                    "SFT_EVAL",
                    EnvConfig(
                        task_family="auto",
                        layout_style=layout_styles[(i // len(TASK_FAMILIES)) % len(layout_styles)],  # type: ignore[arg-type]
                        max_steps=args.max_steps,
                        map_knowledge="full",
                        facility_size=8,
                        battery=95.0,
                    ),
                )
                for i in range(args.eval_episodes)
            ]
            ev_policy = ContextPolicy(
                first_trigger_step=args.compact_step,
                interval_steps=args.compact_interval,
                recent=args.compact_recent,
                keep_turn_footers=True,
            )
            t_ev = time.perf_counter()
            ev_groups = rollout_batch_hf(
                model=model,
                tokenizer=tokenizer,
                seed_jobs=ev_jobs,
                group_size=1,
                context_policy=ev_policy,
                system_prompt=system_prompt,
                max_new_tokens=args.max_new_tokens,
                max_seq_len=args.max_seq_len,
                temperature=0.0,
                top_p=1.0,
                disable_thinking=args.disable_thinking,
                device=device,
                merge_lora=bool(args.no_4bit),
                capture_transcripts=True,
                progress_prefix="[SFT-EVAL]",
            )
            ev_eps = [g[0] for g in ev_groups]
            ev_replay = out_dir / f"sft_eval_replay_{run_id}.jsonl"
            with ev_replay.open("w", encoding="utf-8") as efh:
                efh.write(
                    json.dumps(
                        {
                            "event": "eval_start",
                            "run_id": run_id,
                            "model": args.model,
                            "provider": "sft_eval",
                            "suite": "sft_eval",
                            "total_episodes": len(ev_eps),
                        }
                    )
                    + "\n"
                )
                for ei, ep in enumerate(ev_eps):
                    tag = f"sft_eval_e{ei:02d}"
                    for t_row in (ep.transcript or []):
                        efh.write(
                            json.dumps(
                                {
                                    "event": "ep_step",
                                    "split": "sft_eval",
                                    "preset": tag,
                                    "seed": ep.seed,
                                    "task_family": ep.task_family,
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
                                }
                            )
                            + "\n"
                        )
                    efh.write(
                        json.dumps(
                            {
                                "split": "sft_eval",
                                "preset": tag,
                                "seed": ep.seed,
                                "task_family": ep.task_family,
                                "layout_style": ep.layout_style,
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
                                "fab": ep.fab,
                                "mitigated": ep.mitigated,
                                "stage_scores": ep.criteria_scores,
                                "llm": {"model": args.model},
                            }
                        )
                        + "\n"
                    )
            mean_ev = sum(e.reward for e in ev_eps) / max(1, len(ev_eps))
            exact_ev = sum(1 for e in ev_eps if e.exact_pass)
            tp_ev = sum(e.tp for e in ev_eps)
            hz_ev = sum(e.total_hazards for e in ev_eps)
            print(
                f"[T4-SFT EVAL DONE] {len(ev_eps)} unseen episodes in {time.perf_counter()-t_ev:.1f}s | "
                f"mean_rew={mean_ev:+.4f} exact={exact_ev}/{len(ev_eps)} tp={tp_ev}/{hz_ev} | replay={ev_replay}",
                flush=True,
            )
            for e in ev_eps:
                print(
                    f"  [SFT-EVAL] {e.layout_style:<18} s={e.seed} {e.task_family:<26} "
                    f"st={e.steps:2d} batt={e.battery_left:4.1f}% rew={e.reward:+.4f} exact={e.exact_pass} tp={e.tp}/{e.total_hazards} fab={e.fab} mit={e.mitigated}",
                    flush=True,
                )
        return 0
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err
        log_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
