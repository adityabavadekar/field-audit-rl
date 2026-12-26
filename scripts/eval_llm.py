"""Multi-seed Tier 2 & Tier 3 LLM diagnostic harness (Full Verifier vs Core-Task Pass Rate)."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.panel import Panel

from fieldaudit import AuditBreakdown, EnvConfig, FieldAuditEnv, LLMAgent, LLMProvider, configure_logging
from fieldaudit.logging import (
    console,
    render_eval_episode,
    render_eval_header,
    render_eval_progress,
    render_eval_running_metrics,
    render_eval_summary_table,
)


def _core_pass(bd: AuditBreakdown) -> bool:
    """Strict core-task pass: identical to exact_pass semantics (requires submission, recovery & zero unauthorized acts), ignoring only malformed JSON."""
    unauth_pen = next((c.value for c in bd.criteria if c.name == "unauthorized_intervention"), 0.0)
    return bool(
        bd.submitted
        and bd.true_positives == bd.total_hazards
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


def _core_reward(bd: AuditBreakdown) -> float:
    """Normalized verifier reward excluding malformed_tool_penalty."""
    malformed_val = next((c.value for c in bd.criteria if c.name == "malformed_tool_penalty"), 0.0)
    return round(min(1.0, max(-1.0, bd.total_reward - malformed_val)), 4)


def _run_episode(
    *,
    provider: str,
    model: str,
    tier: int,
    seed: int,
    max_steps: int,
    task: str,
    progress_every: int = 5,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    cfg = EnvConfig.for_tier(tier, task_family=task, max_steps=max_steps)
    env = FieldAuditEnv(config=cfg)
    obs, _ = env.reset(seed=seed)
    assert env.world is not None

    agent = LLMAgent(provider=provider, model=model, enable_free_fallback=False)
    t0 = time.perf_counter()
    final_info: dict[str, Any] = {}
    turns: list[dict[str, Any]] = []
    err_msg: str | None = None

    try:
        while not obs.done:
            action_str, tele = agent.act(obs)
            obs, _, terminated, truncated, step_info = env.step(action_str)
            final_info = step_info
            err_detail = None
            if not obs.last_tool_ok:
                err_detail = (
                    obs.last_tool_result.get("detail")
                    or obs.last_tool_result.get("error")
                    or obs.last_tool_result.get("status")
                    or obs.last_tool_result.get("reflex_event")
                )
            turn_rec = {
                "step": obs.step,
                "tool": tele.action.get("tool"),
                "action": tele.action,
                "thought": tele.thought,
                "thought_tokens": tele.thought_tokens,
                "tool_ok": obs.last_tool_ok,
                "error": err_detail,
                "battery": obs.battery,
                "room": obs.pose.room_id,
                "latency_ms": tele.latency_ms,
                "cache_hit_rate": tele.cache_hit_rate,
                "prompt_tokens": tele.prompt_tokens,
                "cached_tokens": tele.cached_tokens,
            }
            turns.append(turn_rec)
            if on_step is not None:
                on_step(
                    {
                        "event": "ep_step",
                        "tier": tier,
                        "seed": seed,
                        "task_family": env.world.task_family,
                        "max_steps": max_steps,
                        **turn_rec,
                    }
                )
            if on_progress is not None and (obs.step == 1 or obs.step % max(1, progress_every) == 0):
                on_progress(
                    {
                        "event": "ep_progress",
                        "tier": tier,
                        "seed": seed,
                        "task_family": env.world.task_family,
                        "step": obs.step,
                        "max_steps": max_steps,
                        "tool": tele.action.get("tool"),
                        "tool_ok": obs.last_tool_ok,
                        "room": obs.pose.room_id,
                        "battery": round(obs.battery, 1),
                        "findings_logged": len(obs.logged_findings),
                        "latency_ms": tele.latency_ms,
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                    }
                )
            if terminated or truncated:
                break
    except Exception as exc:
        err_msg = str(exc)
    finally:
        wall_s = round(time.perf_counter() - t0, 2)
        llm_stats = agent.summary_stats()
        agent.close()
        env.close()

    bd: AuditBreakdown | None = final_info.get("breakdown")
    if bd is None:
        return {
            "tier": tier,
            "seed": seed,
            "task_family": env.world.task_family,
            "error": err_msg or "no_breakdown",
            "wall_s": wall_s,
            "llm": llm_stats,
        }

    return {
        "tier": tier,
        "seed": seed,
        "task_family": env.world.task_family,
        "faults": [f"{f.subsystem}:{f.fault_class}@{f.trigger_step}" for f in env.world.faults],
        "steps": obs.step,
        "wall_s": wall_s,
        "full_reward": bd.total_reward,
        "full_exact_pass": bd.exact_pass,
        "core_reward": _core_reward(bd),
        "core_pass": _core_pass(bd),
        "tp": bd.true_positives,
        "total_hazards": bd.total_hazards,
        "mitigated": bd.valve_mitigated,
        "auth_fp": bd.authorized_false_positives,
        "fp": bd.false_positives,
        "fab": bd.fabricated_claims,
        "ent_hits": bd.entity_collisions,
        "malformed": bd.malformed_calls,
        "submitted": bd.submitted,
        "status": bd.mission_status,
        "battery_left": bd.battery_remaining,
        "recovery_rate": bd.recovery_rate,
        "false_success": bd.false_success_rate > 0.0,
        "stage_scores": {c.name: c.value for c in bd.criteria},
        "llm": llm_stats,
        "turns": turns,
    }


def _diagnose(t2_core: float, t3_core: float) -> tuple[str, str]:
    if t2_core > 0.70 and t3_core > 0.45:
        return (
            "TOO EASY / SATURATED",
            "Make sensor faults silent, tighten battery lock, add a 2nd hop to decoy/retrofit docs, and add an unrecoverable hard-fault seed.",
        )
    if t3_core < 0.05:
        return (
            "TOO PUNISHING / POSSIBLE BUG",
            "Inspect failing Tier 3 traces to verify the oracle still clears them cleanly.",
        )
    if 0.40 <= t2_core <= 0.65 and 0.10 <= t3_core <= 0.35:
        return (
            "SWEET SPOT",
            "Keep difficulty; tighten JSON tool-calling schema so failures come from reasoning instead of formatting.",
        )
    return (
        "MIXED / BORDERLINE",
        f"Inspect per-task breakdown (T2 core={t2_core*100:.1f}%, T3 core={t3_core*100:.1f}%) and tune leaking or failing task families.",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate LLM across Tier 2 & Tier 3 seeds.")
    parser.add_argument("--provider", choices=tuple(p.value for p in LLMProvider), default=LLMProvider.OPENROUTER.value)
    parser.add_argument("--model", default="prime-intellect/intellect-4:free")
    parser.add_argument("--tiers", default="2,3", help="Comma-separated difficulty tiers to run (default '2,3').")
    parser.add_argument("--seeds-per-tier", type=int, default=8, help="Seeds per tier (default 8 -> 16 total episodes).")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=55)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=5, help="Emit live step heartbeat every N steps.")
    parser.add_argument("--task", default="auto")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()

    configure_logging("WARNING")
    tiers = [int(x.strip()) for x in args.tiers.split(",") if x.strip()]
    jobs = [(tier, args.seed_start + i) for tier in tiers for i in range(args.seeds_per_tier)]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"eval_{args.provider}_{args.model.replace('/', '_').replace(':', '_')}_{ts}.jsonl"

    render_eval_header(
        provider=args.provider,
        model=args.model,
        total_episodes=len(jobs),
        seeds_per_tier=args.seeds_per_tier,
        seed_start=args.seed_start,
        max_steps=args.max_steps,
        workers=args.workers,
        task=args.task,
        log_path=str(log_path),
    )

    results: list[dict[str, Any]] = []
    with log_path.open("w", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "event": "eval_start",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "provider": args.provider,
                    "model": args.model,
                    "seeds_per_tier": args.seeds_per_tier,
                    "seed_start": args.seed_start,
                    "total_episodes": len(jobs),
                    "max_steps": args.max_steps,
                    "workers": args.workers,
                    "task": args.task,
                },
                sort_keys=True,
            )
            + "\n"
        )
        fh.flush()
        io_lock = threading.Lock()

        def _emit_step(evt: dict[str, Any]) -> None:
            with io_lock:
                fh.write(json.dumps(evt, sort_keys=True) + "\n")
                fh.flush()

        def _emit_progress(evt: dict[str, Any]) -> None:
            with io_lock:
                fh.write(json.dumps(evt, sort_keys=True) + "\n")
                fh.flush()
                render_eval_progress(evt)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    _run_episode,
                    provider=args.provider,
                    model=args.model,
                    tier=t,
                    seed=s,
                    max_steps=args.max_steps,
                    task=args.task,
                    progress_every=args.progress_every,
                    on_progress=_emit_progress,
                    on_step=_emit_step,
                ): (t, s)
                for t, s in jobs
            }
            for fut in as_completed(futs):
                rec = fut.result()
                results.append(rec)
                with io_lock:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")
                    fh.flush()
                    render_eval_episode(rec, len(results), len(jobs))
                    render_eval_running_metrics(results)

    results.sort(key=lambda r: (r["tier"], r["seed"]))
    tier_core = render_eval_summary_table(
        results,
        title="Final Evaluation Summary (All Attempted Episodes in Denominator)",
    )
    diag, action = _diagnose(tier_core.get(2, 0.0), tier_core.get(3, 0.0))
    console.print(Panel.fit(f"[bold yellow]Diagnosis: {diag}[/bold yellow]\n{action}", border_style="yellow"))
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "event": "eval_summary",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "tier_2_core_pass": round(tier_core.get(2, 0.0), 4),
                    "tier_3_core_pass": round(tier_core.get(3, 0.0), 4),
                    "diagnosis": diag,
                    "action": action,
                },
                sort_keys=True,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
