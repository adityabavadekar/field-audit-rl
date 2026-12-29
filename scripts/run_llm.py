"""Transparent unified LLM runner with live Rich telemetry, prefix-cache metrics, and JSONL logs."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.panel import Panel
from rich.table import Table

from fieldaudit.agents.context import add_compaction_args, policy_from_args
from fieldaudit import AuditBreakdown, EnvConfig, FieldAuditEnv, LLMAgent, LLMProvider, configure_logging
from fieldaudit.constants import TaskFamilyName
from fieldaudit.logging import console
from fieldaudit.sim.hud import (
    ViewerHUDState,
    build_hud_texts,
    init_viewer_camera,
    make_viewer_step_callback,
    update_scene_overlays,
)
from fieldaudit.tool_contracts import clip_text, format_tool_result_brief


def _render_final_tables(bd: AuditBreakdown, llm_stats: dict[str, Any], wall_s: float, log_path: Path) -> None:
    rubric = Table(title="Normalized Verifier Rubric ([-1.0, +1.0])", show_header=True, header_style="bold cyan")
    rubric.add_column("Criterion", style="white")
    rubric.add_column("Score", justify="right", style="bold")
    rubric.add_column("Reason", style="dim")
    for c in bd.criteria:
        col = "green" if c.value > 0 else ("red" if c.value < 0 else "white")
        rubric.add_row(c.name, f"[{col}]{c.value:+.4f}[/{col}]", c.reason)
    rubric.add_section()
    tcol = "bold green" if bd.exact_pass else ("yellow" if bd.total_reward > 0 else "bold red")
    rubric.add_row(
        "TOTAL REWARD",
        f"[{tcol}]{bd.total_reward:+.4f}[/{tcol}]",
        f"exact_pass={bd.exact_pass} | TP={bd.true_positives}/{bd.total_hazards} | Mitigated={bd.valve_mitigated} "
        f"| F1={bd.findings_f1:.2f} | AuthFP={bd.authorized_false_positives} | Fab={bd.fabricated_claims}",
    )

    llm_tbl = Table(title="LLM Telemetry, Cost & Prefix-Cache Summary", show_header=True, header_style="bold magenta")
    llm_tbl.add_column("Metric", style="cyan")
    llm_tbl.add_column("Value", justify="right", style="bold white")
    llm_tbl.add_row("Provider / Model", f"{llm_stats['provider']} / {llm_stats['model']}")
    llm_tbl.add_row("Cache Mode", str(llm_stats["cache_mode"]))
    llm_tbl.add_row(
        "Turns / Wall Time",
        f"{llm_stats['turns']} turns / {wall_s:.2f} s (LLM {llm_stats['total_latency_s']:.2f} s, avg {llm_stats['avg_latency_ms']:.0f} ms)",
    )
    llm_tbl.add_row("Prompt / Cached Tokens", f"{llm_stats['prompt_tokens']:,} / {llm_stats['cached_tokens']:,}")
    llm_tbl.add_row("Output / Thought Tokens", f"{llm_stats['output_tokens']:,} / {llm_stats['thought_tokens']:,}")
    llm_tbl.add_row("Prefix Cache Hit Rate", f"[bold green]{llm_stats['overall_cache_hit_rate'] * 100:.1f}%[/bold green]")
    llm_tbl.add_row("Actual Cost / Uncached Cost", f"${llm_stats['total_cost_usd']:.6f} / ${llm_stats['uncached_cost_usd']:.6f}")
    llm_tbl.add_row("Cache Savings", f"[green]${llm_stats['cache_savings_usd']:.6f}[/green]")
    llm_tbl.add_row("JSONL Audit Log", str(log_path))

    console.print(rubric)
    console.print(llm_tbl)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FieldAudit-RL with unified LLMAgent and full JSONL tracing.")
    parser.add_argument(
        "--provider",
        choices=tuple(p.value for p in LLMProvider),
        default=LLMProvider.OPENROUTER.value,
        help="LLM backend provider.",
    )
    parser.add_argument("--model", default=None, help="Model ID (defaults per provider).")
    parser.add_argument(
        "--task",
        default=TaskFamilyName.SHIFT_CHANGE_HINDSIGHT.value,
        choices=("auto", *(t.value for t in TaskFamilyName)),
        help="Task family to run.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Episode seed.")
    parser.add_argument("--map-knowledge", choices=("full", "partial", "unmapped"), default="full")
    parser.add_argument("--facility-size", type=int, default=8)
    parser.add_argument("--battery", type=float, default=95.0)
    parser.add_argument("--sensor-fault-prob", type=float, default=0.35)
    parser.add_argument("--mission-deadline", type=float, default=300.0)
    parser.add_argument("--inspection-targets", type=int, default=2)
    parser.add_argument("--document-noise", type=float, default=0.35)
    parser.add_argument("--traffic-density", type=float, default=0.50)
    parser.add_argument("--randomize-factors", action="store_true")
    add_compaction_args(parser)
    parser.add_argument("--max-steps", type=int, default=55, help="Max environment steps.")
    parser.add_argument("--explicit-cache", action="store_true", help="Attempt explicit Gemini cached_content creation.")
    parser.add_argument("--watch", action="store_true", help="Open live 3D MuJoCo viewer while the LLM runs.")
    parser.add_argument("--speed", type=float, default=1.5, help="Viewer physics playback speed when --watch is set.")
    parser.add_argument("--log-dir", default="logs", help="Directory for structured JSONL logs.")
    parser.add_argument("--log-level", default="WARNING", help="Python logging level.")
    args = parser.parse_args()

    configure_logging(args.log_level)
    cfg = EnvConfig(
        task_family=args.task,  # type: ignore[arg-type]
        max_steps=args.max_steps,
        map_knowledge=args.map_knowledge,  # type: ignore[arg-type]
        facility_size=args.facility_size,
        battery=args.battery,
        sensor_fault_probability=args.sensor_fault_prob,
        mission_deadline=args.mission_deadline,
        inspection_targets=args.inspection_targets,
        document_noise=args.document_noise,
        traffic_density=args.traffic_density,
        randomize_factors=args.randomize_factors,
    )
    env = FieldAuditEnv(config=cfg)
    obs, _ = env.reset(seed=args.seed)
    assert env.world is not None

    agent = LLMAgent(
        provider=args.provider,
        model=args.model,
        explicit_cache=args.explicit_cache,
        context_policy=policy_from_args(args),
    )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{agent.provider.value}_{env.world.task_family}_seed{args.seed}_{ts}.jsonl"

    hz_debug = ", ".join(
        f"{h.asset_id}:{h.room_id}({h.fault_code}{'|DECOY' if h.is_authorized else ''})"
        for h in env.world.hazards
    )
    faults_debug = ", ".join(f"{f.subsystem}:{f.fault_class}@{f.trigger_step}" for f in env.world.faults) or "none"

    console.print(
        Panel.fit(
            f"[bold cyan]FieldAudit-RL Live LLM Run ({agent.provider.value.upper()})[/bold cyan]\n"
            f"Model: [bold]{agent.model}[/bold] | Cache: [bold]{agent.cache_mode}[/bold]\n"
            f"Task: [bold green]{env.world.task_family}[/bold green] | Seed {args.seed} | {env.config.map_knowledge} ({len(env.world.rooms)} bays) | Batt {env.config.battery:.0f} | DL {env.config.mission_deadline:.0f}s\n"
            f"Hidden Truth (eval log): [yellow]{hz_debug}[/yellow] | Faults: [magenta]{faults_debug}[/magenta]\n"
            f"JSONL Log: [cyan]{log_path}[/cyan]",
            border_style="cyan",
        )
    )

    t_wall0 = time.perf_counter()
    final_info: dict[str, Any] = {}
    viewer = None
    hud = ViewerHUDState(model_label=agent.model, mode_label=f"LIVE:{agent.provider.value.upper()}", show_truth=True)
    hud.record_robot_pos(obs.pose.x, obs.pose.y)

    if args.watch:
        import mujoco.viewer

        assert env.model is not None and env.data is not None
        viewer = mujoco.viewer.launch_passive(
            env.model, env.data, show_left_ui=False, show_right_ui=False
        )
        dt_ctrl = (env.config.physics_timestep * env.config.nstep) / max(args.speed, 0.1)
        init_viewer_camera(viewer, env, obs, hud)
        env.set_step_callback(make_viewer_step_callback(viewer, env, hud, dt_ctrl))

    with log_path.open("w", encoding="utf-8") as log_fh:
        log_fh.write(
            json.dumps(
                {
                    "event": "run_start",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "provider": agent.provider.value,
                    "model": agent.model,
                    "cache_mode": agent.cache_mode,
                    "seed": args.seed,
                    "factors": dict(env.world.factors),
                    "task_family": env.world.task_family,
                    "config": env.config.model_dump(),
                    "ground_truth_hazards": [
                        {"asset_id": h.asset_id, "room_id": h.room_id, "fault_code": h.fault_code, "is_decoy": h.is_authorized}
                        for h in env.world.hazards
                    ],
                },
                sort_keys=True,
            )
            + "\n"
        )
        log_fh.flush()

        try:
            while not obs.done and (viewer is None or viewer.is_running()):
                action_str, tele = agent.act(obs)
                if tele.action.get("tool") == "navigate_to" and "x" in tele.action and "y" in tele.action:
                    hud.nav_target = (float(tele.action["x"]), float(tele.action["y"]))
                t_env0 = time.perf_counter()
                obs, step_reward, terminated, truncated, step_info = env.step(action_str)
                env_ms = round((time.perf_counter() - t_env0) * 1000.0, 1)
                final_info = step_info

                hud.model_label = tele.model
                hud.record_robot_pos(obs.pose.x, obs.pose.y)
                hud.record_step(
                    obs,
                    tele.action,
                    thought=tele.thought,
                    latency_ms=tele.latency_ms,
                    cache_hit_rate=tele.cache_hit_rate,
                    prompt_tokens=tele.prompt_tokens,
                    cached_tokens=tele.cached_tokens,
                    cum_cost_usd=tele.cum_cost_usd,
                )

                if viewer is not None and viewer.is_running():
                    with viewer.lock():
                        update_scene_overlays(viewer.user_scn, env, hud)
                    viewer.set_texts(build_hud_texts(env, obs, hud, breakdown=step_info.get("breakdown")))
                    viewer.sync()

                tool_name = str(tele.action.get("tool", "invalid"))
                ok_badge = "[green]OK[/green]" if obs.last_tool_ok else "[yellow]WARN[/yellow]"
                compact_badge = (
                    f" [bold yellow][COMPACTED {tele.compacted_turns}t -> total {tele.compacted_total}][/bold yellow]"
                    if tele.compacted_turns > 0
                    else ""
                )
                console.print(
                    f"[bold]Step {obs.step:02d}/{obs.max_steps}[/bold] "
                    f"[dim]{tele.latency_ms:5.0f}ms[/dim] | "
                    f"tok={tele.prompt_tokens:,} ([green]cache {tele.cache_hit_rate * 100:4.1f}%[/green]) | "
                    f"[cyan]${tele.cum_cost_usd:.5f}[/cyan] | "
                    f"Batt {obs.battery:5.1f}% @ {obs.pose.room_id} | "
                    f"{ok_badge} [magenta]{tool_name}[/magenta]{compact_badge} -> {format_tool_result_brief(tool_name, obs.last_tool_ok, obs.last_tool_result, max_len=100)}"
                )
                if tele.thought:
                    console.print(f"  [dim italic]thought: {clip_text(tele.thought, 180)}[/dim italic]")

                log_fh.write(
                    json.dumps(
                        {
                            "event": "turn",
                            "llm": agent.turn_record_dict(tele),
                            "env": {
                                "step": obs.step,
                                "sim_time": obs.sim_time,
                                "env_latency_ms": env_ms,
                                "physics_steps_delta": step_info.get("physics_steps_delta", 0),
                                "battery": obs.battery,
                                "pose": obs.pose.model_dump(),
                                "tool_ok": obs.last_tool_ok,
                                "tool_result": obs.last_tool_result,
                                "step_reward": step_reward,
                                "terminated": terminated,
                                "truncated": truncated,
                            },
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                log_fh.flush()

                if terminated or truncated:
                    break
        finally:
            wall_s = round(time.perf_counter() - t_wall0, 2)
            llm_stats = agent.summary_stats()
            bd: AuditBreakdown | None = final_info.get("breakdown")
            log_fh.write(
                json.dumps(
                    {
                        "event": "run_summary",
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "wall_time_s": wall_s,
                        "total_physics_steps": env.controller.total_physics_steps if env.controller else 0,
                        "llm_summary": llm_stats,
                        "verifier": bd.model_dump() if bd is not None else None,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            log_fh.flush()
            env.set_step_callback(None)
            if viewer is not None:
                viewer.close()
            agent.close()
            env.close()

    if bd is not None:
        _render_final_tables(bd, llm_stats, wall_s, log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
