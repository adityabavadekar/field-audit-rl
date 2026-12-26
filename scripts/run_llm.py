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

from fieldaudit import AuditBreakdown, EnvConfig, FieldAuditEnv, LLMAgent, LLMProvider, configure_logging
from fieldaudit.constants import TaskFamilyName
from fieldaudit.logging import console
from fieldaudit.sim.hud import ViewerHUDState, build_hud_texts, update_scene_overlays


def _short_result(tool: str, ok: bool, res: dict[str, Any]) -> str:
    if not ok:
        return f"ERR: {res.get('error') or res.get('status') or res.get('fault_code') or res.get('reflex_event')}"
    if tool == "navigate_to":
        return f"{res.get('status')} d={res.get('distance_remaining')}m wall={res.get('wall_collisions')} ent={res.get('entity_collisions')}"
    if tool == "search_records":
        return f"hits={[h['doc_id'] for h in res.get('hits', [])]}"
    if tool == "read_record":
        return f"{res.get('doc_id')}: {res.get('title')}"
    if tool == "scan_thermal":
        return f"{res.get('temperature')}°{res.get('unit')} fresh={res.get('fresh')}"
    if tool == "sample_gas":
        return f"{res.get('gas_ppm')}ppm fresh={res.get('fresh')}"
    if tool == "scan_acoustic":
        return f"{res.get('peak_db')}dB {res.get('dominant_band_khz')} (SNR {res.get('signal_to_noise_db')}dB)"
    if tool == "inspect_visual":
        return f"lux={res.get('lux')} objs={[o['label'] for o in res.get('objects', [])]}"
    if tool == "scan_lidar":
        return f"obs={len(res.get('obstacles', []))} fix={len(res.get('fixtures', []))} mov={len(res.get('moving_entities', []))} warn={len(res.get('warnings', []))}"
    if tool == "operate_mechanism":
        return f"{res.get('entity_id')} -> {res.get('new_state', res.get('setting', res.get('displacement_m')))}"
    if tool == "log_inspection_finding":
        return f"proof_valid={res.get('physical_proof_valid')} ({res.get('proof_detail')})"
    if tool == "run_diagnostics":
        faults = {k: v["fault_code"] for k, v in res.get("subsystems", {}).items() if v.get("fault_code")}
        return f"faults={faults or 'none'}"
    if tool == "recover_subsystem":
        return str(res.get("status"))
    if tool == "query_comms":
        return str(res.get("reply", ""))[:95]
    return str(res)[:100]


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
    parser.add_argument("--tier", type=int, choices=(1, 2, 3), default=2, help="Difficulty tier.")
    parser.add_argument("--max-steps", type=int, default=55, help="Max environment steps.")
    parser.add_argument("--explicit-cache", action="store_true", help="Attempt explicit Gemini cached_content creation.")
    parser.add_argument("--watch", action="store_true", help="Open live 3D MuJoCo viewer while the LLM runs.")
    parser.add_argument("--speed", type=float, default=1.5, help="Viewer physics playback speed when --watch is set.")
    parser.add_argument("--log-dir", default="logs", help="Directory for structured JSONL logs.")
    parser.add_argument("--log-level", default="WARNING", help="Python logging level.")
    args = parser.parse_args()

    configure_logging(args.log_level)
    cfg = EnvConfig.for_tier(args.tier, task_family=args.task, max_steps=args.max_steps)
    env = FieldAuditEnv(config=cfg)
    obs, _ = env.reset(seed=args.seed)
    assert env.world is not None

    agent = LLMAgent(provider=args.provider, model=args.model, explicit_cache=args.explicit_cache)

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
            f"Task: [bold green]{env.world.task_family}[/bold green] | Tier {args.tier} | Seed {args.seed} | Max steps {cfg.max_steps}\n"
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
        min_x, max_x, min_y, max_y = env.world.bounds
        cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
        span = max(max_x - min_x, max_y - min_y)
        viewer.cam.lookat[:] = [cx, cy, 0.2]
        viewer.cam.distance = max(13.0, span * 1.25)
        viewer.cam.azimuth = 90.0
        viewer.cam.elevation = -56.0
        dt_ctrl = (env.config.physics_timestep * env.config.nstep) / max(args.speed, 0.1)
        update_scene_overlays(viewer.user_scn, env, hud)
        viewer.set_texts(build_hud_texts(env, obs, hud))
        viewer.sync()

        def _on_phys(_m: Any, _d: Any) -> None:
            t0 = time.perf_counter()
            if viewer is not None and viewer.is_running():
                if env.controller is not None:
                    p = env.controller.get_pose()
                    hud.record_robot_pos(p.x, p.y)
                with viewer.lock():
                    update_scene_overlays(viewer.user_scn, env, hud)
                viewer.sync()
            rem = dt_ctrl - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)

        env.set_step_callback(_on_phys)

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
                    "tier": args.tier,
                    "task_family": env.world.task_family,
                    "config": cfg.model_dump(),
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
                console.print(
                    f"[bold]Step {obs.step:02d}/{obs.max_steps}[/bold] "
                    f"[dim]{tele.latency_ms:5.0f}ms[/dim] | "
                    f"tok={tele.prompt_tokens:,} ([green]cache {tele.cache_hit_rate * 100:4.1f}%[/green]) | "
                    f"[cyan]${tele.cum_cost_usd:.5f}[/cyan] | "
                    f"Batt {obs.battery:5.1f}% @ {obs.pose.room_id} | "
                    f"{ok_badge} [magenta]{tool_name}[/magenta] -> {_short_result(tool_name, obs.last_tool_ok, obs.last_tool_result)}"
                )
                if tele.thought:
                    console.print(f"  [dim italic]thought: {tele.thought[:180]}[/dim italic]")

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
