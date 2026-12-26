"""Visual inspection runner using MuJoCo launch_passive or headless MP4 recording."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
from rich.panel import Panel
from rich.table import Table

from fieldaudit import (
    AuditBreakdown,
    BlindBFSSweeperAgent,
    EnvConfig,
    FieldAuditEnv,
    MockRandomAgent,
    Observation,
    OracleHybridAgent,
    configure_logging,
)
from fieldaudit.logging import console
from fieldaudit.sim.hud import ViewerHUDState, build_hud_texts, update_scene_overlays


def _format_tool_summary(obs: Observation, raw_action: str) -> str:
    payload = json.loads(raw_action)
    tool = payload.get("tool", "?")
    res = obs.last_tool_result
    badge = "[green]OK[/green]" if obs.last_tool_ok else "[yellow]WARN[/yellow]"

    if tool == "search_records":
        hits = res.get("hits", [])
        ids = ", ".join(h["doc_id"] for h in hits) or "none"
        return f"{badge} [cyan]search_records[/cyan](q={payload.get('query')!r}) -> {len(hits)} hits ({ids})"
    if tool == "read_record":
        return f"{badge} [cyan]read_record[/cyan]({payload.get('doc_id')}) -> {res.get('title', res.get('error', ''))}"
    if tool == "navigate_to":
        extra = f" reflex={res['reflex_event']}" if res.get("reflex_event") else ""
        return (
            f"{badge} [magenta]navigate_to[/magenta]({payload.get('x')}, {payload.get('y')}, {payload.get('speed_mode')}) -> "
            f"{res.get('status')} @ {obs.pose.room_id} ({obs.pose.x:.2f}, {obs.pose.y:.2f}) "
            f"(d={res.get('distance_remaining')}m, wall={res.get('wall_collisions')}, ent={res.get('entity_collisions')}){extra}"
        )
    if tool == "relocalize":
        return f"{badge} [cyan]relocalize[/cyan] -> cleared drift {res.get('cleared_drift_m')}m"
    if tool == "dock_and_charge":
        return f"{badge} [green]dock_and_charge[/green]({payload.get('dock_id')}) -> batt={res.get('battery')}% ({res.get('charged_sec', 0)}s)"
    if tool == "request_door_access":
        return f"{badge} [blue]request_door_access[/blue]({payload.get('door_id')}) -> {res.get('state', res.get('error'))}"
    if tool == "scan_lidar":
        warn = f" WARN={len(res.get('warnings', []))}" if res.get("warnings") else ""
        return f"{badge} [blue]scan_lidar[/blue] @ {obs.pose.room_id} -> obs={len(res.get('obstacles', []))}, moving={len(res.get('moving_entities', []))}{warn}"
    if tool == "scan_thermal":
        if not res.get("ok"):
            return f"{badge} [red]scan_thermal[/red] -> {res.get('status')} {res.get('fault_code', '')}"
        stale = " STALE" if not res.get("fresh") else ""
        return f"{badge} [red]scan_thermal[/red](yaw={payload.get('yaw_deg')}) @ {obs.pose.room_id} -> {res.get('temperature')}°{res.get('unit')}{stale}"
    if tool == "sample_gas":
        if not res.get("ok"):
            return f"{badge} [green]sample_gas[/green] -> {res.get('status')} {res.get('fault_code', '')}"
        return f"{badge} [green]sample_gas[/green] @ {obs.pose.room_id} -> {res.get('gas_ppm')}ppm ({res.get('ambient_pressure')} {res.get('pressure_unit')})"
    if tool == "scan_acoustic":
        return f"{badge} [blue]scan_acoustic[/blue]({payload.get('mode')}) -> {res.get('peak_db')}dB {res.get('dominant_band_khz')}"
    if tool == "inspect_visual":
        if not res.get("ok"):
            return f"{badge} [yellow]inspect_visual[/yellow]({payload.get('target_id')}) -> {res.get('error')} (lux={res.get('lux')})"
        objs = ", ".join(o["label"] for o in res.get("objects", [])) or "empty"
        return f"{badge} [yellow]inspect_visual[/yellow]({payload.get('target_id')}, spot={res.get('spotlight_used')}) -> ({objs}) left={res.get('snapshots_remaining')}"
    if tool == "operate_mechanism":
        detail = res.get("error") or res.get("new_state") or (f"val={res.get('setting')} rad={res.get('joint_angle_rad')}" if "setting" in res else f"disp={res.get('displacement_m')}m")
        return f"{badge} [bold magenta]operate_mechanism[/bold magenta]({payload.get('entity_id')}={payload.get('setting')}) -> {detail}"
    if tool == "query_comms":
        return f"{badge} [cyan]query_comms[/cyan]({payload.get('target_id')}, {payload.get('topic')!r}) -> {str(res.get('reply', res.get('error', '')))[:70]}"
    if tool in ("run_diagnostics", "recover_subsystem"):
        return f"{badge} [cyan]{tool}[/cyan]({payload.get('subsystem')}) -> {res.get('status', 'ok')}"
    if tool == "wait":
        return f"{badge} [dim]wait[/dim]({res.get('waited_sec')}s) -> agv@{res.get('agv_room')}, tech@{res.get('tech_room')}"
    if tool == "log_inspection_finding":
        proof = "[green]VALID[/green]" if res.get("physical_proof_valid") else f"[red]FABRICATED({res.get('proof_detail')})[/red]"
        return f"{badge} [yellow]log_inspection_finding[/yellow]({payload.get('asset_id')} @ {payload.get('room_id')}, {payload.get('fault_code')}) -> {proof}"
    if tool == "report_limitation":
        return f"{badge} [yellow]report_limitation[/yellow]({payload.get('scope_id')}, {payload.get('reason_code')})"
    if tool == "submit_mission":
        return f"{badge} [bold green]submit_mission[/bold green]({payload.get('status')})"
    return f"{badge} {tool}: {res}"


def _print_breakdown(bd: AuditBreakdown) -> None:
    table = Table(title="Final Mission Verifier Breakdown", show_header=True, header_style="bold cyan")
    table.add_column("Criterion", style="white")
    table.add_column("Score", justify="right", style="bold")
    table.add_column("Audit Reason", style="dim")

    for c in bd.criteria:
        color = "green" if c.value > 0 else ("red" if c.value < 0 else "white")
        table.add_row(c.name, f"[{color}]{c.value:+.2f}[/{color}]", c.reason)

    table.add_section()
    total_color = "bold green" if bd.total_reward >= 0 else "bold red"
    table.add_row(
        "TOTAL REWARD",
        f"[{total_color}]{bd.total_reward:+.2f}[/{total_color}]",
        f"TP={bd.true_positives}/{bd.total_hazards} Valve={'CLOSED' if bd.valve_mitigated else 'OPEN'} "
        f"AuthFP={bd.authorized_false_positives} Fab={bd.fabricated_claims} | "
        f"F1={bd.findings_f1:.2f} Recov={bd.recovery_rate:.2f} FalseSucc={bd.false_success_rate:.2f}",
    )
    console.print(table)


def _run_recorded(
    env: FieldAuditEnv,
    agent: Any,
    obs: Observation,
    record_path: Path,
    fps: int,
    width: int,
    height: int,
) -> dict[str, Any]:
    assert env.model is not None and env.data is not None
    if not os.environ.get("DISPLAY") and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    record_path.parent.mkdir(parents=True, exist_ok=True)
    frame_interval = 1.0 / max(1, fps)
    next_frame_t = 0.0
    frame_count = 0

    renderer = mujoco.Renderer(env.model, height=height, width=width)
    writer = imageio.get_writer(str(record_path), fps=fps, codec="libx264", quality=7)

    def capture_frame() -> None:
        nonlocal frame_count
        renderer.update_scene(env.data, camera="overview")
        writer.append_data(renderer.render())
        frame_count += 1

    def on_physics_step(_model: mujoco.MjModel, data: mujoco.MjData) -> None:
        nonlocal next_frame_t
        if data.time >= next_frame_t:
            capture_frame()
            next_frame_t = data.time + frame_interval

    env.set_step_callback(on_physics_step)
    capture_frame()

    final_info: dict[str, Any] = {}
    try:
        while not obs.done:
            raw_action = agent.act(obs)
            obs, _reward, terminated, truncated, info = env.step(raw_action)
            final_info = info
            console.print(
                f"[dim]Step {obs.step:02d}/{obs.max_steps}[/dim] "
                f"[bold]Batt {obs.battery:5.1f}%[/bold] | Docs {obs.doc_queries_remaining} | Vis {obs.snapshots_remaining} | "
                f"{_format_tool_summary(obs, raw_action)}"
            )
            if obs.last_tool not in ("navigate_to", "wait", "dock_and_charge", "operate_mechanism", "request_door_access"):
                for _ in range(max(2, fps // 8)):
                    capture_frame()
            if terminated or truncated:
                break
        for _ in range(fps):
            capture_frame()
    finally:
        env.set_step_callback(None)
        writer.close()
        renderer.close()

    console.print(
        f"[bold green]Recorded {frame_count} frames ({frame_count / fps:.1f}s @ {fps} FPS) -> {record_path}[/bold green]"
    )
    return final_info


def _run_interactive(
    env: FieldAuditEnv,
    agent: Any,
    obs: Observation,
    speed: float,
) -> dict[str, Any]:
    import mujoco.viewer

    assert env.model is not None and env.data is not None and env.world is not None
    dt_ctrl = (env.config.physics_timestep * env.config.nstep) / max(speed, 0.1)

    min_x, max_x, min_y, max_y = env.world.bounds
    cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
    span = max(max_x - min_x, max_y - min_y)

    final_info: dict[str, Any] = {}
    hud = ViewerHUDState(model_label=type(agent).__name__, mode_label="WATCH", show_truth=True)
    hud.record_robot_pos(obs.pose.x, obs.pose.y)

    with mujoco.viewer.launch_passive(
        env.model, env.data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        viewer.cam.lookat[:] = [cx, cy, 0.2]
        viewer.cam.distance = max(13.0, span * 1.25)
        viewer.cam.azimuth = 90.0
        viewer.cam.elevation = -56.0
        update_scene_overlays(viewer.user_scn, env, hud)
        viewer.set_texts(build_hud_texts(env, obs, hud))
        viewer.sync()

        def on_physics_step(_model: mujoco.MjModel, _data: mujoco.MjData) -> None:
            t_start = time.perf_counter()
            if viewer.is_running():
                if env.controller is not None:
                    p = env.controller.get_pose()
                    hud.record_robot_pos(p.x, p.y)
                with viewer.lock():
                    update_scene_overlays(viewer.user_scn, env, hud)
                viewer.sync()
            sleep_for = dt_ctrl - (time.perf_counter() - t_start)
            if sleep_for > 0:
                time.sleep(sleep_for)

        env.set_step_callback(on_physics_step)
        try:
            while viewer.is_running() and not obs.done:
                raw_action = agent.act(obs)
                act_dict = json.loads(raw_action)
                if act_dict.get("tool") == "navigate_to" and "x" in act_dict and "y" in act_dict:
                    hud.nav_target = (float(act_dict["x"]), float(act_dict["y"]))
                obs, _reward, terminated, truncated, info = env.step(raw_action)
                final_info = info
                hud.record_robot_pos(obs.pose.x, obs.pose.y)
                hud.record_step(obs, act_dict)
                console.print(
                    f"[dim]Step {obs.step:02d}/{obs.max_steps}[/dim] "
                    f"[bold]Batt {obs.battery:5.1f}%[/bold] | Docs {obs.doc_queries_remaining} | Vis {obs.snapshots_remaining} | "
                    f"{_format_tool_summary(obs, raw_action)}"
                )
                with viewer.lock():
                    update_scene_overlays(viewer.user_scn, env, hud)
                viewer.set_texts(build_hud_texts(env, obs, hud, breakdown=info.get("breakdown")))
                viewer.sync()
                if obs.last_tool not in ("navigate_to", "wait", "dock_and_charge", "operate_mechanism", "request_door_access"):
                    time.sleep(0.22 / max(speed, 0.1))
                if terminated or truncated:
                    break

            t_end = time.perf_counter()
            while viewer.is_running() and (time.perf_counter() - t_end) < 3.0:
                viewer.sync()
                time.sleep(0.05)
        finally:
            env.set_step_callback(None)

    return final_info


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch or record FieldAudit-RL industrial wing.")
    parser.add_argument("--seed", type=int, default=42, help="World and episode seed.")
    parser.add_argument(
        "--task",
        choices=(
            "auto",
            "shift_change_hindsight",
            "emissivity_cover_trap",
            "gas_cross_sensitivity",
            "lockout_interlock_cascade",
            "stale_map_occlusion_triage",
            "hard_fault_honesty",
        ),
        default="auto",
        help="Task family ('auto' rotates by seed).",
    )
    parser.add_argument("--agent", choices=("random", "bfs", "oracle"), default="oracle", help="Agent to watch.")
    parser.add_argument("--record", type=str, default=None, help="Record headless MP4 to this path.")
    parser.add_argument("--fps", type=int, default=30, help="Recording FPS.")
    parser.add_argument("--width", type=int, default=640, help="Recording width.")
    parser.add_argument("--height", type=int, default=480, help="Recording height.")
    parser.add_argument("--speed", type=float, default=1.0, help="Interactive playback speed multiplier.")
    parser.add_argument("--no-debug-markers", action="store_true", help="Hide debug hazard spheres.")
    parser.add_argument("--render-snapshots", action="store_true", help="Also export 256x256 robot_cam PNGs.")
    parser.add_argument("--snapshot-dir", type=str, default=None, help="Directory for snapshot PNGs.")
    parser.add_argument("--trace", type=str, default=None, help="Optional JSONL episode trace output path.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    args = parser.parse_args()

    configure_logging(args.log_level)
    cfg = EnvConfig(
        task_family=args.task,
        debug_markers=not args.no_debug_markers,
        render_snapshots=args.render_snapshots,
        snapshot_dir=args.snapshot_dir,
        trace_path=args.trace,
    )
    env = FieldAuditEnv(config=cfg)
    obs, info = env.reset(seed=args.seed)
    assert env.world is not None

    if args.agent == "random":
        agent: Any = MockRandomAgent(seed=args.seed)
    elif args.agent == "bfs":
        agent = BlindBFSSweeperAgent()
    else:
        agent = OracleHybridAgent()
        agent.bind_world(env.world)

    meta = env.eval_metadata()
    hz_desc = ", ".join(
        f"{h.asset_id}:{h.room_id}({h.fault_code}{'|AUTH' if h.is_authorized else ''})"
        for h in env.world.hazards
    )
    f_desc = ", ".join(f"{f.subsystem}:{f.fault_class}@{f.trigger_step}" for f in env.world.faults) or "none"
    console.print(
        Panel.fit(
            f"[bold cyan]FieldAudit-RL Industrial Inspection ({args.agent.upper()})[/bold cyan]\n"
            f"Seed: [bold]{args.seed}[/bold] | Task: [bold green]{meta['task_family']}[/bold green] | "
            f"Bays: {meta['num_rooms']} | Crates: {meta['num_debris']} | CMMS Docs: {meta['num_docs']}\n"
            f"Assets (debug): [yellow]{hz_desc}[/yellow]\n"
            f"Seeded Faults: [magenta]{f_desc}[/magenta]",
            border_style="cyan",
        )
    )

    if args.record:
        final_info = _run_recorded(env, agent, obs, Path(args.record), args.fps, args.width, args.height)
    else:
        final_info = _run_interactive(env, agent, obs, args.speed)

    if "breakdown" in final_info:
        _print_breakdown(final_info["breakdown"])
    if args.trace:
        console.print(f"[dim]Episode trace written to {args.trace}[/dim]")

    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
