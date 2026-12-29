"""Minimal MuJoCo visual runner for FieldAudit-RL mock/oracle agents."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import mujoco

from fieldaudit import (
    BlindBFSSweeperAgent,
    EnvConfig,
    FieldAuditEnv,
    MockRandomAgent,
    Observation,
    OracleHybridAgent,
)
from fieldaudit.schemas import COMPLEX_LAYOUT_STYLES, TASK_FAMILIES
from fieldaudit.sim.hud import (
    ViewerHUDState,
    build_hud_texts,
    init_viewer_camera,
    make_viewer_step_callback,
    update_scene_overlays,
)
from fieldaudit.tool_contracts import format_tool_result_brief


def _step_line(obs: Observation, raw_action: str) -> str:
    tool = str(json.loads(raw_action).get("tool", "?"))
    tag = "OK" if obs.last_tool_ok else "WARN"
    brief = format_tool_result_brief(tool, obs.last_tool_ok, obs.last_tool_result, max_len=100)
    return f"step {obs.step:02d}/{obs.max_steps} | batt={obs.battery:5.1f}% | {obs.pose.room_id} | {tag} {tool} -> {brief}"


def _run_recorded(env: FieldAuditEnv, agent: Any, obs: Observation, out: Path, fps: int) -> dict[str, Any]:
    import imageio.v2 as imageio

    assert env.model is not None and env.data is not None
    if not os.environ.get("DISPLAY") and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"
    out.parent.mkdir(parents=True, exist_ok=True)
    dt, next_t, frames = 1.0 / max(1, fps), 0.0, 0
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=7)

    def grab() -> None:
        nonlocal frames
        renderer.update_scene(env.data, camera="overview")
        writer.append_data(renderer.render())
        frames += 1

    def on_phys(_m: mujoco.MjModel, data: mujoco.MjData) -> None:
        nonlocal next_t
        if data.time >= next_t:
            grab()
            next_t = data.time + dt

    env.set_step_callback(on_phys)
    grab()
    info: dict[str, Any] = {}
    try:
        while not obs.done:
            raw = agent.act(obs)
            obs, _, term, trunc, info = env.step(raw)
            print(_step_line(obs, raw))
            if term or trunc:
                break
        for _ in range(fps):
            grab()
    finally:
        env.set_step_callback(None)
        writer.close()
        renderer.close()
    print(f"recorded {frames} frames -> {out}")
    return info


def _run_interactive(env: FieldAuditEnv, agent: Any, obs: Observation, speed: float) -> dict[str, Any]:
    import mujoco.viewer

    assert env.model is not None and env.data is not None
    dt_ctrl = (env.config.physics_timestep * env.config.nstep) / max(speed, 0.1)
    hud = ViewerHUDState(model_label=type(agent).__name__, mode_label="WATCH", show_truth=True)
    hud.record_robot_pos(obs.pose.x, obs.pose.y)
    info: dict[str, Any] = {}

    with mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False) as viewer:
        init_viewer_camera(viewer, env, obs, hud)
        env.set_step_callback(make_viewer_step_callback(viewer, env, hud, dt_ctrl))
        try:
            while viewer.is_running() and not obs.done:
                raw = agent.act(obs)
                act = json.loads(raw)
                obs, _, term, trunc, info = env.step(raw)
                hud.record_robot_pos(obs.pose.x, obs.pose.y)
                hud.record_step(obs, act)
                print(_step_line(obs, raw))
                with viewer.lock():
                    update_scene_overlays(viewer.user_scn, env, hud)
                viewer.set_texts(build_hud_texts(env, obs, hud, breakdown=info.get("breakdown")))
                viewer.sync()
                if term or trunc:
                    break
        finally:
            env.set_step_callback(None)
    return info


def main() -> int:
    p = argparse.ArgumentParser(description="Minimal FieldAudit-RL MuJoCo watcher.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--task", choices=("auto", *TASK_FAMILIES), default="auto")
    p.add_argument("--layout", choices=("grid", "random", *COMPLEX_LAYOUT_STYLES), default="random")
    p.add_argument("--size", type=int, default=10)
    p.add_argument("--battery", type=float, default=120.0)
    p.add_argument("--agent", choices=("random", "bfs", "oracle"), default="oracle")
    p.add_argument("--record", type=str, default=None)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--speed", type=float, default=1.0)
    args = p.parse_args()

    cfg = EnvConfig(
        task_family=args.task,
        layout_style=args.layout,
        facility_size=args.size,
        battery=args.battery,
        debug_markers=True,
    )
    env = FieldAuditEnv(config=cfg)
    obs, _ = env.reset(seed=args.seed)
    assert env.world is not None

    if args.agent == "random":
        agent: Any = MockRandomAgent(seed=args.seed)
    elif args.agent == "bfs":
        agent = BlindBFSSweeperAgent()
    else:
        agent = OracleHybridAgent()
        agent.bind_world(env.world)

    print(f"seed={args.seed} task={env.world.task_family} layout={env.world.layout_style} rooms={len(env.world.rooms)} agent={args.agent}")
    info = _run_recorded(env, agent, obs, Path(args.record), args.fps) if args.record else _run_interactive(env, agent, obs, args.speed)

    bd = info.get("breakdown")
    if bd is not None:
        for c in bd.criteria:
            print(f"  {c.name:28s} {c.value:+.2f}  {c.reason}")
        print(f"TOTAL: {bd.total_reward:+.2f} exact_pass={bd.exact_pass} tp={bd.true_positives}/{bd.total_hazards} mitigated={bd.valve_mitigated}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
