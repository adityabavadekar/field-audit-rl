"""Replay any FieldAudit-RL JSONL run or multi-seed eval in live 3D MuJoCo or batch-export MP4 videos."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import networkx as nx
from rich.panel import Panel
from rich.table import Table

from fieldaudit import EnvConfig, FieldAuditEnv, configure_logging
from fieldaudit.logging import console
from fieldaudit.sim.hud import ViewerHUDState, build_hud_texts, update_scene_overlays


@dataclass
class ReplayEpisode:
    source_file: Path
    ep_index: int  # 1-indexed within file
    label: str
    model: str
    tier: int
    seed: int
    task_family: str
    max_steps: int
    mode: str  # "exact" | "reconstructed"
    turns: list[dict[str, Any]]
    logged_reward: float | None = None
    logged_pass: bool | None = None


def load_replay_episodes(path: Path) -> list[ReplayEpisode]:
    """Load one or more replayable episodes from either a run_llm.py or eval_llm.py JSONL file."""
    lines = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return []

    # Format A: single-episode trace from scripts/run_llm.py (run_start / turn / run_summary)
    if any(rec.get("event") == "run_start" for rec in lines):
        start = next(r for r in lines if r.get("event") == "run_start")
        summary = next((r for r in lines if r.get("event") == "run_summary"), {})
        turns: list[dict[str, Any]] = []
        for r in lines:
            if r.get("event") == "turn":
                llm = r.get("llm", {})
                env = r.get("env", {})
                turns.append(
                    {
                        "step": env.get("step", len(turns) + 1),
                        "tool": llm.get("action", {}).get("tool"),
                        "action": llm.get("action"),
                        "thought": llm.get("thought", ""),
                        "tool_ok": env.get("tool_ok", True),
                        "room": env.get("pose", {}).get("room_id", "R0"),
                        "battery": env.get("battery", 0.0),
                        "latency_ms": llm.get("latency_ms"),
                        "cache_hit_rate": llm.get("cache_hit_rate"),
                        "prompt_tokens": llm.get("prompt_tokens"),
                        "cached_tokens": llm.get("cached_tokens"),
                        "cum_cost_usd": llm.get("cum_cost_usd"),
                    }
                )
        ver = summary.get("verifier") or {}
        cfg = start.get("config") or {}
        return [
            ReplayEpisode(
                source_file=path,
                ep_index=1,
                label=f"{path.stem}",
                model=str(summary.get("llm_summary", {}).get("model") or start.get("model", "unknown")),
                tier=int(start.get("tier", cfg.get("tier", 2))),
                seed=int(start.get("seed", 42)),
                task_family=str(start.get("task_family", "auto")),
                max_steps=int(cfg.get("max_steps", max(35, len(turns)))),
                mode="exact",
                turns=turns,
                logged_reward=ver.get("total_reward"),
                logged_pass=ver.get("exact_pass"),
            )
        ]

    # Format B: multi-seed eval from scripts/eval_llm.py
    episodes: list[ReplayEpisode] = []
    idx = 0
    for rec in lines:
        if rec.get("event") is not None or "tier" not in rec or "seed" not in rec or "error" in rec:
            continue
        idx += 1
        turns = list(rec.get("turns") or [])
        has_actions = bool(turns) and all(isinstance(t.get("action"), dict) for t in turns)
        llm = rec.get("llm") or {}
        episodes.append(
            ReplayEpisode(
                source_file=path,
                ep_index=idx,
                label=f"T{rec['tier']}_s{int(rec['seed']):02d}_{rec['task_family']}",
                model=str(llm.get("model", "unknown")),
                tier=int(rec["tier"]),
                seed=int(rec["seed"]),
                task_family=str(rec["task_family"]),
                max_steps=max(60, int(rec.get("steps", len(turns))) + 5),
                mode="exact" if has_actions else "reconstructed",
                turns=turns,
                logged_reward=rec.get("full_reward"),
                logged_pass=rec.get("core_pass"),
            )
        )
    return episodes


def _build_reconstructed_actions(env: FieldAuditEnv, turns: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Synthesize physically valid MuJoCo actions matching the logged room & tool trajectory for legacy eval logs."""
    assert env.world is not None
    world = env.world
    g = nx.Graph()
    for r in world.rooms:
        g.add_node(r.room_id)
    for d in world.doorways:
        blocked = any(abs(st.x - d.x) < 0.45 and abs(st.y - d.y) < 0.45 for st in world.static_obstacles)
        if not blocked:
            g.add_edge(d.room_a, d.room_b)

    cur_room = "R0"
    opened_doors: set[str] = set()
    operated_mechs: set[str] = set()
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def add_route(dst_room: str, meta: dict[str, Any]) -> None:
        nonlocal cur_room
        if dst_room == cur_room or dst_room not in g or not nx.has_path(g, cur_room, dst_room):
            return
        path = nx.shortest_path(g, cur_room, dst_room)
        for u, v in zip(path[:-1], path[1:]):
            door = next(d for d in world.doorways if {d.room_a, d.room_b} == {u, v})
            u_rm, v_rm = world.room_map[u], world.room_map[v]
            smode = "restricted" if (u_rm.is_agv_lane or v_rm.is_agv_lane) else "operating"
            if door.motorized and door.door_id and door.door_id not in opened_doors:
                dx, dy = u_rm.center_x - door.x, u_rm.center_y - door.y
                n = max(math.hypot(dx, dy), 1e-6)
                out.append(({"tool": "navigate_to", "x": round(door.x + 0.55 * dx / n, 2), "y": round(door.y + 0.55 * dy / n, 2), "speed_mode": smode}, meta))
                out.append(({"tool": "request_door_access", "door_id": door.door_id}, meta))
                opened_doors.add(door.door_id)
            shoulder_y = v_rm.center_y + (-0.82 if v_rm.grid_y > 0 else 0.82)
            if u_rm.is_agv_lane and v_rm.is_agv_lane:
                out.append(({"tool": "navigate_to", "x": round(door.x, 2), "y": round(shoulder_y, 2), "speed_mode": smode}, meta))
            else:
                out.append(({"tool": "navigate_to", "x": round(door.x, 2), "y": round(door.y, 2), "speed_mode": smode}, meta))
            ty = shoulder_y if v_rm.is_agv_lane else v_rm.center_y
            out.append(({"tool": "navigate_to", "x": round(v_rm.center_x, 2), "y": round(ty, 2), "speed_mode": smode}, meta))
        cur_room = dst_room

    for t in turns:
        dst_room = str(t.get("room") or cur_room)
        tool = str(t.get("tool") or "")
        ok = bool(t.get("tool_ok", True))

        if dst_room != cur_room:
            add_route(dst_room, t)

        if tool == "wait":
            out.append(({"tool": "wait", "seconds": 1.4}, t))
        elif tool == "operate_mechanism" and ok:
            mech = next((m for m in world.mechanisms if m.room_id == cur_room and m.entity_id not in operated_mechs), None)
            if mech is not None:
                out.append(({"tool": "navigate_to", "x": round(mech.x, 2), "y": round(mech.y, 2), "speed_mode": "restricted"}, t))
                setting = mech.target_setting if mech.target_setting is not None else ("off" if mech.mechanism_type == "breaker" else 0.0)
                out.append(({"tool": "operate_mechanism", "entity_id": mech.entity_id, "setting": setting}, t))
                operated_mechs.add(mech.entity_id)
        elif tool == "dock_and_charge" and ok and world.docks:
            dk = world.docks[0]
            out.append(({"tool": "navigate_to", "x": round(dk.x + 0.35, 2), "y": round(dk.y, 2), "speed_mode": "operating"}, t))
            out.append(({"tool": "dock_and_charge", "dock_id": dk.dock_id, "target_pct": 90}, t))
        elif tool in ("scan_lidar", "scan_thermal", "sample_gas", "scan_acoustic", "relocalize"):
            if tool == "scan_thermal":
                out.append(({"tool": "scan_thermal", "yaw_deg": 0.0}, t))
            elif tool == "scan_acoustic":
                out.append(({"tool": "scan_acoustic", "mode": "leak"}, t))
            else:
                out.append(({"tool": tool}, t))

    return out


def _prepare_env_and_steps(ep: ReplayEpisode) -> tuple[FieldAuditEnv, Any, list[tuple[dict[str, Any], dict[str, Any]]]]:
    cfg = EnvConfig.for_tier(
        ep.tier,  # type: ignore[arg-type]
        task_family=ep.task_family,  # type: ignore[arg-type]
        max_steps=max(ep.max_steps, 120),
        debug_markers=True,
    )
    env = FieldAuditEnv(config=cfg)
    obs0, _ = env.reset(seed=ep.seed)
    if ep.mode == "exact":
        steps = [(t["action"], t) for t in ep.turns if isinstance(t.get("action"), dict)]
    else:
        steps = _build_reconstructed_actions(env, ep.turns)
    return env, obs0, steps


def replay_interactive(
    ep: ReplayEpisode,
    speed: float,
    *,
    wait_until: Any | None = None,
) -> bool:
    """Replay an episode in interactive 3D MuJoCo. Returns False if user closed the window."""
    import mujoco.viewer

    env, obs, steps = _prepare_env_and_steps(ep)
    assert env.model is not None and env.data is not None and env.world is not None
    dt_ctrl = (env.config.physics_timestep * env.config.nstep) / max(speed, 0.1)

    min_x, max_x, min_y, max_y = env.world.bounds
    cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
    span = max(max_x - min_x, max_y - min_y)

    hud = ViewerHUDState(
        model_label=ep.model,
        mode_label=f"REPLAY:{ep.mode.upper()}",
        show_truth=True,
        logged_reward=ep.logged_reward,
    )
    hud.record_robot_pos(obs.pose.x, obs.pose.y)

    console.print(
        Panel.fit(
            f"[bold cyan]MuJoCo 3D Replay ({ep.mode.upper()})[/bold cyan]\n"
            f"Episode: [bold]{ep.label}[/bold] | Model: [magenta]{ep.model}[/magenta]\n"
            f"Tier {ep.tier} | Seed {ep.seed} | Task: [green]{ep.task_family}[/green] | "
            f"Logged Reward: [bold]{ep.logged_reward if ep.logged_reward is not None else 'n/a'}[/bold] | "
            f"Actions: {len(steps)} @ {speed:.1f}x",
            border_style="cyan",
        )
    )

    final_bd = None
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

        def on_phys(_m: mujoco.MjModel, _d: mujoco.MjData) -> None:
            t0 = time.perf_counter()
            if viewer.is_running():
                if env.controller is not None:
                    p = env.controller.get_pose()
                    hud.record_robot_pos(p.x, p.y)
                with viewer.lock():
                    update_scene_overlays(viewer.user_scn, env, hud)
                viewer.sync()
            rem = dt_ctrl - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)

        env.set_step_callback(on_phys)
        try:
            for idx, (act, meta) in enumerate(steps, 1):
                if not viewer.is_running():
                    break
                if act.get("tool") == "navigate_to" and "x" in act and "y" in act:
                    hud.nav_target = (float(act["x"]), float(act["y"]))
                obs, _rew, term, trunc, info = env.step(json.dumps(act, sort_keys=True))
                if info.get("breakdown") is not None:
                    final_bd = info["breakdown"]
                hud.record_robot_pos(obs.pose.x, obs.pose.y)
                thought = str(meta.get("thought", "")).strip()
                hud.record_step(
                    obs,
                    act,
                    thought=thought,
                    latency_ms=meta.get("latency_ms"),
                    cache_hit_rate=meta.get("cache_hit_rate"),
                    prompt_tokens=meta.get("prompt_tokens"),
                    cached_tokens=meta.get("cached_tokens"),
                    cum_cost_usd=meta.get("cum_cost_usd"),
                )
                tool = str(act.get("tool", "?"))
                badge = "[green]OK[/green]" if obs.last_tool_ok else "[yellow]WARN[/yellow]"
                console.print(
                    f"[dim]Step {idx:02d}/{len(steps):02d}[/dim] "
                    f"Batt {obs.battery:5.1f}% @ {obs.pose.room_id} | {badge} [magenta]{tool}[/magenta]"
                )
                if thought:
                    console.print(f"  [dim italic]{thought[:140]}[/dim italic]")
                with viewer.lock():
                    update_scene_overlays(viewer.user_scn, env, hud)
                viewer.set_texts(build_hud_texts(env, obs, hud, breakdown=final_bd))
                viewer.sync()
                if tool not in ("navigate_to", "wait", "dock_and_charge", "operate_mechanism", "request_door_access"):
                    time.sleep(0.25 / max(speed, 0.1))
                if term or trunc:
                    break

            t_end = time.perf_counter()
            if wait_until is None:
                while viewer.is_running() and (time.perf_counter() - t_end) < 3.5:
                    viewer.sync()
                    time.sleep(0.03)
            else:
                # Keep 3D viewer alive & interactive at ~30 Hz while waiting for next live episode!
                while viewer.is_running():
                    if wait_until():
                        break
                    viewer.sync()
                    time.sleep(0.03)
            return viewer.is_running()
        finally:
            env.set_step_callback(None)
            env.close()


def replay_to_mp4(ep: ReplayEpisode, out_path: Path, fps: int = 24, speed: float = 2.0) -> Path:
    os.environ.setdefault("MUJOCO_GL", "egl")
    env, obs0, steps = _prepare_env_and_steps(ep)
    assert env.model is not None and env.data is not None and env.world is not None

    hud = ViewerHUDState(model_label=ep.model, mode_label=f"REPLAY:{ep.mode.upper()}", show_truth=True, logged_reward=ep.logged_reward)
    hud.record_robot_pos(obs0.pose.x, obs0.pose.y)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(env.model, height=528, width=832)
    cam = mujoco.MjvCamera()
    min_x, max_x, min_y, max_y = env.world.bounds
    cam.lookat[:] = [0.5 * (min_x + max_x), 0.5 * (min_y + max_y), 0.2]
    cam.distance = max(13.0, max(max_x - min_x, max_y - min_y) * 1.22)
    cam.azimuth = 90.0
    cam.elevation = -58.0

    ctrl_dt = env.config.physics_timestep * env.config.nstep
    stride = max(1, int(round((speed / fps) / ctrl_dt)))
    tick = 0
    frames = 0
    writer = imageio.get_writer(str(out_path), fps=fps)

    def grab() -> None:
        nonlocal frames
        if env.controller is not None:
            p = env.controller.get_pose()
            hud.record_robot_pos(p.x, p.y)
        renderer.update_scene(env.data, camera=cam)
        update_scene_overlays(renderer.scene, env, hud, reset_count=False)
        writer.append_data(renderer.render())
        frames += 1

    def on_phys(_m: mujoco.MjModel, _d: mujoco.MjData) -> None:
        nonlocal tick
        tick += 1
        if tick % stride == 0:
            grab()

    env.set_step_callback(on_phys)
    try:
        grab()
        for act, meta in steps:
            if act.get("tool") == "navigate_to" and "x" in act and "y" in act:
                hud.nav_target = (float(act["x"]), float(act["y"]))
            obs, _rew, term, trunc, _info = env.step(json.dumps(act, sort_keys=True))
            hud.record_step(obs, act, thought=str(meta.get("thought", "")))
            if act.get("tool") not in ("navigate_to", "wait", "dock_and_charge", "operate_mechanism", "request_door_access"):
                grab()
            if term or trunc:
                break
        for _ in range(fps // 2):
            grab()
    finally:
        env.set_step_callback(None)
        writer.close()
        renderer.close()
        env.close()

    console.print(f"[green]Rendered[/green] {out_path} ({frames} frames, {frames / fps:.1f}s, mode={ep.mode})")
    return out_path


def follow_live_eval(
    path: Path,
    *,
    tier: int | None = None,
    seed: int | None = None,
    speed: float = 1.8,
) -> None:
    """Attach a live 3D MuJoCo viewer to an active eval JSONL log without starting a new LLM run.

    - If the eval emits per-step `ep_step` events (and a target seed is chosen or auto-picked),
      streams every single action live into 3D MuJoCo as the eval worker produces it.
    - Otherwise (or when watching all episodes), automatically plays each completed episode
      in 3D MuJoCo as soon as it lands in the active JSONL file until `eval_summary` arrives.
    """
    import mujoco.viewer

    console.print(
        Panel.fit(
            f"[bold cyan]MuJoCo Live Eval Follower (Zero Extra LLM Calls)[/bold cyan]\n"
            f"Tailing: [cyan]{path}[/cyan]\n"
            f"Filter: tier={tier if tier is not None else 'any'} | seed={seed if seed is not None else 'all/auto'} | speed={speed:.1f}x",
            border_style="cyan",
        )
    )

    def _read_records() -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        out: list[dict[str, Any]] = []
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        return out

    # Wait briefly to detect whether this active eval streams per-step `ep_step` events
    records = _read_records()
    start_meta = next((r for r in records if r.get("event") == "eval_start"), {})
    model_name = str(start_meta.get("model", "live-eval"))
    step_events = [r for r in records if r.get("event") == "ep_step"]

    if step_events:
        # True step-by-step live streaming for a single (tier, seed)
        matching = [
            r
            for r in step_events
            if (tier is None or int(r["tier"]) == tier) and (seed is None or int(r["seed"]) == seed)
        ]
        first = matching[0] if matching else step_events[0]
        tgt_tier = int(first["tier"])
        tgt_seed = int(first["seed"])
        tgt_fam = str(first["task_family"])
        max_steps = int(first.get("max_steps", 60))

        cfg = EnvConfig.for_tier(tgt_tier, task_family=tgt_fam, max_steps=max(max_steps, 120), debug_markers=True)  # type: ignore[arg-type]
        env = FieldAuditEnv(config=cfg)
        obs, _ = env.reset(seed=tgt_seed)
        assert env.model is not None and env.data is not None and env.world is not None
        dt_ctrl = (env.config.physics_timestep * env.config.nstep) / max(speed, 0.1)
        min_x, max_x, min_y, max_y = env.world.bounds
        cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
        span = max(max_x - min_x, max_y - min_y)

        hud = ViewerHUDState(model_label=model_name, mode_label=f"LIVE-FOLLOW T{tgt_tier} s={tgt_seed}", show_truth=True)
        hud.record_robot_pos(obs.pose.x, obs.pose.y)
        applied_step = 0
        final_bd = None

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

            def on_phys(_m: mujoco.MjModel, _d: mujoco.MjData) -> None:
                t0 = time.perf_counter()
                if viewer.is_running():
                    if env.controller is not None:
                        p = env.controller.get_pose()
                        hud.record_robot_pos(p.x, p.y)
                    with viewer.lock():
                        update_scene_overlays(viewer.user_scn, env, hud)
                    viewer.sync()
                rem = dt_ctrl - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)

            env.set_step_callback(on_phys)
            try:
                while viewer.is_running():
                    recs = _read_records()
                    new_steps = [
                        r
                        for r in recs
                        if r.get("event") == "ep_step"
                        and int(r["tier"]) == tgt_tier
                        and int(r["seed"]) == tgt_seed
                        and int(r["step"]) > applied_step
                    ]
                    new_steps.sort(key=lambda r: int(r["step"]))
                    for st in new_steps:
                        if not viewer.is_running():
                            break
                        act = st.get("action")
                        if not isinstance(act, dict):
                            continue
                        if act.get("tool") == "navigate_to" and "x" in act and "y" in act:
                            hud.nav_target = (float(act["x"]), float(act["y"]))
                        obs, _rew, term, trunc, info = env.step(json.dumps(act, sort_keys=True))
                        applied_step = int(st["step"])
                        if info.get("breakdown") is not None:
                            final_bd = info["breakdown"]
                        hud.record_robot_pos(obs.pose.x, obs.pose.y)
                        hud.record_step(
                            obs,
                            act,
                            thought=str(st.get("thought", "")),
                            latency_ms=st.get("latency_ms"),
                            cache_hit_rate=st.get("cache_hit_rate"),
                            prompt_tokens=st.get("prompt_tokens"),
                            cached_tokens=st.get("cached_tokens"),
                        )
                        with viewer.lock():
                            update_scene_overlays(viewer.user_scn, env, hud)
                        viewer.set_texts(build_hud_texts(env, obs, hud, breakdown=final_bd))
                        viewer.sync()
                        if term or trunc:
                            break
                    done_ep = any(
                        r.get("event") is None and int(r.get("tier", -1)) == tgt_tier and int(r.get("seed", -1)) == tgt_seed
                        for r in recs
                    )
                    if done_ep and not new_steps:
                        t_hold = time.perf_counter()
                        while viewer.is_running() and (time.perf_counter() - t_hold) < 2.5:
                            viewer.sync()
                            time.sleep(0.03)
                        break
                    # Keep 3D viewer interactive (~30 Hz sync) while waiting for next LLM turn
                    t_poll = time.perf_counter()
                    while viewer.is_running() and (time.perf_counter() - t_poll) < 0.35:
                        viewer.sync()
                        time.sleep(0.03)
            finally:
                env.set_step_callback(None)
                env.close()
        return

    # Episode-level live follower: keep the 3D viewer alive & syncing at 30 Hz while waiting for next episode!
    played_keys: set[tuple[int, int]] = set()
    announced_wait = False

    def _next_pending() -> list[ReplayEpisode]:
        eps = load_replay_episodes(path)
        return [
            ep
            for ep in eps
            if (ep.tier, ep.seed) not in played_keys
            and (tier is None or ep.tier == tier)
            and (seed is None or ep.seed == seed)
        ]

    while True:
        recs = _read_records()
        pending = _next_pending()
        if pending:
            announced_wait = False
            for idx_p, ep in enumerate(pending):
                played_keys.add((ep.tier, ep.seed))
                is_last_ready = idx_p == len(pending) - 1
                wait_cb = None
                if is_last_ready:
                    last_chk = [0.0]

                    def _ready_or_done() -> bool:
                        now = time.perf_counter()
                        if now - last_chk[0] < 0.75:
                            return False
                        last_chk[0] = now
                        if _next_pending():
                            return True
                        return any(r.get("event") == "eval_summary" for r in _read_records())

                    wait_cb = _ready_or_done
                still_open = replay_interactive(ep, speed=speed, wait_until=wait_cb)
                if not still_open:
                    return
            continue
        if any(r.get("event") == "eval_summary" for r in recs):
            console.print("[bold green]Live eval finished — all matching episodes played.[/bold green]")
            break
        if not announced_wait:
            console.print(f"[dim]Waiting for first completed episode from {path.name}...[/dim]")
            announced_wait = True
        time.sleep(1.0)


def _discover_all_logs(log_dir: Path) -> list[ReplayEpisode]:
    eps: list[ReplayEpisode] = []
    for p in sorted(log_dir.glob("*.jsonl")):
        eps.extend(load_replay_episodes(p))
    return eps


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay FieldAudit-RL JSONL runs in live 3D MuJoCo or MP4.")
    parser.add_argument("file", nargs="?", default=None, help="JSONL log file (omit to inspect/use all logs in logs/).")
    parser.add_argument("--list", action="store_true", help="List all replayable runs & episodes in logs/.")
    parser.add_argument("--episode", type=int, default=None, help="1-based episode index inside an eval JSONL file.")
    parser.add_argument("--all", action="store_true", help="Replay all episodes in the selected log file sequentially.")
    parser.add_argument("--follow", action="store_true", help="Attach live 3D MuJoCo viewer to a currently running eval log (zero new LLM calls).")
    parser.add_argument("--tier", type=int, default=None, help="Optional tier filter for --follow.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed filter for --follow.")
    parser.add_argument("--speed", type=float, default=1.8, help="Playback speed multiplier (default 1.8x).")
    parser.add_argument("--record", default=None, help="Record selected episode to an MP4 path instead of opening GUI.")
    parser.add_argument("--record-all", default=None, help="Batch-render all selected episodes to MP4s in this directory.")
    parser.add_argument("--fps", type=int, default=24, help="MP4 framerate.")
    args = parser.parse_args()

    configure_logging("WARNING")
    log_dir = Path("logs")

    if args.list:
        eps = load_replay_episodes(Path(args.file)) if args.file else _discover_all_logs(log_dir)
        tbl = Table(title="Replayable FieldAudit-RL Runs", show_header=True, header_style="bold cyan")
        tbl.add_column("File", style="cyan")
        tbl.add_column("Ep#", justify="right")
        tbl.add_column("Mode", justify="center")
        tbl.add_column("Tier", justify="center")
        tbl.add_column("Seed", justify="right")
        tbl.add_column("Task Family", style="green")
        tbl.add_column("Reward", justify="right")
        tbl.add_column("Turns", justify="right")
        for ep in eps:
            rew = f"{ep.logged_reward:+.2f}" if ep.logged_reward is not None else "n/a"
            tbl.add_row(ep.source_file.name, str(ep.ep_index), ep.mode, f"T{ep.tier}", str(ep.seed), ep.task_family, rew, str(len(ep.turns)))
        console.print(tbl)
        return 0

    if args.follow:
        if args.file:
            target_path = Path(args.file)
        else:
            eval_logs = sorted(log_dir.glob("eval_*.jsonl"), key=lambda p: p.stat().st_mtime)
            if not eval_logs:
                raise FileNotFoundError("No eval_*.jsonl logs found in logs/")
            target_path = eval_logs[-1]
        follow_live_eval(target_path, tier=args.tier, seed=args.seed, speed=args.speed)
        return 0

    if args.file:
        episodes = load_replay_episodes(Path(args.file))
    else:
        # Default: pick the newest JSONL log in logs/
        all_logs = sorted(log_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        chosen = all_logs[-1] if all_logs else None
        if chosen is None:
            raise FileNotFoundError("No JSONL logs found in logs/")
        episodes = load_replay_episodes(chosen)

    if args.episode is not None:
        selected = [e for e in episodes if e.ep_index == args.episode]
        if not selected:
            raise ValueError(f"Episode {args.episode} not found (available: 1..{len(episodes)})")
    elif args.all or args.record_all:
        selected = episodes
    else:
        selected = [episodes[0]]

    if args.record_all:
        out_dir = Path(args.record_all)
        for ep in selected:
            fname = f"{ep.source_file.stem}_ep{ep.ep_index:02d}_{ep.label}.mp4"
            replay_to_mp4(ep, out_dir / fname, fps=args.fps, speed=args.speed)
        return 0

    if args.record:
        replay_to_mp4(selected[0], Path(args.record), fps=args.fps, speed=args.speed)
        return 0

    for ep in selected:
        replay_interactive(ep, speed=args.speed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
