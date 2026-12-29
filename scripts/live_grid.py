"""Interactive Live & Replay Multi-Seed 3D MuJoCo WebUI for FieldAudit-RL.

Features:
- Run selector dropdown to switch between ANY past or live JSONL eval/run log in logs/
- Responsive full-width 3D grid with synced or per-tile drag-orbit, scroll-zoom & 3D label toggle
- Full-screen individual seed player with Play/Pause, Step Back/Forward, Restart, Scrubber & Speed
- Complete untrimmed step-by-step Thought, Tool Call, Tool Result/Error, Battery & 5-Stage Rubric inspector
- Zero-flicker DOM diffing so text is NEVER re-rendered when unchanged (smooth selection & copy!)

Usage:
    uv run python scripts/live_grid.py [--port 8765] [optional_log.jsonl]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
from PIL import Image

from fieldaudit import EnvConfig, FieldAuditEnv, configure_logging
from fieldaudit.benchmarks import PRIMARY_PRESETS
from fieldaudit.logging import iter_jsonl, read_jsonl
from fieldaudit.agents.llm_agent import SYSTEM_PROMPT
from fieldaudit.logging import console
from fieldaudit.sim.hud import ViewerHUDState, update_scene_overlays
from fieldaudit.tool_contracts import clip_text, format_tool_result_text

UI_PATH = Path(__file__).with_name("live_grid.html")


def _extract_compaction_meta(st: dict[str, Any]) -> dict[str, Any]:
    """Extract compaction metrics, Memory block, and compacted stub preview from a step record."""
    compacted_turns = int(st.get("compacted_turns") or 0)
    compacted_total = int(st.get("compacted_total") or 0)
    context_messages = int(st.get("context_messages") or 0)
    memory_block = str(st.get("memory_block") or "")
    compacted_preview = ""

    raw_pj = st.get("prompt_json")
    if isinstance(raw_pj, str) and raw_pj:
        try:
            pj = json.loads(raw_pj)
        except json.JSONDecodeError:
            pj = None
        if isinstance(pj, dict):
            msgs = pj.get("messages")
            contents = pj.get("contents")
            if isinstance(msgs, list) and msgs:
                if not context_messages:
                    context_messages = len(msgs)
                last_text = str(msgs[-1].get("content") or "")
                if not memory_block and "\nMemory\n" in last_text:
                    mem_tail = last_text.rsplit("\nMemory\n", 1)[1]
                    memory_block = "Memory\n" + mem_tail.split("\nStatus: ", 1)[0].strip()
                if compacted_turns > 0 and compacted_total > 0:
                    start_j = max(0, compacted_total - compacted_turns)
                    lines: list[str] = []
                    for j in range(start_j, compacted_total):
                        a_idx, u_idx = 2 * j + 1, 2 * j + 2
                        if u_idx < len(msgs):
                            call_s = str(msgs[a_idx].get("content") or "")
                            res_s = str(msgs[u_idx].get("content") or "")
                            lines.append(f"[turn {j + 1}] {call_s} -> {res_s}")
                    compacted_preview = "\n".join(lines)
            elif isinstance(contents, list) and contents:
                if not context_messages:
                    context_messages = len(contents)
                last_parts = contents[-1].get("parts") or []
                last_text = "\n".join(str(p.get("text") or "") for p in last_parts if isinstance(p, dict) and p.get("text"))
                if not memory_block and "\nMemory\n" in last_text:
                    mem_tail = last_text.rsplit("\nMemory\n", 1)[1]
                    memory_block = "Memory\n" + mem_tail.split("\nStatus: ", 1)[0].strip()
                if compacted_turns > 0 and compacted_total > 0:
                    start_j = max(0, compacted_total - compacted_turns)
                    lines = []
                    for j in range(start_j, compacted_total):
                        a_idx, u_idx = 2 * j + 1, 2 * j + 2
                        if u_idx < len(contents):
                            a_parts = contents[a_idx].get("parts") or []
                            u_parts = contents[u_idx].get("parts") or []
                            call_s = " ".join(str(p.get("text") or "") for p in a_parts if isinstance(p, dict) and p.get("text"))
                            res_s = " ".join(str(p.get("text") or "") for p in u_parts if isinstance(p, dict) and p.get("text"))
                            lines.append(f"[turn {j + 1}] {call_s} -> {res_s}")
                    compacted_preview = "\n".join(lines)

    return {
        "compacted_turns": compacted_turns,
        "compacted_total": compacted_total,
        "context_messages": context_messages,
        "memory_block": memory_block,
        "compacted_preview": compacted_preview,
    }


def _summarize_log_file(path: Path, rel_name: str | None = None) -> dict[str, Any] | None:
    """Fast metadata summary for the WebUI run selector dropdown."""
    try:
        rows = read_jsonl(path)
    except OSError:
        return None
    if not rows:
        return None
    model = "unknown"
    kind = "eval"
    ep_count = 0
    ok_count = 0
    step_count = 0
    for r in rows:
        ev = r.get("event")
        if ev == "eval_start":
            model = str(r.get("model", model))
            ep_count = int(r.get("total_episodes", ep_count))
        elif ev == "run_start":
            kind = "single"
            model = str(r.get("model", model))
            ep_count = 1
        elif ev == "turn":
            step_count += 1
            ok_count = 1
        elif ev == "ep_step":
            step_count += 1
        elif ev is None and "seed" in r:
            if "error" not in r:
                ok_count += 1
                if model == "unknown":
                    model = str((r.get("llm") or {}).get("model", model))
            if ep_count < ok_count:
                ep_count = ok_count
    if ok_count == 0 and step_count == 0:
        return None
    display_name = rel_name or path.name
    short_ts = path.stem.split("_")[-1]
    label = f"{model}  ({ok_count}/{ep_count or ok_count} eps)  [{short_ts}]  —  {display_name}"
    return {
        "name": display_name,
        "model": model,
        "kind": kind,
        "episodes": ep_count,
        "completed": ok_count,
        "label": label,
        "mtime": path.stat().st_mtime,
    }


def list_available_logs(log_dir: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_real: set[Path] = set()
    root = log_dir.resolve()
    candidates = sorted(log_dir.rglob("*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True)
    for p in candidates:
        try:
            real_p = p.resolve()
        except OSError:
            continue
        if real_p in seen_real:
            continue
        seen_real.add(real_p)
        try:
            rel_name = p.resolve().relative_to(root).as_posix()
        except ValueError:
            rel_name = p.relative_to(log_dir).as_posix()
        info = _summarize_log_file(p, rel_name=rel_name)
        if info is not None:
            items.append(info)
    return items


@dataclass
class SeedTile:
    key: str
    seed: int
    task_family: str
    max_steps: int
    env: FieldAuditEnv
    renderer: mujoco.Renderer
    fast_renderer: mujoco.Renderer
    cam: mujoco.MjvCamera
    hud: ViewerHUDState
    preset: str = ""
    cam_mode: str = "overview"
    chase_az: float = 0.0
    applied_step: int = 0
    total_logged_steps: int = 0
    frame_id: int = 0
    status: str = "LIVE"
    core_pass: bool | None = None
    reward: float | None = None
    stage_scores: dict[str, float] | None = None
    tp_str: str = "-"
    mitigated_str: str = "-"
    room: str = "R0"
    x: float = 0.0
    y: float = 0.0
    battery: float = 100.0
    findings_logged: int = 0
    wall_hits: int = 0
    ent_hits: int = 0
    tool_ok: bool = True
    last_action_str: str = "initializing..."
    last_result_str: str = ""
    thought: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    compaction_count: int = 0
    compacted_total: int = 0
    last_compacted_step: int | None = None
    context_messages: int = 0
    paused: bool = False
    speed: float = 1.0
    last_advance_ts: float = 0.0
    spawn_obs_json: str = ""
    step_history: list[dict[str, Any]] = field(default_factory=list)


class GridEngine:
    """Owns all headless MuJoCo envs + EGL renderers on one dedicated thread with live run switching & playback control."""

    def __init__(self, log_dir: Path, initial_log: Path, *, width: int = 640, height: int = 380, replay_delay_s: float = 0.25) -> None:
        self.log_dir = log_dir
        self.log_path = initial_log
        self.width = width
        self.height = height
        self.replay_delay_s = replay_delay_s
        self._lock = threading.Lock()
        self._tiles: dict[str, SeedTile] = {}
        self._tile_order: list[str] = []
        self._frames: dict[str, bytes] = {}
        self._state_snapshot: dict[str, Any] = {
            "model": "loading...",
            "log_name": initial_log.name,
            "total_episodes": 0,
            "completed_count": 0,
            "exact_pass_count": 0,
            "mean_reward": 0.0,
            "eval_done": False,
            "tiles": [],
        }
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._model_name = "unknown"
        self._total_episodes = 0
        self._eval_done = False
        self._cam_updates: dict[str, tuple[float, float, float, bool]] = {}
        self._mode_updates: dict[str, str] = {}
        self._cam_waiters: list[threading.Event] = []
        self._global_cam: tuple[float, float, float] | None = None
        self._global_mode: str = "overview"
        self._show_labels: bool = False
        self._labels_dirty: bool = False
        self._pending_log_switch: Path | None = None
        self._pending_controls: list[dict[str, Any]] = []
        self._ctrl_waiters: list[threading.Event] = []
        self._raw_steps_cache: dict[str, list[dict[str, Any]]] = {}
        self._log_stat_sig: tuple[int, int] | None = None
        self._parsed_cache: tuple[dict[tuple[int, int], list[dict[str, Any]]], dict[tuple[int, int], dict[str, Any]]] = ({}, {})

    def start(self) -> None:
        threading.Thread(target=self._loop, name="mujoco-grid-renderer", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def select_log(self, log_name: str) -> bool:
        root = self.log_dir.resolve()
        candidate = (root / Path(log_name)).resolve()
        if not candidate.is_file() or not candidate.is_relative_to(root):
            return False
        with self._lock:
            self._pending_log_switch = candidate
        self._wake.set()
        return True

    def enqueue_control(self, cmd: dict[str, Any], *, wait: bool = True) -> dict[str, int]:
        ev = threading.Event()
        with self._lock:
            self._pending_controls.append(cmd)
            if wait:
                self._ctrl_waiters.append(ev)
        self._wake.set()
        if wait:
            ev.wait(timeout=1.5)
        with self._lock:
            return {k: t.frame_id for k, t in self._tiles.items()}

    def set_show_labels(self, show: bool) -> dict[str, int]:
        ev = threading.Event()
        with self._lock:
            self._show_labels = bool(show)
            self._labels_dirty = True
            self._cam_waiters.append(ev)
        self._wake.set()
        ev.wait(timeout=1.5)
        with self._lock:
            return {k: t.frame_id for k, t in self._tiles.items()}

    def set_camera_mode(self, key: str, mode: str) -> dict[str, int]:
        if mode not in ("overview", "follow", "chase", "fpv"):
            mode = "overview"
        ev = threading.Event()
        with self._lock:
            if key == "all":
                self._global_mode = mode
                self._mode_updates["all"] = mode
            else:
                self._mode_updates[key] = mode
            self._cam_waiters.append(ev)
        self._wake.set()
        ev.wait(timeout=1.5)
        with self._lock:
            return {k: t.frame_id for k, t in self._tiles.items()}

    def set_camera(self, key: str, azimuth: float, elevation: float, distance: float, *, fast: bool = False) -> dict[str, int]:
        az = float(azimuth) % 360.0
        el = max(-88.0, min(-8.0, float(elevation)))
        dist = max(2.2, min(26.0, float(distance)))
        ev = threading.Event()
        with self._lock:
            if key == "all":
                self._global_cam = (az, el, dist)
                self._cam_updates["all"] = (az, el, dist, fast)
            else:
                self._cam_updates[key] = (az, el, dist, fast)
            self._cam_waiters.append(ev)
        self._wake.set()
        ev.wait(timeout=1.5)
        with self._lock:
            return {k: t.frame_id for k, t in self._tiles.items()}

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state_snapshot)

    def get_frame(self, key: str) -> bytes | None:
        with self._lock:
            return self._frames.get(key)

    def get_tile_detail(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            t = self._tiles.get(key)
            if t is None:
                return None
            played_by_step = {int(s["step"]): s for s in t.step_history}
            raw_steps = list(self._raw_steps_cache.get(key, []))
            steps_out: list[dict[str, Any]] = []
            for st in raw_steps:
                snum = int(st.get("step", len(steps_out) + 1))
                if snum in played_by_step:
                    steps_out.append(played_by_step[snum])
                else:
                    act = st.get("action") if isinstance(st.get("action"), dict) else {}
                    tool = str(act.get("tool", st.get("tool", "?")))
                    args_brief = ", ".join(f"{k}={v}" for k, v in act.items() if k != "tool")
                    err = st.get("error")
                    cmeta = _extract_compaction_meta(st)
                    steps_out.append(
                        {
                            "step": snum,
                            "room": str(st.get("room") or ""),
                            "battery": round(float(st.get("battery", 0.0)), 1) if st.get("battery") is not None else 0.0,
                            "tool_ok": bool(st.get("tool_ok", True)),
                            "error": err,
                            "action": act,
                            "action_str": f"{tool}({args_brief})",
                            "result_str": f"ERR: {err}" if err else "(logged — jump or play to inspect full result JSON)",
                            "result_json": "",
                            "thought": str(st.get("thought") or ""),
                            "latency_ms": float(st.get("latency_ms") or 0.0),
                            "prompt_tokens": int(st.get("prompt_tokens") or 0),
                            **cmeta,
                        }
                    )
            if not steps_out:
                steps_out = list(t.step_history)
            return {
                "key": t.key,
                "model": self._model_name,
                "preset": t.preset,
                "seed": t.seed,
                "task_family": t.task_family,
                "step": t.applied_step,
                "total_logged_steps": t.total_logged_steps,
                "system_prompt": SYSTEM_PROMPT.strip(),
                "spawn_obs_json": t.spawn_obs_json,
                "steps": steps_out,
            }

    def _encode_jpeg(self, rgb: Any, *, fast: bool = False) -> bytes:
        buf = io.BytesIO()
        if fast:
            Image.fromarray(rgb).save(buf, format="JPEG", quality=75, subsampling=2)
        else:
            Image.fromarray(rgb).save(buf, format="JPEG", quality=95, subsampling=0)
        return buf.getvalue()

    def _switch_tile_mode(self, tile: SeedTile, mode: str) -> None:
        tile.cam_mode = mode
        assert tile.env.world is not None
        if mode == "overview":
            min_x, max_x, min_y, max_y = tile.env.world.bounds
            tile.cam.distance = max(16.5, max(max_x - min_x, max_y - min_y) * 1.48)
            tile.cam.azimuth = 90.0
            tile.cam.elevation = -58.0
        elif mode == "follow":
            tile.cam.distance = 4.8
            tile.cam.elevation = -34.0
        elif mode == "chase":
            tile.cam.distance = 3.0
            tile.cam.elevation = -22.0
            if tile.env.controller is not None:
                _, _, yaw = tile.env.controller._true_xy_yaw()
                tile.chase_az = math.degrees(yaw) % 360.0
                tile.cam.azimuth = tile.chase_az

    def _apply_cam_mode_tracking(self, tile: SeedTile) -> None:
        """Update MuJoCo camera lookat/azimuth for Follow or 3rd-Person Chase mode."""
        assert tile.env.world is not None
        if tile.cam_mode == "overview":
            min_x, max_x, min_y, max_y = tile.env.world.bounds
            tile.cam.lookat[:] = [0.5 * (min_x + max_x), 0.5 * (min_y + max_y), 0.2]
            return
        if tile.env.controller is None:
            return
        rx, ry, yaw = tile.env.controller._true_xy_yaw()
        if tile.cam_mode == "follow":
            tile.cam.lookat[:] = [rx, ry, 0.24]
        elif tile.cam_mode == "chase":
            tile.cam.lookat[:] = [rx + 0.45 * math.cos(yaw), ry + 0.45 * math.sin(yaw), 0.30]
            target_az = math.degrees(yaw) % 360.0
            diff = (target_az - tile.chase_az + 180.0) % 360.0 - 180.0
            tile.chase_az = (tile.chase_az + 0.32 * diff) % 360.0
            tile.cam.azimuth = tile.chase_az

    def _render_tile(self, tile: SeedTile, *, fast: bool = False) -> None:
        assert tile.env.data is not None
        if tile.env.controller is not None:
            p = tile.env.controller.get_pose()
            tile.hud.record_robot_pos(p.x, p.y)
            tile.x, tile.y = p.x, p.y
            tile.room = p.room_id
        self._apply_cam_mode_tracking(tile)
        rend = tile.fast_renderer if fast else tile.renderer
        if tile.cam_mode == "fpv":
            rend.update_scene(tile.env.data, camera="robot_cam")
        else:
            rend.update_scene(tile.env.data, camera=tile.cam)
        if self._show_labels:
            update_scene_overlays(rend.scene, tile.env, tile.hud, reset_count=False)
        jpg = self._encode_jpeg(rend.render(), fast=fast)
        tile.frame_id += 1
        with self._lock:
            self._frames[tile.key] = jpg

    def _close_all_tiles(self) -> None:
        for tile in self._tiles.values():
            try:
                tile.env.set_step_callback(None)
                tile.renderer.close()
                tile.fast_renderer.close()
                tile.env.close()
            except Exception:
                pass
        self._tiles.clear()
        self._tile_order.clear()
        self._raw_steps_cache.clear()
        with self._lock:
            self._frames.clear()

    @staticmethod
    def _tile_key(preset: str, seed: int) -> str:
        prefix = preset.strip()
        return f"{prefix}_s{seed:02d}" if prefix else f"s{seed:02d}"

    def _ensure_tile(
        self,
        seed: int,
        task_family: str,
        max_steps: int,
        factors: dict[str, Any] | None = None,
        preset: str = "",
        counterfactual_variant: int | None = None,
        initial_paused: bool = False,
    ) -> SeedTile:
        key = self._tile_key(preset, seed)
        if key in self._tiles:
            return self._tiles[key]
        variant = counterfactual_variant
        if variant is None and preset in PRIMARY_PRESETS:
            preset_seeds = PRIMARY_PRESETS[preset].seeds
            if seed in preset_seeds:
                variant = preset_seeds.index(seed) % 2
        cfg_kwargs: dict[str, Any] = dict(
            task_family=task_family,
            max_steps=max(max_steps, 120),
            debug_markers=True,
            counterfactual_variant=int(variant or 0),
        )
        if isinstance(factors, dict):
            for k in (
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
                if k in factors:
                    cfg_kwargs[k] = factors[k]
        cfg = EnvConfig(**cfg_kwargs)
        env = FieldAuditEnv(config=cfg)
        obs, _ = env.reset(seed=seed)
        assert env.model is not None and env.data is not None and env.world is not None
        renderer = mujoco.Renderer(env.model, height=self.height, width=self.width)
        fast_renderer = mujoco.Renderer(env.model, height=max(240, self.height // 2), width=max(426, self.width // 2))
        cam = mujoco.MjvCamera()
        min_x, max_x, min_y, max_y = env.world.bounds
        cam.lookat[:] = [0.5 * (min_x + max_x), 0.5 * (min_y + max_y), 0.2]
        if self._global_cam is not None:
            cam.azimuth, cam.elevation, cam.distance = self._global_cam
        else:
            cam.distance = max(16.5, max(max_x - min_x, max_y - min_y) * 1.48)
            cam.azimuth = 90.0
            cam.elevation = -58.0

        mode_lbl = f"{preset} s={seed}" if preset else f"s={seed}"
        hud = ViewerHUDState(model_label=self._model_name, mode_label=mode_lbl, show_truth=True)
        hud.record_robot_pos(obs.pose.x, obs.pose.y)
        spawn_payload = {
            "decisions_remaining": max_steps,
            "sim_time_s": obs.sim_time,
            "battery_pct": obs.battery,
            "cmms_queries_left": obs.doc_queries_remaining,
            "visual_captures_left": obs.snapshots_remaining,
            "pose": obs.pose.model_dump(),
            "initial_map": obs.initial_map,
        }
        tile = SeedTile(
            key=key,
            seed=seed,
            task_family=task_family,
            max_steps=max_steps,
            env=env,
            renderer=renderer,
            fast_renderer=fast_renderer,
            cam=cam,
            hud=hud,
            preset=preset,
            cam_mode=self._global_mode,
            chase_az=math.degrees(obs.pose.yaw) % 360.0,
            room=obs.pose.room_id,
            x=obs.pose.x,
            y=obs.pose.y,
            battery=obs.battery,
            paused=initial_paused,
            spawn_obs_json=json.dumps(spawn_payload, indent=2),
        )
        self._bind_phys_callback(tile)
        self._tiles[key] = tile
        self._tile_order.append(key)
        self._tile_order.sort()
        self._render_tile(tile)
        self._publish_state()
        return tile

    def _bind_phys_callback(self, tile: SeedTile) -> None:
        tick = [0]
        last_frame_ts = [0.0]
        stride = 3
        dt_ctrl = tile.env.config.physics_timestep * tile.env.config.nstep
        sim_dt_per_frame = stride * dt_ctrl

        def _on_phys(_m: mujoco.MjModel, _d: mujoco.MjData) -> None:
            tick[0] += 1
            if tick[0] % stride != 0:
                return
            if self._stop.is_set():
                return
            with self._lock:
                pending_cam = self._cam_updates.pop(tile.key, None) or self._cam_updates.pop("all", None)
                pending_mode = self._mode_updates.pop(tile.key, None) or self._mode_updates.pop("all", None)
                waiters = list(self._cam_waiters)
                self._cam_waiters.clear()
            if pending_mode is not None:
                self._switch_tile_mode(tile, pending_mode)
            if pending_cam is not None:
                az, el, dist, _ = pending_cam
                tile.cam.azimuth, tile.cam.elevation, tile.cam.distance = az, el, dist
            if tile.env.controller is not None:
                tile.battery = round(tile.env.controller.battery, 1)
                tile.wall_hits = tile.env.controller.wall_collisions
                tile.ent_hits = tile.env.controller.entity_collisions
            t0 = time.perf_counter()
            self._render_tile(tile, fast=(len(self._tiles) > 1))
            self._publish_state()
            for ev in waiters:
                ev.set()
            target_dt = sim_dt_per_frame / max(tile.speed, 0.25)
            now = time.perf_counter()
            if last_frame_ts[0] > 0.0:
                rem = target_dt - (now - last_frame_ts[0])
                if rem > 0.002:
                    self._stop.wait(timeout=min(rem, 0.25))
            else:
                rem = target_dt - (now - t0)
                if rem > 0.002:
                    self._stop.wait(timeout=min(rem, 0.25))
            last_frame_ts[0] = time.perf_counter()

        tile.env.set_step_callback(_on_phys)

    def _apply_step(self, tile: SeedTile, st: dict[str, Any], *, render: bool = True) -> None:
        act = st.get("action")
        if not isinstance(act, dict):
            return
        if act.get("tool") == "navigate_to":
            if act.get("x") is not None and act.get("y") is not None:
                tile.hud.nav_target = (float(act["x"]), float(act["y"]))
            elif act.get("room") and tile.env.scene_graph is not None:
                resolved = tile.env.scene_graph.resolve_semantic_target(str(act["room"]))
                if resolved is not None:
                    tile.hud.nav_target = (resolved[1], resolved[2])
        obs = None
        if not getattr(tile.env, "_done", False):
            obs, _rew, _term, _trunc, _info = tile.env.step(json.dumps(act, sort_keys=True))
        tile.applied_step = int(st.get("step", tile.applied_step + 1))
        if obs is not None:
            tile.room = obs.pose.room_id
            tile.x, tile.y = obs.pose.x, obs.pose.y
            tile.battery = round(obs.battery, 1)
            tile.findings_logged = len(obs.logged_findings)
            tile.wall_hits = obs.bumper_collisions
            tile.ent_hits = obs.entity_collisions
            tile.tool_ok = bool(obs.last_tool_ok)
            res_map = obs.last_tool_result or {}
        else:
            tile.room = str(st.get("room") or tile.room)
            if st.get("battery") is not None:
                tile.battery = round(float(st["battery"]), 1)
            tile.tool_ok = bool(st.get("tool_ok", False))
            res_map = {"error": st.get("error") or "episode_already_ended"}
        tool = str(act.get("tool", "?"))
        args_brief = ", ".join(f"{k}={v}" for k, v in act.items() if k != "tool")
        tile.last_action_str = f"{tool}({args_brief})"
        err = st.get("error")
        if err:
            tile.last_result_str = f"ERR: {err}"
        else:
            tile.last_result_str = clip_text(format_tool_result_text(tool, res_map), 340) if res_map else "(empty result)"
        result_json = json.dumps(res_map, indent=2, sort_keys=True, default=str)
        tile.thought = str(st.get("thought") or "")
        tile.latency_ms = float(st.get("latency_ms") or 0.0)
        tile.prompt_tokens = int(st.get("prompt_tokens") or 0)
        cmeta = _extract_compaction_meta(st)
        if cmeta["compacted_turns"] > 0:
            tile.compaction_count += 1
            tile.last_compacted_step = tile.applied_step
        if cmeta["compacted_total"] > tile.compacted_total:
            tile.compacted_total = cmeta["compacted_total"]
        if cmeta["context_messages"] > 0:
            tile.context_messages = cmeta["context_messages"]
        if obs is not None:
            tile.hud.record_step(obs, act, thought=tile.thought)
        tile.step_history.append(
            {
                "step": tile.applied_step,
                "room": tile.room,
                "battery": tile.battery,
                "tool_ok": tile.tool_ok,
                "error": err,
                "action": act,
                "action_str": tile.last_action_str,
                "result_str": tile.last_result_str,
                "result_json": result_json,
                "thought": tile.thought,
                "latency_ms": tile.latency_ms,
                "prompt_tokens": tile.prompt_tokens,
                **cmeta,
            }
        )
        if render:
            self._render_tile(tile)

    def _seek_tile(self, tile: SeedTile, target_step: int) -> None:
        st_list = self._raw_steps_cache.get(tile.key, [])
        target_step = max(0, min(target_step, len(st_list)))
        tile.env.set_step_callback(None)
        obs, _ = tile.env.reset(seed=tile.seed)
        mode_lbl = f"{tile.preset} s={tile.seed}" if tile.preset else f"s={tile.seed}"
        tile.hud = ViewerHUDState(model_label=self._model_name, mode_label=mode_lbl, show_truth=True)
        tile.hud.record_robot_pos(obs.pose.x, obs.pose.y)
        tile.applied_step = 0
        tile.room = obs.pose.room_id
        tile.x, tile.y = obs.pose.x, obs.pose.y
        tile.battery = round(obs.battery, 1)
        tile.findings_logged = 0
        tile.wall_hits = 0
        tile.ent_hits = 0
        tile.last_action_str = "reset (step 0)"
        tile.last_result_str = ""
        tile.thought = ""
        tile.compaction_count = 0
        tile.compacted_total = 0
        tile.last_compacted_step = None
        tile.context_messages = 0
        tile.step_history.clear()
        for st in st_list[:target_step]:
            self._apply_step(tile, st, render=False)
        self._bind_phys_callback(tile)
        self._render_tile(tile)

    def _publish_state(self) -> None:
        tiles_out: list[dict[str, Any]] = []
        comp_rewards: list[float] = []
        exact_passes = 0
        for key in self._tile_order:
            t = self._tiles[key]
            if t.reward is not None:
                comp_rewards.append(t.reward)
                if t.status == "EXACT_PASS":
                    exact_passes += 1
            raw_steps = self._raw_steps_cache.get(t.key, [])
            model_ms = (
                sum(float(step.get("latency_ms") or 0.0) for step in t.step_history)
                if t.step_history
                else sum(float(step.get("latency_ms") or 0.0) for step in raw_steps)
            )
            logged_compactions = sum(1 for step in raw_steps if int(step.get("compacted_turns") or 0) > 0)
            logged_compacted_total = max((int(step.get("compacted_total") or 0) for step in raw_steps), default=0)
            comp_count = t.compaction_count if t.step_history else logged_compactions
            comp_total = t.compacted_total if t.step_history else logged_compacted_total
            tiles_out.append(
                {
                    "key": t.key,
                    "preset": t.preset,
                    "seed": t.seed,
                    "task_family": t.task_family,
                    "step": t.applied_step,
                    "total_logged_steps": t.total_logged_steps,
                    "max_steps": t.max_steps,
                    "frame_id": t.frame_id,
                    "status": t.status,
                    "core_pass": t.core_pass,
                    "model_time_ms": model_ms,
                    "paused": t.paused,
                    "speed": t.speed,
                    "reward": t.reward,
                    "stage_scores": t.stage_scores,
                    "tp_str": t.tp_str,
                    "mitigated_str": t.mitigated_str,
                    "room": t.room,
                    "x": t.x,
                    "y": t.y,
                    "battery": t.battery,
                    "findings_logged": t.findings_logged,
                    "wall_hits": t.wall_hits,
                    "ent_hits": t.ent_hits,
                    "tool_ok": t.tool_ok,
                    "last_action_str": t.last_action_str,
                    "last_result_str": t.last_result_str,
                    "thought": t.thought,
                    "latency_ms": t.latency_ms,
                    "prompt_tokens": t.prompt_tokens,
                    "compaction_count": comp_count,
                    "compacted_total": comp_total,
                    "logged_compaction_count": logged_compactions,
                    "logged_compacted_total": logged_compacted_total,
                    "last_compacted_step": t.last_compacted_step,
                    "context_messages": t.context_messages,
                    "cam_az": round(float(t.cam.azimuth), 1),
                    "cam_el": round(float(t.cam.elevation), 1),
                    "cam_dist": round(float(t.cam.distance), 2),
                    "cam_mode": t.cam_mode,
                }
            )
        mean_r = (sum(comp_rewards) / len(comp_rewards)) if comp_rewards else 0.0
        try:
            active_name = self.log_path.resolve().relative_to(self.log_dir.resolve()).as_posix()
        except ValueError:
            active_name = self.log_path.name
        with self._lock:
            self._state_snapshot = {
                "model": self._model_name,
                "log_name": active_name,
                "total_episodes": self._total_episodes,
                "completed_count": len(comp_rewards),
                "exact_pass_count": exact_passes,
                "mean_reward": round(mean_r, 4),
                "eval_done": self._eval_done,
                "tiles": tiles_out,
            }

    def _read_jsonl(self) -> list[dict[str, Any]]:
        return list(iter_jsonl(self.log_path))

    def _parse_steps_and_done(self, rows: list[dict[str, Any]]) -> tuple[dict[tuple[str, int], list[dict[str, Any]]], dict[tuple[str, int], dict[str, Any]]]:
        steps_by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
        done_records: dict[tuple[str, int], dict[str, Any]] = {}

        run_start = next((r for r in rows if r.get("event") == "run_start"), None)
        if run_start is not None:
            self._model_name = str(run_start.get("model", self._model_name))
            self._total_episodes = 1
            preset = str(run_start.get("preset", ""))
            seed = int(run_start.get("seed", 42))
            fam = str(run_start.get("task_family", "auto"))
            turns = []
            for r in rows:
                if r.get("event") == "turn":
                    llm = r.get("llm", {})
                    env_d = r.get("env", {})
                    turns.append(
                        {
                            "preset": preset,
                            "seed": seed,
                            "task_family": fam,
                            "max_steps": 60,
                            "step": env_d.get("step", len(turns) + 1),
                            "action": llm.get("action"),
                            "thought": llm.get("thought", ""),
                            "latency_ms": llm.get("latency_ms", 0.0),
                            "prompt_tokens": llm.get("prompt_tokens", 0),
                            "compacted_turns": llm.get("compacted_turns", 0),
                            "compacted_total": llm.get("compacted_total", 0),
                            "context_messages": llm.get("context_messages", 0),
                            "memory_block": llm.get("memory_block", ""),
                            "prompt_json": llm.get("prompt_json", ""),
                            "tool_ok": env_d.get("tool_ok", True),
                            "error": None if env_d.get("tool_ok", True) else str((env_d.get("tool_result") or {}).get("error") or (env_d.get("tool_result") or {}).get("status") or ""),
                        }
                    )
            if turns:
                steps_by_key[(preset, seed)] = turns
            rs = next((r for r in rows if r.get("event") == "run_summary"), None)
            if rs is not None:
                self._eval_done = True
                ver = rs.get("verifier") or {}
                done_records[(preset, seed)] = {
                    "steps": len(turns),
                    "full_reward": ver.get("total_reward", 0.0),
                    "full_exact_pass": ver.get("exact_pass", False),
                    "core_pass": ver.get("exact_pass", False),
                    "tp": ver.get("true_positives", 0),
                    "total_hazards": ver.get("total_hazards", 0),
                    "mitigated": ver.get("valve_mitigated", False),
                    "stage_scores": {c["name"]: c["value"] for c in ver.get("criteria", [])},
                }
            return steps_by_key, done_records

        for r in rows:
            ev = r.get("event")
            if ev == "eval_start":
                self._model_name = str(r.get("model", self._model_name))
                self._total_episodes = int(r.get("total_episodes", 0))
            elif ev == "eval_summary":
                self._eval_done = True
            elif ev == "ep_step":
                k = (str(r.get("preset", "")), int(r["seed"]))
                step_num = int(r.get("step", 0))
                self._eval_done = False
                if k in done_records and "error" in done_records[k]:
                    done_records.pop(k, None)
                if step_num == 1 and k in steps_by_key:
                    steps_by_key[k] = [r]
                    done_records.pop(k, None)
                else:
                    lst = steps_by_key.setdefault(k, [])
                    if not lst or step_num > int(lst[-1].get("step", 0)):
                        lst.append(r)
            elif ev is None and "seed" in r:
                preset = str(r.get("preset", ""))
                k = (preset, int(r["seed"]))
                done_records[k] = r
                if self._model_name == "unknown":
                    self._model_name = str((r.get("llm") or {}).get("model", self._model_name))
                if "error" not in r and k not in steps_by_key and isinstance(r.get("turns"), list):
                    steps_by_key[k] = [
                        {
                            "seed": r["seed"],
                            "task_family": r["task_family"],
                            "preset": preset,
                            "counterfactual_variant": r.get("counterfactual_variant"),
                            "factors": r.get("factors"),
                            "max_steps": max(55, int(r.get("steps", len(r["turns"])))),
                            **t,
                        }
                        for t in r["turns"]
                    ]
        return steps_by_key, done_records

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    self._loop_tick()
                except Exception as exc:
                    console.print(f"[bold red][live_grid] renderer tick error: {type(exc).__name__}: {exc}[/bold red]")
                    self._wake.wait(timeout=0.25)
        finally:
            self._close_all_tiles()

    def _loop_tick(self) -> None:
                self._wake.clear()

                with self._lock:
                    pending_cams = dict(self._cam_updates)
                    self._cam_updates.clear()
                    pending_modes = dict(self._mode_updates)
                    self._mode_updates.clear()
                    labels_dirty = self._labels_dirty
                    self._labels_dirty = False
                    cam_waiters = list(self._cam_waiters)
                    self._cam_waiters.clear()
                if pending_cams or pending_modes or labels_dirty:
                    dirty_tiles: dict[str, bool] = {}
                    if "all" in pending_modes:
                        mode = pending_modes["all"]
                        for k, tile in self._tiles.items():
                            self._switch_tile_mode(tile, mode)
                            dirty_tiles[k] = False
                    else:
                        for k, mode in pending_modes.items():
                            tile = self._tiles.get(k)
                            if tile is not None:
                                self._switch_tile_mode(tile, mode)
                                dirty_tiles[k] = False

                    if "all" in pending_cams:
                        az, el, dist, fast = pending_cams["all"]
                        for k, tile in self._tiles.items():
                            tile.cam.azimuth, tile.cam.elevation, tile.cam.distance = az, el, dist
                            dirty_tiles[k] = fast
                    elif pending_cams:
                        for k, (az, el, dist, fast) in pending_cams.items():
                            tile = self._tiles.get(k)
                            if tile is not None:
                                tile.cam.azimuth, tile.cam.elevation, tile.cam.distance = az, el, dist
                                dirty_tiles[k] = fast

                    if labels_dirty:
                        for k in self._tiles:
                            dirty_tiles.setdefault(k, False)

                    for k, fast in dirty_tiles.items():
                        self._render_tile(self._tiles[k], fast=fast)
                    self._publish_state()
                    for ev in cam_waiters:
                        ev.set()
                    return
                for ev in cam_waiters:
                    ev.set()

                with self._lock:
                    new_log = self._pending_log_switch
                    self._pending_log_switch = None
                if new_log is not None:
                    self._close_all_tiles()
                    self.log_path = new_log
                    self._model_name = "unknown"
                    self._total_episodes = 0
                    self._eval_done = False
                    self._log_stat_sig = None

                try:
                    st_stat = self.log_path.stat()
                    sig = (st_stat.st_mtime_ns, st_stat.st_size)
                except OSError:
                    sig = None
                if sig != self._log_stat_sig:
                    rows = self._read_jsonl()
                    self._parsed_cache = self._parse_steps_and_done(rows)
                    self._log_stat_sig = sig
                steps_by_key, done_records = self._parsed_cache

                for (preset, seed), st_list in sorted(steps_by_key.items()):
                    st_list.sort(key=lambda x: int(x.get("step", 0)))
                    first = st_list[0]
                    tile = self._ensure_tile(
                        seed,
                        str(first.get("task_family", "auto")),
                        int(first.get("max_steps", 55)),
                        factors=first.get("factors"),
                        preset=preset or str(first.get("preset", "")),
                        counterfactual_variant=first.get("counterfactual_variant"),
                        initial_paused=self._eval_done or ((preset, seed) in done_records),
                    )
                    tile.total_logged_steps = len(st_list)
                    self._raw_steps_cache[tile.key] = st_list

                with self._lock:
                    cmds = list(self._pending_controls)
                    self._pending_controls.clear()
                    ctrl_waiters = list(self._ctrl_waiters)
                    self._ctrl_waiters.clear()
                did_work = False
                for cmd in cmds:
                    target_key = str(cmd.get("key", ""))
                    act = str(cmd.get("action", ""))
                    if target_key == "all":
                        for t in self._tiles.values():
                            if act == "pause":
                                t.paused = True
                            elif act == "play":
                                t.paused = False
                            elif act == "restart":
                                t.paused = False
                                self._seek_tile(t, 0)
                                did_work = True
                        continue
                    tile = self._tiles.get(target_key)
                    if tile is None:
                        continue
                    if act == "pause":
                        tile.paused = True
                    elif act == "play":
                        tile.paused = False
                    elif act == "speed":
                        tile.speed = max(0.25, min(8.0, float(cmd.get("speed", 1.0))))
                    elif act == "restart":
                        tile.paused = False
                        self._seek_tile(tile, 0)
                        did_work = True
                    elif act == "step_back":
                        tile.paused = True
                        self._seek_tile(tile, tile.applied_step - 1)
                        did_work = True
                    elif act == "step_fwd":
                        tile.paused = True
                        st_list = self._raw_steps_cache.get(tile.key, [])
                        nxt = next((s for s in st_list if int(s.get("step", 0)) > tile.applied_step), None)
                        if nxt is not None:
                            self._apply_step(tile, nxt)
                            did_work = True
                    elif act == "seek":
                        tile.paused = True
                        self._seek_tile(tile, int(cmd.get("step", 0)))
                        did_work = True
                if cmds:
                    self._publish_state()
                for ev in ctrl_waiters:
                    ev.set()

                now = time.perf_counter()
                for (preset, seed), st_list in sorted(steps_by_key.items()):
                    if self._wake.is_set():
                        break
                    tile = self._tiles.get(self._tile_key(preset, seed))
                    if tile is None:
                        continue
                    if not tile.paused:
                        min_gap = self.replay_delay_s / max(tile.speed, 0.25)
                        if (now - tile.last_advance_ts) >= min_gap:
                            nxt = next((s for s in st_list if int(s.get("step", 0)) > tile.applied_step), None)
                            if nxt is not None:
                                self._apply_step(tile, nxt)
                                tile.last_advance_ts = time.perf_counter()
                                did_work = True

                    drec = done_records.get((preset, seed))
                    if drec is not None:
                        if "error" in drec:
                            tile.status = "ERROR"
                            tile.reward = None
                            tile.core_pass = False
                            if tile.applied_step >= len(st_list):
                                tile.last_result_str = f"ERR: {clip_text(str(drec.get('error')), 160)}"
                        else:
                            tile.core_pass = drec.get("core_pass", drec.get("full_exact_pass"))
                            tile.reward = float(drec.get("full_reward", 0.0))
                            tile.stage_scores = drec.get("stage_scores")
                            tile.tp_str = f"{drec.get('tp', 0)}/{drec.get('total_hazards', 0)}"
                            tile.mitigated_str = "yes" if drec.get("mitigated") else "no"
                            if drec.get("full_exact_pass"):
                                tile.status = "EXACT_PASS"
                            elif drec.get("core_pass"):
                                tile.status = "CORE_PASS"
                            else:
                                tile.status = "FAIL"
                    elif tile.status in ("ERROR", "FAIL", "CORE_PASS", "EXACT_PASS"):
                        tile.status = "LIVE"
                        tile.reward = None
                        tile.core_pass = None

                self._publish_state()
                self._wake.wait(timeout=0.04 if did_work else 0.15)


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive live & replay 3D MuJoCo eval grid WebUI.")
    parser.add_argument("file", nargs="?", default=None, help="Initial JSONL log (defaults to newest non-empty log in logs/).")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--step-delay", type=float, default=0.35, help="Base delay (seconds) between replay steps at 1.0x speed.")
    args = parser.parse_args()

    configure_logging("WARNING")
    log_dir = Path(args.log_dir)
    if args.file:
        initial_log = Path(args.file)
    else:
        avail = list_available_logs(log_dir)
        if not avail:
            raise FileNotFoundError(f"No playable JSONL logs found in {log_dir}")
        initial_log = log_dir / avail[0]["name"]

    engine = GridEngine(log_dir, initial_log, width=args.width, height=args.height, replay_delay_s=args.step_delay)
    engine.start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a: Any) -> None:
            return

        def _write_bytes(self, data: bytes) -> None:
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def _send_json(self, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self._write_bytes(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = UI_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self._write_bytes(body)
                return
            if parsed.path == "/api/logs":
                self._send_json(list_available_logs(log_dir))
                return
            if parsed.path == "/api/state":
                self._send_json(engine.get_state())
                return
            if parsed.path.startswith("/api/tile/"):
                key = parsed.path[len("/api/tile/") :]
                det = engine.get_tile_detail(key)
                if det is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._send_json(det)
                return
            if parsed.path.startswith("/frame/") and parsed.path.endswith(".jpg"):
                key = parsed.path[len("/frame/") : -len(".jpg")]
                jpg = engine.get_frame(key)
                if jpg is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self._write_bytes(jpg)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self.send_error(HTTPStatus.BAD_REQUEST, str(exc))
                return

            if parsed.path == "/api/camera":
                fids: dict[str, int] = {}
                key = str(payload.get("key", "all"))
                if "show_labels" in payload:
                    fids = engine.set_show_labels(bool(payload["show_labels"]))
                if "mode" in payload:
                    fids = engine.set_camera_mode(key, str(payload["mode"]))
                if any(k in payload for k in ("azimuth", "elevation", "distance")):
                    fids = engine.set_camera(
                        key,
                        float(payload.get("azimuth", 90.0)),
                        float(payload.get("elevation", -58.0)),
                        float(payload.get("distance", 18.0)),
                        fast=bool(payload.get("fast", False)),
                    )
                self._send_json({"ok": True, "frame_ids": fids})
                return
            if parsed.path == "/api/select_log":
                ok = engine.select_log(str(payload.get("log_name", "")))
                self._send_json({"ok": ok})
                return
            if parsed.path == "/api/control":
                fids = engine.enqueue_control(payload, wait=True)
                self._send_json({"ok": True, "frame_ids": fids})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    class GridHTTPServer(ThreadingHTTPServer):
        request_queue_size = 64
        daemon_threads = True

    srv = GridHTTPServer((args.host, args.port), Handler)
    console.print(
        f"[bold cyan]FieldAudit-RL 3D Eval Inspector[/bold cyan]\n"
        f"  Open in browser: [bold green]http://{args.host}:{args.port}[/bold green]\n"
        f"  Initial log:     [cyan]{initial_log}[/cyan]\n"
        f"  Press Ctrl+C to stop."
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
