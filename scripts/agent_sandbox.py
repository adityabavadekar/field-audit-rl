"""Minimal plain-HTML interactive agent sandbox for FieldAudit-RL.

Play the environment as if you are the LLM agent:
- Start/reset episodes with custom task, seed, layout, map prior, battery, and fault settings.
- Pick any of the 16 tools with pre-filled editable indented JSON presets and run them live.
- Inspect indented tool output, the agent-facing observation text and per-turn token estimates.
- View live MuJoCo overview + robot first-person camera renders after every action.

Usage:
    uv run python scripts/agent_sandbox.py --port 8766
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
from PIL import Image

from fieldaudit import EnvConfig, FieldAuditEnv, configure_logging
from fieldaudit.agents.llm_agent import format_agent_obs_parts
from fieldaudit.agents.context import DEFAULT_POLICY, ContextPolicy, InspectionContext, tokens
from fieldaudit.prompts import SYSTEM_PROMPT
from fieldaudit.schemas import COMPLEX_LAYOUT_STYLES, TASK_FAMILIES, Observation, openai_tool_schemas
from fieldaudit.sim.perception import compute_camera_frustum


def _tool_presets(obs: Observation) -> dict[str, dict[str, Any]]:
    room = obs.pose.room_id
    next_room = next((r.room_id for r in obs.known_rooms if r.room_id != room), "R1")
    dock_id = obs.static_docks[0].dock_id if obs.static_docks else "dock_r0"
    return {
        "navigate_to (room)": {"tool": "navigate_to", "room": next_room, "speed_mode": "operating"},
        "navigate_to (x, y)": {"tool": "navigate_to", "x": round(obs.pose.x + 1.0, 2), "y": round(obs.pose.y, 2), "speed_mode": "restricted"},
        "wait": {"tool": "wait", "seconds": 2.0},
        "query_map (overview)": {"tool": "query_map", "action": "overview"},
        "query_map (expand)": {"tool": "query_map", "action": "expand", "targets": [room, "Zone_Process_Bays"]},
        "query_map (collapse)": {"tool": "query_map", "action": "collapse", "targets": [room]},
        "query_map (find)": {"tool": "query_map", "action": "find", "item_query": "dock"},
        "dock_and_charge": {"tool": "dock_and_charge", "dock_id": dock_id, "target_pct": 85},
        "scan_lidar": {"tool": "scan_lidar"},
        "capture_and_describe": {"tool": "capture_and_describe", "pan": 0.0, "tilt": -5.0, "zoom": 1.0, "spotlight": False},
        "scan_thermal": {"tool": "scan_thermal", "yaw_deg": 0.0},
        "scan_acoustic": {"tool": "scan_acoustic", "mode": "leak"},
        "sample_gas": {"tool": "sample_gas"},
        "operate_mechanism": {"tool": "operate_mechanism", "entity_id": "MV-100", "setting": 0.0},
        "run_diagnostics": {"tool": "run_diagnostics", "subsystem": "all"},
        "recover_subsystem": {"tool": "recover_subsystem", "subsystem": "thermal", "action": "tare"},
        "search_records": {"tool": "search_records", "query": "permit", "limit": 3},
        "read_record": {"tool": "read_record", "doc_id": "LOG-001"},
        "log_finding": {
            "tool": "log_finding",
            "asset": "HX-100",
            "room": room,
            "fault": "thermal_overload",
            "evidence": ["SCAN-001", "LOG-001"],
        },
        "log_limitation": {
            "tool": "log_limitation",
            "scope": room,
            "reason": "SENSOR_HARD_FAULT",
            "subsystem": "gas",
        },
        "submit_mission": {"tool": "submit_mission", "status": "COMPLETE", "summary": "Inspection complete."},
    }


class SandboxSession:
    """Thread-safe single-episode sandbox holding live MuJoCo env, history, and context-size accounting."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.env: FieldAuditEnv | None = None
        self.obs: Observation | None = None
        self.last_info: dict[str, Any] = {}
        self.config_dict: dict[str, Any] = {}
        self.seed: int = 42
        self.last_cam: dict[str, Any] = {"pan": 0.0, "tilt": -5.0, "zoom": 1.0, "spotlight": False}
        self.tool_schemas = openai_tool_schemas()
        self.tool_schemas_wire = json.dumps(self.tool_schemas, separators=(",", ":"))
        self.system_chars = len(SYSTEM_PROMPT)
        self.tools_chars = len(self.tool_schemas_wire)
        self.prefix_tokens = tokens(SYSTEM_PROMPT) + tokens(self.tool_schemas_wire)
        self.messages: list[dict[str, Any]] = []
        self.growth: list[dict[str, Any]] = []
        self.step_history: list[dict[str, Any]] = []
        self._ov_renderer: mujoco.Renderer | None = None
        self._fpv_renderer: mujoco.Renderer | None = None
        self.reset()

    def _close_renderers(self) -> None:
        for attr in ("_ov_renderer", "_fpv_renderer"):
            rend = getattr(self, attr, None)
            if rend is not None:
                try:
                    rend.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def reset(
        self,
        *,
        task_family: str = "shift_change_hindsight",
        seed: int = 42,
        layout_style: str = "grid",
        map_knowledge: str = "full",
        facility_size: int = 8,
        battery: float = 95.0,
        sensor_fault_probability: float = 0.35,
        compact_step: int = DEFAULT_POLICY.first_trigger_step,
        compact_interval: int = DEFAULT_POLICY.interval_steps,
        compact_recent: int = DEFAULT_POLICY.recent,
    ) -> dict[str, Any]:
        with self._lock:
            self._close_renderers()
            if self.env is not None:
                self.env.close()
            policy = ContextPolicy(
                first_trigger_step=int(compact_step),
                interval_steps=int(compact_interval),
                recent=int(compact_recent),
            )
            cfg = EnvConfig(
                task_family=task_family,  # type: ignore[arg-type]
                layout_style=layout_style,  # type: ignore[arg-type]
                map_knowledge=map_knowledge,  # type: ignore[arg-type]
                facility_size=max(6, min(16, int(facility_size))),
                battery=float(battery),
                sensor_fault_probability=max(0.0, min(1.0, float(sensor_fault_probability))),
                debug_markers=False,
            )
            self.env = FieldAuditEnv(config=cfg)
            obs, _ = self.env.reset(seed=int(seed))
            self.obs = obs
            self.last_info = {}
            self.seed = int(seed)
            self.config_dict = {
                "task_family": cfg.task_family,
                "seed": self.seed,
                "layout_style": cfg.layout_style,
                "map_knowledge": cfg.map_knowledge,
                "facility_size": cfg.facility_size,
                "battery": cfg.battery,
                "sensor_fault_probability": cfg.sensor_fault_probability,
                "compact_step": policy.first_trigger_step,
                "compact_interval": policy.interval_steps,
                "compact_recent": policy.recent,
            }
            self.last_cam = {"pan": 0.0, "tilt": -5.0, "zoom": 1.0, "spotlight": False}
            self.messages = []
            self.growth = []
            self.compaction_events: list[dict[str, Any]] = []
            self.step_history = []

            obs_body, obs_status = format_agent_obs_parts(obs)
            self.context = InspectionContext(policy)
            self.messages = self.context.observe(obs, obs_body, status_line=obs_status)
            obs_text = self.messages[-1]["content"]
            base_chars = self.system_chars + self.tools_chars
            tot_chars = base_chars + len(obs_text)
            self.growth.append(
                {
                    "step": 0,
                    "tool": "(reset)",
                    "compacted_turns": 0,
                    "compacted_total": 0,
                    "delta_chars": len(obs_text),
                    "delta_est_tokens": tokens(obs_text),
                    "total_chars": tot_chars,
                    "total_est_tokens": self.prefix_tokens + tokens(obs_text),
                }
            )
            return self._state_payload_unlocked()

    def step(self, raw_action: str) -> dict[str, Any]:
        with self._lock:
            if self.env is None or self.obs is None:
                raise RuntimeError("Environment not initialized.")
            if self.obs.done:
                return self._state_payload_unlocked(error="Episode already ended. Click Start / Reset Env.")

            try:
                parsed_req = json.loads(raw_action)
                act_wire = json.dumps(parsed_req, separators=(",", ":"))
            except json.JSONDecodeError:
                parsed_req = raw_action
                act_wire = raw_action

            if isinstance(parsed_req, dict) and parsed_req.get("tool") == "capture_and_describe":
                self.last_cam = {
                    "pan": float(parsed_req.get("pan", 0.0)),
                    "tilt": float(parsed_req.get("tilt", 0.0)),
                    "zoom": float(parsed_req.get("zoom", 1.0)),
                    "spotlight": bool(parsed_req.get("spotlight", False)),
                }

            obs, reward, terminated, truncated, info = self.env.step(raw_action)
            self.obs = obs
            self.last_info = info

            obs_body, obs_status = format_agent_obs_parts(obs)
            obs_text = f"{obs_body}\n{obs_status}" if obs_body else obs_status

            action = parsed_req if isinstance(parsed_req, dict) else {"tool": "invalid"}
            self.messages = self.context.observe(obs, obs_body, action, status_line=obs_status)
            compacted_n = self.context.last_batch
            compacted_total = self.context.cut
            hist_chars = sum(len(m["content"]) for m in self.messages)
            prev_total = self.growth[-1]["total_chars"]
            prev_tokens = self.growth[-1]["total_est_tokens"]
            total_tokens = self.prefix_tokens + sum(tokens(m["content"]) for m in self.messages)
            total_chars = self.system_chars + self.tools_chars + hist_chars
            delta_chars = total_chars - prev_total
            delta_tokens = total_tokens - prev_tokens
            if compacted_n > 0:
                self.compaction_events.append(
                    {
                        "step": obs.step,
                        "compacted_turns": compacted_n,
                        "compacted_total": compacted_total,
                        "message_count": len(self.messages),
                        "tokens_before": prev_tokens,
                        "tokens_after": total_tokens,
                        "delta_tokens": delta_tokens,
                    }
                )
            self.growth.append(
                {
                    "step": obs.step,
                    "tool": obs.last_tool or "invalid",
                    "ok": obs.last_tool_ok,
                    "compacted_turns": compacted_n,
                    "compacted_total": compacted_total,
                    "delta_chars": delta_chars,
                    "delta_est_tokens": delta_tokens,
                    "total_chars": total_chars,
                    "total_est_tokens": total_tokens,
                }
            )
            self.step_history.append(
                {
                    "step": obs.step,
                    "action": parsed_req,
                    "tool": obs.last_tool,
                    "ok": obs.last_tool_ok,
                    "compacted_turns": compacted_n,
                    "compacted_total": compacted_total,
                    "reward": round(float(reward), 4),
                    "terminated": terminated,
                    "truncated": truncated,
                    "result": obs.last_tool_result,
                    "obs": obs_text,
                }
            )
            return self._state_payload_unlocked()

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self._state_payload_unlocked()

    def _next_compaction_step(self) -> int:
        p = self.context.policy
        n = len(self.context._pending)
        step = max(n + 1, p.first_trigger_step)
        rem = (step - p.first_trigger_step) % p.interval_steps
        if rem:
            step += p.interval_steps - rem
        return step

    def _state_payload_unlocked(self, *, error: str | None = None) -> dict[str, Any]:
        assert self.obs is not None
        obs_text = self.messages[-1]["content"]
        base_chars = self.system_chars + self.tools_chars
        latest_g = self.growth[-1]
        verifier = self.last_info.get("verifier") if self.obs.done else None
        p = self.context.policy
        return {
            "error": error,
            "config": self.config_dict,
            "step": self.obs.step,
            "done": self.obs.done,
            "end_reason": self.last_info.get("end_reason"),
            "last_tool": self.obs.last_tool,
            "last_tool_ok": self.obs.last_tool_ok,
            "last_tool_result": self.obs.last_tool_result,
            "current_obs": obs_text,
            "presets": _tool_presets(self.obs),
            "last_cam": self.last_cam,
            "context_stats": {
                "system_prompt_chars": self.system_chars,
                "system_prompt_est_tokens": tokens(SYSTEM_PROMPT),
                "tool_schemas_chars": self.tools_chars,
                "tool_schemas_est_tokens": tokens(self.tool_schemas_wire),
                "base_prefix_chars": base_chars,
                "base_prefix_est_tokens": self.prefix_tokens,
                "message_count": len(self.messages),
                "last_delta_chars": latest_g["delta_chars"],
                "last_delta_est_tokens": latest_g["delta_est_tokens"],
                "total_context_chars": latest_g["total_chars"],
                "total_context_est_tokens": latest_g["total_est_tokens"],
                "compaction_policy": {
                    "first_trigger_step": p.first_trigger_step,
                    "interval_steps": p.interval_steps,
                    "recent": p.recent,
                },
                "compaction_count": len(self.compaction_events),
                "compacted_total": self.context.cut,
                "last_compacted_turns": self.context.last_batch,
                "next_compaction_step": self._next_compaction_step(),
                "compaction_events": self.compaction_events,
                "growth_per_step": self.growth,
            },
            "system_prompt": SYSTEM_PROMPT,
            "tool_schemas": self.tool_schemas,
            "messages": self.messages,
            "step_history": self.step_history,
            "verifier": verifier,
        }

    def render_overview_png(self, width: int = 560, height: int = 420) -> bytes:
        with self._lock:
            assert self.env is not None and self.env.model is not None and self.env.data is not None and self.env.world is not None
            if self._ov_renderer is None:
                self._ov_renderer = mujoco.Renderer(self.env.model, height=height, width=width)
            xs = [r.center_x for r in self.env.world.rooms]
            ys = [r.center_y for r in self.env.world.rooms]
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            span = max(max(xs) - min(xs), max(ys) - min(ys), 6.0)
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [cx, cy, 0.2]
            cam.distance = max(12.0, span * 1.45)
            cam.azimuth = 90.0
            cam.elevation = -60.0
            self._ov_renderer.update_scene(self.env.data, camera=cam)
            rgb = self._ov_renderer.render()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            return buf.getvalue()

    def render_fpv_png(
        self,
        *,
        pan: float | None = None,
        tilt: float | None = None,
        zoom: float | None = None,
        spotlight: bool | None = None,
        width: int = 560,
        height: int = 420,
    ) -> bytes:
        with self._lock:
            assert self.env is not None and self.env.model is not None and self.env.data is not None and self.env.controller is not None and self.env.world is not None
            p = self.last_cam["pan"] if pan is None else pan
            t = self.last_cam["tilt"] if tilt is None else tilt
            z = self.last_cam["zoom"] if zoom is None else zoom
            sp = self.last_cam["spotlight"] if spotlight is None else spotlight

            c = self.env.controller
            rx, ry, _ = c._true_xy_yaw()
            rid = self.env.world.room_at(rx, ry)
            rm = self.env.world.room_map[rid]
            lights_on = any(
                m.room_id == rid and m.mechanism_type == "light" and c.mechanism_states[m.entity_id] == "on"
                for m in self.env.world.mechanisms
            )
            dark_unlit = rm.is_dark and not sp and not lights_on

            frustum = compute_camera_frustum(c, pan_deg=p, tilt_deg=t, zoom=z, image_width=width, image_height=height)
            orig_ld = self.env.model.light_diffuse.copy()
            orig_hd = self.env.model.vis.headlight.diffuse.copy()
            orig_ha = self.env.model.vis.headlight.ambient.copy()
            orig_fovy = float(self.env.model.vis.global_.fovy)
            try:
                if dark_unlit:
                    self.env.model.light_diffuse[:] = 0.02
                    self.env.model.vis.headlight.diffuse[:] = [0.02, 0.02, 0.03]
                    self.env.model.vis.headlight.ambient[:] = [0.015, 0.015, 0.02]
                elif sp:
                    self.env.model.light_diffuse[:] = 0.22
                    self.env.model.vis.headlight.diffuse[:] = [0.95, 0.95, 0.88]
                    self.env.model.vis.headlight.ambient[:] = [0.10, 0.11, 0.13]
                self.env.model.vis.global_.fovy = frustum.vfov_deg

                if self._fpv_renderer is None:
                    self._fpv_renderer = mujoco.Renderer(self.env.model, height=height, width=width)
                    self._fpv_renderer._scene_option.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                look_d = 2.0
                cam.lookat[:] = [
                    frustum.eye_x + look_d * math.cos(frustum.tilt_rad) * math.cos(frustum.pan_world_rad),
                    frustum.eye_y + look_d * math.cos(frustum.tilt_rad) * math.sin(frustum.pan_world_rad),
                    frustum.eye_z + look_d * math.sin(frustum.tilt_rad),
                ]
                cam.distance = look_d
                cam.azimuth = math.degrees(frustum.pan_world_rad)
                cam.elevation = math.degrees(frustum.tilt_rad)
                self._fpv_renderer.update_scene(self.env.data, camera=cam)
                rgb = self._fpv_renderer.render()
            finally:
                self.env.model.light_diffuse[:] = orig_ld
                self.env.model.vis.headlight.diffuse[:] = orig_hd
                self.env.model.vis.headlight.ambient[:] = orig_ha
                self.env.model.vis.global_.fovy = orig_fovy

            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            return buf.getvalue()


def _build_html() -> str:
    task_opts = "".join(f"<option value='{t}'>{t}</option>" for t in TASK_FAMILIES)
    layout_opts = "".join(
        f"<option value='{l}'>{l}</option>" for l in ("grid", "random", *COMPLEX_LAYOUT_STYLES)
    )
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>FieldAudit-RL Agent Sandbox</title>
</head>
<body>
<h2>FieldAudit-RL — Interactive Agent Sandbox</h2>

<fieldset>
  <legend><b>1. Start / Reset Environment</b></legend>
  Task: <select id="cfg_task">{task_opts}</select>
  Seed: <input id="cfg_seed" type="number" value="42" size="6">
  Layout: <select id="cfg_layout">{layout_opts}</select>
  Map prior:
  <select id="cfg_map">
    <option value="full">full</option>
    <option value="partial">partial</option>
    <option value="unmapped">unmapped</option>
  </select>
  Rooms: <input id="cfg_size" type="number" value="8" min="6" max="16" size="4">
  Battery: <input id="cfg_batt" type="number" value="95" min="20" max="150" size="5">
  Fault prob: <input id="cfg_fault" type="number" value="0.35" min="0" max="1" step="0.05" size="5">
  Compact @ step: <input id="cfg_cstep" type="number" value="35" min="2" max="200" size="4">
  Every: <input id="cfg_cint" type="number" value="10" min="1" max="100" size="4">
  Recent: <input id="cfg_crec" type="number" value="10" min="1" max="100" size="4">
  <button onclick="resetEnv()">Start / Reset Env</button>
</fieldset>

<br>

<table border="1" cellpadding="6" cellspacing="0" width="100%">
  <tr>
    <th width="50%">Live Overview</th>
    <th width="50%">Live Robot Camera (FPV) <span id="cam_label"></span></th>
  </tr>
  <tr>
    <td align="center"><img id="img_ov" width="520" alt="overview"></td>
    <td align="center"><img id="img_fpv" width="520" alt="fpv"></td>
  </tr>
</table>

<br>

<fieldset>
  <legend><b>2. Model Context Growth &amp; Deterministic Compaction (You = Agent)</b></legend>
  <div id="ctx_summary">Loading...</div>
  <div id="compact_banner" style="display:none;margin:6px 0;padding:6px;border:1px solid #b45309;background:#fef3c7;color:#78350f;font-family:monospace"></div>
  <details id="compact_events_wrap" style="display:none">
    <summary><b>Compaction Events (<span id="compact_events_count">0</span>)</b></summary>
    <pre id="compact_events_table"></pre>
  </details>
  <details>
    <summary>Per-step context growth table</summary>
    <pre id="ctx_growth_table"></pre>
  </details>
  <details>
    <summary>Full model input conversation (System Prompt + Tool Schemas + Compacted Turns)</summary>
    <h4>System Prompt</h4>
    <pre id="sys_prompt" style="white-space:pre-wrap"></pre>
    <details>
      <summary>Native Tool Schemas (16 tools)</summary>
      <pre id="tool_schemas" style="white-space:pre-wrap"></pre>
    </details>
    <h4>Conversation Messages</h4>
    <pre id="full_messages" style="white-space:pre-wrap"></pre>
  </details>
</fieldset>

<br>

<fieldset>
  <legend><b>3. Run a Tool (Pre-entered Editable Presets)</b></legend>
  <div>Preset: <select id="preset_select" onchange="applyPreset()"></select></div>
  <div id="preset_buttons" style="margin:6px 0"></div>
  <textarea id="tool_json" rows="9" cols="96" style="font-family:monospace"></textarea><br>
  <button id="run_btn" onclick="runTool()"><b>Run Tool</b> (Ctrl+Enter)</button>
  <span id="status_msg"></span>
</fieldset>

<br>

<table border="1" cellpadding="8" cellspacing="0" width="100%">
  <tr>
    <th width="50%">Last Tool Output <span id="last_tool_hdr"></span></th>
    <th width="50%">Current Observation Sent to Model (Plain-Text Template)</th>
  </tr>
  <tr>
    <td valign="top">
      <div id="capture_text_wrap" style="display:none">
        <b>capture_and_describe plain-text observation:</b>
        <pre id="capture_text" style="white-space:pre-wrap"></pre>
        <hr>
      </div>
      <pre id="last_tool_out" style="white-space:pre-wrap"></pre>
    </td>
    <td valign="top">
      <pre id="current_obs" style="white-space:pre-wrap"></pre>
    </td>
  </tr>
</table>

<div id="verifier_wrap" style="display:none">
  <br>
  <fieldset>
    <legend><b>Episode Finished — Final Verifier Breakdown</b></legend>
    <pre id="verifier_out" style="white-space:pre-wrap"></pre>
  </fieldset>
</div>

<br>

<details>
  <summary><b>Step History (<span id="hist_count">0</span> steps)</b></summary>
  <div id="step_history"></div>
</details>

<script>
let STATE = null;
let CURRENT_PRESET = null;

function esc(s) {{
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}}

function refreshImages(step, cam) {{
  const nonce = Date.now();
  document.getElementById("img_ov").src = `/render/overview.png?step=${{step}}&n=${{nonce}}`;
  const q = new URLSearchParams({{
    step: String(step),
    pan: String(cam.pan ?? 0),
    tilt: String(cam.tilt ?? -5),
    zoom: String(cam.zoom ?? 1),
    spotlight: cam.spotlight ? "1" : "0",
    n: String(nonce),
  }});
  document.getElementById("img_fpv").src = `/render/fpv.png?${{q.toString()}}`;
  document.getElementById("cam_label").textContent = `(pan=${{cam.pan}}, tilt=${{cam.tilt}}, zoom=${{cam.zoom}}, spotlight=${{cam.spotlight}})`;
}}

function selectPreset(name) {{
  if (!STATE || !STATE.presets[name]) return;
  CURRENT_PRESET = name;
  document.getElementById("preset_select").value = name;
  document.getElementById("tool_json").value = JSON.stringify(STATE.presets[name], null, 2);
}}

function applyPreset() {{
  selectPreset(document.getElementById("preset_select").value);
}}

function renderState(data) {{
  STATE = data;
  const errEl = document.getElementById("status_msg");
  errEl.textContent = data.error ? (" " + data.error) : (data.done ? ` Episode done (${{data.end_reason}})` : ` Step ${{data.step}} ready`);

  // Populate presets
  const sel = document.getElementById("preset_select");
  const btns = document.getElementById("preset_buttons");
  const names = Object.keys(data.presets || {{}});
  sel.innerHTML = names.map(n => `<option value="${{esc(n)}}">${{esc(n)}}</option>`).join("");
  btns.innerHTML = names.map(n => `<button type="button" onclick="selectPreset('${{n.replace(/'/g, "\\\\'")}}')">${{esc(n)}}</button> `).join("");
  if (!CURRENT_PRESET || !data.presets[CURRENT_PRESET]) {{
    selectPreset("query_map (expand)");
  }} else {{
    sel.value = CURRENT_PRESET;
  }}

  // Context growth summary & compaction status
  const cs = data.context_stats;
  const pol = cs.compaction_policy || {{first_trigger_step: 35, interval_steps: 10, recent: 10}};
  document.getElementById("ctx_summary").innerHTML =
    `<b>Total model input:</b> ${{cs.total_context_chars.toLocaleString()}} chars (~${{cs.total_context_est_tokens.toLocaleString()}} est tokens) ` +
    `| <b>Last turn delta:</b> ${{cs.last_delta_chars.toLocaleString()}} chars (${{cs.last_delta_est_tokens.toLocaleString()}} tokens) ` +
    `| <b>Base prefix (sys + 16 tools):</b> ${{cs.base_prefix_chars.toLocaleString()}} chars (~${{cs.base_prefix_est_tokens.toLocaleString()}} tokens) ` +
    `| <b>Messages:</b> ${{cs.message_count}}<br>` +
    `<b>Compaction:</b> ${{cs.compaction_count}} event(s), ${{cs.compacted_total}} turn(s) compacted ` +
    `| <b>Policy:</b> trigger @ step ${{pol.first_trigger_step}}, every ${{pol.interval_steps}}, keep ${{pol.recent}} recent ` +
    `| <b>Next trigger:</b> step ${{cs.next_compaction_step}}`;

  const cBanner = document.getElementById("compact_banner");
  if (cs.last_compacted_turns > 0) {{
    cBanner.style.display = "block";
    cBanner.textContent = `COMPACTION TRIGGERED AT STEP ${{data.step}}: compacted ${{cs.last_compacted_turns}} turn(s) (${{cs.compacted_total}} total compacted, delta ${{cs.last_delta_est_tokens}} est tokens). KV cache remains append-only until step ${{cs.next_compaction_step}}.`;
  }} else {{
    cBanner.style.display = "none";
  }}

  const cEvents = cs.compaction_events || [];
  const cWrap = document.getElementById("compact_events_wrap");
  if (cEvents.length > 0) {{
    cWrap.style.display = "block";
    document.getElementById("compact_events_count").textContent = String(cEvents.length);
    const evRows = ["step | compacted | total_compacted | msgs | tok_before | tok_after | delta_tok"];
    evRows.push(   "-----+-----------+-----------------+------+------------+-----------+----------");
    for (const ev of cEvents) {{
      evRows.push(
        `${{String(ev.step).padStart(4)}} | ${{String(ev.compacted_turns).padStart(9)}} | ` +
        `${{String(ev.compacted_total).padStart(15)}} | ${{String(ev.message_count).padStart(4)}} | ` +
        `${{String(ev.tokens_before).padStart(10)}} | ${{String(ev.tokens_after).padStart(9)}} | ` +
        `${{String(ev.delta_tokens).padStart(9)}}`
      );
    }}
    document.getElementById("compact_events_table").textContent = evRows.join("\\n");
  }} else {{
    cWrap.style.display = "none";
  }}

  const rows = ["step | tool                  | ok    | compact | +chars | +tok  | total_chars | total_tok"];
  rows.push(   "-----+-----------------------+-------+---------+--------+-------+-------------+----------");
  for (const g of cs.growth_per_step) {{
    const okS = g.ok === undefined ? "  -  " : (g.ok ? " OK  " : " ERR ");
    const cmpS = g.compacted_turns > 0 ? (`-${{g.compacted_turns}}t`).padStart(7) : "   -   ";
    rows.push(
      `${{String(g.step).padStart(4)}} | ${{String(g.tool).padEnd(21)}} | ${{okS}} | ${{cmpS}} | ` +
      `${{String(g.delta_chars).padStart(6)}} | ${{String(g.delta_est_tokens).padStart(5)}} | ` +
      `${{String(g.total_chars).padStart(11)}} | ${{String(g.total_est_tokens).padStart(9)}}`
    );
  }}
  document.getElementById("ctx_growth_table").textContent = rows.join("\\n");
  document.getElementById("sys_prompt").textContent = data.system_prompt;
  document.getElementById("tool_schemas").textContent = JSON.stringify(data.tool_schemas, null, 2);
  const cutBoundary = 2 * (cs.compacted_total || 0);
  const msgBlocks = (data.messages || []).map((m, i) => {{
    const tag = i === 0 ? "OPENING" : (i <= cutBoundary ? "COMPACTED STUB" : "VERBATIM");
    if (m.tool_call !== undefined) {{
      return `[${{i}} | ${{tag}}] ASSISTANT tool_call:\\n${{JSON.stringify(m.tool_call, null, 2)}}`;
    }}
    return `[${{i}} | ${{tag}}] ${{String(m.role || "").toUpperCase()}}:\\n${{m.content}}`;
  }});
  document.getElementById("full_messages").textContent = msgBlocks.join("\\n\\n---\\n\\n");

  // Last tool output + current observation
  document.getElementById("last_tool_hdr").textContent = data.last_tool
    ? `(${{data.last_tool}} — ${{data.last_tool_ok ? "OK" : "FAIL"}})`
    : "(none yet)";
  document.getElementById("last_tool_out").textContent = JSON.stringify(data.last_tool_result || {{}}, null, 2);

  const capWrap = document.getElementById("capture_text_wrap");
  if (data.last_tool === "capture_and_describe" && data.last_tool_result && data.last_tool_result.observation) {{
    capWrap.style.display = "block";
    document.getElementById("capture_text").textContent = data.last_tool_result.observation;
  }} else {{
    capWrap.style.display = "none";
  }}

  document.getElementById("current_obs").textContent = typeof data.current_obs === "string"
    ? data.current_obs
    : JSON.stringify(data.current_obs, null, 2);

  // Verifier breakdown
  const vw = document.getElementById("verifier_wrap");
  if (data.verifier) {{
    vw.style.display = "block";
    document.getElementById("verifier_out").textContent = JSON.stringify(data.verifier, null, 2);
  }} else {{
    vw.style.display = "none";
  }}

  // Step history
  document.getElementById("hist_count").textContent = String((data.step_history || []).length);
  document.getElementById("step_history").innerHTML = (data.step_history || []).slice().reverse().map(h =>
    `<details><summary>Step ${{h.step}} — ${{esc(h.tool)}} [${{h.ok ? "OK" : "ERR"}}]` +
    `${{h.compacted_turns > 0 ? ` [COMPACTED ${{h.compacted_turns}}t -> ${{h.compacted_total}} total]` : ""}} reward=${{h.reward}}</summary>` +
    `<b>Action:</b><pre style="white-space:pre-wrap">${{esc(JSON.stringify(h.action, null, 2))}}</pre>` +
    `<b>Result:</b><pre style="white-space:pre-wrap">${{esc(JSON.stringify(h.result, null, 2))}}</pre>` +
    `</details>`
  ).join("");

  document.getElementById("run_btn").disabled = Boolean(data.done);
  refreshImages(data.step, data.last_cam || {{}});
}}

async function loadState() {{
  const r = await fetch("/api/state");
  renderState(await r.json());
}}

async function resetEnv() {{
  document.getElementById("status_msg").textContent = " Resetting...";
  const body = {{
    task_family: document.getElementById("cfg_task").value,
    seed: Number(document.getElementById("cfg_seed").value),
    layout_style: document.getElementById("cfg_layout").value,
    map_knowledge: document.getElementById("cfg_map").value,
    facility_size: Number(document.getElementById("cfg_size").value),
    battery: Number(document.getElementById("cfg_batt").value),
    sensor_fault_probability: Number(document.getElementById("cfg_fault").value),
    compact_step: Number(document.getElementById("cfg_cstep").value),
    compact_interval: Number(document.getElementById("cfg_cint").value),
    compact_recent: Number(document.getElementById("cfg_crec").value),
  }};
  CURRENT_PRESET = null;
  const r = await fetch("/api/reset", {{
    method: "POST",
    headers: {{"Content-Type": "application/json"}},
    body: JSON.stringify(body),
  }});
  renderState(await r.json());
}}

async function runTool() {{
  const raw = document.getElementById("tool_json").value;
  document.getElementById("status_msg").textContent = " Running...";
  const r = await fetch("/api/step", {{
    method: "POST",
    headers: {{"Content-Type": "application/json"}},
    body: JSON.stringify({{action: raw}}),
  }});
  renderState(await r.json());
}}

document.getElementById("tool_json").addEventListener("keydown", (e) => {{
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {{
    e.preventDefault();
    runTool();
  }}
}});

loadState();
</script>
</body>
</html>
"""


def make_handler(session: SandboxSession) -> type[BaseHTTPRequestHandler]:
    html_bytes = _build_html().encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", html_bytes)
                return
            if parsed.path == "/api/state":
                body = json.dumps(session.get_state(), ensure_ascii=False).encode("utf-8")
                self._send(HTTPStatus.OK, "application/json; charset=utf-8", body)
                return
            if parsed.path == "/render/overview.png":
                self._send(HTTPStatus.OK, "image/png", session.render_overview_png())
                return
            if parsed.path == "/render/fpv.png":
                qs = parse_qs(parsed.query)
                pan = float(qs["pan"][0]) if "pan" in qs else None
                tilt = float(qs["tilt"][0]) if "tilt" in qs else None
                zoom = float(qs["zoom"][0]) if "zoom" in qs else None
                sp = (qs["spotlight"][0] == "1") if "spotlight" in qs else None
                self._send(
                    HTTPStatus.OK,
                    "image/png",
                    session.render_fpv_png(pan=pan, tilt=tilt, zoom=zoom, spotlight=sp),
                )
                return
            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/reset":
                    data = session.reset(
                        task_family=str(body.get("task_family", "shift_change_hindsight")),
                        seed=int(body.get("seed", 42)),
                        layout_style=str(body.get("layout_style", "grid")),
                        map_knowledge=str(body.get("map_knowledge", "full")),
                        facility_size=int(body.get("facility_size", 8)),
                        battery=float(body.get("battery", 95.0)),
                        sensor_fault_probability=float(body.get("sensor_fault_probability", 0.35)),
                        compact_step=int(body.get("compact_step", DEFAULT_POLICY.first_trigger_step)),
                        compact_interval=int(body.get("compact_interval", DEFAULT_POLICY.interval_steps)),
                        compact_recent=int(body.get("compact_recent", DEFAULT_POLICY.recent)),
                    )
                    self._send(HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))
                    return
                if parsed.path == "/api/step":
                    data = session.step(str(body.get("action", "")))
                    self._send(HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))
                    return
                self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")
            except Exception as exc:
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self._send(HTTPStatus.BAD_REQUEST, "application/json; charset=utf-8", err)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal plain-HTML interactive agent sandbox for FieldAudit-RL.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    configure_logging("WARNING")
    session = SandboxSession()
    srv = HTTPServer((args.host, args.port), make_handler(session))
    print(f"FieldAudit-RL Agent Sandbox running at http://{args.host}:{args.port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session._close_renderers()
        if session.env is not None:
            session.env.close()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
