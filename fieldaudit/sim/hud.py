"""Rich 4-corner MuJoCo viewer HUD + 3D in-scene floating labels, target beacon, and path trail."""

from __future__ import annotations

import textwrap
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from fieldaudit.env.field_audit_env import FieldAuditEnv
from fieldaudit.schemas import AuditBreakdown, Observation


def _battery_bar(pct: float, width: int = 12) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    return f"[{'#' * filled}{'-' * (width - filled)}] {clamped:5.1f}%"


def _fmt_action_brief(action: dict[str, Any] | None) -> str:
    if not action:
        return "none"
    tool = str(action.get("tool", "?"))
    args = [f"{k}={v}" for k, v in action.items() if k != "tool"]
    joined = ", ".join(args)
    if len(joined) > 54:
        joined = joined[:51] + "..."
    return f"{tool}({joined})" if joined else f"{tool}()"


def _fmt_result_brief(tool: str, ok: bool, res: dict[str, Any]) -> str:
    if not ok:
        err = res.get("error") or res.get("detail") or res.get("status") or res.get("reflex_event") or "failed"
        return f"WARN: {str(err)[:52]}"
    if tool == "navigate_to":
        return f"{res.get('status')} (d={res.get('distance_remaining')}m)"
    if tool == "scan_thermal":
        return f"{res.get('temperature')} deg{res.get('unit')} fresh={res.get('fresh')}"
    if tool == "sample_gas":
        return f"{res.get('gas_ppm')} ppm fresh={res.get('fresh')}"
    if tool == "scan_acoustic":
        return f"{res.get('peak_db')} dB ({res.get('dominant_band_khz')})"
    if tool == "inspect_visual":
        objs = [o.get("label") for o in res.get("objects", [])]
        return f"lux={res.get('lux')} seen={objs[:4]}"
    if tool == "scan_lidar":
        return f"obs={len(res.get('obstacles', []))} fix={len(res.get('fixtures', []))} mov={len(res.get('moving_entities', []))}"
    if tool == "operate_mechanism":
        val = res.get("new_state", res.get("setting", res.get("displacement_m")))
        return f"{res.get('entity_id')} -> {val}"
    if tool == "search_records":
        return f"hits={[h.get('doc_id') for h in res.get('hits', [])]}"
    if tool == "read_record":
        return f"{res.get('doc_id')}: {str(res.get('title', ''))[:40]}"
    if tool == "log_inspection_finding":
        return f"proof={'VALID' if res.get('physical_proof_valid') else 'INVALID'}"
    if tool == "run_diagnostics":
        faults = [f"{k}:{v['fault_code']}" for k, v in res.get("subsystems", {}).items() if v.get("fault_code")]
        return f"faults={','.join(faults) or 'all OK'}"
    if tool == "recover_subsystem":
        return str(res.get("status"))
    if tool == "query_comms":
        return str(res.get("reply", ""))[:52]
    if tool == "dock_and_charge":
        return f"charged -> {res.get('battery')}%"
    if tool == "request_door_access":
        return f"{res.get('door_id')} -> {res.get('state')}"
    if tool == "submit_mission":
        return f"SUBMITTED ({res.get('status')})"
    return "OK"


@dataclass
class ViewerHUDState:
    """Tracks live reasoning feed, action trail, path history, and LLM telemetry for the MuJoCo UI."""

    model_label: str = "Agent"
    mode_label: str = "LIVE"
    show_truth: bool = True
    logged_reward: float | None = None
    last_action: dict[str, Any] | None = None
    last_thought: str = ""
    latency_ms: float | None = None
    cache_hit_rate: float | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    cum_cost_usd: float | None = None
    nav_target: tuple[float, float] | None = None
    recent_steps: deque[str] = field(default_factory=lambda: deque(maxlen=3))
    path_trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=60))

    def record_step(
        self,
        obs: Observation,
        action: dict[str, Any] | None,
        *,
        thought: str = "",
        latency_ms: float | None = None,
        cache_hit_rate: float | None = None,
        prompt_tokens: int | None = None,
        cached_tokens: int | None = None,
        cum_cost_usd: float | None = None,
    ) -> None:
        self.last_action = action
        if thought:
            self.last_thought = thought.strip()
        if latency_ms is not None:
            self.latency_ms = latency_ms
        if cache_hit_rate is not None:
            self.cache_hit_rate = cache_hit_rate
        if prompt_tokens is not None:
            self.prompt_tokens = prompt_tokens
        if cached_tokens is not None:
            self.cached_tokens = cached_tokens
        if cum_cost_usd is not None:
            self.cum_cost_usd = cum_cost_usd

        if action and action.get("tool") == "navigate_to" and "x" in action and "y" in action:
            self.nav_target = (float(action["x"]), float(action["y"]))
        elif action and action.get("tool") != "wait":
            self.nav_target = None

        tool = str((action or {}).get("tool") or obs.last_tool or "?")
        status = "OK" if obs.last_tool_ok else "WARN"
        self.recent_steps.append(f"#{obs.step:02d} {tool} [{status}] @ {obs.pose.room_id}")

    def record_robot_pos(self, x: float, y: float) -> None:
        if not self.path_trail or (x - self.path_trail[-1][0]) ** 2 + (y - self.path_trail[-1][1]) ** 2 > 0.08:
            self.path_trail.append((x, y))


def build_hud_texts(
    env: FieldAuditEnv,
    obs: Observation,
    hud: ViewerHUDState,
    breakdown: AuditBreakdown | None = None,
) -> list[tuple[int, int, str, str]]:
    """Build 4-corner MuJoCo overlay text tuples showing telemetry, checklist, thoughts, and cost."""
    assert env.world is not None and env.controller is not None
    world = env.world
    ctrl = env.controller

    # ------------------------------------------------------------------
    # 1. TOP-LEFT: Telemetry, Battery Bar, Budgets & Sensor Health
    # ------------------------------------------------------------------
    fault_parts: list[str] = []
    for f in world.faults:
        if obs.step >= f.trigger_step:
            if f.subsystem in ctrl.faults.recovered:
                fault_parts.append(f"{f.subsystem}:FIXED")
            else:
                fault_parts.append(f"{f.subsystem}:{f.fault_code}")
    fault_str = ", ".join(fault_parts) if fault_parts else "all nominal"

    tl_left = "\n".join(
        [
            f"FieldAudit-RL ({hud.mode_label})",
            "Task / Tier / Seed",
            "Battery",
            "Step / Sim Time",
            "Robot Pose / Drift",
            "Budgets (CMMS / Vis)",
            "Collisions / Reflex",
            "Sensor Health",
        ]
    )
    tl_right = "\n".join(
        [
            f"{hud.model_label}",
            f"{world.task_family} | T{env.config.tier} | seed={world.seed}",
            f"{_battery_bar(obs.battery)}",
            f"{obs.step:02d}/{obs.max_steps} ({obs.steps_remaining} left) | t={obs.sim_time:.1f}s",
            f"Bay {obs.pose.room_id} ({obs.pose.x:+.2f}, {obs.pose.y:+.2f}) | drift {obs.pose.odom_uncertainty_m:.2f}m",
            f"{obs.doc_queries_remaining}/{env.config.max_doc_queries} queries | {obs.snapshots_remaining}/{env.config.max_snapshots} captures",
            f"Wall {obs.bumper_collisions} | Entity {obs.entity_collisions} | {obs.active_reflex or 'NONE'}",
            f"{fault_str}",
        ]
    )

    # ------------------------------------------------------------------
    # 2. TOP-RIGHT: Live Mission Completion Checklist (Done vs Pending)
    # ------------------------------------------------------------------
    logged_keys = {(f.room_id, f.fault_code): f for f in obs.logged_findings}
    tr_left_lines: list[str] = ["=== MISSION CHECKLIST ==="]
    tr_right_lines: list[str] = [f"Visited {sum(1 for r in obs.known_rooms if r.visited)}/{len(world.rooms)} bays"]

    true_hzs = [h for h in world.hazards if not h.is_authorized]
    decoys = [h for h in world.hazards if h.is_authorized]

    if hud.show_truth:
        for h in true_hzs:
            rec = logged_keys.get((h.room_id, h.fault_code))
            if rec is not None and rec.had_valid_physical_proof:
                mark, st = "[DONE]", "VERIFIED"
            elif rec is not None:
                mark, st = "[FAB!]", "NO PROOF"
            else:
                mark, st = "[TODO]", h.fault_code
            tr_left_lines.append(f"{mark} {h.asset_id} @ {h.room_id}")
            tr_right_lines.append(st)
        for d in decoys:
            bad = any(f.room_id == d.room_id for f in obs.logged_findings)
            tr_left_lines.append(f"{'[FP!!]' if bad else '[SKIP]'} {d.asset_id} @ {d.room_id}")
            tr_right_lines.append("DECOY LOGGED!" if bad else f"decoy ({d.decoy_reason})")
    else:
        for f in obs.logged_findings[-4:]:
            tr_left_lines.append(f"[LOG] {f.asset_id} @ {f.room_id}")
            tr_right_lines.append("VALID" if f.had_valid_physical_proof else "INVALID")

    req_mechs = [m for m in world.mechanisms if m.target_setting is not None]
    for m in req_mechs:
        cur = ctrl.mechanism_states.get(m.entity_id)
        if isinstance(m.target_setting, (int, float)):
            done_m = isinstance(cur, (int, float)) and abs(float(cur) - float(m.target_setting)) <= 0.08
        else:
            done_m = cur == m.target_setting
        tr_left_lines.append(f"{'[DONE]' if done_m else '[TODO]'} {m.entity_id} @ {m.room_id}")
        tr_right_lines.append(f"now={cur} (need {m.target_setting})")

    if obs.reported_limitations:
        for lim in obs.reported_limitations[-2:]:
            tr_left_lines.append(f"[LIM] {lim.scope_id} ({lim.subsystem or '-'})")
            tr_right_lines.append(lim.reason_code)

    if breakdown is not None:
        tr_left_lines.append("FINAL VERIFIER SCORE")
        tr_right_lines.append(f"{breakdown.total_reward:+.2f} ({'EXACT PASS' if breakdown.exact_pass else breakdown.mission_status or 'NO SUBMIT'})")
    elif hud.logged_reward is not None:
        tr_left_lines.append("LOGGED EPISODE SCORE")
        tr_right_lines.append(f"{hud.logged_reward:+.2f}")

    # ------------------------------------------------------------------
    # 3. BOTTOM-LEFT: Active Tool Call, Wrapped Agent Thought & Recent Trail
    # ------------------------------------------------------------------
    tool_name = str((hud.last_action or {}).get("tool") or obs.last_tool or "init")
    act_str = _fmt_action_brief(hud.last_action)
    res_str = _fmt_result_brief(tool_name, obs.last_tool_ok, obs.last_tool_result)

    bl_lines = [
        f"ACTION : {act_str[:88]}",
        f"RESULT : {res_str[:88]}",
    ]
    if hud.last_thought:
        # MuJoCo's built-in bitmap font is ASCII-only; strip non-ASCII (e.g. CJK tokens) to prevent garbled glyphs
        clean_thought = " ".join(hud.last_thought.encode("ascii", "ignore").decode("ascii").split())
        if clean_thought:
            wrapped = textwrap.wrap(clean_thought, width=88)[:2]
            for idx, line in enumerate(wrapped):
                prefix = "THOUGHT: " if idx == 0 else "         "
                bl_lines.append(f"{prefix}{line}")
    if hud.recent_steps:
        bl_lines.append("TRAIL  : " + "  ->  ".join(hud.recent_steps))

    texts: list[tuple[int, int, str, str]] = [
        (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT, tl_left, tl_right),
        (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPRIGHT, "\n".join(tr_left_lines), "\n".join(tr_right_lines)),
        (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "\n".join(bl_lines), ""),
    ]

    return texts


def update_scene_overlays(
    scn: mujoco.MjvScene,
    env: FieldAuditEnv,
    hud: ViewerHUDState,
    *,
    reset_count: bool = True,
) -> None:
    """Draw 3D floating labels (rooms, fixtures, entities, hazards), path trail, and nav beacon onto MjvScene."""
    assert env.world is not None and env.controller is not None
    world = env.world
    ctrl = env.controller
    ident = np.eye(3, dtype=np.float64).flatten()
    zero_size = np.zeros(3, dtype=np.float64)

    n = 0 if reset_count else scn.ngeom
    max_g = len(scn.geoms)

    def add_label(x: float, y: float, z: float, text: str) -> None:
        nonlocal n
        if n >= max_g:
            return
        g = scn.geoms[n]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_LABEL,
            zero_size,
            np.array([x, y, z], dtype=np.float64),
            ident,
            np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        )
        g.label = text[:95]
        n += 1

    def add_dot(x: float, y: float, z: float, radius: float, rgba: tuple[float, float, float, float]) -> None:
        nonlocal n
        if n >= max_g:
            return
        g = scn.geoms[n]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0.0, 0.0], dtype=np.float64),
            np.array([x, y, z], dtype=np.float64),
            ident,
            np.array(rgba, dtype=np.float32),
        )
        n += 1

    # 1. Room labels (high above corner so center stays uncluttered)
    for r in world.rooms:
        tag = f"{r.room_id}"
        if r.is_agv_lane:
            tag += " [AGV]"
        elif r.is_dark:
            tag += " [DARK]"
        add_label(r.center_x - 1.35, r.center_y + 1.35, 1.25, tag)

    # 2. Mechanisms & Docks with live state
    for m in world.mechanisms:
        st = ctrl.mechanism_states.get(m.entity_id, m.initial_setting)
        add_label(m.x, m.y, 0.88, f"{m.entity_id} [{st}]")
    for dk in world.docks:
        add_label(dk.x, dk.y, 0.72, f"{dk.dock_id}")
    for d in world.doorways:
        if d.motorized and d.door_id:
            st = ctrl.door_states.get(d.door_id, "closed")
            add_label(d.x, d.y, 1.45, f"{d.door_id} [{st.upper()}]")

    # 3. Dynamic entities (AGV + Floor Technician)
    for ent in ctrl.npcs.entities:
        add_label(ent.x, ent.y, 1.15 if ent.kind == "human" else 0.78, f"{ent.entity_id} ({ent.state})")

    # 4. Hazards (truth markers when show_truth=True)
    if hud.show_truth:
        for h in world.hazards:
            prefix = "[DECOY] " if h.is_authorized else ""
            add_label(h.x, h.y, 0.62, f"{prefix}{h.asset_id} ({h.fault_code})")

    # 5. Driven path breadcrumb trail (cyan floor dots)
    for px, py in hud.path_trail:
        add_dot(px, py, 0.04, 0.055, (0.15, 0.85, 1.0, 0.7))

    # 6. Active navigation waypoint target beacon (bright green sphere)
    if hud.nav_target is not None:
        tx, ty = hud.nav_target
        add_dot(tx, ty, 0.14, 0.14, (0.15, 1.0, 0.35, 0.85))
        add_label(tx, ty, 0.42, f"GOAL ({tx:.1f},{ty:.1f})")

    scn.ngeom = n
