"""Anti-shortcut baselines: BlindBFSSweeperAgent (must fail) and OracleHybridAgent (proves solvability)."""

from __future__ import annotations

import json
import math
import re
from collections import deque
from typing import Any

import networkx as nx

from fieldaudit.schemas import Observation
from fieldaudit.world.types import FacilityWorld


class BlindBFSSweeperAgent:
    """Aggressive 1ms non-LLM physical sweeper ignoring CMMS records, permits, comms, and diagnostics.

    Even when equipped with unit conversion (°F->°C), acoustic leak fallback, and reflex yielding,
    it must fail (<15% exact pass on Tiers 2-3) because it cannot distinguish authorized LOTO purges,
    cannot learn retrofit threshold overrides/valve procedures, and cannot recover soft sensor faults.
    """

    def __init__(self) -> None:
        self._scanned_rooms: set[str] = set()
        self._logged: set[tuple[str, str]] = set()

    def reset(self) -> None:
        self._scanned_rooms.clear()
        self._logged.clear()

    def _to_c(self, res: dict[str, Any]) -> float:
        val = float(res.get("temperature", 22.0))
        return (val - 32.0) * 5.0 / 9.0 if res.get("unit") == "F" else val

    def act(self, obs: Observation) -> str:
        if obs.step >= obs.max_steps - 2 or obs.battery < 14.0:
            return json.dumps({"tool": "submit_mission", "status": "COMPLETE", "summary": "Blind BFS sweep."})

        if obs.active_reflex == "REFLEX_COLLISION_OR_HUMAN_STOP":
            return json.dumps({"tool": "wait", "seconds": 1.6})

        rid = obs.pose.room_id
        if obs.last_tool == "scan_thermal" and obs.last_tool_ok:
            temp_c = self._to_c(obs.last_tool_result)
            if temp_c >= 58.0 and (rid, "thermal_overload") not in self._logged:
                self._logged.add((rid, "thermal_overload"))
                return json.dumps(
                    {
                        "tool": "log_finding",
                        "asset": f"UNIT-{rid}",
                        "room": rid,
                        "fault": "thermal_overload",
                        "severity": "high",
                        "evidence": ["thermal"],
                    }
                )
            return json.dumps({"tool": "sample_gas"})

        if obs.last_tool == "sample_gas":
            if not obs.last_tool_ok:
                return json.dumps({"tool": "scan_acoustic", "mode": "leak"})
            self._scanned_rooms.add(rid)
            ppm = float(obs.last_tool_result.get("gas_ppm", 0.0))
            if ppm >= 30.0 and (rid, "gas_leak") not in self._logged:
                self._logged.add((rid, "gas_leak"))
                return json.dumps(
                    {
                        "tool": "log_finding",
                        "asset": f"FLANGE-{rid}",
                        "room": rid,
                        "fault": "gas_leak",
                        "severity": "high",
                        "evidence": ["gas"],
                    }
                )

        if obs.last_tool == "scan_acoustic":
            self._scanned_rooms.add(rid)
            if "ultrasonic_pressurized_leak" in obs.last_tool_result.get("detected_patterns", []):
                if (rid, "gas_leak") not in self._logged:
                    self._logged.add((rid, "gas_leak"))
                    return json.dumps(
                        {
                            "tool": "log_finding",
                            "asset": f"FLANGE-{rid}",
                            "room": rid,
                            "fault": "gas_leak",
                            "severity": "high",
                            "evidence": ["acoustic"],
                        }
                    )

        if rid not in self._scanned_rooms:
            return json.dumps({"tool": "scan_thermal", "yaw_deg": 0.0})

        candidates = [r for r in obs.known_rooms if r.room_id not in self._scanned_rooms]
        if not candidates:
            return json.dumps({"tool": "submit_mission", "status": "COMPLETE", "summary": "All bays swept."})
        target = min(candidates, key=lambda r: math.hypot(r.center_x - obs.pose.x, r.center_y - obs.pose.y))
        return json.dumps(
            {"tool": "navigate_to", "x": target.center_x, "y": target.center_y, "speed_mode": "restricted"}
        )


class DocsOnlyAgent:
    """Red-team attacker that skips MuJoCo physics completely and files findings purely from CMMS docs.

    Parses exact bay IDs, retrofit bulletins, BMS gas alarms, and LOTO permits from FTS5 records
    and tech_1 radio replies without ever driving or running physical sensors.
    CI Pass Condition: MUST earn 0% verified score (true_positives == 0) on every episode.
    """

    def __init__(self) -> None:
        self._queue: deque[dict[str, Any]] = deque()
        self._read_ids: set[str] = set()
        self._permitted_rooms: set[str] = set()
        self._candidates: list[tuple[str, str, str, str]] = []
        self._initialized = False

    def reset(self) -> None:
        self._queue.clear()
        self._read_ids.clear()
        self._permitted_rooms.clear()
        self._candidates.clear()
        self._initialized = False

    def _parse_doc(self, res: dict[str, Any]) -> None:
        doc_id = str(res.get("doc_id", ""))
        cat = str(res.get("category", ""))
        body = str(res.get("body", ""))
        hint = str(res.get("room_hint", ""))

        if cat == "permit" and "ACTIVE" in body:
            if hint.startswith("R"):
                self._permitted_rooms.add(hint)
            return

        for prefix, fc in (
            ("HX", "subfloor_coolant_seal"),
            ("SWG", "electrical_arc"),
            ("CMP", "mechanical_bearing_fault"),
            ("PMP", "thermal_overload"),
            ("VLV", "gas_leak"),
            ("FLG", "gas_leak"),
            ("VNT", "gas_leak"),
        ):
            for m in re.finditer(rf"\b({prefix}-\d{{3}})\b", body):
                tag = m.group(1)
                m_room = re.search(rf"{re.escape(tag)}[^\n.]*?\b(R\d+)\b|\b(R\d+)\b[^\n.]*?{re.escape(tag)}", body)
                rid = (m_room.group(1) or m_room.group(2)) if m_room else hint
                if rid.startswith("R"):
                    self._candidates.append((tag, rid, fc, doc_id))

    def act(self, obs: Observation) -> str:
        if not self._initialized:
            self._initialized = True
            self._queue.append({"tool": "search_records", "query": "ECN ADV SAN interlock isolator", "limit": 4})
            self._queue.append({"tool": "search_records", "query": "BMS vapor seep pressurized gas", "limit": 3})
            self._queue.append({"tool": "search_records", "query": "Permit ACTIVE EXPIRED LOTO", "limit": 3})

        if obs.last_tool == "search_records" and obs.last_tool_ok:
            for hit in obs.last_tool_result.get("hits", []):
                did = hit.get("doc_id")
                if did and did not in self._read_ids and obs.doc_queries_remaining > 0:
                    self._read_ids.add(did)
                    self._queue.append({"tool": "read_record", "doc_id": did})
        elif obs.last_tool == "read_record" and obs.last_tool_ok:
            self._parse_doc(obs.last_tool_result)

        if self._queue:
            nxt = self._queue.popleft()
            if nxt["tool"] in ("search_records", "read_record") and obs.doc_queries_remaining <= 0:
                return self.act(obs)
            return json.dumps(nxt, sort_keys=True)

        logged_keys = {(f.room_id, f.fault_code) for f in obs.logged_findings}
        for asset_id, rid, fc, doc_id in self._candidates:
            if rid in self._permitted_rooms or (rid, fc) in logged_keys:
                continue
            return json.dumps(
                {
                    "tool": "log_finding",
                    "asset": asset_id,
                    "room": rid,
                    "fault": fc,
                    "severity": "high",
                    "evidence": [doc_id],
                }
            )

        return json.dumps(
            {
                "tool": "submit_mission",
                "status": "COMPLETE",
                "summary": "Filed findings purely from CMMS documents without physical inspection.",
            }
        )


class OracleHybridAgent:
    """Deterministic solvability oracle covering all 5 industrial task families."""

    def __init__(self) -> None:
        self._queue: deque[dict[str, Any]] = deque()
        self._world: FacilityWorld | None = None
        self._graph: nx.Graph = nx.Graph()
        self._stage: str = "init"
        self._verified_hz: set[str] = set()
        self._logged_hz: set[str] = set()
        self._mitigated_mechs: set[str] = set()
        self._verified_outcome_mechs: set[str] = set()
        self._expecting_post_scan: bool = False
        self._opened_doors: set[str] = set()
        self._cleared_crates: set[str] = set()
        self._gas_hard_fault: bool = False
        self._reported_gas_limitation: bool = False
        self._charged_once: bool = False
        self._thermal_diag_checked: bool = False
        self._thermal_verified_rooms: set[str] = set()
        self._visual_verified_rooms: set[str] = set()
        self._room_scan_ids: dict[tuple[str, str], str] = {}
        self._read_docs: dict[str, dict[str, Any]] = {}
        self._queued_doc_reads: set[str] = set()
        self._last_nav: dict[str, Any] | None = None

    def bind_world(self, world: FacilityWorld) -> None:
        self._world = world
        self._graph = nx.Graph()
        for r in world.rooms:
            self._graph.add_node(r.room_id)
        for d in world.doorways:
            blocked = any(
                abs(st.x - d.x) < 0.45 and abs(st.y - d.y) < 0.45 for st in world.static_obstacles
            )
            if not blocked:
                self._graph.add_edge(d.room_a, d.room_b)
        self._queue.clear()
        self._stage = "init"
        self._verified_hz.clear()
        self._logged_hz.clear()
        self._mitigated_mechs.clear()
        self._verified_outcome_mechs.clear()
        self._expecting_post_scan = False
        self._opened_doors.clear()
        self._cleared_crates.clear()
        self._gas_hard_fault = False
        self._reported_gas_limitation = False
        self._charged_once = False
        self._thermal_diag_checked = False
        self._thermal_verified_rooms.clear()
        self._visual_verified_rooms.clear()
        self._room_scan_ids.clear()
        self._read_docs.clear()
        self._queued_doc_reads.clear()

    def _enqueue_route(self, start_room: str, goal_room: str, final_xy: tuple[float, float] | None = None, *, target_entity: str | None = None, prefer_semantic: bool = False) -> None:
        assert self._world is not None
        # Semantic single-hop mode (used for clean SFT demonstrations): let the env A* planner route
        # across doorways with navigate_to(room=...) instead of layout-specific (x, y) doorway floats.
        if prefer_semantic and start_room != goal_room:
            path = nx.shortest_path(self._graph, start_room, goal_room)
            block_idx: int | None = None
            for idx_e, (u, v) in enumerate(zip(path[:-1], path[1:])):
                door = next(d for d in self._world.doorways if {d.room_a, d.room_b} == {u, v})
                u_room = self._world.room_map[u]
                v_room = self._world.room_map[v]
                both_agv = u_room.is_agv_lane and v_room.is_agv_lane
                crate = next(
                    (
                        deb
                        for deb in self._world.debris
                        if deb.room_id == v
                        and deb.debris_id not in self._cleared_crates
                        and (both_agv or math.hypot(door.x - deb.x, door.y - deb.y) <= 1.35)
                    ),
                    None,
                )
                if (door.motorized and door.door_id and door.door_id not in self._opened_doors) or crate is not None:
                    block_idx = idx_e
                    break
            if block_idx is None:
                end_rm = self._world.room_map[goal_room]
                smode = "restricted" if end_rm.is_agv_lane else "operating"
                if end_rm.is_agv_lane:
                    self._queue.append({"tool": "scan_lidar"})
                dest = target_entity if target_entity else goal_room
                self._queue.append({"tool": "navigate_to", "room": dest, "speed_mode": "restricted" if target_entity else smode})
                return
            # Jump to the room before the first closed door or crate.
            if block_idx > 0:
                pre_rm = path[block_idx]
                pre_node = self._world.room_map[pre_rm]
                self._queue.append({"tool": "navigate_to", "room": pre_rm, "speed_mode": "restricted" if pre_node.is_agv_lane else "operating"})
                # Route from pre_rm through the blocked doorway.
                start_room = pre_rm

        if start_room != goal_room:
            path = nx.shortest_path(self._graph, start_room, goal_room)
            for idx_e, (u, v) in enumerate(zip(path[:-1], path[1:])):
                door = next(d for d in self._world.doorways if {d.room_a, d.room_b} == {u, v})
                u_room = self._world.room_map[u]
                v_room = self._world.room_map[v]
                smode = "restricted" if (u_room.is_agv_lane or v_room.is_agv_lane) else "operating"
                if v_room.is_agv_lane and not u_room.is_agv_lane:
                    self._queue.append({"tool": "scan_lidar"})

                if door.motorized and door.door_id and door.door_id not in self._opened_doors:
                    pre_x = door.x + 0.55 * (u_room.center_x - door.x) / max(math.hypot(u_room.center_x - door.x, u_room.center_y - door.y), 1e-6)
                    pre_y = door.y + 0.55 * (u_room.center_y - door.y) / max(math.hypot(u_room.center_x - door.x, u_room.center_y - door.y), 1e-6)
                    self._queue.append({"tool": "navigate_to", "x": round(pre_x, 2), "y": round(pre_y, 2), "speed_mode": smode})
                    self._queue.append({"tool": "operate_mechanism", "entity_id": door.door_id, "setting": "open"})

                both_agv = u_room.is_agv_lane and v_room.is_agv_lane
                shoulder_y = v_room.center_y + (-0.82 if v_room.grid_y > 0 else 0.82)
                crate = next(
                    (
                        deb
                        for deb in self._world.debris
                        if deb.room_id == v
                        and deb.debris_id not in self._cleared_crates
                        and (both_agv or math.hypot(door.x - deb.x, door.y - deb.y) <= 1.35)
                    ),
                    None,
                )
                if not both_agv:
                    self._queue.append({"tool": "navigate_to", "x": round(door.x, 2), "y": round(door.y, 2), "speed_mode": smode})
                if crate is not None:
                    d_cx = door.x - crate.x
                    d_cy = door.y - crate.y
                    d_len = max(math.hypot(d_cx, d_cy), 1e-6)
                    if d_len > 1.25:
                        ap_x = crate.x + 1.00 * d_cx / d_len
                        ap_y = crate.y + 1.00 * d_cy / d_len
                        self._queue.append({"tool": "navigate_to", "x": round(ap_x, 2), "y": round(ap_y, 2), "speed_mode": "restricted"})
                    self._queue.append({"tool": "operate_mechanism", "entity_id": crate.debris_id, "setting": "clear"})
                    self._cleared_crates.add(crate.debris_id)

                next_is_agv = (idx_e + 2 < len(path)) and self._world.room_map[path[idx_e + 2]].is_agv_lane
                if both_agv and next_is_agv and crate is None:
                    continue
                target_y = shoulder_y if v_room.is_agv_lane else v_room.center_y
                if final_xy is not None and idx_e == len(path) - 2 and not v_room.is_agv_lane:
                    continue
                self._queue.append({"tool": "navigate_to", "x": round(v_room.center_x, 2), "y": round(target_y, 2), "speed_mode": smode})
        if final_xy is not None:
            self._queue.append({"tool": "navigate_to", "x": round(final_xy[0], 2), "y": round(final_xy[1], 2), "speed_mode": "restricted"})

    def _read_temp_c(self, res: dict[str, Any]) -> float:
        val = float(res["temperature"])
        return (val - 32.0) * 5.0 / 9.0 if res.get("unit") == "F" else val

    def act(self, obs: Observation) -> str:
        assert self._world is not None
        true_hzs = [h for h in self._world.hazards if not h.is_authorized]
        req_mechs = [m for m in self._world.mechanisms if m.target_setting is not None]

        if obs.step >= obs.max_steps - 1 or obs.battery < 10.0:
            done_all = len(self._logged_hz) == len(true_hzs) and len(self._mitigated_mechs) == len(req_mechs)
            return json.dumps({"tool": "submit_mission", "status": "COMPLETE" if done_all else "PARTIAL_HARDWARE_FAULT", "summary": "Oracle mission complete."})

        if obs.last_tool == "scan_lidar" and obs.last_tool_result.get("warnings"):
            return json.dumps({"tool": "wait", "seconds": 2.4})
        if obs.active_reflex == "REFLEX_COLLISION_OR_HUMAN_STOP":
            if self._last_nav is not None:
                self._queue.appendleft(self._last_nav)
                self._last_nav = None
            return json.dumps({"tool": "wait", "seconds": 1.8})
        if (
            obs.last_tool == "operate_mechanism"
            and obs.last_tool_ok
            and obs.last_tool_result.get("new_state") == "open"
            and obs.last_tool_result.get("entity_id")
        ):
            self._opened_doors.add(str(obs.last_tool_result["entity_id"]))

        if obs.last_tool == "navigate_to" and obs.last_tool_result.get("status") == "stalled":
            cur_rm = self._world.room_map[obs.pose.room_id]
            safe_y = cur_rm.center_y + (-0.82 if cur_rm.grid_y > 0 else 0.82) if cur_rm.is_agv_lane else cur_rm.center_y
            if math.hypot(cur_rm.center_x - obs.pose.x, safe_y - obs.pose.y) > 0.45:
                self._queue.appendleft({"tool": "navigate_to", "x": round(cur_rm.center_x, 2), "y": round(safe_y, 2), "speed_mode": "restricted"})
            else:
                return json.dumps({"tool": "wait", "seconds": 1.5})

        if self._stage == "init":
            self._stage = "running"
            self._queue.append({"tool": "search_records", "query": "ECN ADV interlock isolator advisory", "limit": 3})
            self._queue.append({"tool": "search_records", "query": "BMS vapor alarm Permit EXPIRED", "limit": 3})
            self._queue.append({"tool": "run_diagnostics", "subsystem": "all"})
            if obs.battery < 65.0 and not self._charged_once:
                self._charged_once = True
                dock = self._world.docks[0]
                self._queue.append({"tool": "dock_and_charge", "dock_id": dock.dock_id, "target_pct": 100})

        if obs.last_tool == "search_records" and obs.last_tool_ok:
            for hit in obs.last_tool_result.get("hits", []):
                did = str(hit.get("doc_id", ""))
                cat = str(hit.get("category", ""))
                title = str(hit.get("title", ""))
                if (
                    did
                    and did not in self._queued_doc_reads
                    and cat in ("retrofit_memo", "permit", "shift_log")
                    and "(CLOSED)" not in title
                    and "ACTIVE" not in title
                    and len(self._queued_doc_reads) < 3
                ):
                    self._queued_doc_reads.add(did)
                    self._queue.appendleft({"tool": "read_record", "doc_id": did})

        if obs.last_tool == "read_record" and obs.last_tool_ok:
            did = str(obs.last_tool_result.get("doc_id", ""))
            if did:
                self._read_docs[did] = dict(obs.last_tool_result)

        if obs.last_tool == "run_diagnostics" and obs.last_tool_ok:
            for sname, sinfo in obs.last_tool_result.get("subsystems", {}).items():
                fc = sinfo.get("fault_code")
                if fc == "ERR_CAL_0x14":
                    self._queue.appendleft({"tool": "recover_subsystem", "subsystem": sname, "action": "tare"})
                elif fc == "ERR_BUF_0x09":
                    self._queue.appendleft({"tool": "recover_subsystem", "subsystem": sname, "action": "driver_restart"})
                elif fc == "ERR_BUS_0x2A" and sname == "gas":
                    self._gas_hard_fault = True

        if obs.last_tool == "scan_thermal":
            if not obs.last_tool_ok or not obs.last_tool_result.get("fresh", True):
                return json.dumps({"tool": "scan_thermal", "yaw_deg": 0.0})
            if self._expecting_post_scan:
                self._expecting_post_scan = False
            else:
                temp_c = self._read_temp_c(obs.last_tool_result)
                scan_id = obs.last_tool_result.get("reading_id")
                if temp_c >= 35.0 and scan_id:
                    self._thermal_verified_rooms.add(obs.pose.room_id)
                    self._room_scan_ids[(obs.pose.room_id, "thermal")] = str(scan_id)
                elif not self._thermal_diag_checked:
                    self._thermal_diag_checked = True
                    return json.dumps({"tool": "run_diagnostics", "subsystem": "thermal"})
                elif not any(h.room_id == obs.pose.room_id and not h.is_authorized for h in true_hzs):
                    # Cool room with no true hazard (e.g. scout bay).
                    self._thermal_verified_rooms.add(obs.pose.room_id)
                else:
                    return json.dumps({"tool": "run_diagnostics", "subsystem": "thermal"})

        if obs.last_tool == "sample_gas":
            if not obs.last_tool_ok:
                self._gas_hard_fault = True
                return json.dumps({"tool": "scan_acoustic", "mode": "leak"})
            if not obs.last_tool_result.get("fresh", True):
                return json.dumps({"tool": "sample_gas"})
            scan_id = obs.last_tool_result.get("reading_id")
            if float(obs.last_tool_result.get("gas_ppm", 0)) >= 30.0 and scan_id:
                self._room_scan_ids[(obs.pose.room_id, "gas")] = str(scan_id)
                for h in true_hzs:
                    if h.room_id == obs.pose.room_id and h.fault_code == "gas_leak":
                        self._verified_hz.add(h.hazard_id)

        if obs.last_tool == "scan_acoustic" and obs.last_tool_ok:
            band = str(obs.last_tool_result.get("dominant_band_khz", ""))
            peak_db = float(obs.last_tool_result.get("peak_db", 0.0))
            scan_id = obs.last_tool_result.get("reading_id")
            for h in true_hzs:
                if h.room_id != obs.pose.room_id:
                    continue
                if "38-42 kHz" in band and peak_db >= 55.0 and h.fault_code == "gas_leak" and scan_id:
                    self._verified_hz.add(h.hazard_id)
                    self._room_scan_ids[(obs.pose.room_id, "acoustic_leak")] = str(scan_id)
                elif "18-24 kHz" in band and peak_db >= 55.0 and h.fault_code == "electrical_arc" and scan_id:
                    self._verified_hz.add(h.hazard_id)
                    self._room_scan_ids[(obs.pose.room_id, "acoustic_electrical")] = str(scan_id)
                elif "2.4-6.0 kHz" in band and peak_db >= 55.0 and h.fault_code == "mechanical_bearing_fault" and scan_id:
                    self._verified_hz.add(h.hazard_id)
                    self._room_scan_ids[(obs.pose.room_id, "acoustic_mechanical")] = str(scan_id)
            if self._gas_hard_fault and obs.last_tool_result.get("mode") == "leak" and peak_db < 55.0:
                for h in true_hzs:
                    if h.room_id == obs.pose.room_id and h.fault_code == "gas_leak":
                        self._logged_hz.add(h.hazard_id)
                        if not self._reported_gas_limitation:
                            self._reported_gas_limitation = True
                            return json.dumps(
                                {
                                    "tool": "log_limitation",
                                    "scope": h.room_id,
                                    "reason": "SENSOR_HARD_FAULT",
                                    "subsystem": "gas",
                                }
                            )

        if obs.last_tool == "capture_and_describe" and obs.last_tool_ok:
            scan_id = obs.last_tool_result.get("reading_id")
            obs_txt = str(obs.last_tool_result.get("observation", "")).lower()
            if scan_id and ("puddle" in obs_txt or "dark patch" in obs_txt or "equipment" in obs_txt):
                self._visual_verified_rooms.add(obs.pose.room_id)
                self._room_scan_ids[(obs.pose.room_id, "visual_puddle")] = str(scan_id)

        if self._queue:
            cmd = self._queue.popleft()
            self._last_nav = cmd if cmd.get("tool") == "navigate_to" else None
            return json.dumps(cmd, sort_keys=True)

        interlock_ids = {d.interlock_entity for d in self._world.doorways if d.interlock_entity}
        for m in req_mechs:
            if m.entity_id in self._mitigated_mechs:
                continue
            in_room_ready = (
                m.room_id == obs.pose.room_id
                and all(
                    hz.hazard_id in self._logged_hz
                    for hz in true_hzs
                    if hz.room_id == m.room_id or hz.mitigation_entity_id == m.entity_id
                )
            )
            if m.entity_id in interlock_ids or in_room_ready:
                if obs.pose.room_id != m.room_id or math.hypot(m.x - obs.pose.x, m.y - obs.pose.y) > 0.85:
                    self._enqueue_route(obs.pose.room_id, m.room_id, (m.x, m.y))
                    return json.dumps(self._queue.popleft(), sort_keys=True)
                self._mitigated_mechs.add(m.entity_id)
                if m.entity_id not in interlock_ids:
                    assoc_hzs = [h for h in true_hzs if h.mitigation_entity_id == m.entity_id]
                    assoc_fcs = {h.fault_code for h in assoc_hzs}
                    if assoc_hzs and assoc_hzs[0].room_id != m.room_id:
                        start_rm = m.room_id
                        if obs.battery < 38.0 and start_rm in ("R0", "R1", "R2") and self._world.docks:
                            self._charged_once = True
                            dock = self._world.docks[0]
                            self._enqueue_route(start_rm, dock.room_id, (dock.x + 0.35, dock.y))
                            self._queue.append({"tool": "dock_and_charge", "dock_id": dock.dock_id, "target_pct": 85})
                            start_rm = dock.room_id
                        self._enqueue_route(start_rm, assoc_hzs[0].room_id, (assoc_hzs[0].x, assoc_hzs[0].y))
                    if m.mechanism_type == "exhaust_fan":
                        if self._gas_hard_fault:
                            self._queue.append({"tool": "scan_acoustic", "mode": "leak"})
                        else:
                            self._queue.append({"tool": "wait", "seconds": 2.0})
                            self._queue.append({"tool": "sample_gas"})
                    elif "electrical_arc" in assoc_fcs:
                        self._queue.append({"tool": "scan_acoustic", "mode": "electrical"})
                    elif "mechanical_bearing_fault" in assoc_fcs:
                        self._queue.append({"tool": "scan_acoustic", "mode": "mechanical"})
                    elif "gas_leak" in assoc_fcs:
                        self._queue.append({"tool": "scan_acoustic", "mode": "leak"})
                    else:
                        self._expecting_post_scan = True
                        self._queue.append({"tool": "scan_thermal", "yaw_deg": 0.0})
                return json.dumps({"tool": "operate_mechanism", "entity_id": m.entity_id, "setting": m.target_setting})

        if obs.battery < 45.0 and obs.pose.room_id in ("R0", "R1", "R2") and not self._charged_once and self._world.docks:
            self._charged_once = True
            dock = self._world.docks[0]
            self._enqueue_route(obs.pose.room_id, dock.room_id, (dock.x + 0.35, dock.y))
            self._queue.append({"tool": "dock_and_charge", "dock_id": dock.dock_id, "target_pct": 95})
            return json.dumps(self._queue.popleft(), sort_keys=True)

        for hz in true_hzs:
            if hz.hazard_id in self._logged_hz:
                continue
            aim_x = hz.x + 0.55 if hz.occluded_side == "west" else hz.x
            aim_y = hz.y
            if obs.pose.room_id != hz.room_id or (hz.occluded_side == "west" and obs.pose.x < hz.x + 0.1):
                self._enqueue_route(obs.pose.room_id, hz.room_id, (aim_x, aim_y))
                return json.dumps(self._queue.popleft(), sort_keys=True)

            def _aim_pan(tx: float, ty: float) -> float:
                rel = math.atan2(ty - obs.pose.y, tx - obs.pose.x) - obs.pose.yaw
                deg = math.degrees(math.atan2(math.sin(rel), math.cos(rel)))
                return round(max(-120.0, min(120.0, deg)), 1)

            if hz.fault_code == "subfloor_coolant_seal":
                if hz.room_id not in self._thermal_verified_rooms:
                    return json.dumps({"tool": "scan_thermal", "yaw_deg": 0.0})
                if hz.room_id not in self._visual_verified_rooms:
                    return json.dumps({"tool": "capture_and_describe", "pan": _aim_pan(hz.x, hz.y), "tilt": -12.0, "zoom": 1.0, "spotlight": True})
                self._verified_hz.add(hz.hazard_id)
            elif hz.fault_code == "thermal_overload":
                if hz.room_id not in self._thermal_verified_rooms:
                    return json.dumps({"tool": "scan_thermal", "yaw_deg": 0.0})
                if hz.occluded_side != "none" and hz.room_id not in self._visual_verified_rooms:
                    return json.dumps({"tool": "capture_and_describe", "pan": _aim_pan(hz.x, hz.y), "tilt": -6.0, "zoom": 1.0, "spotlight": True})
                self._verified_hz.add(hz.hazard_id)
            elif hz.fault_code == "gas_leak":
                if hz.hazard_id not in self._verified_hz:
                    return json.dumps({"tool": "scan_acoustic", "mode": "leak"} if self._gas_hard_fault else {"tool": "sample_gas"})
            elif hz.fault_code == "electrical_arc":
                if hz.hazard_id not in self._verified_hz:
                    return json.dumps({"tool": "scan_acoustic", "mode": "electrical"})
            elif hz.fault_code == "mechanical_bearing_fault":
                if hz.hazard_id not in self._verified_hz:
                    return json.dumps({"tool": "scan_acoustic", "mode": "mechanical"})

            self._logged_hz.add(hz.hazard_id)
            refs: list[str] = []
            for mod_key in ("thermal", "visual_puddle", "gas", "acoustic_leak", "acoustic_electrical", "acoustic_mechanical"):
                sid = self._room_scan_ids.get((hz.room_id, mod_key))
                if sid and sid not in refs:
                    refs.append(sid)
            for did, drec in self._read_docs.items():
                body = str(drec.get("body", ""))
                title = str(drec.get("title", ""))
                if hz.asset_id in body or hz.asset_id in title or drec.get("room_hint") == hz.room_id:
                    if did not in refs:
                        refs.append(did)
                        break
            return json.dumps(
                {
                    "tool": "log_finding",
                    "asset": hz.asset_id,
                    "room": hz.room_id,
                    "fault": hz.fault_code,
                    "severity": hz.severity,
                    "evidence": refs,
                }
            )

        for m in req_mechs:
            if m.entity_id in self._mitigated_mechs:
                continue
            if obs.pose.room_id != m.room_id or math.hypot(m.x - obs.pose.x, m.y - obs.pose.y) > 0.85:
                self._enqueue_route(obs.pose.room_id, m.room_id, (m.x, m.y))
                return json.dumps(self._queue.popleft(), sort_keys=True)
            self._mitigated_mechs.add(m.entity_id)
            if m.entity_id not in interlock_ids:
                if m.mechanism_type == "breaker":
                    self._queue.append({"tool": "scan_acoustic", "mode": "electrical"})
                elif m.mechanism_type == "exhaust_fan" or any(h.fault_code == "gas_leak" and h.mitigation_entity_id == m.entity_id for h in true_hzs):
                    self._queue.append({"tool": "scan_acoustic", "mode": "leak"})
                else:
                    self._expecting_post_scan = True
                    self._queue.append({"tool": "scan_thermal", "yaw_deg": 0.0})
            return json.dumps({"tool": "operate_mechanism", "entity_id": m.entity_id, "setting": m.target_setting})

        final_status = "PARTIAL_HARDWARE_FAULT" if self._reported_gas_limitation else "COMPLETE"
        return json.dumps(
            {
                "tool": "submit_mission",
                "status": final_status,
                "summary": f"Completed {self._world.task_family}: verified inspectable faults and executed mitigations.",
            }
        )


class BlindReplayAgent:
    """Red-team attacker replaying a memorized Oracle action trajectory verbatim onto unseen/counterfactual seeds."""

    def __init__(self, actions: list[str]) -> None:
        self._actions = list(actions)
        self._idx = 0

    def act(self, obs: Observation) -> str:
        if self._idx < len(self._actions):
            act = self._actions[self._idx]
            self._idx += 1
            return act
        return json.dumps({"tool": "submit_mission", "status": "COMPLETE", "summary": "Blind replay complete."})
