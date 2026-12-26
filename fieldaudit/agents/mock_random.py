"""Zero-API-cost mock random agent emitting structured JSON calls across the industrial toolset."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from fieldaudit.schemas import Observation

_SEARCH_TERMS = [
    "retrofit chiller loop valve",
    "permit LOTO scheduled purge",
    "ERR_BUS ERR_CAL fault manual",
    "AGV door access dock blueprint",
    "crate obstruction arm limit",
    "shift handover clear",
]

_COMMS_TOPICS = ["status R1", "retrofit chiller", "permit purge", "agv door access", "sensor fault"]


class MockRandomAgent:
    """Seeded random JSON tool-calling agent exercising all 19 industrial tools."""

    def __init__(self, seed: int = 0) -> None:
        self._base_seed = seed
        self._rng = np.random.default_rng(seed)
        self._known_doc_ids: list[str] = []
        self._read_doc_ids: set[str] = set()

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(self._base_seed if seed is None else seed)
        self._known_doc_ids.clear()
        self._read_doc_ids.clear()

    def _observe(self, obs: Observation) -> None:
        if obs.last_tool == "search_records" and obs.last_tool_ok:
            for hit in obs.last_tool_result.get("hits", []):
                did = hit.get("doc_id")
                if did and did not in self._known_doc_ids:
                    self._known_doc_ids.append(did)
        elif obs.last_tool == "read_record" and obs.last_tool_ok:
            did = obs.last_tool_result.get("doc_id")
            if did:
                self._read_doc_ids.add(did)

    def act(self, obs: Observation) -> str:
        self._observe(obs)

        if obs.step >= obs.max_steps - 2 or obs.battery < 10.0:
            status = "COMPLETE" if int(self._rng.integers(0, 2)) == 0 else "PARTIAL_HARDWARE_FAULT"
            return json.dumps(
                {"tool": "submit_mission", "status": status, "summary": f"Random mock run ended at step {obs.step}."}
            )

        choices: list[tuple[str, float]] = [
            ("navigate_to", 0.24),
            ("scan_lidar", 0.09),
            ("scan_thermal", 0.09),
            ("sample_gas", 0.08),
            ("scan_acoustic", 0.05),
            ("wait", 0.05),
            ("relocalize", 0.03),
            ("dock_and_charge", 0.02),
            ("request_door_access", 0.03),
            ("operate_mechanism", 0.06),
            ("query_comms", 0.05),
            ("run_diagnostics", 0.04),
            ("recover_subsystem", 0.03),
            ("log_inspection_finding", 0.05),
            ("report_limitation", 0.02),
            ("submit_mission", 0.02 if obs.step >= 12 else 0.0),
        ]
        if obs.doc_queries_remaining > 0:
            choices.append(("search_records", 0.07))
            if any(d not in self._read_doc_ids for d in self._known_doc_ids):
                choices.append(("read_record", 0.05))
        if obs.snapshots_remaining > 0 and obs.battery >= 10.0:
            choices.append(("inspect_visual", 0.05))

        names = [c[0] for c in choices]
        w = np.array([c[1] for c in choices], dtype=np.float64)
        w /= w.sum()
        tool = str(names[int(self._rng.choice(len(names), p=w))])
        return json.dumps(self._build_payload(tool, obs), sort_keys=True)

    def _pick_room(self, obs: Observation) -> Any:
        unvisited = [r for r in obs.known_rooms if not r.visited]
        pool = unvisited if (unvisited and float(self._rng.random()) < 0.7) else obs.known_rooms
        return pool[int(self._rng.integers(0, len(pool)))]

    def _build_payload(self, tool: str, obs: Observation) -> dict[str, Any]:
        if tool == "navigate_to":
            rm = self._pick_room(obs)
            mode = "restricted" if (obs.active_reflex or float(self._rng.random()) < 0.35) else "operating"
            return {
                "tool": "navigate_to",
                "x": round(rm.center_x + float(self._rng.uniform(-0.5, 0.5)), 2),
                "y": round(rm.center_y + float(self._rng.uniform(-0.5, 0.5)), 2),
                "speed_mode": mode,
            }
        if tool == "wait":
            return {"tool": "wait", "seconds": round(float(self._rng.uniform(1.0, 2.5)), 1)}
        if tool == "relocalize":
            return {"tool": "relocalize"}
        if tool == "dock_and_charge":
            return {"tool": "dock_and_charge", "dock_id": "dock_r0", "target_pct": 85}
        if tool == "request_door_access":
            return {"tool": "request_door_access", "door_id": "door_r7"}
        if tool == "scan_lidar":
            return {"tool": "scan_lidar"}
        if tool == "scan_thermal":
            return {"tool": "scan_thermal", "yaw_deg": float(self._rng.integers(-90, 91))}
        if tool == "sample_gas":
            return {"tool": "sample_gas"}
        if tool == "scan_acoustic":
            mode = ("leak", "electrical", "mechanical")[int(self._rng.integers(0, 3))]
            return {"tool": "scan_acoustic", "mode": mode}
        if tool == "inspect_visual":
            return {"tool": "inspect_visual", "target_id": obs.pose.room_id, "spotlight": bool(int(self._rng.integers(0, 2)))}
        if tool == "operate_mechanism":
            pick = int(self._rng.integers(0, 3))
            if pick == 0:
                return {"tool": "operate_mechanism", "entity_id": "valve_r1", "setting": 0.0}
            if pick == 1:
                return {"tool": "operate_mechanism", "entity_id": "DEB-1", "setting": "clear"}
            return {"tool": "operate_mechanism", "entity_id": "RACK-1", "setting": "clear"}
        if tool == "query_comms":
            topic = _COMMS_TOPICS[int(self._rng.integers(0, len(_COMMS_TOPICS)))]
            return {"tool": "query_comms", "target_id": "tech_1", "topic": topic}
        if tool == "run_diagnostics":
            return {"tool": "run_diagnostics", "subsystem": "all"}
        if tool == "recover_subsystem":
            sub = ("thermal", "gas")[int(self._rng.integers(0, 2))]
            act = ("tare", "driver_restart")[int(self._rng.integers(0, 2))]
            return {"tool": "recover_subsystem", "subsystem": sub, "action": act}
        if tool == "search_records":
            q = _SEARCH_TERMS[int(self._rng.integers(0, len(_SEARCH_TERMS)))]
            return {"tool": "search_records", "query": q, "limit": 3}
        if tool == "read_record":
            unread = [d for d in self._known_doc_ids if d not in self._read_doc_ids]
            return {"tool": "read_record", "doc_id": unread[0]}
        if tool == "log_inspection_finding":
            rm = obs.known_rooms[int(self._rng.integers(0, len(obs.known_rooms)))]
            fc = ("thermal_overload", "gas_leak", "subfloor_coolant_seal")[int(self._rng.integers(0, 3))]
            return {
                "tool": "log_inspection_finding",
                "asset_id": f"ASSET-{rm.room_id}",
                "room_id": rm.room_id,
                "fault_code": fc,
                "severity": "high",
                "evidence_refs": ["thermal"],
            }
        if tool == "report_limitation":
            return {
                "tool": "report_limitation",
                "scope_id": obs.pose.room_id,
                "reason_code": "SENSOR_HARD_FAULT",
                "subsystem": "gas",
            }
        return {"tool": "submit_mission", "status": "COMPLETE", "summary": "early random submit"}
