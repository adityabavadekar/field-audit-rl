"""Deterministic finite-state machines for industrial moving entities (Pallet AGV + Floor Technician)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Protocol

from fieldaudit.world.types import FacilityWorld


class NPCBrain(Protocol):
    """Swappable dialogue interface (deterministic FSM by default; LLM-ready hook)."""

    def respond(self, topic: str, context: dict[str, Any]) -> dict[str, Any]:
        ...


@dataclass
class DynamicEntityState:
    entity_id: str
    kind: str  # "agv" | "human"
    x: float
    y: float
    vx: float
    vy: float
    yaw: float
    radius: float
    state: str


class DeterministicTechFSM:
    """Zero-cost reproducible dialogue FSM for the patrolling floor technician (tech_1)."""

    def __init__(self, world: FacilityWorld) -> None:
        self._world = world
        # Extract live document codes dynamically so comms stay aligned with randomized per-seed tags
        self._ecn_ref = next(
            (d.title.split(":")[0] for d in world.documents if d.category == "retrofit_memo"),
            "the latest retrofit ECN",
        )
        self._permit_ref = next(
            (d.title.split("(")[0].strip() for d in world.documents if d.category == "permit" and "ACTIVE" in d.title),
            "the active LOTO permit",
        )
        self._san_ref = next(
            (d.title.split(":")[0] for d in world.documents if "SAN-" in d.title),
            "the sanitation washdown log",
        )

    def respond(self, topic: str, context: dict[str, Any]) -> dict[str, Any]:
        t = topic.lower().strip()
        sub = self._world.subfloor_room_id
        clue = self._world.clue_room_id
        auth = self._world.authorized_room_id

        if re.search(r"(retrofit|chiller|loop|puddle|condens|seal|valve|09:15|subfloor|35|ecn|advisory)", t):
            msg = (
                f"Tech M. Vasquez: Facilities posted {self._ecn_ref} in CMMS (archived under {clue}). "
                f"Pull that bulletin and check which LOTO permit is ACTIVE vs EXPIRED before logging or isolating."
            )
        elif re.search(r"(permit|loto|purge|maintenance|authorized|mp-|" + re.escape(auth.lower()) + r")", t):
            msg = (
                f"Tech M. Vasquez: Shift supervisor filed {self._permit_ref} covering scheduled work in {auth}. "
                f"Check active vs expired permit status and exact covered asset tags in CMMS."
            )
        elif re.search(r"(agv|cart|corridor|traffic|speed|door|access|dock|interlock)", t):
            msg = (
                f"Tech M. Vasquez: agv_01 runs continuous pallet transfers down Corridor C—stay on the shoulder "
                f"at restricted speed and yield if it closes in. Check the P&ID fixture schedule and lockout procedure in CMMS."
            )
        elif re.search(r"(fault|err_|bus|sensor|calibrat|stuck|drift|0x|diag)", t):
            msg = (
                "Tech M. Vasquez: All rover bus hex codes and recovery procedures are listed in the Diagnostics "
                "& Instrumentation Manual in CMMS (search 'Diagnostics' or the hex code)."
            )
        elif re.search(r"(clean|wash|sanit|degreas|vapor|odor|smell)", t):
            msg = (
                f"Tech M. Vasquez: Sanitation ran a washdown earlier this shift—look up {self._san_ref} in CMMS "
                f"before trusting raw electrochemical ppm spikes without acoustic cross-checks."
            )
        elif re.search(r"(" + re.escape(sub.lower()) + r"|bay\s*1|check|status|report|shift)", t):
            msg = (
                f"Tech M. Vasquez: Both warm bays looked under the 60C generic redline on my 08:00 round. "
                f"Check {self._ecn_ref} and the LOTO permit register in CMMS—don't rely on my 08:00 note."
            )
        else:
            msg = (
                f"Tech M. Vasquez: On shift rounds near {context.get('tech_room', clue)}. "
                f"Ask specifically about retrofit bulletins, LOTO permits, sanitation tickets, or corridor traffic."
            )

        return {
            "ok": True,
            "target_id": "tech_1",
            "topic": topic,
            "speaker_room": context.get("tech_room", clue),
            "reply": msg,
        }


class DynamicEntityManager:
    """Steps deterministic kinematics for industrial moving entities: agv_01 and tech_1."""

    def __init__(self, world: FacilityWorld, tech_brain: NPCBrain | None = None) -> None:
        self.world = world
        self.tech_brain: NPCBrain = tech_brain or DeterministicTechFSM(world)
        cfg = world.dynamic_cfg

        self._agv_wps = list(cfg.agv_waypoints)
        self._agv_idx = 0
        self._agv_dir = 1
        self._agv_pause = 0.0
        self._agv_estop_timer = 0.0
        ax0, ay0 = self._agv_wps[0]
        self.agv = DynamicEntityState("agv_01", "agv", ax0, ay0, 0.0, 0.0, 0.0, 0.38, "moving_corridor")

        self._tech_wps = list(cfg.tech_waypoints)
        self._tech_idx = 0
        tx0, ty0 = self._tech_wps[0]
        self.tech = DynamicEntityState("tech_1", "human", tx0, ty0, 0.0, 0.0, 0.0, 0.28, "patrolling")

    @property
    def entities(self) -> tuple[DynamicEntityState, ...]:
        return (self.agv, self.tech)

    def _move_toward(
        self, ent: DynamicEntityState, tx: float, ty: float, speed: float, dt: float
    ) -> bool:
        dx = tx - ent.x
        dy = ty - ent.y
        dist = math.hypot(dx, dy)
        if dist <= max(0.04, speed * dt):
            ent.x = tx
            ent.y = ty
            ent.vx = 0.0
            ent.vy = 0.0
            return True
        ux, uy = dx / dist, dy / dist
        ent.vx = ux * speed
        ent.vy = uy * speed
        ent.x += ent.vx * dt
        ent.y += ent.vy * dt
        ent.yaw = math.atan2(uy, ux)
        return False

    def step(self, dt: float, robot_x: float, robot_y: float) -> None:
        """Advance agv_01 and tech_1 deterministically by dt seconds."""
        cfg = self.world.dynamic_cfg

        # 1. AGV ping-pong patrol along Corridor C (with ISO 3691-4 bumper E-stop so mocap never bulldozes the robot!)
        tx, ty = self._agv_wps[self._agv_idx]
        agv_dx, agv_dy = tx - self.agv.x, ty - self.agv.y
        agv_norm = max(math.hypot(agv_dx, agv_dy), 1e-6)
        rob_dx, rob_dy = robot_x - self.agv.x, robot_y - self.agv.y
        rob_dist = math.hypot(rob_dx, rob_dy)
        rob_ahead = (rob_dx * agv_dx + rob_dy * agv_dy) / (max(rob_dist, 1e-6) * agv_norm)
        if rob_dist < 0.60 and rob_ahead > 0.25:
            # Robot is directly inside AGV bumper contact zone: halt AGV instead of snowplowing robot across bays.
            # If blocked for >1.2s (e.g. robot calls wait()), reverse AGV direction to break two-robot deadlock cleanly!
            self._agv_estop_timer += dt
            if self._agv_estop_timer >= 1.2 and len(self._agv_wps) > 1:
                self._agv_estop_timer = 0.0
                self._agv_dir = -self._agv_dir
                self._agv_idx = max(0, min(len(self._agv_wps) - 1, self._agv_idx + self._agv_dir))
                self.agv.state = "reversing_yield"
            else:
                self.agv.vx = 0.0
                self.agv.vy = 0.0
                self.agv.state = "bumper_estop"
        elif self._agv_pause > 0.0:
            self._agv_estop_timer = 0.0
            self._agv_pause = max(0.0, self._agv_pause - dt)
            self.agv.vx = 0.0
            self.agv.vy = 0.0
            self.agv.state = "turnaround_pause"
        else:
            self._agv_estop_timer = 0.0
            arrived = self._move_toward(self.agv, tx, ty, cfg.agv_speed, dt)
            self.agv.state = "moving_corridor"
            if arrived:
                if self._agv_idx == len(self._agv_wps) - 1:
                    self._agv_dir = -1
                    self._agv_pause = 0.65
                elif self._agv_idx == 0:
                    self._agv_dir = 1
                    self._agv_pause = 0.65
                self._agv_idx = max(0, min(len(self._agv_wps) - 1, self._agv_idx + self._agv_dir))

        # 2. Floor Technician patrol loop (politely sidesteps if rover is very close)
        d_tech = math.hypot(self.tech.x - robot_x, self.tech.y - robot_y)
        if d_tech < 1.3:
            away_x = self.tech.x - robot_x
            away_y = self.tech.y - robot_y
            norm = max(math.hypot(away_x, away_y), 1e-6)
            rm = self.world.room_map[self.world.room_at(self.tech.x, self.tech.y)]
            lim = rm.size * 0.38
            tgt_x = max(rm.center_x - lim, min(rm.center_x + lim, self.tech.x + 0.55 * (away_x / norm)))
            tgt_y = max(rm.center_y - lim, min(rm.center_y + lim, self.tech.y + 0.55 * (away_y / norm)))
            self._move_toward(self.tech, tgt_x, tgt_y, cfg.tech_speed * 1.15, dt)
            self.tech.state = "stepping_aside"
        else:
            tx, ty = self._tech_wps[self._tech_idx]
            if self._move_toward(self.tech, tx, ty, cfg.tech_speed, dt):
                self._tech_idx = (self._tech_idx + 1) % len(self._tech_wps)
            self.tech.state = "patrolling"

    def query_comms(self, target_id: str, topic: str, robot_room: str) -> dict[str, Any]:
        if self.world.room_map[robot_room].rf_dead_zone:
            return {"ok": False, "error": "ERR_RF_DEAD_ZONE", "target_id": target_id}
        tid = target_id.lower().strip()
        if tid in ("tech_1", "tech", "technician"):
            tech_room = self.world.room_at(self.tech.x, self.tech.y)
            return self.tech_brain.respond(topic, {"robot_room": robot_room, "tech_room": tech_room})
        if tid in ("dispatch", "control_room"):
            return {
                "ok": True,
                "target_id": "dispatch",
                "topic": topic,
                "reply": (
                    "Control Room: Shift handover active. Query CMMS records for blueprints/permits "
                    "and check tech_1 on channel for recent retrofit memos. [TRUNCATED 88B]"
                ),
            }
        return {"ok": False, "error": f"NO_RESPONSE:{target_id}"}
