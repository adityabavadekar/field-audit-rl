"""Deterministic finite-state machine for industrial moving traffic (Pallet AGV)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from fieldaudit.constants import NPC_PARAMS
from fieldaudit.world.types import FacilityWorld


@dataclass
class DynamicEntityState:
    entity_id: str
    kind: str
    x: float
    y: float
    vx: float
    vy: float
    yaw: float
    radius: float
    state: str


class DynamicEntityManager:
    """Steps deterministic kinematics for industrial moving traffic: agv_01."""

    def __init__(self, world: FacilityWorld) -> None:
        self.world = world
        cfg = world.dynamic_cfg

        self._agv_wps = list(cfg.agv_waypoints)
        self._agv_idx = 0
        self._agv_dir = 1
        self._agv_pause = 0.0
        self._agv_estop_timer = 0.0
        ax0, ay0 = self._agv_wps[0]
        self.agv = DynamicEntityState("agv_01", "agv", ax0, ay0, 0.0, 0.0, 0.0, NPC_PARAMS.agv_radius_m, "moving_corridor")

    @property
    def entities(self) -> tuple[DynamicEntityState, ...]:
        return (self.agv,)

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
        """Advance agv_01 deterministically by dt seconds."""
        cfg = self.world.dynamic_cfg

        if cfg.agv_speed > 1e-4:
            tx, ty = self._agv_wps[self._agv_idx]
            agv_dx, agv_dy = tx - self.agv.x, ty - self.agv.y
            agv_norm = math.hypot(agv_dx, agv_dy)
            agv_ux, agv_uy = (agv_dx / agv_norm, agv_dy / agv_norm) if agv_norm > 1e-4 else (math.cos(self.agv.yaw), math.sin(self.agv.yaw))
            rob_dx, rob_dy = robot_x - self.agv.x, robot_y - self.agv.y
            rob_dist = math.hypot(rob_dx, rob_dy)
            forward_proj = rob_dx * agv_ux + rob_dy * agv_uy
            lateral_dist = abs(-rob_dx * agv_uy + rob_dy * agv_ux)
            if rob_dist < NPC_PARAMS.agv_bumper_estop_m and -0.15 < forward_proj < NPC_PARAMS.agv_bumper_estop_m and lateral_dist < NPC_PARAMS.agv_estop_lateral_m:
                self._agv_estop_timer += dt
                if self._agv_estop_timer >= NPC_PARAMS.agv_estop_reverse_s and len(self._agv_wps) > 1:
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
                        self._agv_pause = cfg.agv_pause_s
                    elif self._agv_idx == 0:
                        self._agv_dir = 1
                        self._agv_pause = cfg.agv_pause_s
                    self._agv_idx = max(0, min(len(self._agv_wps) - 1, self._agv_idx + self._agv_dir))
        else:
            self.agv.vx = 0.0
            self.agv.vy = 0.0
            self.agv.state = "parked"
