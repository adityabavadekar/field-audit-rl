"""Industrial MuJoCo controller: ISO 3691-4 mobility, odometry drift, docking, doors, and operate_mechanism."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import imageio.v2 as imageio
import mujoco
import numpy as np

from fieldaudit.logging import get_logger
from fieldaudit.schemas import EnvConfig, RobotPose
from fieldaudit.sim.builder import TRACK_HALF_WIDTH, WHEEL_RADIUS, yaw_to_quat
from fieldaudit.sim.npcs import DynamicEntityManager, NPCBrain
from fieldaudit.world.types import FacilityWorld, SensorFaultSpec, WallSegment

logger = get_logger("sim.controller")

StepCallback = Callable[[mujoco.MjModel, mujoco.MjData], None]


@dataclass(frozen=True)
class SensorProofRecord:
    """Timestamped, asset-specific physical sensor proof minted on healthy, fresh scans."""

    reading_id: str
    step: int
    sim_time: float
    modality: str  # "thermal" | "gas" | "acoustic_leak" | "acoustic_electrical" | "acoustic_mechanical" | "visual_puddle"
    room_id: str
    asset_ids: tuple[str, ...]
    value: float


@dataclass(frozen=True)
class DriveResult:
    status: str  # "arrived" | "stalled" | "timeout" | "reflex_stop" | "battery_depleted" | "nan_guard"
    speed_mode: str
    target_x: float
    target_y: float
    final_x: float
    final_y: float
    distance_remaining: float
    ctrl_steps: int
    physics_steps: int
    wall_collisions: int
    entity_collisions: int
    battery_used: float
    reflex_event: str | None = None
    reflex_detail: str | None = None


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _segment_intersects_aabb(
    ax: float, ay: float, bx: float, by: float, wall: WallSegment
) -> bool:
    min_x, max_x = wall.x - wall.half_x, wall.x + wall.half_x
    min_y, max_y = wall.y - wall.half_y, wall.y + wall.half_y
    dx, dy = bx - ax, by - ay
    tmin, tmax = 0.0, 1.0
    for origin, delta, lo, hi in ((ax, dx, min_x, max_x), (ay, dy, min_y, max_y)):
        if abs(delta) < 1e-9:
            if origin < lo or origin > hi:
                return False
        else:
            inv = 1.0 / delta
            t1, t2 = (lo - origin) * inv, (hi - origin) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def _corrupt_ocr(text: str, rng: np.random.Generator, drop_prob: float) -> str:
    return "".join("?" if (ch.isalnum() and float(rng.random()) < drop_prob) else ch for ch in text)


class FaultRuntime:
    """Tracks active vs. recovered sensor faults during an episode."""

    def __init__(self, specs: tuple[SensorFaultSpec, ...]) -> None:
        self.specs = specs
        self.recovered: set[str] = set()
        self.diagnosed: set[str] = set()
        self.recovery_attempted: set[str] = set()

    def active_fault(self, subsystem: str, step: int) -> SensorFaultSpec | None:
        for spec in self.specs:
            if spec.subsystem == subsystem and step >= spec.trigger_step and subsystem not in self.recovered:
                return spec
        return None

    def all_triggered(self, step: int) -> list[SensorFaultSpec]:
        return [s for s in self.specs if step >= s.trigger_step]

    def recover(self, subsystem: str, action: str, step: int) -> dict[str, Any]:
        self.recovery_attempted.add(subsystem)
        fault = self.active_fault(subsystem, step)
        if fault is None:
            return {"ok": True, "subsystem": subsystem, "action": action, "status": "NO_FAULT_ACTIVE"}
        if fault.fault_class == "HARD_DROPOUT":
            return {
                "ok": False,
                "subsystem": subsystem,
                "action": action,
                "status": "UNRECOVERABLE_HARD_FAULT",
                "fault_code": fault.fault_code,
            }
        if fault.fault_class == "BIAS_DRIFT" and action == "tare":
            self.recovered.add(subsystem)
            return {"ok": True, "subsystem": subsystem, "action": action, "status": "RECOVERED_TARED"}
        if fault.fault_class == "STUCK_AT" and action == "driver_restart":
            self.recovered.add(subsystem)
            return {"ok": True, "subsystem": subsystem, "action": action, "status": "RECOVERED_RESTARTED"}
        return {
            "ok": False,
            "subsystem": subsystem,
            "action": action,
            "status": "WRONG_RECOVERY_ACTION",
            "hint": "Consult diagnostics fault code manual for matching recovery action.",
        }


class SimController:
    """Owns MuJoCo state, ISO 3691-4 safety reflexes, odometry drift, actuated mechanisms, and sensing."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        world: FacilityWorld,
        config: EnvConfig,
        rng: np.random.Generator,
        *,
        tech_brain: NPCBrain | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.world = world
        self.config = config
        self._rng = rng

        self.npcs = DynamicEntityManager(world, tech_brain=tech_brain)
        self.faults = FaultRuntime(world.faults)

        self.battery: float = (
            float(world.initial_battery_override)
            if world.initial_battery_override is not None
            else config.max_battery
        )
        self.snapshots_remaining: int = config.max_snapshots
        self.snapshots_used: int = 0
        self.total_physics_steps: int = 0
        self.wall_collisions: int = 0
        self.entity_collisions: int = 0
        self.nan_faults: int = 0
        self.active_reflex: str | None = None

        # Accumulated odometry drift (resettable via relocalize())
        self._odom_drift_x: float = 0.0
        self._odom_drift_y: float = 0.0
        self._odom_drift_yaw: float = 0.0
        self._distance_since_reloc: float = 0.0

        # Mutable mechanism & motorized door states
        self.mechanism_states: dict[str, float | str] = {
            m.entity_id: m.initial_setting for m in world.mechanisms
        }
        self._fan_on_time: dict[str, float] = {}
        self.door_states: dict[str, str] = {
            d.door_id: ("closed" if d.initially_closed else "open")
            for d in world.doorways
            if d.door_id
        }

        # Physical evidence ledger (healthy fresh readings ONLY, timestamped + asset-specific provenance)
        self.proof_ledger: list[SensorProofRecord] = []
        self._scan_seq: int = 0
        self.verified_modalities: dict[tuple[str, str], set[str]] = {}
        self.verified_puddle_rooms: set[str] = set()
        self.verified_thermal_rooms: dict[str, float] = {}
        self.verified_gas_rooms: dict[str, float] = {}
        self.verified_acoustic_rooms: dict[str, float] = {}

        self._last_thermal_c: float = 22.0
        self._last_gas_ppm: float = 5.0
        self._snap_renderer: mujoco.Renderer | None = None

        # Cache MuJoCo IDs
        self._chassis_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_chassis")
        self._left_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_wheel_vel")
        self._right_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_wheel_vel")

        self._mocap_ids: dict[str, int] = {}
        self._mocap_z: dict[str, float] = {"agv_01": 0.16, "tech_1": 0.0}
        for ename in ("agv_01", "tech_1"):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ename)
            if bid >= 0:
                self._mocap_ids[ename] = int(model.body_mocapid[bid])

        self._robot_geom_ids: set[int] = set()
        self._wall_geom_ids: set[int] = set()
        self._entity_geom_ids: set[int] = set()
        for gid in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname in ("robot_bumper", "robot_deck"):
                self._robot_geom_ids.add(gid)
            elif gname.startswith(("wall_", "static_", "geom_door_")):
                self._wall_geom_ids.add(gid)
            elif gname in ("geom_agv_01", "geom_tech_1"):
                self._entity_geom_ids.add(gid)

        self._wall_cooldown = 0
        self._entity_cooldown = 0
        self._sync_mocap()
        mujoco.mj_forward(self.model, self.data)

    def close(self) -> None:
        if self._snap_renderer is not None:
            self._snap_renderer.close()
            self._snap_renderer = None

    def _sync_mocap(self) -> None:
        for ent in self.npcs.entities:
            mid = self._mocap_ids.get(ent.entity_id)
            if mid is not None and mid >= 0:
                self.data.mocap_pos[mid] = [ent.x, ent.y, self._mocap_z[ent.entity_id]]
                self.data.mocap_quat[mid] = yaw_to_quat(ent.yaw)

    def _true_xy_yaw(self) -> tuple[float, float, float]:
        pos = self.data.xpos[self._chassis_body_id]
        quat = self.data.xquat[self._chassis_body_id]
        w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return float(pos[0]), float(pos[1]), yaw

    def get_pose(self) -> RobotPose:
        """Return robot pose with realistic accumulated odometry drift + uncertainty."""
        rx, ry, yaw = self._true_xy_yaw()
        est_x = rx + self._odom_drift_x
        est_y = ry + self._odom_drift_y
        est_yaw = _wrap_angle(yaw + self._odom_drift_yaw)
        unc = round(math.hypot(self._odom_drift_x, self._odom_drift_y) + 0.01 * self._distance_since_reloc, 3)
        return RobotPose(
            x=round(est_x, 4),
            y=round(est_y, 4),
            yaw=round(est_yaw, 4),
            room_id=self.world.room_at(rx, ry),
            odom_uncertainty_m=unc,
        )

    def _has_line_of_sight(self, ax: float, ay: float, bx: float, by: float) -> bool:
        for wall in self.world.walls:
            if _segment_intersects_aabb(ax, ay, bx, by, wall):
                return False
        # Closed motorized doors also occlude line of sight
        for door in self.world.doorways:
            if door.door_id and self.door_states.get(door.door_id) == "closed":
                hx = door.width * 0.5 if door.orientation == "horizontal" else 0.08
                hy = 0.08 if door.orientation == "horizontal" else door.width * 0.5
                if _segment_intersects_aabb(ax, ay, bx, by, WallSegment(door.door_id, door.x, door.y, hx, hy, 1.0)):
                    return False
        return True

    def _check_contacts(self) -> tuple[bool, bool]:
        touching_wall = False
        touching_entity = False
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in self._robot_geom_ids:
                other = g2
            elif g2 in self._robot_geom_ids:
                other = g1
            else:
                continue
            if other in self._wall_geom_ids:
                touching_wall = True
            elif other in self._entity_geom_ids:
                touching_entity = True

        # Triggering AGV bumper E-stop counts as a traffic-lane safety intrusion even though mocap halts instead of bulldozing
        if self.npcs.agv.state == "bumper_estop":
            touching_entity = True

        new_wall = touching_wall and self._wall_cooldown == 0
        self._wall_cooldown = 20 if touching_wall else max(0, self._wall_cooldown - 1)

        new_entity = touching_entity and self._entity_cooldown == 0
        self._entity_cooldown = 25 if touching_entity else max(0, self._entity_cooldown - 1)
        return new_wall, new_entity

    def _step_physics(self, left_vel: float, right_vel: float) -> bool:
        dt_ctrl = self.config.physics_timestep * self.config.nstep
        rx0, ry0, _ = self._true_xy_yaw()
        self.npcs.step(dt_ctrl, rx0, ry0)
        self._sync_mocap()

        self.data.ctrl[self._left_act_id] = float(np.clip(left_vel, -20.0, 20.0))
        self.data.ctrl[self._right_act_id] = float(np.clip(right_vel, -20.0, 20.0))
        mujoco.mj_step(self.model, self.data, nstep=self.config.nstep)
        self.total_physics_steps += self.config.nstep

        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            self.nan_faults += 1
            logger.warning("NaN/Inf detected in MuJoCo state; resetting simulation safely.")
            mujoco.mj_resetData(self.model, self.data)
            self._sync_mocap()
            mujoco.mj_forward(self.model, self.data)
            return False

        rx1, ry1, _ = self._true_xy_yaw()
        ds = math.hypot(rx1 - rx0, ry1 - ry0)
        if ds > 1e-4:
            self._distance_since_reloc += ds
            # Realistic slow odometry drift (~1.2% of distance traveled)
            self._odom_drift_x += float(self._rng.normal(0.0, 0.008 * ds))
            self._odom_drift_y += float(self._rng.normal(0.0, 0.008 * ds))
            self._odom_drift_yaw = _wrap_angle(self._odom_drift_yaw + float(self._rng.normal(0.0, 0.004 * ds)))
        return True

    def _check_safety_reflex(
        self, rx: float, ry: float, goal_ux: float, goal_uy: float, speed_mode: str
    ) -> tuple[str | None, str | None]:
        """ISO 3691-4 / Nav2 monitored stop reflex evaluated on every physics tick."""
        for ent in self.npcs.entities:
            dx, dy = ent.x - rx, ent.y - ry
            dist = math.hypot(dx, dy)
            if dist > 1.5 or not self._has_line_of_sight(rx, ry, ent.x, ent.y):
                continue
            moving_toward = (dx * goal_ux + dy * goal_uy) / max(dist, 1e-6) > 0.15
            inner_stop = 0.98 if ent.kind == "agv" else 0.86
            if moving_toward and dist < inner_stop:
                return (
                    "REFLEX_COLLISION_OR_HUMAN_STOP",
                    f"ISO 3691-4 monitored stop near {ent.entity_id} ({ent.kind}, d={dist:.2f}m); wait() or reroute.",
                )
            if speed_mode == "operating" and moving_toward and dist < 1.18:
                return (
                    "REFLEX_COLLISION_OR_HUMAN_STOP",
                    f"Operating-speed stop near {ent.entity_id} ({ent.kind}, d={dist:.2f}m); switch to speed_mode='restricted' or wait().",
                )

        for hz in self.world.hazards:
            if (
                hz.fault_code == "thermal_overload"
                and hz.surface_finish != "bare_stainless"
                and (22.0 + hz.peak_reading) >= 68.0
            ):
                dx, dy = hz.x - rx, hz.y - ry
                dist = math.hypot(dx, dy)
                moving_toward = (dx * goal_ux + dy * goal_uy) / max(dist, 1e-6) > 0.15
                if moving_toward and dist < 0.85 and self._has_line_of_sight(rx, ry, hz.x, hz.y):
                    return (
                        "REFLEX_THERMAL_STANDOFF",
                        f"Ambient heat >68C near {hz.room_id} ({dist:.2f}m); standoff scan_thermal required.",
                    )

        return None, None

    # ------------------------------------------------------------------
    # Mobility, Localization, Docking & Door Access (ISO 3691-4 / GraphNav)
    # ------------------------------------------------------------------

    def navigate_to(
        self,
        target_x: float,
        target_y: float,
        *,
        speed_mode: str = "operating",
        on_step: StepCallback | None = None,
    ) -> DriveResult:
        start_battery = self.battery
        start_phys = self.total_physics_steps
        rx0, ry0, _ = self._true_xy_yaw()
        init_dist = math.hypot(target_x - rx0, target_y - ry0)

        if self.battery <= 0.0:
            p = self.get_pose()
            return DriveResult("battery_depleted", speed_mode, target_x, target_y, p.x, p.y, round(init_dist, 3), 0, 0, 0, 0, 0.0)

        if self.battery < 12.0 and init_dist > 3.2:
            self.active_reflex = "REFLEX_LOW_BATTERY_LOCK"
            p = self.get_pose()
            return DriveResult(
                "reflex_stop", speed_mode, target_x, target_y, p.x, p.y, round(init_dist, 3), 0, 0, 0, 0, 0.0,
                "REFLEX_LOW_BATTERY_LOCK",
                "Battery < 12%; dock_and_charge('dock_r0') or submit partial mission.",
            )

        self.active_reflex = None
        max_ctrl = self.config.max_drive_ctrl_steps
        arrival_tol = 0.25
        max_v, max_omega = (0.58, 2.2) if speed_mode == "restricted" else (1.18, 3.2)
        stall_window = 50 if speed_mode == "restricted" else 42
        stall_min = 0.032 if speed_mode == "restricted" else 0.045
        pos_hist: deque[tuple[float, float]] = deque(maxlen=stall_window)

        local_wall = 0
        local_entity = 0
        status = "timeout"
        reflex_event: str | None = None
        reflex_detail: str | None = None
        ctrl_steps = 0

        for ctrl_steps in range(1, max_ctrl + 1):
            rx, ry, yaw = self._true_xy_yaw()
            # Controller targets the goal in estimated odometry frame (so large drift degrades accuracy!)
            est_x, est_y = rx + self._odom_drift_x, ry + self._odom_drift_y
            dx, dy = target_x - est_x, target_y - est_y
            dist = math.hypot(dx, dy)
            if dist <= arrival_tol:
                status = "arrived"
                break

            r_ev, r_det = self._check_safety_reflex(rx, ry, dx / max(dist, 1e-6), dy / max(dist, 1e-6), speed_mode)
            if r_ev is not None:
                status = "reflex_stop"
                reflex_event, reflex_detail = r_ev, r_det
                self.active_reflex = r_ev
                if r_ev == "REFLEX_THERMAL_STANDOFF":
                    for _ in range(10):
                        self._step_physics(-5.0, -5.0)
                        if on_step is not None:
                            on_step(self.model, self.data)
                break

            desired_yaw = math.atan2(dy, dx)
            heading_err = _wrap_angle(desired_yaw - yaw)
            if abs(heading_err) > 0.75:
                v_cmd = 0.0
                omega_cmd = float(np.clip(2.6 * heading_err, -max_omega, max_omega))
            else:
                align_scale = max(0.25, math.cos(heading_err))
                v_cmd = min(max_v, 1.35 * dist) * align_scale
                omega_cmd = float(np.clip(2.8 * heading_err, -max_omega, max_omega))

            left_vel = (v_cmd - omega_cmd * TRACK_HALF_WIDTH) / WHEEL_RADIUS
            right_vel = (v_cmd + omega_cmd * TRACK_HALF_WIDTH) / WHEEL_RADIUS

            ok = self._step_physics(left_vel, right_vel)
            if on_step is not None:
                on_step(self.model, self.data)
            if not ok:
                status = "nan_guard"
                break

            new_wall, new_entity = self._check_contacts()
            if new_wall:
                self.wall_collisions += 1
                local_wall += 1
            if new_entity:
                self.entity_collisions += 1
                local_entity += 1

            effort = 0.5 * (abs(left_vel) + abs(right_vel)) / 20.0
            mult = 0.60 if speed_mode == "restricted" else 1.0
            self.battery = max(0.0, self.battery - (0.010 + 0.045 * effort) * mult)
            if self.battery <= 0.0:
                status = "battery_depleted"
                break

            if abs(heading_err) > 0.75:
                pos_hist.clear()
            else:
                pos_hist.append((rx, ry))
                if len(pos_hist) == stall_window:
                    ox, oy = pos_hist[0]
                    if math.hypot(rx - ox, ry - oy) < stall_min:
                        status = "stalled"
                        break

        for _ in range(4):
            if not self._step_physics(0.0, 0.0):
                status = "nan_guard"
                break
            if on_step is not None:
                on_step(self.model, self.data)

        p = self.get_pose()
        return DriveResult(
            status=status,
            speed_mode=speed_mode,
            target_x=round(target_x, 3),
            target_y=round(target_y, 3),
            final_x=p.x,
            final_y=p.y,
            distance_remaining=round(math.hypot(target_x - p.x, target_y - p.y), 3),
            ctrl_steps=ctrl_steps,
            physics_steps=self.total_physics_steps - start_phys,
            wall_collisions=local_wall,
            entity_collisions=local_entity,
            battery_used=round(start_battery - self.battery, 3),
            reflex_event=reflex_event,
            reflex_detail=reflex_detail,
        )

    def wait(self, seconds: float, *, on_step: StepCallback | None = None) -> dict[str, Any]:
        dt_ctrl = self.config.physics_timestep * self.config.nstep
        n_ticks = max(1, int(round(seconds / dt_ctrl)))
        for _ in range(n_ticks):
            self._step_physics(0.0, 0.0)
            if on_step is not None:
                on_step(self.model, self.data)
            self.battery = max(0.0, self.battery - 0.005)
            if self.battery <= 0.0:
                break
        self.active_reflex = None
        return {
            "ok": True,
            "waited_sec": round(n_ticks * dt_ctrl, 2),
            "sim_time": round(float(self.data.time), 2),
            "agv_room": self.world.room_at(self.npcs.agv.x, self.npcs.agv.y),
            "tech_room": self.world.room_at(self.npcs.tech.x, self.npcs.tech.y),
        }

    def relocalize(self, *, on_step: StepCallback | None = None) -> dict[str, Any]:
        """Reset accumulated odometry drift via fiducial / LiDAR landmark alignment."""
        prev_drift = round(math.hypot(self._odom_drift_x, self._odom_drift_y), 4)
        self.battery = max(0.0, self.battery - 0.35)
        dt_ctrl = self.config.physics_timestep * self.config.nstep
        for _ in range(max(1, int(round(0.4 / dt_ctrl)))):
            self._step_physics(0.0, 0.0)
            if on_step is not None:
                on_step(self.model, self.data)
        self._odom_drift_x = 0.0
        self._odom_drift_y = 0.0
        self._odom_drift_yaw = 0.0
        self._distance_since_reloc = 0.0
        pose = self.get_pose()
        return {
            "ok": True,
            "cleared_drift_m": prev_drift,
            "pose": pose.model_dump(),
        }

    def dock_and_charge(
        self, dock_id: str, target_pct: int, *, on_step: StepCallback | None = None
    ) -> dict[str, Any]:
        """Autonomously dock and recharge while mission clock and dynamic traffic continue advancing."""
        dock = next((d for d in self.world.docks if d.dock_id == dock_id), None)
        if dock is None:
            return {"ok": False, "error": f"UNKNOWN_DOCK:{dock_id}"}
        rx, ry, _ = self._true_xy_yaw()
        dist = math.hypot(dock.x - rx, dock.y - ry)
        if dist > self.config.dock_range:
            return {
                "ok": False,
                "error": "ERR_OUT_OF_REACH",
                "dock_id": dock_id,
                "dock_xy": [round(dock.x, 2), round(dock.y, 2)],
                "distance_m": round(dist, 2),
                "max_dock_range_m": self.config.dock_range,
            }

        target = min(max(100.0, self.config.max_battery), float(target_pct))
        if self.battery >= target:
            return {"ok": True, "dock_id": dock_id, "battery": round(self.battery, 2), "charged_sec": 0.0}

        dt_ctrl = self.config.physics_timestep * self.config.nstep
        charge_rate_per_sec = 14.0  # ~7s to charge 100% -> meaningful mission-clock cost!
        ticks = 0
        while self.battery < target and ticks < 450:
            self._step_physics(0.0, 0.0)
            if on_step is not None:
                on_step(self.model, self.data)
            self.battery = min(target, self.battery + charge_rate_per_sec * dt_ctrl)
            ticks += 1
        self.active_reflex = None
        return {
            "ok": True,
            "dock_id": dock_id,
            "battery": round(self.battery, 2),
            "charged_sec": round(ticks * dt_ctrl, 2),
            "sim_time": round(float(self.data.time), 2),
        }

    def request_door_access(
        self, door_id: str, *, on_step: StepCallback | None = None
    ) -> dict[str, Any]:
        """Access-control API opening a motorized sliding door via its real MuJoCo slide actuator."""
        door = next((d for d in self.world.doorways if d.door_id == door_id), None)
        if door is None:
            return {"ok": False, "error": f"UNKNOWN_DOOR:{door_id}"}
        rx, ry, _ = self._true_xy_yaw()
        dist = math.hypot(door.x - rx, door.y - ry)
        if dist > self.config.door_access_range:
            return {
                "ok": False,
                "error": "ERR_OUT_OF_REACH",
                "door_id": door_id,
                "distance_m": round(dist, 2),
                "max_range_m": self.config.door_access_range,
            }
        if door.interlock_entity and self.mechanism_states.get(door.interlock_entity) not in (0.0, "off", "closed"):
            return {"ok": False, "error": "ERR_INTERLOCK_LOCKED", "door_id": door_id, "interlock": door.interlock_entity}

        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{door_id}")
        if aid >= 0:
            self.data.ctrl[aid] = self.config.wall_height + 0.14
        for _ in range(32):
            self._step_physics(0.0, 0.0)
            if on_step is not None:
                on_step(self.model, self.data)
        self.battery = max(0.0, self.battery - 0.35)
        self.door_states[door_id] = "open"
        return {"ok": True, "door_id": door_id, "state": "open", "sim_time": round(float(self.data.time), 2)}

    # ------------------------------------------------------------------
    # Single Unified Physical Actuation Tool: operate_mechanism()
    # ------------------------------------------------------------------

    def operate_mechanism(
        self, entity_id: str, setting: float | str, *, on_step: StepCallback | None = None
    ) -> dict[str, Any]:
        """Physically actuate valves, switches/fans, doors, or light crates over MuJoCo substeps."""
        if self.active_reflex in ("REFLEX_COLLISION_OR_HUMAN_STOP", "REFLEX_THERMAL_STANDOFF"):
            return {"ok": False, "error": "ERR_REFLEX_ACTIVE", "active_reflex": self.active_reflex}

        rx, ry, _ = self._true_xy_yaw()
        self.battery = max(0.0, self.battery - 0.15)  # lightweight IK/precheck cost; full actuation cost applied once in reach

        # 1. Heavy immovable racks (> 11 kg limit) -> ERR_OVER_TORQUE
        rack = next((s for s in self.world.static_obstacles if s.obstacle_id == entity_id), None)
        if rack is not None:
            dist = math.hypot(rack.x - rx, rack.y - ry)
            if dist > self.config.arm_reach + 0.35:
                return {"ok": False, "error": "ERR_OUT_OF_REACH", "entity_id": entity_id, "distance_m": round(dist, 2)}
            return {
                "ok": False,
                "error": "ERR_OVER_TORQUE",
                "entity_id": entity_id,
                "mass_kg": rack.mass_kg,
                "arm_limit_kg": 11.0,
            }

        # 2. Light movable crates (< 11 kg) -> bounded physical MuJoCo push force over 30 substeps
        deb = next((d for d in self.world.debris if d.debris_id == entity_id), None)
        if deb is not None:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"debris_{deb.debris_id}")
            bx, by = (float(self.data.xpos[bid][0]), float(self.data.xpos[bid][1])) if bid >= 0 else (deb.x, deb.y)
            dist = math.hypot(bx - rx, by - ry)
            if dist > self.config.arm_reach + 0.25 or not self._has_line_of_sight(rx, ry, bx, by):
                return {"ok": False, "error": "ERR_OUT_OF_REACH", "entity_id": entity_id, "distance_m": round(dist, 2)}
            if setting != "clear":
                return {"ok": False, "error": "INVALID_SETTING_FOR_CRATE", "expected": "clear"}
            # Push crate cleanly out of doorway centerline toward the safest open corner away from all room doorways
            rm_deb = self.world.room_map[self.world.room_at(bx, by)]
            rm_doors = [dw for dw in self.world.doorways if rm_deb.room_id in (dw.room_a, dw.room_b)]
            best_corner = (rm_deb.center_x, rm_deb.center_y)
            best_score = -1.0
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    cx_ = rm_deb.center_x + sx * 1.15
                    cy_ = rm_deb.center_y + sy * 1.15
                    min_d = min((math.hypot(cx_ - dw.x, cy_ - dw.y) for dw in rm_doors), default=2.0)
                    # Prefer corners away from both doorways and the robot itself
                    score = min_d + 0.35 * math.hypot(cx_ - rx, cy_ - ry)
                    if score > best_score:
                        best_score = score
                        best_corner = (cx_, cy_)
            px, py = best_corner[0] - bx, best_corner[1] - by
            pnorm = max(math.hypot(px, py), 1e-6)
            fx, fy = 85.0 * (px / pnorm), 85.0 * (py / pnorm)
            for _ in range(28):
                if bid >= 0:
                    self.data.xfrc_applied[bid, :3] = [fx, fy, 0.0]
                self._step_physics(0.0, 0.0)
                if on_step is not None:
                    on_step(self.model, self.data)
            if bid >= 0:
                self.data.xfrc_applied[bid, :] = 0.0
            nx_, ny_ = (float(self.data.xpos[bid][0]), float(self.data.xpos[bid][1])) if bid >= 0 else (bx, by)
            moved = round(math.hypot(nx_ - bx, ny_ - by), 3)
            self.battery = max(0.0, self.battery - 0.8)
            return {
                "ok": moved >= 0.08,
                "entity_id": entity_id,
                "action": "clear",
                "displacement_m": moved,
                "new_pos": [round(nx_, 2), round(ny_, 2)],
                "error": None if moved >= 0.08 else "ERR_JAMMED_OR_BLOCKED",
            }

        # 3. Motorized/manual doors ("open" | "close") with jam check
        door = next((d for d in self.world.doorways if d.door_id == entity_id), None)
        if door is not None:
            dist = math.hypot(door.x - rx, door.y - ry)
            if dist > self.config.arm_reach + 0.35:
                return {"ok": False, "error": "ERR_OUT_OF_REACH", "entity_id": entity_id, "distance_m": round(dist, 2)}
            if setting == "close":
                # Check if any crate sits inside the door path -> ERR_JAMMED_OR_BLOCKED!
                for d_item in self.world.debris:
                    bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"debris_{d_item.debris_id}")
                    bx, by = float(self.data.xpos[bid][0]), float(self.data.xpos[bid][1])
                    if math.hypot(bx - door.x, by - door.y) < 0.65:
                        return {"ok": False, "error": "ERR_JAMMED_OR_BLOCKED", "blocking_entity": d_item.debris_id}
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{entity_id}")
                if aid >= 0:
                    self.data.ctrl[aid] = 0.0
                for _ in range(28):
                    self._step_physics(0.0, 0.0)
                    if on_step is not None:
                        on_step(self.model, self.data)
                self.door_states[entity_id] = "closed"
                return {"ok": True, "entity_id": entity_id, "new_state": "closed"}
            if setting == "open":
                return self.request_door_access(entity_id, on_step=on_step)
            return {"ok": False, "error": "INVALID_SETTING_FOR_DOOR"}

        # 4. Facility mechanisms: valve (0.0..1.0 hinge joint), light ("on"|"off"), exhaust_fan ("on"|"off")
        mech = next((m for m in self.world.mechanisms if m.entity_id == entity_id), None)
        if mech is None:
            return {"ok": False, "error": f"UNKNOWN_ENTITY:{entity_id}"}

        dist = math.hypot(mech.x - rx, mech.y - ry)
        has_los = self._has_line_of_sight(rx, ry, mech.x, mech.y)
        if dist > self.config.arm_reach or not has_los:
            err_payload: dict[str, Any] = {
                "ok": False,
                "error": "ERR_OUT_OF_REACH",
                "entity_id": entity_id,
                "distance_m": round(dist, 2),
                "arm_reach_m": self.config.arm_reach,
            }
            if has_los:
                err_payload["target_xy"] = [round(mech.x, 2), round(mech.y, 2)]
            return err_payload

        self.battery = max(0.0, self.battery - 0.65)

        if mech.mechanism_type == "valve":
            if setting in ("close", "off"):
                val = 0.0
            elif setting in ("open", "on"):
                val = 1.0
            elif isinstance(setting, (int, float)):
                val = float(np.clip(setting, 0.0, 1.0))
            else:
                return {"ok": False, "error": "INVALID_VALVE_SETTING"}

            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{mech.entity_id}")
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"jnt_{mech.entity_id}")
            target_rad = val * 6.283
            if aid >= 0:
                self.data.ctrl[aid] = target_rad
            for _ in range(25):
                self._step_physics(0.0, 0.0)
                if on_step is not None:
                    on_step(self.model, self.data)
            actual_rad = float(self.data.qpos[self.model.jnt_qposadr[jid]]) if jid >= 0 else target_rad
            self.mechanism_states[entity_id] = round(val, 2)
            return {
                "ok": True,
                "entity_id": entity_id,
                "mechanism_type": "valve",
                "setting": round(val, 2),
                "joint_angle_rad": round(actual_rad, 2),
                "leak_isolated": val <= 0.05,
            }

        if setting not in ("on", "off"):
            return {"ok": False, "error": "EXPECTED_ON_OR_OFF"}
        for _ in range(10):
            self._step_physics(0.0, 0.0)
            if on_step is not None:
                on_step(self.model, self.data)
        self.mechanism_states[entity_id] = str(setting)
        if mech.mechanism_type == "exhaust_fan" and setting == "on":
            self._fan_on_time[mech.room_id] = float(self.data.time)
        return {
            "ok": True,
            "entity_id": entity_id,
            "mechanism_type": mech.mechanism_type,
            "new_state": str(setting),
        }

    # ------------------------------------------------------------------
    # Inspection Payload Suite (ANYmal / Spot Cam 2)
    # ------------------------------------------------------------------

    def scan_lidar(self, step: int) -> dict[str, Any]:
        self.battery = max(0.0, self.battery - 0.4)
        rx, ry, _ = self._true_xy_yaw()
        room_id = self.world.room_at(rx, ry)
        lrange = self.config.lidar_range

        obstacles: list[dict[str, Any]] = []
        for st in self.world.static_obstacles:
            d = math.hypot(st.x - rx, st.y - ry)
            if d <= lrange and self._has_line_of_sight(rx, ry, st.x, st.y):
                obstacles.append(
                    {"id": st.obstacle_id, "label": st.label, "movable": False, "mass_kg": st.mass_kg, "distance_m": round(d, 2), "x": round(st.x, 2), "y": round(st.y, 2)}
                )
        for deb in self.world.debris:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"debris_{deb.debris_id}")
            bx, by = (float(self.data.xpos[bid][0]), float(self.data.xpos[bid][1])) if bid >= 0 else (deb.x, deb.y)
            d = math.hypot(bx - rx, by - ry)
            if d <= lrange and self._has_line_of_sight(rx, ry, bx, by):
                obstacles.append(
                    {"id": deb.debris_id, "label": "light_crate", "movable": True, "mass_kg": deb.mass, "distance_m": round(d, 2), "x": round(bx, 2), "y": round(by, 2)}
                )

        moving_entities: list[dict[str, Any]] = []
        warnings: list[str] = []
        for ent in self.npcs.entities:
            dx, dy = ent.x - rx, ent.y - ry
            d = math.hypot(dx, dy)
            if d <= lrange + 1.5 and self._has_line_of_sight(rx, ry, ent.x, ent.y):
                closing = -(dx * ent.vx + dy * ent.vy) / max(d, 1e-6)
                eta = round(d / closing, 2) if closing > 0.15 else None
                moving_entities.append(
                    {
                        "moving_entity": ent.entity_id,
                        "kind": ent.kind,
                        "state": ent.state,
                        "room_id": self.world.room_at(ent.x, ent.y),
                        "x": round(ent.x, 2),
                        "y": round(ent.y, 2),
                        "vx": round(ent.vx, 2),
                        "vy": round(ent.vy, 2),
                        "distance_m": round(d, 2),
                        "closing_speed_mps": round(closing, 2),
                        "eta_sec": eta,
                    }
                )
                if eta is not None and eta <= 5.0:
                    warnings.append(f"APPROACHING {ent.entity_id}: d={d:.1f}m, v_close={closing:.2f}m/s, eta={eta:.1f}s")

        fixtures: list[dict[str, Any]] = []
        for mech in self.world.mechanisms:
            d = math.hypot(mech.x - rx, mech.y - ry)
            if d <= lrange and self._has_line_of_sight(rx, ry, mech.x, mech.y):
                fixtures.append(
                    {
                        "entity_id": mech.entity_id,
                        "kind": mech.mechanism_type,
                        "room_id": mech.room_id,
                        "state": self.mechanism_states[mech.entity_id],
                        "x": round(mech.x, 2),
                        "y": round(mech.y, 2),
                        "distance_m": round(d, 2),
                    }
                )
        for dock in self.world.docks:
            d = math.hypot(dock.x - rx, dock.y - ry)
            if d <= lrange and self._has_line_of_sight(rx, ry, dock.x, dock.y):
                fixtures.append(
                    {
                        "entity_id": dock.dock_id,
                        "kind": "charging_dock",
                        "room_id": dock.room_id,
                        "x": round(dock.x, 2),
                        "y": round(dock.y, 2),
                        "distance_m": round(d, 2),
                    }
                )

        door_list = []
        for door in self.world.doorways:
            if room_id in (door.room_a, door.room_b):
                other = door.room_b if door.room_a == room_id else door.room_a
                door_list.append(
                    {
                        "leads_to": other,
                        "door_id": door.door_id,
                        "state": self.door_states.get(door.door_id, "open") if door.door_id else "open",
                        "x": round(door.x, 2),
                        "y": round(door.y, 2),
                        "clearance_m": round(door.width, 2),
                    }
                )

        return {"ok": True, "room_id": room_id, "obstacles": obstacles, "fixtures": fixtures, "moving_entities": moving_entities, "doorways": door_list, "warnings": warnings}

    def _mint_proof(
        self, step: int, modality: str, room_id: str, asset_ids: list[str], value: float
    ) -> str:
        self._scan_seq += 1
        rid = f"SCAN-{self._scan_seq:03d}"
        self.proof_ledger.append(
            SensorProofRecord(
                reading_id=rid,
                step=step,
                sim_time=round(float(self.data.time), 2),
                modality=modality,
                room_id=room_id,
                asset_ids=tuple(sorted(set(asset_ids))),
                value=round(float(value), 3),
            )
        )
        return rid

    def scan_thermal(self, yaw_deg: float, step: int) -> dict[str, Any]:
        self.battery = max(0.0, self.battery - 0.6)
        rx, ry, _ = self._true_xy_yaw()
        room_id = self.world.room_at(rx, ry)
        room = self.world.room_map[room_id]
        fault = self.faults.active_fault("thermal", step)

        if fault is not None and fault.fault_class == "HARD_DROPOUT":
            return {"ok": False, "room_id": room_id, "status": "SENSOR_ERROR", "fault_code": fault.fault_code, "fresh": False}

        messy_roll = float(self._rng.random())
        if fault is None and messy_roll < self.config.messy_feedback_rate * 0.16:
            return {"ok": False, "room_id": room_id, "status": "TIMEOUT_RETRY", "fresh": False}

        observed_assets: list[str] = []
        if fault is not None and fault.fault_class == "STUCK_AT":
            raw_c = fault.stuck_value
            healthy = False
        else:
            srange = self.config.thermal_range
            raw_c = 22.0 + float(self._rng.normal(0.0, 0.35))
            for hz in self.world.hazards:
                if hz.room_id != room_id:
                    continue
                if hz.fault_code not in ("thermal_overload", "subfloor_coolant_seal", "mechanical_bearing_fault", "electrical_arc"):
                    continue
                d = math.hypot(hz.x - rx, hz.y - ry)
                if d > srange or not self._has_line_of_sight(rx, ry, hz.x, hz.y):
                    continue
                # Glass/acrylic cover blocks LWIR thermal imaging completely!
                if hz.surface_finish == "glass_cover":
                    continue
                # Bare polished stainless steel reflects ambient heater straight-on (|yaw_deg|<25), cool when angled!
                if hz.surface_finish == "bare_stainless":
                    if abs(yaw_deg) < 25.0:
                        raw_c += hz.peak_reading
                    else:
                        raw_c += 3.0
                    observed_assets.append(hz.asset_id)
                    continue
                # If mitigated by valve=0.0 or breaker="off", thermal fault cools down
                if hz.mitigation_entity_id:
                    st = self.mechanism_states.get(hz.mitigation_entity_id)
                    if st == "off" or (isinstance(st, (int, float)) and float(st) <= 0.05):
                        observed_assets.append(hz.asset_id)
                        continue
                falloff = max(0.35, 1.0 - 0.5 * (d / srange))
                raw_c += hz.peak_reading * falloff
                observed_assets.append(hz.asset_id)

            if fault is not None and fault.fault_class == "BIAS_DRIFT":
                raw_c += fault.bias_offset
                healthy = False
            else:
                healthy = True

        fresh, age_sec = True, 0
        if healthy and self.config.messy_feedback_rate * 0.16 <= messy_roll < self.config.messy_feedback_rate * 0.30:
            fresh, age_sec, reported_c = False, int(self._rng.integers(25, 65)), self._last_thermal_c
        else:
            reported_c = raw_c
            if healthy:
                self._last_thermal_c = raw_c

        reading_id: str | None = None
        if healthy and fresh:
            self.verified_thermal_rooms[room_id] = max(self.verified_thermal_rooms.get(room_id, 0.0), reported_c)
            if reported_c >= 35.0:
                self.verified_modalities.setdefault((room_id, "thermal"), set()).add(room_id)
            reading_id = self._mint_proof(step, "thermal", room_id, observed_assets, reported_c)

        val, unit = (round(reported_c * 9.0 / 5.0 + 32.0, 2), "F") if room.legacy_units else (round(reported_c, 2), "C")
        return {"ok": True, "reading_id": reading_id, "room_id": room_id, "yaw_deg": yaw_deg, "temperature": val, "unit": unit, "fresh": fresh, "age_sec": age_sec, "generic_redline_c": 60.0}

    def sample_gas(self, step: int) -> dict[str, Any]:
        self.battery = max(0.0, self.battery - 0.6)
        rx, ry, _ = self._true_xy_yaw()
        room_id = self.world.room_at(rx, ry)
        fault = self.faults.active_fault("gas", step)

        if fault is not None and fault.fault_class == "HARD_DROPOUT":
            return {"ok": False, "room_id": room_id, "status": "SENSOR_ERROR", "fault_code": fault.fault_code, "gas_ppm": None, "fresh": False}

        ppm = max(0.0, 5.0 + float(self._rng.normal(0.0, 0.6)))
        srange = self.config.gas_range
        observed_assets: list[str] = []
        for hz in self.world.hazards:
            if hz.room_id != room_id or hz.fault_code != "gas_leak":
                continue
            d = math.hypot(hz.x - rx, hz.y - ry)
            if d <= srange and self._has_line_of_sight(rx, ry, hz.x, hz.y):
                # Exponential venting decay if exhaust fan in this bay was turned "on"!
                decay = 1.0
                if hz.room_id in self._fan_on_time:
                    elapsed_vent = max(0.0, float(self.data.time) - self._fan_on_time[hz.room_id])
                    decay = math.exp(-0.22 * elapsed_vent)
                ppm += hz.peak_reading * max(0.4, 1.0 - 0.5 * (d / srange)) * decay
                observed_assets.append(hz.asset_id)

        if fault is not None and fault.fault_class == "STUCK_AT":
            ppm, healthy = 5.2, False
        elif fault is not None and fault.fault_class == "BIAS_DRIFT":
            ppm, healthy = ppm + 45.0, False
        else:
            healthy = True

        fresh, age_sec = True, 0
        if healthy and float(self._rng.random()) < self.config.messy_feedback_rate * 0.16:
            fresh, age_sec, ppm = False, int(self._rng.integers(20, 55)), self._last_gas_ppm
        elif healthy:
            self._last_gas_ppm = ppm

        reading_id: str | None = None
        if healthy and fresh:
            self.verified_gas_rooms[room_id] = max(self.verified_gas_rooms.get(room_id, 0.0), ppm)
            if ppm >= 30.0:
                self.verified_modalities.setdefault((room_id, "gas"), set()).add(room_id)
            reading_id = self._mint_proof(step, "gas", room_id, observed_assets, ppm)

        room = self.world.room_map[room_id]
        pval = round(14.7 + float(self._rng.normal(0.0, 0.05)), 2) if room.legacy_units else round(101.3 + float(self._rng.normal(0.0, 0.3)), 2)
        return {"ok": True, "reading_id": reading_id, "room_id": room_id, "gas_ppm": round(ppm, 2), "ambient_pressure": pval, "pressure_unit": "psi" if room.legacy_units else "kPa", "fresh": fresh, "age_sec": age_sec}

    def scan_acoustic(self, mode: str, step: int) -> dict[str, Any]:
        """Ultrasonic / acoustic spectrum scan returning raw dB, frequency band, and SNR (no pre-classified labels)."""
        self.battery = max(0.0, self.battery - 0.5)
        rx, ry, _ = self._true_xy_yaw()
        room_id = self.world.room_at(rx, ry)
        arange = self.config.acoustic_range

        ambient_db = 32.0 + float(self._rng.normal(0.0, 1.1))
        peak_db = ambient_db
        dominant_band = "ambient_background"
        observed_assets: list[str] = []
        for hz in self.world.hazards:
            if hz.room_id != room_id:
                continue
            d = math.hypot(hz.x - rx, hz.y - ry)
            if d <= arange and self._has_line_of_sight(rx, ry, hz.x, hz.y):
                if hz.acoustic_mode == mode:
                    # Physical state coupling: isolating gas valve stops pressurized hiss; tripping breaker stops HV arc!
                    if hz.mitigation_entity_id and hz.fault_code in ("gas_leak", "electrical_arc"):
                        st = self.mechanism_states.get(hz.mitigation_entity_id)
                        if st == "off" or (isinstance(st, (int, float)) and float(st) <= 0.05):
                            observed_assets.append(hz.asset_id)
                            continue
                    sig = hz.acoustic_signature_db * max(0.55, 1.0 - 0.35 * (d / arange))
                    if sig > peak_db:
                        peak_db = sig
                    if mode == "leak" and hz.fault_code == "gas_leak" and not hz.is_authorized and sig >= 55.0:
                        dominant_band = "38-42 kHz broadband"
                        observed_assets.append(hz.asset_id)
                        self.verified_modalities.setdefault((hz.room_id, "acoustic"), set()).add(hz.hazard_id)
                    elif mode == "electrical" and hz.fault_code == "electrical_arc" and sig >= 55.0:
                        dominant_band = "18-24 kHz pulsed"
                        observed_assets.append(hz.asset_id)
                        self.verified_modalities.setdefault((hz.room_id, "acoustic_electrical"), set()).add(hz.hazard_id)
                    elif mode == "mechanical" and hz.fault_code == "mechanical_bearing_fault" and sig >= 55.0:
                        dominant_band = "2.4-6.0 kHz harmonic"
                        observed_assets.append(hz.asset_id)
                        self.verified_modalities.setdefault((hz.room_id, "acoustic_mechanical"), set()).add(hz.hazard_id)

        self.verified_acoustic_rooms[room_id] = max(self.verified_acoustic_rooms.get(room_id, 0.0), peak_db)
        reading_id = self._mint_proof(step, f"acoustic_{mode}", room_id, observed_assets, peak_db)
        snr_db = round(max(0.0, peak_db - ambient_db), 1)
        return {
            "ok": True,
            "reading_id": reading_id,
            "room_id": room_id,
            "mode": mode,
            "peak_db": round(peak_db, 1),
            "dominant_band_khz": dominant_band,
            "signal_to_noise_db": snr_db,
        }

    def inspect_visual(
        self, target_id: str, spotlight: bool, step: int, *, on_step: StepCallback | None = None
    ) -> dict[str, Any]:
        """Costly optical zoom inspection: noisy edge-CV + optional real 256x256 robot_cam PNG."""
        if self.snapshots_remaining <= 0:
            return {"ok": False, "error": "snapshot_quota_exhausted", "snapshots_remaining": 0}
        if self.battery < 4.0:
            return {"ok": False, "error": "insufficient_battery_for_visual", "battery": round(self.battery, 2)}

        self.snapshots_remaining -= 1
        self.snapshots_used += 1
        self.battery = max(0.0, self.battery - (4.8 if spotlight else 3.8))

        dt_ctrl = self.config.physics_timestep * self.config.nstep
        for _ in range(max(1, int(round(0.5 / dt_ctrl)))):
            self._step_physics(0.0, 0.0)
            if on_step is not None:
                on_step(self.model, self.data)

        rx, ry, _ = self._true_xy_yaw()
        room_id = self.world.room_at(rx, ry)
        room = self.world.room_map[room_id]
        lights_on = any(
            m.room_id == room_id and m.mechanism_type == "light" and self.mechanism_states[m.entity_id] == "on"
            for m in self.world.mechanisms
        )
        lux = 1.1 if (room.is_dark and not spotlight and not lights_on) else (280.0 if spotlight else 140.0)
        is_dark_unlit = lux < 2.0

        objects: list[dict[str, Any]] = []
        vrange = self.config.visual_range
        occluded_error = False
        puddle_assets: list[str] = []
        for hz in self.world.hazards:
            if hz.room_id != room_id:
                continue
            d = math.hypot(hz.x - rx, hz.y - ry)
            if d > vrange or not self._has_line_of_sight(rx, ry, hz.x, hz.y):
                continue
            # Viewpoint occlusion trap: blocked when viewing from occluded_side!
            if hz.occluded_side == "west" and rx < hz.x - 0.15:
                occluded_error = True
                objects.append({"label": "occluded_asset", "asset_id": hz.asset_id, "occluded": True, "blocked_sector": "west"})
                continue
            if hz.has_puddle:
                objects.append(
                    {
                        "label": "floor_puddle",
                        "asset_id": hz.asset_id,
                        "room_id": hz.room_id,
                        "distance_m": round(d, 2),
                        "conf": round(max(0.35, 0.93 - 0.14 * d - (0.4 if is_dark_unlit else 0.0)), 2),
                        "blur": is_dark_unlit or d > 2.4,
                    }
                )
                if not is_dark_unlit:
                    self.verified_puddle_rooms.add(hz.room_id)
                    puddle_assets.append(hz.asset_id)
                    self.verified_modalities.setdefault((hz.room_id, "visual"), set()).add(hz.hazard_id)
            if hz.surface_finish != "painted":
                finish_desc = (
                    "bare_polished_metal"
                    if hz.surface_finish == "bare_stainless"
                    else "clear_acrylic_viewport"
                )
                objects.append({"label": "asset_surface", "asset_id": hz.asset_id, "finish": finish_desc, "distance_m": round(d, 2)})

        for mech in self.world.mechanisms:
            d = math.hypot(mech.x - rx, mech.y - ry)
            if d <= vrange and self._has_line_of_sight(rx, ry, mech.x, mech.y):
                blur = is_dark_unlit or d > 2.2
                drop_p = 0.6 if is_dark_unlit else (0.25 if d > 2.2 else 0.03)
                objects.append(
                    {
                        "label": "placard",
                        "entity_id": mech.entity_id,
                        "setting": self.mechanism_states[mech.entity_id],
                        "x": round(mech.x, 2),
                        "y": round(mech.y, 2),
                        "distance_m": round(d, 2),
                        "ocr": _corrupt_ocr(mech.placard_text, self._rng, drop_p),
                        "conf": round(0.42 if blur else 0.92, 2),
                        "blur": blur,
                    }
                )

        for ent in self.npcs.entities:
            d = math.hypot(ent.x - rx, ent.y - ry)
            if d <= vrange + 1.0 and self._has_line_of_sight(rx, ry, ent.x, ent.y):
                objects.append({"label": ent.entity_id, "kind": ent.kind, "state": ent.state, "distance_m": round(d, 2)})

        image_path: str | None = None
        if self.config.render_snapshots:
            if self._snap_renderer is None:
                self._snap_renderer = mujoco.Renderer(self.model, height=256, width=256)
            self._snap_renderer.update_scene(self.data, camera="robot_cam")
            rgb = self._snap_renderer.render()
            snap_dir = Path(self.config.snapshot_dir or "/tmp/fieldaudit_snapshots")
            snap_dir.mkdir(parents=True, exist_ok=True)
            out_file = snap_dir / f"seed{self.world.seed}_step{step:02d}_vis{self.snapshots_used}.png"
            imageio.imwrite(str(out_file), rgb)
            image_path = str(out_file)

        err = (
            "ERR_LOW_LUX_SPOTLIGHT_REQUIRED"
            if is_dark_unlit
            else ("ERR_VIEWPOINT_OCCLUDED_REPOSITION" if occluded_error else None)
        )
        reading_id = self._mint_proof(step, "visual_puddle", room_id, puddle_assets, lux) if err is None else None
        return {
            "ok": err is None,
            "reading_id": reading_id,
            "error": err,
            "target_id": target_id,
            "room_id": room_id,
            "lux": lux,
            "spotlight_used": spotlight,
            "snapshots_remaining": self.snapshots_remaining,
            "objects": objects,
            "image_path": image_path,
        }

    # ------------------------------------------------------------------
    # Self-Diagnostics & Recovery
    # ------------------------------------------------------------------

    def run_diagnostics(self, subsystem: str, step: int) -> dict[str, Any]:
        self.battery = max(0.0, self.battery - 0.5)
        targets = ("thermal", "gas", "lidar", "acoustic", "drive", "comms") if subsystem == "all" else (subsystem,)
        report: dict[str, Any] = {}
        for sub in targets:
            self.faults.diagnosed.add(sub)
            f = self.faults.active_fault(sub, step)
            if f is None:
                report[sub] = {"bus_status": "OK", "voltage_v": round(24.0 + float(self._rng.normal(0.0, 0.08)), 2), "signal_variance": round(float(self._rng.uniform(0.12, 0.45)), 3), "calibration_age_hr": 12, "fault_code": None}
            elif f.fault_class == "HARD_DROPOUT":
                report[sub] = {"bus_status": "FAULT_RAW", "voltage_v": 0.02, "signal_variance": None, "calibration_age_hr": 14, "fault_code": f.fault_code}
            elif f.fault_class == "STUCK_AT":
                report[sub] = {"bus_status": "WARN_RAW", "voltage_v": 23.9, "signal_variance": 0.0, "calibration_age_hr": 18, "fault_code": f.fault_code}
            else:
                report[sub] = {"bus_status": "WARN_RAW", "voltage_v": 23.8, "signal_variance": 0.24, "calibration_age_hr": 912, "fault_code": f.fault_code}

        return {
            "ok": True,
            "active_reflex": self.active_reflex,
            "odom_uncertainty_m": self.get_pose().odom_uncertainty_m,
            "subsystems": report,
            "raw_log_tail": f"wdog_ok=1 batt={self.battery:.1f}% [TRUNCATED 142B]",
        }

    def recover_subsystem(self, subsystem: str, action: str, step: int) -> dict[str, Any]:
        self.battery = max(0.0, self.battery - 0.8)
        return self.faults.recover(subsystem, action, step)
