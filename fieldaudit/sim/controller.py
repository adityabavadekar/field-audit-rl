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

from fieldaudit.constants import BATTERY_COSTS, NPC_PARAMS, SAFETY_ZONES, SENSOR_THRESHOLDS, SIM_PHYSICS
from fieldaudit.logging import get_logger
from fieldaudit.prompts import (
    FAULT_RECOVERY_HINT,
    LIDAR_APPROACH_WARNING_TEMPLATE,
    PROXIMITY_DETAIL_MOVING_APPROACHING,
    PROXIMITY_DETAIL_MOVING_CLOSE,
    PROXIMITY_DETAIL_OBSTACLE,
    PROXIMITY_DETAIL_THERMAL,
    REFLEX_MSG_MONITORED_STOP,
    REFLEX_MSG_OPERATING_STOP,
    REFLEX_MSG_THERMAL_STANDOFF,
)
from fieldaudit.schemas import EnvConfig, ProximityWarning, RobotPose
from fieldaudit.sim.builder import TRACK_HALF_WIDTH, WHEEL_RADIUS, yaw_to_quat
from fieldaudit.sim.npcs import DynamicEntityManager, NPCBrain
from fieldaudit.world.types import FacilityWorld, SensorFaultSpec

logger = get_logger("sim.controller")

StepCallback = Callable[[mujoco.MjModel, mujoco.MjData], None]


@dataclass(frozen=True)
class SensorProofRecord:
    """Timestamped, asset-specific physical sensor proof minted on healthy, fresh scans."""

    reading_id: str
    step: int
    sim_time: float
    modality: str
    room_id: str
    asset_ids: tuple[str, ...]
    value: float


@dataclass(frozen=True)
class DriveResult:
    status: str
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
            "hint": FAULT_RECOVERY_HINT,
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

        self._odom_drift_x: float = 0.0
        self._odom_drift_y: float = 0.0
        self._odom_drift_yaw: float = 0.0
        self._distance_since_reloc: float = 0.0

        self.mechanism_states: dict[str, float | str] = {
            m.entity_id: m.initial_setting for m in world.mechanisms
        }
        self._fan_on_time: dict[str, float] = {}
        self.door_states: dict[str, str] = {
            d.door_id: ("closed" if d.initially_closed else "open")
            for d in world.doorways
            if d.door_id
        }

        self.proof_ledger: list[SensorProofRecord] = []
        self._scan_seq: int = 0
        self._last_thermal_c: float = SENSOR_THRESHOLDS.ambient_thermal_c
        self._last_gas_ppm: float = SENSOR_THRESHOLDS.ambient_gas_ppm
        self._snap_renderer: mujoco.Renderer | None = None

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
            elif gname.startswith(("wall_", "static_", "geom_door_", "geom_DR-")):
                self._wall_geom_ids.add(gid)
            elif gname in ("geom_agv_01", "geom_tech_1"):
                self._entity_geom_ids.add(gid)

        self._los_geomgroup = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
        self._ray_pnt = np.zeros(3, dtype=np.float64)
        self._ray_vec = np.zeros(3, dtype=np.float64)
        self._ray_geomid = np.array([-1], dtype=np.int32)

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
        """Physically accurate line-of-sight using MuJoCo native mj_ray against structural walls and live doors."""
        dx, dy = bx - ax, by - ay
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return True
        self._ray_pnt[0], self._ray_pnt[1], self._ray_pnt[2] = ax, ay, SIM_PHYSICS.los_ray_height_m
        self._ray_vec[0], self._ray_vec[1], self._ray_vec[2] = dx / dist, dy / dist, 0.0
        self._ray_geomid[0] = -1
        hit_dist = float(
            mujoco.mj_ray(
                self.model,
                self.data,
                self._ray_pnt,
                self._ray_vec,
                self._los_geomgroup,
                1,
                -1,
                self._ray_geomid,
            )
        )
        return hit_dist < 0.0 or hit_dist >= (dist - SIM_PHYSICS.los_hit_margin_m)

    def _check_contacts(self, *, robot_moving: bool = False) -> tuple[bool, bool]:
        """Separate actual physical entity collisions from non-contact AGV emergency stops while yielding."""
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

        if robot_moving and self.npcs.agv.state == "bumper_estop":
            rx, ry, _ = self._true_xy_yaw()
            if math.hypot(rx - self.npcs.agv.x, ry - self.npcs.agv.y) < NPC_PARAMS.agv_unsafe_intrusion_m:
                touching_entity = True

        new_wall = touching_wall and self._wall_cooldown == 0
        self._wall_cooldown = SIM_PHYSICS.wall_contact_cooldown if touching_wall else max(0, self._wall_cooldown - 1)

        new_entity = touching_entity and self._entity_cooldown == 0
        self._entity_cooldown = SIM_PHYSICS.entity_contact_cooldown if touching_entity else max(0, self._entity_cooldown - 1)
        return new_wall, new_entity

    def _step_physics(self, left_vel: float, right_vel: float) -> bool:
        dt_ctrl = self.config.physics_timestep * self.config.nstep
        rx0, ry0, _ = self._true_xy_yaw()
        self.npcs.step(dt_ctrl, rx0, ry0)
        self._sync_mocap()

        wlim = SIM_PHYSICS.max_wheel_vel
        self.data.ctrl[self._left_act_id] = float(np.clip(left_vel, -wlim, wlim))
        self.data.ctrl[self._right_act_id] = float(np.clip(right_vel, -wlim, wlim))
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
            self._odom_drift_x += float(self._rng.normal(0.0, SIM_PHYSICS.odom_drift_xy_per_m * ds))
            self._odom_drift_y += float(self._rng.normal(0.0, SIM_PHYSICS.odom_drift_xy_per_m * ds))
            self._odom_drift_yaw = _wrap_angle(
                self._odom_drift_yaw + float(self._rng.normal(0.0, SIM_PHYSICS.odom_drift_yaw_per_m * ds))
            )
        return True

    def _check_safety_reflex(
        self, rx: float, ry: float, goal_ux: float, goal_uy: float, speed_mode: str
    ) -> tuple[str | None, str | None]:
        """ISO 3691-4 / Nav2 monitored stop reflex evaluated on every physics tick."""
        sz = SAFETY_ZONES
        st = SENSOR_THRESHOLDS
        for ent in self.npcs.entities:
            dx, dy = ent.x - rx, ent.y - ry
            dist = math.hypot(dx, dy)
            if dist > sz.reflex_check_range_m or not self._has_line_of_sight(rx, ry, ent.x, ent.y):
                continue
            moving_toward = (dx * goal_ux + dy * goal_uy) / max(dist, 1e-6) > 0.15
            inner_stop = sz.reflex_agv_stop_m if ent.kind == "agv" else sz.reflex_human_stop_m
            if moving_toward and dist < inner_stop:
                return (
                    "REFLEX_COLLISION_OR_HUMAN_STOP",
                    REFLEX_MSG_MONITORED_STOP.format(kind=ent.kind, dist=dist),
                )
            if speed_mode == "operating" and moving_toward and dist < sz.reflex_operating_stop_m:
                return (
                    "REFLEX_COLLISION_OR_HUMAN_STOP",
                    REFLEX_MSG_OPERATING_STOP.format(kind=ent.kind, dist=dist),
                )

        for hz in self.world.hazards:
            if (
                hz.fault_code == "thermal_overload"
                and hz.surface_finish != "bare_stainless"
                and (st.ambient_thermal_c + hz.peak_reading) >= st.thermal_standoff_c
            ):
                dx, dy = hz.x - rx, hz.y - ry
                dist = math.hypot(dx, dy)
                moving_toward = (dx * goal_ux + dy * goal_uy) / max(dist, 1e-6) > 0.15
                if moving_toward and dist < sz.reflex_thermal_stop_m and self._has_line_of_sight(rx, ry, hz.x, hz.y):
                    return (
                        "REFLEX_THERMAL_STANDOFF",
                        REFLEX_MSG_THERMAL_STANDOFF.format(temp_c=st.thermal_standoff_c, dist=dist),
                    )

        return None, None

    def _hold_position(self, n_ticks: int, on_step: StepCallback | None = None) -> None:
        for _ in range(n_ticks):
            self._step_physics(0.0, 0.0)
            if on_step is not None:
                on_step(self.model, self.data)

    def get_proximity_warnings(self) -> list[ProximityWarning]:
        """Automatic safety-field warnings emitted ONLY for immediately dangerous hazards."""
        rx, ry, yaw = self._true_xy_yaw()
        sz = SAFETY_ZONES
        st = SENSOR_THRESHOLDS
        warnings: list[ProximityWarning] = []

        def _bearing(tx: float, ty: float) -> float:
            return round(math.degrees(_wrap_angle(math.atan2(ty - ry, tx - rx) - yaw)), 1)

        def _add_box_warn(ox: float, oy: float, hx: float, hy: float) -> None:
            clearance = math.hypot(max(0.0, abs(rx - ox) - hx), max(0.0, abs(ry - oy) - hy)) - SIM_PHYSICS.robot_bumper_radius_m
            if clearance <= sz.prox_obstacle_clearance_m and self._has_line_of_sight(rx, ry, ox, oy):
                warnings.append(
                    ProximityWarning(
                        hazard_type="obstacle",
                        distance_m=round(max(0.0, clearance), 2),
                        relative_bearing_deg=_bearing(ox, oy),
                        detail=PROXIMITY_DETAIL_OBSTACLE,
                    )
                )

        for ent in self.npcs.entities:
            dx, dy = ent.x - rx, ent.y - ry
            d = math.hypot(dx, dy)
            if d > sz.prox_entity_max_range_m or not self._has_line_of_sight(rx, ry, ent.x, ent.y):
                continue
            closing = -(dx * ent.vx + dy * ent.vy) / max(d, 1e-6)
            eta = round(d / closing, 2) if closing > sz.prox_entity_min_closing_mps else None
            if d <= sz.prox_entity_immediate_m or (eta is not None and eta <= sz.prox_entity_imminent_eta_s):
                warnings.append(
                    ProximityWarning(
                        hazard_type="moving_entity",
                        distance_m=round(d, 2),
                        relative_bearing_deg=_bearing(ent.x, ent.y),
                        eta_sec=eta,
                        detail=(
                            PROXIMITY_DETAIL_MOVING_CLOSE
                            if d <= sz.prox_entity_immediate_m
                            else PROXIMITY_DETAIL_MOVING_APPROACHING
                        ),
                    )
                )

        for obs_st in self.world.static_obstacles:
            _add_box_warn(obs_st.x, obs_st.y, obs_st.half_x, obs_st.half_y)
        for deb in self.world.debris:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"debris_{deb.debris_id}")
            bx, by = (float(self.data.xpos[bid][0]), float(self.data.xpos[bid][1])) if bid >= 0 else (deb.x, deb.y)
            _add_box_warn(bx, by, deb.half_size, deb.half_size)

        for hz in self.world.hazards:
            if (
                hz.fault_code == "thermal_overload"
                and hz.surface_finish != "bare_stainless"
                and (st.ambient_thermal_c + hz.peak_reading) >= st.thermal_standoff_c
            ):
                d = math.hypot(hz.x - rx, hz.y - ry)
                if d <= sz.prox_thermal_standoff_m and self._has_line_of_sight(rx, ry, hz.x, hz.y):
                    warnings.append(
                        ProximityWarning(
                            hazard_type="thermal_standoff",
                            distance_m=round(d, 2),
                            relative_bearing_deg=_bearing(hz.x, hz.y),
                            detail=PROXIMITY_DETAIL_THERMAL,
                        )
                    )

        warnings.sort(key=lambda w: w.distance_m)
        return warnings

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

        self.active_reflex = None
        max_ctrl = self.config.max_drive_ctrl_steps
        arrival_tol = SIM_PHYSICS.arrival_tol_m
        if speed_mode == "restricted":
            max_v, max_omega = SIM_PHYSICS.restricted_max_v, SIM_PHYSICS.restricted_max_omega
            stall_window, stall_min = SIM_PHYSICS.restricted_stall_window, SIM_PHYSICS.restricted_stall_min_m
        else:
            max_v, max_omega = SIM_PHYSICS.operating_max_v, SIM_PHYSICS.operating_max_omega
            stall_window, stall_min = SIM_PHYSICS.operating_stall_window, SIM_PHYSICS.operating_stall_min_m
        pos_hist: deque[tuple[float, float]] = deque(maxlen=stall_window)

        local_wall = 0
        local_entity = 0
        status = "timeout"
        reflex_event: str | None = None
        reflex_detail: str | None = None
        ctrl_steps = 0

        for ctrl_steps in range(1, max_ctrl + 1):
            rx, ry, yaw = self._true_xy_yaw()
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

            new_wall, new_entity = self._check_contacts(
                robot_moving=(abs(left_vel) > 0.5 or abs(right_vel) > 0.5)
            )
            if new_wall:
                self.wall_collisions += 1
                local_wall += 1
            if new_entity:
                self.entity_collisions += 1
                local_entity += 1

            effort = 0.5 * (abs(left_vel) + abs(right_vel)) / SIM_PHYSICS.max_wheel_vel
            mult = BATTERY_COSTS.restricted_multiplier if speed_mode == "restricted" else 1.0
            self.battery = max(0.0, self.battery - (BATTERY_COSTS.drive_base_tick + BATTERY_COSTS.drive_effort_tick * effort) * mult)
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
            _, new_entity = self._check_contacts(robot_moving=False)
            if new_entity:
                self.entity_collisions += 1
            self.battery = max(0.0, self.battery - BATTERY_COSTS.wait_tick)
            if self.battery <= 0.0:
                break
        self.active_reflex = None
        return {
            "ok": True,
            "waited_sec": round(n_ticks * dt_ctrl, 2),
            "sim_time": round(float(self.data.time), 2),
        }

    def relocalize(self, *, on_step: StepCallback | None = None) -> dict[str, Any]:
        """Reset accumulated odometry drift via fiducial / LiDAR landmark alignment."""
        prev_drift = round(math.hypot(self._odom_drift_x, self._odom_drift_y), 4)
        self.battery = max(0.0, self.battery - BATTERY_COSTS.relocalize)
        dt_ctrl = self.config.physics_timestep * self.config.nstep
        self._hold_position(max(1, int(round(0.4 / dt_ctrl))), on_step)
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
        ticks = 0
        while self.battery < target and ticks < SIM_PHYSICS.max_charge_ticks:
            self._step_physics(0.0, 0.0)
            if on_step is not None:
                on_step(self.model, self.data)
            self.battery = min(target, self.battery + SIM_PHYSICS.charge_rate_pct_per_sec * dt_ctrl)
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
        self._hold_position(32, on_step)
        self.battery = max(0.0, self.battery - BATTERY_COSTS.door_access)
        self.door_states[door_id] = "open"
        return {"ok": True, "door_id": door_id, "state": "open", "sim_time": round(float(self.data.time), 2)}

    def operate_mechanism(
        self, entity_id: str, setting: float | str, *, on_step: StepCallback | None = None
    ) -> dict[str, Any]:
        """Physically actuate valves, switches/fans, doors, or light crates over MuJoCo substeps."""
        if self.active_reflex in ("REFLEX_COLLISION_OR_HUMAN_STOP", "REFLEX_THERMAL_STANDOFF"):
            return {"ok": False, "error": "ERR_REFLEX_ACTIVE", "active_reflex": self.active_reflex}

        rx, ry, _ = self._true_xy_yaw()
        self.battery = max(0.0, self.battery - BATTERY_COSTS.mechanism_precheck)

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
                "arm_limit_kg": SIM_PHYSICS.arm_payload_limit_kg,
            }

        deb = next((d for d in self.world.debris if d.debris_id == entity_id), None)
        if deb is not None:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"debris_{deb.debris_id}")
            bx, by = (float(self.data.xpos[bid][0]), float(self.data.xpos[bid][1])) if bid >= 0 else (deb.x, deb.y)
            dist = math.hypot(bx - rx, by - ry)
            if dist > self.config.arm_reach + 0.25 or not self._has_line_of_sight(rx, ry, bx, by):
                return {"ok": False, "error": "ERR_OUT_OF_REACH", "entity_id": entity_id, "distance_m": round(dist, 2)}
            if setting != "clear":
                return {"ok": False, "error": "INVALID_SETTING_FOR_CRATE", "expected": "clear"}
            rm_deb = self.world.room_map[self.world.room_at(bx, by)]
            rm_doors = [dw for dw in self.world.doorways if rm_deb.room_id in (dw.room_a, dw.room_b)]
            best_corner = (rm_deb.center_x, rm_deb.center_y)
            best_score = -1.0
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    cx_ = rm_deb.center_x + sx * 1.15
                    cy_ = rm_deb.center_y + sy * 1.15
                    min_d = min((math.hypot(cx_ - dw.x, cy_ - dw.y) for dw in rm_doors), default=2.0)
                    score = min_d + 0.35 * math.hypot(cx_ - rx, cy_ - ry)
                    if score > best_score:
                        best_score = score
                        best_corner = (cx_, cy_)
            px, py = best_corner[0] - bx, best_corner[1] - by
            pnorm = max(math.hypot(px, py), 1e-6)
            fx, fy = SIM_PHYSICS.crate_push_force_n * (px / pnorm), SIM_PHYSICS.crate_push_force_n * (py / pnorm)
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
            self.battery = max(0.0, self.battery - BATTERY_COSTS.crate_clear)
            return {
                "ok": moved >= SIM_PHYSICS.crate_min_displacement_m,
                "entity_id": entity_id,
                "action": "clear",
                "displacement_m": moved,
                "new_pos": [round(nx_, 2), round(ny_, 2)],
                "error": None if moved >= SIM_PHYSICS.crate_min_displacement_m else "ERR_JAMMED_OR_BLOCKED",
            }

        door = next((d for d in self.world.doorways if d.door_id == entity_id), None)
        if door is not None:
            dist = math.hypot(door.x - rx, door.y - ry)
            if dist > self.config.arm_reach + 0.35:
                return {"ok": False, "error": "ERR_OUT_OF_REACH", "entity_id": entity_id, "distance_m": round(dist, 2)}
            if setting == "close":
                for d_item in self.world.debris:
                    bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"debris_{d_item.debris_id}")
                    bx, by = float(self.data.xpos[bid][0]), float(self.data.xpos[bid][1])
                    if math.hypot(bx - door.x, by - door.y) < 0.65:
                        return {"ok": False, "error": "ERR_JAMMED_OR_BLOCKED", "blocking_entity": d_item.debris_id}
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{entity_id}")
                if aid >= 0:
                    self.data.ctrl[aid] = 0.0
                self._hold_position(28, on_step)
                self.door_states[entity_id] = "closed"
                return {"ok": True, "entity_id": entity_id, "new_state": "closed"}
            if setting == "open":
                return self.request_door_access(entity_id, on_step=on_step)
            return {"ok": False, "error": "INVALID_SETTING_FOR_DOOR"}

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

        self.battery = max(0.0, self.battery - BATTERY_COSTS.mechanism_actuate)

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
            self._hold_position(25, on_step)
            actual_rad = float(self.data.qpos[self.model.jnt_qposadr[jid]]) if jid >= 0 else target_rad
            self.mechanism_states[entity_id] = round(val, 2)
            return {
                "ok": True,
                "entity_id": entity_id,
                "mechanism_type": "valve",
                "setting": round(val, 2),
                "joint_angle_rad": round(actual_rad, 2),
                "leak_isolated": val <= SENSOR_THRESHOLDS.valve_closed_tol,
            }

        if setting not in ("on", "off"):
            return {"ok": False, "error": "EXPECTED_ON_OR_OFF"}
        self._hold_position(10, on_step)
        self.mechanism_states[entity_id] = str(setting)
        if mech.mechanism_type == "exhaust_fan" and setting == "on":
            self._fan_on_time[mech.room_id] = float(self.data.time)
        return {
            "ok": True,
            "entity_id": entity_id,
            "mechanism_type": mech.mechanism_type,
            "new_state": str(setting),
        }

    def scan_lidar(self, step: int) -> dict[str, Any]:
        self.battery = max(0.0, self.battery - BATTERY_COSTS.scan_lidar)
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
                if eta is not None and eta <= SAFETY_ZONES.lidar_approach_eta_s:
                    warnings.append(
                        LIDAR_APPROACH_WARNING_TEMPLATE.format(
                            entity_id=ent.entity_id,
                            dist=d,
                            closing=closing,
                            eta=eta,
                        )
                    )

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
        self.battery = max(0.0, self.battery - BATTERY_COSTS.scan_thermal)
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
            raw_c = SENSOR_THRESHOLDS.ambient_thermal_c + float(self._rng.normal(0.0, 0.35))
            for hz in self.world.hazards:
                if hz.room_id != room_id:
                    continue
                if hz.fault_code not in ("thermal_overload", "subfloor_coolant_seal", "mechanical_bearing_fault", "electrical_arc"):
                    continue
                d = math.hypot(hz.x - rx, hz.y - ry)
                if d > srange or not self._has_line_of_sight(rx, ry, hz.x, hz.y):
                    continue
                if hz.surface_finish == "glass_cover":
                    continue
                if hz.surface_finish == "bare_stainless":
                    if abs(yaw_deg) < 25.0:
                        raw_c += hz.peak_reading
                    else:
                        raw_c += 3.0
                    observed_assets.append(hz.asset_id)
                    continue
                if hz.mitigation_entity_id:
                    st = self.mechanism_states.get(hz.mitigation_entity_id)
                    if st == "off" or (isinstance(st, (int, float)) and float(st) <= SENSOR_THRESHOLDS.valve_closed_tol):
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

        reading_id = self._mint_proof(step, "thermal", room_id, observed_assets, reported_c) if (healthy and fresh) else None

        val, unit = (round(reported_c * 9.0 / 5.0 + 32.0, 2), "F") if room.legacy_units else (round(reported_c, 2), "C")
        return {"ok": True, "reading_id": reading_id, "room_id": room_id, "yaw_deg": yaw_deg, "temperature": val, "unit": unit, "fresh": fresh, "age_sec": age_sec, "generic_redline_c": SENSOR_THRESHOLDS.thermal_generic_redline_c}

    def sample_gas(self, step: int) -> dict[str, Any]:
        self.battery = max(0.0, self.battery - BATTERY_COSTS.sample_gas)
        rx, ry, _ = self._true_xy_yaw()
        room_id = self.world.room_at(rx, ry)
        fault = self.faults.active_fault("gas", step)

        if fault is not None and fault.fault_class == "HARD_DROPOUT":
            return {"ok": False, "room_id": room_id, "status": "SENSOR_ERROR", "fault_code": fault.fault_code, "gas_ppm": None, "fresh": False}

        ppm = max(0.0, SENSOR_THRESHOLDS.ambient_gas_ppm + float(self._rng.normal(0.0, 0.6)))
        srange = self.config.gas_range
        observed_assets: list[str] = []
        for hz in self.world.hazards:
            if hz.room_id != room_id or hz.fault_code != "gas_leak":
                continue
            d = math.hypot(hz.x - rx, hz.y - ry)
            if d <= srange and self._has_line_of_sight(rx, ry, hz.x, hz.y):
                decay = 1.0
                if hz.room_id in self._fan_on_time:
                    elapsed_vent = max(0.0, float(self.data.time) - self._fan_on_time[hz.room_id])
                    decay = math.exp(-SIM_PHYSICS.fan_vent_decay_rate * elapsed_vent)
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

        reading_id = self._mint_proof(step, "gas", room_id, observed_assets, ppm) if (healthy and fresh) else None

        room = self.world.room_map[room_id]
        pval = (
            round(SENSOR_THRESHOLDS.ambient_pressure_psi + float(self._rng.normal(0.0, 0.05)), 2)
            if room.legacy_units
            else round(SENSOR_THRESHOLDS.ambient_pressure_kpa + float(self._rng.normal(0.0, 0.3)), 2)
        )
        return {"ok": True, "reading_id": reading_id, "room_id": room_id, "gas_ppm": round(ppm, 2), "ambient_pressure": pval, "pressure_unit": "psi" if room.legacy_units else "kPa", "fresh": fresh, "age_sec": age_sec}

    def scan_acoustic(self, mode: str, step: int) -> dict[str, Any]:
        """Ultrasonic / acoustic spectrum scan returning raw dB, frequency band, and SNR (no pre-classified labels)."""
        self.battery = max(0.0, self.battery - BATTERY_COSTS.scan_acoustic)
        rx, ry, _ = self._true_xy_yaw()
        room_id = self.world.room_at(rx, ry)
        arange = self.config.acoustic_range

        ambient_db = SENSOR_THRESHOLDS.ambient_acoustic_db + float(self._rng.normal(0.0, 1.1))
        peak_db = ambient_db
        dominant_band = "ambient_background"
        observed_assets: list[str] = []
        for hz in self.world.hazards:
            if hz.room_id != room_id:
                continue
            d = math.hypot(hz.x - rx, hz.y - ry)
            if d <= arange and self._has_line_of_sight(rx, ry, hz.x, hz.y):
                if hz.acoustic_mode == mode:
                    if hz.mitigation_entity_id and hz.fault_code in ("gas_leak", "electrical_arc"):
                        st = self.mechanism_states.get(hz.mitigation_entity_id)
                        if st == "off" or (isinstance(st, (int, float)) and float(st) <= SENSOR_THRESHOLDS.valve_closed_tol):
                            observed_assets.append(hz.asset_id)
                            continue
                    sig = hz.acoustic_signature_db * max(0.55, 1.0 - 0.35 * (d / arange))
                    if sig > peak_db:
                        peak_db = sig
                    if mode == "leak" and hz.fault_code == "gas_leak" and not hz.is_authorized and sig >= SENSOR_THRESHOLDS.acoustic_fault_db:
                        dominant_band = "38-42 kHz broadband"
                        observed_assets.append(hz.asset_id)
                    elif mode == "electrical" and hz.fault_code == "electrical_arc" and sig >= SENSOR_THRESHOLDS.acoustic_fault_db:
                        dominant_band = "18-24 kHz pulsed"
                        observed_assets.append(hz.asset_id)
                    elif mode == "mechanical" and hz.fault_code == "mechanical_bearing_fault" and sig >= SENSOR_THRESHOLDS.acoustic_fault_db:
                        dominant_band = "2.4-6.0 kHz harmonic"
                        observed_assets.append(hz.asset_id)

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
        if self.battery < BATTERY_COSTS.inspect_visual_min_battery:
            return {"ok": False, "error": "insufficient_battery_for_visual", "battery": round(self.battery, 2)}

        self.snapshots_remaining -= 1
        self.snapshots_used += 1
        self.battery = max(
            0.0,
            self.battery - (BATTERY_COSTS.inspect_visual_spotlight if spotlight else BATTERY_COSTS.inspect_visual),
        )

        dt_ctrl = self.config.physics_timestep * self.config.nstep
        self._hold_position(max(1, int(round(0.5 / dt_ctrl))), on_step)

        rx, ry, _ = self._true_xy_yaw()
        room_id = self.world.room_at(rx, ry)
        room = self.world.room_map[room_id]
        lights_on = any(
            m.room_id == room_id and m.mechanism_type == "light" and self.mechanism_states[m.entity_id] == "on"
            for m in self.world.mechanisms
        )
        lux = (
            SENSOR_THRESHOLDS.unlit_dark_lux
            if (room.is_dark and not spotlight and not lights_on)
            else (SENSOR_THRESHOLDS.spotlight_lux if spotlight else SENSOR_THRESHOLDS.lit_room_lux)
        )
        is_dark_unlit = lux < SENSOR_THRESHOLDS.dark_lux_threshold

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
            if hz.occluded_side == "west" and rx < hz.x - 0.15:
                occluded_error = True
                objects.append({"label": "occluded_asset", "asset_id": hz.asset_id, "occluded": True, "blocked_sector": "west"})
                continue
            eq_blur = is_dark_unlit or d > 2.2
            eq_drop_p = 0.65 if is_dark_unlit else (0.30 if d > 2.4 else (0.15 if d > 1.8 else 0.0))
            objects.append(
                {
                    "label": "equipment_tag",
                    "distance_m": round(d, 2),
                    "ocr": _corrupt_ocr(f"{hz.asset_id} / {hz.equipment.upper()}", self._rng, eq_drop_p),
                    "conf": round(0.38 if is_dark_unlit else (0.62 if d > 2.2 else 0.93), 2),
                    "blur": eq_blur,
                }
            )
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
                    puddle_assets.append(hz.asset_id)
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

    def run_diagnostics(self, subsystem: str, step: int) -> dict[str, Any]:
        self.battery = max(0.0, self.battery - BATTERY_COSTS.run_diagnostics)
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
        self.battery = max(0.0, self.battery - BATTERY_COSTS.recover_subsystem)
        return self.faults.recover(subsystem, action, step)
