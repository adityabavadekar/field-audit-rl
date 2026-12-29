"""Onboard autonomous maze and location-reaching navigator (2-layer costmap A* + Pure-Pursuit)."""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fieldaudit.constants import BATTERY_COSTS, SAFETY_ZONES, SENSOR_THRESHOLDS, SIM_PHYSICS
from fieldaudit.prompts import REFLEX_MSG_MONITORED_STOP
from fieldaudit.sim.builder import TRACK_HALF_WIDTH, WHEEL_RADIUS, wrap_angle as _wrap_angle
from fieldaudit.world.types import Doorway, FacilityWorld, Room

if TYPE_CHECKING:
    from fieldaudit.sim.controller import DriveResult, SimController, StepCallback

_SQRT2 = math.sqrt(2.0)
_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (-1, -1, _SQRT2),
)


@dataclass(frozen=True)
class _PlanResult:
    waypoints: tuple[tuple[float, float], ...]
    goal_xy: tuple[float, float]
    blocked_door: Doorway | None = None
    blocked_obstacle_id: str | None = None
    unreachable: bool = False


def layout_drive_energy_scale(world: FacilityWorld) -> float:
    """Normalize per-meter drive battery cost for wider non-grid layouts while leaving grid bit-for-bit identical."""
    if world.layout_style == "grid" or not world.doorways:
        return 1.0
    dists = sorted(
        math.hypot(
            world.room_map[d.room_b].center_x - world.room_map[d.room_a].center_x,
            world.room_map[d.room_b].center_y - world.room_map[d.room_a].center_y,
        )
        for d in world.doorways
        if d.room_a in world.room_map and d.room_b in world.room_map
    )
    if not dists:
        return 1.0
    med = dists[len(dists) // 2]
    if med <= 4.0:
        return 1.0
    return max(0.50, min(1.0, 4.0 / med))


class AutonomousNavigator:
    """Two-layer occupancy-grid A* planner + MuJoCo pure-pursuit tracker with live replanning."""

    GRID_RES_M = 0.12
    WALL_LETHAL_M = 0.33
    WALL_SOFT_M = 0.60
    OBSTACLE_LETHAL_M = 0.34
    DEBRIS_LETHAL_M = 0.26
    DOOR_LETHAL_M = 0.34
    PERCEPTION_RANGE_M = 2.65
    PERCEPTION_INTERVAL_TICKS = 4
    LOOKAHEAD_M = 0.36
    YIELD_DETOUR_TICKS = 25
    MAX_YIELD_TICKS = 280
    MAX_STALL_REPLANS = 3
    MAX_AUTO_CTRL_STEPS = 3600

    def __init__(self, controller: SimController) -> None:
        self._ctrl = controller
        self._world: FacilityWorld = controller.world
        self._min_x, self._max_x, self._min_y, self._max_y = self._world.bounds
        self._res = self.GRID_RES_M
        self._nx = max(1, int(math.ceil((self._max_x - self._min_x) / self._res)))
        self._ny = max(1, int(math.ceil((self._max_y - self._min_y) / self._res)))
        self._n_cells = self._nx * self._ny

        self._static_lethal = np.zeros(self._n_cells, dtype=bool)
        self._static_cost = np.zeros(self._n_cells, dtype=np.float32)
        self._build_static_layer()

        self._known_static_ids: set[str] = set()
        self._known_debris: dict[str, tuple[float, float]] = {}
        self._known_closed_doors: set[str] = set()
        self._known_thermal_ids: set[str] = set()

        self._live_lethal = self._static_lethal.copy()
        self._live_cost = self._static_cost.copy()
        self._relaxed_lethal = np.empty_like(self._static_lethal)
        self._relaxed_cost = np.empty_like(self._static_cost)
        self._costmap_dirty = True

        self._batt_hist_actual: float = 0.0
        self._batt_hist_prior: float = 0.0
        self._layout_energy_scale: float = layout_drive_energy_scale(self._world)

    @property
    def hist_battery_scale(self) -> float:
        """Online Bayesian multiplier adapting prior estimates to observed episode consumption."""
        prior = BATTERY_COSTS.est_hist_prior_pct
        raw = (prior + self._batt_hist_actual) / (prior + self._batt_hist_prior)
        return max(BATTERY_COSTS.est_hist_min_scale, min(BATTERY_COSTS.est_hist_max_scale, raw))

    def _raw_path_battery(
        self,
        waypoints: tuple[tuple[float, float], ...],
        start_yaw: float,
        *,
        speed_mode: str = "operating",
    ) -> float:
        """Physics-calibrated unscaled battery estimate from planned waypoints and turns."""
        if len(waypoints) < 2:
            return 0.0
        bc = BATTERY_COSTS
        op_m = 0.0
        re_m = 0.0
        op_turn = 0.0
        re_turn = 0.0
        prev_yaw = start_yaw
        for a, b in zip(waypoints[:-1], waypoints[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            if seg < 1e-4:
                continue
            seg_yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            d_yaw = abs(_wrap_angle(seg_yaw - prev_yaw))
            mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
            rm_a = self._world.room_map[self._world.room_at(a[0], a[1])]
            rm_m = self._world.room_map[self._world.room_at(mx, my)]
            if speed_mode == "restricted" or rm_m.is_agv_lane:
                re_m += seg
            else:
                op_m += seg
            if speed_mode == "restricted" or rm_a.is_agv_lane:
                re_turn += d_yaw
            else:
                op_turn += d_yaw
            prev_yaw = seg_yaw
        if op_m + re_m < 0.05:
            return 0.0
        raw = (
            op_m * bc.est_op_pct_per_m
            + re_m * bc.est_restr_pct_per_m
            + op_turn * bc.est_op_turn_pct_per_rad
            + re_turn * bc.est_restr_turn_pct_per_rad
            + bc.est_base_overhead_pct
        )
        return raw * self._layout_energy_scale

    def estimate_path_battery(
        self,
        waypoints: tuple[tuple[float, float], ...],
        start_yaw: float,
        *,
        speed_mode: str = "operating",
        include_history: bool = True,
    ) -> float:
        raw = self._raw_path_battery(waypoints, start_yaw, speed_mode=speed_mode)
        if raw <= 0.0:
            return 0.0
        scale = self.hist_battery_scale if include_history else 1.0
        return round(raw * BATTERY_COSTS.est_safety_margin * scale, 1)

    def estimate_battery_to(
        self,
        target_x: float,
        target_y: float,
        *,
        from_pose: tuple[float, float, float] | None = None,
        speed_mode: str = "operating",
        fallback_doorway: tuple[float, float] | None = None,
    ) -> float:
        """Estimate navigation battery using known costmap A* path, turns, detours, and history."""
        if from_pose is None:
            p = self._ctrl.get_pose()
            rx, ry, ryaw = p.x, p.y, p.yaw
        else:
            rx, ry, ryaw = from_pose
        if math.hypot(target_x - rx, target_y - ry) < 0.05:
            return 0.0

        plan = self._plan(rx, ry, target_x, target_y)
        if (
            plan.waypoints
            and plan.blocked_door is None
            and not plan.unreachable
            and math.hypot(plan.goal_xy[0] - target_x, plan.goal_xy[1] - target_y) <= 0.65
        ):
            return self.estimate_path_battery(plan.waypoints, ryaw, speed_mode=speed_mode)

        # Fallback polyline when blocked by a closed door or obstacle (estimates post-unlock cost)
        bc = BATTERY_COSTS
        pts: tuple[tuple[float, float], ...] = (
            ((rx, ry), fallback_doorway, (target_x, target_y))
            if fallback_doorway is not None
            else ((rx, ry), (target_x, target_y))
        )
        rm_start = self._world.room_map[self._world.room_at(rx, ry)]
        rm_end = self._world.room_map[self._world.room_at(target_x, target_y)]
        if rm_start.is_agv_lane and rm_end.is_agv_lane:
            detour = bc.est_detour_agv_lane
            extra_turn = 1.15
        elif rm_start.is_agv_lane or rm_end.is_agv_lane:
            detour = bc.est_detour_agv_mixed
            extra_turn = 0.45
        else:
            detour = bc.est_detour_normal
            extra_turn = 0.0

        op_m = re_m = op_turn = re_turn = 0.0
        prev_yaw = ryaw
        for a, b in zip(pts[:-1], pts[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            if seg < 1e-4:
                continue
            seg_yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            d_yaw = abs(_wrap_angle(seg_yaw - prev_yaw))
            mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
            rm_a = self._world.room_map[self._world.room_at(a[0], a[1])]
            rm_m = self._world.room_map[self._world.room_at(mx, my)]
            if speed_mode == "restricted" or rm_m.is_agv_lane:
                re_m += seg * detour
            else:
                op_m += seg * detour
            if speed_mode == "restricted" or rm_a.is_agv_lane:
                re_turn += d_yaw
            else:
                op_turn += d_yaw
            prev_yaw = seg_yaw
        re_turn += extra_turn
        raw = (
            op_m * bc.est_op_pct_per_m
            + re_m * bc.est_restr_pct_per_m
            + op_turn * bc.est_op_turn_pct_per_rad
            + re_turn * bc.est_restr_turn_pct_per_rad
            + bc.est_base_overhead_pct
        )
        return round(raw * bc.est_safety_margin * self.hist_battery_scale, 1)

    def _idx(self, ix: int, iy: int) -> int:
        return iy * self._nx + ix

    def _world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        ix = int(math.floor((x - self._min_x) / self._res))
        iy = int(math.floor((y - self._min_y) / self._res))
        return max(0, min(self._nx - 1, ix)), max(0, min(self._ny - 1, iy))

    def _grid_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        return self._min_x + (ix + 0.5) * self._res, self._min_y + (iy + 0.5) * self._res

    def _stamp_box(
        self,
        lethal: np.ndarray,
        cost: np.ndarray,
        cx: float,
        cy: float,
        hx: float,
        hy: float,
        r_lethal: float,
        r_soft: float,
        soft_weight: float = 4.0,
        yaw: float = 0.0,
    ) -> None:
        if abs(yaw) > 1e-6:
            cos_y, sin_y = math.cos(yaw), math.sin(yaw)
            ex = abs(hx * cos_y) + abs(hy * sin_y)
            ey = abs(hx * sin_y) + abs(hy * cos_y)
        else:
            cos_y, sin_y = 1.0, 0.0
            ex, ey = hx, hy
        ix0, iy0 = self._world_to_grid(cx - ex - r_soft, cy - ey - r_soft)
        ix1, iy1 = self._world_to_grid(cx + ex + r_soft, cy + ey + r_soft)
        span_soft = max(r_soft - r_lethal, 1e-4)
        for iy in range(iy0, iy1 + 1):
            py = self._min_y + (iy + 0.5) * self._res
            ry = py - cy
            row = iy * self._nx
            for ix in range(ix0, ix1 + 1):
                px = self._min_x + (ix + 0.5) * self._res
                rx = px - cx
                if abs(yaw) > 1e-6:
                    lx = cos_y * rx + sin_y * ry
                    ly = -sin_y * rx + cos_y * ry
                else:
                    lx, ly = rx, ry
                dx = max(0.0, abs(lx) - hx)
                dy = max(0.0, abs(ly) - hy)
                d = math.hypot(dx, dy)
                idx = row + ix
                if d <= r_lethal:
                    lethal[idx] = True
                elif d < r_soft:
                    t = (r_soft - d) / span_soft
                    c_add = soft_weight * t * t
                    if c_add > cost[idx]:
                        cost[idx] = c_add

    def _stamp_circle(
        self,
        lethal: np.ndarray,
        cost: np.ndarray,
        cx: float,
        cy: float,
        r_lethal: float,
        r_soft: float,
        soft_weight: float = 4.5,
    ) -> None:
        ix0, iy0 = self._world_to_grid(cx - r_soft, cy - r_soft)
        ix1, iy1 = self._world_to_grid(cx + r_soft, cy + r_soft)
        span_soft = max(r_soft - r_lethal, 1e-4)
        for iy in range(iy0, iy1 + 1):
            py = self._min_y + (iy + 0.5) * self._res
            dy = py - cy
            row = iy * self._nx
            for ix in range(ix0, ix1 + 1):
                px = self._min_x + (ix + 0.5) * self._res
                d = math.hypot(px - cx, dy)
                idx = row + ix
                if d <= r_lethal:
                    lethal[idx] = True
                elif d < r_soft:
                    t = (r_soft - d) / span_soft
                    c_add = soft_weight * t * t
                    if c_add > cost[idx]:
                        cost[idx] = c_add

    def _build_static_layer(self) -> None:
        for w in self._world.walls:
            self._stamp_box(
                self._static_lethal,
                self._static_cost,
                w.x,
                w.y,
                w.half_x,
                w.half_y,
                self.WALL_LETHAL_M,
                self.WALL_SOFT_M,
                soft_weight=4.5,
                yaw=w.yaw,
            )

        for dk in self._world.docks:
            self._stamp_box(
                self._static_lethal,
                self._static_cost,
                dk.x - 0.32,
                dk.y,
                0.07,
                0.24,
                self.WALL_LETHAL_M,
                self.WALL_SOFT_M,
                soft_weight=3.5,
            )

        if self._world.layout_style != "grid":
            return

        for rm in self._world.rooms:
            if not rm.is_agv_lane:
                continue
            half_s = rm.size * 0.5
            ix0, iy0 = self._world_to_grid(rm.center_x - half_s, rm.center_y - half_s)
            ix1, iy1 = self._world_to_grid(rm.center_x + half_s, rm.center_y + half_s)
            bay_side_sign = -1.0 if rm.grid_y > 0 else 1.0
            for iy in range(iy0, iy1 + 1):
                py = self._min_y + (iy + 0.5) * self._res
                rel_y = py - rm.center_y
                dist_track = abs(rel_y)
                row = iy * self._nx
                lane_pen = 0.0
                if dist_track < 0.72:
                    lane_pen = 2.5 + 7.5 * (1.0 - dist_track / 0.72)
                elif rel_y * bay_side_sign < 0.0:
                    lane_pen = 0.9
                if lane_pen > 0.0:
                    for ix in range(ix0, ix1 + 1):
                        self._static_cost[row + ix] += lane_pen

    def _perceive_local_obstacles(self, rx: float, ry: float) -> bool:
        """Update live costmap memory from onboard perception within PERCEPTION_RANGE_M + LOS."""
        changed = False
        pr = self.PERCEPTION_RANGE_M

        for obs in self._world.static_obstacles:
            if obs.obstacle_id in self._known_static_ids:
                continue
            dx = max(0.0, abs(rx - obs.x) - obs.half_x)
            dy = max(0.0, abs(ry - obs.y) - obs.half_y)
            if math.hypot(dx, dy) <= pr and self._ctrl._has_line_of_sight(rx, ry, obs.x, obs.y):
                self._known_static_ids.add(obs.obstacle_id)
                changed = True

        for deb in self._world.debris:
            bx, by = self._ctrl.debris_xy(deb.debris_id, deb.x, deb.y)
            d = math.hypot(bx - rx, by - ry)
            if d <= pr and self._ctrl._has_line_of_sight(rx, ry, bx, by):
                prev = self._known_debris.get(deb.debris_id)
                if prev is None or math.hypot(bx - prev[0], by - prev[1]) > 0.12:
                    self._known_debris[deb.debris_id] = (bx, by)
                    changed = True

        for door in self._world.doorways:
            if not (door.motorized and door.door_id):
                continue
            is_open = self._ctrl.door_states.get(door.door_id) == "open"
            if is_open:
                if door.door_id in self._known_closed_doors:
                    self._known_closed_doors.discard(door.door_id)
                    changed = True
                continue
            if door.door_id in self._known_closed_doors:
                continue
            dist = math.hypot(door.x - rx, door.y - ry)
            if dist <= pr:
                ux = (rx - door.x) / max(dist, 1e-6)
                uy = (ry - door.y) / max(dist, 1e-6)
                probe_x = door.x + 0.18 * ux
                probe_y = door.y + 0.18 * uy
                if self._ctrl._has_line_of_sight(rx, ry, probe_x, probe_y):
                    self._known_closed_doors.add(door.door_id)
                    changed = True

        st = SENSOR_THRESHOLDS
        for hz in self._world.hazards:
            if hz.hazard_id in self._known_thermal_ids:
                continue
            if (
                hz.fault_code == "thermal_overload"
                and hz.surface_finish != "bare_stainless"
                and (st.ambient_thermal_c + hz.peak_reading) >= st.thermal_standoff_c
            ):
                if math.hypot(hz.x - rx, hz.y - ry) <= 2.3 and self._ctrl._has_line_of_sight(rx, ry, hz.x, hz.y):
                    self._known_thermal_ids.add(hz.hazard_id)
                    changed = True

        if changed:
            self._costmap_dirty = True
        return changed

    def _build_live_costmap(
        self,
        goal_x: float,
        goal_y: float,
        *,
        allow_closed_doors: bool = False,
        avoid_entities: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        lethal = self._relaxed_lethal if allow_closed_doors else self._live_lethal
        cost = self._relaxed_cost if allow_closed_doors else self._live_cost
        np.copyto(lethal, self._static_lethal)
        np.copyto(cost, self._static_cost)

        for obs in self._world.static_obstacles:
            if obs.obstacle_id not in self._known_static_ids:
                continue
            if obs.shape == "cylinder":
                self._stamp_circle(
                    lethal,
                    cost,
                    obs.x,
                    obs.y,
                    obs.half_x + self.OBSTACLE_LETHAL_M,
                    obs.half_x + self.OBSTACLE_LETHAL_M + 0.22,
                    soft_weight=4.5,
                )
            else:
                self._stamp_box(
                    lethal,
                    cost,
                    obs.x,
                    obs.y,
                    obs.half_x,
                    obs.half_y,
                    self.OBSTACLE_LETHAL_M,
                    self.OBSTACLE_LETHAL_M + 0.22,
                    soft_weight=4.5,
                    yaw=obs.yaw,
                )

        for deb in self._world.debris:
            pos = self._known_debris.get(deb.debris_id)
            if pos is None:
                continue
            self._stamp_box(
                lethal,
                cost,
                pos[0],
                pos[1],
                deb.half_size,
                deb.half_size,
                self.DEBRIS_LETHAL_M,
                self.DEBRIS_LETHAL_M + 0.22,
                soft_weight=4.0,
            )

        for door in self._world.doorways:
            if not (door.motorized and door.door_id and door.door_id in self._known_closed_doors):
                continue
            if abs(door.yaw) > 1e-6:
                hx, hy, dyaw = door.width * 0.44, 0.06, door.yaw
            else:
                hx = door.width * 0.44 if door.orientation == "horizontal" else 0.06
                hy = 0.06 if door.orientation == "horizontal" else door.width * 0.44
                dyaw = 0.0
            if allow_closed_doors:
                span = max(hx, hy) + 0.30
                ix0, iy0 = self._world_to_grid(door.x - span, door.y - span)
                ix1, iy1 = self._world_to_grid(door.x + span, door.y + span)
                for iy in range(iy0, iy1 + 1):
                    row = iy * self._nx
                    for ix in range(ix0, ix1 + 1):
                        if not lethal[row + ix]:
                            cost[row + ix] += 400.0
            else:
                self._stamp_box(
                    lethal,
                    cost,
                    door.x,
                    door.y,
                    hx,
                    hy,
                    self.DOOR_LETHAL_M,
                    self.DOOR_LETHAL_M + 0.18,
                    soft_weight=4.0,
                    yaw=dyaw,
                )

        for hz in self._world.hazards:
            if hz.hazard_id not in self._known_thermal_ids:
                continue
            if math.hypot(goal_x - hz.x, goal_y - hz.y) > 1.25:
                self._stamp_circle(
                    lethal,
                    cost,
                    hz.x,
                    hz.y,
                    SAFETY_ZONES.reflex_thermal_stop_m + 0.08,
                    SAFETY_ZONES.reflex_thermal_stop_m + 0.38,
                    soft_weight=5.0,
                )

        if avoid_entities:
            rob_r = SIM_PHYSICS.robot_bumper_radius_m
            for ent in self._ctrl.npcs.entities:
                r_ent = ent.radius + rob_r + 0.24
                if math.hypot(goal_x - ent.x, goal_y - ent.y) > r_ent + 0.15:
                    self._stamp_circle(
                        lethal,
                        cost,
                        ent.x,
                        ent.y,
                        r_ent,
                        r_ent + 0.28,
                        soft_weight=5.5,
                    )

        return lethal, cost

    def _nearest_free_cell(
        self,
        ix0: int,
        iy0: int,
        lethal: np.ndarray,
        *,
        max_radius_cells: int = 8,
        prefer_room: str | None = None,
    ) -> tuple[int, int] | None:
        if not lethal[self._idx(ix0, iy0)]:
            return ix0, iy0

        best_same: tuple[float, int, int] | None = None
        best_any: tuple[float, int, int] | None = None
        for r in range(1, max_radius_cells + 1):
            for dy in range(-r, r + 1):
                ny = iy0 + dy
                if ny < 0 or ny >= self._ny:
                    continue
                for dx in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    nx = ix0 + dx
                    if nx < 0 or nx >= self._nx:
                        continue
                    if lethal[self._idx(nx, ny)]:
                        continue
                    d2 = float(dx * dx + dy * dy)
                    cand = (d2, ny, nx)
                    if best_any is None or cand < best_any:
                        best_any = cand
                    if prefer_room is not None:
                        wx, wy = self._grid_to_world(nx, ny)
                        if self._world.room_at(wx, wy) == prefer_room:
                            if best_same is None or cand < best_same:
                                best_same = cand
            if best_same is not None:
                return best_same[2], best_same[1]
            if prefer_room is None and best_any is not None:
                return best_any[2], best_any[1]

        if best_any is not None:
            return best_any[2], best_any[1]
        return None

    def _astar(
        self,
        start: tuple[int, int],
        goal: tuple[int, int],
        lethal: np.ndarray,
        cost: np.ndarray,
    ) -> tuple[list[tuple[int, int]] | None, dict[int, float]]:
        nx, ny = self._nx, self._ny
        s_idx = start[1] * nx + start[0]
        g_idx = goal[1] * nx + goal[0]
        gx, gy = goal

        if s_idx == g_idx:
            return [start], {s_idx: 0.0}

        def h(ix: int, iy: int) -> float:
            dx = abs(gx - ix)
            dy = abs(gy - iy)
            return (max(dx, dy) + (_SQRT2 - 1.0) * min(dx, dy)) * 1.001

        g_score: dict[int, float] = {s_idx: 0.0}
        came_from: dict[int, int] = {}
        heap: list[tuple[float, int]] = [(h(start[0], start[1]), s_idx)]
        closed: set[int] = set()

        while heap:
            _, u = heapq.heappop(heap)
            if u in closed:
                continue
            closed.add(u)
            if u == g_idx:
                path: list[tuple[int, int]] = []
                cur = g_idx
                while cur != s_idx:
                    path.append((cur % nx, cur // nx))
                    cur = came_from[cur]
                path.append(start)
                path.reverse()
                return path, g_score

            ux = u % nx
            uy = u // nx
            g_u = g_score[u]
            c_u = float(cost[u])

            for dx, dy, step_len in _NEIGHBORS_8:
                vx = ux + dx
                vy = uy + dy
                if vx < 0 or vx >= nx or vy < 0 or vy >= ny:
                    continue
                v = vy * nx + vx
                if lethal[v] or v in closed:
                    continue
                if dx != 0 and dy != 0:
                    if lethal[uy * nx + vx] or lethal[vy * nx + ux]:
                        continue
                step_cost = step_len * (1.0 + 0.5 * (c_u + float(cost[v])))
                tentative = g_u + step_cost
                prev_g = g_score.get(v)
                if prev_g is None or tentative < prev_g:
                    g_score[v] = tentative
                    came_from[v] = u
                    heapq.heappush(heap, (tentative + h(vx, vy), v))

        return None, g_score

    def _segment_clear(
        self,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        lethal: np.ndarray,
        cost: np.ndarray,
        max_soft_cost: float = 2.8,
    ) -> bool:
        dist = math.hypot(bx - ax, by - ay)
        steps = max(2, int(math.ceil(dist / 0.06)))
        for k in range(1, steps):
            t = k / steps
            px = ax + (bx - ax) * t
            py = ay + (by - ay) * t
            ix, iy = self._world_to_grid(px, py)
            idx = self._idx(ix, iy)
            if lethal[idx] or float(cost[idx]) > max_soft_cost:
                return False
        return True

    def _smooth_path(
        self,
        cell_path: list[tuple[int, int]],
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        lethal: np.ndarray,
        cost: np.ndarray,
    ) -> tuple[tuple[float, float], ...]:
        pts = [self._grid_to_world(ix, iy) for ix, iy in cell_path]
        if len(pts) >= 1:
            pts[0] = start_xy
            pts[-1] = goal_xy

        pulled: list[tuple[float, float]] = [pts[0]]
        i = 0
        n = len(pts)
        while i < n - 1:
            best_j = i + 1
            for j in range(n - 1, i + 1, -1):
                if self._segment_clear(pts[i][0], pts[i][1], pts[j][0], pts[j][1], lethal, cost):
                    best_j = j
                    break
            pulled.append(pts[best_j])
            i = best_j

        subdivided: list[tuple[float, float]] = [pulled[0]]
        for a, b in zip(pulled[:-1], pulled[1:]):
            seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
            n_sub = max(1, int(math.ceil(seg_len / 0.65)))
            for k in range(1, n_sub + 1):
                t = k / n_sub
                subdivided.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
        return tuple(subdivided)

    def _door_approach_point(
        self,
        door: Doorway,
        approach_room: Room,
        lethal: np.ndarray,
    ) -> tuple[float, float]:
        dx = approach_room.center_x - door.x
        dy = approach_room.center_y - door.y
        norm = max(math.hypot(dx, dy), 1e-6)
        ax = door.x + 0.78 * (dx / norm)
        ay = door.y + 0.78 * (dy / norm)
        c = self._nearest_free_cell(*self._world_to_grid(ax, ay), lethal, max_radius_cells=6, prefer_room=approach_room.room_id)
        if c is None:
            return ax, ay
        return self._grid_to_world(c[0], c[1])

    def _plan(
        self,
        rx: float,
        ry: float,
        target_x: float,
        target_y: float,
        *,
        avoid_entities: bool = False,
    ) -> _PlanResult:
        if (
            target_x < self._min_x - 0.5
            or target_x > self._max_x + 0.5
            or target_y < self._min_y - 0.5
            or target_y > self._max_y + 0.5
        ):
            return _PlanResult((), (target_x, target_y), unreachable=True)

        gx_clamped = float(np.clip(target_x, self._min_x + 0.36, self._max_x - 0.36))
        gy_clamped = float(np.clip(target_y, self._min_y + 0.36, self._max_y - 0.36))

        lethal, cost = self._build_live_costmap(
            gx_clamped, gy_clamped, allow_closed_doors=False, avoid_entities=avoid_entities
        )
        self._live_lethal, self._live_cost = lethal, cost
        self._costmap_dirty = False

        s_cell = self._nearest_free_cell(*self._world_to_grid(rx, ry), lethal, max_radius_cells=7)
        if s_cell is None:
            return _PlanResult((), (gx_clamped, gy_clamped), unreachable=True)

        goal_room = self._world.room_at(gx_clamped, gy_clamped)
        g_cell = self._nearest_free_cell(
            *self._world_to_grid(gx_clamped, gy_clamped),
            lethal,
            max_radius_cells=10,
            prefer_room=goal_room,
        )
        if g_cell is None:
            return _PlanResult((), (gx_clamped, gy_clamped), unreachable=True)

        g_world = self._grid_to_world(g_cell[0], g_cell[1])
        final_xy = (gx_clamped, gy_clamped) if not lethal[self._idx(*self._world_to_grid(gx_clamped, gy_clamped))] else g_world

        cell_path, visited_g = self._astar(s_cell, g_cell, lethal, cost)
        if cell_path is not None:
            wps = self._smooth_path(cell_path, (rx, ry), final_xy, lethal, cost)
            return _PlanResult(wps, final_xy)

        if self._known_closed_doors:
            r_lethal, r_cost = self._build_live_costmap(gx_clamped, gy_clamped, allow_closed_doors=True)
            relaxed_path, _ = self._astar(s_cell, g_cell, r_lethal, r_cost)
            if relaxed_path is not None:
                for k, (ix, iy) in enumerate(relaxed_path):
                    wx, wy = self._grid_to_world(ix, iy)
                    for door in self._world.doorways:
                        if door.door_id not in self._known_closed_doors:
                            continue
                        if math.hypot(wx - door.x, wy - door.y) < 0.65:
                            prev_ix, prev_iy = relaxed_path[max(0, k - 3)]
                            prev_room_id = self._world.room_at(*self._grid_to_world(prev_ix, prev_iy))
                            approach_rid = prev_room_id if prev_room_id in (door.room_a, door.room_b) else door.room_a
                            approach_xy = self._door_approach_point(door, self._world.room_map[approach_rid], lethal)
                            a_cell = self._nearest_free_cell(*self._world_to_grid(approach_xy[0], approach_xy[1]), lethal, max_radius_cells=6)
                            if a_cell is not None:
                                a_path, _ = self._astar(s_cell, a_cell, lethal, cost)
                                if a_path is not None:
                                    wps = self._smooth_path(a_path, (rx, ry), approach_xy, lethal, cost)
                                    return _PlanResult(wps, approach_xy, blocked_door=door)
                            return _PlanResult(((rx, ry),), (rx, ry), blocked_door=door)

        blocker_id: str | None = None
        if self._known_static_ids:
            known_obs = [o for o in self._world.static_obstacles if o.obstacle_id in self._known_static_ids]
            if known_obs:
                blocker_id = min(
                    known_obs,
                    key=lambda o: math.hypot(o.x - gx_clamped, o.y - gy_clamped),
                ).obstacle_id

        if visited_g:
            best_v = min(
                visited_g.keys(),
                key=lambda idx: (
                    math.hypot(
                        self._grid_to_world(idx % self._nx, idx // self._nx)[0] - gx_clamped,
                        self._grid_to_world(idx % self._nx, idx // self._nx)[1] - gy_clamped,
                    ),
                    idx,
                ),
            )
            bx, by = best_v % self._nx, best_v // self._nx
            b_world = self._grid_to_world(bx, by)
            b_path, _ = self._astar(s_cell, (bx, by), lethal, cost)
            if b_path is not None:
                wps = self._smooth_path(b_path, (rx, ry), b_world, lethal, cost)
                return _PlanResult(wps, b_world, blocked_obstacle_id=blocker_id, unreachable=True)

        return _PlanResult((), (gx_clamped, gy_clamped), blocked_obstacle_id=blocker_id, unreachable=True)

    def _remaining_path_compromised(
        self,
        waypoints: tuple[tuple[float, float], ...],
        wp_idx: int,
        lethal: np.ndarray,
    ) -> bool:
        for a, b in zip(waypoints[max(0, wp_idx - 1) : -1], waypoints[max(1, wp_idx) :]):
            dist = math.hypot(b[0] - a[0], b[1] - a[1])
            steps = max(2, int(math.ceil(dist / 0.10)))
            for k in range(steps + 1):
                t = k / steps
                ix, iy = self._world_to_grid(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                if lethal[self._idx(ix, iy)]:
                    return True
        return False

    def _should_yield_for_traffic(
        self, rx: float, ry: float, move_ux: float, move_uy: float
    ) -> tuple[bool, str | None]:
        """Predictive ISO 3691-4 traffic yielder: pause smoothly while crossing AGV/tech paths."""
        rob_r = SIM_PHYSICS.robot_bumper_radius_m
        for ent in self._ctrl.npcs.entities:
            dx = ent.x - rx
            dy = ent.y - ry
            dist = math.hypot(dx, dy)
            if dist > 2.85 or not self._ctrl._has_line_of_sight(rx, ry, ent.x, ent.y):
                continue

            moving_toward = (dx * move_ux + dy * move_uy) / max(dist, 1e-6) > 0.18
            if ent.kind == "agv":
                safe_r = ent.radius + rob_r + 0.22
                if dist < safe_r + 0.10 and moving_toward:
                    return True, REFLEX_MSG_MONITORED_STOP.format(kind=ent.kind, dist=dist)
                t_samples = (0.0, 0.35, 0.70)
                d_samples = (0.25, 0.65, 1.05)
            else:
                safe_r = ent.radius + rob_r + 0.20
                if dist < SAFETY_ZONES.reflex_human_stop_m and moving_toward:
                    return True, REFLEX_MSG_MONITORED_STOP.format(kind=ent.kind, dist=dist)
                t_samples = (0.0, 0.30)
                d_samples = (0.20, 0.50)

            for t_pred in t_samples:
                px = ent.x + ent.vx * t_pred
                py = ent.y + ent.vy * t_pred
                for d_ahead in d_samples:
                    fx = rx + move_ux * d_ahead
                    fy = ry + move_uy * d_ahead
                    if math.hypot(px - fx, py - fy) < safe_r:
                        return True, REFLEX_MSG_MONITORED_STOP.format(kind=ent.kind, dist=dist)

        return False, None

    def _check_thermal_reflex(
        self, rx: float, ry: float, move_ux: float, move_uy: float
    ) -> tuple[str | None, str | None]:
        st = SENSOR_THRESHOLDS
        sz = SAFETY_ZONES
        for hz in self._world.hazards:
            if (
                hz.fault_code == "thermal_overload"
                and hz.surface_finish != "bare_stainless"
                and (st.ambient_thermal_c + hz.peak_reading) >= st.thermal_standoff_c
            ):
                dx, dy = hz.x - rx, hz.y - ry
                dist = math.hypot(dx, dy)
                moving_toward = (dx * move_ux + dy * move_uy) / max(dist, 1e-6) > 0.15
                if moving_toward and dist < sz.reflex_thermal_stop_m and self._ctrl._has_line_of_sight(rx, ry, hz.x, hz.y):
                    return (
                        "REFLEX_THERMAL_STANDOFF",
                        f"Thermal standoff stop triggered (ambient >{st.thermal_standoff_c:.0f}C at d={dist:.2f}m). "
                        f"Recovery: maintain >{sz.reflex_thermal_stop_m:.2f}m standoff, call wait(), or approach via an alternate angle with speed_mode='restricted'.",
                    )
        return None, None

    def _lookahead_target(
        self,
        rx: float,
        ry: float,
        waypoints: tuple[tuple[float, float], ...],
        wp_idx: int,
    ) -> tuple[float, float, int]:
        n = len(waypoints)
        while wp_idx < n - 1 and math.hypot(waypoints[wp_idx][0] - rx, waypoints[wp_idx][1] - ry) < 0.20:
            wp_idx += 1

        acc = 0.0
        prev_x, prev_y = rx, ry
        for j in range(wp_idx, n):
            wx, wy = waypoints[j]
            seg = math.hypot(wx - prev_x, wy - prev_y)
            if acc + seg >= self.LOOKAHEAD_M:
                rem = max(0.0, self.LOOKAHEAD_M - acc)
                frac = rem / max(seg, 1e-6)
                cand_x = prev_x + (wx - prev_x) * frac
                cand_y = prev_y + (wy - prev_y) * frac
                if j > wp_idx and not self._segment_clear(
                    rx, ry, cand_x, cand_y, self._live_lethal, self._live_cost, max_soft_cost=99.0
                ):
                    return waypoints[wp_idx][0], waypoints[wp_idx][1], wp_idx
                return cand_x, cand_y, wp_idx
            acc += seg
            prev_x, prev_y = wx, wy
        return waypoints[-1][0], waypoints[-1][1], wp_idx

    def _path_length(self, waypoints: tuple[tuple[float, float], ...]) -> float:
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(waypoints[:-1], waypoints[1:]))

    def navigate_to(
        self,
        target_x: float,
        target_y: float,
        *,
        speed_mode: str = "operating",
        on_step: StepCallback | None = None,
    ) -> DriveResult:
        from fieldaudit.sim.controller import DriveResult

        ctrl = self._ctrl
        start_battery = ctrl.battery
        start_phys = ctrl.total_physics_steps
        rx0, ry0, yaw0 = ctrl._true_xy_yaw()
        init_dist = math.hypot(target_x - rx0, target_y - ry0)

        if ctrl.battery <= 0.0:
            p = ctrl.get_pose()
            return DriveResult("battery_depleted", speed_mode, round(target_x, 3), round(target_y, 3), p.x, p.y, round(init_dist, 3), 0, 0, 0, 0, 0.0)

        ctrl.active_reflex = None
        self._perceive_local_obstacles(rx0, ry0)
        plan = self._plan(rx0, ry0, target_x, target_y)

        if not plan.waypoints:
            p = ctrl.get_pose()
            st_code = "blocked_door" if plan.blocked_door else ("blocked_obstacle" if plan.blocked_obstacle_id else "unreachable")
            blk = plan.blocked_door.door_id if plan.blocked_door else plan.blocked_obstacle_id
            return DriveResult(st_code, speed_mode, round(target_x, 3), round(target_y, 3), p.x, p.y, round(math.hypot(target_x - p.x, target_y - p.y), 3), 0, 0, 0, 0, 0.0, blocked_by=blk)

        path_len = self._path_length(plan.waypoints)
        raw_prior_batt = self._raw_path_battery(plan.waypoints, yaw0, speed_mode=speed_mode)
        est_battery_pct = round(raw_prior_batt * BATTERY_COSTS.est_safety_margin * self.hist_battery_scale, 1)
        max_ctrl = min(
            self.MAX_AUTO_CTRL_STEPS,
            max(ctrl.config.max_drive_ctrl_steps, int(path_len / 0.008) + 450),
        )
        arrival_tol = SIM_PHYSICS.arrival_tol_m

        waypoints = plan.waypoints
        goal_x, goal_y = plan.goal_xy
        wp_idx = 1 if len(waypoints) > 1 else 0

        pos_hist: deque[tuple[float, float]] = deque(maxlen=SIM_PHYSICS.restricted_stall_window)
        progress_hist: deque[tuple[float, float]] = deque(maxlen=110)
        path_rooms: list[str] = [self._world.room_at(rx0, ry0)]
        local_wall = 0
        local_entity = 0
        yield_ticks = 0
        replans = 0
        stall_replans = 0
        status = "timeout"
        reflex_event: str | None = None
        reflex_detail: str | None = None
        blocked_by: str | None = None
        ctrl_steps = 0

        for ctrl_steps in range(1, max_ctrl + 1):
            rx, ry, yaw = ctrl._true_xy_yaw()
            cur_rid = self._world.room_at(rx, ry)
            if cur_rid != path_rooms[-1]:
                path_rooms.append(cur_rid)
            dist_goal = math.hypot(goal_x - rx, goal_y - ry)

            if dist_goal <= arrival_tol:
                if plan.blocked_door is not None:
                    status = "blocked_door"
                    blocked_by = plan.blocked_door.door_id
                elif plan.unreachable:
                    status = "blocked_obstacle" if plan.blocked_obstacle_id else "unreachable"
                    blocked_by = plan.blocked_obstacle_id
                else:
                    status = "arrived"
                break

            if ctrl_steps % self.PERCEPTION_INTERVAL_TICKS == 0:
                if self._perceive_local_obstacles(rx, ry):
                    new_lethal, new_cost = self._build_live_costmap(target_x, target_y, allow_closed_doors=False)
                    self._live_lethal, self._live_cost = new_lethal, new_cost
                    if self._remaining_path_compromised(waypoints, wp_idx, new_lethal):
                        plan = self._plan(rx, ry, target_x, target_y)
                        replans += 1
                        if not plan.waypoints:
                            status = "blocked_door" if plan.blocked_door else "blocked_obstacle"
                            blocked_by = plan.blocked_door.door_id if plan.blocked_door else plan.blocked_obstacle_id
                            break
                        waypoints = plan.waypoints
                        goal_x, goal_y = plan.goal_xy
                        wp_idx = 1 if len(waypoints) > 1 else 0
                        new_len = self._path_length(waypoints)
                        max_ctrl = min(
                            self.MAX_AUTO_CTRL_STEPS,
                            max(max_ctrl, ctrl_steps + int(new_len / 0.008) + 450),
                        )
                        pos_hist.clear()
                        progress_hist.clear()
                        continue

            lx, ly, wp_idx = self._lookahead_target(rx, ry, waypoints, wp_idx)
            dx, dy = lx - rx, ly - ry
            seg_dist = math.hypot(dx, dy)
            move_ux, move_uy = dx / max(seg_dist, 1e-6), dy / max(seg_dist, 1e-6)

            th_ev, th_det = self._check_thermal_reflex(rx, ry, move_ux, move_uy)
            if th_ev is not None:
                status = "reflex_stop"
                reflex_event, reflex_detail = th_ev, th_det
                ctrl.active_reflex = th_ev
                for _ in range(10):
                    ctrl._step_physics(-5.0, -5.0)
                    if on_step is not None:
                        on_step(ctrl.model, ctrl.data)
                break

            should_yield, yield_msg = self._should_yield_for_traffic(rx, ry, move_ux, move_uy)
            if should_yield:
                yield_ticks += 1
                if yield_ticks in (self.YIELD_DETOUR_TICKS, self.YIELD_DETOUR_TICKS * 3):
                    rem_len = self._path_length(((rx, ry), *waypoints[wp_idx:]))
                    detour = self._plan(rx, ry, target_x, target_y, avoid_entities=True)
                    if (
                        detour.waypoints
                        and not detour.unreachable
                        and detour.blocked_door is None
                        and self._path_length(detour.waypoints) <= rem_len + 3.5
                    ):
                        plan = detour
                        waypoints = plan.waypoints
                        goal_x, goal_y = plan.goal_xy
                        wp_idx = 1 if len(waypoints) > 1 else 0
                        new_len = self._path_length(waypoints)
                        max_ctrl = min(
                            self.MAX_AUTO_CTRL_STEPS,
                            max(max_ctrl, ctrl_steps + int(new_len / 0.008) + 450),
                        )
                        replans += 1
                        pos_hist.clear()
                        progress_hist.clear()
                        continue
                ok = ctrl._step_physics(0.0, 0.0)
                if on_step is not None:
                    on_step(ctrl.model, ctrl.data)
                if not ok:
                    status = "nan_guard"
                    break
                _, new_entity = ctrl._check_contacts(robot_moving=False)
                if new_entity:
                    ctrl.entity_collisions += 1
                    local_entity += 1
                ctrl.battery = max(0.0, ctrl.battery - BATTERY_COSTS.wait_tick)
                if ctrl.battery <= 0.0:
                    status = "battery_depleted"
                    break
                if yield_ticks >= self.MAX_YIELD_TICKS:
                    status = "reflex_stop"
                    reflex_event = "REFLEX_COLLISION_OR_HUMAN_STOP"
                    reflex_detail = (
                        f"{yield_msg} Recovery: call wait(seconds=2..5) for moving traffic to pass, "
                        "reroute via an alternate room, or retry with speed_mode='restricted'."
                    )
                    ctrl.active_reflex = reflex_event
                    break
                continue

            yield_ticks = 0
            cur_room = self._world.room_map[self._world.room_at(rx, ry)]
            effective_restricted = speed_mode == "restricted" or cur_room.is_agv_lane
            if effective_restricted:
                max_v, max_omega = SIM_PHYSICS.restricted_max_v, SIM_PHYSICS.restricted_max_omega
                stall_min = SIM_PHYSICS.restricted_stall_min_m
                batt_mult = BATTERY_COSTS.restricted_multiplier
            else:
                max_v, max_omega = SIM_PHYSICS.operating_max_v, SIM_PHYSICS.operating_max_omega
                stall_min = SIM_PHYSICS.operating_stall_min_m
                batt_mult = 1.0

            desired_yaw = math.atan2(dy, dx)
            heading_err = _wrap_angle(desired_yaw - yaw)
            if abs(heading_err) > 0.85:
                v_cmd = 0.0
                omega_cmd = float(np.clip(2.8 * heading_err, -max_omega, max_omega))
            else:
                align_scale = max(0.22, math.cos(heading_err))
                v_cmd = min(max_v, 1.55 * dist_goal) * align_scale
                omega_cmd = float(np.clip(3.1 * heading_err, -max_omega, max_omega))

            left_vel = (v_cmd - omega_cmd * TRACK_HALF_WIDTH) / WHEEL_RADIUS
            right_vel = (v_cmd + omega_cmd * TRACK_HALF_WIDTH) / WHEEL_RADIUS

            ok = ctrl._step_physics(left_vel, right_vel)
            if on_step is not None:
                on_step(ctrl.model, ctrl.data)
            if not ok:
                status = "nan_guard"
                break

            new_wall, new_entity = ctrl._check_contacts(
                robot_moving=(abs(left_vel) > 0.5 or abs(right_vel) > 0.5)
            )
            if new_wall:
                ctrl.wall_collisions += 1
                local_wall += 1
            if new_entity:
                ctrl.entity_collisions += 1
                local_entity += 1

            effort = 0.5 * (abs(left_vel) + abs(right_vel)) / SIM_PHYSICS.max_wheel_vel
            ctrl.battery = max(
                0.0,
                ctrl.battery
                - (BATTERY_COSTS.drive_base_tick + BATTERY_COSTS.drive_effort_tick * effort)
                * batt_mult
                * self._layout_energy_scale,
            )
            if ctrl.battery <= 0.0:
                status = "battery_depleted"
                break

            progress_hist.append((rx, ry))
            if abs(heading_err) > 0.85:
                pos_hist.clear()
            else:
                pos_hist.append((rx, ry))

            stalled_short = len(pos_hist) == pos_hist.maxlen and math.hypot(rx - pos_hist[0][0], ry - pos_hist[0][1]) < stall_min
            stalled_long = len(progress_hist) == progress_hist.maxlen and math.hypot(rx - progress_hist[0][0], ry - progress_hist[0][1]) < 0.07
            if stalled_short or stalled_long:
                if stall_replans < self.MAX_STALL_REPLANS:
                    stall_replans += 1
                    replans += 1
                    for _ in range(8):
                        ctrl._step_physics(-3.5, -3.5)
                        if on_step is not None:
                            on_step(ctrl.model, ctrl.data)
                    rx2, ry2, _ = ctrl._true_xy_yaw()
                    self._perceive_local_obstacles(rx2, ry2)
                    plan = self._plan(rx2, ry2, target_x, target_y)
                    if not plan.waypoints:
                        status = "blocked_door" if plan.blocked_door else "stalled"
                        blocked_by = plan.blocked_door.door_id if plan.blocked_door else plan.blocked_obstacle_id
                        break
                    waypoints = plan.waypoints
                    goal_x, goal_y = plan.goal_xy
                    wp_idx = 1 if len(waypoints) > 1 else 0
                    new_len = self._path_length(waypoints)
                    max_ctrl = min(
                        self.MAX_AUTO_CTRL_STEPS,
                        max(max_ctrl, ctrl_steps + int(new_len / 0.008) + 450),
                    )
                    pos_hist.clear()
                    progress_hist.clear()
                    continue
                status = "stalled"
                break

        for _ in range(4):
            if not ctrl._step_physics(0.0, 0.0):
                status = "nan_guard"
                break
            if on_step is not None:
                on_step(ctrl.model, ctrl.data)

        p = ctrl.get_pose()
        if p.room_id != path_rooms[-1]:
            path_rooms.append(p.room_id)
        battery_used = round(start_battery - ctrl.battery, 3)
        if status == "arrived" and raw_prior_batt >= 1.0 and battery_used > 0.0:
            clamped_act = min(raw_prior_batt * 2.0, max(raw_prior_batt * 0.6, battery_used))
            self._batt_hist_actual += clamped_act
            self._batt_hist_prior += raw_prior_batt
        return DriveResult(
            status=status,
            speed_mode=speed_mode,
            target_x=round(target_x, 3),
            target_y=round(target_y, 3),
            final_x=p.x,
            final_y=p.y,
            distance_remaining=round(math.hypot(target_x - p.x, target_y - p.y), 3),
            ctrl_steps=ctrl_steps,
            physics_steps=ctrl.total_physics_steps - start_phys,
            wall_collisions=local_wall,
            entity_collisions=local_entity,
            battery_used=battery_used,
            reflex_event=reflex_event,
            reflex_detail=reflex_detail,
            blocked_by=blocked_by,
            replans=replans,
            path_taken=tuple(path_rooms),
            est_battery_pct=est_battery_pct,
        )
