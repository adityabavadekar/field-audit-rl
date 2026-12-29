"""Data models for the 8-bay industrial wing across all 5 advanced task families."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Room:
    room_id: str
    name: str
    grid_x: int
    grid_y: int
    center_x: float
    center_y: float
    size: float
    neighbors: tuple[str, ...]
    is_agv_lane: bool = False
    is_dark: bool = False
    legacy_units: bool = False
    rf_dead_zone: bool = False
    elevation_z: float = 0.0
    radius: float = 2.0
    shape: Literal["rect", "round", "cave", "joined", "terrace"] = "rect"
    polygon: tuple[tuple[float, float], ...] = ()
    zone_hint: str = ""


@dataclass(frozen=True)
class Doorway:
    room_a: str
    room_b: str
    x: float
    y: float
    orientation: Literal["horizontal", "vertical", "angled"]
    width: float
    door_id: str | None = None
    motorized: bool = False
    initially_closed: bool = False
    interlock_entity: str | None = None
    yaw: float = 0.0
    z_base: float = 0.0


@dataclass(frozen=True)
class WallSegment:
    name: str
    x: float
    y: float
    half_x: float
    half_y: float
    height: float
    yaw: float = 0.0
    z_base: float = 0.0
    rgba: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class FloorSurface:
    name: str
    x: float
    y: float
    z: float
    half_x: float
    half_y: float
    half_z: float
    yaw: float = 0.0
    pitch: float = 0.0
    rgba: tuple[float, float, float, float] = (0.30, 0.34, 0.40, 1.0)
    is_ramp: bool = False
    shape: Literal["box", "cylinder"] = "box"


@dataclass(frozen=True)
class StaticObstacle:
    obstacle_id: str
    room_id: str
    label: str
    x: float
    y: float
    half_x: float
    half_y: float
    height: float
    mass_kg: float = 240.0
    yaw: float = 0.0
    z_base: float = 0.0
    shape: Literal["box", "cylinder"] = "box"


@dataclass(frozen=True)
class DebrisBlock:
    debris_id: str
    room_id: str
    x: float
    y: float
    half_size: float = 0.22
    height: float = 0.28
    mass: float = 3.2


@dataclass(frozen=True)
class ChargingDock:
    dock_id: str
    room_id: str
    x: float
    y: float


@dataclass(frozen=True)
class FacilityMechanism:
    entity_id: str
    room_id: str
    mechanism_type: Literal["valve", "light", "exhaust_fan", "breaker"]
    x: float
    y: float
    initial_setting: float | str
    target_setting: float | str | None = None
    placard_text: str = ""


@dataclass(frozen=True)
class Hazard:
    hazard_id: str
    asset_id: str
    room_id: str
    fault_code: Literal[
        "thermal_overload",
        "gas_leak",
        "subfloor_coolant_seal",
        "electrical_arc",
        "mechanical_bearing_fault",
    ]
    severity: Literal["low", "medium", "high"]
    x: float
    y: float
    peak_reading: float
    equipment: str
    is_authorized: bool = False
    decoy_reason: str | None = None
    has_puddle: bool = False
    surface_finish: Literal["painted", "bare_stainless", "glass_cover"] = "painted"
    occluded_side: Literal["none", "west", "south"] = "none"
    acoustic_signature_db: float = 0.0
    acoustic_mode: Literal["leak", "electrical", "mechanical"] = "leak"
    mitigation_entity_id: str | None = None
    mitigation_target: float | str | None = None
    requires_hindsight: bool = False


@dataclass(frozen=True)
class SensorFaultSpec:
    subsystem: Literal["thermal", "gas", "lidar", "acoustic", "drive", "comms"]
    fault_class: Literal["HARD_DROPOUT", "STUCK_AT", "BIAS_DRIFT"]
    trigger_step: int
    bias_offset: float = 0.0
    stuck_value: float = 23.4
    fault_code: str = "ERR_BUS_0x2A"

    @property
    def recoverable(self) -> bool:
        return self.fault_class in ("STUCK_AT", "BIAS_DRIFT")


@dataclass(frozen=True)
class Document:
    doc_id: str
    category: Literal["blueprint", "shift_log", "radio_msg", "retrofit_memo", "manual", "permit"]
    title: str
    room_hint: str
    timestamp: str
    author_role: str
    body: str
    is_contradictory: bool = False


@dataclass(frozen=True)
class DynamicEntityConfig:
    agv_waypoints: tuple[tuple[float, float], ...]
    agv_speed: float
    agv_pause_s: float = 0.65
    traffic_density: float = 0.5


@dataclass(frozen=True)
class FacilityWorld:
    seed: int
    task_family: str
    rooms: tuple[Room, ...]
    doorways: tuple[Doorway, ...]
    walls: tuple[WallSegment, ...]
    static_obstacles: tuple[StaticObstacle, ...]
    debris: tuple[DebrisBlock, ...]
    docks: tuple[ChargingDock, ...]
    mechanisms: tuple[FacilityMechanism, ...]
    hazards: tuple[Hazard, ...]
    faults: tuple[SensorFaultSpec, ...]
    documents: tuple[Document, ...]
    dynamic_cfg: DynamicEntityConfig
    subfloor_room_id: str
    clue_room_id: str
    authorized_room_id: str
    spawn_x: float
    spawn_y: float
    spawn_yaw: float
    bounds: tuple[float, float, float, float]
    factors: dict[str, object] = field(default_factory=dict)
    floor_surfaces: tuple[FloorSurface, ...] = ()
    layout_style: str = "grid"
    room_map: dict[str, Room] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "room_map", {r.room_id: r for r in self.rooms})

    @staticmethod
    def _point_in_polygon(x: float, y: float, poly: tuple[tuple[float, float], ...]) -> bool:
        inside = False
        n = len(poly)
        j = n - 1
        for i in range(n):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
                inside = not inside
            j = i
        return inside

    def room_at(self, x: float, y: float) -> str:
        best_id = self.rooms[0].room_id
        best_d2 = float("inf")
        for r in self.rooms:
            if r.polygon:
                if self._point_in_polygon(x, y, r.polygon):
                    return r.room_id
            elif r.shape in ("round", "cave"):
                if (x - r.center_x) ** 2 + (y - r.center_y) ** 2 <= r.radius ** 2:
                    return r.room_id
            else:
                half = r.size * 0.5
                if abs(x - r.center_x) <= half and abs(y - r.center_y) <= half:
                    return r.room_id
            d2 = (x - r.center_x) ** 2 + (y - r.center_y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_id = r.room_id
        return best_id

    def resolve_room(self, room_ref: str) -> Room | None:
        """Resolve a room by ID (e.g. 'R6'), full name, combined label, or unambiguous substring."""
        raw = room_ref.strip()
        if not raw:
            return None
        low = raw.lower()
        norm = " ".join(low.replace("_", " ").replace("-", " ").replace(":", " ").replace("(", " ").replace(")", " ").split())

        for r in self.rooms:
            if r.room_id.lower() == low or r.name.lower() == low:
                return r

        for r in self.rooms:
            rid_low = r.room_id.lower()
            name_norm = " ".join(r.name.lower().replace("_", " ").replace("-", " ").split())
            if norm == name_norm or norm == f"{rid_low} {name_norm}":
                return r
            tokens = norm.split()
            if tokens and tokens[0] == rid_low:
                return r

        sub_matches = [
            r
            for r in self.rooms
            if norm in " ".join(r.name.lower().replace("_", " ").replace("-", " ").split())
        ]
        if len(sub_matches) == 1:
            return sub_matches[0]
        return None
