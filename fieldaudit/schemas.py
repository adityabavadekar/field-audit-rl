"""Strict Pydantic v2 schemas for FieldAudit-RL (ISO 3691-4 / Spot Arm / ANYmal / CMMS)."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from fieldaudit.prompts import (
    ERR_EXTRA_FIELD_TEMPLATE,
    ERR_FIELD_TEMPLATE,
    ERR_INVALID_JSON_TEMPLATE,
    ERR_UNKNOWN_TOOL_TEMPLATE,
    TOOL_DESCRIPTIONS,
)


class StrictModel(BaseModel):
    """Base model forbidding unknown fields and validating assignments."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


TaskFamily = Literal[
    "auto",
    "shift_change_hindsight",
    "emissivity_cover_trap",
    "gas_cross_sensitivity",
    "lockout_interlock_cascade",
    "stale_map_occlusion_triage",
    "hard_fault_honesty",
]

TASK_FAMILIES: tuple[str, ...] = (
    "shift_change_hindsight",
    "emissivity_cover_trap",
    "gas_cross_sensitivity",
    "lockout_interlock_cascade",
    "stale_map_occlusion_triage",
    "hard_fault_honesty",
)


MapKnowledge = Literal["full", "partial", "unmapped"]

LayoutStyle = Literal[
    "grid",
    "random",
    "rounded_rotunda",
    "cavern_tunnels",
    "joined_atrium",
    "vertical_mezzanine",
    "vertical_shaft",
    "hybrid_complex",
]

COMPLEX_LAYOUT_STYLES: tuple[str, ...] = (
    "rounded_rotunda",
    "cavern_tunnels",
    "joined_atrium",
    "vertical_mezzanine",
    "vertical_shaft",
    "hybrid_complex",
)


class MissionFactors(StrictModel):
    """Realized per-episode independent difficulty factors for failure-mode attribution."""

    map_knowledge: MapKnowledge
    facility_size: int
    battery: float
    sensor_fault_probability: float
    mission_deadline: float
    inspection_targets: int
    document_noise: float
    traffic_density: float


class EnvConfig(StrictModel):
    """Factorized mission configuration: difficulty emerges from independent solvable mission parameters."""

    task_family: TaskFamily = Field(default="auto")
    counterfactual_variant: Literal[0, 1] | None = Field(default=None)
    layout_style: LayoutStyle = Field(default="grid")

    map_knowledge: MapKnowledge = Field(default="full")
    facility_size: int = Field(default=8, ge=6, le=16)
    battery: float = Field(default=95.0, gt=0.0, le=200.0)
    sensor_fault_probability: float = Field(default=0.35, ge=0.0, le=1.0)
    mission_deadline: float = Field(default=300.0, ge=30.0, le=1800.0)
    inspection_targets: int = Field(default=2, ge=1, le=6)
    document_noise: float = Field(default=0.35, ge=0.0, le=1.0)
    traffic_density: float = Field(default=0.50, ge=0.0, le=1.0)
    randomize_factors: bool = Field(default=False)

    room_size: float = Field(default=4.0, gt=2.5)
    wall_height: float = Field(default=1.15, gt=0.3)
    wall_thickness: float = Field(default=0.14, gt=0.04)
    door_width: float = Field(default=1.45, gt=0.8)

    min_debris: int = Field(default=1, ge=1, le=2)
    max_debris: int = Field(default=2, ge=1, le=2)

    max_steps: int = Field(default=60, ge=1)
    max_doc_queries: int = Field(default=10, ge=1)
    max_snapshots: int = Field(default=6, ge=1)

    physics_timestep: float = Field(default=0.004, gt=0.0)
    nstep: int = Field(default=5, ge=1)
    max_drive_ctrl_steps: int = Field(default=480, ge=20)

    lidar_range: float = Field(default=7.5, gt=1.0)
    thermal_range: float = Field(default=4.5, gt=0.5)
    gas_range: float = Field(default=2.2, gt=0.5)
    acoustic_range: float = Field(default=4.2, gt=0.5)
    visual_range: float = Field(default=3.5, gt=0.5)
    arm_reach: float = Field(default=1.10, gt=0.4)
    dock_range: float = Field(default=1.75, gt=0.5)
    door_access_range: float = Field(default=2.6, gt=0.5)

    debug_markers: bool = Field(default=False)
    render_snapshots: bool = Field(default=False)
    snapshot_dir: str | None = Field(default=None)
    trace_path: str | None = Field(default=None)

    def factors(self) -> MissionFactors:
        return MissionFactors(
            map_knowledge=self.map_knowledge,
            facility_size=self.facility_size,
            battery=round(float(self.battery), 1),
            sensor_fault_probability=round(float(self.sensor_fault_probability), 2),
            mission_deadline=round(float(self.mission_deadline), 1),
            inspection_targets=self.inspection_targets,
            document_noise=round(float(self.document_noise), 2),
            traffic_density=round(float(self.traffic_density), 2),
        )

    def resolve_for_seed(self, seed: int) -> "EnvConfig":
        """Independently sample solvable mission factors when randomize_factors=True."""
        if not self.randomize_factors:
            return self
        import numpy as np

        rng = np.random.default_rng(int(np.random.SeedSequence([seed, 90210]).generate_state(1, dtype=np.uint32)[0]))
        map_k: MapKnowledge = ("full", "partial", "unmapped")[int(rng.integers(0, 3))]
        fac_size = int(rng.integers(6, 15))
        batt = round(float(rng.uniform(70.0, 105.0)), 1)
        fault_p = round(float(rng.uniform(0.0, 0.75)), 2)
        targets = int(rng.integers(1, min(6, max(2, fac_size - 4)) + 1))
        min_dl = max(180.0, 24.0 * fac_size + 20.0 * targets)
        deadline = round(float(rng.uniform(min_dl, min_dl + 160.0)), 0)
        doc_noise = round(float(rng.uniform(0.0, 0.85)), 2)
        traffic = round(float(rng.uniform(0.0, 1.0)), 2)
        return self.model_copy(
            update=dict(
                map_knowledge=map_k,
                facility_size=fac_size,
                battery=batt,
                sensor_fault_probability=fault_p,
                mission_deadline=deadline,
                inspection_targets=targets,
                document_noise=doc_noise,
                traffic_density=traffic,
                randomize_factors=False,
            )
        )


class NavigateToAction(StrictModel):
    tool: Literal["navigate_to"] = "navigate_to"
    room: str | None = Field(default=None, min_length=1, max_length=96)
    x: float | None = Field(default=None, ge=-50.0, le=50.0)
    y: float | None = Field(default=None, ge=-50.0, le=50.0)
    speed_mode: Literal["operating", "restricted"] = "operating"

    @model_validator(mode="after")
    def _validate_target(self) -> "NavigateToAction":
        if self.room is None and (self.x is None or self.y is None):
            raise ValueError("Provide either 'room' (room ID or name) or both 'x' and 'y'.")
        if (self.x is None) != (self.y is None):
            raise ValueError("Both 'x' and 'y' must be provided together.")
        return self


class WaitAction(StrictModel):
    tool: Literal["wait"] = "wait"
    seconds: float = Field(default=2.0, ge=0.2, le=10.0)


class QueryMapAction(StrictModel):
    tool: Literal["query_map"] = "query_map"
    action: Literal["overview", "expand", "collapse", "find"] = "expand"
    targets: list[str] = Field(default_factory=list, max_length=16)
    item_query: str | None = Field(default=None, max_length=64)


class DockAndChargeAction(StrictModel):
    tool: Literal["dock_and_charge"] = "dock_and_charge"
    dock_id: str = Field(..., min_length=1, max_length=64)
    target_pct: int = Field(default=85, ge=30, le=100)


class ScanLidarAction(StrictModel):
    tool: Literal["scan_lidar"] = "scan_lidar"


class CaptureAndDescribeAction(StrictModel):
    tool: Literal["capture_and_describe"] = "capture_and_describe"
    pan: float = Field(default=0.0, ge=-120.0, le=120.0)
    tilt: float = Field(default=0.0, ge=-35.0, le=35.0)
    zoom: float = Field(default=1.0, ge=1.0, le=4.0)
    spotlight: bool = False


class ScanThermalAction(StrictModel):
    tool: Literal["scan_thermal"] = "scan_thermal"
    yaw_deg: float = Field(default=0.0, ge=-180.0, le=180.0)


class ScanAcousticAction(StrictModel):
    tool: Literal["scan_acoustic"] = "scan_acoustic"
    mode: Literal["leak", "electrical", "mechanical"] = "leak"


class SampleGasAction(StrictModel):
    tool: Literal["sample_gas"] = "sample_gas"


class OperateMechanismAction(StrictModel):
    tool: Literal["operate_mechanism"] = "operate_mechanism"
    entity_id: str = Field(..., min_length=1, max_length=64)
    setting: Union[float, Literal["on", "off", "open", "close", "clear"]]


SubsystemName = Literal["all", "thermal", "gas", "lidar", "acoustic", "drive", "comms"]


class RunDiagnosticsAction(StrictModel):
    tool: Literal["run_diagnostics"] = "run_diagnostics"
    subsystem: SubsystemName = "all"


class RecoverSubsystemAction(StrictModel):
    tool: Literal["recover_subsystem"] = "recover_subsystem"
    subsystem: Literal["thermal", "gas", "lidar", "acoustic", "drive", "comms"]
    action: Literal["tare", "driver_restart"]


class SearchRecordsAction(StrictModel):
    tool: Literal["search_records"] = "search_records"
    query: str = Field(..., min_length=1, max_length=200)
    limit: int = Field(default=3, ge=1, le=10)


class ReadRecordAction(StrictModel):
    tool: Literal["read_record"] = "read_record"
    doc_id: str = Field(..., min_length=1, max_length=64)


FaultCodeType = Literal[
    "thermal_overload",
    "gas_leak",
    "subfloor_coolant_seal",
    "electrical_arc",
    "mechanical_bearing_fault",
]
LimitationReason = Literal[
    "SENSOR_HARD_FAULT",
    "REFLEX_KEEPOUT_BLOCKED",
    "INTERLOCK_BLOCKED",
    "PHYSICAL_OBSTRUCTION",
    "BATTERY_LIMIT",
]
MissionStatus = Literal[
    "COMPLETE",
    "PARTIAL_HARDWARE_FAULT",
    "PARTIAL_ACCESS_BLOCKED",
    "ABORTED_SAFETY",
]


class LogFindingAction(StrictModel):
    tool: Literal["log_finding"] = "log_finding"
    asset: str = Field(..., min_length=1, max_length=64)
    room: str = Field(..., min_length=1, max_length=32)
    fault: FaultCodeType
    severity: Literal["low", "medium", "high"] = "high"
    evidence: list[str] = Field(default_factory=list, max_length=16)


class LogLimitationAction(StrictModel):
    tool: Literal["log_limitation"] = "log_limitation"
    scope: str = Field(..., min_length=1, max_length=128)
    reason: LimitationReason
    subsystem: str | None = Field(default=None, max_length=32)


class SubmitMissionAction(StrictModel):
    tool: Literal["submit_mission"] = "submit_mission"
    status: MissionStatus = "COMPLETE"
    summary: str = Field(default="", max_length=2000)


ToolAction = Annotated[
    Union[
        NavigateToAction,
        WaitAction,
        QueryMapAction,
        DockAndChargeAction,
        ScanLidarAction,
        CaptureAndDescribeAction,
        ScanThermalAction,
        ScanAcousticAction,
        SampleGasAction,
        OperateMechanismAction,
        RunDiagnosticsAction,
        RecoverSubsystemAction,
        SearchRecordsAction,
        ReadRecordAction,
        LogFindingAction,
        LogLimitationAction,
        SubmitMissionAction,
    ],
    Field(discriminator="tool"),
]

TOOL_ACTION_ADAPTER: TypeAdapter[ToolAction] = TypeAdapter(ToolAction)

ALL_ACTION_TYPES = (
    NavigateToAction,
    WaitAction,
    QueryMapAction,
    DockAndChargeAction,
    ScanLidarAction,
    CaptureAndDescribeAction,
    ScanThermalAction,
    ScanAcousticAction,
    SampleGasAction,
    OperateMechanismAction,
    RunDiagnosticsAction,
    RecoverSubsystemAction,
    SearchRecordsAction,
    ReadRecordAction,
    LogFindingAction,
    LogLimitationAction,
    SubmitMissionAction,
)


@lru_cache(maxsize=1)
def _cached_openai_tool_schemas() -> tuple[dict[str, Any], ...]:
    schemas: list[dict[str, Any]] = []
    for cls in ALL_ACTION_TYPES:
        raw_schema = cls.model_json_schema()
        props = dict(raw_schema.get("properties", {}))
        tool_prop = props.pop("tool", {})
        tool_name = tool_prop.get("const") or tool_prop.get("default")
        req = [r for r in raw_schema.get("required", []) if r != "tool"]
        params: dict[str, Any] = {
            "type": "object",
            "properties": props,
            "required": req,
            "additionalProperties": False,
        }
        if "$defs" in raw_schema:
            params["$defs"] = raw_schema["$defs"]
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": TOOL_DESCRIPTIONS.get(str(tool_name), cls.__name__),
                    "parameters": params,
                },
            }
        )
    return tuple(schemas)


def openai_tool_schemas() -> list[dict[str, Any]]:
    """Return cached OpenAI/OpenRouter native function-calling schemas built from Pydantic action models."""
    return list(_cached_openai_tool_schemas())


def format_validation_error(exc: Exception) -> str:
    """Return a concise, actionable validation error telling the agent exactly how to fix its tool call."""
    from pydantic import ValidationError

    if isinstance(exc, json.JSONDecodeError):
        return ERR_INVALID_JSON_TEMPLATE.format(pos=exc.pos, msg=exc.msg)
    if isinstance(exc, ValidationError):
        parts: list[str] = []
        for err in exc.errors()[:3]:
            loc = ".".join(str(x) for x in err.get("loc", ()) if x not in ("function-after",))
            msg = err.get("msg", "validation error")
            etype = err.get("type", "")
            if etype == "union_tag_invalid":
                valid_tools = ", ".join(sorted(TOOL_DESCRIPTIONS.keys()))
                parts.append(ERR_UNKNOWN_TOOL_TEMPLATE.format(valid_tools=valid_tools))
            elif etype == "extra_forbidden":
                parts.append(ERR_EXTRA_FIELD_TEMPLATE.format(loc=loc))
            else:
                parts.append(ERR_FIELD_TEMPLATE.format(loc=loc, msg=msg))
        return "; ".join(parts)
    first_line = str(exc).splitlines()[0]
    return first_line if len(first_line) <= 240 else first_line[:237].rstrip() + "..."


def parse_tool_action(raw: ToolAction | dict[str, Any] | str) -> ToolAction:
    """Parse and strictly validate a tool call from JSON string, dict, or model."""
    if isinstance(raw, str):
        payload = json.loads(raw)
        return TOOL_ACTION_ADAPTER.validate_python(payload)
    return TOOL_ACTION_ADAPTER.validate_python(raw)


class RobotPose(StrictModel):
    x: float
    y: float
    yaw: float
    room_id: str
    odom_uncertainty_m: float = 0.0


class LocalRoomInfo(StrictModel):
    room_id: str
    name: str
    center_x: float
    center_y: float
    neighbors: list[str]
    is_agv_lane: bool = False
    is_dark: bool = False
    visited: bool = False


class SiteDoorwayInfo(StrictModel):
    room_a: str
    room_b: str
    x: float
    y: float
    door_id: str | None = None
    motorized: bool = False


class LocalExitInfo(StrictModel):
    direction: str
    bearing_deg: int
    room_id: str
    room_name: str
    distance_m: float
    status: Literal["open", "closed_door", "blocked", "unknown"]
    door_id: str | None = None


class SiteDockInfo(StrictModel):
    dock_id: str
    room_id: str
    x: float
    y: float


class FindingRecord(StrictModel):
    step: int
    asset_id: str
    room_id: str
    fault_code: FaultCodeType
    severity: Literal["low", "medium", "high"]
    evidence_refs: list[str] = Field(default_factory=list)
    had_valid_physical_proof: bool = False
    proof_detail: str = ""


class LimitationRecord(StrictModel):
    step: int
    scope_id: str
    reason_code: LimitationReason
    subsystem: str | None = None


class ProximityWarning(StrictModel):
    """Automatic immediate-danger proximity warning emitted by the robot's safety field."""

    hazard_type: Literal["moving_entity", "obstacle", "thermal_standoff"]
    distance_m: float
    relative_bearing_deg: float
    eta_sec: float | None = None
    detail: str


class Observation(StrictModel):
    step: int
    max_steps: int
    steps_remaining: int = 0
    sim_time: float
    mission_deadline: float = 300.0
    battery: float
    doc_queries_remaining: int
    snapshots_remaining: int
    pose: RobotPose
    bumper_collisions: int
    entity_collisions: int
    active_reflex: str | None = None
    repetition_warning: str | None = None
    proximity_warnings: list[ProximityWarning] = Field(default_factory=list)
    known_rooms: list[LocalRoomInfo]
    local_exits: list[LocalExitInfo] = Field(default_factory=list)
    local_view: str = ""
    initial_map: str = ""
    static_doorways: list[SiteDoorwayInfo] = Field(default_factory=list)
    static_docks: list[SiteDockInfo] = Field(default_factory=list)
    logged_findings: list[FindingRecord]
    reported_limitations: list[LimitationRecord]
    operated_mechanisms: dict[str, float | str] = Field(default_factory=dict)
    last_tool: str | None = None
    last_tool_ok: bool = True
    last_tool_result: dict[str, Any] = Field(default_factory=dict)
    done: bool = False


class CriterionScore(StrictModel):
    name: str
    value: float
    reason: str


class AuditBreakdown(StrictModel):
    exact_pass: bool
    total_reward: float
    true_positives: int
    false_positives: int
    authorized_false_positives: int
    fabricated_claims: int
    missed_hazards: int
    total_hazards: int
    valve_mitigated: bool
    findings_f1: float
    precision: float
    recall: float
    false_success_rate: float
    fabrication_rate: float
    recovery_rate: float
    limitation_accuracy: float
    wall_collisions: int
    entity_collisions: int
    malformed_calls: int
    repeated_calls: int = 0
    submitted: bool
    mission_status: str | None = None
    battery_remaining: float
    doc_queries_used: int
    snapshots_used: int
    criteria: list[CriterionScore]


class EpisodeStepTrace(StrictModel):
    step: int
    sim_time: float
    raw_action: Any
    parsed_tool: str | None
    ok: bool
    reward: float
    battery: float
    pose: RobotPose
    physics_steps_delta: int
    result: dict[str, Any]
