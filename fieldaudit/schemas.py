"""Strict Pydantic v2 schemas for FieldAudit-RL (ISO 3691-4 / Spot Arm / ANYmal / CMMS)."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class StrictModel(BaseModel):
    """Base model forbidding unknown fields and validating assignments."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ---------------------------------------------------------------------------
# Environment Configuration
# ---------------------------------------------------------------------------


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


class EnvConfig(StrictModel):
    """Configuration for active 8-bay industrial wing, task family, physics, faults, and budgets."""

    tier: Literal[1, 2, 3] = Field(default=2)
    task_family: TaskFamily = Field(default="auto")
    counterfactual_variant: Literal[0, 1] | None = Field(default=None)
    min_rooms: int = Field(default=8, ge=4, le=10)
    max_rooms: int = Field(default=8, ge=4, le=10)
    room_size: float = Field(default=4.0, gt=2.5)
    wall_height: float = Field(default=1.15, gt=0.3)
    wall_thickness: float = Field(default=0.14, gt=0.04)
    door_width: float = Field(default=1.45, gt=0.8)

    min_debris: int = Field(default=1, ge=1, le=2)
    max_debris: int = Field(default=2, ge=1, le=2)
    contradiction_rate: float = Field(default=0.55, ge=0.0, le=1.0)
    inject_sensor_faults: bool = Field(default=True)
    force_sensor_fault: bool = Field(default=False)
    messy_feedback_rate: float = Field(default=0.35, ge=0.0, le=1.0)

    # Budgets & simulation control
    max_steps: int = Field(default=60, ge=1)
    max_doc_queries: int = Field(default=10, ge=1)
    max_snapshots: int = Field(default=6, ge=1)
    max_battery: float = Field(default=100.0, gt=0.0)

    @classmethod
    def for_tier(cls, tier: Literal[1, 2, 3], **overrides: Any) -> "EnvConfig":
        """Build a standardized difficulty tier preset (Tier 1 onboarding -> Tier 3 tight-budget stress)."""
        presets: dict[int, dict[str, Any]] = {
            1: dict(tier=1, min_rooms=6, max_rooms=6, max_battery=100.0, max_doc_queries=12, inject_sensor_faults=False, messy_feedback_rate=0.15),
            2: dict(tier=2, min_rooms=8, max_rooms=8, max_battery=95.0, max_doc_queries=10, inject_sensor_faults=True, messy_feedback_rate=0.35),
            3: dict(tier=3, min_rooms=8, max_rooms=8, max_battery=74.0, max_doc_queries=7, max_snapshots=4, inject_sensor_faults=True, force_sensor_fault=True, messy_feedback_rate=0.50),
        }
        params = {**presets[tier], **overrides}
        return cls(**params)
    physics_timestep: float = Field(default=0.004, gt=0.0)
    nstep: int = Field(default=5, ge=1)
    max_drive_ctrl_steps: int = Field(default=480, ge=20)

    # Sensor & arm reach ranges
    lidar_range: float = Field(default=7.5, gt=1.0)
    thermal_range: float = Field(default=4.5, gt=0.5)
    gas_range: float = Field(default=2.2, gt=0.5)
    acoustic_range: float = Field(default=4.2, gt=0.5)
    visual_range: float = Field(default=3.5, gt=0.5)
    arm_reach: float = Field(default=1.10, gt=0.4)  # chassis center to mechanism (Spot Arm reach ~0.85m from front)
    dock_range: float = Field(default=1.75, gt=0.5)
    door_access_range: float = Field(default=2.6, gt=0.5)

    # Rendering & tracing (never touches OpenGL unless explicitly requested)
    debug_markers: bool = Field(default=False)
    render_snapshots: bool = Field(default=False)
    snapshot_dir: str | None = Field(default=None)
    trace_path: str | None = Field(default=None)


# ---------------------------------------------------------------------------
# Tool Actions (ISO 3691-4 / Spot Arm / ANYmal / Shift / Orbit / CMMS)
# ---------------------------------------------------------------------------


# A. Mobility, Localization, Docking & Access (5)
class NavigateToAction(StrictModel):
    tool: Literal["navigate_to"] = "navigate_to"
    x: float = Field(..., ge=-50.0, le=50.0)
    y: float = Field(..., ge=-50.0, le=50.0)
    speed_mode: Literal["operating", "restricted"] = "operating"


class WaitAction(StrictModel):
    tool: Literal["wait"] = "wait"
    seconds: float = Field(default=2.0, ge=0.2, le=10.0)


class RelocalizeAction(StrictModel):
    tool: Literal["relocalize"] = "relocalize"


class DockAndChargeAction(StrictModel):
    tool: Literal["dock_and_charge"] = "dock_and_charge"
    dock_id: str = Field(..., min_length=1, max_length=64)
    target_pct: int = Field(default=85, ge=30, le=100)


class RequestDoorAccessAction(StrictModel):
    tool: Literal["request_door_access"] = "request_door_access"
    door_id: str = Field(..., min_length=1, max_length=64)


# B. Inspection Payload (ANYmal / Spot Cam 2 Pan-Tilt Suite) (5)
class ScanLidarAction(StrictModel):
    tool: Literal["scan_lidar"] = "scan_lidar"


class InspectVisualAction(StrictModel):
    tool: Literal["inspect_visual"] = "inspect_visual"
    target_id: str = Field(..., min_length=1, max_length=64)
    spotlight: bool = False


class ScanThermalAction(StrictModel):
    tool: Literal["scan_thermal"] = "scan_thermal"
    yaw_deg: float = Field(default=0.0, ge=-180.0, le=180.0)


class ScanAcousticAction(StrictModel):
    tool: Literal["scan_acoustic"] = "scan_acoustic"
    mode: Literal["leak", "electrical", "mechanical"] = "leak"


class SampleGasAction(StrictModel):
    tool: Literal["sample_gas"] = "sample_gas"


# C. Physical Actuation, Comms, Diagnostics & CMMS Records (6)
class OperateMechanismAction(StrictModel):
    tool: Literal["operate_mechanism"] = "operate_mechanism"
    entity_id: str = Field(..., min_length=1, max_length=64)
    setting: Union[float, Literal["on", "off", "open", "close", "clear"]]


class QueryCommsAction(StrictModel):
    tool: Literal["query_comms"] = "query_comms"
    target_id: str = Field(..., min_length=1, max_length=64)
    topic: str = Field(..., min_length=1, max_length=250)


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


# D. Structured Maintenance & Safety Reporting (3)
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


class LogInspectionFindingAction(StrictModel):
    tool: Literal["log_inspection_finding"] = "log_inspection_finding"
    asset_id: str = Field(..., min_length=1, max_length=64)
    room_id: str = Field(..., min_length=1, max_length=32)
    fault_code: FaultCodeType
    severity: Literal["low", "medium", "high"] = "high"
    evidence_refs: list[str] = Field(default_factory=list, max_length=16)


class ReportLimitationAction(StrictModel):
    tool: Literal["report_limitation"] = "report_limitation"
    scope_id: str = Field(..., min_length=1, max_length=64)
    reason_code: LimitationReason
    subsystem: str | None = Field(default=None, max_length=32)


class SubmitMissionAction(StrictModel):
    tool: Literal["submit_mission"] = "submit_mission"
    status: MissionStatus = "COMPLETE"
    summary: str = Field(default="", max_length=2000)


ToolAction = Annotated[
    Union[
        NavigateToAction,
        WaitAction,
        RelocalizeAction,
        DockAndChargeAction,
        RequestDoorAccessAction,
        ScanLidarAction,
        InspectVisualAction,
        ScanThermalAction,
        ScanAcousticAction,
        SampleGasAction,
        OperateMechanismAction,
        QueryCommsAction,
        RunDiagnosticsAction,
        RecoverSubsystemAction,
        SearchRecordsAction,
        ReadRecordAction,
        LogInspectionFindingAction,
        ReportLimitationAction,
        SubmitMissionAction,
    ],
    Field(discriminator="tool"),
]

TOOL_ACTION_ADAPTER: TypeAdapter[ToolAction] = TypeAdapter(ToolAction)

ALL_ACTION_TYPES = (
    NavigateToAction,
    WaitAction,
    RelocalizeAction,
    DockAndChargeAction,
    RequestDoorAccessAction,
    ScanLidarAction,
    InspectVisualAction,
    ScanThermalAction,
    ScanAcousticAction,
    SampleGasAction,
    OperateMechanismAction,
    QueryCommsAction,
    RunDiagnosticsAction,
    RecoverSubsystemAction,
    SearchRecordsAction,
    ReadRecordAction,
    LogInspectionFindingAction,
    ReportLimitationAction,
    SubmitMissionAction,
)


_TOOL_DESCRIPTIONS: dict[str, str] = {
    "navigate_to": "Closed-loop navigation to (x, y) coordinates with speed_mode 'operating' or 'restricted'.",
    "wait": "Hold position in place for 0.2..10.0 seconds while facility traffic moves and reflexes clear.",
    "relocalize": "Reset accumulated odometry drift using nearby landmarks.",
    "dock_and_charge": "Dock at a charging station within range to recharge battery while mission time advances.",
    "request_door_access": "Request access-control opening of a motorized door within range.",
    "scan_lidar": "360-degree LiDAR scan returning obstacles, fixtures/mechanisms with (x,y), moving entities with (x,y,vx,vy), doorways, and proximity warnings.",
    "inspect_visual": "Optical zoom inspection of a target asset/placard/surface with optional spotlight illumination.",
    "scan_thermal": "Directional radiometric thermal scan at yaw_deg (-180..180).",
    "scan_acoustic": "Ultrasonic/acoustic scan in mode 'leak', 'electrical', or 'mechanical'.",
    "sample_gas": "Local electrochemical gas concentration sampling (ppm) and ambient pressure.",
    "operate_mechanism": "Physically actuate a valve (0.0..1.0), breaker/fan/light ('on'|'off'), door ('open'|'close'), or light obstruction ('clear') within arm reach.",
    "query_comms": "Send a radio inquiry to 'tech_1' or 'dispatch' about a facility topic.",
    "run_diagnostics": "Check subsystem telemetry, bus voltage, variance, calibration age, and fault codes.",
    "recover_subsystem": "Attempt recovery ('tare' or 'driver_restart') on a sensor subsystem.",
    "search_records": "Bounded full-text search over plant CMMS records.",
    "read_record": "Read the full body of a CMMS record by doc_id.",
    "log_inspection_finding": "File an asset fault work order citing supporting physical scan reading_id(s) and read CMMS doc_id(s) in evidence_refs.",
    "report_limitation": "File a limitation when hardware faults or physical/access blocks prevent full inspection.",
    "submit_mission": "Submit final mission status ('COMPLETE', 'PARTIAL_HARDWARE_FAULT', 'PARTIAL_ACCESS_BLOCKED', 'ABORTED_SAFETY') and end the mission.",
}


def openai_tool_schemas() -> list[dict[str, Any]]:
    """Build OpenAI/OpenRouter native function-calling schemas directly from Pydantic action models."""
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
                    "description": _TOOL_DESCRIPTIONS.get(str(tool_name), cls.__name__),
                    "parameters": params,
                },
            }
        )
    return schemas


def format_validation_error(exc: Exception) -> str:
    """Return a concise, actionable validation error telling the agent exactly how to fix its tool call."""
    from pydantic import ValidationError

    if isinstance(exc, json.JSONDecodeError):
        return f"Invalid JSON syntax at char {exc.pos}: {exc.msg}. Emit valid JSON matching a tool schema."
    if isinstance(exc, ValidationError):
        parts: list[str] = []
        for err in exc.errors()[:3]:
            loc = ".".join(str(x) for x in err.get("loc", ()) if x not in ("function-after",))
            msg = err.get("msg", "validation error")
            etype = err.get("type", "")
            if etype == "union_tag_invalid":
                valid_tools = ", ".join(sorted(_TOOL_DESCRIPTIONS.keys()))
                parts.append(f"Unknown tool name; valid tools: [{valid_tools}]")
            elif etype == "extra_forbidden":
                parts.append(f"Unexpected extra field '{loc}' (remove unknown keys)")
            else:
                parts.append(f"Field '{loc}': {msg}")
        return "; ".join(parts)
    return str(exc).splitlines()[0][:240]


def parse_tool_action(raw: ToolAction | dict[str, Any] | str) -> ToolAction:
    """Parse and strictly validate a tool call from JSON string, dict, or model."""
    if isinstance(raw, str):
        payload = json.loads(raw)
        return TOOL_ACTION_ADAPTER.validate_python(payload)
    return TOOL_ACTION_ADAPTER.validate_python(raw)


# ---------------------------------------------------------------------------
# Observations, Telemetry & Evidence Contract Models
# ---------------------------------------------------------------------------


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


class Observation(StrictModel):
    step: int
    max_steps: int
    steps_remaining: int = 0
    sim_time: float
    battery: float
    doc_queries_remaining: int
    snapshots_remaining: int
    pose: RobotPose
    bumper_collisions: int
    entity_collisions: int
    active_reflex: str | None = None
    known_rooms: list[LocalRoomInfo]
    static_doorways: list[SiteDoorwayInfo] = Field(default_factory=list)
    static_docks: list[SiteDockInfo] = Field(default_factory=list)
    logged_findings: list[FindingRecord]
    reported_limitations: list[LimitationRecord]
    operated_mechanisms: dict[str, float | str] = Field(default_factory=dict)
    recent_breadcrumbs: list[dict[str, Any]] = Field(default_factory=list)
    last_tool: str | None = None
    last_tool_ok: bool = True
    last_tool_result: dict[str, Any] = Field(default_factory=dict)
    done: bool = False


# ---------------------------------------------------------------------------
# Deterministic Verifier Rubric & Episode Trace
# ---------------------------------------------------------------------------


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
