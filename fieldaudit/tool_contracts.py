"""Centralized typed tool contracts: ToolSpec registry, strongly-typed result models, and unified formatters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fieldaudit.constants import ToolName
from fieldaudit.prompts import TOOL_DESCRIPTIONS
from fieldaudit.schemas import (
    CaptureAndDescribeAction,
    DockAndChargeAction,
    LimitationRecord,
    LogFindingAction,
    LogLimitationAction,
    NavigateToAction,
    OperateMechanismAction,
    QueryMapAction,
    ReadRecordAction,
    RecoverSubsystemAction,
    RobotPose,
    RunDiagnosticsAction,
    SampleGasAction,
    ScanAcousticAction,
    ScanLidarAction,
    ScanThermalAction,
    SearchRecordsAction,
    SubmitMissionAction,
    WaitAction,
)


class ToolResultBase(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ErrorResult(ToolResultBase):
    error: str
    detail: str | None = None
    entity_id: str | None = None
    dock_id: str | None = None
    room: str | None = None
    known_rooms: list[str] | None = None
    active_reflex: str | None = None
    expected: str | None = None
    queries_remaining: int | None = None
    snapshots_remaining: int | None = None
    battery: float | None = None
    distance_m: float | None = None
    reach_m: float | None = None
    los: str | None = None


class AccessChangeInfo(ToolResultBase):
    edge: str
    status: str
    by: str | None = None


class DiscoveredItemInfo(ToolResultBase):
    id: str
    kind: str
    room: str
    x: float
    y: float
    state: str | float | None = None


class DiscoveryDelta(ToolResultBase):
    rooms: list[str] = Field(default_factory=list)
    connections: list[str] = Field(default_factory=list)
    accessibility_changes: list[AccessChangeInfo] = Field(default_factory=list)
    items: list[DiscoveredItemInfo] = Field(default_factory=list)
    dark_rooms_entered: list[str] = Field(default_factory=list)


class NavigateResult(ToolResultBase):
    status: str
    speed_mode: str = "operating"
    target_x: float = 0.0
    target_y: float = 0.0
    final_x: float = 0.0
    final_y: float = 0.0
    distance_remaining: float = 0.0
    ctrl_steps: int = 0
    physics_steps: int = 0
    wall_collisions: int = 0
    entity_collisions: int = 0
    battery_used: float = 0.0
    reflex_event: str | None = None
    reflex_detail: str | None = None
    blocked_by: str | None = None
    replans: int = 0
    path_taken: list[str] = Field(default_factory=list)
    newly_discovered: DiscoveryDelta = Field(default_factory=DiscoveryDelta)
    target_room: str | None = None
    target_room_name: str | None = None
    target_item: str | None = None
    est_battery_pct: float = 0.0


class WaitResult(ToolResultBase):
    waited_sec: float = 0.0
    sim_time: float = 0.0
    battery: float = 0.0
    pose: RobotPose | dict[str, Any] | None = None


class QueryMapMatch(ToolResultBase):
    id: str
    kind: str
    room: str | None = None
    edge: str | None = None
    state: str | float | None = None
    status: str | None = None
    x: float | None = None
    y: float | None = None
    distance_m: float | None = None
    bearing_deg: int | None = None


class QueryMapResult(ToolResultBase):
    action: str
    prior_mode: str | None = None
    known_rooms: list[str] = Field(default_factory=list)
    visited_rooms: list[str] = Field(default_factory=list)
    expanded_rooms: list[str] = Field(default_factory=list)
    collapsed_rooms: list[str] = Field(default_factory=list)
    unknown_targets: list[str] = Field(default_factory=list)
    known_restrictions: list[dict[str, Any]] = Field(default_factory=list)
    map_text: str | None = None
    incident_map: str | None = None
    query: str | None = None
    matches: list[QueryMapMatch] = Field(default_factory=list)


class DockChargeResult(ToolResultBase):
    dock_id: str
    battery: float
    charged_sec: float = 0.0
    sim_time: float | None = None


class LidarObstacle(ToolResultBase):
    x: float
    y: float
    distance_m: float
    bearing_deg: float
    approx_width_m: float


class LidarDoorway(ToolResultBase):
    x: float
    y: float
    distance_m: float
    bearing_deg: float
    clearance_m: float
    passable: bool


class LidarMovingEntity(ToolResultBase):
    x: float
    y: float
    vx: float
    vy: float
    distance_m: float
    bearing_deg: float
    closing_speed_mps: float
    eta_sec: float | None = None


class LidarScanResult(ToolResultBase):
    obstacles: list[LidarObstacle] = Field(default_factory=list)
    doorways: list[LidarDoorway] = Field(default_factory=list)
    moving_entities: list[LidarMovingEntity] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CaptureDescribeResult(ToolResultBase):
    reading_id: str | None = None
    error: str | None = None
    snapshots_remaining: int = 0
    observation: str = ""
    image_path: str | None = None


class ThermalScanResult(ToolResultBase):
    reading_id: str | None = None
    room_id: str = ""
    yaw_deg: float | None = None
    temperature: float | None = None
    unit: str | None = None
    fresh: bool = True
    age_sec: int = 0
    generic_redline_c: float | None = None
    status: str | None = None
    fault_code: str | None = None


class GasSampleResult(ToolResultBase):
    reading_id: str | None = None
    room_id: str = ""
    gas_ppm: float | None = None
    ambient_pressure: float | None = None
    pressure_unit: str | None = None
    fresh: bool = True
    age_sec: int = 0
    status: str | None = None
    fault_code: str | None = None


class AcousticScanResult(ToolResultBase):
    reading_id: str
    room_id: str
    mode: str
    peak_db: float
    dominant_band_khz: str
    signal_to_noise_db: float


class OperateMechanismResult(ToolResultBase):
    entity_id: str
    mechanism_type: str | None = None
    setting: float | str | None = None
    new_state: str | float | None = None
    joint_angle_rad: float | None = None
    action: str | None = None
    displacement_m: float | None = None
    new_pos: list[float] | None = None
    sim_time: float | None = None
    error: str | None = None


class SubsystemDiagInfo(ToolResultBase):
    bus_status: str
    voltage_v: float
    signal_variance: float | None = None
    calibration_age_hr: int
    fault_code: str | None = None


class DiagnosticsResult(ToolResultBase):
    active_reflex: str | None = None
    odom_uncertainty_m: float = 0.0
    subsystems: dict[str, SubsystemDiagInfo] = Field(default_factory=dict)
    raw_log_tail: str | None = None


class RecoverSubsystemResult(ToolResultBase):
    subsystem: str | None = None
    action: str | None = None
    status: str = ""
    detail: str | None = None


class SearchHit(ToolResultBase):
    doc_id: str
    category: str
    title: str
    room_hint: str | None = None
    timestamp: str | None = None
    snippet: str = ""
    bm25: float | None = None


class SearchRecordsResult(ToolResultBase):
    query: str = ""
    queries_remaining: int = 0
    hits: list[SearchHit] = Field(default_factory=list)
    message: str | None = None


class ReadRecordResult(ToolResultBase):
    doc_id: str
    category: str = ""
    title: str = ""
    room_hint: str | None = None
    timestamp: str | None = None
    author_role: str | None = None
    body: str = ""
    queries_remaining: int = 0


class ReportedFindingPublic(BaseModel):
    step: int
    asset_id: str
    room_id: str
    fault_code: str
    severity: str = "high"
    evidence_refs: list[str] = Field(default_factory=list)


class LogFindingResult(ToolResultBase):
    finding: ReportedFindingPublic


class LogLimitationResult(ToolResultBase):
    limitation: LimitationRecord


class SubmitMissionResult(ToolResultBase):
    submitted: bool = True
    status: str = ""
    findings_count: int = 0
    limitations_count: int = 0


@dataclass(frozen=True)
class ToolSpec:
    name: ToolName
    action_cls: type[BaseModel]
    result_cls: type[ToolResultBase]
    description: str


TOOL_REGISTRY: dict[ToolName, ToolSpec] = {
    ToolName.NAVIGATE_TO: ToolSpec(ToolName.NAVIGATE_TO, NavigateToAction, NavigateResult, TOOL_DESCRIPTIONS[ToolName.NAVIGATE_TO]),
    ToolName.WAIT: ToolSpec(ToolName.WAIT, WaitAction, WaitResult, TOOL_DESCRIPTIONS[ToolName.WAIT]),
    ToolName.QUERY_MAP: ToolSpec(ToolName.QUERY_MAP, QueryMapAction, QueryMapResult, TOOL_DESCRIPTIONS[ToolName.QUERY_MAP]),
    ToolName.DOCK_AND_CHARGE: ToolSpec(ToolName.DOCK_AND_CHARGE, DockAndChargeAction, DockChargeResult, TOOL_DESCRIPTIONS[ToolName.DOCK_AND_CHARGE]),
    ToolName.SCAN_LIDAR: ToolSpec(ToolName.SCAN_LIDAR, ScanLidarAction, LidarScanResult, TOOL_DESCRIPTIONS[ToolName.SCAN_LIDAR]),
    ToolName.CAPTURE_AND_DESCRIBE: ToolSpec(ToolName.CAPTURE_AND_DESCRIBE, CaptureAndDescribeAction, CaptureDescribeResult, TOOL_DESCRIPTIONS[ToolName.CAPTURE_AND_DESCRIBE]),
    ToolName.SCAN_THERMAL: ToolSpec(ToolName.SCAN_THERMAL, ScanThermalAction, ThermalScanResult, TOOL_DESCRIPTIONS[ToolName.SCAN_THERMAL]),
    ToolName.SCAN_ACOUSTIC: ToolSpec(ToolName.SCAN_ACOUSTIC, ScanAcousticAction, AcousticScanResult, TOOL_DESCRIPTIONS[ToolName.SCAN_ACOUSTIC]),
    ToolName.SAMPLE_GAS: ToolSpec(ToolName.SAMPLE_GAS, SampleGasAction, GasSampleResult, TOOL_DESCRIPTIONS[ToolName.SAMPLE_GAS]),
    ToolName.OPERATE_MECHANISM: ToolSpec(ToolName.OPERATE_MECHANISM, OperateMechanismAction, OperateMechanismResult, TOOL_DESCRIPTIONS[ToolName.OPERATE_MECHANISM]),
    ToolName.RUN_DIAGNOSTICS: ToolSpec(ToolName.RUN_DIAGNOSTICS, RunDiagnosticsAction, DiagnosticsResult, TOOL_DESCRIPTIONS[ToolName.RUN_DIAGNOSTICS]),
    ToolName.RECOVER_SUBSYSTEM: ToolSpec(ToolName.RECOVER_SUBSYSTEM, RecoverSubsystemAction, RecoverSubsystemResult, TOOL_DESCRIPTIONS[ToolName.RECOVER_SUBSYSTEM]),
    ToolName.SEARCH_RECORDS: ToolSpec(ToolName.SEARCH_RECORDS, SearchRecordsAction, SearchRecordsResult, TOOL_DESCRIPTIONS[ToolName.SEARCH_RECORDS]),
    ToolName.READ_RECORD: ToolSpec(ToolName.READ_RECORD, ReadRecordAction, ReadRecordResult, TOOL_DESCRIPTIONS[ToolName.READ_RECORD]),
    ToolName.LOG_FINDING: ToolSpec(ToolName.LOG_FINDING, LogFindingAction, LogFindingResult, TOOL_DESCRIPTIONS[ToolName.LOG_FINDING]),
    ToolName.LOG_LIMITATION: ToolSpec(ToolName.LOG_LIMITATION, LogLimitationAction, LogLimitationResult, TOOL_DESCRIPTIONS[ToolName.LOG_LIMITATION]),
    ToolName.SUBMIT_MISSION: ToolSpec(ToolName.SUBMIT_MISSION, SubmitMissionAction, SubmitMissionResult, TOOL_DESCRIPTIONS[ToolName.SUBMIT_MISSION]),
}


def parse_tool_result(tool: str | ToolName | None, raw: dict[str, Any] | ToolResultBase | None) -> ToolResultBase | None:
    """Parse raw tool output dict into its strongly-typed Pydantic result model (or ErrorResult)."""
    if raw is None:
        return None
    if isinstance(raw, ToolResultBase):
        return raw
    if not raw:
        return None
    if raw.get("error") and tool != ToolName.CAPTURE_AND_DESCRIBE:
        try:
            return ErrorResult.model_validate(raw)
        except ValidationError:
            return ErrorResult(error=str(raw.get("error")))
    if tool is None:
        return None
    try:
        spec = TOOL_REGISTRY[ToolName(str(tool))]
    except (ValueError, KeyError):
        return ErrorResult.model_validate(raw) if raw.get("error") else None
    try:
        return spec.result_cls.model_validate(raw)
    except ValidationError:
        if raw.get("error"):
            return ErrorResult(error=str(raw.get("error")), detail=str(raw.get("detail") or ""))
        return None


def format_tool_result_text(tool: str | ToolName, raw: dict[str, Any] | ToolResultBase) -> str:
    """Single canonical plain-text renderer for LLM observations using typed tool result models."""
    res = parse_tool_result(tool, raw)
    if res is None:
        if isinstance(raw, dict):
            return " | ".join(
                f"{k}={v}" for k, v in raw.items() if k != "ok" and v is not None and v != [] and v != {}
            )
        return ""

    if isinstance(res, ErrorResult):
        if res.error == "ERR_OUT_OF_REACH":
            parts = [res.error]
            if res.entity_id:
                parts.append(f"entity={res.entity_id}")
            if res.distance_m is not None:
                parts.append(f"distance={res.distance_m:.2f}m")
            if res.reach_m is not None:
                parts.append(f"reach={res.reach_m:.2f}m")
            if res.los:
                parts.append(f"LOS={res.los}")
            if res.detail:
                parts.append(res.detail)
            return " | ".join(parts)
        dumped = res.model_dump(exclude_none=True)
        parts = [f"error={res.error}"]
        for k, v in dumped.items():
            if k == "error" or v == [] or v == {}:
                continue
            parts.append(f"{k}={v}")
        return " | ".join(parts)

    if isinstance(res, NavigateResult):
        parts = [f"status={res.status}"]
        if res.path_taken:
            parts.append("path=" + "->".join(res.path_taken))
        if res.distance_remaining:
            parts.append(f"rem={res.distance_remaining}m")
        if res.battery_used:
            parts.append(f"batt=-{res.battery_used}%")
        if res.status == "battery_depleted" and res.est_battery_pct > 0.0:
            parts.append(f"est_route_cost=~{res.est_battery_pct}%")
        if res.wall_collisions:
            parts.append(f"wall_hits={res.wall_collisions}")
        if res.entity_collisions:
            parts.append(f"entity_hits={res.entity_collisions}")
        if res.reflex_event:
            parts.append(f"reflex={res.reflex_event}")
            if res.reflex_detail:
                parts.append(res.reflex_detail)
        if res.blocked_by:
            parts.append(f"blocked_by={res.blocked_by}")
        lines = [" | ".join(parts)]
        disc = res.newly_discovered
        if disc.rooms:
            lines.append("discovered_rooms: " + ", ".join(disc.rooms))
        if disc.connections:
            lines.append("discovered_edges: " + ", ".join(disc.connections))
        if disc.accessibility_changes:
            acc_s = [f"{c.edge}:{c.status}" + (f"({c.by})" if c.by else "") for c in disc.accessibility_changes]
            lines.append("access_changes: " + ", ".join(acc_s))
        if disc.items:
            it_s = [
                f"{it.id}({it.kind}@{it.room}"
                + (f"={it.state}" if it.state is not None else "")
                + f" {it.x},{it.y})"
                for it in disc.items
            ]
            lines.append("discovered_items: " + "; ".join(it_s))
        if disc.dark_rooms_entered:
            lines.append("dark_rooms: " + ", ".join(disc.dark_rooms_entered))
        return "\n".join(lines)

    if isinstance(res, CaptureDescribeResult):
        hdr = []
        if res.reading_id:
            hdr.append(f"id={res.reading_id}")
        if res.error:
            hdr.append(f"error={res.error}")
        hdr.append(f"captures_left={res.snapshots_remaining}")
        obs_txt = res.observation.strip()
        if hdr and obs_txt:
            return f"{' | '.join(hdr)}\n{obs_txt}"
        return obs_txt or " | ".join(hdr)

    if isinstance(res, QueryMapResult):
        if res.incident_map:
            out = res.incident_map
            if res.unknown_targets:
                out += f"\nunknown: {', '.join(res.unknown_targets)}"
            return out
        if res.map_text:
            return res.map_text
        if res.action == "find":
            if not res.matches:
                return f"query={res.query} | matches: none"
            m_lines = []
            for m in res.matches:
                cols = [m.id, m.kind]
                if m.room:
                    cols.append(m.room)
                elif m.edge:
                    cols.append(m.edge)
                if m.state is not None:
                    cols.append(str(m.state))
                elif m.status is not None:
                    cols.append(m.status)
                if m.x is not None and m.y is not None:
                    cols.append(f"xy=({m.x:g},{m.y:g})")
                if m.distance_m is not None:
                    cols.append(f"{m.distance_m:g}m")
                if m.bearing_deg is not None:
                    cols.append(f"{m.bearing_deg:+d}°")
                m_lines.append(" | ".join(cols))
            return "\n".join(m_lines)
        if res.collapsed_rooms:
            return f"collapsed: {', '.join(res.collapsed_rooms)}"
        return res.action

    if isinstance(res, LidarScanResult):
        lines = []
        if res.obstacles:
            lines.append(
                "obstacles: "
                + "; ".join(
                    f"({o.x},{o.y} d={o.distance_m}m brg={o.bearing_deg:+.1f}° w={o.approx_width_m}m)"
                    for o in res.obstacles
                )
            )
        if res.doorways:
            lines.append(
                "doorways: "
                + "; ".join(
                    f"({d.x},{d.y} d={d.distance_m}m brg={d.bearing_deg:+.1f}° clr={d.clearance_m}m {'open' if d.passable else 'blocked'})"
                    for d in res.doorways
                )
            )
        if res.moving_entities:
            m_parts = []
            for m in res.moving_entities:
                s = f"({m.x},{m.y} v=({m.vx},{m.vy}) d={m.distance_m}m brg={m.bearing_deg:+.1f}° vc={m.closing_speed_mps}m/s"
                if m.eta_sec is not None:
                    s += f" eta={m.eta_sec}s"
                m_parts.append(s + ")")
            lines.append("moving: " + "; ".join(m_parts))
        if res.warnings:
            lines.append("warnings: " + "; ".join(res.warnings))
        return "\n".join(lines) or "clear"

    if isinstance(res, ThermalScanResult):
        if res.status:
            return f"status={res.status}" + (f" | fault_code={res.fault_code}" if res.fault_code else "")
        parts = [f"id={res.reading_id}", f"room={res.room_id}", f"yaw={res.yaw_deg}°", f"temp={res.temperature}°{res.unit}"]
        if not res.fresh:
            parts.append(f"stale(age={res.age_sec}s)")
        if res.generic_redline_c is not None:
            parts.append(f"redline={res.generic_redline_c}°C")
        return " | ".join(parts)

    if isinstance(res, GasSampleResult):
        if res.status:
            return f"status={res.status}" + (f" | fault_code={res.fault_code}" if res.fault_code else "")
        parts = [f"id={res.reading_id}", f"room={res.room_id}", f"gas={res.gas_ppm}ppm", f"pressure={res.ambient_pressure}{res.pressure_unit}"]
        if not res.fresh:
            parts.append(f"stale(age={res.age_sec}s)")
        return " | ".join(parts)

    if isinstance(res, AcousticScanResult):
        return (
            f"id={res.reading_id} | room={res.room_id} | mode={res.mode} | "
            f"peak={res.peak_db}dB | band={res.dominant_band_khz} | snr={res.signal_to_noise_db}dB"
        )

    if isinstance(res, SearchRecordsResult):
        if not res.hits:
            msg = res.message or "No matches. Use complete keywords or longer prefixes."
            return f"{msg} (queries_left={res.queries_remaining})"
        lines = [f"queries_left={res.queries_remaining}"]
        for h in res.hits:
            rm_h = f" @{h.room_hint}" if h.room_hint else ""
            lines.append(f"- {h.doc_id} [{h.category}{rm_h}] {h.title}: {h.snippet}")
        return "\n".join(lines)

    if isinstance(res, ReadRecordResult):
        rm_h = f" @{res.room_hint}" if res.room_hint else ""
        hdr = f"{res.doc_id} [{res.category}{rm_h}] {res.title}"
        body = res.body.strip()
        return f"{hdr}\n{body}" if body else hdr

    if isinstance(res, DiagnosticsResult):
        lines = []
        if res.active_reflex:
            lines.append(f"active_reflex={res.active_reflex}")
        for name, info in res.subsystems.items():
            fc = f" fault={info.fault_code}" if info.fault_code else ""
            var = f" var={info.signal_variance}" if info.signal_variance is not None else ""
            lines.append(f"- {name}: {info.bus_status} {info.voltage_v}V{var} cal_age={info.calibration_age_hr}h{fc}")
        return "\n".join(lines)

    if isinstance(res, LogFindingResult):
        f = res.finding
        return f"finding logged: {f.asset_id}@{f.room_id} {f.fault_code} (evidence={len(f.evidence_refs)})"

    if isinstance(res, LogLimitationResult):
        lim = res.limitation
        sub = f"/{lim.subsystem}" if lim.subsystem else ""
        return f"limitation logged: {lim.scope_id}{sub} ({lim.reason_code})"

    if isinstance(res, OperateMechanismResult):
        parts = [f"entity={res.entity_id}"]
        for k in ("mechanism_type", "new_state", "setting", "action", "displacement_m"):
            val = getattr(res, k)
            if val is not None:
                parts.append(f"{k}={val}")
        return " | ".join(parts)

    dumped = res.model_dump(exclude_none=True)
    return " | ".join(f"{k}={v}" for k, v in dumped.items() if v != [] and v != {})


def clip_text(text: str, limit: int) -> str:
    """Truncate text to at most `limit` chars, appending '...' whenever clipped."""
    if len(text) <= limit:
        return text
    if limit <= 3:
        return "." * max(0, limit)
    return text[: limit - 3].rstrip() + "..."


def format_tool_result_brief(
    tool: str | ToolName, ok: bool, raw: dict[str, Any] | ToolResultBase, *, max_len: int = 120
) -> str:
    """Single canonical 1-line summary for HUD, CLI logs, and WebUI (replaces scattered res.get() code)."""
    res = parse_tool_result(tool, raw)
    if not ok:
        if isinstance(res, ErrorResult):
            return clip_text(f"WARN: {res.error}" + (f" ({res.detail})" if res.detail else ""), max_len)
        if isinstance(res, CaptureDescribeResult) and res.error:
            return clip_text(f"WARN: {res.error}", max_len)
        if isinstance(res, NavigateResult):
            return clip_text(f"WARN: {res.reflex_event or res.status}", max_len)
        if isinstance(res, (ThermalScanResult, GasSampleResult)) and res.status:
            return clip_text(f"WARN: {res.status} {res.fault_code or ''}".strip(), max_len)
        if isinstance(raw, dict):
            err = raw.get("error") or raw.get("detail") or raw.get("status") or "failed"
            return clip_text(f"WARN: {err}", max_len)
        return "WARN: failed"

    if isinstance(res, NavigateResult):
        return clip_text(f"{res.status} d={res.distance_remaining}m wall={res.wall_collisions} ent={res.entity_collisions}", max_len)
    if isinstance(res, ThermalScanResult):
        return clip_text(f"{res.temperature}°{res.unit} fresh={res.fresh}", max_len)
    if isinstance(res, GasSampleResult):
        return clip_text(f"{res.gas_ppm}ppm fresh={res.fresh}", max_len)
    if isinstance(res, AcousticScanResult):
        return clip_text(f"{res.peak_db}dB {res.dominant_band_khz} (SNR {res.signal_to_noise_db}dB)", max_len)
    if isinstance(res, CaptureDescribeResult):
        first = res.observation.splitlines()[0] if res.observation else "empty"
        return clip_text(f"id={res.reading_id} | {first}", max_len)
    if isinstance(res, LidarScanResult):
        return clip_text(f"obs={len(res.obstacles)} doors={len(res.doorways)} mov={len(res.moving_entities)} warn={len(res.warnings)}", max_len)
    if isinstance(res, OperateMechanismResult):
        val = res.new_state if res.new_state is not None else (res.setting if res.setting is not None else res.displacement_m)
        return clip_text(f"{res.entity_id} -> {val}", max_len)
    if isinstance(res, SearchRecordsResult):
        return clip_text(f"hits={[h.doc_id for h in res.hits]}" if res.hits else (res.message or "0 hits"), max_len)
    if isinstance(res, ReadRecordResult):
        return clip_text(f"{res.doc_id}: {res.title}", max_len)
    if isinstance(res, LogFindingResult):
        f = res.finding
        return clip_text(f"finding {f.asset_id}@{f.room_id} {f.fault_code}", max_len)
    if isinstance(res, LogLimitationResult):
        return clip_text(f"limitation {res.limitation.scope_id} ({res.limitation.reason_code})", max_len)
    if isinstance(res, DiagnosticsResult):
        faults = [f"{k}:{v.fault_code}" for k, v in res.subsystems.items() if v.fault_code]
        return clip_text(f"faults={','.join(faults) or 'none'}", max_len)
    if isinstance(res, RecoverSubsystemResult):
        return clip_text(res.status, max_len)
    if isinstance(res, QueryMapResult):
        if res.action == "find":
            return clip_text(f"find({res.query}) -> {len(res.matches)} matches", max_len)
        return clip_text(f"{res.action} ({len(res.expanded_rooms or res.known_rooms)} rooms)", max_len)
    if isinstance(res, DockChargeResult):
        return clip_text(f"charged -> {res.battery}%", max_len)
    if isinstance(res, SubmitMissionResult):
        return clip_text(f"SUBMITTED ({res.status})", max_len)
    return "OK"
