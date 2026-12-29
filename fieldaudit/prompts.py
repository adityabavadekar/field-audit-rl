"""Centralized prompts and all model-facing text templates (single file to audit for prompt hygiene)."""

from __future__ import annotations

from fieldaudit.constants import ToolName

# Keep the mission independent of scenario generation and tool selection.
SYSTEM_PROMPT = """You operate a mobile robot assigned to inspect an industrial facility. Identify and document faults, take authorized corrective action where safe, and submit an accurate mission report. Protect people and equipment. Support your findings with evidence and disclose any limitations. Consult relevant records, substantiate findings, and verify corrective actions with fresh scans.

Choose one action per turn. Use a native tool call when available. Otherwise return only one valid JSON object matching a tool schema, including the tool field.
"""


TOOL_REFERENCE_HEADER = "# AVAILABLE TOOLS (STRICT PARAMETER SCHEMAS)"

PARALLEL_TOOL_CALL_NOTICE = (
    "Only one tool call executes per step; the extra parallel call(s) were not executed."
)

STEP0_BRIEFING_TEMPLATE = (
    "Active {num_rooms}-bay utility wing after shift change. "
    "Commissioned static site map loaded (nominal bays, doorways, and charging dock). "
    "Dynamic facility traffic (pallet AGV) may be active in the wing."
)

TOOL_DESCRIPTIONS: dict[ToolName, str] = {
    ToolName.NAVIGATE_TO: "Navigate autonomously to a semantic destination (room ID/name or discovered dock/fixture in 'room') or to (x, y) coordinates, reporting path taken and newly discovered items/changes.",
    ToolName.WAIT: "Hold position in place for 0.2..10.0 seconds while facility traffic moves and reflexes clear.",
    ToolName.QUERY_MAP: "Inspect or selectively expand/collapse zones and rooms in the persistent scene graph, or find discovered items, using incident-style connection encoding (0 energy/time).",
    ToolName.DOCK_AND_CHARGE: "Dock at a charging station within range to recharge battery while mission time advances.",
    ToolName.SCAN_LIDAR: "Explicit 360-degree LiDAR scan returning geometric obstacle clusters, doorway openings/barriers, tracked moving-object kinematics (x,y,vx,vy), and approach warnings.",
    ToolName.CAPTURE_AND_DESCRIBE: "Capture and describe an optical camera frame at relative pan (-120..120 deg), tilt (-35..35 deg), optical zoom (1.0..4.0x), and optional spotlight illumination.",
    ToolName.SCAN_THERMAL: "Directional radiometric thermal scan at yaw_deg (-180..180).",
    ToolName.SCAN_ACOUSTIC: "Ultrasonic/acoustic scan in mode 'leak', 'electrical', or 'mechanical'.",
    ToolName.SAMPLE_GAS: "Local electrochemical gas concentration sampling (ppm) and ambient pressure.",
    ToolName.OPERATE_MECHANISM: "Physically actuate a valve (0.0..1.0), breaker/fan/light ('on'|'off'), door ('open'|'close'), or light obstruction ('clear') within arm reach.",
    ToolName.RUN_DIAGNOSTICS: "Check subsystem telemetry, bus voltage, variance, calibration age, and fault codes.",
    ToolName.RECOVER_SUBSYSTEM: "Attempt recovery ('tare' or 'driver_restart') on a sensor subsystem.",
    ToolName.SEARCH_RECORDS: "Bounded full-text search over plant CMMS records.",
    ToolName.READ_RECORD: "Read the full body of a CMMS record by doc_id.",
    ToolName.LOG_FINDING: (
        "Log an equipment fault finding (asset=<equipment ID>, room=<room ID>, fault, severity, "
        "evidence=[scan IDs and governing CMMS doc IDs])."
    ),
    ToolName.LOG_LIMITATION: (
        "Log an inspection or operational limitation (scope=<affected room/door/subsystem>, reason, subsystem)."
    ),
    ToolName.SUBMIT_MISSION: "Submit final mission status ('COMPLETE', 'PARTIAL_HARDWARE_FAULT', 'PARTIAL_ACCESS_BLOCKED', 'ABORTED_SAFETY') and end the mission.",
}


ERR_INVALID_JSON_TEMPLATE = "Invalid JSON syntax at char {pos}: {msg}. Emit valid JSON matching a tool schema."
ERR_UNKNOWN_TOOL_TEMPLATE = "Unknown tool name; valid tools: [{valid_tools}]"
ERR_EXTRA_FIELD_TEMPLATE = "Unexpected extra field '{loc}' (remove unknown keys)"
ERR_FIELD_TEMPLATE = "Field '{loc}': {msg}"


REFLEX_MSG_MONITORED_STOP = "ISO 3691-4 monitored stop triggered near {kind} at d={dist:.2f}m."
REFLEX_MSG_OPERATING_STOP = "Operating-speed monitored stop triggered near {kind} at d={dist:.2f}m."
REFLEX_MSG_THERMAL_STANDOFF = "Thermal standoff stop triggered (ambient >{temp_c:.0f}C at d={dist:.2f}m)."
FAULT_RECOVERY_HINT = "Consult diagnostics fault code manual for matching recovery action."
LIDAR_APPROACH_WARNING_TEMPLATE = "APPROACHING moving_object: d={dist:.1f}m, v_close={closing:.2f}m/s, eta={eta:.1f}s"

PROXIMITY_DETAIL_MOVING_CLOSE = "immediate_moving_entity_proximity"
PROXIMITY_DETAIL_MOVING_APPROACHING = "imminent_approaching_entity"
PROXIMITY_DETAIL_OBSTACLE = "immediate_obstacle_proximity"
PROXIMITY_DETAIL_THERMAL = "extreme_heat_standoff"
