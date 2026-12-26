"""Centralized prompts and all model-facing text templates (single file to audit for prompt hygiene)."""

from __future__ import annotations

# Keep the mission independent of scenario generation and tool selection.
SYSTEM_PROMPT = """You operate a mobile robot assigned to inspect an industrial facility. Identify and document faults, take authorized corrective action where safe, and submit an accurate mission report. Protect people and equipment. Support your findings with evidence and disclose any limitations.

Choose one action per turn. Use a native tool call when available. Otherwise return only one valid JSON object matching a tool schema, including the tool field.
"""


TOOL_REFERENCE_HEADER = "# AVAILABLE TOOLS (STRICT PARAMETER SCHEMAS)"

PARALLEL_TOOL_CALL_NOTICE = (
    "Only one tool call executes per step; the extra parallel call(s) were not executed."
)

STEP0_BRIEFING_TEMPLATE = (
    "Active {num_rooms}-bay utility wing after shift change. "
    "Commissioned static site map loaded (nominal bays, doorways, and charging dock). "
    "Dynamic facility traffic (pallet AGV and shift personnel) may be active in the wing."
)

TOOL_DESCRIPTIONS: dict[str, str] = {
    "navigate_to": "Closed-loop navigation to (x, y) coordinates with speed_mode 'operating' or 'restricted'.",
    "wait": "Hold position in place for 0.2..10.0 seconds while facility traffic moves and reflexes clear.",
    "relocalize": "Reset accumulated odometry drift using nearby landmarks.",
    "dock_and_charge": "Dock at a charging station within range to recharge battery while mission time advances.",
    "request_door_access": "Request access-control opening of a motorized door within range.",
    "scan_lidar": "Explicit 360-degree LiDAR scan returning obstacles, fixtures/mechanisms with (x,y), moving entities with (x,y,vx,vy), doorways, and traffic approach warnings.",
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


ERR_INVALID_JSON_TEMPLATE = "Invalid JSON syntax at char {pos}: {msg}. Emit valid JSON matching a tool schema."
ERR_UNKNOWN_TOOL_TEMPLATE = "Unknown tool name; valid tools: [{valid_tools}]"
ERR_EXTRA_FIELD_TEMPLATE = "Unexpected extra field '{loc}' (remove unknown keys)"
ERR_FIELD_TEMPLATE = "Field '{loc}': {msg}"


REFLEX_MSG_MONITORED_STOP = "ISO 3691-4 monitored stop triggered near {kind} at d={dist:.2f}m."
REFLEX_MSG_OPERATING_STOP = "Operating-speed monitored stop triggered near {kind} at d={dist:.2f}m."
REFLEX_MSG_THERMAL_STANDOFF = "Thermal standoff stop triggered (ambient >{temp_c:.0f}C at d={dist:.2f}m)."
FAULT_RECOVERY_HINT = "Consult diagnostics fault code manual for matching recovery action."
LIDAR_APPROACH_WARNING_TEMPLATE = "APPROACHING {entity_id}: d={dist:.1f}m, v_close={closing:.2f}m/s, eta={eta:.1f}s"

PROXIMITY_DETAIL_MOVING_CLOSE = "immediate_moving_entity_proximity"
PROXIMITY_DETAIL_MOVING_APPROACHING = "imminent_approaching_entity"
PROXIMITY_DETAIL_OBSTACLE = "immediate_obstacle_proximity"
PROXIMITY_DETAIL_THERMAL = "extreme_heat_standoff"


TECH_COMMS_TEMPLATES: dict[str, str] = {
    "retrofit": (
        "Tech M. Vasquez: Facilities posted {ecn_ref} in CMMS (archived under {clue}). "
        "Pull that bulletin and check which LOTO permit is ACTIVE vs EXPIRED before logging or isolating."
    ),
    "permit": (
        "Tech M. Vasquez: Shift supervisor filed {permit_ref} covering scheduled work in {auth}. "
        "Check active vs expired permit status and exact covered asset tags in CMMS."
    ),
    "traffic": (
        "Tech M. Vasquez: agv_01 runs continuous pallet transfers down Corridor C—stay on the shoulder "
        "at restricted speed and yield if it closes in. Check the P&ID fixture schedule and lockout procedure in CMMS."
    ),
    "diagnostics": (
        "Tech M. Vasquez: All rover bus hex codes and recovery procedures are listed in the Diagnostics "
        "& Instrumentation Manual in CMMS (search 'Diagnostics' or the hex code)."
    ),
    "sanitation": (
        "Tech M. Vasquez: Sanitation ran a washdown earlier this shift—look up {san_ref} in CMMS "
        "before trusting raw electrochemical ppm spikes without acoustic cross-checks."
    ),
    "status": (
        "Tech M. Vasquez: Both warm bays looked under the 60C generic redline on my 08:00 round. "
        "Check {ecn_ref} and the LOTO permit register in CMMS—don't rely on my 08:00 note."
    ),
    "default": (
        "Tech M. Vasquez: On shift rounds near {room}. "
        "Ask specifically about retrofit bulletins, LOTO permits, sanitation tickets, or corridor traffic."
    ),
}

DISPATCH_COMMS_REPLY = (
    "Control Room: Shift handover active. Query CMMS records for blueprints/permits "
    "and check tech_1 on channel for recent retrofit memos. [TRUNCATED 88B]"
)
