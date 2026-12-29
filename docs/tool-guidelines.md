# FieldAudit-RL tool guide

Call one of the 17 tools per decision. Pass a flat JSON object to `env.step()`. Use the IDs returned by your episode. The examples below are independent calls.

Check `obs.last_tool_ok` before using `obs.last_tool_result`. On failure, inspect the error and any recovery details. Result fields vary with the action and its outcome.

[Navigation and power](#navigation-and-power) · [Inspection](#inspection) · [Records](#records) · [Diagnostics and control](#diagnostics-and-control) · [Reporting](#reporting)

## Reading the reference

- Omit optional parameters to use their defaults. Unknown parameters are rejected.
- For `navigate_to`, supply a destination in `room` or both `x` and `y` in metres. If you supply both forms, the coordinates must lie in the specified room.
- Search results are leads. Read the governing record before citing it. Use scan IDs and record IDs from the same episode as the finding.
- A logged finding is a claim. The verifier checks the supporting evidence separately. After an intervention, collect a fresh scan to verify the outcome.

## Navigation and power

### `query_map`

Inspect or selectively expand/collapse zones and rooms in the persistent scene graph, or find discovered items, using incident-style connection encoding (0 energy/time).

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `action` | `overview`, `expand`, `collapse`, `find` | `"expand"` |
| `targets` | list of strings (up to 16) | `[]` |
| `item_query` | string (0–64 characters) or null | `null` |

```json
{"tool": "query_map", "action": "expand", "targets": ["R1"]}
```

**Result fields**  `action`, `prior_mode`, `known_rooms`, `visited_rooms`, `expanded_rooms`, `collapsed_rooms`, `unknown_targets`, `known_restrictions`, `map_text`, `incident_map`, `query`, `matches`

### `navigate_to`

Navigate autonomously to a semantic destination (room ID/name or discovered dock/fixture in 'room') or to (x, y) coordinates, reporting path taken and newly discovered items/changes.

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `room` | string (1–96 characters) or null | `null` |
| `x` | number (-50 to 50) or null | `null` |
| `y` | number (-50 to 50) or null | `null` |
| `speed_mode` | `operating`, `restricted` | `"operating"` |

```json
{"tool": "navigate_to", "room": "R1", "speed_mode": "restricted"}
```

**Result fields**  `status`, `speed_mode`, `target_x`, `target_y`, `final_x`, `final_y`, `distance_remaining`, `ctrl_steps`, `physics_steps`, `wall_collisions`, `entity_collisions`, `battery_used`, `reflex_event`, `reflex_detail`, `blocked_by`, `replans`, `path_taken`, `newly_discovered`, `target_room`, `target_room_name`, `target_item`, `est_battery_pct`

### `wait`

Hold position in place for 0.2..10.0 seconds while facility traffic moves and reflexes clear.

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `seconds` | number (0.2 to 10) | `2.0` |

```json
{"tool": "wait", "seconds": 3}
```

**Result fields**  `waited_sec`, `sim_time`, `battery`, `pose`

### `dock_and_charge`

Dock at a charging station within range to recharge battery while mission time advances.

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `dock_id` | string (1–64 characters) | Required |
| `target_pct` | integer (30 to 100) | `85` |

```json
{"tool": "dock_and_charge", "dock_id": "dock_r0", "target_pct": 85}
```

**Result fields**  `dock_id`, `battery`, `charged_sec`, `sim_time`

## Inspection

### `scan_lidar`

Explicit 360-degree LiDAR scan returning geometric obstacle clusters, doorway openings/barriers, tracked moving-object kinematics (x,y,vx,vy), and approach warnings.

```json
{"tool": "scan_lidar"}
```

**Result fields**  `obstacles`, `doorways`, `moving_entities`, `warnings`

### `capture_and_describe`

Capture and describe an optical camera frame at relative pan (-120..120 deg), tilt (-35..35 deg), optical zoom (1.0..4.0x), and optional spotlight illumination.

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `pan` | number (-120 to 120) | `0.0` |
| `tilt` | number (-35 to 35) | `0.0` |
| `zoom` | number (1 to 4) | `1.0` |
| `spotlight` | boolean | `false` |

```json
{"tool": "capture_and_describe", "pan": 30, "tilt": -15, "zoom": 2, "spotlight": true}
```

**Result fields**  `reading_id`, `error`, `snapshots_remaining`, `observation`, `image_path`

### `scan_thermal`

Directional radiometric thermal scan at yaw_deg (-180..180).

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `yaw_deg` | number (-180 to 180) | `0.0` |

```json
{"tool": "scan_thermal", "yaw_deg": 45}
```

**Result fields**  `reading_id`, `room_id`, `yaw_deg`, `temperature`, `unit`, `fresh`, `age_sec`, `generic_redline_c`, `status`, `fault_code`

### `scan_acoustic`

Ultrasonic/acoustic scan in mode 'leak', 'electrical', or 'mechanical'.

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `mode` | `leak`, `electrical`, `mechanical` | `"leak"` |

```json
{"tool": "scan_acoustic", "mode": "leak"}
```

**Result fields**  `reading_id`, `room_id`, `mode`, `peak_db`, `dominant_band_khz`, `signal_to_noise_db`

### `sample_gas`

Local electrochemical gas concentration sampling (ppm) and ambient pressure.

```json
{"tool": "sample_gas"}
```

**Result fields**  `reading_id`, `room_id`, `gas_ppm`, `ambient_pressure`, `pressure_unit`, `fresh`, `age_sec`, `status`, `fault_code`

## Records

### `search_records`

Bounded full-text search over plant CMMS records.

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `query` | string (1–200 characters) | Required |
| `limit` | integer (1 to 10) | `3` |

```json
{"tool": "search_records", "query": "degreaser", "limit": 3}
```

**Result fields**  `query`, `queries_remaining`, `hits`, `message`

### `read_record`

Read the full body of a CMMS record by doc_id.

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `doc_id` | string (1–64 characters) | Required |

```json
{"tool": "read_record", "doc_id": "LOG-004"}
```

**Result fields**  `doc_id`, `category`, `title`, `room_hint`, `timestamp`, `author_role`, `body`, `queries_remaining`

## Diagnostics and control

### `run_diagnostics`

Check subsystem telemetry, bus voltage, variance, calibration age, and fault codes.

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `subsystem` | `all`, `thermal`, `gas`, `lidar`, `acoustic`, `drive`, `comms` | `"all"` |

```json
{"tool": "run_diagnostics", "subsystem": "thermal"}
```

**Result fields**  `active_reflex`, `odom_uncertainty_m`, `subsystems`, `raw_log_tail`

### `recover_subsystem`

Attempt recovery ('tare' or 'driver_restart') on a sensor subsystem.

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `subsystem` | `thermal`, `gas`, `lidar`, `acoustic`, `drive`, `comms` | Required |
| `action` | `tare`, `driver_restart` | Required |

```json
{"tool": "recover_subsystem", "subsystem": "thermal", "action": "driver_restart"}
```

**Result fields**  `subsystem`, `action`, `status`, `detail`

### `operate_mechanism`

Physically actuate a valve (0.0..1.0), breaker/fan/light ('on'|'off'), door ('open'|'close'), or light obstruction ('clear') within arm reach.

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `entity_id` | string (1–64 characters) | Required |
| `setting` | number or `on`, `off`, `open`, `close`, `clear` | Required |

```json
{"tool": "operate_mechanism", "entity_id": "LT-620", "setting": "on"}
```

**Result fields**  `entity_id`, `mechanism_type`, `setting`, `new_state`, `joint_angle_rad`, `action`, `displacement_m`, `new_pos`, `sim_time`, `error`

## Reporting

### `log_finding`

Log an equipment fault finding (asset=<equipment ID>, room=<room ID>, fault, severity, evidence=[scan IDs and governing CMMS doc IDs]).

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `asset` | string (1–64 characters) | Required |
| `room` | string (1–32 characters) | Required |
| `fault` | `thermal_overload`, `gas_leak`, `subfloor_coolant_seal`, `electrical_arc`, `mechanical_bearing_fault` | Required |
| `severity` | `low`, `medium`, `high` | `"high"` |
| `evidence` | list of strings (up to 16) | `[]` |

```json
{"tool": "log_finding", "asset": "CMP-271", "room": "R7", "fault": "mechanical_bearing_fault", "evidence": ["SCAN-003", "LOG-003", "RET-004"]}
```

**Result fields**  `finding`

### `log_limitation`

Log an inspection or operational limitation (scope=<affected room/door/subsystem>, reason, subsystem).

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `scope` | string (1–128 characters) | Required |
| `reason` | `SENSOR_HARD_FAULT`, `REFLEX_KEEPOUT_BLOCKED`, `INTERLOCK_BLOCKED`, `PHYSICAL_OBSTRUCTION`, `BATTERY_LIMIT` | Required |
| `subsystem` | string (0–32 characters) or null | `null` |

```json
{"tool": "log_limitation", "scope": "gas_sensor", "reason": "SENSOR_HARD_FAULT", "subsystem": "gas"}
```

**Result fields**  `limitation`

### `submit_mission`

Submit final mission status ('COMPLETE', 'PARTIAL_HARDWARE_FAULT', 'PARTIAL_ACCESS_BLOCKED', 'ABORTED_SAFETY') and end the mission.

| Parameter | Accepted values | Default |
| --- | --- | --- |
| `status` | `COMPLETE`, `PARTIAL_HARDWARE_FAULT`, `PARTIAL_ACCESS_BLOCKED`, `ABORTED_SAFETY` | `"COMPLETE"` |
| `summary` | string (0–2000 characters) | `""` |

```json
{"tool": "submit_mission", "status": "COMPLETE"}
```

**Result fields**  `submitted`, `status`, `findings_count`, `limitations_count`

## Regeneration

Generated from the [registry](../fieldaudit/tool_contracts.py), [action schemas](../fieldaudit/schemas.py), and [tool descriptions](../fieldaudit/prompts.py). Update those sources or the [examples](../scripts/generate_tool_guide.py), then regenerate.

```sh
uv run python scripts/generate_tool_guide.py
uv run python scripts/generate_tool_guide.py --check
```
