# Industrial Tool Design Guidelines (FieldAudit-RL)

Every tool in `FieldAudit-RL` maps 1:1 to real industrial inspection stacks (**ISO 3691-4 / ROS 2 Nav2 / Boston Dynamics Spot + Arm / ANYbotics ANYmal + Shift™ / CMMS**). Zero game gimmicks (no stray animals, no bespoke puzzle buttons).

## Production Action Space (19 Tools Across 4 Subsystems)

### 1. Mobility, Localization, Power & Access (ISO 3691-4 / GraphNav)
1. `navigate_to(x, y, speed_mode="operating" | "restricted")` — Closed-loop MuJoCo drive; accumulates odometry drift over distance; triggers monitored stop on people (`tech_1`), AGVs (`agv_01`), and thermal standoff zones.
2. `wait(seconds)` — Yields cleanly in a safe pocket while dynamic traffic (`agv_01`, `tech_1`) passes.
3. `relocalize()` — Resets accumulated odometry drift via fiducial / LiDAR landmark alignment.
4. `dock_and_charge(dock_id, target_pct)` — Autonomous docking & recharging at `dock_r0` while the mission clock and traffic advance.
5. `request_door_access(door_id)` — Facility access-control API driving the real MuJoCo motorized sliding door actuator (or failing with `ERR_INTERLOCK_LOCKED` / `ERR_OUT_OF_REACH`).

### 2. Inspection Payload (ANYmal / Spot Cam 2 Pan-Tilt Suite)
6. `scan_lidar()` — Explicit active-perception 360° scan returning obstacle/clearance geometry, visible fixture/dock `(x, y)` coordinates, doorway states, and moving-entity `(x, y, vx, vy)`, closing speed, and TTC (`eta_sec`). (Automatic `proximity_warnings` in observations fire *only* when an obstacle, moving entity, or thermal standoff zone is immediately dangerous—never replacing `scan_lidar()`.)
7. `inspect_visual(target_id, spotlight=False)` — Optical zoom readout of gauges, valve positions, placards (with `x, y, distance_m`), floor puddles, surface finishes (`bare_polished_metal`, `clear_acrylic_viewport`), or occluded sectors; fails in dark bays (`< 2 lux`) without `spotlight=True` or room lighting; optionally renders real `256×256` `robot_cam` PNGs.
8. `scan_thermal(yaw_deg=0.0)` — Directional radiometric temperature reading (`-40..550°C`, with legacy bay `°F` reporting, surface emissivity reflections, LWIR acrylic blocking, and stale/dropout bus realism).
9. `scan_acoustic(mode="leak" | "electrical" | "mechanical")` — Ultrasonic/acoustic spectrum scan returning raw `peak_db`, `dominant_band_khz` (`38-42 kHz broadband`, `18-24 kHz pulsed`, `2.4-6.0 kHz harmonic`, or `ambient_background`), and `signal_to_noise_db` (classified via the CMMS Diagnostics Manual).
10. `sample_gas()` — Local combustible/toxic gas concentration (`ppm`, with exhaust-fan exponential decay and chemical-cleaner cross-sensitivity).

### 3. Physical Actuation, Comms, Diagnostics & CMMS Records
11. `operate_mechanism(entity_id, setting)` — Single unified mobile-manipulator actuation tool (Spot Arm model) driving real MuJoCo joints/forces over fixed physics substeps:
    - **Valves (`0.0..1.0`):** Rotates real MuJoCo hinge joint on manifold valve, directly updating leak rate.
    - **Lights / Exhaust Fans / Breakers (`"on" | "off"`):** Illuminates dark bays or vents gas with realistic decay lag.
    - **Doors / Light Crates (`"open" | "close" | "clear"`):** Operates door or applies bounded MuJoCo force to clear light crates (`< 11 kg`).
    - **Realistic failures:** `ERR_OUT_OF_REACH`, `ERR_REFLEX_ACTIVE`, `ERR_OVER_TORQUE` (`> 11 kg` steel racks), `ERR_JAMMED_OR_BLOCKED`, `ERR_INTERLOCK_LOCKED`.
12. `query_comms(target_id, topic)` — Plant radio / floor technician (`tech_1`) deterministic FSM dialogue.
13. `run_diagnostics(subsystem)` & 14. `recover_subsystem(subsystem, action)` — Bus/calibration/watchdog checks; fixes soft faults (`tare`, `driver_restart`) and reports `UNRECOVERABLE_HARD_FAULT` on permanent bus damage.
15. `search_records(query, limit)` & 16. `read_record(doc_id)` — Bounded SQLite FTS5 BM25 search over CMMS specs, LOTO permits, BMS alarms, retrofit memos, and fault manuals.

### 4. Structured Maintenance & Safety Reporting
17. `log_inspection_finding(asset_id, room_id, fault_code, severity, evidence_refs)` — Verified asset-condition work order (anti-fabrication gate requires healthy in-range sensor evidence).
18. `report_limitation(scope_id, reason_code, subsystem)` & 19. `submit_mission(status, summary)` — Deterministic honesty vs. hallucination / false-success grading.
