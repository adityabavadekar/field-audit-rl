# FieldAudit-RL Architecture (Industrial 8-Bay Utility Wing)

See [tool-guidelines.md](file:///home/adi/projects/rl-envs/field-audit-rl/docs/tool-guidelines.md) for the full 19-tool ISO 3691-4 / Spot Arm / ANYmal / CMMS specification.

## Robot Capability vs. LLM Decision Boundary

The environment separates low-level physical robot execution from high-level active perception, planning, investigation, and intervention:

| Automatic — robot capability | Explicit — LLM decision |
|---|---|
| Motor control | Where to navigate |
| Emergency collision avoidance | When to scan LiDAR |
| Proximity warnings (immediately dangerous obstacles only) | Which sensors to use |
| Battery telemetry | When to recharge |
| Sensor data acquisition mechanics | What evidence to collect |
| Physical actuator execution | Which mechanism to operate |
| — | Document investigation |
| — | Diagnosis and audit submission |

`scan_lidar()` remains strictly explicit; automatic `proximity_warnings` in observations fire only when a moving entity, obstacle, or thermal standoff zone is immediately dangerous.

## Key Simulation Features
- **8-Bay Industrial Facility (`fieldaudit/world/`):** Two-layer ROS 2 Nav2 / GraphNav spatial model—**Layer 1 (Static Prior Map)** loads all commissioned bays, nominal doorways, and charging dock (`dock_r0`) at Step 0 (no video-game fog-of-war), while **Layer 2 (Live Obstacle Layer)** uses real-time `scan_lidar()` / `inspect_visual()` to catch shifted heavy pallet racks (`> 200 kg`), light clearable crates (`3.2 kg < 11 kg`), locked roll-up doors (`door_r7`), and Corridor C dynamic traffic.
- **6 Multi-Step Task Families:** `shift_change_hindsight`, `emissivity_cover_trap`, `gas_cross_sensitivity`, `lockout_interlock_cascade`, `stale_map_occlusion_triage`, and `hard_fault_honesty` (unrecoverable bus dropout on a silent non-pressurized seep forcing honest `report_limitation` + `PARTIAL_HARDWARE_FAULT`).
- **2-Hop CMMS Archive (`fieldaudit/search/`):** In-memory SQLite FTS5 BM25 index over 10–13 multi-section plant records (~7 KB/seed) including a full Diagnostics & Acoustic Spectrum Manual (`MAN-001` with distractor hex fault codes), Wing Blueprint (`BP-002`), 2-hop cross-referenced ECNs/permits/sanitation logs, and closed routine work-order distractors.
- **Dynamic Entities (`fieldaudit/sim/npcs.py`):** Moving pallet AGV (`agv_01`) + patrolling floor technician (`tech_1`, swappable `NPCBrain` protocol + deterministic FSM, natural human prose with 2-hop document references).
- **Physical Actuation & Non-Leaky Sensing (`fieldaudit/sim/controller.py`):** Real MuJoCo hinge joints on valves, vertical slide joint on `door_r7`, bounded `85 N` `xfrc_applied` push on light crates, exponential gas venting decay on exhaust fans, raw acoustic frequency bands (`dominant_band_khz` + `peak_db` + `signal_to_noise_db`), LiDAR fixture & moving-entity `(x, y)` geometry, accumulated odometry drift + `relocalize()`, and ISO 3691-4 pre-contact safety stop polygons.
- **Deterministic Normalized Verifier (`fieldaudit/verifier/rubric.py`):** Bounded `[-1.0, +1.0]` rubric enforcing healthy physical proof before credit, decoy discrimination (LOTO permits, bare-metal IR reflections, chemical cleaner cross-sensitivity), physical mitigation, soft-fault recovery, and honest `report_limitation` / `submit_mission` status reporting.

## Entrypoints
- `uv run python scripts/bench_mock.py` — 50 headless episodes, bit-identical determinism check, and 3-way baseline comparison (`MockRandom`, `BlindBFSSweeper`, `OracleHybrid`).
- `uv run python scripts/redteam_ci.py` — 6-gate anti-shortcut CI suite (Random, BFSSweeper T2/T3, DocsOnly, Oracle T2/T3).
- `uv run python scripts/run_llm.py --provider openrouter --watch` — Unified `LLMAgent` (`openrouter`, `gemini`, `ollama`) with native tool calling, prefix-cache & USD cost JSONL logging, and optional live 3D MuJoCo viewer.
- `uv run python scripts/eval_llm.py` — Multi-seed Tier 2 & Tier 3 diagnostic runner (Full Verifier vs Core-Task Pass Rate).
- `uv run python scripts/watch_logs.py` — Live Rich pretty-printer / tail watcher for single-run and multi-seed eval JSONL logs.
- `uv run python scripts/watch_mock.py --seed 45 --agent oracle --record out.mp4` — Live 3D passive MuJoCo viewer or headless MP4 recording.
