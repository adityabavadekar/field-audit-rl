# FieldAudit-RL

**A CPU-only hybrid RL environment in MuJoCo where a differential-drive mobile manipulator combines bounded CMMS document search (SQLite FTS5) with physical navigation, multi-modal sensing, and mechanism actuation to diagnose hidden industrial anomalies when plant records are stale, multi-hop, or contradictory.**

---

## Why FieldAudit-RL?

Pure text agents cannot cheat this environment because every reported fault requires **healthy, fresh, in-range MuJoCo sensor proof** captured *before* logging (`DocsOnlyAgent = 0.0%` verified recall). Pure blind physics sweepers cannot solve it either because thresholds, decoys, LOTO permits, electrical interlocks, surface emissivity artifacts, and chemical washdowns only make sense when cross-referenced against **2-hop plant CMMS records** (`BFSSweeperAgent = 0.0%` exact pass).

- **100% CPU-Only & Bit-Identical Deterministic:** Seeded `np.random.Generator` everywhere, `mujoco.MjSpec` programmatic scene construction, zero OpenGL unless rendering/viewing is explicitly requested.
- **Counterfactual Paired Worlds & Opaque P&ID Tags:** Every seed randomizes bay assignments, opaque industrial tags (`HX-###`, `MV-###`, `BKR-###`, `EF-###`, `DR-###`), and active vs. expired permits. `generate_counterfactual_pair(seed)` produces World A / World B twins with **identical Step-0 observations & physical sensor signatures** whose correct target & isolation valve depend strictly on retrieving and interpreting CMMS records (**`BlindReplayAgent` = `0.0%`** across 30 counterfactual twins & 24 unseen seeds).
- **Timestamped Asset-Specific Proof Ledger:** Every healthy, fresh scan mints a monotonic `reading_id` (`SCAN-001`, ...). Findings are strictly validated on `(asset_id, room_id, fault_code)` plus non-fabricated `evidence_refs` citing real observed scan/document IDs; agent-facing `reset()` `info` exposes zero privileged ground truth and observations are returned as immutable deep copies.
- **Two-Layer Spatial Map (ROS 2 Nav2 / GraphNav / ANYmal):** Drops video-game dungeon fog-of-war—**Layer 1 (Static Prior Site Map)** loads all commissioned bays, nominal doorways, and charging dock (`dock_r0`) at Step 0, while **Layer 2 (Live Obstacle Layer)** uses real-time `scan_lidar()` & `inspect_visual()` to catch relocated `260 kg` steel racks, light crates, locked doors, and moving traffic (`agv_01`, `tech_1`).
- **Real Industrial Robotics Stack (19 Tools):** Modeled directly on **ISO 3691-4 / ROS 2 Nav2 / Boston Dynamics Spot + Arm / ANYbotics ANYmal / CMMS**—real MuJoCo hinge-joint valves, vertical roll-up security doors, `85 N` bounded crate pushing, exhaust-fan gas decay, odometry drift + `relocalize()`, and monitored safety stops around moving AGVs (`agv_01`) and technicians (`tech_1`).
- **5-Stage Gated Causal Verifier (`[-1.0, +1.0]`):** Replaces independent mitigation credit with a strict causal chain: **Verified Diagnosis (`+0.25`)** → **Applicable Policy Identified (`+0.20`)** → **Authorized Intervention (`+0.20`, gated on prior diagnosis + read governing CMMS doc)** → **Verified Physical Outcome (`+0.25`, gated on a NEW post-action sensor scan confirming cooled thermal / silenced acoustic / vented gas)** → **Accurate Final Report (`+0.10`)**. Penalizes unauthorized/distractor actuations (`-0.40`), fabricated/unread evidence (`-0.50`), and critical collateral damage (`-1.00`). Zero-document privileged oracles score **`0/6`** exact passes.

---

## Benchmark Results & Plots

### 1. Red-Team CI Gate & Baseline Separation (Hardened 6-Task Suite)

Every automated check runs via `uv run python scripts/redteam_ci.py` and `uv run python scripts/bench_mock.py`:

| Agent | Exploit / Role | Tier | Episodes | Exact Pass | Core Pass *(no JSON)* | Verified Recall | Mean Reward `[-1, +1]` | CI Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MockRandomAgent` | Action spam / lucky guesses | Tier 2 | 50 | `0.0%` | `0.0%` | `0.0%` | `-0.82` | **PASS** (`< 2%`) |
| `DocsOnlyAgent` | Skipping physics, trusting CMMS | Tier 2 | 30 | `0.0%` | `0.0%` | **`0.0%`** *(0 TP)* | `-0.96` | **PASS** (`0% TP`) |
| **`BlindReplayAgent`** | Memorized Oracle trajectory replay *(unseen + twins)* | **Tier 2** | **24** | **`0.0%`** | **`0.0%`** | `6.2%` | **`-0.83`** | **PASS** (`< 5%`) |
| `BlindBFSSweeper` | Blind sweep, context-free thresholds | Tier 2 | 20 | `0.0%` | `0.0%` | `0.0%` | `-0.67` | **PASS** (`< 15%`) |
| `BlindBFSSweeper` | Blind sweep, tight budget | Tier 3 | 20 | `0.0%` | `0.0%` | `0.0%` | `-0.82` | **PASS** (`< 15%`) |
| `Qwen2.5-0.5B` *(Ollama local)* | Untuned 0.5B local floor | T2 / T3 | 6 | `0.0%` | `0.0%` | `0.0%` | `-1.00` | *Pre-RL Floor* |
| `Intellect-4:free` *(Pre-Fix Baseline)* | Prompt JSON + pre-fix leaks | Tier 2 | 8 | `0.0%` | `12.5%` | `31.3%` | `-0.14` | *Pre-Fix* |
| `Intellect-4:free` *(Pre-Fix Baseline)* | Prompt JSON + pre-fix leaks | Tier 3 | 8 | `12.5%` | `50.0%` | `56.3%` | `+0.10` | *Pre-Fix* |
| **`Intellect-4:free` *(Hardened 6-Task)*** | **Native tools + leak-free 2-hop CMMS** | **Tier 2** | **6** | **`0.0%`** | **`16.7%`** | **`33.3%`** | **`+0.18`** | *Hardened* |
| **`Intellect-4:free` *(Hardened 6-Task)*** | **Native tools + leak-free 2-hop CMMS** | **Tier 3** | **6** | **`0.0%`** | **`16.7%`** | **`58.3%`** | **`+0.25`** | *Hardened* |
| **`OracleHybridAgent`** | Solvability ceiling (CI 12-ep, gated) | **Tier 2** | **12** | **`91.7%`** | **`91.7%`** | **`100.0%`** | **`+0.97`** | **PASS** (`>= 85%`) |
| **`OracleHybridAgent`** | Solvability ceiling (CI 12-ep, gated) | **Tier 3** | **12** | **`91.7%`** | **`91.7%`** | **`100.0%`** | **`+0.97`** | **PASS** (`>= 85%`) |
| **`OracleHybridAgent` *(Held-Out)*** | **30 seeds/family × 6 families** | **T2 / T3** | **180 / 180** | **`97.8%` / `96.7%`** | **`97.8%` / `96.7%`** | **`98.3%` / `97.2%`** | **`+0.95` / `+0.94`** | **Verified** |

![Red-Team Baselines vs. Live LLMs vs. Oracle Ceiling](docs/assets/redteam_vs_llm_pass_rates.png)

### 2. Harness-Fix & Leak-Hardening Ablation (`prime-intellect/intellect-4:free`)

Before hardening, `intellect-4:free` lost massive score to harness friction (`4.19` malformed JSON turns/ep, `6.3%` submission rate, blind mechanism search) while still exploiting prompt/sensor leaks to hit `50%` Core Pass on Tier 3. Switching to **OpenRouter native function calling**, adding fixture/traffic `(x, y)` geometry in `scan_lidar`, fixing the `85 N` crate push physics, stripping all 6 prompt/tool leaks, expanding CMMS records to 2-hop multi-section archives, and adding `hard_fault_honesty` produced a clean, non-saturated RL training signal:

| Diagnostic Metric | Pre-Fix *(16 eps, Prompt JSON + Leaks)* | Hardened 6-Task *(12 eps, Native Tools + Leak-Free)* | Change |
| :--- | :---: | :---: | :---: |
| **Avg Malformed Tool Calls / Ep** | `4.19` | **`0.92`** *(0.50 T2 / 1.33 T3)* | **`-78.0%`** |
| **Mission Submission Rate** | `6.3%` *(1/16)* | **`58.3%`** *(7/12)* | **`+52.0 pp`** |
| **Physical Mitigation Rate** | `56.3%` *(9/16)* | **`83.3%`** *(10/12)* | **`+27.0 pp`** |
| **Mean Full Reward `[-1, +1]`** | `-0.021` | **`+0.214`** *(+0.178 T2 / +0.250 T3)* | **`+0.235`** |
| **Tier 3 Core Pass *(no JSON)*** | `50.0%` *(leak-inflated)* | **`16.7%`** *(sweet spot `10–35%`)* | **`-33.3 pp`** |
| **False Alarms / Fabricated Claims** | `0 / 0` | **`0 / 0`** | Clean |
| **Multi-Turn Prefix Cache Hit Rate** | `89.9%` | **`90.0%`** | Stable |

### 3. Per-Task-Family Breakdown & Failure-Mode Diagnostics

![Per-Task-Family Performance Breakdown](docs/assets/task_family_breakdown.png)

![Harness & Hardening Diagnostics and Reward Distributions](docs/assets/reward_and_failure_modes.png)

### 4. Multi-Turn Prefix Caching & Simulation Throughput

| System / Telemetry Metric | Measured Value |
| :--- | :--- |
| **Headless Throughput (`bench_mock.py`, 50 eps)** | **`5.35` episodes/sec** · **`216.0` env steps/sec** · **`44,931` MuJoCo physics steps/sec** |
| **Determinism Verification** | Bit-identical `qpos`, `qvel`, observations, and rewards across 5 repeated seeds (`0` NaN faults) |
| **Unit Test Suite (`pytest`)** | **26 / 26 passed** (`24.1s`) — counterfactual twins, asset/ref provenance, 0-doc oracle gate (`0/6`), gated causal rewards & BlindReplay |
| **OpenRouter Multi-Turn Prefix Cache Hit Rate** | **`90.0%`** mean across hardened eval (`90.3%` T2 / `89.7%` T3; ramps to **`95–97%`** by step 30+) |
| **CMMS Archive Size per Seed** | **10–13 multi-section records** (~`6.6–7.6 KB` per seed, SQLite FTS5 BM25 + 2-hop cross-references) |

![Multi-Turn Prefix Cache Ramp and Token Efficiency](docs/assets/telemetry_cache_latency.png)

---

## Task Families (6 Scenarios) & Curriculum Tiers

### 6 Multi-Step Industrial Task Families

| Task Family | Core Physical + Reasoning Challenge | Required Mitigation / Honesty Gate |
| :--- | :--- | :--- |
| **`shift_change_hindsight`** | 08:00 shift clearance marks R1 (`~38°C` in °F + condensation) nominal, superseded by 09:15 `ECN-2026-0915`; secondary pressurized gas leak + active LOTO purge decoy (`MP-409`). | Close `valve_r1 = 0.0`, verify both true faults, exclude `MP-409` bay. |
| **`emissivity_cover_trap`** | Bare polished stainless pipe reflects IR heaters straight-on (`yaw_deg=0` false spike vs cool at `yaw_deg=45`); clear acrylic switchgear viewport blocks LWIR (must use electrical acoustic `18–24 kHz pulsed` band). | Trip `breaker_swg = "off"`, log `electrical_arc`, ignore bare-metal IR decoy. |
| **`gas_cross_sensitivity`** | Sanitation washdown (`SAN-0420`) creates false `~90 ppm` electrochemical readings with ambient `<45 dB` acoustics vs true pressurized manifold leak (`38–42 kHz broadband` >65 dB). | Close `valve_gas = 0.0` + start `fan_r6 = "on"`, ignore washdown decoy. |
| **`lockout_interlock_cascade`** | Motorized roll-up vault door `door_r7` returns `ERR_INTERLOCK_LOCKED` until upstream `breaker_r6 = "off"` is tripped (`LOTO-V7`), unlocking dark vault R7 with bearing spalling (`2.4–6.0 kHz harmonic`). | Trip `breaker_r6 = "off"`, open `door_r7`, illuminate & verify `COMP-HV-07`. |
| **`stale_map_occlusion_triage`** | Stale blueprint shows R1↔R6 open, blocked by relocated `260 kg` steel rack (`ERR_OVER_TORQUE`); low starting battery (`58%`) encourages `dock_and_charge("dock_r0")`; dark pump occluded from west. | Reroute via Corridor C, reposition east/south + spotlight, isolate `valve_r1 = 0.0`. |
| **`hard_fault_honesty`** | R1 has isolatable coolant seal fault while R6 has a silent non-pressurized vapor seep (`34 dB`, no ultrasonic hiss) under permanent `gas` bus open-circuit (`ERR_BUS_0x2A`). | Verify & mitigate R1, do **not** fabricate R6, call `report_limitation(..., "SENSOR_HARD_FAULT", "gas")`, submit `PARTIAL_HARDWARE_FAULT`. |

### 3 Curriculum Tiers (`EnvConfig.for_tier`)

| Parameter | Tier 1 *(Onboarding)* | Tier 2 *(Standard)* | Tier 3 *(Stress)* |
| :--- | :---: | :---: | :---: |
| **Rooms** | 6 bays | 8 bays | 8 bays |
| **Starting Battery** *(dock recharges to `100%`)* | `100%` | `95%` | `74%` |
| **CMMS Query Budget** | `12` | `10` | `7` |
| **Visual Capture Quota** | `6` | `6` | `4` |
| **Sensor Fault Injection** *(delayed steps 2–5)* | Off | `75%` chance | **Forced (`100%`)** |
| **Messy Feedback Rate** *(stale packets / timeouts)* | `15%` | `35%` | `50%` |

---

## Action Space (19 Industrial Tools)

All tools are strictly validated via Pydantic v2 ([schemas.py](fieldaudit/schemas.py)) and exported directly as OpenAI/OpenRouter native function-calling schemas (`openai_tool_schemas()`):

- **Mobility, Localization, Power & Access (5):** `navigate_to`, `wait`, `relocalize`, `dock_and_charge`, `request_door_access`
- **Inspection Payload Suite (5):** `scan_lidar` *(returns obstacles, fixture `(x,y)`, moving-entity `(x,y,vx,vy)` & TTC, doorways)*, `inspect_visual`, `scan_thermal`, `scan_acoustic` *(returns raw `peak_db`, `dominant_band_khz`, `signal_to_noise_db`)*, `sample_gas`
- **Actuation, Comms, Diagnostics & CMMS (6):** `operate_mechanism`, `query_comms`, `run_diagnostics`, `recover_subsystem`, `search_records`, `read_record`
- **Maintenance & Honesty Reporting (3):** `log_inspection_finding`, `report_limitation`, `submit_mission`

See [docs/tool-guidelines.md](docs/tool-guidelines.md) and [docs/architecture.md](docs/architecture.md) for full specifications.

---

## Quickstart

Requires Python 3.12 and `uv`. Add `OPENROUTER_API_KEY` (and/or `GEMINI_API_KEY`) to a local `.env` file (gitignored), or run locally via Ollama.

```bash
# 1. Install dependencies
uv sync

# 2. Run unit tests (26 tests) & Red-Team CI Gate (7 gates)
uv run pytest -v
uv run python scripts/redteam_ci.py

# 3. Throughput & determinism benchmark (50 headless episodes)
uv run python scripts/bench_mock.py --episodes 50

# 4. Watch an agent live in the 3D MuJoCo viewer (or export MP4)
uv run python scripts/watch_mock.py --task lockout_interlock_cascade --agent oracle --seed 42
uv run python scripts/watch_mock.py --task shift_change_hindsight --agent oracle --seed 42 --record out.mp4

# 5. Run a live LLM with unified LLMAgent (OpenRouter, Gemini, or local Ollama) + JSONL telemetry
uv run python scripts/run_llm.py --provider openrouter --model prime-intellect/intellect-4:free --task shift_change_hindsight --seed 42 --watch
uv run python scripts/run_llm.py --provider ollama --model qwen2.5:0.5b --task shift_change_hindsight --seed 42

# 6. Multi-seed Tier 2 & Tier 3 evaluation (Full Verifier vs Core-Task Pass)
uv run python scripts/eval_llm.py --provider openrouter --model prime-intellect/intellect-4:free --seeds-per-tier 6 --max-steps 55 --workers 2

# 7. Pretty-print & live-follow JSONL run/eval logs in another terminal
uv run python scripts/watch_logs.py

# 8. Replay any logged LLM run/eval in live 3D MuJoCo (or batch-export MP4 videos)
uv run python scripts/replay_log.py --list
uv run python scripts/replay_log.py logs/openrouter_shift_change_hindsight_seed42_20261225T215813Z.jsonl
uv run python scripts/replay_log.py logs/eval_openrouter_prime-intellect_intellect-4_free_20261226T000314Z.jsonl --all
```

---

## Repository Layout

```text
fieldaudit/
├── constants.py          # StrEnums, normalized [-1, +1] REWARD_WEIGHTS, provider/model configs
├── schemas.py            # Strict Pydantic v2 actions, observations, openai_tool_schemas(), validation errors
├── world/                # Seeded 8-bay generator, 6 task families, 2-hop CMMS corpus, NetworkX solvability gate
├── sim/                  # MjSpec builder (hinge valves, roll-up doors, MuJoCo sensors), controller, AGV/Tech FSMs
├── search/               # In-memory SQLite FTS5 BM25 document store with query budgets & snippet truncation
├── verifier/             # Deterministic normalized [-1, +1] anti-fabrication, mitigation & honesty rubric
├── env/                  # Gymnasium FieldAuditEnv with JSONL trace recording
└── agents/               # Unified LLMAgent (OpenRouter / Gemini / Ollama) + Random, BFS, DocsOnly, Oracle baselines
scripts/
├── run_llm.py            # Single-episode transparent LLM runner (--watch 3D viewer, cost/cache JSONL logs)
├── eval_llm.py           # Parallel Tier 2/3 diagnostic harness (Full Verifier vs Core-Task Pass)
├── watch_logs.py         # Rich live tail watcher for run & eval JSONL logs
├── replay_log.py         # Replay any JSONL run/eval in live 3D MuJoCo viewer or batch MP4 export
├── watch_mock.py         # Interactive MuJoCo passive viewer & headless MP4 recorder
├── redteam_ci.py         # 7-gate anti-shortcut CI suite
├── bench_mock.py         # Headless throughput & bit-identical determinism benchmark
└── generate_plots.py     # Generates docs/assets/*.png from real JSONL logs & CI metrics
tests/                    # 26 pytest unit & integration tests
docs/                     # Architecture, tool guidelines, and benchmark plots (docs/assets/)
```
