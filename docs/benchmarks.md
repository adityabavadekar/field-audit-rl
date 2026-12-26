# Historical benchmark results

These tables and plots record earlier runs of FieldAudit-RL. The original revision and complete run configurations were not recorded here. Treat the numbers as historical observations, not acceptance thresholds for the current environment. The oracle has privileged access to world state.

See the [evaluation instructions](../README.md#evaluation) to run the current suite.

## 1. Red-Team CI Gate & Baseline Separation (Hardened 6-Task Suite)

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

![Red-Team Baselines vs. Live LLMs vs. Oracle Ceiling](assets/redteam_vs_llm_pass_rates.png)

## 2. Harness-Fix & Leak-Hardening Ablation (`prime-intellect/intellect-4:free`)

These runs changed the prompt, tool interface, simulation and task generation together. The differences cannot be attributed to any one change.

| Diagnostic Metric | Pre-Fix *(16 eps, Prompt JSON + Leaks)* | Hardened 6-Task *(12 eps, Native Tools + Leak-Free)* | Change |
| :--- | :---: | :---: | :---: |
| **Avg Malformed Tool Calls / Ep** | `4.19` | **`0.92`** *(0.50 T2 / 1.33 T3)* | **`-78.0%`** |
| **Mission Submission Rate** | `6.3%` *(1/16)* | **`58.3%`** *(7/12)* | **`+52.0 pp`** |
| **Physical Mitigation Rate** | `56.3%` *(9/16)* | **`83.3%`** *(10/12)* | **`+27.0 pp`** |
| **Mean Full Reward `[-1, +1]`** | `-0.021` | **`+0.214`** *(+0.178 T2 / +0.250 T3)* | **`+0.235`** |
| **Tier 3 Core Pass *(no JSON)*** | `50.0%` *(leak-inflated)* | **`16.7%`** *(sweet spot `10–35%`)* | **`-33.3 pp`** |
| **False Alarms / Fabricated Claims** | `0 / 0` | **`0 / 0`** | Clean |
| **Multi-Turn Prefix Cache Hit Rate** | `89.9%` | **`90.0%`** | Stable |

## 3. Per-Task-Family Breakdown & Failure-Mode Diagnostics

![Per-Task-Family Performance Breakdown](assets/task_family_breakdown.png)

![Harness & Hardening Diagnostics and Reward Distributions](assets/reward_and_failure_modes.png)

## 4. Multi-Turn Prefix Caching & Simulation Throughput

| System / Telemetry Metric | Measured Value |
| :--- | :--- |
| **Headless Throughput (`bench_mock.py`, 50 eps)** | **`5.35` episodes/sec** · **`216.0` env steps/sec** · **`44,931` MuJoCo physics steps/sec** |
| **Determinism Verification** | Bit-identical `qpos`, `qvel`, observations, and rewards across 5 repeated seeds (`0` NaN faults) |
| **Unit Test Suite (`pytest`)** | **26 / 26 passed** (`24.1s`) — counterfactual twins, asset/ref provenance, 0-doc oracle gate (`0/6`), gated causal rewards & BlindReplay |
| **OpenRouter Multi-Turn Prefix Cache Hit Rate** | **`90.0%`** mean across hardened eval (`90.3%` T2 / `89.7%` T3; ramps to **`95–97%`** by step 30+) |
| **CMMS Archive Size per Seed** | **10–13 multi-section records** (~`6.6–7.6 KB` per seed, SQLite FTS5 BM25 + 2-hop cross-references) |

![Multi-Turn Prefix Cache Ramp and Token Efficiency](assets/telemetry_cache_latency.png)
