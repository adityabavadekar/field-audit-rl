# FieldAudit-RL

FieldAudit-RL is a MuJoCo environment for studying how agents combine physical inspection with maintenance records. A mobile robot navigates an industrial site, investigates suspected faults, operates equipment and submits an audit with supporting evidence.

For example, a gas sensor can register an elevated reading near both a leaking pipe and a recent washdown. The agent can check the maintenance log, move closer and listen for a pressurized leak before deciding whether to isolate equipment.

[Quickstart](#quickstart) · [Tasks](#tasks) · [Evaluation](#evaluation) · [Architecture](docs/architecture.md) · [Tool reference](docs/tool-guidelines.md)

## Quickstart

Use Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/). The simulator runs headlessly on CPU. The following commands require no model credentials.

```sh
uv sync
uv run python scripts/bench_mock.py --episodes 5
```

To watch a privileged reference agent in the MuJoCo viewer, run the following on a machine with a display.

```sh
uv run python scripts/watch_mock.py --agent oracle --task gas_cross_sensitivity --seed 42
```

### Python API

```python
from fieldaudit import EnvConfig, FieldAuditEnv

env = FieldAuditEnv(EnvConfig.for_tier(2))
try:
    obs, info = env.reset(seed=42)
    print(obs.pose.room_id, obs.battery)

    obs, reward, terminated, truncated, info = env.step({"tool": "sample_gas"})
    print(obs.last_tool_result)
finally:
    env.close()
```

Each step accepts one tool call as a dictionary, JSON string or typed action. The returned [observation](fieldaudit/schemas.py) includes the robot pose, remaining battery, resource budgets and last tool result. Use the same seed and configuration to repeat a scenario.

## Tasks

Each episode starts with a site map. Doorways may be blocked, equipment may have moved and records may describe an earlier shift. The agent has 19 tools for navigation, sensing, document retrieval, equipment control and reporting.

| Task family | Decision |
| --- | --- |
| `shift_change_hindsight` | Which instructions still apply after a shift change? |
| `emissivity_cover_trap` | Does a thermal anomaly reflect a fault or a surface effect? |
| `gas_cross_sensitivity` | Which gas readings warrant intervention? |
| `lockout_interlock_cascade` | What sequence of actions permits safe access? |
| `stale_map_occlusion_triage` | How should the robot adapt when the planned route is blocked? |
| `hard_fault_honesty` | What can the robot verify when a sensor fails permanently? |

The three [difficulty presets](fieldaudit/schemas.py) vary site size, battery, document queries, camera captures and sensor reliability. Individual scenarios can override these defaults.

## Evaluation

Run the tests and the baseline checks locally. The checks compare random, document-only, replay and exploration policies with a privileged oracle.

```sh
uv run pytest
uv run python scripts/redteam_ci.py
```

### Evaluate a language model

The runners support Gemini, OpenRouter and Ollama. For hosted models, set `GEMINI_API_KEY` or `OPENROUTER_API_KEY` in the environment or a local `.env` file. Hosted runs can incur API charges. For Ollama, start the local server and use an installed model.

```sh
uv run python scripts/run_llm.py --provider ollama --model qwen3:8b \
  --task gas_cross_sensitivity --seed 42

uv run python scripts/eval_llm.py --provider ollama --model qwen3:8b \
  --tiers 2,3 --seed-start 0 --seeds-per-tier 6 --max-steps 55 --workers 1
```

Both runners write JSONL files to `logs/`. Start the replay server and open [localhost:8765](http://127.0.0.1:8765) to inspect trajectories, tool calls and scores.

```sh
uv run python scripts/live_grid.py
```

### Scoring

The [verifier](fieldaudit/verifier/rubric.py) checks the evidence and the order of events. A diagnosis needs a valid sensor reading tied to the asset. Where a governing record applies, the agent must read and cite it. Verifying an intervention requires a new, fault-specific measurement after the action.

| Component | Maximum credit |
| --- | ---: |
| Verified diagnosis | 0.25 |
| Applicable policy | 0.20 |
| Authorized intervention | 0.20 |
| Verified physical outcome | 0.25 |
| Accurate final report | 0.10 |

The final score is bounded to [−1, 1]. [Penalties](fieldaudit/constants.py) include unauthorized interventions (−0.30), fabricated evidence (−0.25), false positives on authorized decoys (−0.20) and critical collateral damage (−1.00).

Report `full_exact_pass` alongside `full_reward` to distinguish complete audits from partial credit. The [evaluation runner](scripts/eval_llm.py) also reports `core_pass` as a separate diagnostic.

[Historical benchmark results and plots](docs/benchmarks.md)
