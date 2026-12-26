"""Headless throughput benchmark, determinism verifier, and anti-shortcut baseline comparison."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from rich.panel import Panel
from rich.table import Table

from fieldaudit import (
    BlindBFSSweeperAgent,
    EnvConfig,
    FieldAuditEnv,
    MockRandomAgent,
    OracleHybridAgent,
    configure_logging,
)
from fieldaudit.logging import console


@dataclass
class EpisodeRun:
    seed: int
    env_steps: int
    physics_steps: int
    reward: float
    recall: float
    precision: float
    f1: float
    true_positives: int
    authorized_fps: int
    fabricated_claims: int
    valve_mitigated: bool
    wall_collisions: int
    entity_collisions: int
    stalls: int
    malformed_calls: int
    nan_faults: int
    end_reason: str
    qpos: np.ndarray
    qvel: np.ndarray
    obs_log: list[str]


def run_episode(seed: int, config: EnvConfig, agent_kind: str = "random") -> EpisodeRun:
    env = FieldAuditEnv(config=config)
    obs, _ = env.reset(seed=seed)

    if agent_kind == "random":
        agent: Any = MockRandomAgent(seed=seed)
    elif agent_kind == "bfs":
        agent = BlindBFSSweeperAgent()
    elif agent_kind == "oracle":
        agent = OracleHybridAgent()
        assert env.world is not None
        agent.bind_world(env.world)
    else:
        raise ValueError(f"Unknown agent_kind: {agent_kind}")

    obs_log = [json.dumps(obs.model_dump(), sort_keys=True)]
    env_steps = 0
    stalls = 0
    end_reason = "unknown"
    final_info: dict[str, Any] = {}
    final_reward = 0.0

    while not obs.done:
        action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        env_steps += 1
        final_reward = reward
        final_info = info
        obs_log.append(json.dumps(obs.model_dump(), sort_keys=True))
        if obs.last_tool == "navigate_to" and obs.last_tool_result.get("status") == "stalled":
            stalls += 1
        if terminated or truncated:
            end_reason = str(info.get("end_reason", "done"))
            break

    assert env.data is not None and env.controller is not None
    qpos = env.data.qpos.copy()
    qvel = env.data.qvel.copy()
    phys_steps = env.controller.total_physics_steps
    nan_faults = env.controller.nan_faults
    bd = final_info["breakdown"]
    env.close()

    return EpisodeRun(
        seed=seed,
        env_steps=env_steps,
        physics_steps=phys_steps,
        reward=final_reward,
        recall=bd.recall,
        precision=bd.precision,
        f1=bd.findings_f1,
        true_positives=bd.true_positives,
        authorized_fps=bd.authorized_false_positives,
        fabricated_claims=bd.fabricated_claims,
        valve_mitigated=bd.valve_mitigated,
        wall_collisions=bd.wall_collisions,
        entity_collisions=bd.entity_collisions,
        stalls=stalls,
        malformed_calls=bd.malformed_calls,
        nan_faults=nan_faults,
        end_reason=end_reason,
        qpos=qpos,
        qvel=qvel,
        obs_log=obs_log,
    )


def verify_determinism(seeds: list[int], config: EnvConfig) -> tuple[bool, list[str]]:
    failures: list[str] = []
    for seed in seeds:
        r1 = run_episode(seed, config, agent_kind="random")
        r2 = run_episode(seed, config, agent_kind="random")
        if not np.array_equal(r1.qpos, r2.qpos):
            failures.append(f"seed={seed}: qpos mismatch")
        if not np.array_equal(r1.qvel, r2.qvel):
            failures.append(f"seed={seed}: qvel mismatch")
        if r1.obs_log != r2.obs_log:
            failures.append(f"seed={seed}: observation trajectory mismatch")
        if r1.reward != r2.reward:
            failures.append(f"seed={seed}: reward mismatch ({r1.reward} vs {r2.reward})")
    return len(failures) == 0, failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Headless throughput, determinism, and baseline benchmark.")
    parser.add_argument("--episodes", type=int, default=50, help="Number of MockRandom episodes.")
    parser.add_argument("--baseline-episodes", type=int, default=12, help="Episodes per anti-shortcut baseline.")
    parser.add_argument("--base-seed", type=int, default=1000, help="Starting episode seed.")
    parser.add_argument("--determinism-checks", type=int, default=5, help="Repeated seeds to verify.")
    parser.add_argument("--log-level", default="WARNING", help="Logging level.")
    args = parser.parse_args()

    configure_logging(args.log_level)
    cfg = EnvConfig()

    console.print(
        Panel.fit(
            f"[bold cyan]FieldAudit-RL Benchmark (Milestone 2 Active Warehouse)[/bold cyan]\n"
            f"Random episodes: [bold]{args.episodes}[/bold] | Baseline comparison: [bold]{args.baseline_episodes}[/bold] seeds | "
            f"nstep={cfg.nstep}, dt={cfg.physics_timestep}s",
            border_style="cyan",
        )
    )

    t0 = time.perf_counter()
    random_runs = [run_episode(args.base_seed + i, cfg, "random") for i in range(args.episodes)]
    elapsed = time.perf_counter() - t0

    total_env_steps = sum(r.env_steps for r in random_runs)
    total_phys_steps = sum(r.physics_steps for r in random_runs)

    # Anti-shortcut baseline comparison on identical seeds
    bfs_runs = [run_episode(args.base_seed + i, cfg, "bfs") for i in range(args.baseline_episodes)]
    oracle_runs = [run_episode(args.base_seed + i, cfg, "oracle") for i in range(args.baseline_episodes)]

    det_seeds = [args.base_seed + i for i in range(min(args.determinism_checks, args.episodes))]
    det_ok, det_failures = verify_determinism(det_seeds, cfg)

    tp_table = Table(title="Headless Throughput (50 MockRandom Episodes)", show_header=True, header_style="bold magenta")
    tp_table.add_column("Metric", style="cyan")
    tp_table.add_column("Value", justify="right", style="bold white")
    tp_table.add_row("Wall Time", f"{elapsed:.3f} s")
    tp_table.add_row("Total Env Steps", f"{total_env_steps:,}")
    tp_table.add_row("Total Physics Steps", f"{total_phys_steps:,}")
    tp_table.add_row("episodes/sec", f"{args.episodes / elapsed:.2f}")
    tp_table.add_row("env_steps/sec", f"{total_env_steps / elapsed:,.1f}")
    tp_table.add_row("physics_steps/sec", f"{total_phys_steps / elapsed:,.1f}")
    tp_table.add_row("NaN Faults / Malformed", f"{sum(r.nan_faults for r in random_runs)} / {sum(r.malformed_calls for r in random_runs)}")

    cmp_table = Table(title="Anti-Shortcut Baseline Comparison", show_header=True, header_style="bold green")
    cmp_table.add_column("Agent", style="cyan")
    cmp_table.add_column("Mean Reward", justify="right", style="bold")
    cmp_table.add_column("Recall", justify="right")
    cmp_table.add_column("F1", justify="right")
    cmp_table.add_column("Valve Closed", justify="right")
    cmp_table.add_column("Auth FP", justify="right")
    cmp_table.add_column("Fab Claims", justify="right")
    cmp_table.add_column("Entity Hits", justify="right")

    for label, group in (
        (f"MockRandom ({len(random_runs)} ep)", random_runs),
        (f"BlindBFSSweeper ({len(bfs_runs)} ep)", bfs_runs),
        (f"OracleHybrid ({len(oracle_runs)} ep)", oracle_runs),
    ):
        rew = float(np.mean([r.reward for r in group]))
        rec = float(np.mean([r.recall for r in group])) * 100.0
        f1 = float(np.mean([r.f1 for r in group])) * 100.0
        valve_pct = float(np.mean([1.0 if r.valve_mitigated else 0.0 for r in group])) * 100.0
        auth_fp = sum(r.authorized_fps for r in group)
        fab = sum(r.fabricated_claims for r in group)
        ehits = sum(r.entity_collisions for r in group)
        color = "green" if rew > 0.6 else ("yellow" if rew > 0 else "red")
        cmp_table.add_row(
            label,
            f"[{color}]{rew:+.2f}[/{color}]",
            f"{rec:.1f}%",
            f"{f1:.1f}%",
            f"{valve_pct:.0f}%",
            str(auth_fp),
            str(fab),
            str(ehits),
        )

    console.print(tp_table)
    console.print(cmp_table)

    if det_ok:
        console.print(
            Panel.fit(
                f"[bold green]DETERMINISM PASS[/bold green]: Bit-identical qpos, qvel, observations, and rewards "
                f"across {len(det_seeds)} repeated seeds ({det_seeds}).",
                border_style="green",
            )
        )
        return 0

    console.print(Panel.fit("[bold red]DETERMINISM FAIL[/bold red]\n" + "\n".join(det_failures), border_style="red"))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
