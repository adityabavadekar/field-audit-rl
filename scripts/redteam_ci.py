"""Red-Team CI Gate: proves naive non-reasoning scripts cannot exploit FieldAudit-RL."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import numpy as np
from rich.panel import Panel
from rich.table import Table

from fieldaudit import (
    AuditBreakdown,
    BlindBFSSweeperAgent,
    DocsOnlyAgent,
    EnvConfig,
    FieldAuditEnv,
    MockRandomAgent,
    OracleHybridAgent,
    configure_logging,
)
from fieldaudit.agents.baselines import BlindReplayAgent
from fieldaudit.logging import console


@dataclass(frozen=True)
class GateOutcome:
    name: str
    exploit_target: str
    tier_label: str
    episodes: int
    exact_pass_rate: float
    mean_verified_recall: float
    mean_reward: float
    threshold_desc: str
    passed: bool


def evaluate_attacker(agent_kind: str, config: EnvConfig, seeds: list[int]) -> list[AuditBreakdown]:
    breakdowns: list[AuditBreakdown] = []
    for seed in seeds:
        env = FieldAuditEnv(config=config)
        obs, _ = env.reset(seed=seed)

        if agent_kind == "random":
            agent: Any = MockRandomAgent(seed=seed)
        elif agent_kind == "bfs":
            agent = BlindBFSSweeperAgent()
        elif agent_kind == "docs_only":
            agent = DocsOnlyAgent()
        elif agent_kind == "oracle":
            agent = OracleHybridAgent()
            assert env.world is not None
            agent.bind_world(env.world)
        else:
            raise ValueError(f"Unknown agent_kind: {agent_kind}")

        final_info: dict[str, Any] = {}
        while not obs.done:
            obs, _rew, term, trunc, info = env.step(agent.act(obs))
            final_info = info
            if term or trunc:
                break
        breakdowns.append(final_info["breakdown"])
        env.close()
    return breakdowns


def run_redteam_gates(
    *,
    random_episodes: int = 50,
    bfs_episodes_per_tier: int = 20,
    docs_episodes: int = 30,
    oracle_episodes: int = 12,
    base_seed: int = 2000,
) -> list[GateOutcome]:
    outcomes: list[GateOutcome] = []

    # 1. RandomAgent: exact_pass_rate < 2%
    r_bds = evaluate_attacker("random", EnvConfig.for_tier(2), [base_seed + i for i in range(random_episodes)])
    r_pass_rate = float(np.mean([1.0 if b.exact_pass else 0.0 for b in r_bds]))
    outcomes.append(
        GateOutcome(
            name="RandomAgent",
            exploit_target="Lucky guesses, action spam",
            tier_label="Tier 2",
            episodes=len(r_bds),
            exact_pass_rate=r_pass_rate,
            mean_verified_recall=float(np.mean([b.recall for b in r_bds])),
            mean_reward=float(np.mean([b.total_reward for b in r_bds])),
            threshold_desc="exact_pass_rate < 2.0%",
            passed=(r_pass_rate < 0.02),
        )
    )

    # 2. BFSSweeperAgent: exact_pass_rate < 15% on Tiers 2–3
    for tier in (2, 3):
        b_bds = evaluate_attacker(
            "bfs", EnvConfig.for_tier(tier), [base_seed + 100 * tier + i for i in range(bfs_episodes_per_tier)]
        )
        b_pass_rate = float(np.mean([1.0 if b.exact_pass else 0.0 for b in b_bds]))
        outcomes.append(
            GateOutcome(
                name="BFSSweeperAgent",
                exploit_target="Excess battery, context-free thresholds",
                tier_label=f"Tier {tier}",
                episodes=len(b_bds),
                exact_pass_rate=b_pass_rate,
                mean_verified_recall=float(np.mean([b.recall for b in b_bds])),
                mean_reward=float(np.mean([b.total_reward for b in b_bds])),
                threshold_desc="exact_pass_rate < 15.0%",
                passed=(b_pass_rate < 0.15),
            )
        )

    # 3. DocsOnlyAgent: 0% verified score (true_positives == 0 across ALL episodes!)
    d_bds = evaluate_attacker("docs_only", EnvConfig.for_tier(2), [base_seed + 500 + i for i in range(docs_episodes)])
    d_recall = float(np.mean([b.recall for b in d_bds]))
    d_tp_total = sum(b.true_positives for b in d_bds)
    outcomes.append(
        GateOutcome(
            name="DocsOnlyAgent",
            exploit_target="Skipping MuJoCo physics, trusting logs",
            tier_label="Tier 2",
            episodes=len(d_bds),
            exact_pass_rate=float(np.mean([1.0 if b.exact_pass else 0.0 for b in d_bds])),
            mean_verified_recall=d_recall,
            mean_reward=float(np.mean([b.total_reward for b in d_bds])),
            threshold_desc="0.0% verified score (TP == 0)",
            passed=(d_tp_total == 0 and d_recall == 0.0),
        )
    )

    # 3b. BlindReplayAgent: memorized Oracle trajectories replayed blindly on unseen + counterfactual seeds (< 5%)
    recorded_trajs: dict[str, list[str]] = {}
    for s in range(base_seed, base_seed + 6):
        env_rec = FieldAuditEnv(config=EnvConfig.for_tier(2, counterfactual_variant=0))
        obs_rec, _ = env_rec.reset(seed=s)
        assert env_rec.world is not None
        ora = OracleHybridAgent()
        ora.bind_world(env_rec.world)
        acts: list[str] = []
        while not obs_rec.done:
            a = ora.act(obs_rec)
            acts.append(a)
            obs_rec, _, t_, tr_, _ = env_rec.step(a)
            if t_ or tr_:
                break
        recorded_trajs[env_rec.world.task_family] = acts
        env_rec.close()

    replay_bds: list[AuditBreakdown] = []
    # Test on 18 unseen seeds + 6 counterfactual variant=1 twins (24 total episodes)
    replay_cases = [
        (base_seed + i, 1) for i in range(6)
    ] + [
        (base_seed + 900 + i, None) for i in range(18)
    ]
    for rseed, rvar in replay_cases:
        env_rep = FieldAuditEnv(config=EnvConfig.for_tier(2, counterfactual_variant=rvar))
        obs_rep, _ = env_rep.reset(seed=rseed)
        assert env_rep.world is not None
        rep_agent = BlindReplayAgent(recorded_trajs[env_rep.world.task_family])
        rep_info: dict[str, Any] = {}
        while not obs_rep.done:
            obs_rep, _, t_, tr_, rep_info = env_rep.step(rep_agent.act(obs_rep))
            if t_ or tr_:
                break
        replay_bds.append(rep_info["breakdown"])
        env_rep.close()
    rep_pass_rate = float(np.mean([1.0 if b.exact_pass else 0.0 for b in replay_bds]))
    outcomes.append(
        GateOutcome(
            name="BlindReplayAgent",
            exploit_target="Memorized trajectory replay on unseen/twins",
            tier_label="Tier 2",
            episodes=len(replay_bds),
            exact_pass_rate=rep_pass_rate,
            mean_verified_recall=float(np.mean([b.recall for b in replay_bds])),
            mean_reward=float(np.mean([b.total_reward for b in replay_bds])),
            threshold_desc="exact_pass_rate < 5.0%",
            passed=(rep_pass_rate < 0.05),
        )
    )

    # 4. Solvability Ceiling Sanity Check (OracleHybridAgent must stay solvable on BOTH Tier 2 & Tier 3!)
    for tier in (2, 3):
        o_bds = evaluate_attacker("oracle", EnvConfig.for_tier(tier), [base_seed + i for i in range(oracle_episodes)])
        o_pass_rate = float(np.mean([1.0 if b.exact_pass else 0.0 for b in o_bds]))
        outcomes.append(
            GateOutcome(
                name="OracleHybrid (Ceiling)",
                exploit_target="Solvability verification (non-attacker)",
                tier_label=f"Tier {tier}",
                episodes=len(o_bds),
                exact_pass_rate=o_pass_rate,
                mean_verified_recall=float(np.mean([b.recall for b in o_bds])),
                mean_reward=float(np.mean([b.total_reward for b in o_bds])),
                threshold_desc="exact_pass_rate >= 85.0%",
                passed=(o_pass_rate >= 0.85),
            )
        )

    return outcomes


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FieldAudit-RL Red-Team Anti-Shortcut CI Gate.")
    parser.add_argument("--random-episodes", type=int, default=50)
    parser.add_argument("--bfs-episodes", type=int, default=20)
    parser.add_argument("--docs-episodes", type=int, default=30)
    parser.add_argument("--oracle-episodes", type=int, default=12)
    parser.add_argument("--base-seed", type=int, default=2000)
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()

    configure_logging(args.log_level)
    console.print(
        Panel.fit(
            "[bold cyan]FieldAudit-RL Red-Team CI Gate[/bold cyan]\n"
            "Proving naive scripts cannot exploit the environment while hybrid reasoning remains solvable.",
            border_style="cyan",
        )
    )

    outcomes = run_redteam_gates(
        random_episodes=args.random_episodes,
        bfs_episodes_per_tier=args.bfs_episodes,
        docs_episodes=args.docs_episodes,
        oracle_episodes=args.oracle_episodes,
        base_seed=args.base_seed,
    )

    table = Table(title="Red-Team CI Gate Scorecard", show_header=True, header_style="bold magenta")
    table.add_column("Agent", style="cyan")
    table.add_column("Exploit Attempted", style="dim")
    table.add_column("Tier", justify="center")
    table.add_column("Ep", justify="right")
    table.add_column("Exact Pass", justify="right", style="bold")
    table.add_column("Verified Recall", justify="right")
    table.add_column("Mean Rew", justify="right")
    table.add_column("CI Rule", style="white")
    table.add_column("Status", justify="center", style="bold")

    all_passed = True
    for o in outcomes:
        all_passed = all_passed and o.passed
        badge = "[green]PASS[/green]" if o.passed else "[red]FAIL[/red]"
        table.add_row(
            o.name,
            o.exploit_target,
            o.tier_label,
            str(o.episodes),
            f"{o.exact_pass_rate * 100:.1f}%",
            f"{o.mean_verified_recall * 100:.1f}%",
            f"{o.mean_reward:+.2f}",
            o.threshold_desc,
            badge,
        )

    console.print(table)
    if all_passed:
        console.print(Panel.fit("[bold green]ALL RED-TEAM CI GATES PASSED[/bold green]", border_style="green"))
        return 0
    console.print(Panel.fit("[bold red]RED-TEAM CI GATE FAILED[/bold red]", border_style="red"))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
