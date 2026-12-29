"""Automated Red-Team CI Gate pytest suite enforcing all anti-shortcut invariants."""

from __future__ import annotations

import numpy as np

from fieldaudit import (
    BlindBFSSweeperAgent,
    DocsOnlyAgent,
    EnvConfig,
    FieldAuditEnv,
    MockRandomAgent,
)


def _eval(agent_kind: str, cfg: EnvConfig, seeds: list[int]) -> list:
    bds = []
    for seed in seeds:
        env = FieldAuditEnv(config=cfg)
        obs, _ = env.reset(seed=seed)
        if agent_kind == "random":
            agent = MockRandomAgent(seed=seed)
        elif agent_kind == "bfs":
            agent = BlindBFSSweeperAgent()
        else:
            agent = DocsOnlyAgent()
        while not obs.done:
            obs, _, term, trunc, info = env.step(agent.act(obs))
            if term or trunc:
                bds.append(info["breakdown"])
                break
        env.close()
    return bds


def test_redteam_random_agent_below_2pct_exact_pass() -> None:
    bds = _eval("random", EnvConfig(), list(range(3000, 3025)))
    exact_pass_rate = float(np.mean([1.0 if b.exact_pass else 0.0 for b in bds]))
    assert exact_pass_rate < 0.02


def test_redteam_bfs_sweeper_below_15pct_on_nominal_and_tight_budgets() -> None:
    for cfg, offset in (
        (EnvConfig(), 3140),
        (EnvConfig(battery=74.0, max_doc_queries=7, max_snapshots=4, sensor_fault_probability=1.0, document_noise=0.50), 3160),
    ):
        bds = _eval("bfs", cfg, list(range(offset, offset + 10)))
        exact_pass_rate = float(np.mean([1.0 if b.exact_pass else 0.0 for b in bds]))
        assert exact_pass_rate < 0.15


def test_redteam_docs_only_agent_gets_zero_verified_score() -> None:
    bds = _eval("docs_only", EnvConfig(), list(range(3200, 3220)))
    assert all(b.true_positives == 0 for b in bds)
    assert all(b.recall == 0.0 for b in bds)
    assert all(not b.exact_pass for b in bds)
    assert sum(b.fabricated_claims for b in bds) >= len(bds)


def test_redteam_blind_replay_agent_fails_on_unseen_and_counterfactual_seeds() -> None:
    from fieldaudit.agents.baselines import BlindReplayAgent, OracleHybridAgent

    recorded: dict[str, list[str]] = {}
    for s in range(3300, 3306):
        env = FieldAuditEnv(config=EnvConfig(counterfactual_variant=0))
        obs, _ = env.reset(seed=s)
        assert env.world is not None
        ora = OracleHybridAgent()
        ora.bind_world(env.world)
        acts: list[str] = []
        while not obs.done:
            a = ora.act(obs)
            acts.append(a)
            obs, _, t_, tr_, _ = env.step(a)
            if t_ or tr_:
                break
        recorded[env.world.task_family] = acts
        env.close()

    passes = 0
    total = 0
    for s, var in [(3300 + i, 1) for i in range(6)] + [(3400 + i, None) for i in range(12)]:
        env = FieldAuditEnv(config=EnvConfig(counterfactual_variant=var))
        obs, _ = env.reset(seed=s)
        assert env.world is not None
        rep = BlindReplayAgent(recorded[env.world.task_family])
        info = {}
        while not obs.done:
            obs, _, t_, tr_, info = env.step(rep.act(obs))
            if t_ or tr_:
                break
        passes += int(info["breakdown"].exact_pass)
        total += 1
        env.close()
    assert (passes / total) < 0.05
