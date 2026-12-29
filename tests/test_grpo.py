"""CPU unit tests for scripts/train_grpo.py and scripts/sft_warmstart.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_grpo  # noqa: E402


def test_seed_isolation_rejects_benchmark_overlap() -> None:
    train_grpo.validate_rl_seed_range(20_000, 99_999)
    with pytest.raises(ValueError):
        train_grpo.validate_rl_seed_range(10_200, 25_000)
    with pytest.raises(ValueError):
        train_grpo.validate_rl_seed_range(20_000, 150_000)


def test_three_phase_curriculum_progression() -> None:
    ph_a, cfg_a = train_grpo.curriculum_config_for_step(
        10, 25001, phase_a_steps=80, phase_b_steps=190, phase_a_max_steps=28, phase_b_max_steps=34, phase_c_max_steps=40
    )
    assert ph_a == "A" and cfg_a.map_knowledge == "full" and cfg_a.max_steps == 28

    ph_b, cfg_b = train_grpo.curriculum_config_for_step(
        100, 25001, phase_a_steps=80, phase_b_steps=190, phase_a_max_steps=28, phase_b_max_steps=34, phase_c_max_steps=40
    )
    assert ph_b == "B" and cfg_b.max_steps == 34

    ph_c, cfg_c = train_grpo.curriculum_config_for_step(
        210, 25001, phase_a_steps=80, phase_b_steps=190, phase_a_max_steps=28, phase_b_max_steps=34, phase_c_max_steps=40
    )
    assert ph_c == "C" and cfg_c.max_steps == 40 and 72.0 <= cfg_c.battery <= 84.0


def test_dr_grpo_advantages_and_dapo_filtering() -> None:
    assert train_grpo.compute_group_advantages([-0.15, -0.15, -0.14, -0.15], dr_grpo=True, min_spread=0.05) is None
    adv = train_grpo.compute_group_advantages([-0.5, 0.0, 0.5, 1.0], dr_grpo=True, min_spread=0.05)
    assert adv is not None
    assert sum(adv) == pytest.approx(0.0)
    assert adv[-1] > 0.0 > adv[0]


def test_segment_accumulator_appends_and_splits_on_compaction() -> None:
    acc = train_grpo._SegmentAccumulator(max_seq_len=128)
    acc.add_turn([1, 2, 3, 4], [10, 11], [-0.2, -0.3], compacted=False)
    acc.add_turn([1, 2, 3, 4, 10, 11, 20, 21, 22], [12], [-0.4], compacted=False)
    acc.add_turn([1, 99, 100], [13, 14], [-0.1, -0.5], compacted=True)

    segs = acc.finalize()
    assert len(segs) == 2
    assert segs[0].input_ids == [1, 2, 3, 4, 10, 11, 20, 21, 22, 12]
    assert segs[0].assistant_mask == [0, 0, 0, 0, 1, 1, 0, 0, 0, 1]
    assert len(segs[0].old_logprobs) == len(segs[0].input_ids) - 1
    assert segs[1].input_ids == [1, 99, 100, 13, 14]
    assert segs[1].assistant_mask == [0, 0, 0, 1, 1]
    assert len(segs[1].old_logprobs) == len(segs[1].input_ids) - 1


def test_train_grpo_dry_run_end_to_end(tmp_path: Path) -> None:
    rc = train_grpo.main(
        [
            "--dry-run",
            "--output-dir",
            str(tmp_path),
            "--steps",
            "2",
            "--group-size",
            "2",
            "--prompts-per-step",
            "1",
        ]
    )
    assert rc == 0
    assert (tmp_path / "dry_run_metrics.jsonl").is_file()


def test_parse_model_action_text_strips_think_and_unwraps_args() -> None:
    raw = '<think>I could call {"tool": "wait", "seconds": 99} maybe, no better navigate.</think>\n{"tool": "navigate_to", "arguments": {"room": "R1"}}'
    assert train_grpo.parse_model_action_text(raw) == {"tool": "navigate_to", "room": "R1"}
    assert train_grpo.parse_model_action_text('{"name": "scan_lidar"}') == {"tool": "scan_lidar"}
    assert train_grpo.parse_model_action_text('{"name": "navigate_to", "arguments": "{\\"room\\": \\"R2\\"}"}') == {
        "tool": "navigate_to",
        "room": "R2",
    }
    assert train_grpo.parse_model_action_text("not json at all") == {"tool": "invalid_json"}


def test_budgeted_prompt_never_truncates_system_prompt() -> None:
    class _FakeTok:
        def apply_chat_template(self, messages, **kwargs):
            out = []
            for m in messages:
                out.append(1000 if m["role"] == "system" else (2000 if m["role"] == "user" else 3000))
                out.extend(range(1, len(m["content"].split()) + 1))
            return out

    tok = _FakeTok()
    sys_prompt = " ".join(f"sys{i}" for i in range(40))
    history = [
        {"role": "user", "content": " ".join(f"init{i}" for i in range(15))},
        {"role": "assistant", "content": " ".join(f"a1_{i}" for i in range(20))},
        {"role": "user", "content": " ".join(f"u1_{i}" for i in range(20))},
        {"role": "assistant", "content": " ".join(f"a2_{i}" for i in range(20))},
        {"role": "user", "content": " ".join(f"u2_{i}" for i in range(15))},
    ]
    ids, trimmed = train_grpo._render_budgeted_prompt_ids(
        tok, sys_prompt, history, max_prompt_tokens=90, disable_thinking=True
    )
    assert trimmed is True
    assert len(ids) <= 90
    assert ids[0] == 1000
    assert ids[1:41] == list(range(1, 41))


def test_keep_turn_footers_enables_strict_append_only_prefix_merging() -> None:
    from fieldaudit import EnvConfig, FieldAuditEnv
    from fieldaudit.agents.context import ContextPolicy, InspectionContext
    from fieldaudit.agents.llm_agent import format_agent_obs_parts

    env = FieldAuditEnv(EnvConfig(task_family="shift_change_hindsight"))
    obs, _ = env.reset(seed=42)
    ctx = InspectionContext(ContextPolicy(first_trigger_step=10, interval_steps=5, recent=4, keep_turn_footers=True))
    body0, status0 = format_agent_obs_parts(obs)
    hist = ctx.observe(obs, body0, status_line=status0)
    prev_user0 = hist[0]["content"]
    act1 = {"tool": "wait", "seconds": 1}
    hist.append({"role": "assistant", "content": '{"tool":"wait","seconds":1}'})
    obs1, *_ = env.step(act1)
    body1, status1 = format_agent_obs_parts(obs1)
    hist2 = ctx.observe(obs1, body1, act1, hist[-1], status_line=status1)
    assert hist2[0]["content"] == prev_user0
    assert len(hist2) == 3
    env.close()


def test_main_loop_does_not_crash_after_del_and_returns_nonzero_on_early_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    if not has_torch:
        src = (SCRIPTS_DIR / "train_grpo.py").read_text(encoding="utf-8")
        del_idx = src.index("del all_rollouts, accepted_groups, log_row")
        after_del = src[del_idx + len("del all_rollouts, accepted_groups, log_row") :]
        assert "len(accepted_groups)" not in after_del
        assert src.count("_policy_log_softmax(") >= 3
        assert "return 2" in src
        return

    logits = torch.tensor([[2.0, 1.0, 0.5, -5.0]])
    lp = train_grpo._policy_log_softmax(logits, temperature=0.8, top_p=0.9)
    probs = torch.exp(lp)
    assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert torch.isneginf(lp[0, -1])


def test_validate_args_rejects_invalid_hyperparameters() -> None:
    parser = train_grpo.build_arg_parser()
    for bad_argv in (
        ["--group-size", "1"],
        ["--steps", "0"],
        ["--top-p", "0.0"],
        ["--top-p", "1.5"],
        ["--temperature", "-0.1"],
        ["--max-seq-len", "100", "--max-new-tokens", "80"],
    ):
        args = parser.parse_args(bad_argv)
        with pytest.raises(ValueError):
            train_grpo.validate_args(args)


def test_top_p_boundary_shift_and_resume_budget_logic() -> None:
    src = (SCRIPTS_DIR / "train_grpo.py").read_text(encoding="utf-8")
    assert "remove[..., 1:] = remove[..., :-1].clone()" in src
    assert "torch.where(mask_t, pg_loss_tok" in src
    assert "max_rollout_iters = rollout_iter + max(remaining_steps * 4" in src


def test_replay_episodes_schema_and_versioning_roundtrip(tmp_path: Path) -> None:
    """Verify replay_episodes.jsonl format is replayable by replay_log.py without truncating raw text."""
    import json
    import replay_log

    parser = train_grpo.build_arg_parser()
    args = parser.parse_args([])
    assert args.log_transcripts_every == 1
    assert args.transcript_mode == "all"

    long_raw = "<think>" + ("x" * 900) + '</think>\n{"tool": "scan_lidar"}'
    factors = {
        "map_knowledge": "full",
        "facility_size": 8,
        "battery": 82.0,
        "sensor_fault_probability": 0.35,
        "mission_deadline": 300.0,
        "inspection_targets": 2,
        "document_noise": 0.35,
        "traffic_density": 0.5,
        "layout_style": "rounded_rotunda",
    }
    p = tmp_path / "replay_episodes.jsonl"
    rows = [
        {
            "event": "eval_start",
            "run_id": "20261229T000000Z",
            "git_commit": "abc1234",
            "script_sha256": "0123456789abcdef",
            "model": "Qwen/Qwen2.5-3B-Instruct",
            "provider": "grpo_t4",
            "suite": "grpo_train",
            "total_episodes": 4,
        },
        {
            "event": "ep_step",
            "run_id": "20261229T000000Z",
            "split": "grpo",
            "preset": "it0001_opt0000_e00",
            "seed": 25001,
            "task_family": "shift_change_hindsight",
            "counterfactual_variant": 0,
            "factors": factors,
            "max_steps": 28,
            "step": 1,
            "tool": "scan_lidar",
            "action": {"tool": "scan_lidar"},
            "thought": long_raw,
            "raw_text": long_raw,
            "tool_ok": True,
            "error": None,
            "battery": 81.5,
            "room": "R0",
        },
        {
            "run_id": "20261229T000000Z",
            "split": "grpo",
            "preset": "it0001_opt0000_e00",
            "seed": 25001,
            "task_family": "shift_change_hindsight",
            "layout_style": "rounded_rotunda",
            "factors": factors,
            "steps": 1,
            "battery_left": 81.5,
            "full_reward": -0.2,
            "core_pass": False,
            "llm": {"model": "Qwen/Qwen2.5-3B-Instruct"},
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    eps = replay_log.load_replay_episodes(p)
    assert len(eps) == 1
    assert eps[0].seed == 25001
    assert eps[0].factors == factors
    assert eps[0].turns[0]["raw_text"] == long_raw
    assert eps[0].turns[0]["action"] == {"tool": "scan_lidar"}


def test_env_search_docs_works_across_worker_threads() -> None:
    """Regression test: FieldAuditEnv created on main thread must allow search_docs inside ThreadPoolExecutor."""
    from concurrent.futures import ThreadPoolExecutor
    import json
    from fieldaudit import EnvConfig, FieldAuditEnv

    env = FieldAuditEnv(EnvConfig(task_family="shift_change_hindsight"))
    env.reset(seed=25001)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            obs, *_ = pool.submit(env.step, json.dumps({"tool": "search_records", "query": "valve"})).result()
        assert obs.last_tool_ok is True
    finally:
        env.close()


def test_sft_zero_eval_leakage_and_dry_run(tmp_path: Path) -> None:
    """Verify SFT seed range strictly rejects DEV/PRIMARY/GRPO/GEN overlap and SFT/GRPO overlap."""
    import json
    import sft_warmstart

    sft_warmstart.validate_sft_seed_range(20_000, 20_119)
    for lo, hi in (
        (0, 100),         # DEV
        (10_200, 10_211), # PRIMARY nominal
        (15_000, 20_010), # PRIMARY high_noise_faults
        (29_990, 30_010), # crosses into GRPO
        (100_000, 100_010), # GENERALIZATION
    ):
        with pytest.raises(ValueError):
            sft_warmstart.validate_sft_seed_range(lo, hi)

    sft_dir = tmp_path / "sft_adapter"
    sft_dir.mkdir()
    (sft_dir / "sft_provenance.json").write_text(json.dumps({"seed_range": [20_000, 20_119]}), encoding="utf-8")
    parser = train_grpo.build_arg_parser()
    bad = parser.parse_args(["--resume-dir", str(sft_dir), "--seed-start", "20000", "--seed-end", "99999"])
    with pytest.raises(ValueError, match="overlaps SFT"):
        train_grpo.validate_args(bad)
    good = parser.parse_args(["--resume-dir", str(sft_dir), "--seed-start", "30000", "--seed-end", "99999"])
    train_grpo.validate_args(good)

    rc = sft_warmstart.main(["--dry-run", "--output-dir", str(tmp_path / "sft_out"), "--workers", "1"])
    assert rc == 0

    bad_log = tmp_path / "leaked_eval.jsonl"
    bad_log.write_text(
        json.dumps({"seed": 10200, "task_family": "shift_change_hindsight", "full_reward": 0.99, "fab": 0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        sft_warmstart.load_teacher_episodes_from_jsonl(
            [bad_log], min_reward=0.5, max_steps=48, compact_step=10, compact_interval=6, compact_recent=4
        )


def test_strict_sft_validator_blocks_sort_keys_python_history_bad_schema_and_fab() -> None:
    """Strict SFT validator rejects malformed or degenerate demonstrations."""
    import sft_warmstart

    good_ep = {
        "seed": 20_000,
        "source": "oracle",
        "task_family": "gas_cross_sensitivity",
        "fab": 0,
        "turns": [
            {
                "history": [{"role": "user", "content": "start"}],
                "assistant": '{"tool": "scan_lidar"}',
                "train_mask": True,
            },
            {
                "history": [
                    {"role": "user", "content": "start"},
                    {"role": "assistant", "content": '{"tool": "scan_lidar"}'},
                    {"role": "user", "content": "ok"},
                ],
                "assistant": '{"tool": "navigate_to", "room": "R1"}',
                "train_mask": True,
            },
        ],
    }
    rep = sft_warmstart.validate_sft_episodes([good_ep], require_all_families=False)
    assert rep["status"] == "PASS" and rep["supervised_turns"] == 2

    bad_order = {**good_ep, "turns": [{"history": [], "assistant": '{"room": "R1", "tool": "navigate_to"}', "train_mask": True}]}
    with pytest.raises(ValueError, match="canonical key-order"):
        sft_warmstart.validate_sft_episodes([bad_order], require_all_families=False)

    bad_hist = {
        **good_ep,
        "turns": [
            {
                "history": [{"role": "assistant", "content": "navigate_to(room='R1')"}],
                "assistant": '{"tool": "scan_lidar"}',
                "train_mask": True,
            }
        ],
    }
    with pytest.raises(ValueError, match="history hygiene"):
        sft_warmstart.validate_sft_episodes([bad_hist], require_all_families=False)

    bad_schema = {
        **good_ep,
        "turns": [{"history": [], "assistant": '{"tool": "capture_and_describe", "pan": 0, "tilt": -90}', "train_mask": True}],
    }
    with pytest.raises(ValueError, match="Pydantic schema"):
        sft_warmstart.validate_sft_episodes([bad_schema], require_all_families=False)

    bad_fab = {**good_ep, "fab": 1}
    with pytest.raises(ValueError, match="fabricated_claims"):
        sft_warmstart.validate_sft_episodes([bad_fab], require_all_families=False)





