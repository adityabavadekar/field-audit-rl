"""Multi-seed Tier 2 & Tier 3 LLM diagnostic harness (Full Verifier vs Core-Task Pass Rate)."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.panel import Panel

from fieldaudit.agents.backends import DailyQuotaError, LLMBackend, default_model_for_provider
from fieldaudit.agents.context import DEFAULT_POLICY, ContextPolicy, add_compaction_args, policy_from_args
from fieldaudit.constants import (
    CANONICAL_COMPACT_INTERVAL,
    CANONICAL_COMPACT_RECENT,
    CANONICAL_COMPACT_STEP,
    CANONICAL_MAX_STEPS,
)
from fieldaudit import (
    PRIMARY_PRESETS,
    AuditBreakdown,
    EnvConfig,
    EvalEpisodeSpec,
    FieldAuditEnv,
    LLMAgent,
    LLMProvider,
    build_generalization_suite,
    build_primary_suite,
    configure_logging,
    suite_fingerprint,
)
from fieldaudit.logging import (
    console,
    read_jsonl,
    render_eval_episode,
    render_eval_header,
    render_eval_progress,
    render_eval_running_metrics,
    render_eval_summary_table,
)


def _core_pass(bd: AuditBreakdown) -> bool:
    """Strict core-task pass: identical to exact_pass semantics (requires submission, policy grounding, recovery & zero unauthorized acts), ignoring only malformed JSON."""
    from fieldaudit.constants import REWARD_WEIGHTS

    crit = {c.name: c.value for c in bd.criteria}
    unauth_pen = crit.get("unauthorized_intervention", 0.0)
    policy_val = crit.get("applicable_policy", 0.0)
    return bool(
        bd.submitted
        and bd.true_positives == bd.total_hazards
        and (bd.total_hazards == 0 or policy_val >= REWARD_WEIGHTS.applicable_policy - 1e-4)
        and bd.false_positives == 0
        and bd.authorized_false_positives == 0
        and bd.fabricated_claims == 0
        and bd.valve_mitigated
        and unauth_pen == 0.0
        and bd.entity_collisions == 0
        and bd.false_success_rate == 0.0
        and bd.limitation_accuracy >= 1.0
        and bd.recovery_rate >= 1.0
    )


def _core_reward(bd: AuditBreakdown) -> float:
    """Normalized verifier reward excluding malformed_tool_penalty."""
    malformed_val = next((c.value for c in bd.criteria if c.name == "malformed_tool_penalty"), 0.0)
    return round(min(1.0, max(-1.0, bd.total_reward - malformed_val)), 4)


def _run_episode(
    *,
    provider: str,
    model: str,
    job: EvalEpisodeSpec,
    progress_every: int = 5,
    context_policy: ContextPolicy = DEFAULT_POLICY,
    use_native_tools: bool = True,
    resume_steps: list[dict[str, Any]] | None = None,
    backend: LLMBackend | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    env = FieldAuditEnv(config=job.config)
    obs, _ = env.reset(seed=job.seed)
    assert env.world is not None
    factors = dict(env.world.factors)

    agent = LLMAgent(
        provider=provider,
        model=model,
        enable_free_fallback=False,
        use_native_tools=use_native_tools,
        backend=backend,
        context_policy=context_policy,
    )
    t0 = time.perf_counter()
    final_info: dict[str, Any] = {}
    err_msg: str | None = None
    err_kind: str | None = None
    resumed_from_step = 0

    try:
        if resume_steps:
            for step_rec in resume_steps:
                if obs.done:
                    break
                action_str = agent.replay_turn(obs, step_rec)
                obs, _, terminated, truncated, step_info = env.step(action_str)
                final_info = step_info
                resumed_from_step = obs.step
                if terminated or truncated:
                    break

        while not obs.done:
            action_str, tele = agent.act(obs)
            obs, _, terminated, truncated, step_info = env.step(action_str)
            final_info = step_info
            err_detail = None
            if not obs.last_tool_ok:
                err_detail = (
                    obs.last_tool_result.get("detail")
                    or obs.last_tool_result.get("error")
                    or obs.last_tool_result.get("status")
                    or obs.last_tool_result.get("reflex_event")
                )
            turn_rec = {
                "step": obs.step,
                "tool": tele.action.get("tool"),
                "action": tele.action,
                "thought": tele.thought,
                "thought_tokens": tele.thought_tokens,
                "output_tokens": tele.output_tokens,
                "cost_usd": tele.cost_usd,
                "cost_without_cache_usd": tele.cost_without_cache_usd,
                "cache_savings_usd": tele.cache_savings_usd,
                "tool_ok": obs.last_tool_ok,
                "error": err_detail,
                "battery": obs.battery,
                "room": obs.pose.room_id,
                "latency_ms": tele.latency_ms,
                "cache_hit_rate": tele.cache_hit_rate,
                "prompt_tokens": tele.prompt_tokens,
                "cached_tokens": tele.cached_tokens,
                "compacted_turns": tele.compacted_turns,
                "compacted_total": tele.compacted_total,
                "context_messages": tele.context_messages,
                "memory_block": tele.memory_block,
            }
            if on_step is not None:
                on_step(
                    {
                        "event": "ep_step",
                        "split": job.split,
                        "preset": job.preset,
                        "seed": job.seed,
                        "task_family": env.world.task_family,
                        "counterfactual_variant": env.config.counterfactual_variant,
                        "factors": factors,
                        "max_steps": env.config.max_steps,
                        "prompt_json": tele.prompt_json,
                        **turn_rec,
                    }
                )
            if on_progress is not None and (
                obs.step == 1
                or (resumed_from_step > 0 and obs.step == resumed_from_step + 1)
                or obs.step % max(1, progress_every) == 0
            ):
                on_progress(
                    {
                        "event": "ep_progress",
                        "split": job.split,
                        "preset": job.preset,
                        "seed": job.seed,
                        "task_family": env.world.task_family,
                        "step": obs.step,
                        "max_steps": env.config.max_steps,
                        "tool": tele.action.get("tool"),
                        "tool_ok": obs.last_tool_ok,
                        "room": obs.pose.room_id,
                        "battery": round(obs.battery, 1),
                        "findings_logged": len(obs.logged_findings),
                        "latency_ms": tele.latency_ms,
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                    }
                )
            if terminated or truncated:
                break
    except DailyQuotaError as exc:
        err_msg = str(exc)
        err_kind = "daily_quota"
    except Exception as exc:
        err_msg = str(exc)
    finally:
        wall_s = round(time.perf_counter() - t0, 2)
        llm_stats = agent.summary_stats()
        agent.close()
        task_fam = env.world.task_family
        faults_list = [f"{f.subsystem}:{f.fault_class}@{f.trigger_step}" for f in env.world.faults]
        env.close()

    bd: AuditBreakdown | None = final_info.get("breakdown")
    if bd is None:
        out: dict[str, Any] = {
            "split": job.split,
            "preset": job.preset,
            "seed": job.seed,
            "task_family": task_fam,
            "counterfactual_variant": env.config.counterfactual_variant,
            "factors": factors,
            "error": err_msg or "no_breakdown",
            "wall_s": wall_s,
            "llm": llm_stats,
        }
        if err_kind is not None:
            out["error_kind"] = err_kind
        return out

    return {
        "split": job.split,
        "preset": job.preset,
        "seed": job.seed,
        "task_family": task_fam,
        "counterfactual_variant": env.config.counterfactual_variant,
        "factors": factors,
        "faults": faults_list,
        "steps": obs.step,
        "wall_s": wall_s,
        "full_reward": bd.total_reward,
        "full_exact_pass": bd.exact_pass,
        "core_reward": _core_reward(bd),
        "core_pass": _core_pass(bd),
        "tp": bd.true_positives,
        "total_hazards": bd.total_hazards,
        "mitigated": bd.valve_mitigated,
        "auth_fp": bd.authorized_false_positives,
        "fp": bd.false_positives,
        "fab": bd.fabricated_claims,
        "ent_hits": bd.entity_collisions,
        "malformed": bd.malformed_calls,
        "submitted": bd.submitted,
        "status": bd.mission_status,
        "battery_left": bd.battery_remaining,
        "recovery_rate": bd.recovery_rate,
        "false_success": bd.false_success_rate > 0.0,
        "stage_scores": {c.name: c.value for c in bd.criteria},
        "llm": llm_stats,
    }


def _diagnose(
    overall_core: float,
    *,
    primary_core: float | None = None,
    gen_core: float | None = None,
) -> tuple[str, str]:
    if primary_core is not None and gen_core is not None:
        gap = primary_core - gen_core
        if gap > 0.15:
            return (
                "OVERFITTING / GENERALIZATION GAP",
                f"Primary core={primary_core*100:.1f}% vs Generalization core={gen_core*100:.1f}% (gap={gap*100:+.1f}pp). Model may be relying on preset/seed memorization.",
            )
    if overall_core > 0.70:
        return (
            "TOO EASY / SATURATED",
            "Tighten independent mission factors or evaluate harder primary presets (partial_map, unmapped_explore, tight_resources).",
        )
    if overall_core < 0.05:
        return (
            "LOW PASS RATE",
            "Inspect per-preset, per-factor, and per-rubric breakdowns to separate reasoning failures from tight resource limits.",
        )
    if 0.30 <= overall_core <= 0.65:
        return (
            "SWEET SPOT",
            "Balanced RL signal across frozen held-out presets and unseen missions.",
        )
    return (
        "MIXED",
        f"Overall core pass={overall_core*100:.1f}%; inspect per-preset and per-family breakdowns.",
    )


def _job_from_record(
    key: tuple[str, str, int],
    rec: dict[str, Any],
    *,
    primary_lookup: dict[tuple[str, int], EvalEpisodeSpec],
    max_steps: int,
    default_task: str,
) -> EvalEpisodeSpec:
    split_k, preset_k, seed_k = key
    if split_k == "primary" and (preset_k, seed_k) in primary_lookup:
        return primary_lookup[(preset_k, seed_k)]
    fac = rec.get("factors") if isinstance(rec.get("factors"), dict) else {}
    cfg_kw: dict[str, Any] = dict(
        task_family=str(rec.get("task_family", default_task)),
        max_steps=max_steps,
        randomize_factors=False,
    )
    for fk in (
        "map_knowledge",
        "facility_size",
        "battery",
        "sensor_fault_probability",
        "mission_deadline",
        "inspection_targets",
        "document_noise",
        "traffic_density",
    ):
        if fk in fac:
            cfg_kw[fk] = fac[fk]
    return EvalEpisodeSpec(split=split_k, preset=preset_k, seed=seed_k, config=EnvConfig(**cfg_kw))  # type: ignore[arg-type]


def _load_resume_plan(
    log_path: Path,
    args: argparse.Namespace,
) -> tuple[
    list[EvalEpisodeSpec],
    dict[tuple[str, str, int], list[dict[str, Any]]],
    list[dict[str, Any]],
    str,
    int | None,
    str,
]:
    """Parse an existing eval JSONL and build exact-step resume jobs for errored, interrupted, and unstarted episodes."""
    rows = read_jsonl(log_path)
    start_rec = next((r for r in rows if r.get("event") == "eval_start"), {})
    args.provider = str(start_rec.get("provider", args.provider))
    args.model = str(start_rec.get("model", args.model))
    args.suite = str(start_rec.get("suite", args.suite))
    args.max_steps = int(start_rec.get("max_steps", args.max_steps))
    args.compact_step = int(start_rec.get("compact_step", args.compact_step))
    args.compact_interval = int(start_rec.get("compact_interval", args.compact_interval))
    args.compact_recent = int(start_rec.get("compact_recent", args.compact_recent))
    args.task = str(start_rec.get("task", args.task))
    if "use_native_tools" in start_rec:
        args.no_native_tools = not bool(start_rec["use_native_tools"])
    gen_seed_used = start_rec.get("gen_seed")

    latest_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    steps_by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    sample_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}

    for r in rows:
        ev = r.get("event")
        if ev == "ep_step" and "seed" in r:
            key = (str(r.get("split", "custom")), str(r.get("preset", "custom")), int(r["seed"]))
            sample_by_key[key] = r
            step_num = int(r.get("step", 0))
            if step_num == 1:
                steps_by_key[key] = [r]
            else:
                cur = steps_by_key.setdefault(key, [])
                if step_num == len(cur) + 1:
                    cur.append(r)
        elif ev is None and "seed" in r:
            key = (str(r.get("split", "custom")), str(r.get("preset", "custom")), int(r["seed"]))
            latest_by_key[key] = r
            sample_by_key[key] = r

    primary_lookup: dict[tuple[str, int], EvalEpisodeSpec] = {
        (j.preset, j.seed): j
        for j in build_primary_suite(max_steps=args.max_steps, task_family=args.task)
    }

    # Reconstruct full expected job list so interrupted runs also pick up unstarted episodes.
    expected_fp = str(start_rec.get("suite_fingerprint") or "")
    total_expected_start = int(start_rec.get("total_episodes") or 0)
    all_jobs: list[EvalEpisodeSpec] = []

    saved_presets = start_rec.get("presets")
    saved_limit = start_rec.get("limit_per_preset")
    if args.suite in ("primary", "both"):
        if saved_presets is not None or saved_limit is not None:
            all_jobs.extend(
                build_primary_suite(
                    presets=list(saved_presets) if saved_presets else None,
                    max_per_preset=int(saved_limit) if saved_limit is not None else None,
                    max_steps=args.max_steps,
                    task_family=args.task,
                )
            )
        elif args.suite == "primary" and total_expected_start > 0:
            seen_presets = sorted({k[1] for k in sample_by_key if k[0] == "primary"})
            candidates: list[list[EvalEpisodeSpec]] = []
            if seen_presets and total_expected_start % len(seen_presets) == 0:
                candidates.append(
                    build_primary_suite(
                        presets=seen_presets,
                        max_per_preset=total_expected_start // len(seen_presets),
                        max_steps=args.max_steps,
                        task_family=args.task,
                    )
                )
            if total_expected_start % len(PRIMARY_PRESETS) == 0:
                candidates.append(
                    build_primary_suite(
                        presets=None,
                        max_per_preset=total_expected_start // len(PRIMARY_PRESETS),
                        max_steps=args.max_steps,
                        task_family=args.task,
                    )
                )
            for cand in candidates:
                if not expected_fp or suite_fingerprint(cand) == expected_fp:
                    all_jobs.extend(cand)
                    break

    if args.suite in ("generalization", "both") and gen_seed_used is not None:
        gen_n = int(start_rec.get("gen_episodes") or (total_expected_start - len(all_jobs)) or 0)
        if gen_n > 0:
            gen_jobs, _ = build_generalization_suite(
                episodes=gen_n,
                gen_seed=int(gen_seed_used),
                max_steps=args.max_steps,
                task_family=args.task,
            )
            all_jobs.extend(gen_jobs)

    if args.suite == "custom" and isinstance(start_rec.get("config"), dict):
        scfg = start_rec["config"]
        c_start = int(scfg.get("seed_start", 0))
        c_eps = int(scfg.get("episodes", total_expected_start or 0))
        c_layouts = [s.strip() for s in str(scfg.get("layout_styles", "")).split(",") if s.strip()]
        for i in range(c_eps):
            seed = c_start + i
            base_cfg = EnvConfig(
                task_family=args.task,  # type: ignore[arg-type]
                max_steps=args.max_steps,
                map_knowledge=scfg.get("map_knowledge", "full"),
                facility_size=int(scfg.get("facility_size", 8)),
                battery=float(scfg.get("battery", 95.0)),
                sensor_fault_probability=float(scfg.get("sensor_fault_prob", 0.35)),
                mission_deadline=float(scfg.get("mission_deadline", 300.0)),
                inspection_targets=int(scfg.get("inspection_targets", 2)),
                document_noise=float(scfg.get("document_noise", 0.35)),
                traffic_density=float(scfg.get("traffic_density", 0.50)),
                randomize_factors=bool(scfg.get("randomize_factors", False)),
            )
            if c_layouts:
                for lay in c_layouts:
                    all_jobs.append(
                        EvalEpisodeSpec(
                            split="custom",
                            preset=f"custom__{lay}",
                            seed=seed,
                            config=base_cfg.model_copy(update={"layout_style": lay}),
                        )
                    )
            else:
                all_jobs.append(EvalEpisodeSpec(split="custom", preset="custom", seed=seed, config=base_cfg))

    # Ensure every episode seen in the log is covered even for custom/legacy logs.
    seen_job_keys = {(j.split, j.preset, j.seed) for j in all_jobs}
    for key in sorted(set(latest_by_key) | set(steps_by_key)):
        if key not in seen_job_keys:
            rec = latest_by_key.get(key) or sample_by_key.get(key) or {}
            all_jobs.append(
                _job_from_record(
                    key,
                    rec,
                    primary_lookup=primary_lookup,
                    max_steps=args.max_steps,
                    default_task=args.task,
                )
            )
            seen_job_keys.add(key)

    prior_results: list[dict[str, Any]] = []
    jobs: list[EvalEpisodeSpec] = []
    resume_steps_by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}

    for job in all_jobs:
        key = (job.split, job.preset, job.seed)
        rec = latest_by_key.get(key)
        if rec is not None and "error" not in rec:
            prior_results.append(rec)
            continue
        jobs.append(job)
        resume_steps_by_key[key] = list(steps_by_key.get(key, []))

    fp = expected_fp or suite_fingerprint(all_jobs)
    step_summary = ", ".join(
        f"{j.seed}@{len(resume_steps_by_key[(j.split, j.preset, j.seed)])}"
        for j in jobs
    )
    factors_str = (
        f"resuming {len(jobs)} episode(s) [{step_summary}]; keeping {len(prior_results)} completed"
        if jobs
        else f"all {len(prior_results)} episodes already completed"
    )
    return jobs, resume_steps_by_key, prior_results, fp, gen_seed_used, factors_str


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate LLM on Primary (frozen held-out presets), Generalization (unseen random missions), or Custom factors."
    )
    parser.add_argument("--provider", choices=tuple(p.value for p in LLMProvider), default=LLMProvider.OPENROUTER.value)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--suite",
        choices=("primary", "generalization", "both", "custom"),
        default="primary",
        help="primary=frozen held-out presets; generalization=fresh unseen randomized missions; both=primary+generalization gap check; custom=manual flags.",
    )
    parser.add_argument(
        "--presets",
        default="",
        help=f"Comma-separated primary presets (default all: {','.join(PRIMARY_PRESETS.keys())}).",
    )
    parser.add_argument(
        "--limit-per-preset",
        type=int,
        default=None,
        help="Optional cap on frozen seeds per primary preset (default: all 12 held-out seeds/preset).",
    )
    parser.add_argument(
        "--gen-episodes",
        type=int,
        default=12,
        help="Number of fresh unseen missions for generalization / both suites.",
    )
    parser.add_argument(
        "--gen-seed",
        type=int,
        default=None,
        help="Optional seed for generalization mission generator (defaults to fresh OS entropy).",
    )
    parser.add_argument("--episodes", type=int, default=6, help="Episodes for --suite custom (default 6).")
    parser.add_argument("--seed-start", type=int, default=0, help="Start seed for --suite custom.")
    add_compaction_args(parser)
    parser.set_defaults(
        compact_step=CANONICAL_COMPACT_STEP,
        compact_interval=CANONICAL_COMPACT_INTERVAL,
        compact_recent=CANONICAL_COMPACT_RECENT,
    )
    parser.add_argument("--max-steps", type=int, default=CANONICAL_MAX_STEPS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=5, help="Emit live step heartbeat every N steps.")
    parser.add_argument("--task", default="auto")
    parser.add_argument("--map-knowledge", choices=("full", "partial", "unmapped"), default="full")
    parser.add_argument("--facility-size", type=int, default=8)
    parser.add_argument("--battery", type=float, default=95.0)
    parser.add_argument("--sensor-fault-prob", type=float, default=0.35)
    parser.add_argument("--mission-deadline", type=float, default=300.0)
    parser.add_argument("--inspection-targets", type=int, default=2)
    parser.add_argument("--document-noise", type=float, default=0.35)
    parser.add_argument("--traffic-density", type=float, default=0.50)
    parser.add_argument(
        "--layout-styles",
        default="",
        help="Optional comma-separated layout styles (e.g. 'rounded_rotunda,vertical_mezzanine') to run every job across.",
    )
    parser.add_argument("--randomize-factors", action="store_true", help="Randomize factors per seed in --suite custom.")
    parser.add_argument("--no-native-tools", action="store_true", help="Use JSON-prompt tool calling instead of provider native tool_calls.")
    parser.add_argument("--resume", default=None, help="Resume an existing JSONL eval log, re-running only errored episodes and appending results.")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()

    configure_logging("WARNING")
    if not args.model:
        args.model = default_model_for_provider(LLMProvider(args.provider))
    preset_list = [p.strip() for p in args.presets.split(",") if p.strip()] or None
    jobs: list[EvalEpisodeSpec] = []
    resume_steps_by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    prior_results: list[dict[str, Any]] = []
    gen_seed_used: int | None = None
    resume_mode = bool(args.resume)

    if resume_mode:
        log_path = Path(args.resume)
        if not log_path.is_file():
            raise FileNotFoundError(f"Resume log not found: {log_path}")
        jobs, resume_steps_by_key, prior_results, fp, gen_seed_used, factors_str = _load_resume_plan(
            log_path, args
        )
        if not jobs:
            console.print(
                f"[bold green]Nothing to resume in {log_path} ({len(prior_results)} episodes already completed without errors).[/bold green]"
            )
            return 0
    else:
        if args.suite in ("primary", "both"):
            jobs.extend(
                build_primary_suite(
                    presets=preset_list,
                    max_per_preset=args.limit_per_preset,
                    max_steps=args.max_steps,
                    task_family=args.task,
                )
            )
        if args.suite in ("generalization", "both"):
            gen_jobs, gen_seed_used = build_generalization_suite(
                episodes=args.gen_episodes,
                gen_seed=args.gen_seed,
                max_steps=args.max_steps,
                task_family=args.task,
            )
            jobs.extend(gen_jobs)
        if args.suite == "custom":
            base_cfg = EnvConfig(
                task_family=args.task,  # type: ignore[arg-type]
                max_steps=args.max_steps,
                map_knowledge=args.map_knowledge,  # type: ignore[arg-type]
                facility_size=args.facility_size,
                battery=args.battery,
                sensor_fault_probability=args.sensor_fault_prob,
                mission_deadline=args.mission_deadline,
                inspection_targets=args.inspection_targets,
                document_noise=args.document_noise,
                traffic_density=args.traffic_density,
                randomize_factors=args.randomize_factors,
            )
            for s in range(args.seed_start, args.seed_start + args.episodes):
                jobs.append(EvalEpisodeSpec(split="custom", preset="custom", seed=s, config=base_cfg.resolve_for_seed(s)))

        layout_styles = [ls.strip() for ls in args.layout_styles.split(",") if ls.strip()]
        if layout_styles:
            multi_preset = len({j.preset for j in jobs}) > 1
            expanded: list[EvalEpisodeSpec] = []
            for ls in layout_styles:
                for j in jobs:
                    new_preset = f"{j.preset}:{ls}" if multi_preset else ls
                    expanded.append(
                        EvalEpisodeSpec(
                            split=j.split,
                            preset=new_preset,
                            seed=j.seed,
                            config=j.config.model_copy(update={"layout_style": ls}),
                        )
                    )
            jobs = expanded

        fp = suite_fingerprint(jobs)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log_dir = Path(args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"eval_{args.suite}_{args.provider}_{args.model.replace('/', '_').replace(':', '_')}_{ts}.jsonl"

        if args.suite == "primary":
            p_names = sorted({j.preset for j in jobs})
            factors_str = f"frozen presets=({', '.join(p_names)}) (held-out seeds)"
        elif args.suite == "generalization":
            factors_str = f"unseen randomized missions (gen_seed={gen_seed_used}, n={len(jobs)})"
        elif args.suite == "both":
            p_n = sum(1 for j in jobs if j.split == "primary")
            g_n = sum(1 for j in jobs if j.split == "generalization")
            factors_str = f"primary(n={p_n}, frozen held-out) + generalization(n={g_n}, unseen gen_seed={gen_seed_used})"
        else:
            factors_str = (
                "custom randomized per seed"
                if args.randomize_factors
                else (
                    f"map={args.map_knowledge}  size={args.facility_size}  batt={args.battery:.0f}  "
                    f"fault_p={args.sensor_fault_prob:.2f}  dl={args.mission_deadline:.0f}s  "
                    f"targets={args.inspection_targets}  noise={args.document_noise:.2f}  traffic={args.traffic_density:.2f}"
                )
            )

    total_expected = len(prior_results) + len(jobs)
    render_eval_header(
        provider=args.provider,
        model=args.model,
        suite=args.suite,
        fingerprint=fp,
        total_episodes=total_expected,
        seed_start=args.seed_start if (args.suite == "custom" and not resume_mode) else None,
        max_steps=args.max_steps,
        workers=args.workers,
        task=args.task,
        factors_str=factors_str,
        log_path=str(log_path),
    )

    results: list[dict[str, Any]] = list(prior_results)
    file_mode = "a" if resume_mode else "w"
    with log_path.open(file_mode, encoding="utf-8") as fh:
        if not resume_mode:
            fh.write(
                json.dumps(
                    {
                        "event": "eval_start",
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "suite": args.suite,
                        "suite_fingerprint": fp,
                        "presets": preset_list,
                        "limit_per_preset": args.limit_per_preset,
                        "gen_episodes": args.gen_episodes if args.suite in ("generalization", "both") else None,
                        "gen_seed": gen_seed_used,
                        "provider": args.provider,
                        "model": args.model,
                        "total_episodes": len(jobs),
                        "max_steps": args.max_steps,
                        "workers": args.workers,
                        "compact_step": args.compact_step,
                        "compact_interval": args.compact_interval,
                        "compact_recent": args.compact_recent,
                        "use_native_tools": not args.no_native_tools,
                        "task": args.task,
                        "config": vars(args),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            fh.flush()
        io_lock = threading.Lock()

        def _emit_step(evt: dict[str, Any]) -> None:
            with io_lock:
                fh.write(json.dumps(evt, sort_keys=True) + "\n")
                fh.flush()

        def _emit_progress(evt: dict[str, Any]) -> None:
            with io_lock:
                fh.write(json.dumps(evt, sort_keys=True) + "\n")
                fh.flush()
                render_eval_progress(evt)

        policy = policy_from_args(args)
        use_native_tools = not bool(getattr(args, "no_native_tools", False))
        daily_quota_hit = False
        if args.workers <= 1:
            for job in jobs:
                key = (job.split, job.preset, job.seed)
                rec = _run_episode(
                    provider=args.provider,
                    model=args.model,
                    job=job,
                    progress_every=args.progress_every,
                    context_policy=policy,
                    use_native_tools=use_native_tools,
                    resume_steps=resume_steps_by_key.get(key) or None,
                    on_progress=_emit_progress,
                    on_step=_emit_step,
                )
                results.append(rec)
                with io_lock:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")
                    fh.flush()
                    render_eval_episode(rec, len(results), total_expected)
                    render_eval_running_metrics(results)
                if rec.get("error_kind") == "daily_quota":
                    daily_quota_hit = True
                    console.print(
                        "[bold red]Daily/account quota exhausted on all keys — stopping eval early (safe to --resume later).[/bold red]"
                    )
                    break
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(
                        _run_episode,
                        provider=args.provider,
                        model=args.model,
                        job=job,
                        progress_every=args.progress_every,
                        context_policy=policy,
                        use_native_tools=use_native_tools,
                        resume_steps=resume_steps_by_key.get((job.split, job.preset, job.seed)) or None,
                        on_progress=_emit_progress,
                        on_step=_emit_step,
                    ): job
                    for job in jobs
                }
                for fut in as_completed(futs):
                    if fut.cancelled():
                        continue
                    rec = fut.result()
                    results.append(rec)
                    with io_lock:
                        fh.write(json.dumps(rec, sort_keys=True) + "\n")
                        fh.flush()
                        render_eval_episode(rec, len(results), total_expected)
                        render_eval_running_metrics(results)
                    if rec.get("error_kind") == "daily_quota" and not daily_quota_hit:
                        daily_quota_hit = True
                        for pending_fut in futs:
                            pending_fut.cancel()
                        console.print(
                            "[bold red]Daily/account quota exhausted on all keys — cancelling pending episodes (safe to --resume later).[/bold red]"
                        )

    results.sort(key=lambda r: (str(r.get("split", "")), str(r.get("preset", "")), int(r["seed"])))
    preset_core = render_eval_summary_table(
        results,
        group_by="preset",
        title="Summary by Preset / Split (All Attempted Episodes in Denominator)",
    )
    fam_core = render_eval_summary_table(
        results,
        group_by="task_family",
        title="Summary by Task Family (All Attempted Episodes in Denominator)",
    )
    split_core: dict[str, float] = {}
    for sp in ("primary", "generalization"):
        sub = [r for r in results if r.get("split") == sp]
        if sub:
            ok_sub = [r for r in sub if "error" not in r]
            split_core[sp] = sum(1 for r in ok_sub if r.get("core_pass")) / len(sub)

    overall_core = fam_core.get("overall", 0.0)
    prim_c = split_core.get("primary")
    gen_c = split_core.get("generalization")
    gen_gap = round(prim_c - gen_c, 4) if (prim_c is not None and gen_c is not None) else None
    diag, action = _diagnose(overall_core, primary_core=prim_c, gen_core=gen_c)
    gap_line = (
        f"\nGeneralization Gap (primary - generalization): {gen_gap * 100:+.1f}pp "
        f"(primary={prim_c * 100:.1f}%, generalization={gen_c * 100:.1f}%)"
        if gen_gap is not None and prim_c is not None and gen_c is not None
        else ""
    )
    console.print(Panel.fit(f"[bold yellow]Diagnosis: {diag}[/bold yellow]\n{action}{gap_line}", border_style="yellow"))
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "event": "eval_summary",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "suite": args.suite,
                    "suite_fingerprint": fp,
                    "overall_core_pass": round(overall_core, 4),
                    "split_core_pass": {k: round(v, 4) for k, v in split_core.items()},
                    "generalization_gap": gen_gap,
                    "preset_core_pass": {k: round(v, 4) for k, v in preset_core.items() if k != "overall"},
                    "family_core_pass": {k: round(v, 4) for k, v in fam_core.items() if k != "overall"},
                    "diagnosis": diag,
                    "action": action,
                },
                sort_keys=True,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
