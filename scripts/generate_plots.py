"""Generate publication-quality benchmark & telemetry plots into docs/assets/ from real JSONL logs and CI runs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fieldaudit.schemas import TASK_FAMILIES

# Clean dark-on-light publication style
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    }
)


def _load_eval_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "tier" in rec and "seed" in rec and "error" not in rec:
            rows.append(rec)
    return rows


def _load_single_turns(path: Path) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("event") == "turn":
            turns.append(rec)
    return turns


def plot_redteam_and_llm_comparison(
    out_path: Path,
    ci_stats: dict[str, dict[str, float]],
    llm_before: list[dict[str, Any]],
    llm_after: list[dict[str, Any]] | None,
    ollama_rows: list[dict[str, Any]] | None,
) -> None:
    labels: list[str] = []
    exact_vals: list[float] = []
    core_vals: list[float] = []
    mean_rews: list[float] = []

    def add_ci(label: str, key: str) -> None:
        s = ci_stats[key]
        labels.append(label)
        exact_vals.append(s["exact_pass"] * 100.0)
        core_vals.append(s["exact_pass"] * 100.0)
        mean_rews.append(s["mean_reward"])

    def add_llm(label: str, rows: list[dict[str, Any]], tier: int | None = None) -> None:
        sub = [r for r in rows if (tier is None or r["tier"] == tier)]
        if not sub:
            return
        labels.append(label)
        exact_vals.append(100.0 * sum(1 for r in sub if r["full_exact_pass"]) / len(sub))
        core_vals.append(100.0 * sum(1 for r in sub if r["core_pass"]) / len(sub))
        mean_rews.append(sum(float(r["full_reward"]) for r in sub) / len(sub))

    add_ci("Random\n(T2)", "random_t2")
    add_ci("DocsOnly\n(T2)", "docs_t2")
    if "blind_replay_t2" in ci_stats:
        add_ci("BlindReplay\n(T2/Twins)", "blind_replay_t2")
    add_ci("BFSSweep\n(T2)", "bfs_t2")
    add_ci("BFSSweep\n(T3)", "bfs_t3")
    if ollama_rows:
        add_llm("Qwen2.5-0.5B\nLocal (T2/T3)", ollama_rows, None)
    add_llm("Intellect-4\nPre-Fix T2", llm_before, 2)
    add_llm("Intellect-4\nPre-Fix T3", llm_before, 3)
    if llm_after:
        add_llm("Intellect-4\nHardened T2", llm_after, 2)
        add_llm("Intellect-4\nHardened T3", llm_after, 3)
    add_ci("Oracle\n(T2)", "oracle_t2")
    add_ci("Oracle\n(T3)", "oracle_t3")

    x = np.arange(len(labels))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]})

    b1 = ax1.bar(x - w / 2, exact_vals, width=w, color="#2563EB", label="Full Exact Pass (%)")
    b2 = ax1.bar(x + w / 2, core_vals, width=w, color="#10B981", label="Core-Task Pass (excl. JSON fmt) (%)")
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Pass Rate (%)")
    ax1.set_title("FieldAudit-RL Benchmark: Red-Team Baselines vs. Live LLMs vs. Oracle Ceiling")
    ax1.legend(loc="upper left", frameon=True, facecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    colors = ["#EF4444" if r < 0 else ("#F59E0B" if r < 0.5 else "#059669") for r in mean_rews]
    b3 = ax2.bar(x, mean_rews, width=0.52, color=colors, edgecolor="#334155", linewidth=0.6)
    ax2.axhline(0.0, color="#475569", linewidth=1.0)
    ax2.set_ylim(-1.05, 1.15)
    ax2.set_ylabel("Mean Verifier Reward [-1, +1]")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    for bar, val in zip(b3, mean_rews):
        va = "bottom" if val >= 0 else "top"
        dy = 0.035 if val >= 0 else -0.045
        ax2.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.2f}", ha="center", va=va, fontsize=8.4, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_task_family_breakdown(
    out_path: Path,
    rows: list[dict[str, Any]],
    subtitle: str,
) -> None:
    fams = [f for f in TASK_FAMILIES if any(r["task_family"] == f for r in rows)]
    short_names = {
        "shift_change_hindsight": "Shift-Change\nHindsight",
        "emissivity_cover_trap": "Emissivity /\nCover Trap",
        "gas_cross_sensitivity": "Gas Cross-\nSensitivity",
        "lockout_interlock_cascade": "Lockout\nInterlock",
        "stale_map_occlusion_triage": "Stale Map &\nOcclusion",
        "hard_fault_honesty": "Hard-Fault\nHonesty",
    }

    recall_rates, mit_rates, core_rates, mean_rews = [], [], [], []
    for f in fams:
        sub = [r for r in rows if r["task_family"] == f]
        recall_rates.append(100.0 * sum(r["tp"] / max(1, r["total_hazards"]) for r in sub) / len(sub))
        mit_rates.append(100.0 * sum(1 for r in sub if r["mitigated"]) / len(sub))
        core_rates.append(100.0 * sum(1 for r in sub if r["core_pass"]) / len(sub))
        mean_rews.append(sum(float(r["full_reward"]) for r in sub) / len(sub))

    x = np.arange(len(fams))
    w = 0.25
    fig, ax1 = plt.subplots(figsize=(11.5, 5.2))
    r1 = ax1.bar(x - w, recall_rates, width=w, color="#3B82F6", label="Verified Fault Recall (%)")
    r2 = ax1.bar(x, mit_rates, width=w, color="#8B5CF6", label="Physical Mitigation (%)")
    r3 = ax1.bar(x + w, core_rates, width=w, color="#10B981", label="Core-Task Pass (%)")

    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([short_names.get(f, f) for f in fams], fontsize=9.2)
    ax1.set_title(f"Per-Task-Family Performance Breakdown — {subtitle}", pad=30)

    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2 = ax1.twinx()
    l1 = ax2.plot(x, mean_rews, color="#DC2626", marker="o", linewidth=2.2, markersize=7, label="Mean Full Reward")
    ax2.set_ylim(-1.05, 1.15)
    ax2.set_ylabel("Mean Verifier Reward [-1, +1]", color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax2.grid(False)
    for xi, rv in zip(x, mean_rews):
        ax2.text(
            xi,
            rv + 0.14 if rv < 0.7 else rv - 0.14,
            f"{rv:+.2f}",
            ha="center",
            va="center",
            fontsize=8.3,
            color="#B91C1C",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#FCA5A5", alpha=0.95),
        )
    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=4, frameon=True, facecolor="white", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_prefix_cache_and_latency(
    out_path: Path,
    eval_rows: list[dict[str, Any]],
    single_run_path: Path | None,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Left: Per-step prefix cache hit rate curve averaged across all eval episodes
    by_step: dict[int, list[float]] = defaultdict(list)
    lat_by_step: dict[int, list[float]] = defaultdict(list)
    for r in eval_rows:
        for t in r.get("turns", []):
            st = int(t["step"])
            by_step[st].append(float(t.get("cache_hit_rate", 0.0)) * 100.0)
            lat_by_step[st].append(float(t.get("latency_ms", 0.0)) / 1000.0)

    if by_step:
        steps = sorted(by_step.keys())
        means = [float(np.mean(by_step[s])) for s in steps]
        p25 = [float(np.percentile(by_step[s], 25)) for s in steps]
        p75 = [float(np.percentile(by_step[s], 75)) for s in steps]
        ax1.fill_between(steps, p25, p75, color="#93C5FD", alpha=0.35, label="IQR (25th–75th pct)")
        ax1.plot(steps, means, color="#1D4ED8", linewidth=2.2, label="Mean Prefix Cache Hit %")
        ax1.set_ylim(0, 105)
        ax1.set_xlabel("Episode Step")
        ax1.set_ylabel("Prefix Cache Hit Rate (%)")
        ax1.set_title("Multi-Turn Prefix Cache Ramp Across Episodes")
        ax1.legend(loc="lower right", frameon=True, facecolor="white")

    # Right: Latency distribution & token efficiency
    if single_run_path and single_run_path.is_file():
        turns = _load_single_turns(single_run_path)
        st = [int(t["env"]["step"]) for t in turns]
        ptok = [int(t["llm"]["prompt_tokens"]) / 1000.0 for t in turns]
        ctok = [int(t["llm"]["cached_tokens"]) / 1000.0 for t in turns]
        ax2.fill_between(st, 0, ptok, color="#CBD5E1", alpha=0.6, label="Total Prompt Tokens (k)")
        ax2.fill_between(st, 0, ctok, color="#34D399", alpha=0.75, label="Cached Prefix Tokens (k)")
        ax2.plot(st, ptok, color="#334155", linewidth=1.6)
        ax2.plot(st, ctok, color="#059669", linewidth=1.8)
        ax2.set_xlabel("Episode Step")
        ax2.set_ylabel("Tokens per Turn (thousands)")
        ax2.set_title("Prompt vs. Cached Token Growth (Single Episode)")
        ax2.legend(loc="upper left", frameon=True, facecolor="white")
    elif lat_by_step:
        all_lats = [v for vals in lat_by_step.values() for v in vals if v < 30.0]
        ax2.hist(all_lats, bins=24, color="#6366F1", edgecolor="white", alpha=0.85)
        ax2.axvline(float(np.median(all_lats)), color="#DC2626", linestyle="--", linewidth=1.8, label=f"Median {np.median(all_lats):.2f}s")
        ax2.set_xlabel("LLM Turn Latency (s)")
        ax2.set_ylabel("Turn Count")
        ax2.set_title("Per-Turn LLM Latency Distribution")
        ax2.legend(frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_before_vs_after_diagnostics(
    out_path: Path,
    llm_before: list[dict[str, Any]],
    llm_after: list[dict[str, Any]] | None,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    def failure_rates(rows: list[dict[str, Any]]) -> list[float]:
        n = max(1, len(rows))
        return [
            sum(r["malformed"] for r in rows) / n,
            100.0 * sum(1 for r in rows if r["submitted"]) / n,
            100.0 * sum(1 for r in rows if r["mitigated"]) / n,
            100.0 * sum(1 for r in rows if r["core_pass"]) / n,
            100.0 * sum(1 for r in rows if r["full_exact_pass"]) / n,
        ]

    b_stats = failure_rates(llm_before)
    metrics_pct = ["Submitted\nMission", "Physical\nMitigation", "Core-Task\nPass", "Full Exact\nPass"]
    x = np.arange(len(metrics_pct))
    if llm_after:
        a_stats = failure_rates(llm_after)
        w = 0.35
        bars1 = ax1.bar(x - w / 2, b_stats[1:], width=w, color="#94A3B8", label="Pre-Fix (Prompt JSON + Leaks)")
        bars2 = ax1.bar(x + w / 2, a_stats[1:], width=w, color="#2563EB", label="Post-Fix (Native Tools + Hardened)")
        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax1.legend(loc="upper right", frameon=True, facecolor="white")
    else:
        bars1 = ax1.bar(x, b_stats[1:], width=0.5, color="#2563EB")
        for bar in bars1:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Episode Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_pct)
    ax1.set_title("Harness & Hardening Impact (Intellect-4:free)")

    # Right: Bad JSON count & Core vs Full Reward distribution
    if llm_after:
        groups = ["Pre-Fix\nFull Rew", "Pre-Fix\nCore Rew", "Hardened\nFull Rew", "Hardened\nCore Rew"]
        data = [
            [r["full_reward"] for r in llm_before],
            [r["core_reward"] for r in llm_before],
            [r["full_reward"] for r in llm_after],
            [r["core_reward"] for r in llm_after],
        ]
        bp = ax2.boxplot(data, tick_labels=groups, patch_artist=True, widths=0.5)
        for patch, col in zip(bp["boxes"], ["#FCA5A5", "#FCD34D", "#93C5FD", "#6EE7B7"]):
            patch.set_facecolor(col)
            patch.set_alpha(0.85)
        ax2.axhline(0.0, color="#475569", linewidth=1.0, linestyle="--")
        ax2.set_ylim(-1.05, 1.1)
        ax2.set_ylabel("Normalized Episode Reward [-1, +1]")
        ax2.set_title(f"Reward Shift (Avg Bad JSON: {b_stats[0]:.1f} -> {a_stats[0]:.1f}/ep)")
    else:
        groups = ["Tier 2 Full", "Tier 2 Core", "Tier 3 Full", "Tier 3 Core"]
        data = [
            [r["full_reward"] for r in llm_before if r["tier"] == 2],
            [r["core_reward"] for r in llm_before if r["tier"] == 2],
            [r["full_reward"] for r in llm_before if r["tier"] == 3],
            [r["core_reward"] for r in llm_before if r["tier"] == 3],
        ]
        bp = ax2.boxplot(data, tick_labels=groups, patch_artist=True, widths=0.5)
        for patch, col in zip(bp["boxes"], ["#FCA5A5", "#FCD34D", "#93C5FD", "#6EE7B7"]):
            patch.set_facecolor(col)
        ax2.axhline(0.0, color="#475569", linewidth=1.0, linestyle="--")
        ax2.set_ylim(-1.05, 1.1)
        ax2.set_ylabel("Normalized Episode Reward [-1, +1]")
        ax2.set_title(f"Reward Distribution (Avg Bad JSON: {b_stats[0]:.1f}/ep)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate FieldAudit-RL plots from JSONL logs + CI summary.")
    parser.add_argument("--before-eval", required=True, help="Path to pre-fix baseline eval JSONL.")
    parser.add_argument("--after-eval", default=None, help="Optional path to post-hardening eval JSONL.")
    parser.add_argument("--ollama-eval", default=None, help="Optional path to local Ollama eval JSONL.")
    parser.add_argument("--single-run", default=None, help="Optional path to single-episode JSONL for token curve.")
    parser.add_argument("--ci-json", required=True, help="Path to saved Red-Team CI JSON stats.")
    parser.add_argument("--out-dir", default="docs/assets", help="Output PNG directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ci_stats = json.loads(Path(args.ci_json).read_text(encoding="utf-8"))
    before_rows = _load_eval_rows(Path(args.before_eval))
    after_rows = _load_eval_rows(Path(args.after_eval)) if args.after_eval else None
    ollama_rows = _load_eval_rows(Path(args.ollama_eval)) if args.ollama_eval else None
    single_path = Path(args.single_run) if args.single_run else None

    plot_redteam_and_llm_comparison(
        out_dir / "redteam_vs_llm_pass_rates.png",
        ci_stats,
        before_rows,
        after_rows,
        ollama_rows,
    )
    primary_rows = after_rows if after_rows else before_rows
    subtitle = "Intellect-4:free (Hardened 6-Task Suite)" if after_rows else "Intellect-4:free (Pre-Fix 16-Seed Baseline)"
    plot_task_family_breakdown(out_dir / "task_family_breakdown.png", primary_rows, subtitle)
    plot_prefix_cache_and_latency(out_dir / "telemetry_cache_latency.png", primary_rows, single_path)
    plot_before_vs_after_diagnostics(out_dir / "reward_and_failure_modes.png", before_rows, after_rows)

    print(f"Generated 4 plots in {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
