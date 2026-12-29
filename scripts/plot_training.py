"""Plot Stage 2 SFT and Stage 3 GRPO training curves from versioned JSONL metrics logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _find_latest(paths: list[Path], pattern: str) -> Path | None:
    found: list[Path] = []
    for base in paths:
        if base.is_file():
            found.append(base)
        elif base.is_dir():
            found.extend(base.rglob(pattern))
    if not found:
        return None
    return max(found, key=lambda p: p.stat().st_mtime)


def plot_dashboard(
    *,
    sft_rows: list[dict[str, Any]],
    grpo_rows: list[dict[str, Any]],
    out_path: Path,
    title: str = "FieldAudit-RL Training Dashboard (T4 FP16 LoRA)",
) -> Path:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "xtick.color": "#9da7b3",
            "ytick.color": "#9da7b3",
            "text.color": "#e6edf3",
            "grid.color": "#262c36",
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
            "legend.facecolor": "#161b22",
            "legend.edgecolor": "#30363d",
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=150)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

    # Panel 1: SFT Loss & Grad Norm
    ax = axes[0, 0]
    if sft_rows:
        xs = [r["opt_step"] for r in sft_rows]
        losses = [r["loss"] for r in sft_rows]
        gns = [r["grad_norm"] for r in sft_rows]
        ax.plot(xs, losses, marker="o", color="#58a6ff", linewidth=2, label="SFT Loss")
        ax.set_ylabel("CE Loss", color="#58a6ff")
        ax2 = ax.twinx()
        ax2.plot(xs, gns, marker="s", linestyle="--", color="#f0883e", linewidth=1.6, label="Grad Norm")
        ax2.set_ylabel("Grad Norm", color="#f0883e")
        ax2.tick_params(axis="y", colors="#f0883e")
        ax.set_title(f"Stage 2 SFT ({sft_rows[0].get('run_id', '')})")
        ax.set_xlabel("SFT Opt Step")
        ax.grid(True)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No SFT metrics", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Stage 2 SFT")

    # Panel 2: SFT LR & VRAM
    ax = axes[0, 1]
    if sft_rows:
        xs = [r["opt_step"] for r in sft_rows]
        lrs = [r["lr"] * 1e5 for r in sft_rows]
        vrams = [r["vram_gb"] for r in sft_rows]
        ax.plot(xs, lrs, marker="o", color="#3fb950", linewidth=2, label="LR (×1e-5)")
        ax.set_ylabel("LR (×1e-5)", color="#3fb950")
        ax2 = ax.twinx()
        ax2.plot(xs, vrams, marker="^", linestyle=":", color="#bc8cff", linewidth=1.8, label="Peak VRAM (GB)")
        ax2.set_ylabel("VRAM (GB)", color="#bc8cff")
        ax2.set_ylim(0, 16)
        ax2.tick_params(axis="y", colors="#bc8cff")
        ax.set_title("Stage 2 SFT: Schedule & VRAM")
        ax.set_xlabel("SFT Opt Step")
        ax.grid(True)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No SFT metrics", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Stage 2 SFT: Schedule & VRAM")

    # Panel 3: GRPO Mean / Min / Max Reward
    ax = axes[0, 2]
    if grpo_rows:
        xs = [r.get("cum_episodes", r.get("rollout_iter", i + 1) * r.get("episodes", 8)) for i, r in enumerate(grpo_rows)]
        mean_r = [r["mean_reward"] for r in grpo_rows]
        min_r = [r["reward_min"] for r in grpo_rows]
        max_r = [r["reward_max"] for r in grpo_rows]
        ax.fill_between(xs, min_r, max_r, color="#58a6ff", alpha=0.22, label="Min–Max Spread")
        ax.plot(xs, mean_r, marker="o", color="#58a6ff", linewidth=2.2, label="Mean Reward")
        ax.axhline(0.0, color="#8b949e", linewidth=1, linestyle=":")
        ax.set_title(f"Stage 3 GRPO Reward ({grpo_rows[0].get('run_id', '')})")
        ax.set_xlabel("Cumulative Rollout Episodes")
        ax.set_ylabel("Reward")
        ax.set_ylim(-1.1, 1.1)
        ax.grid(True)
        ax.legend(loc="lower right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "GRPO step 1 in progress...", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Stage 3 GRPO Reward")

    # Panel 4: GRPO Pass Rates & Tool Quality
    ax = axes[1, 0]
    if grpo_rows:
        xs = [r.get("cum_episodes", r.get("rollout_iter", i + 1) * r.get("episodes", 8)) for i, r in enumerate(grpo_rows)]
        exact = [r["exact_pass_rate"] * 100.0 for r in grpo_rows]
        core = [r["core_pass_rate"] * 100.0 for r in grpo_rows]
        malf = [r.get("malformed_calls", 0) / max(1, r.get("episodes", 1)) for r in grpo_rows]
        ax.plot(xs, exact, marker="o", color="#3fb950", linewidth=2, label="Exact Pass %")
        ax.plot(xs, core, marker="s", color="#58a6ff", linewidth=1.8, linestyle="--", label="Core Pass %")
        ax.set_ylabel("Pass Rate (%)")
        ax.set_ylim(-5, 105)
        ax2 = ax.twinx()
        ax2.plot(xs, malf, marker="x", color="#f85149", linewidth=1.6, label="Malformed/ep")
        ax2.set_ylabel("Malformed Calls / ep", color="#f85149")
        ax2.tick_params(axis="y", colors="#f85149")
        ax.set_title("GRPO Pass Rates & Malformed Calls")
        ax.set_xlabel("Cumulative Rollout Episodes")
        ax.grid(True)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)
    else:
        ax.text(0.5, 0.5, "GRPO step 1 in progress...", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("GRPO Pass Rates & Malformed Calls")

    # Panel 5: GRPO Policy Loss, KL, Grad Norm
    ax = axes[1, 1]
    if grpo_rows:
        xs = [r.get("rollout_iter", i + 1) for i, r in enumerate(grpo_rows)]
        loss = [r.get("loss", 0.0) for r in grpo_rows]
        kl = [r.get("approx_kl", 0.0) for r in grpo_rows]
        gn = [r.get("grad_norm", 0.0) for r in grpo_rows]
        ax.plot(xs, loss, marker="o", color="#d29922", linewidth=2, label="PG Loss")
        ax.plot(xs, kl, marker="^", color="#bc8cff", linewidth=1.6, label="Approx KL")
        ax.plot(xs, gn, marker="s", color="#f0883e", linewidth=1.6, linestyle="--", label="Grad Norm")
        ax.set_title("GRPO Optimization Health")
        ax.set_xlabel("Rollout Iteration")
        ax.set_ylabel("Value")
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "GRPO step 1 in progress...", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("GRPO Optimization Health")

    # Panel 6: Efficiency (KV Reuse %, Tok/s, VRAM)
    ax = axes[1, 2]
    if grpo_rows:
        xs = [r.get("rollout_iter", i + 1) for i, r in enumerate(grpo_rows)]
        kv = [r.get("kv_reuse_rate", 0.0) * 100.0 for r in grpo_rows]
        tok_s = [r.get("rollout_tok_s", 0.0) for r in grpo_rows]
        vram = [r.get("peak_vram_gb", 0.0) for r in grpo_rows]
        ax.plot(xs, kv, marker="o", color="#3fb950", linewidth=2, label="KV Reuse %")
        ax.set_ylabel("KV Reuse (%)", color="#3fb950")
        ax.set_ylim(0, 105)
        ax2 = ax.twinx()
        ax2.plot(xs, tok_s, marker="s", color="#58a6ff", linewidth=1.8, label="Rollout tok/s")
        ax2.plot(xs, vram, marker="^", linestyle=":", color="#bc8cff", linewidth=1.6, label="Peak VRAM (GB)")
        ax2.set_ylabel("tok/s & VRAM (GB)")
        ax.set_title("GRPO System Efficiency")
        ax.set_xlabel("Rollout Iteration")
        ax.grid(True)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8)
    else:
        ax.text(0.5, 0.5, "GRPO step 1 in progress...", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("GRPO System Efficiency")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> int:
    p = argparse.ArgumentParser(description="Plot SFT + GRPO training curves from JSONL metrics.")
    p.add_argument("--sft-metrics", type=Path, default=None)
    p.add_argument("--grpo-metrics", type=Path, default=None)
    p.add_argument("--search-dir", type=Path, default=Path("logs"))
    p.add_argument("--out", type=Path, default=Path("logs/training_dashboard.png"))
    args = p.parse_args()

    sft_path = args.sft_metrics or _find_latest([args.search_dir], "sft_metrics_*.jsonl")
    grpo_path = args.grpo_metrics or _find_latest([args.search_dir], "train_metrics_*.jsonl")
    sft_rows = _read_jsonl(sft_path) if sft_path else []
    grpo_rows = _read_jsonl(grpo_path) if grpo_path else []
    out = plot_dashboard(sft_rows=sft_rows, grpo_rows=grpo_rows, out_path=args.out)
    print(f"Saved plot -> {out} (sft_steps={len(sft_rows)} from {sft_path}, grpo_steps={len(grpo_rows)} from {grpo_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
