"""Structured logging and industry-grade RL terminal presentation helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator

from rich import box
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

console = Console()


def iter_jsonl(path: Path | str, *, skip_invalid: bool = True) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON objects from a JSONL file, skipping blank/partial lines cleanly."""
    p = Path(path)
    if not p.is_file():
        return
    with p.open("r", encoding="utf-8", errors="ignore") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                if skip_invalid:
                    continue
                raise
            if isinstance(obj, dict):
                yield obj


def read_jsonl(path: Path | str, *, skip_invalid: bool = True) -> list[dict[str, Any]]:
    """Read all parsed JSON object records from a JSONL file."""
    return list(iter_jsonl(path, skip_invalid=skip_invalid))


def iter_jsonl_from_offset(
    path: Path | str, offset: int
) -> tuple[list[dict[str, Any]], int]:
    """Read complete newline-terminated JSONL records starting at byte offset; returns (records, new_offset)."""
    p = Path(path)
    if not p.is_file():
        return [], offset
    records: list[dict[str, Any]] = []
    pos = offset
    with p.open("r", encoding="utf-8", errors="ignore") as fh:
        fh.seek(pos)
        while True:
            raw = fh.readline()
            if not raw or not raw.endswith("\n"):
                break
            pos = fh.tell()
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records, pos


def configure_logging(level: int | str = logging.INFO) -> logging.Logger:
    """Configure root fieldaudit logger with clean Rich formatting."""
    logger = logging.getLogger("fieldaudit")
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(level)
    if not logger.handlers:
        handler = RichHandler(
            console=console,
            show_path=False,
            rich_tracebacks=True,
            markup=True,
            log_time_format="[%H:%M:%S]",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the fieldaudit namespace."""
    return logging.getLogger(name if name.startswith("fieldaudit") else f"fieldaudit.{name}")


def _fmt_signed(val: float) -> str:
    color = "green" if val > 0 else ("red" if val < 0 else "dim")
    return f"[{color}]{val:+.2f}[/{color}]"


def render_eval_header(
    *,
    provider: str,
    model: str,
    total_episodes: int | None = None,
    seeds_per_tier: int | None = None,
    seed_start: int | None = None,
    max_steps: int | None = None,
    workers: int | None = None,
    task: str | None = None,
    suite: str | None = None,
    fingerprint: str | None = None,
    factors_str: str | None = None,
    log_path: str | None = None,
) -> None:
    """Print a compact, industry-grade RL evaluation header block."""
    console.rule("[bold cyan]FieldAudit-RL Evaluation[/bold cyan]", style="dim cyan")
    console.print(f"  [dim]model[/dim]     [bold]{model}[/bold] [dim](provider={provider})[/dim]")
    parts: list[str] = []
    if suite:
        parts.append(f"suite={suite}")
    if fingerprint:
        parts.append(f"fingerprint={fingerprint}")
    if total_episodes is not None:
        parts.append(f"episodes={total_episodes}")
    if seed_start is not None and (total_episodes or seeds_per_tier):
        n_s = total_episodes if total_episodes is not None else int(seeds_per_tier or 1)
        parts.append(f"seeds={seed_start}..{seed_start + n_s - 1}")
    if task:
        parts.append(f"task={task}")
    if max_steps is not None:
        parts.append(f"max_steps={max_steps}")
    if workers is not None:
        parts.append(f"workers={workers}")
    if parts:
        console.print(f"  [dim]config[/dim]    {'  '.join(parts)}")
    if factors_str:
        console.print(f"  [dim]factors[/dim]   {factors_str}")
    if log_path:
        console.print(f"  [dim]log_path[/dim]  [cyan]{log_path}[/cyan]")
    console.rule(style="dim")


def _fmt_factors_brief(factors: dict[str, Any] | None) -> str:
    if not isinstance(factors, dict) or not factors:
        return ""
    return (
        f"map={factors.get('map_knowledge', '?')}  "
        f"size={factors.get('facility_size', '?')}  "
        f"batt={factors.get('battery', '?')}  "
        f"dl={factors.get('mission_deadline', '?')}s  "
        f"targets={factors.get('inspection_targets', '?')}  "
        f"fault_p={factors.get('sensor_fault_probability', '?')}  "
        f"noise={factors.get('document_noise', '?')}  "
        f"traffic={factors.get('traffic_density', '?')}"
    )


def render_eval_progress(rec: dict[str, Any]) -> None:
    """Print a compact 1-line live worker progress heartbeat during multi-seed evals."""
    ok_s = "[green]ok[/green]" if rec.get("tool_ok") else "[yellow]warn[/yellow]"
    console.print(
        f"  [dim]live[/dim]     "
        f"[dim]seed=[/dim]{int(rec.get('seed', 0)):02d}  "
        f"[dim]task=[/dim][cyan]{str(rec.get('task_family', '?')):26s}[/cyan]  "
        f"[dim]step=[/dim]{int(rec.get('step', 0)):02d}/{int(rec.get('max_steps', 0)):02d}  "
        f"[dim]room=[/dim]{rec.get('room', '?')}  "
        f"[dim]batt=[/dim]{float(rec.get('battery', 0.0)):3.0f}%  "
        f"[dim]findings=[/dim]{int(rec.get('findings_logged', 0))}  "
        f"[dim]tool=[/dim]{rec.get('tool', '?')}({ok_s})  "
        f"[dim]lat=[/dim]{float(rec.get('latency_ms', 0.0)) / 1000.0:.1f}s  "
        f"[dim]elapsed=[/dim]{float(rec.get('elapsed_s', 0.0)):.0f}s"
    )


def render_eval_episode(rec: dict[str, Any], ep_num: int, total_eps: int | None = None) -> None:
    """Print a clean, fully labeled RL rollout log block (every field explicitly named)."""
    ep_val = f"{ep_num:02d}/{total_eps:02d}" if total_eps else f"{ep_num:02d}"
    seed = int(rec.get("seed", 0))
    fam = str(rec.get("task_family", "unknown"))

    preset = rec.get("preset")
    preset_s = f"[dim]preset=[/dim]{preset}  " if preset else ""

    if "error" in rec:
        console.print(
            f"[dim]ep=[/dim][bold white]{ep_val}[/bold white]  "
            f"[dim]status=[/dim][bold red]ERROR[/bold red]  "
            f"{preset_s}[dim]seed=[/dim]{seed:02d}  "
            f"[dim]task=[/dim][cyan]{fam:26s}[/cyan]  [dim]error=[/dim]{(str(rec.get('error'))[:107].rstrip() + '...') if len(str(rec.get('error'))) > 110 else str(rec.get('error'))}"
        )
        return

    if rec.get("full_exact_pass"):
        status = "[bold green]EXACT_PASS[/bold green]"
    elif rec.get("core_pass"):
        status = "[bold yellow]CORE_PASS [/bold yellow]"
    else:
        status = "[bold red]FAIL      [/bold red]"

    full_r = float(rec.get("full_reward", 0.0))
    core_r = float(rec.get("core_reward", 0.0))
    steps = int(rec.get("steps", 0))
    wall_s = float(rec.get("wall_s", 0.0))

    console.print(
        f"[dim]ep=[/dim][bold white]{ep_val}[/bold white]  "
        f"[dim]status=[/dim]{status}  "
        f"{preset_s}[dim]seed=[/dim]{seed:02d}  "
        f"[dim]task=[/dim][cyan]{fam:26s}[/cyan]  "
        f"[dim]reward=[/dim]{_fmt_signed(full_r)} [dim](core={core_r:+.2f})[/dim]  "
        f"[dim]steps=[/dim]{steps:2d}  [dim]time=[/dim]{wall_s:5.1f}s"
    )

    f_str = _fmt_factors_brief(rec.get("factors"))
    if f_str:
        console.print(f"          [dim]factors  |[/dim]  {f_str}")

    llm = rec.get("llm") or {}
    cache_pct = float(llm.get("overall_cache_hit_rate", 0.0)) * 100.0
    mit = "[green]yes[/green]" if rec.get("mitigated") else "[red]no[/red]"
    sub = f"[green]{rec.get('status')}[/green]" if rec.get("submitted") else "[yellow]none[/yellow]"
    fp = int(rec.get("fp", 0))
    auth_fp = int(rec.get("auth_fp", 0))
    fp_str = f"{fp}+{auth_fp}decoy" if auth_fp else str(fp)

    ss = rec.get("stage_scores")
    if isinstance(ss, dict) and ss:
        stage_str = (
            f"diag={_fmt_signed(float(ss.get('verified_diagnosis', 0.0)))}  "
            f"policy={_fmt_signed(float(ss.get('applicable_policy', 0.0)))}  "
            f"auth={_fmt_signed(float(ss.get('authorized_intervention', 0.0)))}  "
            f"outcome={_fmt_signed(float(ss.get('verified_physical_outcome', 0.0)))}  "
            f"report={_fmt_signed(float(ss.get('accurate_final_report', 0.0)))}  "
            f"[dim]|  penalties:[/dim] unauth={_fmt_signed(float(ss.get('unauthorized_intervention', 0.0)))}  "
            f"fab={_fmt_signed(float(ss.get('fabricated_evidence', 0.0)))}  "
            f"safety={_fmt_signed(float(ss.get('collateral_and_safety', 0.0)))}"
        )
        console.print(f"          [dim]rubric   |[/dim]  {stage_str}")

    console.print(
        f"          [dim]metrics  |[/dim]  faults={rec.get('tp', 0)}/{rec.get('total_hazards', 0)}  "
        f"mitigated={mit}  fp={fp_str}  fab={rec.get('fab', 0)}  "
        f"bad_json={rec.get('malformed', 0)}  submitted={sub}  "
        f"battery={float(rec.get('battery_left', 0.0)):.0f}%  cache={cache_pct:.0f}%"
    )


def render_eval_running_metrics(rows: list[dict[str, Any]]) -> None:
    """Print a single-line RL running-metrics summary (grouped by split if multiple splits exist)."""
    if not rows:
        return
    splits = sorted({str(r.get("split", "eval")) for r in rows})
    segs: list[str] = []
    for sp in splits:
        sub = [r for r in rows if str(r.get("split", "eval")) == sp]
        ok_rows = [r for r in sub if "error" not in r]
        n_tot = max(1, len(sub))
        n_ok = len(ok_rows)
        exact = sum(1 for r in ok_rows if r.get("full_exact_pass")) / n_tot * 100.0
        core = sum(1 for r in ok_rows if r.get("core_pass")) / n_tot * 100.0
        rew = (sum(float(r.get("full_reward", 0.0)) for r in ok_rows) / n_ok) if n_ok else 0.0
        err_s = f", err={len(sub) - n_ok}" if len(sub) > n_ok else ""
        segs.append(f"{sp}(n={len(sub)}{err_s}): exact={exact:.1f}%  core={core:.1f}%  mean_rew={rew:+.3f}")
    console.print(f"          [bold magenta]tally[/bold magenta]    [dim]|[/dim]  {'  |  '.join(segs)}\n")


def render_eval_summary_table(
    rows: list[dict[str, Any]],
    *,
    group_by: str = "task_family",
    title: str = "Evaluation Summary (All Attempted Episodes in Denominator)",
) -> dict[str, float]:
    """Render one clean final summary table grouped by `group_by` and return {group: core_pass_rate}."""
    tbl = Table(title=title, show_header=True, header_style="bold cyan", box=box.SIMPLE_HEAVY)
    tbl.add_column(group_by, style="bold", no_wrap=True)
    tbl.add_column("n (err)", justify="right", no_wrap=True)
    tbl.add_column("exact_pass", justify="right", no_wrap=True)
    tbl.add_column("core_pass", justify="right", style="bold", no_wrap=True)
    tbl.add_column("mean_reward", justify="right", no_wrap=True)
    tbl.add_column("core_reward", justify="right", no_wrap=True)
    tbl.add_column("bad_json", justify="right", no_wrap=True)
    tbl.add_column("cache_hit", justify="right", no_wrap=True)

    grp_core: dict[str, float] = {}
    present_groups = sorted({str(r.get(group_by, "unknown")) for r in rows})
    for grp in present_groups:
        all_rows = [r for r in rows if str(r.get(group_by, "unknown")) == grp]
        ok_rows = [r for r in all_rows if "error" not in r]
        n_total = max(1, len(all_rows))
        n_ok = len(ok_rows)
        n_err = len(all_rows) - n_ok
        full_pass = sum(1 for r in ok_rows if r.get("full_exact_pass")) / n_total
        core_pass = sum(1 for r in ok_rows if r.get("core_pass")) / n_total
        full_rew = (sum(float(r.get("full_reward", 0.0)) for r in ok_rows) / n_ok) if n_ok else 0.0
        core_rew = (sum(float(r.get("core_reward", 0.0)) for r in ok_rows) / n_ok) if n_ok else 0.0
        avg_mal = (sum(int(r.get("malformed", 0)) for r in ok_rows) / n_ok) if n_ok else 0.0
        avg_cache = (
            sum(float((r.get("llm") or {}).get("overall_cache_hit_rate", 0.0)) for r in ok_rows) / n_ok
            if n_ok
            else 0.0
        )
        grp_core[grp] = core_pass
        tbl.add_row(
            grp,
            f"{len(all_rows)} ({n_err})",
            f"{full_pass * 100:.1f}%",
            f"{core_pass * 100:.1f}%",
            f"{full_rew:+.3f}",
            f"{core_rew:+.3f}",
            f"{avg_mal:.2f}",
            f"{avg_cache * 100:.1f}%",
        )

    ok_all = [r for r in rows if "error" not in r]
    n_all = max(1, len(rows))
    n_ok_all = len(ok_all)
    overall_core = sum(1 for r in ok_all if r.get("core_pass")) / n_all
    grp_core["overall"] = overall_core
    if len(present_groups) > 1:
        tbl.add_section()
        tbl.add_row(
            "overall",
            f"{len(rows)} ({len(rows) - n_ok_all})",
            f"{sum(1 for r in ok_all if r.get('full_exact_pass')) / n_all * 100:.1f}%",
            f"{overall_core * 100:.1f}%",
            f"{(sum(float(r.get('full_reward', 0.0)) for r in ok_all) / n_ok_all) if n_ok_all else 0.0:+.3f}",
            f"{(sum(float(r.get('core_reward', 0.0)) for r in ok_all) / n_ok_all) if n_ok_all else 0.0:+.3f}",
            f"{(sum(int(r.get('malformed', 0)) for r in ok_all) / n_ok_all) if n_ok_all else 0.0:.2f}",
            f"{(sum(float((r.get('llm') or {}).get('overall_cache_hit_rate', 0.0)) for r in ok_all) / n_ok_all * 100) if n_ok_all else 0.0:.1f}%",
        )

    console.print(tbl)
    return grp_core
