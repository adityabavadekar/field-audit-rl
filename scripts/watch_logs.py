"""Live Rich pretty-printer / tail watcher for FieldAudit-RL JSONL run & eval logs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from rich import box
from rich.panel import Panel
from rich.table import Table

from fieldaudit.logging import (
    console,
    render_eval_episode,
    render_eval_header,
    render_eval_progress,
    render_eval_running_metrics,
    render_eval_summary_table,
)


def _latest_log(log_dir: Path, pattern: str) -> Path:
    files = sorted(log_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No JSONL logs matching {pattern!r} in {log_dir}")
    return files[-1]


def _fmt_tool_res(tool: str, ok: bool, res: dict[str, Any]) -> str:
    if not ok:
        return f"ERR: {res.get('error') or res.get('status') or res.get('fault_code') or res.get('reflex_event')}"
    if tool == "navigate_to":
        return f"{res.get('status')} d={res.get('distance_remaining')}m wall={res.get('wall_collisions')} ent={res.get('entity_collisions')}"
    if tool == "search_records":
        return f"hits={[h['doc_id'] for h in res.get('hits', [])]}"
    if tool == "read_record":
        return f"{res.get('doc_id')}: {res.get('title')}"
    if tool == "scan_thermal":
        return f"{res.get('temperature')}°{res.get('unit')} fresh={res.get('fresh')}"
    if tool == "sample_gas":
        return f"{res.get('gas_ppm')}ppm fresh={res.get('fresh')}"
    if tool == "scan_acoustic":
        return f"{res.get('peak_db')}dB {res.get('dominant_band_khz') or res.get('detected_patterns')}"
    if tool == "inspect_visual":
        return f"lux={res.get('lux')} objs={[o['label'] for o in res.get('objects', [])]}"
    if tool == "scan_lidar":
        return f"obs={len(res.get('obstacles', []))} fix={len(res.get('fixtures', []))} mov={len(res.get('moving_entities', []))} warn={len(res.get('warnings', []))}"
    if tool == "operate_mechanism":
        return f"{res.get('entity_id')} -> {res.get('new_state', res.get('setting', res.get('displacement_m')))}"
    if tool == "log_inspection_finding":
        return f"proof_valid={res.get('physical_proof_valid')} ({res.get('proof_detail')})"
    if tool == "run_diagnostics":
        faults = {k: v["fault_code"] for k, v in res.get("subsystems", {}).items() if v.get("fault_code")}
        return f"faults={faults or 'none'}"
    if tool == "recover_subsystem":
        return str(res.get("status"))
    if tool == "query_comms":
        return str(res.get("reply", ""))[:90]
    return str(res)[:95]


def _render_single_run_record(
    rec: dict[str, Any], show_thoughts: bool, eval_rows: list[dict[str, Any]] | None = None
) -> bool:
    ev = rec.get("event")
    if ev == "eval_start":
        render_eval_header(
            provider=str(rec.get("provider", "unknown")),
            model=str(rec.get("model", "unknown")),
            total_episodes=int(rec.get("total_episodes", 0)) or None,
            seeds_per_tier=int(rec.get("seeds_per_tier", 0)) or None,
            seed_start=int(rec.get("seed_start", 0)),
            max_steps=int(rec.get("max_steps", 0)) or None,
            workers=int(rec.get("workers", 0)) or None,
            task=str(rec.get("task", "auto")),
        )
        return False

    if ev == "ep_step":
        return False

    if ev == "ep_progress":
        render_eval_progress(rec)
        return False

    if ev == "eval_summary":
        console.rule("[bold cyan]Final Summary[/bold cyan]", style="dim cyan")
        if eval_rows:
            render_eval_summary_table(eval_rows, title="")
        console.print(f"  [bold yellow]diagnosis[/bold yellow] {rec.get('diagnosis')}")
        console.print(f"  [dim]action[/dim]    {rec.get('action')}")
        return True

    if ev == "run_start":
        hz = ", ".join(
            f"{h['asset_id']}:{h['room_id']}({h['fault_code']}{'|DECOY' if h.get('is_decoy') else ''})"
            for h in rec.get("ground_truth_hazards", [])
        )
        console.print(
            Panel.fit(
                f"[bold cyan]Single-Episode Trace[/bold cyan]\n"
                f"Provider/Model: [bold]{rec.get('provider')} / {rec.get('model')}[/bold] | Cache: [bold]{rec.get('cache_mode')}[/bold]\n"
                f"Task: [bold green]{rec.get('task_family')}[/bold green] | Tier {rec.get('tier')} | Seed {rec.get('seed')}\n"
                f"Truth: [yellow]{hz}[/yellow]",
                border_style="cyan",
            )
        )
        return False

    if ev == "turn":
        llm = rec.get("llm", {})
        env = rec.get("env", {})
        action = llm.get("action", {})
        tool = str(action.get("tool", "invalid"))
        ok = bool(env.get("tool_ok", False))
        badge = "[green]OK  [/green]" if ok else "[yellow]WARN[/yellow]"
        pose = env.get("pose", {})
        console.print(
            f"[bold]Step {int(env.get('step', 0)):02d}[/bold] "
            f"[dim]{float(llm.get('latency_ms', 0)):5.0f}ms[/dim] | "
            f"tok={int(llm.get('prompt_tokens', 0)):>6,} "
            f"([green]cache {float(llm.get('cache_hit_rate', 0)) * 100:4.1f}%[/green]) | "
            f"[cyan]${float(llm.get('cum_cost_usd', 0)):.5f}[/cyan] | "
            f"Batt {float(env.get('battery', 0)):5.1f}% @ {pose.get('room_id', '?')} | "
            f"{badge} [magenta]{tool}[/magenta] -> {_fmt_tool_res(tool, ok, env.get('tool_result', {}))}"
        )
        thought = str(llm.get("thought", "")).strip()
        if show_thoughts and thought:
            console.print(f"  [dim italic]thought: {thought[:190]}[/dim italic]")
        return False

    if ev == "run_summary":
        ver = rec.get("verifier") or {}
        llm = rec.get("llm_summary") or {}
        tbl = Table(title="Episode Summary", show_header=True, header_style="bold cyan")
        tbl.add_column("Criterion", style="white")
        tbl.add_column("Score", justify="right", style="bold")
        tbl.add_column("Reason", style="dim")
        for c in ver.get("criteria", []):
            v = float(c.get("value", 0.0))
            col = "green" if v > 0 else ("red" if v < 0 else "white")
            tbl.add_row(str(c.get("name")), f"[{col}]{v:+.4f}[/{col}]", str(c.get("reason", "")))
        tbl.add_section()
        tot = float(ver.get("total_reward", 0.0))
        tcol = "bold green" if ver.get("exact_pass") else ("yellow" if tot > 0 else "bold red")
        tbl.add_row(
            "TOTAL",
            f"[{tcol}]{tot:+.4f}[/{tcol}]",
            f"exact={ver.get('exact_pass')} | TP={ver.get('true_positives')}/{ver.get('total_hazards')} | "
            f"mit={ver.get('valve_mitigated')} | cache={float(llm.get('overall_cache_hit_rate', 0))*100:.1f}% | "
            f"cost=${float(llm.get('total_cost_usd', 0)):.5f} | wall={rec.get('wall_time_s')}s",
        )
        console.print(tbl)
        return True

    return False


def _render_eval_record(
    rec: dict[str, Any],
    eval_rows: list[dict[str, Any]],
    header_printed: list[bool],
    path: Path,
    total_eps: int | None = None,
) -> None:
    if not header_printed[0]:
        llm = rec.get("llm") or {}
        render_eval_header(
            provider=str(llm.get("provider", "openrouter")),
            model=str(llm.get("model", "unknown")),
            total_episodes=total_eps,
            log_path=str(path),
        )
        header_printed[0] = True
    eval_rows.append(rec)
    render_eval_episode(rec, len(eval_rows), total_eps)
    render_eval_running_metrics(eval_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pretty-print and live-follow FieldAudit-RL JSONL logs.")
    parser.add_argument("file", nargs="?", default=None, help="Path to JSONL log (defaults to newest in logs/).")
    parser.add_argument("--log-dir", default="logs", help="Directory to search when no file is given.")
    parser.add_argument("--pattern", default="*.jsonl", help="Glob pattern for latest log discovery.")
    parser.add_argument("--once", action="store_true", help="Print existing lines and exit instead of following.")
    parser.add_argument("--no-thoughts", action="store_true", help="Hide per-turn thought snippets.")
    parser.add_argument("--poll", type=float, default=0.5, help="Follow poll interval in seconds.")
    args = parser.parse_args()

    path = Path(args.file) if args.file else _latest_log(Path(args.log_dir), args.pattern)
    console.print(f"[bold cyan]Watching log:[/bold cyan] {path} ({'once' if args.once else 'live follow, Ctrl+C to stop'})")

    eval_rows: list[dict[str, Any]] = []
    eval_header_printed = [False]
    total_eps: int | None = None
    pos = 0
    finished_single = False

    try:
        while True:
            if path.is_file():
                with path.open("r", encoding="utf-8") as fh:
                    fh.seek(pos)
                    while True:
                        line = fh.readline()
                        if not line:
                            break
                        if not line.endswith("\n"):
                            break  # partial write; wait for newline
                        pos = fh.tell()
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if "event" in rec:
                            if rec.get("event") == "eval_start":
                                eval_header_printed[0] = True
                                total_eps = int(rec.get("total_episodes", 0)) or None
                            if _render_single_run_record(rec, show_thoughts=not args.no_thoughts, eval_rows=eval_rows):
                                finished_single = True
                        elif "tier" in rec and "seed" in rec:
                            _render_eval_record(rec, eval_rows, eval_header_printed, path, total_eps)
            if args.once or finished_single:
                break
            time.sleep(args.poll)
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped log watcher.[/dim]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
