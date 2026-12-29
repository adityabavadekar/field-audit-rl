"""Deterministic, episode-local context. Only agent observations enter memory."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import tiktoken

from fieldaudit.schemas import Observation
from fieldaudit.tool_contracts import format_tool_result_text


@lru_cache(maxsize=1)
def _encoding():
    return tiktoken.get_encoding("o200k_base")


def tokens(text: str) -> int:
    return len(_encoding().encode_ordinary(text))


def _value(v: Any) -> str:
    if isinstance(v, str):
        return v if re.fullmatch(r"[A-Za-z_][\w.-]*", v) and v not in ("true", "false", "null") else repr(v)
    if isinstance(v, list):
        return "[" + ",".join(map(_value, v)) + "]"
    if isinstance(v, dict):
        return "(" + ",".join(f"{k}={_value(x)}" for k, x in v.items()) + ")"
    return json.dumps(v)


def call_text(action: dict) -> str:
    params = ",".join(f"{k}={_value(v)}" for k, v in action.items() if k != "tool")
    return f"{action.get('tool', 'invalid')}({params})"


def status(obs: Observation) -> str:
    p = obs.pose
    drift = f" drift={p.odom_uncertainty_m}m" if p.odom_uncertainty_m else ""
    return (
        f"Status: battery={obs.battery:g}% t={obs.sim_time:g}s deadline={obs.mission_deadline:g}s "
        f"cmms_left={obs.doc_queries_remaining} captures_left={obs.snapshots_remaining} "
        f"pose={p.room_id}({p.x},{p.y},yaw={p.yaw}){drift} "
        f"decisions_left={max(0, obs.max_steps - obs.step)}"
    )


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip(" .") + "..."


def _excerpts(parts: list[str], selected: list[int], separator: str = " ") -> str:
    result = []
    previous = -1
    for i in sorted(selected):
        if i > previous + 1:
            result.append("...")
        result.append(parts[i])
        previous = i
    if previous < len(parts) - 1:
        result.append("...")
    return separator.join(result)


_CLAUSE_SPLIT_RE = re.compile(r"\n+|(?<=[.!?])\s+")
_MUST_KEEP_RE = re.compile(
    r"\b(?:status|scope|room|bay|vault|corridor|active|expired|closed|revoked|void|"
    r"authorized|unpermitted|covered|permit|hold|lockout|tagout|R\d+)\b",
    re.IGNORECASE,
)
_PRIORITY_RE = re.compile(
    r"\b(?:not|never|only|except|unless|supersedes|before|after)\b|[<>≥≤]|\d+\s*°",
    re.IGNORECASE,
)
_IDS_RE = re.compile(r"\b[A-Z]+-\d+|ERR_|\bR\d+\b")


def _facts(body: str) -> str:
    lines = [line for line in body.splitlines() if line.strip()]
    codes = [i for i, line in enumerate(lines) if line.startswith("- ERR_")]
    if codes:
        return _excerpts([line.removeprefix("- ") for line in lines], codes, " | ")
    # Retain whole clauses (including negations), never dropping status, room, or scope clauses.
    parts = list(dict.fromkeys(s.strip() for s in _CLAUSE_SPLIT_RE.split(body) if s.strip()))
    required = [i for i, p in enumerate(parts) if _MUST_KEEP_RE.search(p)]
    selected = list(required)
    selected_set = set(selected)
    remaining = [i for i in range(len(parts)) if i not in selected_set]
    ranked = sorted(remaining, key=lambda i: (not _PRIORITY_RE.search(parts[i]), not _IDS_RE.search(parts[i]), i))
    for i in ranked:
        if len(selected) < 5 and sum(len(parts[k]) for k in selected) + len(parts[i]) <= 600:
            selected.append(i)
    return _excerpts(parts, selected) if selected else "... re-read for details"


def failure(data: dict) -> str:
    return (
        " ".join(
            f"{k}={data[k]}"
            for k in (
                "error",
                "status",
                "fault_code",
                "detail",
                "cause",
                "reason",
                "expected",
                "blocked_by",
                "interlock",
                "blocking_entity",
                "reflex_event",
                "reflex_detail",
                "active_reflex",
                "message",
            )
            if data.get(k)
        )
        or "failed"
    )


def _extract_formatted_result(body: str) -> str | None:
    """Extract the already-formatted tool result body from an observation body, avoiding duplicate formatting."""
    marker = "Last action: "
    idx = body.find(marker)
    if idx < 0:
        return None
    after_hdr = body[idx:].partition("\n")[2]
    if not after_hdr:
        return ""
    for stop in ("\n\nHere:", "\n\nNotice:"):
        s_idx = after_hdr.find(stop)
        if s_idx >= 0:
            after_hdr = after_hdr[:s_idx]
    return after_hdr.strip()


def stub(obs: Observation, *, formatted_result: str | None = None) -> str:
    d, name = obs.last_tool_result, obs.last_tool
    if not obs.last_tool_ok:
        return failure(d)
    if name == "capture_and_describe":
        text = d.get("observation", "")
        objects = []
        for line in text.splitlines():
            if line.lstrip().startswith("- "):
                objects.append(line.strip()[2:].split(":", 1)[0])
            if "OCR:" in line:
                objects.append("OCR:" + line.partition("OCR:")[2])
        return f"{d.get('reading_id') or '-'} " + ("; ".join(objects) or _clip(text, 160))
    if name == "search_records":
        hits = []
        for h in d.get("hits", []):
            # Never clip document titles: they carry status (ACTIVE/EXPIRED/CLOSED), room, and scope.
            title = " ".join(str(h.get("title", "")).split())
            room_hint = h.get("room_hint") or "?"
            hits.append(f"{h['doc_id']}@{room_hint} {title}".strip())
        return "; ".join(hits) or "no matches"
    if name == "read_record":
        title = " ".join(str(d.get("title", "")).split())
        room_hint = d.get("room_hint")
        header = f"{d['doc_id']}@{room_hint}" if room_hint else str(d["doc_id"])
        if title:
            header = f"{header} {title} |"
        return f"{header} {_facts(d.get('body', ''))}".strip()
    if name == "navigate_to":
        return str(d.get("status", "arrived"))
    if name == "run_diagnostics":
        return (
            "; ".join(
                f"{k}={v.get('fault_code') or v.get('bus_status')}"
                for k, v in d.get("subsystems", {}).items()
            )
            or "checked"
        )
    if name == "query_map":
        text = formatted_result if formatted_result is not None else format_tool_result_text(name, d)
        if d.get("action") == "overview":
            # Room names are already in the opening map. Keep each zone, ID and tag.
            text = re.sub(r"(R\d+) \([^()]*\)", r"\1", text)
            text = text.replace("\n- Zone_", " | ").replace("): | ", ") ")
        return text
    if name in ("log_finding", "log_limitation"):
        text = formatted_result if formatted_result is not None else format_tool_result_text(name, d)
        return text or f"filed {name}"
    if name == "wait":
        return f"waited {d.get('waited_sec', '?')}s"
    text = formatted_result if formatted_result is not None else format_tool_result_text(name, d)
    return text.replace(" | ", " ") or "done"


@dataclass
class Memory:
    doors: dict[str, str] = field(default_factory=dict)
    found: dict[str, None] = field(default_factory=dict)
    read: dict[str, None] = field(default_factory=dict)
    queries: dict[str, None] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)

    def update(self, obs: Observation, action: dict) -> None:
        d = obs.last_tool_result
        for edge in [
            *d.get("known_restrictions", []),
            *d.get("newly_discovered", {}).get("accessibility_changes", []),
        ]:
            self.doors[edge["edge"]] = edge["status"]
        if (
            obs.last_tool_ok
            and obs.last_tool == "operate_mechanism"
            and action.get("setting") in ("open", "close")
        ):
            self.doors[str(action.get("entity_id"))] = str(d.get("new_state", action["setting"]))
        for ex in obs.local_exits:
            if ex.status != "unknown":
                edge = "-".join(sorted((obs.pose.room_id, ex.room_id), key=lambda x: int(x[1:])))
                self.doors[edge] = ex.status
                if ex.door_id:
                    self.doors[ex.door_id] = ex.status
        if action.get("tool") == "search_records":
            self.queries[_value(action.get("query", ""))] = None
            for hit in d.get("hits", []):
                self.found[hit["doc_id"]] = None
        if obs.last_tool == "read_record" and obs.last_tool_ok:
            self.read[d["doc_id"]] = None
        if obs.step and not obs.last_tool_ok:
            parts = [
                f"{k}={d[k]}"
                for k in ("error", "status", "fault_code", "reason", "reflex_event", "room_id", "room", "scope")
                if d.get(k)
            ]
            reason_tag = " ".join(parts) or failure(d)
            key = f"{call_text(action)} {reason_tag}"
            self.failures[key] = self.failures.get(key, 0) + 1

    def render(self, obs: Observation) -> str:
        groups = {
            "Visited": [r.room_id for r in obs.known_rooms if r.visited],
            "doors": [f"{k}={v}" for k, v in self.doors.items()],
            "findings": [f"{f.asset_id}@{f.room_id} {f.fault_code}" for f in obs.logged_findings],
            "limits": [
                f"{x.scope_id}/{x.subsystem or '-'} {x.reason_code}" for x in obs.reported_limitations
            ],
            "operated": [f"{k}={v}" for k, v in obs.operated_mechanisms.items()],
            "read": list(self.read),
            "unread": [k for k in self.found if k not in self.read],
            "queries": list(self.queries),
            "failed": [f"{k} x{count}" for k, count in self.failures.items()],
        }
        return "Memory\n" + "\n".join(f"{k}: {', '.join(v)}" for k, v in groups.items() if v)


@dataclass(frozen=True, slots=True)
class ContextPolicy:
    first_trigger_step: int = 35
    interval_steps: int = 10
    recent: int = 10
    keep_turn_footers: bool = False

    def __post_init__(self) -> None:
        if min(self.first_trigger_step, self.interval_steps, self.recent) < 1:
            raise ValueError("ContextPolicy limits must be positive")
        if self.first_trigger_step <= self.recent:
            raise ValueError("first_trigger_step must be larger than the recent window")


DEFAULT_POLICY = ContextPolicy()


def add_compaction_args(parser: argparse.ArgumentParser) -> None:
    """Register standard deterministic compaction CLI flags on an ArgumentParser."""
    parser.add_argument(
        "--compact-step",
        type=int,
        default=DEFAULT_POLICY.first_trigger_step,
        help="First step to trigger deterministic context compaction.",
    )
    parser.add_argument(
        "--compact-interval",
        type=int,
        default=DEFAULT_POLICY.interval_steps,
        help="Steps between subsequent compactions.",
    )
    parser.add_argument(
        "--compact-recent",
        type=int,
        default=DEFAULT_POLICY.recent,
        help="Recent turns kept verbatim after compaction.",
    )


def policy_from_args(args: argparse.Namespace) -> ContextPolicy:
    return ContextPolicy(
        first_trigger_step=int(args.compact_step),
        interval_steps=int(args.compact_interval),
        recent=int(args.compact_recent),
    )


@dataclass(frozen=True, slots=True)
class _PendingArchiveEntry:
    label: str
    action_json: str
    room_id: str
    last_tool: str | None
    last_tool_ok: bool
    last_tool_result: dict[str, Any]
    routine: bool
    formatted_result: str | None


class InspectionContext:
    """Deterministic step-triggered context compaction preserving append-only KV cache between triggers."""

    def __init__(self, policy: ContextPolicy = DEFAULT_POLICY):
        self.policy = policy
        self.memory = Memory()
        self.history: list[dict] = []
        self._pending: list[_PendingArchiveEntry | None] = []
        self.archive: list[tuple[str, str]] = []
        self.cut = 0
        self.lidar_steps: list[int] = []
        self.last_batch = 0
        self.last_memory = ""

    def _footer(self, obs: Observation) -> str:
        return self.memory.render(obs)

    def observe(
        self,
        obs: Observation,
        text: str,
        action: dict | None = None,
        assistant: dict | None = None,
        *,
        status_line: str | None = None,
    ) -> list[dict]:
        if status_line is not None:
            body = text
            footer_line = status_line
        else:
            body, sep, footer = text.rpartition("\nStatus: ")
            if not sep:
                if not self.history and action is None:
                    self.history.append({"role": "user", "content": text})
                    return self.history.copy()
                raise ValueError("Missing status footer")
            footer_line = "Status: " + footer

        if (action is None) != (not self.history):
            raise ValueError("Expected one opening observation followed by action/result pairs")
        self.memory.update(obs, action or {})
        if action is None:
            self.history.append({"role": "user", "content": body})
        else:
            label = call_text(action)
            msg = assistant or {"role": "assistant", "content": label}
            calls = msg.get("tool_calls")
            response = {"role": "tool", "tool_call_id": calls[0]["id"]} if calls else {"role": "user"}
            self.history.extend([msg, {**response, "content": body}])
            routine = obs.last_tool == "wait" or (
                obs.last_tool == "navigate_to"
                and action.get("room") == obs.pose.room_id
                and obs.last_tool_result.get("status") == "arrived"
            )
            ordered_act = (
                {"tool": action["tool"], **{k: v for k, v in action.items() if k != "tool"}}
                if "tool" in action
                else dict(action)
            )
            self._pending.append(
                _PendingArchiveEntry(
                    label=label,
                    action_json=json.dumps(ordered_act, separators=(",", ":")),
                    room_id=obs.pose.room_id,
                    last_tool=obs.last_tool,
                    last_tool_ok=obs.last_tool_ok,
                    last_tool_result=obs.last_tool_result,
                    routine=routine,
                    formatted_result=_extract_formatted_result(body),
                )
            )
            if obs.last_tool == "scan_lidar" and obs.last_tool_ok:
                self.lidar_steps.append(len(self._pending))

        self.last_memory = self._footer(obs)
        suffix = "\n".join(["", self.last_memory, footer_line])
        n = len(self._pending)
        policy = self.policy
        self.last_batch = 0

        # Deterministic trigger: first at first_trigger_step (35), then every interval_steps (10) after.
        # Strictly append-only between triggers so the KV cache prefix never mutates mid-window.
        should_trigger = (
            n >= policy.first_trigger_step
            and (n - policy.first_trigger_step) % policy.interval_steps == 0
        )
        if should_trigger:
            target_cut = max(self.cut, n - policy.recent)
            self.last_batch = max(0, target_cut - self.cut)
            self.cut += self.last_batch

        if self.last_batch > 0:
            # Lazily materialize compact stubs only for turns entering compaction, then free raw pending data.
            for j in range(self.cut - self.last_batch, self.cut):
                entry = self._pending[j]
                assert entry is not None
                result = (
                    "[OK]"
                    if entry.routine and entry.last_tool_ok
                    else f"{entry.room_id} {stub(entry, formatted_result=entry.formatted_result)}"
                )
                self.archive.append((entry.label, result))
                # Keep valid JSON in assistant role for RL/SFT (never inject Python call syntax into assistant history).
                compacted_asst = entry.action_json if self.policy.keep_turn_footers else entry.label
                self.history[2 * j + 1] = {"role": "assistant", "content": compacted_asst}
                self.history[2 * j + 2] = {"role": "user", "content": result}
                self._pending[j] = None
            # Supersede older compacted LiDAR scans ONLY on compaction triggers to keep KV cache intact between triggers.
            for step in self.lidar_steps[:-1]:
                if step <= self.cut:
                    self.history[2 * step] = {"role": "user", "content": "[superseded]"}

        if self.policy.keep_turn_footers:
            # Stay strictly append-only for KV cache reuse without duplicating the growing Memory block
            # on every intermediate turn: emit Memory on Turn 0 and compaction turns, 1-line Status every turn.
            if len(self.history) == 1 or self.last_batch > 0:
                turn_suffix = suffix
            else:
                turn_suffix = "\n" + footer_line
            self.history[-1] = {**self.history[-1], "content": self.history[-1]["content"] + turn_suffix}
            return list(self.history)
        return [*self.history[:-1], {**self.history[-1], "content": self.history[-1]["content"] + suffix}]
