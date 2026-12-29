"""Render the Markdown tool reference from the simulator's registered contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from fieldaudit.schemas import openai_tool_schemas, parse_tool_action
from fieldaudit.tool_contracts import TOOL_REGISTRY

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "tool-guidelines.md"

# Only the grouping and example arguments are editorial. The registry supplies
# descriptions, parameters, defaults, validation rules and result fields.
GROUPS = {
    "Navigation and power": {
        "query_map": {"action": "expand", "targets": ["R1"]},
        "navigate_to": {"room": "R1", "speed_mode": "restricted"},
        "wait": {"seconds": 3},
        "dock_and_charge": {"dock_id": "dock_r0", "target_pct": 85},
    },
    "Inspection": {
        "scan_lidar": {},
        "capture_and_describe": {"pan": 30, "tilt": -15, "zoom": 2, "spotlight": True},
        "scan_thermal": {"yaw_deg": 45},
        "scan_acoustic": {"mode": "leak"},
        "sample_gas": {},
    },
    "Records": {
        "search_records": {"query": "degreaser", "limit": 3},
        "read_record": {"doc_id": "LOG-004"},
    },
    "Diagnostics and control": {
        "run_diagnostics": {"subsystem": "thermal"},
        "recover_subsystem": {"subsystem": "thermal", "action": "driver_restart"},
        "operate_mechanism": {"entity_id": "LT-620", "setting": "on"},
    },
    "Reporting": {
        "log_finding": {
            "asset": "CMP-271", "room": "R7", "fault": "mechanical_bearing_fault",
            "evidence": ["SCAN-003", "LOG-003", "RET-004"],
        },
        "log_limitation": {"scope": "gas_sensor", "reason": "SENSOR_HARD_FAULT", "subsystem": "gas"},
        "submit_mission": {"status": "COMPLETE"},
    },
}


def describe(schema: dict[str, Any]) -> str:
    if "anyOf" in schema:
        return " or ".join(describe(option) for option in schema["anyOf"])
    if "enum" in schema:
        return ", ".join(f"`{v}`" for v in schema["enum"])
    kind = schema["type"]
    if kind == "array":
        item = describe(schema["items"])
        return f"list of {item}s (up to {schema['maxItems']})" if "maxItems" in schema else f"list of {item}s"
    if "minimum" in schema:
        return f"{kind} ({schema['minimum']:g} to {schema['maximum']:g})"
    if "maxLength" in schema:
        return f"{kind} ({schema.get('minLength', 0)}–{schema['maxLength']} characters)"
    return kind


def render() -> str:
    specs = {key.value: spec for key, spec in TOOL_REGISTRY.items()}
    names = [name for group in GROUPS.values() for name in group]
    exposed = {s["function"]["name"] for s in openai_tool_schemas()}
    if len(set(names)) != len(names) or set(names) != specs.keys() or set(names) != exposed:
        raise ValueError("Guide, tool registry and agent schemas must list the same tools exactly once.")

    lines = [
        "# FieldAudit-RL tool guide", "",
        f"Call one of the {len(names)} tools per decision. Pass a flat JSON object to `env.step()`. "
        "Use the IDs returned by your episode. The examples below are independent calls.", "",
        "Check `obs.last_tool_ok` before using `obs.last_tool_result`. On failure, inspect the error "
        "and any recovery details. Result fields vary with the action and its outcome.", "",
        " · ".join(f"[{group}](#{group.lower().replace(' ', '-')})" for group in GROUPS), "",
        "## Reading the reference", "",
        "- Omit optional parameters to use their defaults. Unknown parameters are rejected.",
        "- For `navigate_to`, supply a destination in `room` or both `x` and `y` in metres. "
        "If you supply both forms, the coordinates must lie in the specified room.",
        "- Search results are leads. Read the governing record before citing it. "
        "Use scan IDs and record IDs from the same episode as the finding.",
        "- A logged finding is a claim. The verifier checks the supporting evidence separately. "
        "After an intervention, collect a fresh scan to verify the outcome.", "",
    ]
    for group, examples in GROUPS.items():
        lines.extend([f"## {group}", ""])
        for name, args in examples.items():
            spec = specs[name]
            action = {"tool": name, **args}
            parsed = parse_tool_action(action)
            if not isinstance(parsed, spec.action_cls):
                raise ValueError(f"Action model mismatch for {name}")
            lines.extend([f"### `{name}`", "", spec.description, ""])
            fields = spec.action_cls.model_fields
            props = spec.action_cls.model_json_schema()["properties"]
            if len(fields) > 1:
                lines.extend(["| Parameter | Accepted values | Default |", "| --- | --- | --- |"])
                for key, field in fields.items():
                    if key == "tool":
                        continue
                    default = "Required" if field.is_required() else f"`{json.dumps(field.get_default(call_default_factory=True))}`"
                    lines.append(f"| `{key}` | {describe(props[key])} | {default} |")
                lines.append("")
            lines.extend(["```json", json.dumps(action, ensure_ascii=False), "```", ""])
            results = ", ".join(f"`{key}`" for key in spec.result_cls.model_fields)
            lines.extend([f"**Result fields**  {results}", ""])
    lines.extend([
        "## Regeneration", "",
        "Generated from the [registry](../fieldaudit/tool_contracts.py), "
        "[action schemas](../fieldaudit/schemas.py), and [tool descriptions](../fieldaudit/prompts.py). "
        "Update those sources or the [examples](../scripts/generate_tool_guide.py), then regenerate.", "",
        "```sh", "uv run python scripts/generate_tool_guide.py",
        "uv run python scripts/generate_tool_guide.py --check", "```", "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the guide is missing or out of date.")
    args = parser.parse_args()
    content = render().encode("utf-8")
    if args.check:
        if not GUIDE.exists() or GUIDE.read_bytes() != content:
            print("Tool guide is stale. Run uv run python scripts/generate_tool_guide.py")
            return 1
    else:
        GUIDE.write_bytes(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
