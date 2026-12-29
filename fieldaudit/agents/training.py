"""Read policy inputs captured at rollout time. Never reconstruct them from observations."""

import json
from collections.abc import Iterator
from pathlib import Path


def training_pairs(log: Path) -> Iterator[tuple[str, dict]]:
    """Yield the original serialized provider request and chosen action, in log order.

    Use the step records only, since eval logs also contain episode-level duplicates.
    """
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("event") not in ("turn", "ep_step"):
                continue
            record = row["llm"] if row["event"] == "turn" else row
            if not record.get("prompt_json"):
                raise ValueError("Missing saved prompt. Collect a fresh rollout.")
            yield record["prompt_json"], record["action"]
