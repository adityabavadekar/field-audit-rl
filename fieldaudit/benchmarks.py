"""Primary (frozen held-out presets) and Generalization (unseen randomized) evaluation suites."""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from fieldaudit.schemas import TASK_FAMILIES, EnvConfig

EvalSuiteKind = Literal["primary", "generalization", "both", "custom"]

DEV_SEED_MAX = 9_999
PRIMARY_SEED_MIN = 10_000
PRIMARY_SEED_MAX = 99_999
GENERALIZATION_SEED_MIN = 100_000
GENERALIZATION_SEED_MAX = 999_999_999


@dataclass(frozen=True)
class EvalEpisodeSpec:
    """Single reproducible episode job inside an evaluation suite."""

    split: Literal["primary", "generalization", "custom"]
    preset: str
    seed: int
    config: EnvConfig


@dataclass(frozen=True)
class FrozenPreset:
    """Named factor profile paired with frozen held-out seeds covering all 6 families & both twin variants."""

    name: str
    description: str
    config: EnvConfig
    seeds: tuple[int, ...]


def _frozen_family_seeds(base: int, per_family: int = 2) -> tuple[int, ...]:
    """Build deterministic held-out seeds cycling evenly across all 6 task families."""
    return tuple(base + i for i in range(len(TASK_FAMILIES) * per_family))


PRIMARY_PRESETS: dict[str, FrozenPreset] = {
    "nominal": FrozenPreset(
        name="nominal",
        description="Commissioned full map, 8 bays, nominal battery/noise/traffic.",
        config=EnvConfig(
            map_knowledge="full",
            facility_size=8,
            battery=95.0,
            sensor_fault_probability=0.35,
            mission_deadline=300.0,
            inspection_targets=2,
            document_noise=0.35,
            traffic_density=0.50,
        ),
        seeds=_frozen_family_seeds(10_200, per_family=2),
    ),
    "partial_map": FrozenPreset(
        name="partial_map",
        description="Partial prior map on a larger 12-bay facility with 4 targets.",
        config=EnvConfig(
            map_knowledge="partial",
            facility_size=12,
            battery=85.0,
            sensor_fault_probability=0.30,
            mission_deadline=360.0,
            inspection_targets=4,
            document_noise=0.40,
            traffic_density=0.50,
        ),
        seeds=_frozen_family_seeds(11_400, per_family=2),
    ),
    "unmapped_explore": FrozenPreset(
        name="unmapped_explore",
        description="Zero prior map (incremental discovery only) across 10 bays.",
        config=EnvConfig(
            map_knowledge="unmapped",
            facility_size=10,
            battery=95.0,
            sensor_fault_probability=0.25,
            mission_deadline=360.0,
            inspection_targets=3,
            document_noise=0.30,
            traffic_density=0.40,
        ),
        seeds=_frozen_family_seeds(12_600, per_family=2),
    ),
    "tight_resources": FrozenPreset(
        name="tight_resources",
        description="Tight battery (74%), strict deadline (220s), denser traffic & CMMS noise.",
        config=EnvConfig(
            map_knowledge="full",
            facility_size=8,
            battery=74.0,
            sensor_fault_probability=0.60,
            mission_deadline=220.0,
            inspection_targets=2,
            document_noise=0.55,
            traffic_density=0.75,
        ),
        seeds=_frozen_family_seeds(13_800, per_family=2),
    ),
    "high_noise_faults": FrozenPreset(
        name="high_noise_faults",
        description="High sensor fault probability (0.80) and heavy CMMS distractor noise (0.85).",
        config=EnvConfig(
            map_knowledge="full",
            facility_size=10,
            battery=90.0,
            sensor_fault_probability=0.80,
            mission_deadline=320.0,
            inspection_targets=3,
            document_noise=0.85,
            traffic_density=0.60,
        ),
        seeds=_frozen_family_seeds(15_000, per_family=2),
    ),
}

ALL_PRIMARY_SEEDS: frozenset[int] = frozenset(
    seed for preset in PRIMARY_PRESETS.values() for seed in preset.seeds
)


def build_primary_suite(
    *,
    presets: list[str] | None = None,
    max_per_preset: int | None = None,
    max_steps: int = 55,
    task_family: str = "auto",
) -> list[EvalEpisodeSpec]:
    """Build the frozen held-out primary evaluation suite for reproducible model comparisons."""
    names = list(PRIMARY_PRESETS.keys()) if not presets else list(presets)
    jobs: list[EvalEpisodeSpec] = []
    for name in names:
        if name not in PRIMARY_PRESETS:
            valid = ", ".join(PRIMARY_PRESETS.keys())
            raise ValueError(f"Unknown primary preset {name!r}. Valid presets: [{valid}]")
        preset = PRIMARY_PRESETS[name]
        chosen_seeds = preset.seeds[:max_per_preset] if max_per_preset is not None else preset.seeds
        for idx, seed in enumerate(chosen_seeds):
            variant = idx % 2
            cfg = preset.config.model_copy(
                update={
                    "max_steps": max_steps,
                    "task_family": task_family,
                    "counterfactual_variant": variant,
                    "randomize_factors": False,
                }
            )
            jobs.append(EvalEpisodeSpec(split="primary", preset=name, seed=seed, config=cfg))
    return jobs


def build_generalization_suite(
    *,
    episodes: int = 12,
    gen_seed: int | None = None,
    max_steps: int = 55,
    task_family: str = "auto",
) -> tuple[list[EvalEpisodeSpec], int]:
    """Generate fresh unseen missions with independently randomized solvable factors.

    Returns (episode_specs, generator_seed_used). When gen_seed is None, draws fresh OS entropy
    so every generalization run tests unseen worlds disjoint from dev and primary held-out seeds.
    """
    master_seed = int(gen_seed) if gen_seed is not None else secrets.randbelow(899_999_999) + 100_000
    rng = np.random.default_rng(master_seed)
    used: set[int] = set(ALL_PRIMARY_SEEDS)
    jobs: list[EvalEpisodeSpec] = []
    while len(jobs) < episodes:
        cand = int(rng.integers(GENERALIZATION_SEED_MIN, GENERALIZATION_SEED_MAX))
        if cand in used:
            continue
        used.add(cand)
        cfg = EnvConfig(
            task_family=task_family,  # type: ignore[arg-type]
            max_steps=max_steps,
            randomize_factors=True,
        ).resolve_for_seed(cand)
        jobs.append(EvalEpisodeSpec(split="generalization", preset="unseen_random", seed=cand, config=cfg))
    return jobs, master_seed


def suite_fingerprint(jobs: list[EvalEpisodeSpec]) -> str:
    """Short deterministic SHA-256 digest of the exact seeds and factors in an evaluation suite."""
    payload: list[dict[str, Any]] = [
        {
            "split": j.split,
            "preset": j.preset,
            "seed": j.seed,
            "task_family": j.config.task_family,
            "variant": j.config.counterfactual_variant,
            "factors": j.config.factors().model_dump(),
            "max_steps": j.config.max_steps,
        }
        for j in jobs
    ]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]
