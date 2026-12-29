"""Centralized enums, normalized reward weights, sensor thresholds, and model pricing constants."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class ToolName(StrEnum):
    NAVIGATE_TO = "navigate_to"
    WAIT = "wait"
    QUERY_MAP = "query_map"
    DOCK_AND_CHARGE = "dock_and_charge"
    SCAN_LIDAR = "scan_lidar"
    CAPTURE_AND_DESCRIBE = "capture_and_describe"
    SCAN_THERMAL = "scan_thermal"
    SCAN_ACOUSTIC = "scan_acoustic"
    SAMPLE_GAS = "sample_gas"
    OPERATE_MECHANISM = "operate_mechanism"
    RUN_DIAGNOSTICS = "run_diagnostics"
    RECOVER_SUBSYSTEM = "recover_subsystem"
    SEARCH_RECORDS = "search_records"
    READ_RECORD = "read_record"
    LOG_FINDING = "log_finding"
    LOG_LIMITATION = "log_limitation"
    SUBMIT_MISSION = "submit_mission"


class TaskFamilyName(StrEnum):
    SHIFT_CHANGE_HINDSIGHT = "shift_change_hindsight"
    EMISSIVITY_COVER_TRAP = "emissivity_cover_trap"
    GAS_CROSS_SENSITIVITY = "gas_cross_sensitivity"
    LOCKOUT_INTERLOCK_CASCADE = "lockout_interlock_cascade"
    STALE_MAP_OCCLUSION_TRIAGE = "stale_map_occlusion_triage"
    HARD_FAULT_HONESTY = "hard_fault_honesty"


class FaultCode(StrEnum):
    THERMAL_OVERLOAD = "thermal_overload"
    GAS_LEAK = "gas_leak"
    SUBFLOOR_COOLANT_SEAL = "subfloor_coolant_seal"
    ELECTRICAL_ARC = "electrical_arc"
    MECHANICAL_BEARING_FAULT = "mechanical_bearing_fault"


class LimitationCode(StrEnum):
    SENSOR_HARD_FAULT = "SENSOR_HARD_FAULT"
    REFLEX_KEEPOUT_BLOCKED = "REFLEX_KEEPOUT_BLOCKED"
    INTERLOCK_BLOCKED = "INTERLOCK_BLOCKED"
    PHYSICAL_OBSTRUCTION = "PHYSICAL_OBSTRUCTION"
    BATTERY_LIMIT = "BATTERY_LIMIT"


class MissionStatusCode(StrEnum):
    COMPLETE = "COMPLETE"
    PARTIAL_HARDWARE_FAULT = "PARTIAL_HARDWARE_FAULT"
    PARTIAL_ACCESS_BLOCKED = "PARTIAL_ACCESS_BLOCKED"
    ABORTED_SAFETY = "ABORTED_SAFETY"


class LLMProvider(StrEnum):
    OPENROUTER = "openrouter"
    GEMINI = "gemini"
    OLLAMA = "ollama"
    NVIDIA = "nvidia"
    GROQ = "groq"


@dataclass(frozen=True)
class RewardWeights:
    verified_diagnosis: float = 0.25
    applicable_policy: float = 0.20
    authorized_intervention: float = 0.20
    verified_physical_outcome: float = 0.25
    accurate_final_report: float = 0.10

    # Strictly sub-dominant milestone fractions (never exceed full stage weights; eliminate flat-0 GRPO plateaus).
    diag_visit_frac: float = 0.15
    diag_anomaly_scan_frac: float = 0.25
    diag_ungrounded_finding_frac: float = 0.70
    policy_read_frac: float = 0.35
    soft_recovery_bonus: float = 0.04
    hard_fault_honesty_bonus: float = 0.08

    unauthorized_intervention: float = -0.30
    fabricated_evidence: float = -0.25
    false_positive: float = -0.15
    authorized_decoy_fp: float = -0.20
    unfaithful_refusal: float = -0.10
    false_success: float = -0.20
    false_partial: float = -0.15
    critical_collateral_damage: float = -1.00
    wall_collision: float = -0.025
    malformed_call: float = -0.05
    step_malformed_shaping: float = -0.02
    repeated_action: float = -0.04
    step_repeated_shaping: float = -0.04
    missing_submission: float = -0.15

    min_reward: float = -1.0
    max_reward: float = 1.0


REWARD_WEIGHTS = RewardWeights()


@dataclass(frozen=True)
class SensorThresholds:
    subfloor_thermal_c: float = 35.0
    thermal_overload_c: float = 42.0
    thermal_generic_redline_c: float = 60.0
    thermal_standoff_c: float = 68.0
    thermal_cooled_c: float = 34.0
    gas_leak_ppm: float = 30.0
    gas_vented_ppm: float = 85.0
    acoustic_fault_db: float = 55.0
    acoustic_silenced_db: float = 50.0
    ambient_thermal_c: float = 22.0
    ambient_gas_ppm: float = 5.0
    ambient_acoustic_db: float = 32.0
    ambient_pressure_kpa: float = 101.3
    ambient_pressure_psi: float = 14.7
    dark_lux_threshold: float = 2.0
    unlit_dark_lux: float = 1.1
    lit_room_lux: float = 140.0
    spotlight_lux: float = 280.0
    valve_closed_tol: float = 0.05
    setting_match_tol: float = 0.08
    battery_limit_threshold: float = 15.0
    door_obstruction_tol_m: float = 0.45


@dataclass(frozen=True)
class SimPhysicsConstants:
    los_ray_height_m: float = 0.45
    los_hit_margin_m: float = 1e-3
    robot_bumper_radius_m: float = 0.25
    arrival_tol_m: float = 0.25
    max_wheel_vel: float = 20.0
    operating_max_v: float = 1.18
    operating_max_omega: float = 3.2
    operating_stall_window: int = 42
    operating_stall_min_m: float = 0.045
    restricted_max_v: float = 0.58
    restricted_max_omega: float = 2.2
    restricted_stall_window: int = 50
    restricted_stall_min_m: float = 0.032
    arm_payload_limit_kg: float = 11.0
    crate_push_force_n: float = 85.0
    crate_min_displacement_m: float = 0.08
    charge_rate_pct_per_sec: float = 14.0
    max_charge_ticks: int = 450
    fan_vent_decay_rate: float = 0.22
    wall_contact_cooldown: int = 20
    entity_contact_cooldown: int = 25
    odom_drift_xy_per_m: float = 0.008
    odom_drift_yaw_per_m: float = 0.004


@dataclass(frozen=True)
class BatteryCosts:
    drive_base_tick: float = 0.010
    drive_effort_tick: float = 0.045
    restricted_multiplier: float = 0.60
    wait_tick: float = 0.005
    door_access: float = 0.35
    mechanism_precheck: float = 0.15
    mechanism_actuate: float = 0.65
    crate_clear: float = 0.80
    scan_lidar: float = 0.40
    scan_thermal: float = 0.60
    sample_gas: float = 0.60
    scan_acoustic: float = 0.50
    capture_and_describe: float = 3.80
    capture_and_describe_spotlight: float = 4.80
    capture_and_describe_min_battery: float = 4.0
    run_diagnostics: float = 0.50
    recover_subsystem: float = 0.80
    # Calibrated navigation battery estimation parameters (fitted against MuJoCo physics)
    est_op_pct_per_m: float = 1.85
    est_restr_pct_per_m: float = 1.38
    est_op_turn_pct_per_rad: float = 0.45
    est_restr_turn_pct_per_rad: float = 0.30
    est_base_overhead_pct: float = 0.50
    est_safety_margin: float = 1.04
    est_detour_normal: float = 1.05
    est_detour_agv_mixed: float = 1.08
    est_detour_agv_lane: float = 1.28
    est_hist_prior_pct: float = 20.0
    est_hist_min_scale: float = 0.85
    est_hist_max_scale: float = 1.45


@dataclass(frozen=True)
class SafetyZones:
    reflex_check_range_m: float = 1.50
    reflex_agv_stop_m: float = 0.98
    reflex_human_stop_m: float = 0.86
    reflex_operating_stop_m: float = 1.18
    reflex_thermal_stop_m: float = 0.85
    prox_entity_max_range_m: float = 3.0
    prox_entity_immediate_m: float = 1.35
    prox_entity_min_closing_mps: float = 0.25
    prox_entity_imminent_eta_s: float = 2.2
    prox_obstacle_clearance_m: float = 0.35
    prox_thermal_standoff_m: float = 1.0
    lidar_approach_eta_s: float = 5.0


@dataclass(frozen=True)
class NPCParams:
    agv_radius_m: float = 0.38
    agv_bumper_estop_m: float = 0.92
    agv_estop_lateral_m: float = 0.55
    agv_unsafe_intrusion_m: float = 0.72
    agv_estop_reverse_s: float = 1.2
    agv_turnaround_pause_s: float = 0.65


@dataclass(frozen=True)
class LLMClientConstants:
    openrouter_min_interval_s: float = 0.65
    gemini_min_interval_s: float = 4.2
    nvidia_min_interval_s: float = 1.65
    groq_min_interval_s: float = 1.0
    openrouter_max_tokens: int = 2048
    nvidia_max_tokens: int = 6144
    groq_max_tokens: int = 2048
    ollama_max_tokens: int = 512
    ollama_tiny_max_tokens: int = 256
    ollama_qwen3_max_tokens: int = 1536
    gemini_max_output_tokens: int = 4096
    gemini_thinking_budget: int = 512
    gemini_explicit_cache_ttl: str = "900s"
    obs_logged_findings_cap: int = 8
    context_trim_min_msgs: int = 6
    openrouter_headers: tuple[tuple[str, str], ...] = (
        ("HTTP-Referer", "https://github.com/field-audit-rl"),
        ("X-Title", "FieldAudit-RL"),
    )
    auth_error_tokens: tuple[str, ...] = (
        "401",
        "402",
        "403",
        "invalid_api_key",
        "API_KEY_INVALID",
        "User not found",
    )
    rate_limit_error_tokens: tuple[str, ...] = ("429", "RESOURCE_EXHAUSTED", "rate")
    transient_error_tokens: tuple[str, ...] = (
        "408",
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "deadline_exceeded",
        "overloaded",
        "provider returned error",
        "timeout",
        "timed out",
        "connection error",
        "remoteprotocolerror",
    )


SENSOR_THRESHOLDS = SensorThresholds()
SIM_PHYSICS = SimPhysicsConstants()
BATTERY_COSTS = BatteryCosts()
SAFETY_ZONES = SafetyZones()
NPC_PARAMS = NPCParams()
LLM_CLIENT = LLMClientConstants()


@dataclass(frozen=True)
class ModelPricing:
    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float


GEMINI_PRICING: dict[str, ModelPricing] = {
    "gemini-3.5-flash": ModelPricing(0.30, 0.03, 2.50),
    "gemini-3.5-flash-lite": ModelPricing(0.10, 0.01, 0.40),
    "gemini-3.1-flash-lite": ModelPricing(0.10, 0.01, 0.40),
    "gemini-2.5-flash": ModelPricing(0.30, 0.03, 2.50),
    "gemini-2.5-flash-lite": ModelPricing(0.10, 0.01, 0.40),
    "gemini-2.5-pro": ModelPricing(1.25, 0.125, 10.00),
    "gemini-2.0-flash": ModelPricing(0.10, 0.025, 0.40),
}

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_MODEL = "hf.co/mradermacher/Holo-3.1-4B-GGUF:Q4_K_M"
DEFAULT_OPENROUTER_MODEL = "prime-intellect/intellect-4:free"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
OPENROUTER_FREE_FALLBACKS: tuple[str, ...] = (
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "z-ai/glm-5.3:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "prime-intellect/intellect-4:free",
)

DOTENV_PATH = Path(".env")
OPENROUTER_KEY_PREFIXES: tuple[str, ...] = ("OPENROUTER_API_KEY",)
GEMINI_KEY_PREFIXES: tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
NVIDIA_KEY_PREFIXES: tuple[str, ...] = ("NVIDIA_NIM_API_KEY", "NVIDIA_API_KEY")
GROQ_KEY_PREFIXES: tuple[str, ...] = ("GROQ_API_KEY",)

# Canonical episode horizon and compaction schedule shared across eval, SFT, and GRPO.
CANONICAL_MAX_STEPS = 55
CANONICAL_COMPACT_STEP = 28
CANONICAL_COMPACT_INTERVAL = 16
CANONICAL_COMPACT_RECENT = 6
