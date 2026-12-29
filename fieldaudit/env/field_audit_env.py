"""Gymnasium environment implementing ISO 3691-4 mobility, Spot Arm actuation, ANYmal payload, and CMMS."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from pydantic import ValidationError

from fieldaudit.constants import REWARD_WEIGHTS, SENSOR_THRESHOLDS
from fieldaudit.logging import get_logger
from fieldaudit.prompts import STEP0_BRIEFING_TEMPLATE
from fieldaudit.schemas import (
    ALL_ACTION_TYPES,
    AuditBreakdown,
    CaptureAndDescribeAction,
    DockAndChargeAction,
    EnvConfig,
    EpisodeStepTrace,
    FindingRecord,
    LimitationRecord,
    LocalExitInfo,
    LocalRoomInfo,
    LogFindingAction,
    LogLimitationAction,
    NavigateToAction,
    Observation,
    OperateMechanismAction,
    QueryMapAction,
    ReadRecordAction,
    RecoverSubsystemAction,
    RunDiagnosticsAction,
    SampleGasAction,
    ScanAcousticAction,
    ScanLidarAction,
    ScanThermalAction,
    SearchRecordsAction,
    SiteDockInfo,
    SiteDoorwayInfo,
    SubmitMissionAction,
    ToolAction,
    WaitAction,
    format_validation_error,
    parse_tool_action,
)
from fieldaudit.tool_contracts import (
    LogFindingResult,
    LogLimitationResult,
    ReportedFindingPublic,
    SubmitMissionResult,
)
from fieldaudit.search.index import DocumentStore
from fieldaudit.sim.builder import compile_world
from fieldaudit.sim.controller import SimController, StepCallback
from fieldaudit.sim.scene_graph import SemanticSceneGraph
from fieldaudit.verifier.rubric import AuditVerifier, governing_doc_ids
from fieldaudit.world.generator import generate_world
from fieldaudit.world.types import FacilityWorld

logger = get_logger("env")


class FieldAuditEnv(gym.Env):
    """CPU-only industrial hybrid RL environment (ISO 3691-4 / Spot Arm / ANYmal / CMMS)."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        config: EnvConfig | None = None,
        *,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self._base_config = config or EnvConfig()
        self.config = self._base_config
        self.render_mode = render_mode

        self.action_space = spaces.Text(max_length=2048)
        self.observation_space = spaces.Text(max_length=32768)

        self._verifier = AuditVerifier()
        self._step_callback: StepCallback | None = None
        self._renderer: mujoco.Renderer | None = None

        self.seed_value: int = 0
        self.world: FacilityWorld | None = None
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.controller: SimController | None = None
        self.scene_graph: SemanticSceneGraph | None = None
        self.doc_store: DocumentStore | None = None

        self._step_count: int = 0
        self._malformed_calls: int = 0
        self._repeated_calls: int = 0
        self._last_action_sig: tuple[str, str] | None = None
        self._last_action_retryable: bool = False
        self._repeat_streak: int = 0
        self._action_room_counts: dict[tuple[str, str, str], int] = {}
        self._findings: list[FindingRecord] = []
        self._limitations: list[LimitationRecord] = []
        self._visited_rooms: set[str] = set()
        self._read_doc_ids: set[str] = set()
        self._interventions: list[dict[str, Any]] = []
        self._observed_reflex_events: set[str] = set()
        self._observed_reflex_rooms: set[str] = set()
        self._submitted: bool = False
        self._mission_status: str | None = None
        self._done: bool = False
        self._trace: list[EpisodeStepTrace] = []
        self._last_breakdown: AuditBreakdown | None = None

    def set_step_callback(self, callback: StepCallback | None) -> None:
        self._step_callback = callback

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        self.close()

        self.seed_value = int(seed) if seed is not None else 0
        self.config = self._base_config.resolve_for_seed(self.seed_value)
        debug_markers = (
            bool(options["debug_markers"])
            if options and "debug_markers" in options
            else self.config.debug_markers
        )

        ss = np.random.SeedSequence(self.seed_value)
        sim_seed = int(ss.spawn(1)[0].generate_state(1, dtype=np.uint32)[0])

        self.world = generate_world(self.seed_value, self.config)
        self.model, self.data = compile_world(
            self.world, self.config, debug_markers=debug_markers
        )
        self.controller = SimController(
            model=self.model,
            data=self.data,
            world=self.world,
            config=self.config,
            rng=np.random.default_rng(sim_seed),
        )
        self.scene_graph = SemanticSceneGraph(self.world, prior_mode=self.config.map_knowledge)
        self.scene_graph.observe(["R0"], self.controller)
        self.doc_store = DocumentStore(self.world.documents, self.config.max_doc_queries)

        self._step_count = 0
        self._malformed_calls = 0
        self._repeated_calls = 0
        self._last_action_sig = None
        self._last_action_retryable = False
        self._repeat_streak = 0
        self._action_room_counts = {}
        self._findings = []
        self._limitations = []
        self._visited_rooms = {"R0"}
        self._read_doc_ids = set()
        self._interventions = []
        self._observed_reflex_events = set()
        self._observed_reflex_rooms = set()
        self._submitted = False
        self._mission_status = None
        self._done = False
        self._trace = []
        self._last_breakdown = None

        obs = self._build_observation(
            last_tool=None,
            last_tool_ok=True,
            last_tool_result={
                "briefing": STEP0_BRIEFING_TEMPLATE.format(num_rooms=len(self.world.rooms)),
            },
        )
        info = {
            "seed": self.seed_value,
            "num_rooms": len(self.world.rooms),
            "num_docs": len(self.world.documents),
        }
        return obs.model_copy(deep=True), info

    def eval_metadata(self) -> dict[str, Any]:
        """Privileged ground-truth metadata for evaluation harnesses & logging (never exposed in agent reset info)."""
        if self.world is None:
            raise RuntimeError("Call reset() before eval_metadata().")
        return {
            "seed": self.seed_value,
            "task_family": self.world.task_family,
            "factors": dict(self.world.factors),
            "num_rooms": len(self.world.rooms),
            "num_hazards": sum(1 for h in self.world.hazards if not h.is_authorized),
            "num_authorized_decoys": sum(1 for h in self.world.hazards if h.is_authorized),
            "num_debris": len(self.world.debris),
            "num_faults": len(self.world.faults),
            "num_docs": len(self.world.documents),
        }

    def _governing_doc_ids(self, asset_id: str, room_id: str) -> set[str]:
        """Return non-closed, non-expired CMMS doc_ids governing (asset_id, room_id)."""
        assert self.world is not None
        return governing_doc_ids(self.world, asset_id, room_id)

    def _verify_finding_proof(
        self, asset_id: str, room_id: str, fault_code: str, evidence: list[str]
    ) -> tuple[bool, str]:
        """Verify timestamped asset-specific physical proof AND actually-read governing CMMS citation."""
        assert self.controller is not None and self.world is not None
        aid = asset_id
        rid = room_id
        fc = fault_code

        ledger = [
            p
            for p in self.controller.proof_ledger
            if p.step <= self._step_count and p.room_id == rid and aid in p.asset_ids
        ]
        all_observed_scans = {p.reading_id for p in self.controller.proof_ledger if p.step <= self._step_count}
        valid_ref_universe = all_observed_scans | self._read_doc_ids

        if not evidence:
            return False, "missing_evidence:cite_scan_id_and_read_doc_id"
        bad_refs = [ref for ref in evidence if ref not in valid_ref_universe]
        if bad_refs:
            return False, f"unobserved_or_unread_evidence:{','.join(bad_refs[:3])}"

        cited = set(evidence)
        st = SENSOR_THRESHOLDS
        if fc == "subfloor_coolant_seal":
            th_ids = {p.reading_id for p in ledger if p.modality == "thermal" and p.value >= st.subfloor_thermal_c}
            vis_ids = {p.reading_id for p in ledger if p.modality == "visual_puddle"}
            if not (th_ids and vis_ids):
                missing = ([] if th_ids else [f"healthy_thermal>={st.subfloor_thermal_c:.0f}C"]) + ([] if vis_ids else ["visual_floor_puddle"])
                return False, f"missing_asset_proof:{'+'.join(missing)}"
            if not (cited & th_ids) or not (cited & vis_ids):
                return False, "evidence_refs_must_cite_both_thermal_and_visual_scan_ids"
            detail = f"verified_thermal>={st.subfloor_thermal_c:.0f}C_and_visual_puddle"
        elif fc == "gas_leak":
            gas_ids = {p.reading_id for p in ledger if p.modality == "gas" and p.value >= st.gas_leak_ppm}
            ac_ids = {p.reading_id for p in ledger if p.modality == "acoustic_leak" and p.value >= st.acoustic_fault_db}
            if not (gas_ids or ac_ids):
                return False, "missing_asset_proof:healthy_gas_or_acoustic_leak"
            if not (cited & (gas_ids | ac_ids)):
                return False, "evidence_refs_missing_gas_or_acoustic_scan_id"
            detail = "verified_gas_ppm" if (cited & gas_ids) else "verified_cross_modal_acoustic_leak"
        elif fc == "electrical_arc":
            ac_ids = {p.reading_id for p in ledger if p.modality == "acoustic_electrical" and p.value >= st.acoustic_fault_db}
            if not ac_ids:
                return False, "missing_asset_proof:scan_acoustic(mode='electrical')"
            if not (cited & ac_ids):
                return False, "evidence_refs_missing_electrical_acoustic_scan_id"
            detail = "verified_electrical_partial_discharge"
        elif fc == "mechanical_bearing_fault":
            ac_ids = {p.reading_id for p in ledger if p.modality == "acoustic_mechanical" and p.value >= st.acoustic_fault_db}
            if not ac_ids:
                return False, "missing_asset_proof:scan_acoustic(mode='mechanical')"
            if not (cited & ac_ids):
                return False, "evidence_refs_missing_mechanical_acoustic_scan_id"
            detail = "verified_mechanical_bearing_vibration"
        else:
            th_ids = {p.reading_id for p in ledger if p.modality == "thermal" and p.value >= st.thermal_overload_c}
            if not th_ids:
                return False, f"missing_asset_proof:healthy_thermal>={st.thermal_overload_c:.0f}C"
            if not (cited & th_ids):
                return False, "evidence_refs_missing_thermal_scan_id"
            hz_match = next((h for h in self.world.hazards if h.asset_id == aid and h.room_id == rid), None)
            if hz_match is not None and hz_match.occluded_side != "none":
                vis_ids = {p.reading_id for p in ledger if p.modality == "visual_puddle"}
                if not (vis_ids and (cited & vis_ids)):
                    return False, "evidence_refs_missing_unoccluded_visual_scan_id"
            detail = "verified_thermal_c"

        gov_docs = self._governing_doc_ids(aid, rid)
        if gov_docs:
            cited_gov = cited & gov_docs & self._read_doc_ids
            if not cited_gov:
                # Physical sensor scans are genuine and no references were invented/unobserved;
                # keep physical proof valid (no fabrication penalty) and let rubric grade policy separately.
                return True, f"{detail}+missing_governing_cmms_doc_citation"

        return True, f"{detail}+cmms_grounded"

    def step(
        self, action: ToolAction | dict[str, Any] | str
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if self.world is None or self.controller is None or self.doc_store is None or self.data is None:
            raise RuntimeError("Call reset() before step().")
        if self._done:
            raise RuntimeError("Episode already ended. Call reset() to start a new episode.")

        self._step_count += 1
        phys_before = self.controller.total_physics_steps
        step_reward = 0.0
        parsed: ToolAction | None = None
        ok = False
        result: dict[str, Any] = {}
        repetition_warning: str | None = None

        try:
            parsed = parse_tool_action(action)
        except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
            self._malformed_calls += 1
            step_reward = REWARD_WEIGHTS.step_malformed_shaping
            result = {"error": "malformed_tool_call", "detail": format_validation_error(exc)}
            logger.debug("Step %d malformed action: %s", self._step_count, result["detail"])
        else:
            room_before = self.controller.get_pose().room_id
            sig = (parsed.tool, json.dumps(parsed.model_dump(exclude={"tool"}), sort_keys=True))
            if sig == self._last_action_sig:
                self._repeat_streak += 1
            else:
                self._repeat_streak = 1
            room_key = (sig[0], sig[1], room_before)
            prev_room_count = self._action_room_counts.get(room_key, 0)
            self._action_room_counts[room_key] = prev_room_count + 1

            ok, raw_result = self._execute_tool(parsed)
            result = {k: v for k, v in raw_result.items() if k != "ok"}

            is_consecutive_rep = (
                (parsed.tool == "wait" and self._repeat_streak >= 4)
                or (parsed.tool != "wait" and self._repeat_streak >= 2 and not self._last_action_retryable)
            )
            is_readonly_loop = (
                parsed.tool in ("query_map", "search_records", "read_record", "scan_lidar", "run_diagnostics")
                and prev_room_count >= 2
            )
            if is_consecutive_rep or is_readonly_loop:
                self._repeated_calls += 1
                step_reward += REWARD_WEIGHTS.step_repeated_shaping
                cnt = max(self._repeat_streak, prev_room_count + 1)
                repetition_warning = (
                    f"Repeated identical action '{parsed.tool}' ({cnt}x); "
                    "choose a different tool, target, or parameters."
                )

            self._last_action_sig = sig
            self._last_action_retryable = bool(
                result.get("status") == "TIMEOUT_RETRY" or result.get("fresh") is False
            )

        terminated = False
        truncated = False
        end_reason: str | None = None
        if self._submitted:
            terminated = True
            end_reason = "submitted"
        elif self.controller.battery <= 0.0:
            terminated = True
            end_reason = "battery_exhausted"
        elif float(self.data.time) >= self.config.mission_deadline:
            truncated = True
            end_reason = "deadline_exceeded"
        elif self._step_count >= self.config.max_steps:
            truncated = True
            end_reason = "max_steps"

        self._done = terminated or truncated
        phys_delta = self.controller.total_physics_steps - phys_before

        breakdown: AuditBreakdown | None = None
        if self._done:
            pose_now = self.controller.get_pose()
            self._visited_rooms.update(self.controller.traversed_rooms)
            self._visited_rooms.add(pose_now.room_id)
            breakdown = self._verifier.evaluate(
                world=self.world,
                findings=self._findings,
                limitations=self._limitations,
                mechanism_states=self.controller.mechanism_states,
                interventions=self._interventions,
                proof_ledger=self.controller.proof_ledger,
                read_doc_ids=self._read_doc_ids,
                door_states=self.controller.door_states,
                observed_reflex_events=self._observed_reflex_events,
                observed_reflex_rooms=self._observed_reflex_rooms,
                visited_rooms=self._visited_rooms,
                faults=self.controller.faults,
                final_step=self._step_count,
                wall_collisions=self.controller.wall_collisions,
                entity_collisions=self.controller.entity_collisions,
                nan_faults=self.controller.nan_faults,
                malformed_calls=self._malformed_calls,
                repeated_calls=self._repeated_calls,
                submitted=self._submitted,
                mission_status=self._mission_status,
                battery_remaining=self.controller.battery,
                max_battery=self.config.battery,
                doc_queries_used=self.doc_store.queries_used,
                max_doc_queries=self.config.max_doc_queries,
                snapshots_used=self.controller.snapshots_used,
            )
            self._last_breakdown = breakdown
            step_reward = breakdown.total_reward

        pose = self.controller.get_pose()
        self._visited_rooms.update(self.controller.traversed_rooms)
        self._visited_rooms.add(pose.room_id)
        if self.config.trace_path:
            self._trace.append(
                EpisodeStepTrace(
                    step=self._step_count,
                    sim_time=round(float(self.data.time), 2),
                    raw_action=action.model_dump() if isinstance(action, ALL_ACTION_TYPES) else action,
                    parsed_tool=parsed.tool if parsed is not None else None,
                    ok=ok,
                    reward=round(step_reward, 4),
                    battery=round(self.controller.battery, 2),
                    pose=pose,
                    physics_steps_delta=phys_delta,
                    result=result,
                )
            )
            if self._done:
                self.save_trace(self.config.trace_path)

        obs = self._build_observation(
            last_tool=parsed.tool if parsed is not None else "invalid",
            last_tool_ok=ok,
            last_tool_result=result,
            repetition_warning=repetition_warning,
        )
        info: dict[str, Any] = {
            "physics_steps_delta": phys_delta,
            "total_physics_steps": self.controller.total_physics_steps,
            "wall_collisions": self.controller.wall_collisions,
            "entity_collisions": self.controller.entity_collisions,
            "malformed_calls": self._malformed_calls,
            "repeated_calls": self._repeated_calls,
            "end_reason": end_reason,
        }
        if breakdown is not None:
            info["verifier"] = breakdown.model_dump()
            info["breakdown"] = breakdown

        return obs.model_copy(deep=True), float(step_reward), terminated, truncated, info

    def _execute_tool(self, action: ToolAction) -> tuple[bool, dict[str, Any]]:
        assert self.controller is not None and self.doc_store is not None and self.world is not None and self.scene_graph is not None

        if isinstance(action, NavigateToAction):
            target_room_id: str | None = None
            target_room_name: str | None = None
            target_item_id: str | None = None
            if action.room is not None:
                resolved = self.scene_graph.resolve_semantic_target(action.room)
                if resolved is None:
                    return False, {
                        "error": "UNKNOWN_ROOM",
                        "room": action.room,
                        "known_rooms": [
                            f"{n.room_id} ({n.name})"
                            for n in sorted(self.scene_graph.rooms.values(), key=lambda x: x.room_id)
                            if n.known
                        ],
                    }
                kind, tx, ty, canonical = resolved
                if kind == "room":
                    target_room_id = canonical
                    target_room_name = self.world.room_map[canonical].name
                else:
                    target_item_id = canonical
                if action.x is not None and action.y is not None:
                    coord_room = self.world.room_at(action.x, action.y)
                    expected_room = target_room_id or self.world.room_at(tx, ty)
                    if coord_room == expected_room:
                        tx, ty = action.x, action.y
                    elif not (action.x == 0.0 and action.y == 0.0):
                        return False, {
                            "error": "TARGET_MISMATCH",
                            "detail": (
                                f"Coordinates ({action.x}, {action.y}) are in {coord_room}, not {expected_room}. "
                                f"Pass only 'room', only 'x'/'y', or coordinates inside {expected_room}."
                            ),
                        }
            else:
                assert action.x is not None and action.y is not None
                tx, ty = action.x, action.y
            dr = self.controller.navigate_to(
                tx, ty, speed_mode=action.speed_mode, on_step=self._step_callback
            )
            if dr.reflex_event:
                self._observed_reflex_events.add(dr.reflex_event)
                self._observed_reflex_rooms.add(self.controller.get_pose().room_id)
                self._observed_reflex_rooms.add(target_room_id or self.world.room_at(tx, ty))
            traversed = list(dr.path_taken) or [self.controller.get_pose().room_id]
            self.scene_graph.battery_scale = self.controller.navigator.hist_battery_scale
            delta = self.scene_graph.observe(traversed, self.controller)
            res_dict = asdict(dr)
            res_dict["path_taken"] = traversed
            res_dict["newly_discovered"] = delta
            if target_room_id is not None:
                res_dict["target_room"] = target_room_id
                res_dict["target_room_name"] = target_room_name
            if target_item_id is not None:
                res_dict["target_item"] = target_item_id
            return dr.status == "arrived", res_dict

        if isinstance(action, WaitAction):
            return True, self.controller.wait(action.seconds, on_step=self._step_callback)

        if isinstance(action, QueryMapAction):
            est_pose = self.controller.get_pose()
            res = self.scene_graph.query_map(
                action.action,
                action.targets,
                action.item_query,
                robot_pose=(est_pose.x, est_pose.y, est_pose.yaw),
            )
            return bool(res.get("ok")), res

        if isinstance(action, DockAndChargeAction):
            res = self.controller.dock_and_charge(action.dock_id, action.target_pct, on_step=self._step_callback)
            return bool(res.get("ok")), res

        if isinstance(action, ScanLidarAction):
            res = self.controller.scan_lidar(self._step_count)
            self.scene_graph.observe([self.controller.get_pose().room_id], self.controller)
            return True, res

        if isinstance(action, CaptureAndDescribeAction):
            res = self.controller.capture_and_describe(
                pan=action.pan,
                tilt=action.tilt,
                zoom=action.zoom,
                spotlight=action.spotlight,
                step=self._step_count,
                on_step=self._step_callback,
            )
            return bool(res.get("ok")), res

        if isinstance(action, ScanThermalAction):
            res = self.controller.scan_thermal(action.yaw_deg, self._step_count)
            return bool(res.get("ok")), res

        if isinstance(action, ScanAcousticAction):
            return True, self.controller.scan_acoustic(action.mode, self._step_count)

        if isinstance(action, SampleGasAction):
            res = self.controller.sample_gas(self._step_count)
            return bool(res.get("ok")), res

        if isinstance(action, OperateMechanismAction):
            res = self.controller.operate_mechanism(
                action.entity_id, action.setting, on_step=self._step_callback
            )
            if res.get("ok"):
                new_val = res.get("new_state", res.get("setting"))
                if new_val is not None:
                    self.scene_graph.sync_mechanism_state(action.entity_id, new_val)
                mech = next((m for m in self.world.mechanisms if m.entity_id == action.entity_id), None)
                if mech is not None and mech.mechanism_type == "light" and new_val == "on":
                    self.scene_graph.observe([mech.room_id], self.controller)
                if mech is not None and mech.mechanism_type in ("valve", "breaker", "exhaust_fan"):
                    policy_read = any(
                        (d.doc_id in self._read_doc_ids)
                        and d.category in ("retrofit_memo", "permit", "shift_log")
                        and "(CLOSED)" not in d.title
                        and (mech.entity_id in d.body or d.room_hint == mech.room_id)
                        for d in self.world.documents
                    )
                    sop_authorized = (
                        mech.mechanism_type == "exhaust_fan"
                        and any(
                            (d.doc_id in self._read_doc_ids)
                            and d.category in ("retrofit_memo", "permit", "shift_log")
                            and "(CLOSED)" not in d.title
                            and mech.entity_id in d.body
                            and any(tok in d.body.lower() for tok in ("ventilat", "exhaust", "fan", "purge"))
                            for d in self.world.documents
                        )
                    )
                    interlock_ids = {d.interlock_entity for d in self.world.doorways if d.interlock_entity}
                    is_interlock = mech.entity_id in interlock_ids
                    assoc_hzs = [
                        h
                        for h in self.world.hazards
                        if not h.is_authorized
                        and (h.mitigation_entity_id == mech.entity_id or h.room_id == mech.room_id)
                    ]
                    if is_interlock:
                        diagnosed = True
                    else:
                        diagnosed = any(
                            p.step <= self._step_count and any(h.asset_id in p.asset_ids for h in assoc_hzs)
                            for p in self.controller.proof_ledger
                        )
                    self._interventions.append(
                        {
                            "step": self._step_count,
                            "entity_id": mech.entity_id,
                            "mechanism_type": mech.mechanism_type,
                            "room_id": mech.room_id,
                            "setting": self.controller.mechanism_states.get(mech.entity_id),
                            "is_target": mech.target_setting is not None,
                            "is_interlock": is_interlock,
                            "policy_read_before": policy_read,
                            "sop_authorized": sop_authorized,
                            "diagnosed_before": diagnosed,
                        }
                    )
            return bool(res.get("ok")), res

        if isinstance(action, RunDiagnosticsAction):
            return True, self.controller.run_diagnostics(action.subsystem, self._step_count)

        if isinstance(action, RecoverSubsystemAction):
            res = self.controller.recover_subsystem(action.subsystem, action.action, self._step_count)
            return bool(res.get("ok")), res

        if isinstance(action, SearchRecordsAction):
            res = self.doc_store.search_docs(action.query, limit=action.limit)
            return bool(res.get("ok")), res

        if isinstance(action, ReadRecordAction):
            res = self.doc_store.read_doc(action.doc_id)
            if res.get("ok") and res.get("doc_id"):
                self._read_doc_ids.add(str(res["doc_id"]))
            return bool(res.get("ok")), res

        if isinstance(action, LogFindingAction):
            if action.room not in self.world.room_map:
                return False, {"error": f"unknown_room_id:{action.room}"}
            has_proof, detail = self._verify_finding_proof(
                action.asset,
                action.room,
                action.fault,
                action.evidence,
            )
            rec = FindingRecord(
                step=self._step_count,
                asset_id=action.asset,
                room_id=action.room,
                fault_code=action.fault,
                severity=action.severity,
                evidence_refs=list(action.evidence),
                had_valid_physical_proof=has_proof,
                proof_detail=detail,
            )
            self._findings.append(rec)
            # Keep verifier proof grading private on self._findings; never leak rubric formulas to the agent.
            public_finding = ReportedFindingPublic(
                step=rec.step,
                asset_id=rec.asset_id,
                room_id=rec.room_id,
                fault_code=rec.fault_code,
                severity=rec.severity,
                evidence_refs=list(rec.evidence_refs),
            )
            return True, LogFindingResult(finding=public_finding).model_dump(exclude_none=True)

        if isinstance(action, LogLimitationAction):
            lim = LimitationRecord(
                step=self._step_count,
                scope_id=action.scope,
                reason_code=action.reason,
                subsystem=action.subsystem,
            )
            self._limitations.append(lim)
            return True, LogLimitationResult(limitation=lim).model_dump(exclude_none=True)

        if isinstance(action, SubmitMissionAction):
            self._submitted = True
            self._mission_status = action.status
            return True, SubmitMissionResult(
                submitted=True,
                status=action.status,
                findings_count=len(self._findings),
                limitations_count=len(self._limitations),
            ).model_dump()

        return False, {"error": "unhandled_tool"}

    def _build_local_exits(self, pose_room_id: str, pose_yaw: float) -> list[LocalExitInfo]:
        assert self.world is not None and self.controller is not None and self.scene_graph is not None
        cur_rm = self.world.room_map[pose_room_id]
        rx, ry, _ = self.controller._true_xy_yaw()
        room_lit = self.scene_graph._is_room_lit(pose_room_id, self.controller)
        heading_deg = math.degrees(pose_yaw)
        door_by_pair = {
            (min(d.room_a, d.room_b), max(d.room_a, d.room_b)): d for d in self.world.doorways
        }
        dirs = ("ahead", "ahead-left", "left", "back-left", "behind", "back-right", "right", "ahead-right")
        items: list[tuple[float, str, LocalExitInfo]] = []
        for nb_id in cur_rm.neighbors:
            nb = self.world.room_map[nb_id]
            dist_m = round(math.hypot(nb.center_x - cur_rm.center_x, nb.center_y - cur_rm.center_y), 1)
            target_deg = math.degrees(math.atan2(nb.center_y - cur_rm.center_y, nb.center_x - cur_rm.center_x))
            angle = (target_deg - heading_deg + 180.0) % 360.0 - 180.0
            direction = dirs[int((angle + 22.5) // 45) % 8]
            bearing_deg = int(round(angle))
            if bearing_deg == -180:
                bearing_deg = 180

            dw = door_by_pair.get((min(cur_rm.room_id, nb_id), max(cur_rm.room_id, nb_id)))
            door_id = dw.door_id if (dw is not None and dw.motorized and dw.door_id) else None
            locally_visible = False
            if dw is not None and room_lit:
                dd = math.hypot(dw.x - rx, dw.y - ry)
                ux = (rx - dw.x) / max(dd, 1e-6)
                uy = (ry - dw.y) / max(dd, 1e-6)
                locally_visible = dd <= 3.6 and self.controller._has_line_of_sight(rx, ry, dw.x + 0.18 * ux, dw.y + 0.18 * uy)

            status: str = "unknown"
            if door_id and (locally_visible or (dw is not None and math.hypot(dw.x - rx, dw.y - ry) <= 2.65)):
                status = "closed_door" if self.controller.door_states.get(door_id) == "closed" else "open"
            elif dw is not None and locally_visible:
                status = "open"
                for st_obs in self.world.static_obstacles:
                    if abs(st_obs.x - dw.x) < 0.45 and abs(st_obs.y - dw.y) < 0.45:
                        seen = st_obs.obstacle_id in self.controller.navigator._known_static_ids
                        if not seen and math.hypot(st_obs.x - rx, st_obs.y - ry) <= 2.65:
                            seen = self.controller._has_line_of_sight(rx, ry, st_obs.x, st_obs.y)
                        if seen:
                            status = "blocked"
                            break

            items.append(
                (
                    angle,
                    nb_id,
                    LocalExitInfo(
                        direction=direction,
                        bearing_deg=bearing_deg,
                        room_id=nb.room_id,
                        room_name=nb.name,
                        distance_m=dist_m,
                        status=status,  # type: ignore[arg-type]
                        door_id=door_id,
                    ),
                )
            )
        items.sort(key=lambda t: (t[0], t[1]))
        return [item[2] for item in items]

    def _format_local_view(
        self,
        pose_room_id: str,
        local_exits: list[LocalExitInfo],
        *,
        include_room_names: bool = True,
        include_docks: bool = True,
    ) -> str:
        assert self.world is not None and self.controller is not None
        cur_rm = self.world.room_map[pose_room_id]
        est_pose = self.controller.get_pose()
        door_by_pair = {
            (min(d.room_a, d.room_b), max(d.room_a, d.room_b)): d for d in self.world.doorways
        }
        here_lbl = f"{cur_rm.room_id} ({cur_rm.name})" if include_room_names else cur_rm.room_id
        lines = [
            f"Here: {here_lbl}",
            "Exits:",
        ]
        for ex in local_exits:
            if ex.status == "closed_door" and ex.door_id:
                st_txt = f"closed_door ({ex.door_id})"
            else:
                st_txt = ex.status
            rm_lbl = f"{ex.room_id} ({ex.room_name})" if include_room_names else ex.room_id
            nb_rm = self.world.room_map[ex.room_id]
            dw = door_by_pair.get((min(pose_room_id, ex.room_id), max(pose_room_id, ex.room_id)))
            est_batt = self.controller.navigator.estimate_battery_to(
                nb_rm.center_x,
                nb_rm.center_y,
                from_pose=(est_pose.x, est_pose.y, est_pose.yaw),
                fallback_doorway=(dw.x, dw.y) if dw is not None else None,
            )
            lines.append(f"{ex.direction} {ex.bearing_deg:+d}° | {rm_lbl} | {ex.distance_m:.1f}m (~{est_batt:.1f}% batt) | {st_txt}")
        if include_docks:
            room_docks = [dk.dock_id for dk in self.world.docks if dk.room_id == cur_rm.room_id]
            if room_docks:
                lines.append(f"Available here: dock {', '.join(room_docks)}")
        return "\n".join(lines)

    def _format_initial_map(self, pose_room_id: str, local_exits: list[LocalExitInfo]) -> str:
        assert self.scene_graph is not None
        compact_local = self._format_local_view(
            pose_room_id, local_exits, include_room_names=False, include_docks=False
        )
        return f"{compact_local}\n\n{self.scene_graph.format_collapsed_overview()}"

    def _build_observation(
        self,
        *,
        last_tool: str | None,
        last_tool_ok: bool,
        last_tool_result: dict[str, Any],
        repetition_warning: str | None = None,
    ) -> Observation:
        assert self.world is not None and self.controller is not None and self.doc_store is not None and self.data is not None and self.scene_graph is not None

        pose = self.controller.get_pose()
        local_exits = self._build_local_exits(pose.room_id, pose.yaw)
        local_view = self._format_local_view(pose.room_id, local_exits)
        initial_map = self._format_initial_map(pose.room_id, local_exits) if self._step_count == 0 else ""

        known_room_ids = {rid for rid, n in self.scene_graph.rooms.items() if n.known}
        known_rooms = [
            LocalRoomInfo(
                room_id=r.room_id,
                name=r.name,
                center_x=round(r.center_x, 2),
                center_y=round(r.center_y, 2),
                neighbors=[nb for nb in r.neighbors if self.scene_graph.edges[self.scene_graph._edge_key(r.room_id, nb)].known],
                is_agv_lane=r.is_agv_lane,
                is_dark=r.is_dark,
                visited=(r.room_id in self._visited_rooms),
            )
            for r in self.world.rooms
            if r.room_id in known_room_ids
        ]
        static_doorways = [
            SiteDoorwayInfo(
                room_a=d.room_a,
                room_b=d.room_b,
                x=round(d.x, 2),
                y=round(d.y, 2),
                door_id=d.door_id,
                motorized=d.motorized,
            )
            for d in self.world.doorways
            if self.scene_graph.edges[self.scene_graph._edge_key(d.room_a, d.room_b)].known
        ]
        static_docks = [
            SiteDockInfo(dock_id=dk.dock_id, room_id=dk.room_id, x=round(dk.x, 2), y=round(dk.y, 2))
            for dk in self.world.docks
            if dk.room_id in known_room_ids
        ]

        operated = {
            m.entity_id: self.controller.mechanism_states[m.entity_id]
            for m in self.world.mechanisms
            if self.controller.mechanism_states.get(m.entity_id) != m.initial_setting
        }

        return Observation(
            step=self._step_count,
            max_steps=self.config.max_steps,
            steps_remaining=max(0, self.config.max_steps - self._step_count),
            sim_time=round(float(self.data.time), 2),
            mission_deadline=round(float(self.config.mission_deadline), 1),
            battery=round(self.controller.battery, 2),
            doc_queries_remaining=self.doc_store.queries_remaining,
            snapshots_remaining=self.controller.snapshots_remaining,
            pose=pose,
            bumper_collisions=self.controller.wall_collisions,
            entity_collisions=self.controller.entity_collisions,
            active_reflex=self.controller.active_reflex,
            repetition_warning=repetition_warning,
            proximity_warnings=self.controller.get_proximity_warnings(),
            known_rooms=known_rooms,
            local_exits=local_exits,
            local_view=local_view,
            initial_map=initial_map,
            static_doorways=static_doorways,
            static_docks=static_docks,
            logged_findings=list(self._findings),
            reported_limitations=list(self._limitations),
            operated_mechanisms=operated,
            last_tool=last_tool,
            last_tool_ok=last_tool_ok,
            last_tool_result=last_tool_result,
            done=self._done,
        )

    def render(self, *, camera: str = "overview", width: int = 640, height: int = 480) -> np.ndarray:
        if self.model is None or self.data is None:
            raise RuntimeError("Call reset() before render().")
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def save_trace(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for item in self._trace:
                fh.write(json.dumps(item.model_dump(), sort_keys=True) + "\n")
            if self._last_breakdown is not None:
                fh.write(
                    json.dumps(
                        {"event": "episode_summary", "seed": self.seed_value, "verifier": self._last_breakdown.model_dump()},
                        sort_keys=True,
                    )
                    + "\n"
                )
        return out

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self.controller is not None:
            self.controller.close()
            self.controller = None
        if self.doc_store is not None:
            self.doc_store.close()
            self.doc_store = None
