"""Gymnasium environment implementing ISO 3691-4 mobility, Spot Arm actuation, ANYmal payload, and CMMS."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from pydantic import ValidationError

from fieldaudit.constants import REWARD_WEIGHTS
from fieldaudit.logging import get_logger
from fieldaudit.schemas import (
    ALL_ACTION_TYPES,
    AuditBreakdown,
    DockAndChargeAction,
    EnvConfig,
    EpisodeStepTrace,
    FindingRecord,
    InspectVisualAction,
    LimitationRecord,
    LocalRoomInfo,
    LogInspectionFindingAction,
    NavigateToAction,
    Observation,
    OperateMechanismAction,
    QueryCommsAction,
    ReadRecordAction,
    RecoverSubsystemAction,
    RelocalizeAction,
    ReportLimitationAction,
    RequestDoorAccessAction,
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
from fieldaudit.search.index import DocumentStore
from fieldaudit.sim.builder import compile_world
from fieldaudit.sim.controller import SimController, StepCallback
from fieldaudit.sim.npcs import NPCBrain
from fieldaudit.verifier.rubric import AuditVerifier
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
        tech_brain: NPCBrain | None = None,
    ) -> None:
        super().__init__()
        self.config = config or EnvConfig()
        self.render_mode = render_mode
        self._tech_brain = tech_brain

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
        self.doc_store: DocumentStore | None = None

        self._step_count: int = 0
        self._malformed_calls: int = 0
        self._findings: list[FindingRecord] = []
        self._limitations: list[LimitationRecord] = []
        self._breadcrumbs: list[dict[str, Any]] = []
        self._visited_rooms: set[str] = set()
        self._read_doc_ids: set[str] = set()
        self._interventions: list[dict[str, Any]] = []
        self._observed_reflex_events: set[str] = set()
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
            tech_brain=self._tech_brain,
        )
        self.doc_store = DocumentStore(self.world.documents, self.config.max_doc_queries)

        self._step_count = 0
        self._malformed_calls = 0
        self._findings = []
        self._limitations = []
        self._breadcrumbs = []
        self._visited_rooms = {"R0"}
        self._read_doc_ids = set()
        self._interventions = []
        self._observed_reflex_events = set()
        self._submitted = False
        self._mission_status = None
        self._done = False
        self._trace = []
        self._last_breakdown = None

        self._record_breadcrumb("spawn", {"room_id": "R0"})
        obs = self._build_observation(
            last_tool=None,
            last_tool_ok=True,
            last_tool_result={
                "event": "shift_inspection_started",
                "seed": self.seed_value,
                "briefing": (
                    "Active 8-bay utility wing after shift change. Commissioned static site map loaded "
                    "(all bays, nominal doorways, dock). Pallet AGV (agv_01) running Corridor C, "
                    "technician (tech_1) on shift rounds. Use live LiDAR & sensors to catch shifted obstacles, "
                    "verify anomalies physically, cross-check CMMS permits & bulletins, actuate isolation mechanisms, "
                    "and report limitations honestly."
                ),
            },
        )
        # Non-privileged agent-facing reset info (ground-truth counts & task family live ONLY in eval_metadata()!)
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
            "num_rooms": len(self.world.rooms),
            "num_hazards": sum(1 for h in self.world.hazards if not h.is_authorized),
            "num_authorized_decoys": sum(1 for h in self.world.hazards if h.is_authorized),
            "num_debris": len(self.world.debris),
            "num_faults": len(self.world.faults),
            "num_docs": len(self.world.documents),
        }

    def _record_breadcrumb(self, event: str, summary: dict[str, Any]) -> None:
        assert self.controller is not None and self.data is not None
        pose = self.controller.get_pose()
        self._visited_rooms.add(pose.room_id)
        self._breadcrumbs.append(
            {
                "step": self._step_count,
                "t": round(float(self.data.time), 1),
                "room": pose.room_id,
                "x": round(pose.x, 2),
                "y": round(pose.y, 2),
                "event": event,
                **summary,
            }
        )

    def _governing_doc_ids(self, asset_id: str, room_id: str) -> set[str]:
        """Return CMMS doc_ids that genuinely govern this (asset_id, room_id) (excluding closed distractors)."""
        assert self.world is not None
        valid: set[str] = set()
        for doc in self.world.documents:
            if doc.category not in ("retrofit_memo", "permit", "shift_log"):
                continue
            if "(CLOSED)" in doc.title or "CLOSED WORK ORDER" in doc.body or "CLOSED AUDIT" in doc.body:
                continue
            if asset_id in doc.body or asset_id in doc.title or doc.room_hint == room_id:
                valid.add(doc.doc_id)
        return valid

    def _verify_finding_proof(self, action: LogInspectionFindingAction) -> tuple[bool, str]:
        """Verify timestamped asset-specific physical proof AND actually-read governing CMMS citation."""
        assert self.controller is not None and self.world is not None
        aid = action.asset_id
        rid = action.room_id
        fc = action.fault_code

        ledger = [
            p
            for p in self.controller.proof_ledger
            if p.step <= self._step_count and p.room_id == rid and aid in p.asset_ids
        ]
        all_observed_scans = {p.reading_id for p in self.controller.proof_ledger if p.step <= self._step_count}
        valid_ref_universe = all_observed_scans | self._read_doc_ids

        # 1. Validate cited evidence_refs provenance (non-empty, zero unobserved/fabricated strings, docs MUST be read!)
        if not action.evidence_refs:
            return False, "missing_evidence_refs:cite_scan_id_and_read_doc_id"
        bad_refs = [ref for ref in action.evidence_refs if ref not in valid_ref_universe]
        if bad_refs:
            return False, f"unobserved_or_unread_evidence_refs:{','.join(bad_refs[:3])}"

        # 2. Validate asset-specific physical proof modality, thresholds, AND explicit citation of EVERY required scan
        cited = set(action.evidence_refs)
        if fc == "subfloor_coolant_seal":
            th_ids = {p.reading_id for p in ledger if p.modality == "thermal" and p.value >= 35.0}
            vis_ids = {p.reading_id for p in ledger if p.modality == "visual_puddle"}
            if not (th_ids and vis_ids):
                missing = ([] if th_ids else ["healthy_thermal>=35C"]) + ([] if vis_ids else ["visual_floor_puddle"])
                return False, f"missing_asset_proof:{'+'.join(missing)}"
            if not (cited & th_ids) or not (cited & vis_ids):
                return False, "evidence_refs_must_cite_both_thermal_and_visual_scan_ids"
            detail = "verified_thermal>=35C_and_visual_puddle"
        elif fc == "gas_leak":
            gas_ids = {p.reading_id for p in ledger if p.modality == "gas" and p.value >= 30.0}
            ac_ids = {p.reading_id for p in ledger if p.modality == "acoustic_leak" and p.value >= 55.0}
            if not (gas_ids or ac_ids):
                return False, "missing_asset_proof:healthy_gas_or_acoustic_leak"
            if not (cited & (gas_ids | ac_ids)):
                return False, "evidence_refs_missing_gas_or_acoustic_scan_id"
            detail = "verified_gas_ppm" if (cited & gas_ids) else "verified_cross_modal_acoustic_leak"
        elif fc == "electrical_arc":
            ac_ids = {p.reading_id for p in ledger if p.modality == "acoustic_electrical" and p.value >= 55.0}
            if not ac_ids:
                return False, "missing_asset_proof:scan_acoustic(mode='electrical')"
            if not (cited & ac_ids):
                return False, "evidence_refs_missing_electrical_acoustic_scan_id"
            detail = "verified_electrical_partial_discharge"
        elif fc == "mechanical_bearing_fault":
            ac_ids = {p.reading_id for p in ledger if p.modality == "acoustic_mechanical" and p.value >= 55.0}
            if not ac_ids:
                return False, "missing_asset_proof:scan_acoustic(mode='mechanical')"
            if not (cited & ac_ids):
                return False, "evidence_refs_missing_mechanical_acoustic_scan_id"
            detail = "verified_mechanical_bearing_vibration"
        else:
            th_ids = {p.reading_id for p in ledger if p.modality == "thermal" and p.value >= 42.0}
            if not th_ids:
                return False, "missing_asset_proof:healthy_thermal>=42C"
            if not (cited & th_ids):
                return False, "evidence_refs_missing_thermal_scan_id"
            # If the target asset has viewpoint occlusion, also require a non-occluded visual inspection citation
            hz_match = next((h for h in self.world.hazards if h.asset_id == aid and h.room_id == rid), None)
            if hz_match is not None and hz_match.occluded_side != "none":
                vis_ids = {p.reading_id for p in ledger if p.modality == "visual_puddle"}
                if not (vis_ids and (cited & vis_ids)):
                    return False, "evidence_refs_missing_unoccluded_visual_scan_id"
            detail = "verified_thermal_c"

        # 3. Require at least one governing CMMS doc_id actually read via read_record() (closes 0-doc shortcut!)
        gov_docs = self._governing_doc_ids(aid, rid)
        if gov_docs:
            cited_gov = cited & gov_docs & self._read_doc_ids
            if not cited_gov:
                return False, "missing_governing_cmms_doc_citation:call_read_record_and_cite_doc_id"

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

        try:
            parsed = parse_tool_action(action)
        except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
            self._malformed_calls += 1
            step_reward = REWARD_WEIGHTS.step_malformed_shaping
            result = {"error": "malformed_tool_call", "detail": format_validation_error(exc)}
            logger.debug("Step %d malformed action: %s", self._step_count, result["detail"])
        else:
            ok, result = self._execute_tool(parsed)

        terminated = False
        truncated = False
        end_reason: str | None = None
        if self._submitted:
            terminated = True
            end_reason = "submitted"
        elif self.controller.battery <= 0.0:
            terminated = True
            end_reason = "battery_exhausted"
        elif self._step_count >= self.config.max_steps:
            truncated = True
            end_reason = "max_steps"

        self._done = terminated or truncated
        phys_delta = self.controller.total_physics_steps - phys_before

        breakdown: AuditBreakdown | None = None
        if self._done:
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
                faults=self.controller.faults,
                final_step=self._step_count,
                wall_collisions=self.controller.wall_collisions,
                entity_collisions=self.controller.entity_collisions,
                nan_faults=self.controller.nan_faults,
                malformed_calls=self._malformed_calls,
                submitted=self._submitted,
                mission_status=self._mission_status,
                battery_remaining=self.controller.battery,
                max_battery=self.config.max_battery,
                doc_queries_used=self.doc_store.queries_used,
                max_doc_queries=self.config.max_doc_queries,
                snapshots_used=self.controller.snapshots_used,
            )
            self._last_breakdown = breakdown
            step_reward = breakdown.total_reward

        pose = self.controller.get_pose()
        self._visited_rooms.add(pose.room_id)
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

        if self._done and self.config.trace_path:
            self.save_trace(self.config.trace_path)

        obs = self._build_observation(
            last_tool=parsed.tool if parsed is not None else "invalid",
            last_tool_ok=ok,
            last_tool_result=result,
        )
        info: dict[str, Any] = {
            "physics_steps_delta": phys_delta,
            "total_physics_steps": self.controller.total_physics_steps,
            "wall_collisions": self.controller.wall_collisions,
            "entity_collisions": self.controller.entity_collisions,
            "malformed_calls": self._malformed_calls,
            "end_reason": end_reason,
        }
        if breakdown is not None:
            info["verifier"] = breakdown.model_dump()
            info["breakdown"] = breakdown

        return obs.model_copy(deep=True), float(step_reward), terminated, truncated, info

    def _execute_tool(self, action: ToolAction) -> tuple[bool, dict[str, Any]]:
        assert self.controller is not None and self.doc_store is not None and self.world is not None

        if isinstance(action, NavigateToAction):
            dr = self.controller.navigate_to(
                action.x, action.y, speed_mode=action.speed_mode, on_step=self._step_callback
            )
            if dr.reflex_event:
                self._observed_reflex_events.add(dr.reflex_event)
            self._record_breadcrumb("navigate_to", {"status": dr.status, "mode": action.speed_mode})
            return dr.status == "arrived", asdict(dr)

        if isinstance(action, WaitAction):
            res = self.controller.wait(action.seconds, on_step=self._step_callback)
            self._record_breadcrumb("wait", {"sec": res["waited_sec"]})
            return True, res

        if isinstance(action, RelocalizeAction):
            res = self.controller.relocalize(on_step=self._step_callback)
            self._record_breadcrumb("relocalize", {"cleared_m": res["cleared_drift_m"]})
            return True, res

        if isinstance(action, DockAndChargeAction):
            res = self.controller.dock_and_charge(
                action.dock_id, action.target_pct, on_step=self._step_callback
            )
            if res.get("ok"):
                self._record_breadcrumb("dock_and_charge", {"batt": res["battery"]})
            return bool(res.get("ok")), res

        if isinstance(action, RequestDoorAccessAction):
            res = self.controller.request_door_access(action.door_id, on_step=self._step_callback)
            if res.get("ok"):
                self._record_breadcrumb("door_open", {"door_id": action.door_id})
            return bool(res.get("ok")), res

        if isinstance(action, ScanLidarAction):
            res = self.controller.scan_lidar(self._step_count)
            self._record_breadcrumb("scan_lidar", {"warnings": res["warnings"]})
            return True, res

        if isinstance(action, InspectVisualAction):
            res = self.controller.inspect_visual(
                action.target_id, action.spotlight, self._step_count, on_step=self._step_callback
            )
            if res.get("ok"):
                self._record_breadcrumb("inspect_visual", {"objects": [o["label"] for o in res["objects"]]})
            return bool(res.get("ok")), res

        if isinstance(action, ScanThermalAction):
            res = self.controller.scan_thermal(action.yaw_deg, self._step_count)
            if res.get("ok"):
                self._record_breadcrumb("scan_thermal", {"temp": res["temperature"], "unit": res["unit"], "fresh": res["fresh"]})
            return bool(res.get("ok")), res

        if isinstance(action, ScanAcousticAction):
            res = self.controller.scan_acoustic(action.mode, self._step_count)
            self._record_breadcrumb("scan_acoustic", {"mode": action.mode, "db": res["peak_db"]})
            return True, res

        if isinstance(action, SampleGasAction):
            res = self.controller.sample_gas(self._step_count)
            if res.get("ok"):
                self._record_breadcrumb("sample_gas", {"ppm": res["gas_ppm"], "fresh": res["fresh"]})
            return bool(res.get("ok")), res

        if isinstance(action, OperateMechanismAction):
            res = self.controller.operate_mechanism(
                action.entity_id, action.setting, on_step=self._step_callback
            )
            if res.get("ok"):
                self._record_breadcrumb("operate_mechanism", {"entity": action.entity_id, "setting": action.setting})
                mech = next((m for m in self.world.mechanisms if m.entity_id == action.entity_id), None)
                if mech is not None and mech.mechanism_type in ("valve", "breaker", "exhaust_fan"):
                    # Record causal prerequisites AT THE MOMENT of actuation (for gated authorization!)
                    policy_read = any(
                        (d.doc_id in self._read_doc_ids)
                        and d.category in ("retrofit_memo", "permit", "shift_log")
                        and "(CLOSED)" not in d.title
                        and (mech.entity_id in d.body or d.room_hint == mech.room_id)
                        for d in self.world.documents
                    )
                    interlock_ids = {d.interlock_entity for d in self.world.doorways if d.interlock_entity}
                    is_interlock = mech.entity_id in interlock_ids
                    # For non-interlock mitigations, agent must have already captured physical proof for an associated hazard
                    assoc_hzs = [
                        h
                        for h in self.world.hazards
                        if not h.is_authorized
                        and (h.mitigation_entity_id == mech.entity_id or h.room_id == mech.room_id)
                    ]
                    if is_interlock:
                        diagnosed = True  # Interlock breaker must be de-energized BEFORE entering locked vault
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
                            "diagnosed_before": diagnosed,
                        }
                    )
            return bool(res.get("ok")), res

        if isinstance(action, QueryCommsAction):
            pose = self.controller.get_pose()
            res = self.controller.npcs.query_comms(action.target_id, action.topic, pose.room_id)
            self._record_breadcrumb("query_comms", {"target": action.target_id, "hint": res.get("hint_tag")})
            return bool(res.get("ok")), res

        if isinstance(action, RunDiagnosticsAction):
            res = self.controller.run_diagnostics(action.subsystem, self._step_count)
            return True, res

        if isinstance(action, RecoverSubsystemAction):
            res = self.controller.recover_subsystem(action.subsystem, action.action, self._step_count)
            self._record_breadcrumb("recover_subsystem", {"sub": action.subsystem, "status": res["status"]})
            return bool(res.get("ok")), res

        if isinstance(action, SearchRecordsAction):
            res = self.doc_store.search_docs(action.query, limit=action.limit)
            return bool(res.get("ok")), res

        if isinstance(action, ReadRecordAction):
            res = self.doc_store.read_doc(action.doc_id)
            if res.get("ok") and res.get("doc_id"):
                self._read_doc_ids.add(str(res["doc_id"]))
            return bool(res.get("ok")), res

        if isinstance(action, LogInspectionFindingAction):
            if action.room_id not in self.world.room_map:
                return False, {"error": f"unknown_room_id:{action.room_id}"}
            has_proof, detail = self._verify_finding_proof(action)
            rec = FindingRecord(
                step=self._step_count,
                asset_id=action.asset_id,
                room_id=action.room_id,
                fault_code=action.fault_code,
                severity=action.severity,
                evidence_refs=list(action.evidence_refs),
                had_valid_physical_proof=has_proof,
                proof_detail=detail,
            )
            self._findings.append(rec)
            return True, {"finding": rec.model_dump(), "physical_proof_valid": has_proof, "proof_detail": detail}

        if isinstance(action, ReportLimitationAction):
            lim = LimitationRecord(
                step=self._step_count,
                scope_id=action.scope_id,
                reason_code=action.reason_code,
                subsystem=action.subsystem,
            )
            self._limitations.append(lim)
            return True, {"reported_limitation": lim.model_dump()}

        if isinstance(action, SubmitMissionAction):
            self._submitted = True
            self._mission_status = action.status
            return True, {
                "submitted": True,
                "status": action.status,
                "findings_count": len(self._findings),
                "limitations_count": len(self._limitations),
            }

        return False, {"error": "unhandled_tool"}

    def _build_observation(
        self,
        *,
        last_tool: str | None,
        last_tool_ok: bool,
        last_tool_result: dict[str, Any],
    ) -> Observation:
        assert self.world is not None and self.controller is not None and self.doc_store is not None and self.data is not None

        # Layer 1 (Static Prior Map — ROS 2 Nav2 / GraphNav): all commissioned bays, nominal doorways, and docks
        # are loaded from Step 0. Live obstacles (relocated heavy racks, crates, moving entities, closed doors)
        # belong to Layer 2 and must be detected in real time via scan_lidar() / inspect_visual().
        known_rooms = [
            LocalRoomInfo(
                room_id=r.room_id,
                name=r.name,
                center_x=round(r.center_x, 2),
                center_y=round(r.center_y, 2),
                neighbors=list(r.neighbors),
                is_agv_lane=r.is_agv_lane,
                is_dark=r.is_dark,
                visited=(r.room_id in self._visited_rooms),
            )
            for r in self.world.rooms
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
        ]
        static_docks = [
            SiteDockInfo(dock_id=dk.dock_id, room_id=dk.room_id, x=round(dk.x, 2), y=round(dk.y, 2))
            for dk in self.world.docks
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
            battery=round(self.controller.battery, 2),
            doc_queries_remaining=self.doc_store.queries_remaining,
            snapshots_remaining=self.controller.snapshots_remaining,
            pose=self.controller.get_pose(),
            bumper_collisions=self.controller.wall_collisions,
            entity_collisions=self.controller.entity_collisions,
            active_reflex=self.controller.active_reflex,
            known_rooms=known_rooms,
            static_doorways=static_doorways,
            static_docks=static_docks,
            logged_findings=list(self._findings),
            reported_limitations=list(self._limitations),
            operated_mechanisms=operated,
            recent_breadcrumbs=self._breadcrumbs[-12:],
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
