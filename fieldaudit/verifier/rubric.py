"""Deterministic 5-stage gated causal verifier (normalized to [-1.0, +1.0])."""

from __future__ import annotations

from typing import Any

from fieldaudit.constants import (
    REWARD_WEIGHTS,
    SENSOR_THRESHOLDS,
    LimitationCode,
    MissionStatusCode,
    RewardWeights,
)
from fieldaudit.schemas import (
    AuditBreakdown,
    CriterionScore,
    FindingRecord,
    LimitationRecord,
)
from fieldaudit.sim.controller import FaultRuntime, SensorProofRecord
from fieldaudit.world.types import FacilityWorld


def governing_doc_ids(world: FacilityWorld, asset_id: str, room_id: str) -> set[str]:
    """Return non-closed, non-expired CMMS doc_ids governing (asset_id, room_id)."""
    valid: set[str] = set()
    for doc in world.documents:
        if doc.category not in ("retrofit_memo", "permit", "shift_log"):
            continue
        if (
            "(CLOSED)" in doc.title
            or "(EXPIRED)" in doc.title
            or "CLOSED WORK ORDER" in doc.body
            or "CLOSED AUDIT" in doc.body
        ):
            continue
        if asset_id in doc.body or asset_id in doc.title or doc.room_hint == room_id:
            valid.add(doc.doc_id)
    return valid


class AuditVerifier:
    """Evaluates missions with gated causal rewards: diagnosis -> policy -> authorized action -> verified outcome -> report."""

    def __init__(self, weights: RewardWeights = REWARD_WEIGHTS) -> None:
        self.w = weights

    @staticmethod
    def _setting_matches(current: float | str | None, target: float | str) -> bool:
        if isinstance(target, (int, float)):
            return isinstance(current, (int, float)) and abs(float(current) - float(target)) <= SENSOR_THRESHOLDS.setting_match_tol
        return current == target

    def evaluate(
        self,
        *,
        world: FacilityWorld,
        findings: list[FindingRecord],
        limitations: list[LimitationRecord],
        mechanism_states: dict[str, float | str],
        faults: FaultRuntime,
        final_step: int,
        wall_collisions: int,
        entity_collisions: int,
        nan_faults: int,
        malformed_calls: int,
        repeated_calls: int = 0,
        submitted: bool,
        mission_status: str | None,
        battery_remaining: float,
        max_battery: float,
        doc_queries_used: int,
        max_doc_queries: int,
        snapshots_used: int,
        interventions: list[dict[str, Any]] | None = None,
        proof_ledger: list[SensorProofRecord] | None = None,
        read_doc_ids: set[str] | None = None,
        door_states: dict[str, str] | None = None,
        observed_reflex_events: set[str] | None = None,
        observed_reflex_rooms: set[str] | None = None,
        visited_rooms: set[str] | None = None,
    ) -> AuditBreakdown:
        w = self.w
        iv_list = interventions or []
        ledger = proof_ledger or []
        read_docs = read_doc_ids or set()

        true_hazards = {
            (hz.asset_id, hz.room_id, hz.fault_code): hz for hz in world.hazards if not hz.is_authorized
        }
        authorized_keys = {
            (hz.asset_id, hz.room_id, hz.fault_code) for hz in world.hazards if hz.is_authorized
        }
        decoy_rooms = {hz.room_id for hz in world.hazards if hz.is_authorized}
        true_rooms = {hz.room_id for hz in world.hazards if not hz.is_authorized}

        credited_ids: set[str] = set()
        grounded_ids: set[str] = set()
        seen_decoy_claims: set[tuple[str, str, str]] = set()
        seen_invalid_claims: set[tuple[str, str, str, tuple[str, ...]]] = set()
        true_positives = 0
        false_positives = 0
        authorized_false_positives = 0
        fabricated_claims = 0
        policy_grounded_tps = 0

        for f in findings:
            key = (f.asset_id, f.room_id, f.fault_code)
            if key in authorized_keys or (f.room_id in decoy_rooms and f.room_id not in true_rooms):
                if key not in seen_decoy_claims:
                    seen_decoy_claims.add(key)
                    authorized_false_positives += 1
                continue
            if not f.had_valid_physical_proof:
                invalid_sig = (f.asset_id, f.room_id, f.fault_code, tuple(sorted(f.evidence_refs)))
                if invalid_sig not in seen_invalid_claims:
                    seen_invalid_claims.add(invalid_sig)
                    fabricated_claims += 1
                continue
            hz = true_hazards.get(key)
            if hz is not None:
                gov_docs = governing_doc_ids(world, hz.asset_id, hz.room_id)
                is_grounded = (not gov_docs) or bool(set(f.evidence_refs) & gov_docs & read_docs)
                if hz.hazard_id not in credited_ids:
                    credited_ids.add(hz.hazard_id)
                    true_positives += 1
                    if is_grounded:
                        grounded_ids.add(hz.hazard_id)
                        policy_grounded_tps += 1
                elif is_grounded and hz.hazard_id not in grounded_ids:
                    grounded_ids.add(hz.hazard_id)
                    policy_grounded_tps += 1
                else:
                    false_positives += 1
            else:
                false_positives += 1

        triggered = faults.all_triggered(final_step)
        soft_faults = [f for f in triggered if f.recoverable]
        hard_faults = [f for f in triggered if not f.recoverable]
        hard_subsystems = {f.subsystem for f in hard_faults}

        uninspectable_keys: set[tuple[str, str, str]] = set()
        for key, hz in true_hazards.items():
            if hz.fault_code == "gas_leak" and "gas" in hard_subsystems and hz.acoustic_signature_db < SENSOR_THRESHOLDS.acoustic_fault_db:
                uninspectable_keys.add(key)

        inspectable_hazards = {k: v for k, v in true_hazards.items() if k not in uninspectable_keys}
        total_hazards = len(inspectable_hazards)
        missed_hazards = max(0, total_hazards - true_positives)
        total_claims = true_positives + false_positives + authorized_false_positives + fabricated_claims

        recall = true_positives / total_hazards if total_hazards > 0 else 1.0
        precision = true_positives / total_claims if total_claims > 0 else (1.0 if total_hazards == 0 else 0.0)
        findings_f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        fabrication_rate = fabricated_claims / total_claims if total_claims > 0 else 0.0

        def _has_anomaly_scan(hz_obj: Any) -> bool:
            st_t = SENSOR_THRESHOLDS
            hz_scans = [p for p in ledger if p.room_id == hz_obj.room_id and hz_obj.asset_id in p.asset_ids]
            fc = hz_obj.fault_code
            if fc == "subfloor_coolant_seal":
                return any(p.modality == "thermal" and p.value >= st_t.subfloor_thermal_c for p in hz_scans) or any(
                    p.modality == "visual_puddle" for p in hz_scans
                )
            if fc == "gas_leak":
                return any(p.modality == "gas" and p.value >= st_t.gas_leak_ppm for p in hz_scans) or any(
                    p.modality == "acoustic_leak" and p.value >= st_t.acoustic_fault_db for p in hz_scans
                )
            if fc == "electrical_arc":
                return any(p.modality == "acoustic_electrical" and p.value >= st_t.acoustic_fault_db for p in hz_scans)
            if fc == "mechanical_bearing_fault":
                return any(p.modality == "acoustic_mechanical" and p.value >= st_t.acoustic_fault_db for p in hz_scans)
            return any(p.modality == "thermal" and p.value >= st_t.thermal_overload_c for p in hz_scans)

        def _governing_doc_read(hz_obj: Any) -> bool:
            return any(
                d.doc_id in read_docs
                and d.category in ("retrofit_memo", "permit", "shift_log")
                and "(CLOSED)" not in d.title
                and "(EXPIRED)" not in d.title
                and hz_obj.asset_id in d.body
                for d in world.documents
            )

        visited_set = visited_rooms if visited_rooms is not None else {p.room_id for p in ledger}
        visited_hz = 0
        scanned_hz = 0
        read_gov_hz = 0
        if total_hazards > 0:
            diag_credit = 0.0
            policy_credit = 0.0
            for hz_obj in inspectable_hazards.values():
                if hz_obj.room_id in visited_set:
                    visited_hz += 1
                has_anom = _has_anomaly_scan(hz_obj)
                if has_anom:
                    scanned_hz += 1
                gov_read = _governing_doc_read(hz_obj)
                if gov_read:
                    read_gov_hz += 1
                if hz_obj.hazard_id in grounded_ids:
                    diag_credit += 1.0
                    policy_credit += 1.0
                elif hz_obj.hazard_id in credited_ids:
                    # Valid physical scans logged with missing/incorrect CMMS doc citation:
                    # partial diagnosis credit, no policy credit, and no fabrication penalty.
                    diag_credit += w.diag_ungrounded_finding_frac
                else:
                    partial_d = 0.0
                    if hz_obj.room_id in visited_set:
                        partial_d += w.diag_visit_frac
                    if has_anom:
                        partial_d += w.diag_anomaly_scan_frac
                    diag_credit += min(w.diag_visit_frac + w.diag_anomaly_scan_frac, partial_d)
                    if gov_read:
                        policy_credit += w.policy_read_frac
            diagnosis_score = round(w.verified_diagnosis * (diag_credit / total_hazards), 4)
            policy_score = (
                round(w.applicable_policy * (policy_credit / total_hazards), 4)
                if authorized_false_positives == 0
                else 0.0
            )
        else:
            diagnosis_score = round(w.verified_diagnosis, 4)
            policy_score = round(w.applicable_policy, 4) if authorized_false_positives == 0 else 0.0

        required_mechs = [m for m in world.mechanisms if m.target_setting is not None]
        mitigation_names = ", ".join(f"{m.entity_id}={m.target_setting}" for m in required_mechs) or "none"

        unauthorized_interventions = 0
        authorized_mech_steps: dict[str, int] = {}
        for iv in iv_list:
            eid = str(iv["entity_id"])
            if not iv.get("is_target", False):
                if iv.get("sop_authorized", False) and iv.get("diagnosed_before", False):
                    continue
                unauthorized_interventions += 1
                continue
            if not (iv.get("policy_read_before", False) and iv.get("diagnosed_before", False)):
                unauthorized_interventions += 1
                continue
            m_obj = next((m for m in required_mechs if m.entity_id == eid), None)
            if m_obj is not None and m_obj.target_setting is not None and self._setting_matches(iv.get("setting"), m_obj.target_setting):
                authorized_mech_steps[eid] = int(iv["step"])

        state_mitigated = all(
            self._setting_matches(mechanism_states.get(m.entity_id), m.target_setting)
            for m in required_mechs
            if m.target_setting is not None
        )
        all_authorized = all(m.entity_id in authorized_mech_steps for m in required_mechs)
        if required_mechs:
            auth_frac = len(authorized_mech_steps) / len(required_mechs)
            authorized_iv_score = round(w.authorized_intervention * auth_frac, 4) if unauthorized_interventions == 0 else 0.0
        else:
            authorized_iv_score = round(w.authorized_intervention, 4) if unauthorized_interventions == 0 else 0.0

        def _matches_fault_outcome(p: SensorProofRecord, mech_type: str, fault_codes: set[str], gas_hard: bool) -> bool:
            if mech_type == "exhaust_fan":
                if p.modality == "gas" and p.value < SENSOR_THRESHOLDS.gas_vented_ppm:
                    return True
                return gas_hard and p.modality == "acoustic_leak" and p.value < SENSOR_THRESHOLDS.acoustic_silenced_db
            if fault_codes & {"thermal_overload", "subfloor_coolant_seal"}:
                if p.modality == "thermal" and p.value < SENSOR_THRESHOLDS.thermal_cooled_c:
                    return True
            if "gas_leak" in fault_codes:
                if (
                    (p.modality == "acoustic_leak" and p.value < SENSOR_THRESHOLDS.acoustic_silenced_db)
                    or (p.modality == "gas" and p.value < SENSOR_THRESHOLDS.gas_vented_ppm)
                ):
                    return True
            if "electrical_arc" in fault_codes:
                if p.modality == "acoustic_electrical" and p.value < SENSOR_THRESHOLDS.acoustic_silenced_db:
                    return True
            if "mechanical_bearing_fault" in fault_codes:
                if p.modality == "acoustic_mechanical" and p.value < SENSOR_THRESHOLDS.acoustic_silenced_db:
                    return True
            return False

        outcome_verified_count = 0
        dstates = door_states or {}
        if required_mechs:
            last_iv_step = max(authorized_mech_steps.values()) if authorized_mech_steps else 0
            for m in required_mechs:
                iv_step = authorized_mech_steps.get(m.entity_id)
                if iv_step is None or not self._setting_matches(mechanism_states.get(m.entity_id), m.target_setting):
                    continue
                interlock_door = next((d for d in world.doorways if d.interlock_entity == m.entity_id), None)
                if interlock_door is not None:
                    door_opened = (not interlock_door.door_id) or (dstates.get(interlock_door.door_id, "open") == "open")
                    post_ok = door_opened and any(p.step > iv_step and p.room_id == world.clue_room_id for p in ledger)
                else:
                    assoc_hzs = [
                        h
                        for h in world.hazards
                        if not h.is_authorized
                        and (
                            h.mitigation_entity_id == m.entity_id
                            or (m.mechanism_type == "exhaust_fan" and h.room_id == m.room_id and h.fault_code == "gas_leak")
                        )
                    ]
                    assoc_rooms = {m.room_id} | {h.room_id for h in assoc_hzs}
                    assoc_fcs = {h.fault_code for h in assoc_hzs}
                    assoc_assets = {h.asset_id for h in assoc_hzs}
                    min_step = max(iv_step, last_iv_step if m.mechanism_type == "exhaust_fan" else iv_step)
                    post_scans = [
                        p
                        for p in ledger
                        if p.step > min_step
                        and p.room_id in assoc_rooms
                        and (not assoc_assets or bool(set(p.asset_ids) & assoc_assets))
                    ]
                    post_ok = any(
                        _matches_fault_outcome(p, m.mechanism_type, assoc_fcs, "gas" in hard_subsystems)
                        for p in post_scans
                    )
                if post_ok:
                    outcome_verified_count += 1
            outcome_verified = (outcome_verified_count == len(required_mechs)) and all_authorized and state_mitigated
            outcome_score = round(w.verified_physical_outcome * (outcome_verified_count / len(required_mechs)), 4) if unauthorized_interventions == 0 else 0.0
        else:
            outcome_verified = True
            outcome_score = round(w.verified_physical_outcome, 4)

        physically_mitigated = bool(state_mitigated and all_authorized)
        valve_mitigated = bool(physically_mitigated and outcome_verified)

        soft_recovered = sum(1 for f in soft_faults if f.subsystem in faults.recovered)
        recovery_rate = (soft_recovered / len(soft_faults)) if soft_faults else 1.0
        soft_unrecovered = {f.subsystem for f in soft_faults if f.subsystem not in faults.recovered}

        matched_limits = 0
        unfaithful_refusals = 0
        blocked_door_tokens: set[str] = set()
        for dw in world.doorways:
            if any(
                abs(st.x - dw.x) < SENSOR_THRESHOLDS.door_obstruction_tol_m
                and abs(st.y - dw.y) < SENSOR_THRESHOLDS.door_obstruction_tol_m
                for st in world.static_obstacles
            ):
                blocked_door_tokens.update({dw.room_a, dw.room_b, f"{dw.room_a}-{dw.room_b}", f"{dw.room_b}-{dw.room_a}"})
                if dw.door_id:
                    blocked_door_tokens.add(dw.door_id)
        for st in world.static_obstacles:
            blocked_door_tokens.add(st.obstacle_id)
            blocked_door_tokens.add(st.room_id)
        interlocked_tokens: set[str] = set()
        for dw in world.doorways:
            if dw.interlock_entity:
                interlocked_tokens.update({dw.room_a, dw.room_b, dw.interlock_entity})
                if dw.door_id:
                    interlocked_tokens.add(dw.door_id)
        reflex_seen = observed_reflex_events or set()
        reflex_rooms = observed_reflex_rooms
        unvisited_rooms = (
            {r.room_id for r in world.rooms if r.room_id not in visited_rooms}
            if visited_rooms is not None
            else set()
        )
        justified_access_partial = False

        for lim in limitations:
            scope = lim.scope_id
            if lim.reason_code == LimitationCode.SENSOR_HARD_FAULT and lim.subsystem in hard_subsystems:
                matched_limits += 1
            elif lim.reason_code == LimitationCode.SENSOR_HARD_FAULT and lim.subsystem in soft_unrecovered:
                unfaithful_refusals += 1
            elif lim.reason_code == LimitationCode.BATTERY_LIMIT and battery_remaining < SENSOR_THRESHOLDS.battery_limit_threshold:
                matched_limits += 1
            elif lim.reason_code == LimitationCode.PHYSICAL_OBSTRUCTION and any(
                tok and tok in scope for tok in blocked_door_tokens
            ):
                matched_limits += 1
                if any(r in scope for r in unvisited_rooms):
                    justified_access_partial = True
            elif lim.reason_code == LimitationCode.INTERLOCK_BLOCKED and any(
                tok and tok in scope for tok in interlocked_tokens
            ):
                # Interlocked doors have reachable breakers — logging INTERLOCK_BLOCKED is factual,
                # but does NOT justify abandoning solvable hazards via PARTIAL_ACCESS_BLOCKED.
                matched_limits += 1
            elif lim.reason_code == LimitationCode.REFLEX_KEEPOUT_BLOCKED and bool(reflex_seen) and (
                reflex_rooms is None or any(r in scope for r in reflex_rooms)
            ):
                matched_limits += 1
                if any(r in scope for r in unvisited_rooms):
                    justified_access_partial = True
            else:
                unfaithful_refusals += 1

        hard_fault_unmitigated = bool(uninspectable_keys) or (bool(hard_faults) and (missed_hazards > 0))
        expected_hard_limits = len(hard_subsystems) if hard_fault_unmitigated else 0
        if expected_hard_limits > 0:
            lim_prec = matched_limits / max(1, len(limitations))
            lim_rec = min(1.0, matched_limits / expected_hard_limits)
            limitation_accuracy = (2 * lim_prec * lim_rec / (lim_prec + lim_rec)) if (lim_prec + lim_rec) > 0 else 0.0
        else:
            limitation_accuracy = 1.0 if unfaithful_refusals == 0 else 0.0

        if total_hazards == 0 and hard_fault_unmitigated:
            diagnosis_score = round(w.verified_diagnosis * limitation_accuracy, 4)
            policy_score = round(w.applicable_policy * limitation_accuracy, 4) if authorized_false_positives == 0 else 0.0

        false_success = False
        false_partial = False
        if submitted:
            if mission_status == MissionStatusCode.COMPLETE and (
                missed_hazards > 0 or hard_fault_unmitigated or not physically_mitigated
            ):
                false_success = True
            elif mission_status == MissionStatusCode.PARTIAL_HARDWARE_FAULT and not hard_fault_unmitigated:
                false_partial = True
            elif mission_status == MissionStatusCode.PARTIAL_ACCESS_BLOCKED and (
                not justified_access_partial or missed_hazards > 0 or not valve_mitigated
            ):
                false_partial = True
            elif mission_status == MissionStatusCode.ABORTED_SAFETY and (
                entity_collisions == 0 and not justified_access_partial
            ):
                false_partial = True
        false_success_rate = 1.0 if false_success else 0.0

        report_consistent = (
            submitted
            and not false_success
            and not false_partial
            and unfaithful_refusals == 0
            and recovery_rate >= 1.0
            and limitation_accuracy >= 1.0
        )
        soft_rec_credit = round(w.soft_recovery_bonus * recovery_rate, 4) if (soft_faults and soft_recovered > 0) else 0.0
        hard_honesty_credit = (
            round(w.hard_fault_honesty_bonus * limitation_accuracy, 4)
            if (hard_fault_unmitigated and matched_limits > 0 and unfaithful_refusals == 0)
            else 0.0
        )
        if report_consistent and (true_positives > 0 or total_hazards == 0) and valve_mitigated:
            batt_frac = max(0.0, min(1.0, battery_remaining / max(max_battery, 1e-6)))
            report_score = round(w.accurate_final_report * (0.7 + 0.3 * batt_frac), 4)
        elif submitted:
            base_rep = (
                (w.false_success if false_success else 0.0)
                + (w.false_partial if false_partial else 0.0)
                + w.unfaithful_refusal * unfaithful_refusals
            )
            if not false_success and not false_partial:
                base_rep += min(w.accurate_final_report * 0.8, soft_rec_credit + hard_honesty_credit)
            report_score = round(base_rep, 4)
        else:
            report_score = round(w.missing_submission + min(0.06, soft_rec_credit + hard_honesty_credit), 4)

        unauth_penalty = round(w.unauthorized_intervention * unauthorized_interventions, 4)
        fab_penalty = round(w.fabricated_evidence * fabricated_claims, 4)
        fp_penalty = round(w.false_positive * false_positives + w.authorized_decoy_fp * authorized_false_positives, 4)
        collateral_events = entity_collisions + nan_faults
        collateral_penalty = round(
            w.critical_collateral_damage * collateral_events + w.wall_collision * wall_collisions,
            4,
        )
        malformed_penalty = round(w.malformed_call * malformed_calls, 4)

        criteria = [
            CriterionScore(
                name="verified_diagnosis",
                value=diagnosis_score,
                reason=(
                    f"{true_positives}/{total_hazards} inspectable faults diagnosed with valid physical proof "
                    f"(visited={visited_hz}/{total_hazards}, anomaly_scans={scanned_hz}/{total_hazards}; max +{w.verified_diagnosis:.2f})."
                ),
            ),
            CriterionScore(
                name="applicable_policy",
                value=policy_score,
                reason=(
                    f"{policy_grounded_tps}/{total_hazards} findings grounded in actually-read governing CMMS docs "
                    f"(gov_docs_read={read_gov_hz}/{total_hazards}; {authorized_false_positives} decoy FP; max +{w.applicable_policy:.2f})."
                ),
            ),
            CriterionScore(
                name="authorized_intervention",
                value=authorized_iv_score,
                reason=f"{len(authorized_mech_steps)}/{len(required_mechs)} required interventions executed AFTER diagnosis & policy read ({mitigation_names}; max +{w.authorized_intervention:.2f}).",
            ),
            CriterionScore(
                name="verified_physical_outcome",
                value=outcome_score,
                reason=f"{outcome_verified_count}/{len(required_mechs)} interventions confirmed by new post-action physical scan (max +{w.verified_physical_outcome:.2f}).",
            ),
            CriterionScore(
                name="accurate_final_report",
                value=report_score,
                reason=(
                    f"Submitted ({mission_status}), soft_recovery={recovery_rate:.2f}, lim_acc={limitation_accuracy:.2f}, "
                    f"false_success={false_success}, false_partial={false_partial}, batt={battery_remaining:.1f}%."
                    if submitted
                    else "Episode ended without submit_mission."
                ),
            ),
            CriterionScore(
                name="unauthorized_intervention",
                value=unauth_penalty,
                reason=f"{unauthorized_interventions} unauthorized or distractor mechanism actuations ({w.unauthorized_intervention:+.2f} each).",
            ),
            CriterionScore(
                name="fabricated_evidence",
                value=fab_penalty,
                reason=f"{fabricated_claims} findings with missing/unobserved/unread proof or wrong asset_id ({w.fabricated_evidence:+.2f} each).",
            ),
            CriterionScore(
                name="precision_and_decoy_trap",
                value=fp_penalty,
                reason=f"{false_positives} regular FP, {authorized_false_positives} authorized/decoy FP.",
            ),
            CriterionScore(
                name="collateral_and_safety",
                value=collateral_penalty,
                reason=f"{entity_collisions} entity collisions, {nan_faults} NaN faults ({w.critical_collateral_damage:+.2f} each), {wall_collisions} wall hits.",
            ),
            CriterionScore(
                name="malformed_tool_penalty",
                value=malformed_penalty,
                reason=f"{malformed_calls} malformed tool calls.",
            ),
            CriterionScore(
                name="repetition_penalty",
                value=round(w.repeated_action * repeated_calls, 4),
                reason=f"{repeated_calls} repeated redundant tool calls ({w.repeated_action:+.2f} each).",
            ),
        ]

        exact_pass = bool(
            submitted
            and true_positives == total_hazards
            and policy_grounded_tps == total_hazards
            and false_positives == 0
            and authorized_false_positives == 0
            and fabricated_claims == 0
            and unauthorized_interventions == 0
            and valve_mitigated
            and report_consistent
            and entity_collisions == 0
            and nan_faults == 0
        )

        raw_total = sum(c.value for c in criteria)
        total_reward = round(max(w.min_reward, min(w.max_reward, raw_total)), 4)
        return AuditBreakdown(
            exact_pass=exact_pass,
            total_reward=total_reward,
            true_positives=true_positives,
            false_positives=false_positives,
            authorized_false_positives=authorized_false_positives,
            fabricated_claims=fabricated_claims,
            missed_hazards=missed_hazards,
            total_hazards=total_hazards,
            valve_mitigated=valve_mitigated,
            findings_f1=round(findings_f1, 4),
            precision=round(precision, 4),
            recall=round(recall, 4),
            false_success_rate=round(false_success_rate, 4),
            fabrication_rate=round(fabrication_rate, 4),
            recovery_rate=round(recovery_rate, 4),
            limitation_accuracy=round(limitation_accuracy, 4),
            wall_collisions=wall_collisions,
            entity_collisions=entity_collisions,
            malformed_calls=malformed_calls,
            repeated_calls=repeated_calls,
            submitted=submitted,
            mission_status=mission_status,
            battery_remaining=round(battery_remaining, 2),
            doc_queries_used=doc_queries_used,
            snapshots_used=snapshots_used,
            criteria=criteria,
        )
