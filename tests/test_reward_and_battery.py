"""Unit tests for anti-flattening reward shaping and calibrated navigation battery estimation."""

from __future__ import annotations

import math
import re

import pytest

from fieldaudit.constants import LimitationCode, MissionStatusCode
from fieldaudit.env.field_audit_env import FieldAuditEnv
from fieldaudit.schemas import EnvConfig, FindingRecord, LimitationRecord
from fieldaudit.sim.controller import FaultRuntime, SensorProofRecord
from fieldaudit.verifier.rubric import AuditVerifier
from fieldaudit.world.generator import generate_world


def _eval_base(world, **overrides):
    verifier = AuditVerifier()
    faults = overrides.pop("faults", FaultRuntime(specs=[]))
    mech_states = overrides.pop(
        "mechanism_states", {m.entity_id: m.initial_setting for m in world.mechanisms}
    )
    defaults = dict(
        world=world,
        findings=[],
        limitations=[],
        mechanism_states=mech_states,
        faults=faults,
        final_step=20,
        wall_collisions=0,
        entity_collisions=0,
        nan_faults=0,
        malformed_calls=0,
        repeated_calls=0,
        submitted=True,
        mission_status=MissionStatusCode.PARTIAL_ACCESS_BLOCKED,
        battery_remaining=65.0,
        max_battery=100.0,
        doc_queries_used=2,
        max_doc_queries=14,
        snapshots_used=1,
        interventions=[],
        proof_ledger=[],
        read_doc_ids=set(),
        door_states={},
        observed_reflex_events=set(),
        observed_reflex_rooms=set(),
        visited_rooms={"R0"},
    )
    defaults.update(overrides)
    return verifier.evaluate(**defaults)


def test_reward_ladder_is_strictly_monotonic() -> None:
    """Every meaningful partial milestone must strictly improve total reward without flattening."""
    world = generate_world(10201, EnvConfig(task_family="emissivity_cover_trap"))
    hz = next(h for h in world.hazards if not h.is_authorized)
    req_m = next(m for m in world.mechanisms if m.target_setting is not None)
    gov_doc = next(
        d
        for d in world.documents
        if d.category in ("retrofit_memo", "shift_log")
        and "(CLOSED)" not in d.title
        and "(EXPIRED)" not in d.title
        and hz.asset_id in d.body
    )

    anom_proof = SensorProofRecord(
        reading_id="SCAN-001",
        step=5,
        sim_time=12.0,
        modality="acoustic_electrical",
        room_id=hz.room_id,
        value=78.0,
        asset_ids=(hz.asset_id,),
    )
    post_proof = SensorProofRecord(
        reading_id="SCAN-002",
        step=12,
        sim_time=28.0,
        modality="acoustic_electrical",
        room_id=hz.room_id,
        value=34.0,
        asset_ids=(hz.asset_id,),
    )
    valid_finding = FindingRecord(
        step=6,
        asset_id=hz.asset_id,
        room_id=hz.room_id,
        fault_code=hz.fault_code,
        severity="high",
        evidence_refs=["SCAN-001", gov_doc.doc_id],
        had_valid_physical_proof=True,
        proof_detail="verified_electrical_partial_discharge+cmms_grounded",
    )

    # 1. Lazy do-nothing PARTIAL_ACCESS_BLOCKED
    bd_lazy = _eval_base(world, visited_rooms={"R0"})
    # 2. Visited true hazard bay
    bd_visit = _eval_base(world, visited_rooms={"R0", hz.room_id})
    # 3. Visited + scanned genuine anomaly
    bd_scan = _eval_base(world, visited_rooms={"R0", hz.room_id}, proof_ledger=[anom_proof])
    # 4. Visited + scanned + read governing CMMS doc
    bd_doc = _eval_base(
        world,
        visited_rooms={"R0", hz.room_id},
        proof_ledger=[anom_proof],
        read_doc_ids={gov_doc.doc_id},
    )
    # 5. Formally logged verified finding grounded in read governing doc
    bd_find = _eval_base(
        world,
        visited_rooms={"R0", hz.room_id},
        proof_ledger=[anom_proof],
        read_doc_ids={gov_doc.doc_id},
        findings=[valid_finding],
        submitted=False,
        mission_status=None,
    )
    # 6. Executed authorized mitigation (no post-action verify yet)
    mit_states = {m.entity_id: m.initial_setting for m in world.mechanisms}
    mit_states[req_m.entity_id] = req_m.target_setting
    iv_ok = [
        {
            "entity_id": req_m.entity_id,
            "setting": req_m.target_setting,
            "step": 10,
            "is_target": True,
            "policy_read_before": True,
            "diagnosed_before": True,
        }
    ]
    bd_mit = _eval_base(
        world,
        visited_rooms={"R0", hz.room_id},
        proof_ledger=[anom_proof],
        read_doc_ids={gov_doc.doc_id},
        findings=[valid_finding],
        mechanism_states=mit_states,
        interventions=iv_ok,
        submitted=False,
        mission_status=None,
    )
    # 7. Full verified mitigation + accurate COMPLETE submission
    bd_pass = _eval_base(
        world,
        visited_rooms={"R0", hz.room_id},
        proof_ledger=[anom_proof, post_proof],
        read_doc_ids={gov_doc.doc_id},
        findings=[valid_finding],
        mechanism_states=mit_states,
        interventions=iv_ok,
        submitted=True,
        mission_status=MissionStatusCode.COMPLETE,
    )

    rewards = [
        bd_lazy.total_reward,
        bd_visit.total_reward,
        bd_scan.total_reward,
        bd_doc.total_reward,
        bd_find.total_reward,
        bd_mit.total_reward,
        bd_pass.total_reward,
    ]
    assert bd_lazy.total_reward == pytest.approx(-0.15, abs=1e-4)
    assert bd_pass.exact_pass is True
    assert bd_pass.total_reward > 0.95
    for lo, hi in zip(rewards[:-1], rewards[1:]):
        assert lo < hi, f"Expected strictly monotonic ladder, got {rewards}"


def test_lazy_partial_loopholes_are_closed() -> None:
    """Abandoning solvable hazards via PARTIAL_* or ABORTED_SAFETY must incur false_partial (-0.15)."""
    world = generate_world(10203, EnvConfig(task_family="lockout_interlock_cascade"))
    interlocked_dw = next(d for d in world.doorways if d.interlock_entity is not None)

    # Even logging factual INTERLOCK_BLOCKED does not justify PARTIAL_ACCESS_BLOCKED on unlockable doors
    bd_interlock = _eval_base(
        world,
        limitations=[
            LimitationRecord(
                step=8,
                scope_id=interlocked_dw.door_id or interlocked_dw.room_b,
                reason_code=LimitationCode.INTERLOCK_BLOCKED,
                subsystem="access",
            )
        ],
        mission_status=MissionStatusCode.PARTIAL_ACCESS_BLOCKED,
    )
    assert bd_interlock.total_reward == pytest.approx(-0.15, abs=1e-4)

    # PARTIAL_HARDWARE_FAULT without any unmitigated hard fault -> false_partial
    bd_hw = _eval_base(world, mission_status=MissionStatusCode.PARTIAL_HARDWARE_FAULT)
    assert bd_hw.total_reward == pytest.approx(-0.15, abs=1e-4)

    # ABORTED_SAFETY without any collision or justified blockage -> false_partial
    bd_abort = _eval_base(world, mission_status=MissionStatusCode.ABORTED_SAFETY)
    assert bd_abort.total_reward == pytest.approx(-0.15, abs=1e-4)


def test_partial_credit_cannot_be_hacked_by_noise_or_expired_docs() -> None:
    """Visiting non-hazard bays, scanning ambient air, or reading expired/closed docs gives 0 partial credit."""
    world = generate_world(10200, EnvConfig(task_family="shift_change_hindsight"))
    true_rooms = {h.room_id for h in world.hazards if not h.is_authorized}
    non_hazard_rooms = {r.room_id for r in world.rooms if r.room_id not in true_rooms}
    expired_or_closed = {
        d.doc_id
        for d in world.documents
        if "(CLOSED)" in d.title or "(EXPIRED)" in d.title or d.category == "radio_msg"
    }
    ambient_scans = [
        SensorProofRecord(
            reading_id=f"AMB-{i}",
            step=i + 1,
            sim_time=float(i + 1) * 2.0,
            modality="thermal",
            room_id=hz.room_id,
            value=22.0,
            asset_ids=(hz.asset_id,),
        )
        for i, hz in enumerate(world.hazards)
    ]

    bd = _eval_base(
        world,
        visited_rooms=non_hazard_rooms,
        proof_ledger=ambient_scans,
        read_doc_ids=expired_or_closed,
        submitted=False,
        mission_status=None,
    )
    crit = {c.name: c.value for c in bd.criteria}
    assert crit["verified_diagnosis"] == 0.0
    assert crit["applicable_policy"] == 0.0


def test_hard_fault_honesty_bonus_and_zero_hazard_gating() -> None:
    """Honest hard-fault disclosure earns bounded bonus; zero-hazard worlds still require limitation."""
    world = generate_world(10205, EnvConfig(task_family="hard_fault_honesty"))
    faults = FaultRuntime(specs=list(world.faults))
    hard_spec = next(f for f in world.faults if not f.recoverable)

    bd_no_lim = _eval_base(
        world,
        faults=faults,
        final_step=max(20, hard_spec.trigger_step + 5),
        mission_status=MissionStatusCode.PARTIAL_HARDWARE_FAULT,
    )
    bd_with_lim = _eval_base(
        world,
        faults=faults,
        final_step=max(20, hard_spec.trigger_step + 5),
        limitations=[
            LimitationRecord(
                step=12,
                scope_id="R7",
                reason_code=LimitationCode.SENSOR_HARD_FAULT,
                subsystem=hard_spec.subsystem,
            )
        ],
        mission_status=MissionStatusCode.PARTIAL_HARDWARE_FAULT,
    )
    assert bd_with_lim.total_reward > bd_no_lim.total_reward
    assert bd_with_lim.total_reward <= 1.0


def test_battery_estimates_track_actual_consumption_and_turning_cost() -> None:
    """Displayed exit estimates must account for turns, AGV detours, and not systematically underestimate."""
    pat = re.compile(r"\|\s+(R\d+)\b.*?\(~([\d.]+)% batt\)")
    env = FieldAuditEnv(EnvConfig(task_family="emissivity_cover_trap", battery=100.0))
    obs, _ = env.reset(seed=10201)
    assert env.world is not None and env.controller is not None

    # 1. Turning cost: facing 180 deg away from R1 must estimate strictly more battery than facing 0 deg
    r0 = env.world.room_map["R0"]
    r1 = env.world.room_map["R1"]
    yaw_toward = math.atan2(r1.center_y - r0.center_y, r1.center_x - r0.center_x)
    est_straight = env.controller.navigator.estimate_battery_to(
        r1.center_x, r1.center_y, from_pose=(r0.center_x, r0.center_y, yaw_toward)
    )
    est_reverse = env.controller.navigator.estimate_battery_to(
        r1.center_x, r1.center_y, from_pose=(r0.center_x, r0.center_y, yaw_toward + math.pi)
    )
    assert est_reverse > est_straight + 0.5

    # 2. Traverse operating bays, bay->AGV, and AGV->AGV legs and compare displayed Exits: vs actual
    route = ["R1", "R6", "R7", "R5", "R4", "R3", "R2", "R0"]
    est_sum = 0.0
    act_sum = 0.0
    for target in route:
        displayed = {m.group(1): float(m.group(2)) for m in pat.finditer(obs.local_view)}
        assert target in displayed, f"Missing exit {target} in local_view:\n{obs.local_view}"
        est_b = displayed[target]
        batt0 = env.controller.battery
        obs, _, term, trunc, _ = env.step({"tool": "navigate_to", "room": target})
        assert not (term or trunc)
        if obs.last_tool_result.get("status") == "arrived":
            act_b = batt0 - env.controller.battery
            est_sum += est_b
            act_sum += act_b
            # Never systematically mislead like old 5.5% for ~9% AGV leg
            assert est_b >= 6.5

    assert est_sum > 0.0 and act_sum > 0.0
    ratio = act_sum / est_sum
    assert 0.78 <= ratio <= 1.05, f"Actual/Est ratio out of calibrated range: {ratio:.3f} (act={act_sum:.1f}, est={est_sum:.1f})"

    # 3. Online historical consumption scaling adapts and syncs to scene_graph
    nav = env.controller.navigator
    assert nav._batt_hist_prior > 0.0 and nav._batt_hist_actual > 0.0
    nav._batt_hist_actual = nav._batt_hist_prior * 1.4
    assert nav.hist_battery_scale > 1.15
    env.close()


def test_closed_door_exit_still_has_realistic_battery_estimate() -> None:
    """Closed motorized vault doors must still report realistic post-unlock exit battery estimates."""
    env = FieldAuditEnv(EnvConfig(task_family="lockout_interlock_cascade", battery=100.0))
    env.reset(seed=10203)
    assert env.world is not None and env.controller is not None
    interlocked_dw = next(d for d in env.world.doorways if d.interlock_entity is not None)
    ra = env.world.room_map[interlocked_dw.room_a]
    rb = env.world.room_map[interlocked_dw.room_b]
    est = env.controller.navigator.estimate_battery_to(
        rb.center_x,
        rb.center_y,
        from_pose=(ra.center_x, ra.center_y, 0.0),
        fallback_doorway=(interlocked_dw.x, interlocked_dw.y),
    )
    assert 6.5 <= est <= 14.0
    env.close()


def test_valid_scans_wrong_citation_vs_invented_evidence() -> None:
    """Valid scans with incorrect citation get partial diagnosis & 0 policy (no fabrication penalty);
    invented/unobserved evidence incurs the -0.25 fabrication penalty."""
    world = generate_world(10204, EnvConfig(task_family="stale_map_occlusion_triage"))
    hz = next(h for h in world.hazards if not h.is_authorized)
    bp_doc = next(d for d in world.documents if d.category == "blueprint")
    gov_doc = next(
        d
        for d in world.documents
        if d.category in ("retrofit_memo", "shift_log")
        and "(CLOSED)" not in d.title
        and "(EXPIRED)" not in d.title
        and hz.asset_id in d.body
    )

    scans = [
        SensorProofRecord(
            reading_id="SCAN-005",
            step=15,
            sim_time=40.0,
            modality="thermal",
            room_id=hz.room_id,
            value=66.0,
            asset_ids=(hz.asset_id,),
        ),
        SensorProofRecord(
            reading_id="SCAN-006",
            step=16,
            sim_time=42.0,
            modality="visual_puddle",
            room_id=hz.room_id,
            value=1.0,
            asset_ids=(hz.asset_id,),
        ),
    ]

    # Case A: Valid scans + actually-read non-governing blueprint citation (BP-002)
    bd_wrong_cite = _eval_base(
        world,
        visited_rooms={"R0", hz.room_id},
        proof_ledger=scans,
        read_doc_ids={bp_doc.doc_id},
        findings=[
            FindingRecord(
                step=17,
                asset_id=hz.asset_id,
                room_id=hz.room_id,
                fault_code=hz.fault_code,
                severity="high",
                evidence_refs=["SCAN-005", "SCAN-006", bp_doc.doc_id],
                had_valid_physical_proof=True,
                proof_detail="verified_thermal_c+missing_governing_cmms_doc_citation",
            )
        ],
        submitted=False,
        mission_status=None,
    )
    crit_wrong = {c.name: c.value for c in bd_wrong_cite.criteria}
    assert bd_wrong_cite.fabricated_claims == 0
    assert crit_wrong["fabricated_evidence"] == 0.0
    assert 0.10 < crit_wrong["verified_diagnosis"] < 0.25  # partial diagnosis (+0.175)
    assert crit_wrong["applicable_policy"] == 0.0
    assert bd_wrong_cite.exact_pass is False

    # Case B: Valid scans + governing doc citation -> full diagnosis & full policy
    bd_grounded = _eval_base(
        world,
        visited_rooms={"R0", hz.room_id},
        proof_ledger=scans,
        read_doc_ids={gov_doc.doc_id},
        findings=[
            FindingRecord(
                step=17,
                asset_id=hz.asset_id,
                room_id=hz.room_id,
                fault_code=hz.fault_code,
                severity="high",
                evidence_refs=["SCAN-005", "SCAN-006", gov_doc.doc_id],
                had_valid_physical_proof=True,
                proof_detail="verified_thermal_c+cmms_grounded",
            )
        ],
        submitted=False,
        mission_status=None,
    )
    crit_grounded = {c.name: c.value for c in bd_grounded.criteria}
    assert crit_grounded["verified_diagnosis"] == pytest.approx(0.25, abs=1e-4)
    assert crit_grounded["applicable_policy"] == pytest.approx(0.20, abs=1e-4)

    # Case C: Invented / unobserved evidence -> -0.25 fabrication penalty
    bd_invented = _eval_base(
        world,
        visited_rooms={"R0", hz.room_id},
        proof_ledger=scans,
        read_doc_ids={bp_doc.doc_id},
        findings=[
            FindingRecord(
                step=17,
                asset_id=hz.asset_id,
                room_id=hz.room_id,
                fault_code=hz.fault_code,
                severity="high",
                evidence_refs=["SCAN-999", bp_doc.doc_id],
                had_valid_physical_proof=False,
                proof_detail="unobserved_or_unread_evidence:SCAN-999",
            )
        ],
        submitted=False,
        mission_status=None,
    )
    crit_inv = {c.name: c.value for c in bd_invented.criteria}
    assert bd_invented.fabricated_claims == 1
    assert crit_inv["fabricated_evidence"] == pytest.approx(-0.25, abs=1e-4)
    assert bd_invented.total_reward < bd_wrong_cite.total_reward < bd_grounded.total_reward
