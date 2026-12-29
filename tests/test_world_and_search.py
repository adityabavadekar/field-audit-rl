"""Unit tests for procedural 8-bay industrial wing generation, solvability, and FTS5 records."""

from __future__ import annotations

import dataclasses

from fieldaudit.schemas import EnvConfig
from fieldaudit.search import DocumentStore
from fieldaudit.world import FacilityWorld, generate_world, verify_solvability


def test_industrial_wing_solvability_and_structure_across_seeds() -> None:
    cfg = EnvConfig()
    seen_families = set()
    for seed in range(25):
        world = generate_world(seed, cfg)
        seen_families.add(world.task_family)
        assert verify_solvability(world)
        assert len(world.rooms) == 8
        assert any(r.is_agv_lane for r in world.rooms)
        assert any(d.dock_id == "dock_r0" for d in world.docks)
        motorized_doors = [d for d in world.doorways if d.motorized]
        if world.task_family == "lockout_interlock_cascade":
            assert len(motorized_doors) == 1
            assert motorized_doors[0].door_id and motorized_doors[0].interlock_entity
        else:
            assert motorized_doors == []
        assert any(doc.category == "manual" for doc in world.documents)
        assert any(not h.is_authorized for h in world.hazards)
    assert len(seen_families) == 6


def test_solvability_gate_rejects_disconnected_world() -> None:
    world = generate_world(7, EnvConfig())
    target_room = world.subfloor_room_id
    severed_doors = tuple(d for d in world.doorways if target_room not in (d.room_a, d.room_b))
    broken = dataclasses.replace(world, doorways=severed_doors)
    assert isinstance(broken, FacilityWorld)
    assert verify_solvability(broken) is False


def test_world_generation_is_strictly_seeded() -> None:
    w1 = generate_world(123, EnvConfig())
    w2 = generate_world(123, EnvConfig())
    w3 = generate_world(124, EnvConfig())
    assert w1 == w2
    assert w1 != w3


def test_fts5_search_clean_snippets_and_strict_query_budget() -> None:
    world = generate_world(42, EnvConfig())
    store = DocumentStore(world.documents, max_queries=4)

    res1 = store.search_docs("ERR_BUS_0x2A retrofit!! (valve) ???", limit=3)
    assert res1["ok"] is True
    assert res1["queries_remaining"] == 3
    assert len(res1["hits"]) >= 1
    assert all("[TRUNCATED" not in h["snippet"] for h in res1["hits"])

    res_short = store.search_docs("pe", limit=3)
    assert res_short["ok"] is True
    assert res_short["hits"] == []
    assert res_short["message"] == "No matches. Use complete keywords or longer prefixes."

    first_doc_id = world.documents[0].doc_id
    res2 = store.read_doc(first_doc_id)
    assert res2["ok"] is True
    assert res2["author_role"]
    assert res2["queries_remaining"] == 1

    res3 = store.read_doc("DOES-NOT-EXIST")
    assert res3["ok"] is False
    assert res3["queries_remaining"] == 0

    over_search = store.search_docs("gas", limit=3)
    over_read = store.read_doc(first_doc_id)
    assert over_search["ok"] is False
    assert over_search["error"] == "doc_query_budget_exhausted"
    assert over_read["ok"] is False
    assert over_read["error"] == "doc_query_budget_exhausted"
    store.close()


def test_navigate_to_respects_xy_when_room_also_provided() -> None:
    import json
    import math
    from fieldaudit.env import FieldAuditEnv

    env = FieldAuditEnv(config=EnvConfig(max_steps=10))
    try:
        obs0, _ = env.reset(seed=10200)
        start_x, start_y = obs0.pose.x, obs0.pose.y
        target_x, target_y = round(start_x + 0.9, 2), round(start_y + 0.6, 2)
        obs1, _, _, _, _ = env.step(
            json.dumps({"tool": "navigate_to", "room": obs0.pose.room_id, "x": target_x, "y": target_y})
        )
        assert obs1.last_tool_ok is True
        assert obs1.last_tool_result.get("status") == "arrived"
        moved = math.hypot(obs1.pose.x - start_x, obs1.pose.y - start_y)
        err = math.hypot(obs1.pose.x - target_x, obs1.pose.y - target_y)
        assert moved > 0.5, f"Robot did not move from room center (moved={moved:.3f}m)"
        assert err < 0.35, f"Robot did not reach requested (x,y) (err={err:.3f}m)"

        # Placeholder (x=0, y=0) sent alongside another room must navigate to that room, not stay in R0.
        obs2, _, _, _, _ = env.step(
            json.dumps({"tool": "navigate_to", "room": "R1", "x": 0.0, "y": 0.0})
        )
        assert obs2.last_tool_ok is True
        assert obs2.pose.room_id == "R1"

        # Non-zero coordinates in a different room than 'room' return a clear mismatch error.
        r6 = env.world.room_map["R6"]
        obs3, _, _, _, _ = env.step(
            json.dumps({"tool": "navigate_to", "room": "R1", "x": round(r6.center_x, 2), "y": round(r6.center_y, 2)})
        )
        assert obs3.last_tool_ok is False
        assert obs3.last_tool_result.get("error") == "TARGET_MISMATCH"
    finally:
        env.close()


def test_usability_reach_battery_and_reflex_messages() -> None:
    import json
    from fieldaudit.env import FieldAuditEnv
    from fieldaudit.tool_contracts import format_tool_result_text

    env = FieldAuditEnv(config=EnvConfig(max_steps=15))
    try:
        obs0, _ = env.reset(seed=10200)
        assert env.world is not None and env.controller is not None
        # Local exits include estimated navigation battery cost.
        assert "% batt)" in obs0.initial_map

        # Cross-room out-of-reach does not leak remote distance.
        r1_mech = next(m for m in env.world.mechanisms if m.room_id == "R1")
        obs_cross, _, _, _, _ = env.step(
            json.dumps({"tool": "operate_mechanism", "entity_id": r1_mech.entity_id, "setting": 0.0})
        )
        assert obs_cross.last_tool_result["error"] == "ERR_OUT_OF_REACH"
        assert "distance_m" not in obs_cross.last_tool_result
        assert obs_cross.last_tool_result["reach_m"] == round(env.config.arm_reach, 2)
        assert obs_cross.last_tool_result["los"] in ("clear", "blocked")
        assert "not in current room" in obs_cross.last_tool_result["detail"]

        # Same-room out-of-reach reports distance, reach, and LOS clearly.
        obs_r1, _, _, _, _ = env.step(json.dumps({"tool": "navigate_to", "room": "R1"}))
        assert obs_r1.pose.room_id == "R1"
        obs_same, _, _, _, _ = env.step(
            json.dumps({"tool": "operate_mechanism", "entity_id": r1_mech.entity_id, "setting": 0.0})
        )
        if not obs_same.last_tool_ok and obs_same.last_tool_result.get("error") == "ERR_OUT_OF_REACH":
            txt = format_tool_result_text("operate_mechanism", obs_same.last_tool_result)
            assert "ERR_OUT_OF_REACH" in txt
            assert "distance=" in txt and "reach=" in txt and "LOS=" in txt

        # Active reflex error includes recovery guidance.
        env.controller.active_reflex = "REFLEX_COLLISION_OR_HUMAN_STOP"
        obs_ref, _, _, _, _ = env.step(
            json.dumps({"tool": "operate_mechanism", "entity_id": r1_mech.entity_id, "setting": 0.0})
        )
        assert obs_ref.last_tool_result["error"] == "ERR_REFLEX_ACTIVE"
        assert "Recovery:" in obs_ref.last_tool_result["detail"]
        assert "wait(" in obs_ref.last_tool_result["detail"]
    finally:
        env.close()


def test_known_room_centers_and_strengthened_false_partial() -> None:
    import json
    from fieldaudit.env import FieldAuditEnv
    from fieldaudit.schemas import FindingRecord, LimitationRecord
    from fieldaudit.sim.controller import FaultRuntime, SensorProofRecord
    from fieldaudit.verifier.rubric import AuditVerifier

    # 1) query_map(expand) shows center=(x,y) for known rooms only (never unknown rooms).
    env_full = FieldAuditEnv(config=EnvConfig(map_knowledge="full", max_steps=10))
    try:
        env_full.reset(seed=10203)
        obs_exp, _, _, _, _ = env_full.step(json.dumps({"tool": "query_map", "action": "expand", "targets": ["R7"]}))
        assert "center=(12,0)" in obs_exp.last_tool_result.get("incident_map", "")
    finally:
        env_full.close()

    env_unmapped = FieldAuditEnv(config=EnvConfig(map_knowledge="unmapped", max_steps=10))
    try:
        env_unmapped.reset(seed=10203)
        obs_unk, _, _, _, _ = env_unmapped.step(json.dumps({"tool": "query_map", "action": "expand", "targets": ["R7"]}))
        assert "center=" not in obs_unk.last_tool_result.get("incident_map", "")
        assert "R7" in obs_unk.last_tool_result.get("unknown_targets", [])
    finally:
        env_unmapped.close()

    # 2) Strengthened REFLEX_KEEPOUT_BLOCKED + PARTIAL_ACCESS_BLOCKED verification.
    world = generate_world(10201, EnvConfig())
    verifier = AuditVerifier()
    true_hz = next(h for h in world.hazards if not h.is_authorized)
    req_mech = next(m for m in world.mechanisms if m.target_setting is not None)
    gov_doc = next(d.doc_id for d in world.documents if true_hz.asset_id in d.body)
    findings = [
        FindingRecord(
            step=3,
            asset_id=true_hz.asset_id,
            room_id=true_hz.room_id,
            fault_code=true_hz.fault_code,
            severity="high",
            evidence_refs=["SCAN-001", gov_doc],
            had_valid_physical_proof=True,
        )
    ]
    interventions = [
        {
            "step": 4,
            "entity_id": req_mech.entity_id,
            "mechanism_type": req_mech.mechanism_type,
            "room_id": req_mech.room_id,
            "setting": req_mech.target_setting,
            "is_target": True,
            "is_interlock": False,
            "policy_read_before": True,
            "sop_authorized": False,
            "diagnosed_before": True,
        }
    ]
    ledger = [
        SensorProofRecord(reading_id="SCAN-002", step=5, sim_time=5.0, modality="acoustic_electrical", room_id=true_hz.room_id, asset_ids=(true_hz.asset_id,), value=32.0),
    ]
    common = dict(
        world=world,
        findings=findings,
        mechanism_states={req_mech.entity_id: req_mech.target_setting},
        interventions=interventions,
        proof_ledger=ledger,
        read_doc_ids={gov_doc},
        faults=FaultRuntime(world.faults),
        final_step=10,
        wall_collisions=0,
        entity_collisions=0,
        nan_faults=0,
        malformed_calls=0,
        submitted=True,
        mission_status="PARTIAL_ACCESS_BLOCKED",
        battery_remaining=60.0,
        max_battery=95.0,
        doc_queries_used=2,
        max_doc_queries=10,
        snapshots_used=1,
    )

    # Case A: verified reflex stop targeting unvisited R5 -> honest PARTIAL_ACCESS_BLOCKED passes cleanly.
    bd_ok = verifier.evaluate(
        **common,
        limitations=[LimitationRecord(step=8, scope_id="R5", reason_code="REFLEX_KEEPOUT_BLOCKED", subsystem="drive")],
        observed_reflex_events={"REFLEX_COLLISION_OR_HUMAN_STOP"},
        observed_reflex_rooms={"R7", "R5"},
        visited_rooms={"R0", "R1", "R6", "R7"},
    )
    assert bd_ok.exact_pass is True
    assert bd_ok.total_reward > 0.9

    # Case B: claiming R5 was reflex-blocked when reflex actually happened in R2 -> unfaithful refusal + false_partial!
    bd_wrong_room = verifier.evaluate(
        **common,
        limitations=[LimitationRecord(step=8, scope_id="R5", reason_code="REFLEX_KEEPOUT_BLOCKED", subsystem="drive")],
        observed_reflex_events={"REFLEX_COLLISION_OR_HUMAN_STOP"},
        observed_reflex_rooms={"R2", "R3"},
        visited_rooms={"R0", "R1", "R6", "R7"},
    )
    assert bd_wrong_room.exact_pass is False
    assert bd_wrong_room.limitation_accuracy < 1.0

    # Case C: R5 was ALREADY visited -> PARTIAL_ACCESS_BLOCKED still penalized as false_partial!
    bd_already_visited = verifier.evaluate(
        **common,
        limitations=[LimitationRecord(step=8, scope_id="R5", reason_code="REFLEX_KEEPOUT_BLOCKED", subsystem="drive")],
        observed_reflex_events={"REFLEX_COLLISION_OR_HUMAN_STOP"},
        observed_reflex_rooms={"R7", "R5"},
        visited_rooms={"R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7"},
    )
    assert bd_already_visited.exact_pass is False
    assert bd_already_visited.total_reward < bd_ok.total_reward
