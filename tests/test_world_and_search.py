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
        assert any(d.motorized and d.door_id for d in world.doorways)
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


def test_fts5_search_truncation_and_strict_query_budget() -> None:
    world = generate_world(42, EnvConfig())
    store = DocumentStore(world.documents, max_queries=3)

    res1 = store.search_docs("ERR_BUS_0x2A retrofit!! (valve) ???", limit=3)
    assert res1["ok"] is True
    assert res1["queries_remaining"] == 2
    assert len(res1["hits"]) >= 1
    assert any("[TRUNCATED" in h["snippet"] for h in res1["hits"])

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
